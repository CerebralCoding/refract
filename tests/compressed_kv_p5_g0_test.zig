const std = @import("std");
const testing = std.testing;
const refract = @import("refract");

const photon = refract.photon;
const metal = refract.metal;
const reference = refract.reference;
const rt = metal.photon_runtime;

fn buildTinyModel(
    allocator: std.mem.Allocator,
    seed: u64,
    with_gdn: bool,
    dec0_layers: usize,
) !photon.PhotonWeights {
    var rng = reference.DeterministicRng.init(seed);
    const mask_l0: u64 = if (with_gdn) photon.PhotonConfig.periodicGdnMask(dec0_layers, 2) else 0;
    const pcfg = try photon.PhotonConfig.initLevels(&.{ 4, 4 }, &.{ 2, 1 }, .{
        .vocab_size = 64,
        .d_0_enc = 8,
        .d_model = 32,
        .d_ff = 64,
        .n_heads = 4,
        .n_kv_heads = 2,
        .head_dim = 8,
        .enc_layers = &.{ 1, 1 },
        .dec_layers = &.{ dec0_layers, 1 },
        .local_swa_window = 32,
        .sparse_recall_top_k = 2,
        .lightning_indexer_dim = 16,
        .lightning_indexer_heads = 2,
        .has_gdn_layers = with_gdn,
        .linear_num_key_heads = if (with_gdn) 2 else 0,
        .linear_num_value_heads = if (with_gdn) 2 else 0,
        .linear_key_head_dim = if (with_gdn) 8 else 0,
        .linear_value_head_dim = if (with_gdn) 8 else 0,
        .linear_conv_kernel_dim = if (with_gdn) 4 else 0,
        .enc_gdn_mask = &.{ 0, 0 },
        .dec_gdn_mask = &.{ mask_l0, 0 },
    });

    var pw = try photon.PhotonWeights.allocZeroed(allocator, pcfg);
    errdefer pw.deinit();
    pw.is_synthetic_fixture = true;

    for (try pw.dec_embed.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.15);
    for (try pw.enc_embed.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.15);
    for (try pw.lm_head.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.15);
    if (pw.start_latent) |*sl| {
        for (try sl.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.15);
    }
    for (pw.levels) |*lvl| {
        switch (lvl.chunker) {
            .rmsnorm_linear => |*cw| {
                @memset(try cw.norm_weight.asSliceMut(f32), 1.0);
                for (try cw.proj_weight.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.08);
            },
            else => {},
        }
        for (try lvl.converter.weight.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.08);
        for ([_]*photon.TransformerStackWeights{ &lvl.encoder, &lvl.decoder }) |st| {
            @memset(try st.final_norm.asSliceMut(f32), 1.0);
            for (st.layers) |*layer| {
                @memset(try layer.attn_norm.asSliceMut(f32), 1.0);
                @memset(try layer.ffn_norm.asSliceMut(f32), 1.0);
                for (try layer.w_gate.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.08);
                for (try layer.w_up.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.08);
                for (try layer.w_down.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.08);
                if (layer.layer_kind == .full_attention) {
                    for (try layer.w_q.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.10);
                    for (try layer.w_k.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.10);
                    for (try layer.w_v.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.10);
                    for (try layer.w_o.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.10);
                } else if (layer.gdn) |*gw| {
                    for (try gw.in_proj_qkv.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.08);
                    for (try gw.in_proj_z.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.08);
                    for (try gw.in_proj_a.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.08);
                    for (try gw.in_proj_b.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.08);
                    for (try gw.conv1d_weight.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.10);
                    for (try gw.out_proj.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.08);
                    @memset(try gw.norm_weight.asSliceMut(f32), 1.0);
                }
            }
        }
    }
    return pw;
}

fn applyRopeInPlace(vec: []f32, pos: usize, n_kv_heads: usize, head_dim: usize, theta: f64) void {
    const half = head_dim / 2;
    const p_f: f64 = @floatFromInt(pos);
    for (0..n_kv_heads) |kh| {
        const base = kh * head_dim;
        for (0..half) |i| {
            const exp = @as(f64, @floatFromInt(2 * i)) / @as(f64, @floatFromInt(head_dim));
            const inv_freq = 1.0 / std.math.pow(f64, theta, exp);
            const ang = p_f * inv_freq;
            const c: f32 = @floatCast(@cos(ang));
            const s: f32 = @floatCast(@sin(ang));
            const x0 = vec[base + i];
            const x1 = vec[base + half + i];
            vec[base + i] = x0 * c - x1 * s;
            vec[base + half + i] = x0 * s + x1 * c;
        }
    }
}

fn submitCmd(cmd: *metal.CommandBuffer) !void {
    _ = try metal.PhotonKernelLib.submitAndProfile(cmd, null, "kv_test");
}

fn readPrivateBytes(
    device: *metal.Device,
    allocator: std.mem.Allocator,
    src: *const metal.Buffer,
) ![]u8 {
    const n: usize = @intCast(src.logical_bytes);
    var staging = try device.allocShared(n);
    defer staging.deinit();
    var cmd = try device.beginCommandBuffer();
    defer cmd.deinit();
    try cmd.encodeBlitCopy(src, 0, &staging, 0, src.logical_bytes);
    try submitCmd(&cmd);
    const out = try allocator.alloc(u8, n);
    @memcpy(out, try staging.asBytesConst());
    return out;
}

fn readPrivateF32(
    device: *metal.Device,
    allocator: std.mem.Allocator,
    src: *const metal.Buffer,
    count: usize,
) ![]f32 {
    const n_bytes = count * @sizeOf(f32);
    var staging = try device.allocShared(n_bytes);
    defer staging.deinit();
    var cmd = try device.beginCommandBuffer();
    defer cmd.deinit();
    try cmd.encodeBlitCopy(src, 0, &staging, 0, @intCast(n_bytes));
    try submitCmd(&cmd);
    const out = try allocator.alloc(f32, count);
    try staging.readSlice(f32, out);
    return out;
}

const FidelityMetrics = struct {
    rel_l2: f64,
    cosine: f64,
    has_non_finite: bool,
};

fn computeFidelity(got: []const f32, ref: []const f32) FidelityMetrics {
    std.debug.assert(got.len == ref.len);
    var dot: f64 = 0.0;
    var gn: f64 = 0.0;
    var rn: f64 = 0.0;
    var diff: f64 = 0.0;
    var non_finite = false;
    for (got, ref) |gv, rv| {
        if (!std.math.isFinite(gv) or !std.math.isFinite(rv)) non_finite = true;
        const gf: f64 = gv;
        const rf: f64 = rv;
        const d = gf - rf;
        dot += gf * rf;
        gn += gf * gf;
        rn += rf * rf;
        diff += d * d;
    }
    const cos = dot / @max(@sqrt(gn * rn), 1e-12);
    const rel_l2 = @sqrt(diff / @max(rn, 1e-12));
    if (!std.math.isFinite(cos) or !std.math.isFinite(rel_l2)) non_finite = true;
    return .{ .rel_l2 = rel_l2, .cosine = cos, .has_non_finite = non_finite };
}

test "AWSP-P5-G0-KV-1: unified checked KV layout, Qwen3.8 cap classes, fail-closed sub-1-block & overflow safety" {
    // 1. Exact M_i8(C) = 2 * L_a * C * B * H_kv * (d_h + 4) + alignment & page rounding across shapes
    {
        const layout = try rt.MetalKvCacheLayout.compute(16, 4, 256, 504 * 16, .i8);
        const expected_raw: u64 = 2 * 16 * 504 * 16 * 4 * (256 + 4);
        try testing.expectEqual(expected_raw, layout.raw_logical_bytes);
        try testing.expectEqual(@as(u64, 268_369_920), layout.total_logical_capacity_bytes);
        try testing.expectEqual(@as(u64, 268_369_920), layout.estimated_allocated_bytes);
        try testing.expect(layout.v_base_offset % rt.SLICE_ALIGN == 0);
        try testing.expect(layout.k_scales_offset % rt.SLICE_ALIGN == 0);
        try testing.expect(layout.v_scales_offset % rt.SLICE_ALIGN == 0);

        // Non-16-aligned dimensions must pad per-layer payload & scale strides to SLICE_ALIGN and page-round allocation.
        const odd = try rt.MetalKvCacheLayout.compute(3, 3, 10, 7, .i8);
        const odd_raw: u64 = 2 * 3 * 7 * 3 * (10 + 4);
        try testing.expectEqual(odd_raw, odd.raw_logical_bytes);
        try testing.expect(odd.total_logical_capacity_bytes > odd.raw_logical_bytes);
        try testing.expect(odd.estimated_allocated_bytes >= odd.total_logical_capacity_bytes);
        try testing.expectEqual(@as(u64, 0), odd.estimated_allocated_bytes % rt.METAL_BUFFER_PAGE_BYTES);
    }

    // 2. Qwen3.8-27B cap classes: 64 / 128 / 256 / 512 / 1024 MiB + sub-1-block + C=0
    const cap_classes_mib = [_]u64{ 64, 128, 256, 512, 1024 };
    var prev_slots: usize = 0;
    for (cap_classes_mib) |cap_mib| {
        const cap_bytes = cap_mib * 1024 * 1024;
        const spec = rt.CompressedKvCapSpec{
            .active_layers = 16,
            .n_kv_heads = 4,
            .head_dim = 256,
            .block_size = 16,
            .max_ctx_blks = 16_384,
            .max_k_slots = 16,
            .max_write_slots = 144,
            .cap_bytes = cap_bytes,
        };
        const plan = rt.planCompressedKvSubsystem(spec);
        try testing.expect(!plan.cap_rejected);
        try testing.expect(plan.slot_cap > prev_slots);
        prev_slots = plan.slot_cap;
        try testing.expect(plan.payload_logical_bytes <= plan.payload_allocated_bytes);
        try testing.expect(plan.payload_allocated_bytes <= plan.subsystem_allocated_bytes);
        try testing.expect(plan.subsystem_allocated_bytes <= cap_bytes);

        // Tightness: C + 1 MUST exceed cap_bytes!
        const next_plan = try rt.planCompressedKvForSlots(spec, plan.slot_cap + 1);
        try testing.expect(next_plan.subsystem_allocated_bytes > cap_bytes);
    }

    // Verify exact Qwen3.8-27B 64 MiB and 128 MiB fix (previously C=126/252 exceeded cap once aux/dir were counted).
    {
        const spec_64 = rt.CompressedKvCapSpec{
            .active_layers = 16,
            .n_kv_heads = 4,
            .head_dim = 256,
            .block_size = 16,
            .max_ctx_blks = 8192,
            .max_k_slots = 16,
            .max_write_slots = 144,
            .cap_bytes = 64 * 1024 * 1024,
        };
        const p64 = rt.planCompressedKvSubsystem(spec_64);
        try testing.expectEqual(@as(usize, 125), p64.slot_cap);
        try testing.expect(p64.subsystem_allocated_bytes <= 64 * 1024 * 1024);

        var spec_128 = spec_64;
        spec_128.cap_bytes = 128 * 1024 * 1024;
        const p128 = rt.planCompressedKvSubsystem(spec_128);
        try testing.expectEqual(@as(usize, 251), p128.slot_cap);
        try testing.expect(p128.subsystem_allocated_bytes <= 128 * 1024 * 1024);

        var spec_256 = spec_64;
        spec_256.cap_bytes = 256 * 1024 * 1024;
        const p256 = rt.planCompressedKvSubsystem(spec_256);
        try testing.expectEqual(@as(usize, 504), p256.slot_cap);
        try testing.expect(p256.subsystem_allocated_bytes <= 256 * 1024 * 1024);
    }

    // 3. Fail-closed C=0 and sub-1-block cap rejection (NEVER max(1, ...))
    {
        const base_spec = rt.CompressedKvCapSpec{
            .active_layers = 16,
            .n_kv_heads = 4,
            .head_dim = 256,
            .block_size = 16,
            .max_ctx_blks = 1024,
            .max_k_slots = 4,
            .max_write_slots = 144,
            .cap_bytes = 0,
        };
        const p_zero = rt.planCompressedKvSubsystem(base_spec);
        try testing.expectEqual(@as(usize, 0), p_zero.slot_cap);
        try testing.expect(!p_zero.cap_rejected);
        try testing.expectEqual(@as(u64, 0), p_zero.subsystem_allocated_bytes);
        try testing.expect(p_zero.one_block_subsystem_bytes > 532_480);

        // One byte below 1-block subsystem cost MUST fail closed to C=0 with cap_rejected=true!
        var spec_sub = base_spec;
        spec_sub.cap_bytes = p_zero.one_block_subsystem_bytes - 1;
        const p_sub = rt.planCompressedKvSubsystem(spec_sub);
        try testing.expectEqual(@as(usize, 0), p_sub.slot_cap);
        try testing.expect(p_sub.cap_rejected);
        try testing.expectEqual(@as(u64, 0), p_sub.payload_logical_bytes);
        try testing.expectEqual(@as(u64, 0), p_sub.subsystem_allocated_bytes);

        // Exact 1-block subsystem cost MUST yield C=1!
        var spec_exact1 = base_spec;
        spec_exact1.cap_bytes = p_zero.one_block_subsystem_bytes;
        const p_one = rt.planCompressedKvSubsystem(spec_exact1);
        try testing.expectEqual(@as(usize, 1), p_one.slot_cap);
        try testing.expect(!p_one.cap_rejected);
        try testing.expectEqual(spec_exact1.cap_bytes, p_one.subsystem_allocated_bytes);
    }

    // 4. Overflow safety
    {
        try testing.expectError(error.ShapeOverflow, rt.MetalKvCacheLayout.compute(1, std.math.maxInt(usize), 2, 1, .i8));
        try testing.expectError(error.ByteSizeOverflow, rt.checkedAlignUp(std.math.maxInt(u64), rt.METAL_BUFFER_PAGE_BYTES));
        const huge_spec = rt.CompressedKvCapSpec{
            .active_layers = 16,
            .n_kv_heads = 4,
            .head_dim = 256,
            .block_size = 16,
            .max_ctx_blks = std.math.maxInt(usize) / 4,
            .max_k_slots = 4,
            .max_write_slots = 144,
            .cap_bytes = 64 * 1024 * 1024,
        };
        const p_huge = rt.planCompressedKvSubsystem(huge_spec);
        try testing.expectEqual(@as(usize, 125), p_huge.slot_cap);
    }
}

test "AWSP-P5-G0-KV-2: CompressedKvBlockIndex C=0,1,2,3 ring wrap, pinned sink, unique tile writes, deferred commit & snapshot/rollback" {
    const allocator = testing.allocator;

    // C = 0: empty fail-closed directory
    {
        var idx0 = try rt.CompressedKvBlockIndex.init(allocator, 0);
        defer idx0.deinit();
        try testing.expectEqual(@as(u64, 0), idx0.directoryBytes());
        try testing.expectEqual(@as(?u32, null), idx0.trySlotForBlock(0));
        try testing.expectEqual(@as(?u32, null), idx0.tryAssignSlot(0));
        try testing.expectEqual(rt.CompressedKvBlockIndex.INVALID_SLOT, idx0.assignSlot(0));
        try testing.expectEqual(@as(?u32, null), idx0.lookupSlot(0));
        var dst: [4]u32 = undefined;
        var pending: std.ArrayList(rt.CompressedKvBlockIndex.PendingWrite) = .empty;
        defer pending.deinit(allocator);
        const plan = try idx0.planTileWrites(0, 4, &dst, &pending, allocator);
        try testing.expectEqual(@as(usize, 0), plan.writes);
        try testing.expectEqual(@as(u64, 4), plan.skipped_cap);
        for (dst) |s| try testing.expectEqual(rt.CompressedKvBlockIndex.SKIP_SLOT_U32, s);
    }

    // C = 1: pinned sink block 0 ONLY; nonzero blocks NEVER overwrite slot 0!
    {
        var idx1 = try rt.CompressedKvBlockIndex.init(allocator, 1);
        defer idx1.deinit();
        try testing.expectEqual(@as(?u32, 0), idx1.tryAssignSlot(0));
        try testing.expect(idx1.pinned_resident);
        try testing.expectEqual(@as(usize, 1), idx1.used_slots);
        for (1..10) |b| {
            try testing.expectEqual(@as(?u32, null), idx1.trySlotForBlock(b));
            try testing.expectEqual(@as(?u32, null), idx1.tryAssignSlot(b));
            try testing.expectEqual(@as(?u32, null), idx1.lookupSlot(b));
        }
        // Sink block 0 MUST still be resident in slot 0!
        try testing.expectEqual(@as(?u32, 0), idx1.lookupSlot(0));
        try testing.expectEqual(@as(u64, 0), idx1.eviction_count);

        // Tile spanning blocks 0..7 with C=1 writes ONLY block 0 -> slot 0 and skips 1..7
        var dst: [8]u32 = undefined;
        var pending: std.ArrayList(rt.CompressedKvBlockIndex.PendingWrite) = .empty;
        defer pending.deinit(allocator);
        const plan = try idx1.planTileWrites(0, 8, &dst, &pending, allocator);
        try testing.expectEqual(@as(usize, 1), plan.writes);
        try testing.expectEqual(@as(u64, 7), plan.skipped_cap);
        try testing.expectEqual(@as(u32, 0), dst[0]);
        for (dst[1..]) |s| try testing.expectEqual(rt.CompressedKvBlockIndex.SKIP_SLOT_U32, s);
    }

    // C = 2 & C = 3: unique surviving tile writes + deferred commit + snapshot/rollback + stale epoch rejection
    for ([_]usize{ 2, 3 }) |cap_c| {
        var idx = try rt.CompressedKvBlockIndex.init(allocator, cap_c);
        defer idx.deinit();

        // Stage a large wrapping tile [0..12) WITHOUT committing yet: directory MUST remain empty!
        var dst: [12]u32 = undefined;
        var pending: std.ArrayList(rt.CompressedKvBlockIndex.PendingWrite) = .empty;
        defer pending.deinit(allocator);
        const plan = try idx.planTileWrites(0, 12, &dst, &pending, allocator);
        try testing.expectEqual(cap_c, plan.writes);
        try testing.expectEqual(@as(u64, 12 - cap_c), plan.skipped_dedup);
        try testing.expectEqual(@as(usize, 0), idx.used_slots);
        try testing.expectEqual(@as(?u32, null), idx.lookupSlot(0));
        try testing.expectEqual(@as(?u32, null), idx.lookupSlot(11));

        // Verify ALL non-skip destination slots in dst[0..12] are STRICTLY UNIQUE (zero GPU write-write race!)
        var seen: [8]bool = @splat(false);
        for (dst) |s| {
            if (s == rt.CompressedKvBlockIndex.SKIP_SLOT_U32) continue;
            try testing.expect(s < cap_c);
            try testing.expect(!seen[s]);
            seen[s] = true;
        }

        // Now commit pending writes -> must match sequential insertion of 0..11!
        for (pending.items) |pw| _ = idx.commitPending(pw);
        pending.clearRetainingCapacity();

        var seq_idx = try rt.CompressedKvBlockIndex.init(allocator, cap_c);
        defer seq_idx.deinit();
        for (0..12) |b| _ = seq_idx.tryAssignSlot(b);
        for (0..12) |b| {
            try testing.expectEqual(seq_idx.lookupSlot(b), idx.lookupSlot(b));
        }

        // Snapshot -> mutate -> stage pending write -> rollback -> stale pending MUST NOT commit!
        var snap = try idx.captureSnapshot(allocator);
        defer snap.deinit();

        var dst2: [2]u32 = undefined;
        _ = try idx.planTileWrites(12, 2, &dst2, &pending, allocator);
        try testing.expect(pending.items.len > 0);
        // Apply an eviction of block 11 before rollback (block 21 maps to slot 1 for both C=2 and C=3)
        _ = idx.tryAssignSlot(21);
        try testing.expectEqual(@as(?u32, null), idx.lookupSlot(11));

        try idx.restoreSnapshot(&snap);
        try testing.expectEqual(seq_idx.lookupSlot(11), idx.lookupSlot(11));
        try testing.expectEqual(@as(?u32, null), idx.lookupSlot(21));
        // Stale pending commits from pre-rollback epoch MUST be ignored!
        for (pending.items) |pw| {
            try testing.expect(!idx.commitPending(pw));
        }
        try testing.expectEqual(seq_idx.lookupSlot(11), idx.lookupSlot(11));
    }
}

test "AWSP-P5-G0-KV-3: GPU batched wrap vs sequential byte-for-byte parity and per-slot/layer dequantize fidelity with RoPE" {
    const allocator = testing.allocator;
    var device = try metal.Device.initDefault();
    defer device.deinit();
    var pk = try metal.PhotonKernelLib.init(&device);
    defer pk.deinit();

    const n_layers: usize = 3;
    const n_kv_heads: usize = 4;
    const head_dim: usize = 32;
    const kv_dim: usize = n_kv_heads * head_dim;
    const B: usize = 16;
    const total_blks: usize = 12;
    const total_toks: usize = total_blks * B;

    // Synthesize known FP32 K/V reference for EVERY layer and token, with RoPE applied to K at absolute positions!
    var rng = reference.DeterministicRng.init(2026_0503);
    var k_ref_all = try allocator.alloc(f32, n_layers * total_toks * kv_dim);
    defer allocator.free(k_ref_all);
    var v_ref_all = try allocator.alloc(f32, n_layers * total_toks * kv_dim);
    defer allocator.free(v_ref_all);

    for (0..n_layers) |li| {
        for (0..total_toks) |pos| {
            const off = (li * total_toks + pos) * kv_dim;
            for (0..kv_dim) |d| {
                k_ref_all[off + d] = rng.nextNormal(0.75) + 0.05 * @as(f32, @floatFromInt(li + 1));
                v_ref_all[off + d] = rng.nextNormal(0.75) - 0.04 * @as(f32, @floatFromInt(li + 1));
            }
            applyRopeInPlace(k_ref_all[off .. off + kv_dim], pos, n_kv_heads, head_dim, 10000.0);
        }
    }

    var k_src_buf = try device.allocShared(k_ref_all.len * @sizeOf(f32));
    defer k_src_buf.deinit();
    try k_src_buf.writeSlice(f32, k_ref_all);
    var v_src_buf = try device.allocShared(v_ref_all.len * @sizeOf(f32));
    defer v_src_buf.deinit();
    try v_src_buf.writeSlice(f32, v_ref_all);

    const layer_src_bytes: u64 = @intCast(total_toks * kv_dim * @sizeOf(f32));

    // Test C = 1 (pinned sink only), C = 2, C = 3 (wrapping in single tile & multi-tile), and C = 12 (no evictions).
    for ([_]usize{ 1, 2, 3, total_blks }) |cap_c| {
        var ckv_batched = try rt.MetalKvCache.initWithPrecision(&device, n_layers, n_kv_heads, head_dim, cap_c * B, .i8);
        defer ckv_batched.deinit();
        var ckv_seq = try rt.MetalKvCache.initWithPrecision(&device, n_layers, n_kv_heads, head_dim, cap_c * B, .i8);
        defer ckv_seq.deinit();

        // Zero both buffers first so untouched/skipped slots start identical.
        {
            const n_b: usize = @intCast(ckv_batched.buf.?.logical_bytes);
            var zeros = try device.allocShared(n_b);
            defer zeros.deinit();
            @memset(try zeros.asBytesMut(), 0);
            var zcmd = try device.beginCommandBuffer();
            defer zcmd.deinit();
            try zcmd.encodeBlitCopy(&zeros, 0, &ckv_batched.buf.?, 0, ckv_batched.buf.?.logical_bytes);
            try zcmd.encodeBlitCopy(&zeros, 0, &ckv_seq.buf.?, 0, ckv_seq.buf.?.logical_bytes);
            try submitCmd(&zcmd);
        }

        // A. Single-tile batched capture over ALL 12 blocks (> C-1 wrapping!) using planTileWrites
        var idx_batched = try rt.CompressedKvBlockIndex.init(allocator, cap_c);
        defer idx_batched.deinit();
        var ws_buf = try device.allocShared(total_blks * @sizeOf(u32));
        defer ws_buf.deinit();
        var pending: std.ArrayList(rt.CompressedKvBlockIndex.PendingWrite) = .empty;
        defer pending.deinit(allocator);

        const ws = try ws_buf.asSliceMut(u32);
        const tplan = try idx_batched.planTileWrites(0, total_blks, ws, &pending, allocator);
        try testing.expect(tplan.writes > 0);
        {
            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoderConcurrent();
            for (0..n_layers) |li| {
                const cbufs = try ckv_batched.layerBuffers(li);
                try pk.encodeQuantizeKvBlocksI8Checked(
                    &enc,
                    metal.BufferSlice.at(&k_src_buf, @as(u64, @intCast(li)) * layer_src_bytes),
                    metal.BufferSlice.at(&v_src_buf, @as(u64, @intCast(li)) * layer_src_bytes),
                    metal.BufferSlice.whole(&ws_buf),
                    cbufs.k_cache,
                    cbufs.v_cache,
                    cbufs.k_scales.?,
                    cbufs.v_scales.?,
                    0,
                    total_blks,
                    B,
                    0,
                    n_kv_heads,
                    head_dim,
                    cap_c,
                );
            }
            enc.end();
            try submitCmd(&cmd);
        }
        for (pending.items) |pw| _ = idx_batched.commitPending(pw);
        pending.clearRetainingCapacity();

        // B. One-block-at-a-time sequential capture (12 ordered submissions)
        var idx_seq = try rt.CompressedKvBlockIndex.init(allocator, cap_c);
        defer idx_seq.deinit();
        var seq_slot_buf = try device.allocShared(@sizeOf(u32));
        defer seq_slot_buf.deinit();
        for (0..total_blks) |b| {
            const maybe_s = idx_seq.trySlotForBlock(b);
            if (maybe_s == null) continue;
            const s = maybe_s.?;
            (try seq_slot_buf.asSliceMut(u32))[0] = s;
            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoderConcurrent();
            for (0..n_layers) |li| {
                const cbufs = try ckv_seq.layerBuffers(li);
                try pk.encodeQuantizeKvBlocksI8Checked(
                    &enc,
                    metal.BufferSlice.at(&k_src_buf, @as(u64, @intCast(li)) * layer_src_bytes),
                    metal.BufferSlice.at(&v_src_buf, @as(u64, @intCast(li)) * layer_src_bytes),
                    metal.BufferSlice.whole(&seq_slot_buf),
                    cbufs.k_cache,
                    cbufs.v_cache,
                    cbufs.k_scales.?,
                    cbufs.v_scales.?,
                    b * B,
                    1,
                    B,
                    0,
                    n_kv_heads,
                    head_dim,
                    cap_c,
                );
            }
            enc.end();
            try submitCmd(&cmd);
            _ = idx_seq.commitSlot(s, b);
        }

        // Byte-for-byte equality between batched multi-block capture and one-block sequential capture!
        const batched_raw = try readPrivateBytes(&device, allocator, &ckv_batched.buf.?);
        defer allocator.free(batched_raw);
        const seq_raw = try readPrivateBytes(&device, allocator, &ckv_seq.buf.?);
        defer allocator.free(seq_raw);
        try testing.expectEqualSlices(u8, seq_raw, batched_raw);

        // C. Also verify multi-tile wrapping across uneven tile splits [0..5), [5..7), [7..12) matches byte-for-byte!
        var ckv_multi = try rt.MetalKvCache.initWithPrecision(&device, n_layers, n_kv_heads, head_dim, cap_c * B, .i8);
        defer ckv_multi.deinit();
        {
            const n_b: usize = @intCast(ckv_multi.buf.?.logical_bytes);
            var zeros = try device.allocShared(n_b);
            defer zeros.deinit();
            @memset(try zeros.asBytesMut(), 0);
            var zcmd = try device.beginCommandBuffer();
            defer zcmd.deinit();
            try zcmd.encodeBlitCopy(&zeros, 0, &ckv_multi.buf.?, 0, ckv_multi.buf.?.logical_bytes);
            try submitCmd(&zcmd);
        }
        var idx_multi = try rt.CompressedKvBlockIndex.init(allocator, cap_c);
        defer idx_multi.deinit();
        const tile_ranges = [_][2]usize{ .{ 0, 5 }, .{ 5, 7 }, .{ 7, 12 } };
        for (tile_ranges) |tr| {
            const b0 = tr[0];
            const nb = tr[1] - tr[0];
            const mp = try idx_multi.planTileWrites(b0, nb, ws[0..nb], &pending, allocator);
            if (mp.writes > 0) {
                var cmd = try device.beginCommandBuffer();
                defer cmd.deinit();
                var enc = try cmd.beginComputeEncoderConcurrent();
                for (0..n_layers) |li| {
                    const cbufs = try ckv_multi.layerBuffers(li);
                    try pk.encodeQuantizeKvBlocksI8Checked(
                        &enc,
                        metal.BufferSlice.at(&k_src_buf, @as(u64, @intCast(li)) * layer_src_bytes),
                        metal.BufferSlice.at(&v_src_buf, @as(u64, @intCast(li)) * layer_src_bytes),
                        metal.BufferSlice.whole(&ws_buf),
                        cbufs.k_cache,
                        cbufs.v_cache,
                        cbufs.k_scales.?,
                        cbufs.v_scales.?,
                        b0 * B,
                        nb,
                        B,
                        0,
                        n_kv_heads,
                        head_dim,
                        cap_c,
                    );
                }
                enc.end();
                try submitCmd(&cmd);
                for (pending.items) |pw| _ = idx_multi.commitPending(pw);
                pending.clearRetainingCapacity();
            }
        }
        const multi_raw = try readPrivateBytes(&device, allocator, &ckv_multi.buf.?);
        defer allocator.free(multi_raw);
        try testing.expectEqualSlices(u8, seq_raw, multi_raw);

        // D. Dequantize EVERY resident slot & layer and verify fidelity against FP32 reference!
        var src_slots_buf = try device.allocShared(cap_c * @sizeOf(u32));
        defer src_slots_buf.deinit();
        var dst_slots_buf = try device.allocShared(cap_c * @sizeOf(u32));
        defer dst_slots_buf.deinit();
        var k_deq_buf = try device.allocPrivate(cap_c * B * kv_dim * @sizeOf(f32));
        defer k_deq_buf.deinit();
        var v_deq_buf = try device.allocPrivate(cap_c * B * kv_dim * @sizeOf(f32));
        defer v_deq_buf.deinit();

        var resident_blks: [total_blks]usize = undefined;
        var n_res: usize = 0;
        for (0..total_blks) |b| {
            if (idx_batched.lookupSlot(b)) |s| {
                (try src_slots_buf.asSliceMut(u32))[n_res] = s;
                (try dst_slots_buf.asSliceMut(u32))[n_res] = @intCast(n_res);
                resident_blks[n_res] = b;
                n_res += 1;
            } else {
                // Evicted / out-of-capacity blocks MUST be explicit misses, never false hits!
                try testing.expect(b > 0);
                if (cap_c == 1) {
                    try testing.expect(b >= 1);
                } else {
                    try testing.expect(b <= total_blks - cap_c);
                }
            }
        }
        try testing.expectEqual(cap_c, n_res);
        // Block 0 MUST always be resident (pinned sink)!
        try testing.expectEqual(@as(?u32, 0), idx_batched.lookupSlot(0));

        var worst_k_l2: f64 = 0.0;
        var worst_v_l2: f64 = 0.0;
        var min_k_cos: f64 = 1.0;
        var min_v_cos: f64 = 1.0;

        for (0..n_layers) |li| {
            const cbufs = try ckv_batched.layerBuffers(li);
            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoderConcurrent();
            try pk.encodeDequantizeKvBlocksI8ToF32(
                &enc,
                cbufs.k_cache,
                cbufs.v_cache,
                cbufs.k_scales.?,
                cbufs.v_scales.?,
                metal.BufferSlice.whole(&src_slots_buf),
                metal.BufferSlice.whole(&dst_slots_buf),
                metal.BufferSlice.whole(&k_deq_buf),
                metal.BufferSlice.whole(&v_deq_buf),
                n_res,
                B,
                n_kv_heads,
                head_dim,
            );
            enc.end();
            try submitCmd(&cmd);

            const k_got = try readPrivateF32(&device, allocator, &k_deq_buf, n_res * B * kv_dim);
            defer allocator.free(k_got);
            const v_got = try readPrivateF32(&device, allocator, &v_deq_buf, n_res * B * kv_dim);
            defer allocator.free(v_got);

            for (0..n_res) |ri| {
                const b = resident_blks[ri];
                const got_off = ri * B * kv_dim;
                const ref_off = (li * total_toks + b * B) * kv_dim;
                const km = computeFidelity(k_got[got_off .. got_off + B * kv_dim], k_ref_all[ref_off .. ref_off + B * kv_dim]);
                const vm = computeFidelity(v_got[got_off .. got_off + B * kv_dim], v_ref_all[ref_off .. ref_off + B * kv_dim]);

                try testing.expect(!km.has_non_finite);
                try testing.expect(!vm.has_non_finite);
                try testing.expect(km.rel_l2 <= 0.02);
                try testing.expect(vm.rel_l2 <= 0.02);
                try testing.expect(km.cosine >= 0.999);
                try testing.expect(vm.cosine >= 0.999);

                if (km.rel_l2 > worst_k_l2) worst_k_l2 = km.rel_l2;
                if (vm.rel_l2 > worst_v_l2) worst_v_l2 = vm.rel_l2;
                if (km.cosine < min_k_cos) min_k_cos = km.cosine;
                if (vm.cosine < min_v_cos) min_v_cos = vm.cosine;
            }
        }
        try testing.expect(worst_k_l2 <= 0.02 and worst_v_l2 <= 0.02);
        try testing.expect(min_k_cos >= 0.999 and min_v_cos >= 0.999);
        std.debug.print(
            "[AWSP-P5-G0-KV-3] C={d} tail_worst: max_k_rel_l2={d:.5} max_v_rel_l2={d:.5} min_k_cos={d:.6} min_v_cos={d:.6}\n",
            .{ cap_c, worst_k_l2, worst_v_l2, min_k_cos, min_v_cos },
        );
    }
}

test "AWSP-P5-G0-KV-4: end-to-end MetalSession C=0,1,2,3, sub-1-block cap, partial blocks, wrap, reset/cancel, large->small, prefix reuse & INT8 weights" {
    const allocator = testing.allocator;
    var device = try metal.Device.initDefault();
    defer device.deinit();
    var pk = try metal.PhotonKernelLib.init(&device);
    defer pk.deinit();

    // Hybrid GDN + Full-Attention model (B = 16, W = 32, 2 full-attention layers in dec[0])
    var pw = try buildTinyModel(allocator, 2026_0504, true, 4);
    defer pw.deinit();
    var gpu_w = try metal.MetalPhotonWeights.uploadFromPhotonWeights(allocator, &device, &pw, .{});
    defer gpu_w.deinit();

    const B: usize = 16;
    const base_spec = rt.CompressedKvCapSpec{
        .active_layers = 2,
        .n_kv_heads = 2,
        .head_dim = 8,
        .block_size = B,
        .max_ctx_blks = (256 / B) + 2,
        .max_k_slots = 2,
        .max_write_slots = @max((rt.SWA_PREFILL_TILE_TOKENS / B) + 16, 32),
        .cap_bytes = 0,
        .max_buffer_length = device.info.max_buffer_length,
    };
    const p1 = try rt.planCompressedKvForSlots(base_spec, 1);
    const p2 = try rt.planCompressedKvForSlots(base_spec, 2);
    const p3 = try rt.planCompressedKvForSlots(base_spec, 3);

    var prompt7b: [7 * B]u32 = undefined; // 112 tokens = 7 blocks, elig = 4 blocks (0..3)
    for (&prompt7b, 0..) |*t, i| t.* = @intCast((i * 5 + 1) % 64);

    // 1. C=0 (cap_mib=0) and sub-1-block cap fail-closed: C=0, 0 allocated bytes, explicit misses & fallback!
    {
        const fixed_ids = [_]u32{ 0, 2 };
        var sess_zero = try metal.MetalSession.init(allocator, &device, &pk, &gpu_w, .{
            .mode = .rec_gen,
            .max_context_tokens = 256,
            .sparse_recall_top_k_override = 2,
            .sparse_router_mode = .fixed_trace,
            .fixed_recall_blocks = &fixed_ids,
            .recall_repr_mode = .compressed_kv_int8,
            .recall_kv_cache_cap_mib = 0,
            .one_softmax_bg_mode = .mean,
        });
        defer sess_zero.deinit();
        const mr_z = sess_zero.memoryReport();
        try testing.expect(!mr_z.compressed_kv_cap_rejected);
        try testing.expectEqual(@as(usize, 0), mr_z.compressed_kv_slot_cap);
        try testing.expectEqual(@as(u64, 0), mr_z.compressed_kv_subsystem_allocated_bytes);
        try sess_zero.prefill(&prompt7b);
        try testing.expectEqual(@as(u64, 0), sess_zero.gpu_stats.compressed_kv_hits);
        try testing.expect(sess_zero.gpu_stats.compressed_kv_misses >= 2);
        try testing.expectEqual(sess_zero.gpu_stats.compressed_kv_misses, sess_zero.gpu_stats.compressed_kv_fallback_blocks);

        var sess = try metal.MetalSession.initWithCompressedKvByteCap(allocator, &device, &pk, &gpu_w, .{
            .mode = .rec_gen,
            .max_context_tokens = 256,
            .sparse_recall_top_k_override = 2,
            .sparse_router_mode = .fixed_trace,
            .fixed_recall_blocks = &fixed_ids,
            .recall_repr_mode = .compressed_kv_int8,
            .one_softmax_bg_mode = .mean,
        }, p1.subsystem_allocated_bytes - 1);
        defer sess.deinit();

        const mr = sess.memoryReport();
        try testing.expect(mr.compressed_kv_cap_rejected);
        try testing.expectEqual(@as(usize, 0), mr.compressed_kv_slot_cap);
        try testing.expectEqual(@as(u64, 0), mr.compressed_kv_allocated_bytes);
        try testing.expectEqual(@as(u64, 0), mr.compressed_kv_subsystem_allocated_bytes);
        try testing.expect(mr.compressed_kv_subsystem_allocated_bytes <= mr.compressed_kv_cap_bytes);

        try sess.prefill(&prompt7b);
        try testing.expectEqual(@as(u64, 0), sess.gpu_stats.compressed_kv_hits);
        try testing.expect(sess.gpu_stats.compressed_kv_misses >= 2);
        try testing.expectEqual(sess.gpu_stats.compressed_kv_misses, sess.gpu_stats.compressed_kv_fallback_blocks);
        for (try sess.nextLogits()) |v| try testing.expect(std.math.isFinite(v));
    }

    // 2. C = 1: pinned sink preserved across 7-block prefill + decode; block 0 HIT, block 2 MISS!
    {
        const fixed_ids = [_]u32{ 0, 2 };
        var sess = try metal.MetalSession.initWithCompressedKvByteCap(allocator, &device, &pk, &gpu_w, .{
            .mode = .rec_gen,
            .max_context_tokens = 256,
            .sparse_recall_top_k_override = 2,
            .sparse_router_mode = .fixed_trace,
            .fixed_recall_blocks = &fixed_ids,
            .recall_repr_mode = .compressed_kv_int8,
            .one_softmax_bg_mode = .mean,
            .capture_exact_kv_diagnostic = true,
        }, p1.subsystem_allocated_bytes);
        defer sess.deinit();

        const mr0 = sess.memoryReport();
        try testing.expectEqual(@as(usize, 1), mr0.compressed_kv_slot_cap);
        try testing.expect(mr0.compressed_kv_subsystem_allocated_bytes <= mr0.compressed_kv_cap_bytes);
        try testing.expect(mr0.recall_subsystem_total_allocated_bytes >= mr0.compressed_kv_subsystem_allocated_bytes);

        try sess.prefill(&prompt7b);
        const dir = sess.compressedKvDirectory().?;
        try testing.expectEqual(@as(?u32, 0), dir.lookupSlot(0));
        for (1..7) |b| try testing.expectEqual(@as(?u32, null), dir.lookupSlot(b));
        try testing.expect(sess.gpu_stats.compressed_kv_hits >= 1);
        try testing.expect(sess.gpu_stats.compressed_kv_misses >= 1);
        try testing.expect(sess.gpu_stats.compressed_kv_writes_skipped_cap >= 5);

        const mr1 = sess.memoryReport();
        try testing.expectEqual(@as(usize, 1), mr1.compressed_kv_used_slots);
        try testing.expectEqual(@as(usize, 1), mr1.compressed_kv_residency_blocks);
        try testing.expect(mr1.compressed_kv_pinned_bytes > 0);
        try testing.expect(mr1.compressed_kv_logical_bytes <= mr1.compressed_kv_cap_bytes);
    }

    // 3. C = 2 & C = 3 wrapping + partial blocks (B-1, B, B+1, 2B) + large->small reset/cancel lifecycle
    for ([_]struct { cap_c: usize, cap_bytes: u64 }{
        .{ .cap_c = 2, .cap_bytes = p2.subsystem_allocated_bytes },
        .{ .cap_c = 3, .cap_bytes = p3.subsystem_allocated_bytes },
    }) |tc| {
        const fixed_ids = [_]u32{ 0, 2 };
        var sess = try metal.MetalSession.initWithCompressedKvByteCap(allocator, &device, &pk, &gpu_w, .{
            .mode = .rec_gen,
            .max_context_tokens = 256,
            .sparse_recall_top_k_override = 2,
            .sparse_router_mode = .fixed_trace,
            .fixed_recall_blocks = &fixed_ids,
            .recall_repr_mode = .compressed_kv_int8,
            .one_softmax_bg_mode = .mean,
            .capture_exact_kv_diagnostic = true,
        }, tc.cap_bytes);
        defer sess.deinit();

        // Large prompt (7B = 112 tokens): wraps ring and evicts middle blocks!
        try sess.prefill(&prompt7b);
        const dir = sess.compressedKvDirectory().?;
        try testing.expectEqual(tc.cap_c, dir.slot_cap);
        try testing.expectEqual(@as(?u32, 0), dir.lookupSlot(0));
        try testing.expectEqual(@as(?u32, null), dir.lookupSlot(2)); // evicted -> must miss!
        try testing.expect(dir.lookupSlot(6) != null); // most recent block resident!
        if (tc.cap_c == 2) {
            try testing.expectEqual(@as(?u32, null), dir.lookupSlot(5));
        } else {
            try testing.expectEqual(@as(?u32, null), dir.lookupSlot(4));
            try testing.expect(dir.lookupSlot(5) != null);
        }

        // Partial-block lifecycle after reset: B-1 -> +1 token completes block 0 -> B+1 -> step to 2B!
        try sess.reset();
        try testing.expectEqual(@as(usize, 0), dir.used_slots);
        try testing.expectEqual(@as(?u32, null), dir.lookupSlot(0));
        try testing.expectEqual(@as(?u32, null), dir.lookupSlot(6));

        // B - 1 tokens: zero blocks committed yet!
        try sess.prefill(prompt7b[0 .. B - 1]);
        try testing.expectEqual(@as(usize, 0), dir.used_slots);
        // Stepping 1 token completes block 0!
        _ = try sess.stepForcedToken(prompt7b[B - 1]);
        try testing.expectEqual(@as(usize, 1), dir.used_slots);
        try testing.expectEqual(@as(?u32, 0), dir.lookupSlot(0));

        // Cancel -> reset -> B + 1 nonaligned prompt -> step B - 1 tokens to complete block 1!
        sess.cancel();
        try testing.expectEqual(@as(usize, 0), sess.memoryReport().compressed_kv_allocated_bytes);
        try testing.expectEqual(@as(usize, 0), dir.used_slots);
        try sess.reset();
        try sess.prefill(prompt7b[0 .. B + 1]);
        try testing.expectEqual(@as(usize, 1), dir.used_slots);
        try testing.expectEqual(@as(?u32, 0), dir.lookupSlot(0));
        try testing.expectEqual(@as(?u32, null), dir.lookupSlot(1));
        for (B + 1 .. 2 * B) |pos| {
            _ = try sess.stepForcedToken(prompt7b[pos]);
        }
        try testing.expectEqual(@as(usize, 2), dir.used_slots);
        try testing.expectEqual(@as(?u32, 0), dir.lookupSlot(0));
        try testing.expectEqual(@as(?u32, 1), dir.lookupSlot(1));

        // Nonaligned 2B + 5 query after large->small lifecycle
        try sess.prefill(prompt7b[0 .. 2 * B + 5]);
        try testing.expectEqual(@as(usize, 2), dir.used_slots);
        try testing.expectEqual(@as(?u32, null), dir.lookupSlot(6));
    }

    // 4. Full fidelity check under no evictions (C >= 7) on multi-layer GDN+Full-Attn model
    {
        const fixed_ids = [_]u32{ 0, 3 };
        var sess = try metal.MetalSession.init(allocator, &device, &pk, &gpu_w, .{
            .mode = .rec_gen,
            .max_context_tokens = 256,
            .sparse_recall_top_k_override = 2,
            .sparse_router_mode = .fixed_trace,
            .fixed_recall_blocks = &fixed_ids,
            .recall_repr_mode = .compressed_kv_int8,
            .recall_kv_cache_cap_mib = 16,
            .one_softmax_bg_mode = .mean,
            .capture_exact_kv_diagnostic = true,
        });
        defer sess.deinit();
        try sess.prefill(&prompt7b);
        const fid = try sess.measureRecallKvFidelityVsExactOracle(allocator);
        try testing.expectEqual(@as(usize, 2), fid.n_layers_measured);
        try testing.expect(!fid.has_non_finite);
        try testing.expect(fid.min_k_cos >= 0.999);
        try testing.expect(fid.min_v_cos >= 0.999);
        try testing.expect(fid.max_k_rel_l2 <= 0.02);
        try testing.expect(fid.max_v_rel_l2 <= 0.02);
        try testing.expectEqual(@as(u64, 0), sess.gpu_stats.compressed_kv_misses);
    }

    // 5. Prefix reuse + chunked prefill + pure-attention (non-GDN) + INT8 weights compatibility!
    {
        var pw_attn = try buildTinyModel(allocator, 2026_0505, false, 2);
        defer pw_attn.deinit();
        var gpu_w_i8 = try metal.MetalPhotonWeights.uploadFromPhotonWeights(allocator, &device, &pw_attn, .{
            .precision = .i8_row,
        });
        defer gpu_w_i8.deinit();

        const fixed_ids = [_]u32{ 0, 2 };
        var sess_a = try metal.MetalSession.init(allocator, &device, &pk, &gpu_w_i8, .{
            .mode = .rec_gen,
            .max_context_tokens = 256,
            .sparse_recall_top_k_override = 2,
            .sparse_router_mode = .fixed_trace,
            .fixed_recall_blocks = &fixed_ids,
            .recall_repr_mode = .compressed_kv_int8,
            .recall_kv_cache_cap_mib = 16,
            .one_softmax_bg_mode = .none,
            .capture_exact_kv_diagnostic = true,
        });
        defer sess_a.deinit();

        var snap: ?metal.MetalPrefixSnapshot = null;
        defer if (snap) |*s| s.deinit();

        // Prefill 4B tokens and capture aligned prefix snapshot
        try sess_a.prefillWithPrefixCache(prompt7b[0 .. 4 * B], null, 0, &snap);
        try testing.expect(snap != null);
        try testing.expectEqual(@as(?u32, 0), sess_a.compressedKvDirectory().?.lookupSlot(0));

        // Reuse prefix snapshot on a longer 7B prompt (which exceeds swa_receptive_len = 2*32+1 = 65!)
        // Must STILL capture block 0 and all blocks into compressed_kv_i8 with >=0.999 cosine & <=0.02 rel L2!
        var sess_b = try metal.MetalSession.init(allocator, &device, &pk, &gpu_w_i8, .{
            .mode = .rec_gen,
            .max_context_tokens = 256,
            .sparse_recall_top_k_override = 2,
            .sparse_router_mode = .fixed_trace,
            .fixed_recall_blocks = &fixed_ids,
            .recall_repr_mode = .compressed_kv_int8,
            .recall_kv_cache_cap_mib = 16,
            .one_softmax_bg_mode = .none,
            .capture_exact_kv_diagnostic = true,
        });
        defer sess_b.deinit();
        try sess_b.prefillWithPrefixCache(&prompt7b, &snap.?, 4 * B, null);
        try testing.expectEqual(@as(usize, 4 * B), sess_b.last_prefill_cached_tokens);
        try testing.expectEqual(@as(?u32, 0), sess_b.compressedKvDirectory().?.lookupSlot(0));
        try testing.expectEqual(@as(u64, 0), sess_b.gpu_stats.compressed_kv_misses);
        const fid_i8 = try sess_b.measureRecallKvFidelityVsExactOracle(allocator);
        try testing.expect(!fid_i8.has_non_finite);
        try testing.expect(fid_i8.min_k_cos >= 0.999);
        try testing.expect(fid_i8.min_v_cos >= 0.999);
        try testing.expect(fid_i8.max_k_rel_l2 <= 0.02);
        try testing.expect(fid_i8.max_v_rel_l2 <= 0.02);

        // Chunked prefill MUST also populate compressed_kv_i8 cleanly!
        var sess_chunk = try metal.MetalSession.init(allocator, &device, &pk, &gpu_w_i8, .{
            .mode = .rec_gen,
            .max_context_tokens = 256,
            .sparse_recall_top_k_override = 2,
            .sparse_router_mode = .lightning_indexer,
            .recall_repr_mode = .compressed_kv_int8,
            .recall_kv_cache_cap_mib = 16,
            .one_softmax_bg_mode = .none,
        });
        defer sess_chunk.deinit();
        try sess_chunk.beginChunkedPrefill(&prompt7b, null, 0, null);
        while (!(try sess_chunk.stepPrefillChunk(32))) {}
        try testing.expectEqual(@as(?u32, 0), sess_chunk.compressedKvDirectory().?.lookupSlot(0));
        try testing.expectEqual(@as(usize, 7), sess_chunk.compressedKvDirectory().?.used_slots);
    }
}
