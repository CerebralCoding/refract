const std = @import("std");
const testing = std.testing;
const refract = @import("refract");

const metal = refract.metal;
const p6r = metal.photon_router_p6;
const photon = refract.photon;
const generation = refract.generation;
const reference = refract.reference;

fn allocUpload(dev: *metal.Device, comptime T: type, data: []const T) !metal.Buffer {
    const bytes = @max(data.len * @sizeOf(T), @sizeOf(u32));
    var buf = try dev.allocShared(bytes);
    errdefer buf.deinit();
    if (data.len > 0) {
        try buf.writeSlice(T, data);
    } else {
        @memset(try buf.asBytesMut(), 0);
    }
    return buf;
}

fn maxAbsDiffF32(a: []const f32, b: []const f32) f32 {
    std.debug.assert(a.len == b.len);
    var m: f32 = 0.0;
    for (a, b) |x, y| {
        const d = @abs(x - y);
        if (d > m) m = d;
    }
    return m;
}

fn buildSyntheticHybridG4G5(
    allocator: std.mem.Allocator,
    seed: u64,
    local_swa_window: u32,
    dec_layers: usize,
) !photon.PhotonWeights {
    var rng = reference.DeterministicRng.init(seed);
    const mask_l0: u64 = photon.PhotonConfig.periodicGdnMask(dec_layers, 2);
    const cfg = try photon.PhotonConfig.initLevels(&.{ 4, 4 }, &.{ 2, 1 }, .{
        .vocab_size = 64,
        .d_0_enc = 8,
        .d_model = 32,
        .d_ff = 64,
        .n_heads = 4,
        .n_kv_heads = 2,
        .head_dim = 8,
        .enc_layers = &.{ 1, 1 },
        .dec_layers = &.{ dec_layers, 1 },
        .local_swa_window = local_swa_window,
        .sparse_recall_top_k = 3,
        .lightning_indexer_dim = 16,
        .lightning_indexer_heads = 2,
        .has_gdn_layers = true,
        .linear_num_key_heads = 2,
        .linear_num_value_heads = 2,
        .linear_key_head_dim = 8,
        .linear_value_head_dim = 8,
        .linear_conv_kernel_dim = 4,
        .enc_gdn_mask = &.{ 0, 0 },
        .dec_gdn_mask = &.{ mask_l0, 0 },
    });

    var pw = try photon.PhotonWeights.allocZeroed(allocator, cfg);
    errdefer pw.deinit();
    pw.is_synthetic_fixture = true;
    for (try pw.dec_embed.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.18);
    for (try pw.enc_embed.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.18);
    for (try pw.lm_head.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.16);
    if (pw.start_latent) |*sl| {
        for (try sl.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.12);
    }
    for (try pw.indexer_w_q.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.10);
    for (try pw.indexer_w_k.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.10);
    for (try pw.indexer_w_head.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.10);

    for (pw.levels) |*lvl| {
        switch (lvl.chunker) {
            .rmsnorm_linear => |*cw| {
                @memset(try cw.norm_weight.asSliceMut(f32), 1.0);
                for (try cw.proj_weight.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.10);
            },
            else => {},
        }
        for (try lvl.converter.weight.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.10);
        for ([_]*photon.TransformerStackWeights{ &lvl.encoder, &lvl.decoder }) |st| {
            @memset(try st.final_norm.asSliceMut(f32), 1.0);
            for (st.layers) |*layer| {
                @memset(try layer.attn_norm.asSliceMut(f32), 1.0);
                @memset(try layer.ffn_norm.asSliceMut(f32), 1.0);
                for (try layer.w_gate.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.10);
                for (try layer.w_up.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.10);
                for (try layer.w_down.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.10);
                if (layer.layer_kind == .full_attention) {
                    for (try layer.w_q.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.12);
                    for (try layer.w_k.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.12);
                    for (try layer.w_v.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.12);
                    for (try layer.w_o.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.12);
                } else if (layer.gdn) |*gw| {
                    for (try gw.in_proj_qkv.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.10);
                    for (try gw.in_proj_z.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.10);
                    for (try gw.in_proj_a.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.10);
                    for (try gw.in_proj_b.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.10);
                    for (try gw.conv1d_weight.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.12);
                    for (try gw.a_log.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.20);
                    for (try gw.dt_bias.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.15);
                    for (try gw.out_proj.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.10);
                    @memset(try gw.norm_weight.asSliceMut(f32), 1.0);
                }
            }
        }
    }
    return pw;
}

fn verifySdpaStagesGeometry(
    allocator: std.mem.Allocator,
    dev: *metal.Device,
    kernels: *const metal.PhotonKernelLib,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    seed: u64,
    extreme_logits: bool,
    equal_scores: bool,
    empty_partition: bool,
    bg_use_l0_bitset: bool,
) !void {
    var rng = reference.DeterministicRng.init(seed);
    const kv_stride = n_kv_heads * head_dim;
    const block_size: usize = 16;
    const prefix_len: usize = if (empty_partition) 0 else 2;
    const slot_cap: usize = 6;
    const chosen_k: usize = if (empty_partition) 0 else 4;
    const ring_cap: usize = 24;
    const swa_window: usize = 20;
    const start_tok_pos: usize = 35; // wraps around ring_cap=24!
    const elig_blocks: usize = if (empty_partition) 0 else 8;
    const bg_nodes_total: usize = 12;

    const q_len_pref: usize = 3;
    const q_dec = try allocator.alloc(f32, n_heads * head_dim);
    defer allocator.free(q_dec);
    const q_pref = try allocator.alloc(f32, q_len_pref * n_heads * head_dim);
    defer allocator.free(q_pref);

    const k_pref = try allocator.alloc(f32, @max(prefix_len, 1) * 4 * kv_stride);
    defer allocator.free(k_pref);
    const v_pref = try allocator.alloc(f32, @max(prefix_len, 1) * 4 * kv_stride);
    defer allocator.free(v_pref);

    const k_ckv_i8 = try allocator.alloc(i8, slot_cap * block_size * kv_stride);
    defer allocator.free(k_ckv_i8);
    const v_ckv_i8 = try allocator.alloc(i8, slot_cap * block_size * kv_stride);
    defer allocator.free(v_ckv_i8);
    const k_ckv_s = try allocator.alloc(f32, slot_cap * block_size * n_kv_heads);
    defer allocator.free(k_ckv_s);
    const v_ckv_s = try allocator.alloc(f32, slot_cap * block_size * n_kv_heads);
    defer allocator.free(v_ckv_s);

    const k_ring = try allocator.alloc(f32, ring_cap * kv_stride);
    defer allocator.free(k_ring);
    const v_ring = try allocator.alloc(f32, ring_cap * kv_stride);
    defer allocator.free(v_ring);

    const k_bg = try allocator.alloc(f32, bg_nodes_total * kv_stride);
    defer allocator.free(k_bg);
    const v_bg = try allocator.alloc(f32, bg_nodes_total * kv_stride);
    defer allocator.free(v_bg);

    for (q_dec) |*v| v.* = if (equal_scores) 0.5 else rng.nextNormal(0.7);
    for (q_pref) |*v| v.* = if (equal_scores) 0.5 else rng.nextNormal(0.7);
    for (k_pref) |*v| v.* = if (equal_scores) 0.5 else rng.nextNormal(0.7);
    for (v_pref) |*v| v.* = rng.nextNormal(0.8);
    for (k_ring) |*v| v.* = if (equal_scores) 0.5 else rng.nextNormal(0.7);
    for (v_ring) |*v| v.* = rng.nextNormal(0.8);
    for (k_bg) |*v| v.* = if (equal_scores) 0.5 else rng.nextNormal(0.7);
    for (v_bg) |*v| v.* = rng.nextNormal(0.8);

    for (k_ckv_i8, 0..) |*v, idx| v.* = if (equal_scores) 32 else @intCast(@as(i32, @intCast((idx * 37 + 11) % 241)) - 120);
    for (v_ckv_i8, 0..) |*v, idx| v.* = @intCast(@as(i32, @intCast((idx * 53 + 7) % 241)) - 120);
    for (k_ckv_s) |*v| v.* = 0.015;
    for (v_ckv_s) |*v| v.* = 0.012;

    if (extreme_logits) {
        // Inject +-1000 scale logits into prefix/ring/bg to verify exp2(-fabs(diff)) overflow/underflow safety!
        const extreme_amp: f32 = 80.0;
        for (0..n_heads * head_dim) |i| q_dec[i] = 1.0;
        for (0..q_len_pref * n_heads * head_dim) |i| q_pref[i] = 1.0;
        for (0..kv_stride) |i| {
            k_pref[i] = extreme_amp; // +large logit
            k_ring[i] = -extreme_amp; // -large logit
            k_bg[i] = extreme_amp * 0.5;
        }
    }

    // Selected slots with an INVALID_CKV_SLOT entry mixed in (partial/evicted slot safety).
    var sel_slots = [_]u32{ 0, p6r.INVALID_CKV_SLOT, 3, 5 };
    var bg_ids = [_]u32{ 0, 2, 4, 8, 9, 10 };
    // Include a masked-out (-1e30) log_w entry!
    var bg_lw = [_]f32{ 2.7725887, -1.0e30, 2.7725887, 5.5451774, 2.7725887, 2.7725887 };
    const bg_count: usize = if (empty_partition) 0 else bg_ids.len;
    const bg_l0_lw: f32 = @floatCast(@log(@as(f64, @floatFromInt(block_size))));
    var bitset = [_]u32{ 0b0000_0101 }; // blocks 0 and 2 excluded from L0 bitset
    var router_meta = [_]u32{ @intCast(chosen_k), @intCast(if (chosen_k > 0) chosen_k - 1 else 0), 0, 0, @intCast(bg_count), 0, 0, 0 };

    // 1. Decode FP64 CPU reference (skip when empty_partition has tok_keys=0? Note decode always has tok_keys>=1).
    const cpu_dec = try p6r.cpuCausalSdpaSwaCkvI8BgIndirect(
        allocator,
        q_dec,
        k_pref,
        v_pref,
        k_ckv_i8,
        v_ckv_i8,
        k_ckv_s,
        v_ckv_s,
        sel_slots[0..chosen_k],
        chosen_k,
        k_ring,
        v_ring,
        k_bg,
        v_bg,
        bg_lw[0..bg_count],
        bg_ids[0..bg_count],
        &bitset,
        prefix_len,
        elig_blocks,
        bg_count,
        bg_use_l0_bitset,
        bg_l0_lw,
        block_size,
        swa_window,
        start_tok_pos,
        ring_cap,
        n_heads,
        n_kv_heads,
        head_dim,
    );
    defer allocator.free(cpu_dec);

    var b_qd = try allocUpload(dev, f32, q_dec);
    defer b_qd.deinit();
    var b_qp = try allocUpload(dev, f32, q_pref);
    defer b_qp.deinit();
    var b_kp = try allocUpload(dev, f32, k_pref);
    defer b_kp.deinit();
    var b_vp = try allocUpload(dev, f32, v_pref);
    defer b_vp.deinit();
    var b_ki8 = try allocUpload(dev, i8, k_ckv_i8);
    defer b_ki8.deinit();
    var b_vi8 = try allocUpload(dev, i8, v_ckv_i8);
    defer b_vi8.deinit();
    var b_ks = try allocUpload(dev, f32, k_ckv_s);
    defer b_ks.deinit();
    var b_vs = try allocUpload(dev, f32, v_ckv_s);
    defer b_vs.deinit();
    var b_ss = try allocUpload(dev, u32, &sel_slots);
    defer b_ss.deinit();
    var b_rm = try allocUpload(dev, u32, &router_meta);
    defer b_rm.deinit();
    var b_kr = try allocUpload(dev, f32, k_ring);
    defer b_kr.deinit();
    var b_vr = try allocUpload(dev, f32, v_ring);
    defer b_vr.deinit();
    var b_kb = try allocUpload(dev, f32, k_bg);
    defer b_kb.deinit();
    var b_vb = try allocUpload(dev, f32, v_bg);
    defer b_vb.deinit();
    var b_blw = try allocUpload(dev, f32, &bg_lw);
    defer b_blw.deinit();
    var b_bid = try allocUpload(dev, u32, &bg_ids);
    defer b_bid.deinit();
    var b_bs = try allocUpload(dev, u32, &bitset);
    defer b_bs.deinit();

    var b_out_d = try dev.allocShared(n_heads * head_dim * @sizeOf(f32));
    defer b_out_d.deinit();
    var b_out_p = try dev.allocShared(q_len_pref * n_heads * head_dim * @sizeOf(f32));
    defer b_out_p.deinit();

    var ref_pref_s0: []f32 = &.{};
    defer if (ref_pref_s0.len > 0) allocator.free(ref_pref_s0);

    for ([_]u8{ 0, 1, 2, 3 }) |stage| {
        @memset(try b_out_d.asSliceMut(f32), 0.0);
        @memset(try b_out_p.asSliceMut(f32), 0.0);

        var cmd = try dev.beginCommandBuffer();
        defer cmd.deinit();
        {
            var enc = try cmd.beginComputeEncoder();
            defer enc.end();

            try kernels.encodeCausalSdpaSwaCkvI8BgIndirectOpt(
                &enc,
                metal.BufferSlice.whole(&b_qd),
                metal.BufferSlice.whole(&b_kp),
                metal.BufferSlice.whole(&b_vp),
                metal.BufferSlice.whole(&b_ki8),
                metal.BufferSlice.whole(&b_vi8),
                metal.BufferSlice.whole(&b_ks),
                metal.BufferSlice.whole(&b_vs),
                metal.BufferSlice.whole(&b_ss),
                metal.BufferSlice.whole(&b_rm),
                metal.BufferSlice.whole(&b_kr),
                metal.BufferSlice.whole(&b_vr),
                metal.BufferSlice.whole(&b_kb),
                metal.BufferSlice.whole(&b_vb),
                metal.BufferSlice.whole(&b_blw),
                metal.BufferSlice.whole(&b_bid),
                metal.BufferSlice.whole(&b_bs),
                metal.BufferSlice.whole(&b_out_d),
                prefix_len,
                elig_blocks,
                bg_count,
                bg_use_l0_bitset,
                !bg_use_l0_bitset,
                bg_l0_lw,
                block_size,
                swa_window,
                start_tok_pos,
                ring_cap,
                n_heads,
                n_kv_heads,
                head_dim,
                stage,
            );

            // Grouped prefill SDPA (with empty_partition testing hist_boundary > start_tok_pos => 0 keys!)
            const h_bound: usize = if (empty_partition) (start_tok_pos + q_len_pref + 4) else (start_tok_pos - swa_window);
            try kernels.encodeCausalSdpaGroupFrontierCkvI8IndirectOpt(
                &enc,
                metal.BufferSlice.whole(&b_qp),
                metal.BufferSlice.whole(&b_kp),
                metal.BufferSlice.whole(&b_vp),
                metal.BufferSlice.whole(&b_ki8),
                metal.BufferSlice.whole(&b_vi8),
                metal.BufferSlice.whole(&b_ks),
                metal.BufferSlice.whole(&b_vs),
                metal.BufferSlice.whole(&b_ss),
                metal.BufferSlice.whole(&b_rm),
                metal.BufferSlice.whole(&b_kr),
                metal.BufferSlice.whole(&b_vr),
                metal.BufferSlice.whole(&b_kb),
                metal.BufferSlice.whole(&b_vb),
                metal.BufferSlice.whole(&b_blw),
                metal.BufferSlice.whole(&b_bid),
                metal.BufferSlice.whole(&b_bs),
                metal.BufferSlice.whole(&b_out_p),
                q_len_pref,
                prefix_len,
                elig_blocks,
                bg_count,
                bg_use_l0_bitset,
                !bg_use_l0_bitset,
                bg_l0_lw,
                block_size,
                4,
                start_tok_pos / 4,
                start_tok_pos,
                h_bound,
                ring_cap,
                n_heads,
                n_kv_heads,
                head_dim,
                stage,
            );
        }
        _ = try cmd.commitAndWait(null, "p7_g5_sdpa_stage");

        const gpu_d = try b_out_d.asSliceConst(f32);
        const gpu_p = try b_out_p.asSliceConst(f32);
        for (gpu_d) |v| try testing.expect(std.math.isFinite(v));
        for (gpu_p) |v| try testing.expect(std.math.isFinite(v));

        const err_d = maxAbsDiffF32(cpu_dec, gpu_d);
        try testing.expect(err_d <= 2.0e-4);

        if (stage == 0) {
            ref_pref_s0 = try allocator.dupe(f32, gpu_p);
            if (empty_partition) {
                for (gpu_p) |v| try testing.expectEqual(@as(f32, 0.0), v);
            }
        } else {
            const err_p = maxAbsDiffF32(ref_pref_s0, gpu_p);
            try testing.expect(err_p <= 2.0e-4);
        }
    }
}

test "P7-G5-sdpa-stages-0-1-2-3-parity-and-edge-cases" {
    const allocator = testing.allocator;
    var dev = try metal.Device.initDefault();
    defer dev.deinit();
    const leak_before = dev.accounting.live_buffer_count;

    {
        var kernels = try metal.PhotonKernelLib.init(&dev);
        defer kernels.deinit();

        // 1. Qwen3.8-27B GQA-6 geometry (head_dim=256, n_heads=12, n_kv_heads=2) — indexed BG + L0 bitset BG
        try verifySdpaStagesGeometry(allocator, &dev, &kernels, 12, 2, 256, 0x7501_0001, false, false, false, false);
        try verifySdpaStagesGeometry(allocator, &dev, &kernels, 12, 2, 256, 0x7501_0002, false, false, false, true);
        // 2. Extreme logits (+-1000 scale), all-equal ties, and empty partitions on GQA-6 head_dim=256
        try verifySdpaStagesGeometry(allocator, &dev, &kernels, 12, 2, 256, 0x7501_0003, true, false, false, false);
        try verifySdpaStagesGeometry(allocator, &dev, &kernels, 12, 2, 256, 0x7501_0004, false, true, false, false);
        try verifySdpaStagesGeometry(allocator, &dev, &kernels, 12, 2, 256, 0x7501_0005, false, false, true, false);
        // 3. Non-6 GQA<=8 (GQA=4, head_dim=256 -> template<8u>)
        try verifySdpaStagesGeometry(allocator, &dev, &kernels, 8, 2, 256, 0x7501_0006, false, false, false, false);
        // 4. Automatic Stage 3 -> Stage 2 fallback on head_dim != 256 (vec4 head_dim=32 & scalar head_dim=10)
        try verifySdpaStagesGeometry(allocator, &dev, &kernels, 12, 2, 32, 0x7501_0007, false, false, false, false);
        try verifySdpaStagesGeometry(allocator, &dev, &kernels, 4, 2, 10, 0x7501_0008, false, false, false, false);
    }

    try testing.expectEqual(leak_before, dev.accounting.live_buffer_count);
}

fn verifyDisjointBgCoverAndWeight(
    allocator: std.mem.Allocator,
    ids: []const u32,
    log_w: []const f32,
    elig_blocks: usize,
    recalled_blocks: []const u32,
    l1_base: usize,
    l2_base: usize,
    l3_base: usize,
    expected_total_weight: f64,
) !void {
    const cov = try allocator.alloc(u32, elig_blocks);
    defer allocator.free(cov);
    @memset(cov, 0);
    for (recalled_blocks) |b| {
        if (b < elig_blocks) cov[b] += 1;
    }

    var total_w: f64 = 0.0;
    for (ids, log_w) |nid, lw| {
        try testing.expect(std.math.isFinite(lw));
        total_w += @exp(@as(f64, lw));
        var lo: usize = 0;
        var span: usize = 1;
        if (l3_base > 0 and nid >= l3_base) {
            lo = (@as(usize, nid) - l3_base) << 12;
            span = 4096;
        } else if (l2_base > 0 and nid >= l2_base) {
            lo = (@as(usize, nid) - l2_base) << 8;
            span = 256;
        } else if (l1_base > 0 and nid >= l1_base) {
            lo = (@as(usize, nid) - l1_base) << 4;
            span = 16;
        } else {
            lo = nid;
            span = 1;
        }
        try testing.expect(lo + span <= elig_blocks);
        for (lo .. lo + span) |b| {
            cov[b] += 1;
        }
    }
    for (cov) |c| {
        try testing.expectEqual(@as(u32, 1), c); // Strictly disjoint & complete (0 gaps, 0 duplicates!)
    }
    const rel_err = @abs(total_w - expected_total_weight) / @max(expected_total_weight, 1.0);
    try testing.expect(rel_err <= 1.0e-4);
}

test "P7-G4-bg-expand-cover-preservation-and-cpu-metal-parity" {
    const allocator = testing.allocator;
    var dev = try metal.Device.initDefault();
    defer dev.deinit();
    const leak_before = dev.accounting.live_buffer_count;

    {
        var kernels = try metal.PhotonKernelLib.init(&dev);
        defer kernels.deinit();

        // 512 eligible L0 blocks (2 L2 parents: L2=0 has recalled block 3 -> descends; L2=1 is intact coarse!).
        const elig_blocks: usize = 512;
        const l1_base: usize = elig_blocks; // 512 .. 543 (32 L1 nodes)
        const l2_base: usize = l1_base + 32; // 544 .. 545 (2 L2 nodes)
        const l3_base: usize = 0;
        const block_size: usize = 16;
        const log_l0: f32 = @floatCast(@log(@as(f64, @floatFromInt(block_size))));
        const log_l1: f32 = log_l0 + 2.7725887222;
        const log_l2: f32 = log_l0 + 5.5451774445;

        // Build initial disjoint frontier: L0 blocks 0..15 skipping block 3 (15 L0 nodes) + L1 nodes 1..15 (15 L1 nodes) + L2 node 1 (1 L2 node) = 31 nodes.
        const recalled = [_]u32{3};
        var init_ids: [31]u32 = undefined;
        var init_lw: [31]f32 = undefined;
        var n_init: usize = 0;
        for (0..16) |b| {
            if (b == 3) continue;
            init_ids[n_init] = @intCast(b);
            init_lw[n_init] = log_l0;
            n_init += 1;
        }
        for (1..16) |g1| {
            init_ids[n_init] = @intCast(l1_base + g1);
            init_lw[n_init] = log_l1;
            n_init += 1;
        }
        init_ids[n_init] = @intCast(l2_base + 1);
        init_lw[n_init] = log_l2;
        n_init += 1;
        try testing.expectEqual(@as(usize, 31), n_init);

        // Construct Stage-1 block scores with sharp spikes inside L2=1 (at block 300 -> L1 child 18 -> sharp L2 variance)
        // and inside L1=5 (at block 82 -> sharp L1 variance), while other coarse nodes are flat 0.01!
        var block_scores: [elig_blocks]f32 = @splat(0.01);
        block_scores[300] = 0.95; // inside L2=1 (blocks 256..511), L1=18 (blocks 288..303)
        block_scores[82] = 0.70; // inside L1=5 (blocks 80..95)
        block_scores[160] = 0.40; // inside L1=10 (blocks 160..175)

        const expected_total_w: f64 = @as(f64, @floatFromInt((elig_blocks - recalled.len) * block_size));
        const cap_cases = [_]struct { cap: usize, budget: usize }{
            .{ .cap = 128, .budget = 0 },
            .{ .cap = 128, .budget = 14 }, // < 15 => no-op
            .{ .cap = 128, .budget = 15 }, // 1 expansion (L2=1 -> 16 L1 children!)
            .{ .cap = 128, .budget = 45 }, // 3 expansions (L2=1, then L1=18, then L1=5!)
            .{ .cap = 50, .budget = 1000 }, // tight cap: only 1 expansion fits (31+15=46 <= 50; 46+15=61 > 50 => parent intact!)
        };

        var b_scores = try allocUpload(&dev, f32, &block_scores);
        defer b_scores.deinit();

        for (cap_cases) |tc| {
            var cpu_ids = try allocator.alloc(u32, tc.cap);
            defer allocator.free(cpu_ids);
            var cpu_lw = try allocator.alloc(f32, tc.cap);
            defer allocator.free(cpu_lw);
            @memset(cpu_ids, 0);
            @memset(cpu_lw, 0.0);
            @memcpy(cpu_ids[0..n_init], &init_ids);
            @memcpy(cpu_lw[0..n_init], &init_lw);

            const cpu_cnt = p6r.cpuExpandBgFrontier(
                &block_scores,
                cpu_ids,
                cpu_lw,
                n_init,
                elig_blocks,
                l1_base,
                l2_base,
                l3_base,
                tc.cap,
                tc.budget,
            );

            var gpu_ids_buf = try dev.allocShared(tc.cap * @sizeOf(u32));
            defer gpu_ids_buf.deinit();
            var gpu_lw_buf = try dev.allocShared(tc.cap * @sizeOf(f32));
            defer gpu_lw_buf.deinit();
            @memcpy((try gpu_ids_buf.asSliceMut(u32))[0..n_init], &init_ids);
            @memcpy((try gpu_lw_buf.asSliceMut(f32))[0..n_init], &init_lw);

            var meta_init = [_]u32{ 1, 1, 0, 0, @intCast(n_init), @intCast(n_init), 1, 0 };
            var meta_buf = try allocUpload(&dev, u32, &meta_init);
            defer meta_buf.deinit();

            var cmd = try dev.beginCommandBuffer();
            defer cmd.deinit();
            {
                var enc = try cmd.beginComputeEncoder();
                defer enc.end();
                try kernels.encodeP6ExpandBgFrontier(
                    &enc,
                    metal.BufferSlice.whole(&b_scores),
                    metal.BufferSlice.whole(&gpu_ids_buf),
                    metal.BufferSlice.whole(&gpu_lw_buf),
                    metal.BufferSlice.whole(&meta_buf),
                    elig_blocks,
                    l1_base,
                    l2_base,
                    l3_base,
                    tc.cap,
                    tc.budget,
                );
            }
            _ = try cmd.commitAndWait(null, "p7_g4_bg_expand");

            const meta_out = try meta_buf.asSliceConst(u32);
            const gpu_cnt: usize = meta_out[4];
            try testing.expectEqual(cpu_cnt, gpu_cnt);
            try testing.expectEqual(@as(u32, @intCast(gpu_cnt)), meta_out[5]);
            try testing.expect(gpu_cnt <= tc.cap);

            const gpu_ids = (try gpu_ids_buf.asSliceConst(u32))[0..gpu_cnt];
            const gpu_lw = (try gpu_lw_buf.asSliceConst(f32))[0..gpu_cnt];
            try testing.expectEqualSlices(u32, cpu_ids[0..cpu_cnt], gpu_ids);
            for (0..gpu_cnt) |i| {
                try testing.expectApproxEqAbs(cpu_lw[i], gpu_lw[i], 1e-6);
            }

            // Hard invariant: strict disjoint cover + exact total token weight conservation!
            try verifyDisjointBgCoverAndWeight(
                allocator,
                gpu_ids,
                gpu_lw,
                elig_blocks,
                &recalled,
                l1_base,
                l2_base,
                l3_base,
                expected_total_w,
            );
        }
    }

    try testing.expectEqual(leak_before, dev.accounting.live_buffer_count);
}

test "P7-G4-G5-streaming-chunking-suffix-invariance-and-stage-profiler" {
    const allocator = testing.allocator;
    var dev = try metal.Device.initDefault();
    defer dev.deinit();
    const leak_before = dev.accounting.live_buffer_count;

    {
        var kernels = try metal.PhotonKernelLib.init(&dev);
        defer kernels.deinit();

        var pw = try buildSyntheticHybridG4G5(allocator, 2026_7450, 32, 4);
        defer pw.deinit();
        var gpu_w = try metal.MetalPhotonWeights.uploadFromPhotonWeights(allocator, &dev, &pw, .{ .storage_mode = .shared });
        defer gpu_w.deinit();

        const base_cfg = generation.SessionConfig{
            .mode = .hier_gen,
            .max_context_tokens = 384,
            .one_softmax_bg_mode = .hier_adaptive,
            .sparse_router_mode = .p6_g2b_ckv_i8,
            .recall_repr_mode = .compressed_kv_int8,
            .phase5_prefill_mode = .causal_group_frontier,
            .prefill_group_q = 16,
            .p5_pin_sink_blocks = 1,
            .p6_router_subblock_count = 2,
            .p6_router_shortlist_alpha = 4,
            .p6_router_sticky_beta = 0.15,
            .p6_router_xlayer_alpha = 0.25,
            .p6_shortlist_resident_backfill = true,
            .p6_norm_resident_only = true,
            .p6_retention_policy = .normalized_all_layer_salience,
            .p6_bg_expand_budget = 60,
            .p7_sdpa_opt_stage = 3,
        };

        var prompt: [192]u32 = undefined;
        for (0..prompt.len) |i| prompt[i] = @intCast((i * 19 + 7) % 64);

        // 1. Monolithic reference prefill
        var sess_mono = try metal.MetalSession.initWithCompressedKvByteCap(allocator, &dev, &kernels, &gpu_w, base_cfg, 256 * 1024);
        defer sess_mono.deinit();
        try sess_mono.prefill(&prompt);
        const mono_logits = try allocator.dupe(f32, try sess_mono.nextLogits());
        defer allocator.free(mono_logits);
        const mono_prof = sess_mono.prefillProfile();
        // Profiler disabled by default => all 8 stage buckets MUST stay 0!
        try testing.expectEqual(@as(u64, 0), mono_prof.stage_lower_enc_proj_ns);
        try testing.expectEqual(@as(u64, 0), mono_prof.stage_gdn_layers_ns);
        try testing.expectEqual(@as(u64, 0), mono_prof.stage_p6_sdpa_frontier_ns);

        // 2. Non-aligned streaming chunking (1, 15, 16, 17, 63, 64, 65) via appendTokens!
        const chunk_sizes = [_]usize{ 1, 15, 16, 17, 63, 64, 65 };
        var sess_stream = try metal.MetalSession.initWithCompressedKvByteCap(allocator, &dev, &kernels, &gpu_w, base_cfg, 256 * 1024);
        defer sess_stream.deinit();

        for (chunk_sizes) |cs| {
            try sess_stream.reset();
            var off: usize = 0;
            const first = @min(cs, prompt.len);
            try sess_stream.prefill(prompt[0..first]);
            off = first;
            while (off < prompt.len) {
                const take = @min(cs, prompt.len - off);
                try sess_stream.appendTokens(prompt[off .. off + take]);
                off += take;
            }
            const st_logits = try sess_stream.nextLogits();
            const diff = maxAbsDiffF32(mono_logits, st_logits);
            try testing.expect(diff <= 2.0e-4);
        }

        // 3. Causal suffix-invariance: prefix A (128 tokens) alone vs A || B1 vs A || B2 at pos 127!
        try sess_mono.reset();
        try sess_mono.prefill(prompt[0..128]);
        const prefix_logits = try allocator.dupe(f32, try sess_mono.nextLogits());
        defer allocator.free(prefix_logits);

        var prompt_b2: [192]u32 = prompt;
        for (128..prompt_b2.len) |i| {
            prompt_b2[i] = @intCast((prompt[i] + 17) % 64);
        }

        var sess_b1 = try metal.MetalSession.initWithCompressedKvByteCap(allocator, &dev, &kernels, &gpu_w, base_cfg, 256 * 1024);
        defer sess_b1.deinit();
        var sess_b2 = try metal.MetalSession.initWithCompressedKvByteCap(allocator, &dev, &kernels, &gpu_w, base_cfg, 256 * 1024);
        defer sess_b2.deinit();

        try sess_b1.beginChunkedPrefill(prompt[0..192], null, 0, null);
        try sess_b2.beginChunkedPrefill(prompt_b2[0..192], null, 0, null);
        // Step exactly 128 tokens (prefix A) while distinct suffixes B1 vs B2 sit in pending buffers.
        var stepped: usize = 0;
        while (stepped < 128) {
            const done1 = try sess_b1.stepPrefillChunk(32);
            const done2 = try sess_b2.stepPrefillChunk(32);
            try testing.expect(!done1);
            try testing.expect(!done2);
            stepped += 32;
        }
        // Full GPU causal state (every GDN layer conv/SSM state + every full-attn layer SWA KV ring)
        // after stepping prefix A MUST be invariant to pending suffixes B1 vs B2 and match standalone prefill(A)!
        var checked_full_layers: usize = 0;
        var checked_gdn_layers: usize = 0;
        for (0..pw.config.decLayersAt(0)) |layer_idx| {
            if (pw.config.decLayerIsGdn(0, layer_idx)) {
                checked_gdn_layers += 1;
                var g_ref = try sess_mono.readSwaGdnLayerState(allocator, layer_idx);
                defer g_ref.deinit();
                var g_b1 = try sess_b1.readSwaGdnLayerState(allocator, layer_idx);
                defer g_b1.deinit();
                var g_b2 = try sess_b2.readSwaGdnLayerState(allocator, layer_idx);
                defer g_b2.deinit();
                try testing.expect(maxAbsDiffF32(g_ref.conv_state, g_b1.conv_state) <= 1.0e-5);
                try testing.expect(maxAbsDiffF32(g_ref.ssm_state, g_b1.ssm_state) <= 1.0e-5);
                try testing.expect(maxAbsDiffF32(g_b1.conv_state, g_b2.conv_state) == 0.0);
                try testing.expect(maxAbsDiffF32(g_b1.ssm_state, g_b2.ssm_state) == 0.0);
            } else {
                checked_full_layers += 1;
                var snap_ref = try sess_mono.readSwaRingKvLayer(allocator, layer_idx);
                defer snap_ref.deinit();
                var snap_b1 = try sess_b1.readSwaRingKvLayer(allocator, layer_idx);
                defer snap_b1.deinit();
                var snap_b2 = try sess_b2.readSwaRingKvLayer(allocator, layer_idx);
                defer snap_b2.deinit();
                try testing.expectEqual(snap_ref.start_pos, snap_b1.start_pos);
                try testing.expectEqual(snap_ref.count, snap_b1.count);
                try testing.expectEqual(snap_ref.start_pos, snap_b2.start_pos);
                try testing.expectEqual(snap_ref.count, snap_b2.count);
                try testing.expect(maxAbsDiffF32(snap_ref.k, snap_b1.k) <= 1.0e-5);
                try testing.expect(maxAbsDiffF32(snap_ref.v, snap_b1.v) <= 1.0e-5);
                try testing.expect(maxAbsDiffF32(snap_b1.k, snap_b2.k) == 0.0);
                try testing.expect(maxAbsDiffF32(snap_b1.v, snap_b2.v) == 0.0);
            }
        }
        try testing.expect(checked_full_layers > 0);
        try testing.expect(checked_gdn_layers > 0);
        // Finish B1 and B2: B1 MUST match monolithic prompt logits, and B2 MUST diverge (non-vacuous suffix test).
        while (!(try sess_b1.stepPrefillChunk(32))) {}
        while (!(try sess_b2.stepPrefillChunk(32))) {}
        const b1_logits = try sess_b1.nextLogits();
        const b2_logits = try sess_b2.nextLogits();
        try testing.expect(maxAbsDiffF32(mono_logits, b1_logits) <= 2.0e-4);
        try testing.expect(maxAbsDiffF32(b1_logits, b2_logits) > 1.0e-3);

        // Also verify non-aligned chunked prefill of standalone prefix A matches prefill(A).
        try sess_b1.reset();
        try sess_b1.beginChunkedPrefill(prompt[0..128], null, 0, null);
        while (!(try sess_b1.stepPrefillChunk(17))) {}
        try testing.expect(maxAbsDiffF32(prefix_logits, try sess_b1.nextLogits()) <= 2.0e-4);

        // 4. Opt-in 8-bucket prefill stage profiler (`p7_profile_prefill_stages = true`):
        //    Populates GPU stage buckets > 0 and preserves exact numerical parity with unprofiled run!
        var prof_cfg = base_cfg;
        prof_cfg.p7_profile_prefill_stages = true;
        var sess_prof = try metal.MetalSession.initWithCompressedKvByteCap(allocator, &dev, &kernels, &gpu_w, prof_cfg, 256 * 1024);
        defer sess_prof.deinit();
        try sess_prof.prefill(&prompt);
        const prof_logits = try sess_prof.nextLogits();
        try testing.expect(maxAbsDiffF32(mono_logits, prof_logits) <= 2.0e-4);

        const pf = sess_prof.prefillProfile();
        try testing.expect(pf.stage_lower_enc_proj_ns > 0);
        try testing.expect(pf.stage_gdn_layers_ns > 0);
        try testing.expect(pf.stage_p6_stage1_extrema_shortlist_ns > 0);
        try testing.expect(pf.stage_p6_stage2_score_ns > 0);
        try testing.expect(pf.stage_p6_submod_select_bg_emit_ns > 0);
        try testing.expect(pf.stage_p6_sdpa_frontier_ns > 0);
        try testing.expect(pf.stage_block_commit_summary_quant_ns > 0);
        try testing.expect(pf.stage_cache_dir_blits_sync_ns > 0);
    }

    try testing.expectEqual(leak_before, dev.accounting.live_buffer_count);
}
