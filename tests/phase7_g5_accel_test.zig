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

fn cpuEmitDisjointHierBgRef(
    res_blks: []const u32,
    elig_blocks: usize,
    l1_base: usize,
    l2_base: usize,
    l3_base: usize,
    log_l0: f32,
    out_ids: []u32,
    out_lw: []f32,
) usize {
    if (elig_blocks == 0) return 0;
    const log_l1: f32 = log_l0 + 2.7725887222;
    const log_l2: f32 = log_l0 + 5.5451774445;
    const log_l3: f32 = log_l0 + 8.3177661667;
    const hasRes = struct {
        fn f(blks: []const u32, lo: usize, hi: usize) bool {
            for (blks) |b| {
                if (b >= lo and b < hi) return true;
            }
            return false;
        }
    }.f;

    var cnt: usize = 0;
    const n_l3 = (elig_blocks + 4095) >> 12;
    for (0..n_l3) |g3| {
        const lo3 = g3 << 12;
        const hi3 = lo3 + 4096;
        if (l3_base > 0 and hi3 <= elig_blocks and !hasRes(res_blks, lo3, hi3)) {
            if (cnt < out_ids.len) {
                out_ids[cnt] = @intCast(l3_base + g3);
                out_lw[cnt] = log_l3;
                cnt += 1;
            }
            continue;
        }
        for (0..16) |s2| {
            const g2 = (g3 << 4) + s2;
            const lo2 = g2 << 8;
            if (lo2 >= elig_blocks) break;
            const hi2 = lo2 + 256;
            if (l2_base > 0 and hi2 <= elig_blocks and !hasRes(res_blks, lo2, hi2)) {
                if (cnt < out_ids.len) {
                    out_ids[cnt] = @intCast(l2_base + g2);
                    out_lw[cnt] = log_l2;
                    cnt += 1;
                }
                continue;
            }
            for (0..16) |s1| {
                const g1 = (g2 << 4) + s1;
                const lo1 = g1 << 4;
                if (lo1 >= elig_blocks) break;
                const hi1 = lo1 + 16;
                if (l1_base > 0 and hi1 <= elig_blocks and !hasRes(res_blks, lo1, hi1)) {
                    if (cnt < out_ids.len) {
                        out_ids[cnt] = @intCast(l1_base + g1);
                        out_lw[cnt] = log_l1;
                        cnt += 1;
                    }
                    continue;
                }
                const b_end = @min(hi1, elig_blocks);
                for (lo1..b_end) |b| {
                    if (hasRes(res_blks, b, b + 1)) continue;
                    if (cnt < out_ids.len) {
                        out_ids[cnt] = @intCast(b);
                        out_lw[cnt] = log_l0;
                        cnt += 1;
                    }
                }
            }
        }
    }
    return cnt;
}

fn buildSyntheticHybridG52(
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
    for (try pw.dec_embed.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.16);
    for (try pw.enc_embed.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.16);
    for (try pw.lm_head.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.14);
    if (pw.start_latent) |*sl| {
        for (try sl.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.12);
    }
    for (try pw.indexer_w_q.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.10);
    for (try pw.indexer_w_k.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.10);
    for (try pw.indexer_w_head.asSliceMut(f32)) |*v| v.* = 0.5;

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
            for (st.layers) |*ly| {
                @memset(try ly.attn_norm.asSliceMut(f32), 1.0);
                @memset(try ly.ffn_norm.asSliceMut(f32), 1.0);
                for (try ly.w_gate.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.08);
                for (try ly.w_up.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.08);
                for (try ly.w_down.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.08);
                if (ly.layer_kind == .full_attention) {
                    for (try ly.w_q.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.10);
                    for (try ly.w_k.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.10);
                    for (try ly.w_v.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.10);
                    for (try ly.w_o.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.10);
                } else if (ly.gdn) |*gw| {
                    for (try gw.in_proj_qkv.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.08);
                    for (try gw.in_proj_z.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.08);
                    for (try gw.in_proj_a.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.08);
                    for (try gw.in_proj_b.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.08);
                    for (try gw.conv1d_weight.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.08);
                    for (try gw.out_proj.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.08);
                    @memset(try gw.norm_weight.asSliceMut(f32), 1.0);
                }
            }
        }
    }
    return pw;
}

test "P7-G5-accel-fast-prefill-and-qtile-256-512-parity" {
    const allocator = testing.allocator;
    var dev = try metal.Device.initDefault();
    defer dev.deinit();
    const leak_before = dev.accounting.live_buffer_count;

    {
        var kernels = try metal.PhotonKernelLib.init(&dev);
        defer kernels.deinit();

        var pw = try buildSyntheticHybridG52(allocator, 2026_7520, 512, 4);
        defer pw.deinit();
        var gpu_w = try metal.MetalPhotonWeights.uploadFromPhotonWeights(allocator, &dev, &pw, .{ .storage_mode = .shared });
        defer gpu_w.deinit();

        var prompt: [640]u32 = undefined;
        for (0..prompt.len) |i| prompt[i] = @intCast((i * 17 + 5) % 64);

        const base_cfg = generation.SessionConfig{
            .mode = .hier_gen,
            .max_context_tokens = 1024,
            .one_softmax_bg_mode = .hier_adaptive,
            .sparse_router_mode = .p6_g2b_ckv_i8,
            .recall_repr_mode = .compressed_kv_int8,
            .phase5_prefill_mode = .causal_group_frontier,
            .prefill_group_q = 64,
            .p6_prefill_route_q = 16,
            .p5_pin_sink_blocks = 1,
            .p6_router_subblock_count = 2,
            .p6_router_shortlist_alpha = 4,
            .p6_router_sticky_beta = 0.15,
            .p6_router_xlayer_alpha = 0.25,
            .p6_shortlist_resident_backfill = true,
            .p6_norm_resident_only = true,
            .p6_retention_policy = .normalized_all_layer_salience,
            .p6_bg_expand_budget = 40,
            .p7_sdpa_opt_stage = 3,
            .p7_fast_prefill = false,
        };

        // 1. Baseline: Q_tile=64, Q_route=16, p7_fast_prefill=false
        var sess_base = try metal.MetalSession.initWithCompressedKvByteCap(allocator, &dev, &kernels, &gpu_w, base_cfg, 256 * 1024);
        defer sess_base.deinit();
        try sess_base.prefill(&prompt);
        const base_logits = try allocator.dupe(f32, try sess_base.nextLogits());
        defer allocator.free(base_logits);
        const base_active = try allocator.dupe(u32, sess_base.activeRecallBlocks());
        defer allocator.free(base_active);
        _ = try sess_base.stepForcedToken(11);
        _ = try sess_base.stepForcedToken(23);
        const base_dec_logits = try allocator.dupe(f32, try sess_base.nextLogits());
        defer allocator.free(base_dec_logits);

        // 2. Verify p7_fast_prefill=true at Q_tile=64, 256, and 512 (keeping Q_route=16)!
        const q_tiles = [_]u32{ 64, 256, 512 };
        for (q_tiles) |qt| {
            var cfg_fast = base_cfg;
            cfg_fast.p7_fast_prefill = true;
            cfg_fast.prefill_group_q = qt;

            var sess_fast = try metal.MetalSession.initWithCompressedKvByteCap(allocator, &dev, &kernels, &gpu_w, cfg_fast, 256 * 1024);
            defer sess_fast.deinit();
            try sess_fast.prefill(&prompt);
            const fast_logits = try sess_fast.nextLogits();
            try testing.expect(maxAbsDiffF32(base_logits, fast_logits) <= 2.0e-4);
            try testing.expectEqualSlices(u32, base_active, sess_fast.activeRecallBlocks());

            _ = try sess_fast.stepForcedToken(11);
            _ = try sess_fast.stepForcedToken(23);
            const fast_dec_logits = try sess_fast.nextLogits();
            try testing.expect(maxAbsDiffF32(base_dec_logits, fast_dec_logits) <= 2.0e-4);

            // Also verify non-aligned appendTokens after Q_tile=512 prefill stays finite & clean!
            if (qt == 512) {
                try sess_fast.appendTokens(prompt[0..17]);
                _ = try sess_fast.stepForcedToken(7);
                for (try sess_fast.nextLogits()) |v| try testing.expect(std.math.isFinite(v));
            }
        }
    }

    try testing.expectEqual(leak_before, dev.accounting.live_buffer_count);
}

test "P7-G5-accel-submodular-f16-sram-and-cursor-bg-emit-parity" {
    const allocator = testing.allocator;
    var dev = try metal.Device.initDefault();
    defer dev.deinit();
    const leak_before = dev.accounting.live_buffer_count;

    {
        var kernels = try metal.PhotonKernelLib.init(&dev);
        defer kernels.deinit();

        const Case = struct {
            elig_blocks: usize,
            sl_cnt: usize,
            n_heads: usize,
            k_max: usize,
            sticky_tol: f32,
        };
        // Case 1 exercises tg_probs.f32 (sl_cnt <= 128); Case 2 exercises tg_probs.f16 (128 < sl_cnt <= 256)
        // AND L3/L2/L1/L0 sorted-cursor p6_emit_disjoint_hier_bg across 5,000 blocks!
        const cases = [_]Case{
            .{ .elig_blocks = 300, .sl_cnt = 96, .n_heads = 24, .k_max = 32, .sticky_tol = 1.0e-5 },
            .{ .elig_blocks = 5000, .sl_cnt = 200, .n_heads = 24, .k_max = 32, .sticky_tol = 1.5e-3 },
        };

        for (cases, 0..) |tc, ci| {
            var rng = reference.DeterministicRng.init(0x7521_0000 + ci);
            const stride: usize = 256;
            const scores = try allocator.alloc(f32, tc.n_heads * stride);
            defer allocator.free(scores);
            @memset(scores, -1.0e20);

            const sl_blks = try allocator.alloc(u32, stride);
            defer allocator.free(sl_blks);
            const sl_slots = try allocator.alloc(u32, stride);
            defer allocator.free(sl_slots);
            @memset(sl_blks, 0);
            @memset(sl_slots, p6r.INVALID_CKV_SLOT);

            // Deterministic distinct blocks spanning [0 .. elig_blocks), with partial evictions (~25%).
            const step = @max(tc.elig_blocks / tc.sl_cnt, 1);
            for (0..tc.sl_cnt) |j| {
                const blk: u32 = if (j == 0) 0 else @intCast(@min(j * step + (j % 3), tc.elig_blocks - 1));
                sl_blks[j] = blk;
                sl_slots[j] = if (j == 0 or (j % 4) != 3) @intCast(j) else p6r.INVALID_CKV_SLOT;
            }
            // Well-separated deterministic head scores so FP16 TG-SRAM probabilities preserve exact greedy order.
            for (0..tc.n_heads) |h| {
                for (0..tc.sl_cnt) |j| {
                    const rank_bias: f32 = if (j < 40) @as(f32, @floatFromInt(40 - j)) * 0.22 else -2.0;
                    scores[h * stride + j] = rank_bias + rng.nextNormal(0.15);
                }
            }

            const sticky_cpu = try allocator.alloc(f32, tc.elig_blocks);
            defer allocator.free(sticky_cpu);
            const xlayer_cpu = try allocator.alloc(f32, tc.elig_blocks);
            defer allocator.free(xlayer_cpu);
            for (0..tc.elig_blocks) |b| {
                sticky_cpu[b] = @as(f32, @floatFromInt((b * 13) % 19)) / 40.0;
                xlayer_cpu[b] = @as(f32, @floatFromInt((b * 7) % 17)) / 40.0;
            }

            const l1_base: usize = tc.elig_blocks;
            const n_l1: usize = (tc.elig_blocks + 15) / 16;
            const l2_base: usize = l1_base + n_l1;
            const n_l2: usize = (tc.elig_blocks + 255) / 256;
            const l3_base: usize = l2_base + n_l2;
            const log_l0: f32 = @floatCast(@log(@as(f64, 16.0)));
            const bg_cap: usize = 2048;

            const rcfg = p6r.RouterP6Config{
                .k_min = tc.k_max,
                .k_max = tc.k_max,
                .pin_sink_blocks = 1,
                .require_resident_for_exact = true,
                .stage2_inv_temp = 1.0,
                .submodular_tau = 0.75,
                .adaptive_coverage_threshold = 0.0,
                .sticky_gamma = 0.85,
                .sticky_beta = 0.15,
                .xlayer_alpha = 0.25,
                .norm_resident_only = true,
                .sticky_resident_only = false,
            };

            var cpu_sel_b: [64]u32 = @splat(0);
            var cpu_sel_s: [64]u32 = @splat(p6r.INVALID_CKV_SLOT);
            const cpu_res = try p6r.cpuSelectSubmodularTopKStickyXlayer(
                allocator,
                scores,
                sl_blks[0..tc.sl_cnt],
                sl_slots[0..tc.sl_cnt],
                tc.sl_cnt,
                stride,
                tc.elig_blocks,
                tc.n_heads,
                null,
                sticky_cpu,
                xlayer_cpu,
                true,
                rcfg,
                cpu_sel_b[0..tc.k_max],
                cpu_sel_s[0..tc.k_max],
                null,
            );

            var b_scores = try allocUpload(&dev, f32, scores);
            defer b_scores.deinit();
            var b_sl_b = try allocUpload(&dev, u32, sl_blks);
            defer b_sl_b.deinit();
            var b_sl_s = try allocUpload(&dev, u32, sl_slots);
            defer b_sl_s.deinit();
            var b_sl_cnt = try allocUpload(&dev, u32, &.{@intCast(tc.sl_cnt)});
            defer b_sl_cnt.deinit();
            var b_dummy = try allocUpload(&dev, f32, &.{1.0});
            defer b_dummy.deinit();
            var b_sel_b = try dev.allocShared(64 * @sizeOf(u32));
            defer b_sel_b.deinit();
            var b_sel_s = try dev.allocShared(64 * @sizeOf(u32));
            defer b_sel_s.deinit();
            var b_meta = try dev.allocShared(64 * @sizeOf(u32));
            defer b_meta.deinit();
            @memset(try b_meta.asSliceMut(u32), 0);
            const bitset_words = (tc.elig_blocks + 31) / 32;
            var b_bitset = try dev.allocShared(bitset_words * @sizeOf(u32));
            defer b_bitset.deinit();
            const sticky_init = try allocator.alloc(f32, tc.elig_blocks);
            defer allocator.free(sticky_init);
            const xlayer_init = try allocator.alloc(f32, tc.elig_blocks);
            defer allocator.free(xlayer_init);
            for (0..tc.elig_blocks) |b| {
                sticky_init[b] = @as(f32, @floatFromInt((b * 13) % 19)) / 40.0;
                xlayer_init[b] = @as(f32, @floatFromInt((b * 7) % 17)) / 40.0;
            }
            var b_sticky = try allocUpload(&dev, f32, sticky_init);
            defer b_sticky.deinit();
            var b_xlayer = try allocUpload(&dev, f32, xlayer_init);
            defer b_xlayer.deinit();
            var b_bg_ids = try dev.allocShared(bg_cap * @sizeOf(u32));
            defer b_bg_ids.deinit();
            var b_bg_lw = try dev.allocShared(bg_cap * @sizeOf(f32));
            defer b_bg_lw.deinit();

            var cmd = try dev.beginCommandBuffer();
            defer cmd.deinit();
            {
                var enc = try cmd.beginComputeEncoder();
                defer enc.end();
                try kernels.encodeP6SelectSubmodularTopKFullXlayerG3(
                    &enc,
                    metal.BufferSlice.whole(&b_scores),
                    metal.BufferSlice.whole(&b_sl_b),
                    metal.BufferSlice.whole(&b_sl_s),
                    metal.BufferSlice.whole(&b_sl_cnt),
                    metal.BufferSlice.whole(&b_dummy),
                    metal.BufferSlice.whole(&b_sel_b),
                    metal.BufferSlice.whole(&b_sel_s),
                    metal.BufferSlice.whole(&b_meta),
                    metal.BufferSlice.whole(&b_bitset),
                    metal.BufferSlice.whole(&b_sticky),
                    metal.BufferSlice.whole(&b_bg_ids),
                    metal.BufferSlice.whole(&b_bg_lw),
                    metal.BufferSlice.whole(&b_xlayer),
                    tc.elig_blocks,
                    stride,
                    tc.n_heads,
                    tc.k_max,
                    tc.k_max,
                    1,
                    false,
                    true,
                    true,
                    true,
                    true,
                    true,
                    true,
                    l1_base,
                    l2_base,
                    l3_base,
                    log_l0,
                    bg_cap,
                    1.0,
                    0.75,
                    0.0,
                    0.85,
                    0.15,
                    0.25,
                    0,
                    true,
                    false,
                );
            }
            _ = try cmd.commitAndWait(null, "p7_g5_submod_cursor");

            const meta = try b_meta.asSliceConst(u32);
            const gpu_ck: usize = meta[0];
            const gpu_bg_cnt: usize = meta[4];
            try testing.expectEqual(cpu_res.chosen_k, gpu_ck);
            const gpu_sel_b = (try b_sel_b.asSliceConst(u32))[0..gpu_ck];
            const gpu_sel_s = (try b_sel_s.asSliceConst(u32))[0..gpu_ck];
            try testing.expectEqualSlices(u32, cpu_sel_b[0..cpu_res.chosen_k], gpu_sel_b);
            try testing.expectEqualSlices(u32, cpu_sel_s[0..cpu_res.chosen_k], gpu_sel_s);

            const gpu_sticky = (try b_sticky.asSliceConst(f32))[0..tc.elig_blocks];
            const gpu_xlayer = (try b_xlayer.asSliceConst(f32))[0..tc.elig_blocks];
            try testing.expect(maxAbsDiffF32(sticky_cpu, gpu_sticky) <= tc.sticky_tol);
            try testing.expect(maxAbsDiffF32(xlayer_cpu, gpu_xlayer) <= tc.sticky_tol);

            // Verify sorted-cursor p6_emit_disjoint_hier_bg matches CPU reference 100% BIT-EXACT!
            const ref_bg_ids = try allocator.alloc(u32, bg_cap);
            defer allocator.free(ref_bg_ids);
            const ref_bg_lw = try allocator.alloc(f32, bg_cap);
            defer allocator.free(ref_bg_lw);
            const ref_bg_cnt = cpuEmitDisjointHierBgRef(
                gpu_sel_b,
                tc.elig_blocks,
                l1_base,
                l2_base,
                l3_base,
                log_l0,
                ref_bg_ids,
                ref_bg_lw,
            );
            try testing.expectEqual(ref_bg_cnt, gpu_bg_cnt);
            try testing.expectEqualSlices(u32, ref_bg_ids[0..ref_bg_cnt], (try b_bg_ids.asSliceConst(u32))[0..gpu_bg_cnt]);
            for (0..ref_bg_cnt) |bi| {
                try testing.expectApproxEqAbs(ref_bg_lw[bi], (try b_bg_lw.asSliceConst(f32))[bi], 1e-6);
            }
        }
    }

    try testing.expectEqual(leak_before, dev.accounting.live_buffer_count);
}

test "P7-G5-accel-wy64-gdn-prefill-parity" {
    const allocator = testing.allocator;
    var dev = try metal.Device.initDefault();
    defer dev.deinit();
    const leak_before = dev.accounting.live_buffer_count;

    {
        var gdn_lib = try metal.GdnKernelLib.init(&dev);
        defer gdn_lib.deinit();

        const hk: usize = 2;
        const hv: usize = 4;
        const dk: usize = 128;
        const dv: usize = 128;
        const conv_dim = 2 * hk * dk + hv * dv;
        const val_dim = hv * dv;
        const seq_lens = [_]usize{ 64, 192 };

        for (seq_lens, 0..) |seq_len, si| {
            var rng = reference.DeterministicRng.init(0x7522_0000 + si);

            const qkv = try allocator.alloc(f32, seq_len * conv_dim);
            defer allocator.free(qkv);
            const z = try allocator.alloc(f32, seq_len * val_dim);
            defer allocator.free(z);
            const a = try allocator.alloc(f32, seq_len * hv);
            defer allocator.free(a);
            const b = try allocator.alloc(f32, seq_len * hv);
            defer allocator.free(b);
            const a_log = try allocator.alloc(f32, hv);
            defer allocator.free(a_log);
            const dt_bias = try allocator.alloc(f32, hv);
            defer allocator.free(dt_bias);
            const norm_w = try allocator.alloc(f32, dv);
            defer allocator.free(norm_w);
            const init_state = try allocator.alloc(f32, hv * dk * dv);
            defer allocator.free(init_state);

            for (qkv) |*v| v.* = rng.nextNormal(0.4);
            for (z) |*v| v.* = rng.nextNormal(0.5);
            for (a) |*v| v.* = rng.nextNormal(0.3);
            for (b) |*v| v.* = rng.nextNormal(0.3);
            for (a_log) |*v| v.* = -0.5 + rng.nextNormal(0.2);
            for (dt_bias) |*v| v.* = rng.nextNormal(0.2);
            for (norm_w) |*v| v.* = 1.0 + rng.nextNormal(0.05);
            for (init_state) |*v| v.* = rng.nextNormal(0.1);

            var b_qkv = try allocUpload(&dev, f32, qkv);
            defer b_qkv.deinit();
            var b_z = try allocUpload(&dev, f32, z);
            defer b_z.deinit();
            var b_a = try allocUpload(&dev, f32, a);
            defer b_a.deinit();
            var b_b = try allocUpload(&dev, f32, b);
            defer b_b.deinit();
            var b_alog = try allocUpload(&dev, f32, a_log);
            defer b_alog.deinit();
            var b_dt = try allocUpload(&dev, f32, dt_bias);
            defer b_dt.deinit();
            var b_nw = try allocUpload(&dev, f32, norm_w);
            defer b_nw.deinit();

            var b_st_ref = try allocUpload(&dev, f32, init_state);
            defer b_st_ref.deinit();
            var b_out_ref = try dev.allocShared(seq_len * val_dim * @sizeOf(f32));
            defer b_out_ref.deinit();

            var b_st_wy64 = try allocUpload(&dev, f32, init_state);
            defer b_st_wy64.deinit();
            var b_out_wy64 = try dev.allocShared(seq_len * val_dim * @sizeOf(f32));
            defer b_out_wy64.deinit();

            var cmd = try dev.beginCommandBuffer();
            defer cmd.deinit();
            {
                var enc = try cmd.beginComputeEncoder();
                defer enc.end();
                try gdn_lib.encodeGdnPrefill(
                    &enc,
                    metal.BufferSlice.whole(&b_qkv),
                    metal.BufferSlice.whole(&b_z),
                    metal.BufferSlice.whole(&b_a),
                    metal.BufferSlice.whole(&b_b),
                    metal.BufferSlice.whole(&b_alog),
                    metal.BufferSlice.whole(&b_dt),
                    metal.BufferSlice.whole(&b_nw),
                    metal.BufferSlice.whole(&b_st_ref),
                    metal.BufferSlice.whole(&b_out_ref),
                    seq_len,
                    hk,
                    hv,
                    dk,
                    dv,
                    1e-6,
                    true,
                );
                try gdn_lib.encodeGdnPrefillWy64Hd128(
                    &enc,
                    metal.BufferSlice.whole(&b_qkv),
                    metal.BufferSlice.whole(&b_z),
                    metal.BufferSlice.whole(&b_a),
                    metal.BufferSlice.whole(&b_b),
                    metal.BufferSlice.whole(&b_alog),
                    metal.BufferSlice.whole(&b_dt),
                    metal.BufferSlice.whole(&b_nw),
                    metal.BufferSlice.whole(&b_st_wy64),
                    metal.BufferSlice.whole(&b_out_wy64),
                    seq_len,
                    hk,
                    hv,
                    1e-6,
                );
            }
            _ = try cmd.commitAndWait(null, "p7_g5_wy64_parity");

            const out_ref = try b_out_ref.asSliceConst(f32);
            const out_wy64 = try b_out_wy64.asSliceConst(f32);
            const st_ref = try b_st_ref.asSliceConst(f32);
            const st_wy64 = try b_st_wy64.asSliceConst(f32);
            for (out_wy64) |v| try testing.expect(std.math.isFinite(v));
            for (st_wy64) |v| try testing.expect(std.math.isFinite(v));
            try testing.expect(maxAbsDiffF32(out_ref, out_wy64) <= 2.5e-3);
            try testing.expect(maxAbsDiffF32(st_ref, st_wy64) <= 2.5e-3);
        }
    }

    try testing.expectEqual(leak_before, dev.accounting.live_buffer_count);
}

test "P7-G5-accel-decode-router-refresh-cache-and-invalidation" {
    const allocator = testing.allocator;
    var dev = try metal.Device.initDefault();
    defer dev.deinit();
    const leak_before = dev.accounting.live_buffer_count;

    {
        var kernels = try metal.PhotonKernelLib.init(&dev);
        defer kernels.deinit();

        // local_swa_window = 64, B = 16, 4 layers (2 GDN + 2 Full-Attn), cap = 68 KiB forces real evictions.
        var pw = try buildSyntheticHybridG52(allocator, 2026_7523, 64, 4);
        defer pw.deinit();
        var gpu_w = try metal.MetalPhotonWeights.uploadFromPhotonWeights(allocator, &dev, &pw, .{ .storage_mode = .shared });
        defer gpu_w.deinit();

        // 642 tokens => 14 decode tokens (pos 642..655) until B=16 boundary commit + eviction at pos 655!
        var prompt: [642]u32 = undefined;
        for (0..prompt.len) |i| prompt[i] = @intCast((i * 19 + 7) % 64);

        const base_cfg = generation.SessionConfig{
            .mode = .hier_gen,
            .max_context_tokens = 1024,
            .one_softmax_bg_mode = .hier_adaptive,
            .sparse_router_mode = .p6_g2b_ckv_i8,
            .recall_repr_mode = .compressed_kv_int8,
            .phase5_prefill_mode = .causal_group_frontier,
            .prefill_group_q = 64,
            .p6_prefill_route_q = 16,
            .p5_pin_sink_blocks = 1,
            .p6_router_subblock_count = 2,
            .p6_router_shortlist_alpha = 4,
            .p6_router_sticky_beta = 0.15,
            .p6_router_xlayer_alpha = 0.25,
            .p6_shortlist_resident_backfill = true,
            .p6_norm_resident_only = true,
            .p6_retention_policy = .normalized_all_layer_salience,
            .p6_bg_expand_budget = 30,
            .p7_sdpa_opt_stage = 3,
            .p7_fast_prefill = true,
            .p6_decode_router_refresh = 1,
        };

        // 1. Baseline interval = 1: allocates 0 decode-route-cache bytes and runs router every step.
        var sess_i1 = try metal.MetalSession.initWithCompressedKvByteCap(allocator, &dev, &kernels, &gpu_w, base_cfg, 68 * 1024);
        defer sess_i1.deinit();
        const mem_i1 = sess_i1.memoryReport();
        try testing.expectEqual(@as(u64, 0), sess_i1.p6DecodeRouteCacheReuses());
        try testing.expectEqual(@as(u64, 0), sess_i1.p6DecodeRouteCacheRefreshes());

        try sess_i1.prefill(&prompt);
        const sl_before_i1 = sess_i1.gpu_stats.p6_shortlist_total;
        for (0..12) |step| {
            _ = try sess_i1.stepForcedToken(@intCast((step * 5 + 3) % 64));
        }
        const sl_delta_i1 = sess_i1.gpu_stats.p6_shortlist_total - sl_before_i1;
        try testing.expect(sl_delta_i1 > 0);
        try testing.expectEqual(@as(u64, 0), sess_i1.p6DecodeRouteCacheReuses());
        try testing.expectEqual(@as(u64, 0), sess_i1.p6DecodeRouteCacheRefreshes());

        // 2. Opt-in interval = 2: 12 steps within same B=16 block => 6 refreshes + 6 reuses, ~50% shortlist work!
        var cfg_i2 = base_cfg;
        cfg_i2.p6_decode_router_refresh = 2;
        var sess_i2 = try metal.MetalSession.initWithCompressedKvByteCap(allocator, &dev, &kernels, &gpu_w, cfg_i2, 68 * 1024);
        defer sess_i2.deinit();
        const mem_i2 = sess_i2.memoryReport();
        try testing.expect(mem_i2.p6_router_scratch_allocated_bytes > mem_i1.p6_router_scratch_allocated_bytes);

        try sess_i2.prefill(&prompt);
        const sl_before_i2 = sess_i2.gpu_stats.p6_shortlist_total;
        for (0..12) |step| {
            _ = try sess_i2.stepForcedToken(@intCast((step * 5 + 3) % 64));
            for (try sess_i2.nextLogits()) |v| try testing.expect(std.math.isFinite(v));
        }
        const sl_delta_i2 = sess_i2.gpu_stats.p6_shortlist_total - sl_before_i2;
        try testing.expectEqual(@as(u64, 6), sess_i2.p6DecodeRouteCacheRefreshes());
        try testing.expectEqual(@as(u64, 6), sess_i2.p6DecodeRouteCacheReuses());
        try testing.expect(sl_delta_i2 < sl_delta_i1);

        // 3. Opt-in interval = 4 + B=16 eviction boundary invalidation + snapshot rollback invalidation!
        var cfg_i4 = base_cfg;
        cfg_i4.p6_decode_router_refresh = 4;
        var sess_i4 = try metal.MetalSession.initWithCompressedKvByteCap(allocator, &dev, &kernels, &gpu_w, cfg_i4, 68 * 1024);
        defer sess_i4.deinit();

        try sess_i4.prefill(&prompt);
        const sl_before_i4 = sess_i4.gpu_stats.p6_shortlist_total;
        const deliv_before_i4 = sess_i4.gpu_stats.p6_delivered_exact_blocks;
        // Steps 0..11 (pos 642..653): refreshes at 0, 4, 8 => 3 refreshes, 9 reuses!
        for (0..12) |step| {
            _ = try sess_i4.stepForcedToken(@intCast((step * 5 + 3) % 64));
            for (try sess_i4.nextLogits()) |v| try testing.expect(std.math.isFinite(v));
        }
        const sl_delta_i4 = sess_i4.gpu_stats.p6_shortlist_total - sl_before_i4;
        const deliv_delta_i4 = sess_i4.gpu_stats.p6_delivered_exact_blocks - deliv_before_i4;
        try testing.expectEqual(@as(u64, 3), sess_i4.p6DecodeRouteCacheRefreshes());
        try testing.expectEqual(@as(u64, 9), sess_i4.p6DecodeRouteCacheReuses());
        try testing.expect(sl_delta_i4 < sl_delta_i2);
        try testing.expect(deliv_delta_i4 > 0);

        // Step 12 (pos 654): refreshes (refreshes=4, cache_step=1).
        _ = try sess_i4.stepForcedToken(13);
        try testing.expectEqual(@as(u64, 4), sess_i4.p6DecodeRouteCacheRefreshes());
        try testing.expectEqual(@as(u64, 9), sess_i4.p6DecodeRouteCacheReuses());

        // Step 13 (pos 655): reuses cached route (reuses=10), then commits block 40 & evicts -> invalidates cache!
        const ev_before = sess_i4.gpu_stats.compressed_kv_evictions;
        _ = try sess_i4.stepForcedToken(17);
        try testing.expectEqual(@as(u64, 4), sess_i4.p6DecodeRouteCacheRefreshes());
        try testing.expectEqual(@as(u64, 10), sess_i4.p6DecodeRouteCacheReuses());
        try testing.expect(sess_i4.gpu_stats.compressed_kv_evictions > ev_before);

        // Step 14 (pos 656): even though step would be 2 % 4 != 0, B=16 commit+eviction MUST force refresh!
        _ = try sess_i4.stepForcedToken(19);
        try testing.expectEqual(@as(u64, 5), sess_i4.p6DecodeRouteCacheRefreshes());
        try testing.expectEqual(@as(u64, 10), sess_i4.p6DecodeRouteCacheReuses());
        for (try sess_i4.nextLogits()) |v| try testing.expect(std.math.isFinite(v));

        // Capture causal snapshot right after refresh (cache valid, step=1), step 2 tokens, restore -> MUST invalidate & refresh!
        var snap = try sess_i4.captureCausalSnapshot(allocator);
        defer snap.deinit();
        _ = try sess_i4.stepForcedToken(21);
        _ = try sess_i4.stepForcedToken(23);
        try testing.expectEqual(@as(u64, 5), sess_i4.p6DecodeRouteCacheRefreshes());
        try testing.expectEqual(@as(u64, 12), sess_i4.p6DecodeRouteCacheReuses());

        try sess_i4.restoreCausalSnapshot(&snap);
        const ref_before_rb = sess_i4.p6DecodeRouteCacheRefreshes();
        const reuse_before_rb = sess_i4.p6DecodeRouteCacheReuses();
        _ = try sess_i4.stepForcedToken(21);
        try testing.expectEqual(ref_before_rb + 1, sess_i4.p6DecodeRouteCacheRefreshes());
        try testing.expectEqual(reuse_before_rb, sess_i4.p6DecodeRouteCacheReuses());
        for (try sess_i4.nextLogits()) |v| try testing.expect(std.math.isFinite(v));
    }

    try testing.expectEqual(leak_before, dev.accounting.live_buffer_count);
}
