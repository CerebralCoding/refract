const std = @import("std");
const testing = std.testing;
const refract = @import("refract");

const photon = refract.photon;
const metal = refract.metal;
const rt = metal.photon_runtime;
const generation = refract.generation;
const reference = refract.reference;
const p5 = refract.conversion.phase5_oracle;
const Phase5PrefillMode = generation.session.Phase5PrefillMode;
const Phase5OracleMode = generation.session.Phase5OracleMode;

fn buildSyntheticHybridPhotonG2(
    allocator: std.mem.Allocator,
    seed: u64,
    swa_window: u32,
    dec0_layers: usize,
) !photon.PhotonWeights {
    var rng = reference.DeterministicRng.init(seed);
    const mask_l0: u64 = photon.PhotonConfig.periodicGdnMask(dec0_layers, 2);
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
        .local_swa_window = swa_window,
        .sparse_recall_top_k = 2,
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

    var pw = try photon.PhotonWeights.allocZeroed(allocator, pcfg);
    errdefer pw.deinit();
    pw.is_synthetic_fixture = true;

    for (try pw.dec_embed.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.20);
    for (try pw.enc_embed.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.20);
    for (try pw.lm_head.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.18);
    if (pw.start_latent) |*sl| {
        for (try sl.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.15);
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
                    for (try layer.w_q.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.14);
                    for (try layer.w_k.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.14);
                    for (try layer.w_v.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.14);
                    for (try layer.w_o.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.14);
                } else if (layer.gdn) |*gw| {
                    for (try gw.in_proj_qkv.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.12);
                    for (try gw.in_proj_z.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.12);
                    for (try gw.in_proj_a.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.12);
                    for (try gw.in_proj_b.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.12);
                    for (try gw.conv1d_weight.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.14);
                    for (try gw.a_log.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.25);
                    for (try gw.dt_bias.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.20);
                    for (try gw.out_proj.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.12);
                    @memset(try gw.norm_weight.asSliceMut(f32), 1.0);
                }
            }
        }
    }
    return pw;
}

// ============================================================================
// CPU Acceptance Tests (AWSP-P5-G2-PREFILL-CPU)
// ============================================================================

test "AWSP-P5-G2-PREFILL-CPU: disjoint frontier partition coverage and fail-closed capacity" {
    const allocator = testing.allocator;
    const B: usize = 16;
    const fanout: usize = rt.BG_TREE_FANOUT;

    const test_cases = [_]struct {
        elig_blocks: usize,
        refined: []const u32,
        mode: generation.OneSoftmaxBgMode,
        top_m: usize,
    }{
        .{ .elig_blocks = 1, .refined = &.{}, .mode = .hier_l1, .top_m = 0 },
        .{ .elig_blocks = 16, .refined = &.{ 0, 7 }, .mode = .hier_l1, .top_m = 0 },
        .{ .elig_blocks = 37, .refined = &.{ 0, 15, 16, 36 }, .mode = .hier_l2, .top_m = 0 },
        .{ .elig_blocks = 300, .refined = &.{ 0, 17, 128, 255, 256, 299 }, .mode = .hier_l2, .top_m = 0 },
        .{ .elig_blocks = 300, .refined = &.{ 0, 5, 200 }, .mode = .hier_adaptive, .top_m = 24 },
        .{ .elig_blocks = 64, .refined = &.{ 0, 1, 2, 63 }, .mode = .mean, .top_m = 0 },
        // All-exact case: zero bg frontier nodes!
        .{ .elig_blocks = 4, .refined = &.{ 0, 1, 2, 3 }, .mode = .hier_adaptive, .top_m = 16 },
    };

    for (test_cases) |tc| {
        const bg_cap = tc.elig_blocks + 2;
        const l1_cap = (bg_cap + fanout - 1) / fanout + 1;
        const l1_base = bg_cap;
        const l2_base = bg_cap + l1_cap;

        const node_ids = try allocator.alloc(u32, bg_cap);
        defer allocator.free(node_ids);
        const log_w = try allocator.alloc(f32, bg_cap);
        defer allocator.free(log_w);
        const scores = try allocator.alloc(f32, tc.elig_blocks);
        defer allocator.free(scores);
        for (scores, 0..) |*s, i| s.* = @as(f32, @floatFromInt((i * 13) % 29)) * 0.1;

        const sum = try rt.buildDisjointBgFrontierChecked(
            tc.mode,
            tc.elig_blocks,
            tc.refined,
            scores,
            tc.top_m,
            l1_base,
            l2_base,
            B,
            0.0,
            node_ids,
            log_w,
        );
        try testing.expect(!sum.truncated);
        try testing.expectEqual(sum.frontier_len, sum.required_len);

        // Verify EVERY block in [0, elig_blocks) is covered STRICTLY ONCE (exact OR exactly one bg node)!
        const cover_count = try allocator.alloc(u32, tc.elig_blocks);
        defer allocator.free(cover_count);
        @memset(cover_count, 0);

        for (tc.refined) |rb| {
            if (rb < tc.elig_blocks) cover_count[rb] += 1;
        }
        var total_bg_tokens: usize = 0;
        for (0..sum.frontier_len) |fi| {
            const nid: usize = node_ids[fi];
            const lw = log_w[fi];
            try testing.expect(std.math.isFinite(lw));
            if (nid < l1_base) {
                try testing.expect(nid < tc.elig_blocks);
                cover_count[nid] += 1;
                total_bg_tokens += B;
                try testing.expectApproxEqAbs(@as(f32, @floatCast(@log(@as(f64, @floatFromInt(B))))), lw, 1e-5);
            } else if (nid < l2_base) {
                const l1_idx = nid - l1_base;
                const b0 = l1_idx * fanout;
                const b1 = b0 + fanout;
                try testing.expect(b1 <= tc.elig_blocks);
                for (b0..b1) |bi| cover_count[bi] += 1;
                total_bg_tokens += fanout * B;
                try testing.expectApproxEqAbs(@as(f32, @floatCast(@log(@as(f64, @floatFromInt(fanout * B))))), lw, 1e-5);
            } else {
                const l2_idx = nid - l2_base;
                const span = fanout * fanout;
                const b0 = l2_idx * span;
                const b1 = b0 + span;
                try testing.expect(b1 <= tc.elig_blocks);
                for (b0..b1) |bi| cover_count[bi] += 1;
                total_bg_tokens += span * B;
                try testing.expectApproxEqAbs(@as(f32, @floatCast(@log(@as(f64, @floatFromInt(span * B))))), lw, 1e-5);
            }
        }
        for (cover_count) |c| {
            try testing.expectEqual(@as(u32, 1), c);
        }
        try testing.expectEqual(tc.elig_blocks * B, tc.refined.len * B + total_bg_tokens);

        // Fail-closed check: shrinking output buffer by 1 MUST return error.BufferTooSmall (never silently drop history!)
        if (sum.frontier_len > 0) {
            const tiny_ids = node_ids[0 .. sum.frontier_len - 1];
            const tiny_lw = log_w[0 .. sum.frontier_len - 1];
            try testing.expectError(
                error.BufferTooSmall,
                rt.buildDisjointBgFrontierChecked(
                    tc.mode,
                    tc.elig_blocks,
                    tc.refined,
                    scores,
                    tc.top_m,
                    l1_base,
                    l2_base,
                    B,
                    0.0,
                    tiny_ids,
                    tiny_lw,
                ),
            );
            const unchk = rt.buildDisjointBgFrontier(
                tc.mode,
                tc.elig_blocks,
                tc.refined,
                scores,
                tc.top_m,
                l1_base,
                l2_base,
                B,
                0.0,
                tiny_ids,
                tiny_lw,
            );
            try testing.expect(unchk.truncated);
            try testing.expectEqual(sum.frontier_len, unchk.required_len);
        }
    }
}

test "AWSP-P5-G2-PREFILL-CPU: causal group boundary arithmetic, sink selection, and config validation" {
    // 1. Group boundary arithmetic: h = B * floor(max(0, a_group - W) / B)
    const b0 = rt.computeCausalGroupBounds(0, 32, 32, 128, 16);
    try testing.expectEqual(@as(usize, 0), b0.hist_boundary);
    try testing.expectEqual(@as(usize, 0), b0.elig_blocks);
    try testing.expectEqual(@as(usize, 0), b0.bridge_len);

    const b1 = rt.computeCausalGroupBounds(128, 160, 32, 128, 16);
    try testing.expectEqual(@as(usize, 0), b1.hist_boundary);
    try testing.expectEqual(@as(usize, 0), b1.elig_blocks);
    try testing.expectEqual(@as(usize, 128), b1.bridge_len);

    const b2 = rt.computeCausalGroupBounds(128, 144, 16, 128, 16);
    try testing.expectEqual(@as(usize, 0), b2.hist_boundary);
    try testing.expectEqual(@as(usize, 0), b2.elig_blocks);

    const b3 = rt.computeCausalGroupBounds(144, 160, 16, 128, 16);
    try testing.expectEqual(@as(usize, 16), b3.hist_boundary);
    try testing.expectEqual(@as(usize, 1), b3.elig_blocks);
    try testing.expectEqual(@as(usize, 128), b3.bridge_len);

    // Sub-group continuation [263, 270) inside absolute group [256, 288): h anchored at a_group=256!
    const b4 = rt.computeCausalGroupBounds(263, 270, 32, 128, 16);
    try testing.expectEqual(@as(usize, 8), b4.group_id);
    try testing.expectEqual(@as(usize, 256), b4.group_start);
    try testing.expectEqual(@as(usize, 128), b4.hist_boundary);
    try testing.expectEqual(@as(usize, 8), b4.elig_blocks);
    try testing.expectEqual(@as(usize, 135), b4.bridge_len);

    // 2. Sink pinning + top-K selection + ascending order + all-exact reduction
    var out_sel: [16]u32 = @splat(0);
    const scores = [_]f32{ 0.1, 0.2, 9.5, 1.0, 8.0, 2.0 };
    const n_sel = rt.selectCausalGroupExactBlocks(6, 3, 1, &scores, &out_sel);
    try testing.expectEqual(@as(usize, 3), n_sel);
    // Block 0 pinned, then top-2 of remaining: block 2 (9.5) and block 4 (8.0), sorted ascending!
    try testing.expectEqualSlices(u32, &.{ 0, 2, 4 }, out_sel[0..n_sel]);

    // All-exact reduction when K >= elig_blocks
    const n_all = rt.selectCausalGroupExactBlocks(6, 16, 1, &scores, &out_sel);
    try testing.expectEqual(@as(usize, 6), n_all);
    try testing.expectEqualSlices(u32, &.{ 0, 1, 2, 3, 4, 5 }, out_sel[0..n_all]);

    // 3. Enum validation (strict .causal_group_frontier vs opt-in .causal_group_frontier_boundary_exact)
    try testing.expectEqual(Phase5PrefillMode.legacy_swa, Phase5PrefillMode.parse("legacy_swa").?);
    try testing.expectEqual(Phase5PrefillMode.causal_group_frontier, Phase5PrefillMode.parse("causal_group_frontier").?);
    try testing.expectEqual(Phase5PrefillMode.causal_group_frontier_boundary_exact, Phase5PrefillMode.parse("causal_group_frontier_boundary_exact").?);
    try testing.expectEqual(Phase5PrefillMode.causal_row_reference, Phase5PrefillMode.parse("causal_row_reference").?);
    try testing.expect(Phase5PrefillMode.parse("bogus") == null);
    try testing.expect(!Phase5PrefillMode.legacy_swa.isCausalHierarchical());
    try testing.expect(Phase5PrefillMode.causal_group_frontier.isCausalHierarchical());
    try testing.expect(Phase5PrefillMode.causal_group_frontier_boundary_exact.isCausalHierarchical());
    try testing.expect(Phase5PrefillMode.causal_row_reference.isCausalHierarchical());
    try testing.expect(!Phase5PrefillMode.causal_group_frontier.usesBoundaryExactFinalToken());
    try testing.expect(Phase5PrefillMode.causal_group_frontier_boundary_exact.usesBoundaryExactFinalToken());
    try testing.expect(!Phase5PrefillMode.causal_row_reference.usesBoundaryExactFinalToken());
    try testing.expect(Phase5PrefillMode.isValidGroupQ(1));
    try testing.expect(Phase5PrefillMode.isValidGroupQ(16));
    try testing.expect(Phase5PrefillMode.isValidGroupQ(32));
    try testing.expect(Phase5PrefillMode.isValidGroupQ(64));
    try testing.expect(Phase5PrefillMode.isValidGroupQ(128));
    try testing.expect(Phase5PrefillMode.isValidGroupQ(256));
    try testing.expect(Phase5PrefillMode.isValidGroupQ(512));
    try testing.expect(!Phase5PrefillMode.isValidGroupQ(0));
    try testing.expect(!Phase5PrefillMode.isValidGroupQ(7));
    try testing.expect(!Phase5PrefillMode.isValidGroupQ(1024));
    try testing.expect(Phase5OracleMode.hd.usesCausalHierPrefill());
    try testing.expect(Phase5OracleMode.hs.usesCausalHierPrefill());
    try testing.expect(!Phase5OracleMode.dd.usesCausalHierPrefill());
    try testing.expect(!Phase5OracleMode.sd.usesCausalHierPrefill());

    // 4. PrefillProfileCounters helper arithmetic and formatting
    var prof_a = rt.PrefillProfileCounters{};
    try testing.expectEqual(@as(f64, 0.0), prof_a.gpuUtilization());
    prof_a.command_buffers_submitted = 5;
    prof_a.gpu_sync_waits = 5;
    prof_a.encoder_rollover_syncs = 1;
    prof_a.routing_readback_syncs = 2;
    prof_a.other_syncs = 2;
    prof_a.total_prefill_ns = 10_000_000;
    prof_a.gpu_wait_ns = 8_000_000;
    prof_a.gpu_kernel_ns = 4_000_000;
    prof_a.cpu_routing_ns = 1_500_000;
    prof_a.encoder_rollover_ns = 500_000;
    try testing.expectApproxEqAbs(@as(f64, 0.4), prof_a.gpuUtilization(), 1e-9);
    var prof_sum = rt.PrefillProfileCounters{};
    prof_sum.addFrom(prof_a);
    prof_sum.addFrom(prof_a);
    try testing.expectEqual(@as(u64, 10), prof_sum.gpu_sync_waits);
    try testing.expectEqual(@as(u64, 8_000_000), prof_sum.gpu_kernel_ns);
    const line = try refract.conversion.phase3_eval.formatPrefillProfileLine(testing.allocator, "unit", 4096, 0, prof_a);
    defer testing.allocator.free(line);
    try testing.expect(std.mem.indexOf(u8, line, "[PREFILL_PROFILE]") != null);
    try testing.expect(std.mem.indexOf(u8, line, "syncs=5") != null);
    prof_sum.reset();
    try testing.expectEqual(@as(u64, 0), prof_sum.gpu_sync_waits);
}

test "AWSP-P5-G2-PREFILL-CPU: online softmax parity (huge logits, -inf, singleton exact == dense, partial tails)" {
    const allocator = testing.allocator;
    var rng = reference.DeterministicRng.init(2026_5201);

    const n_heads: usize = 4;
    const n_kv_heads: usize = 2;
    const head_dim: usize = 8;
    const kv_stride = n_kv_heads * head_dim;
    const q_stride = n_heads * head_dim;

    // Case A: Singleton exact recovery == full dense causal attention!
    // Put tokens [0..h) into k_recall/v_recall (zero bg summaries) and [h..start+q_len) into k_ring/v_ring.
    const h: usize = 12;
    const start_tok_pos: usize = 17;
    const q_len: usize = 7; // partial tail!
    const prefix_len: usize = 2;
    const chunk_size: usize = 4;
    const start_chunk_idx = start_tok_pos / chunk_size;
    const end_chunk_idx = (start_tok_pos + q_len - 1) / chunk_size;
    const num_chunks = end_chunk_idx - start_chunk_idx + 1;
    const total_toks = start_tok_pos + q_len;
    const ring_cap: usize = 16; // ring_cap >= total_toks - h (24 - 12 = 12 <= 16)

    const q = try allocator.alloc(f32, q_len * q_stride);
    defer allocator.free(q);
    const k_pref = try allocator.alloc(f32, num_chunks * prefix_len * kv_stride);
    defer allocator.free(k_pref);
    const v_pref = try allocator.alloc(f32, num_chunks * prefix_len * kv_stride);
    defer allocator.free(v_pref);
    const k_all = try allocator.alloc(f32, total_toks * kv_stride);
    defer allocator.free(k_all);
    const v_all = try allocator.alloc(f32, total_toks * kv_stride);
    defer allocator.free(v_all);
    for (q) |*v| v.* = rng.nextNormal(1.2);
    for (k_pref) |*v| v.* = rng.nextNormal(1.2);
    for (v_pref) |*v| v.* = rng.nextNormal(1.0);
    for (k_all) |*v| v.* = rng.nextNormal(1.2);
    for (v_all) |*v| v.* = rng.nextNormal(1.0);

    const k_ring = try allocator.alloc(f32, ring_cap * kv_stride);
    defer allocator.free(k_ring);
    const v_ring = try allocator.alloc(f32, ring_cap * kv_stride);
    defer allocator.free(v_ring);
    @memset(k_ring, 0.0);
    @memset(v_ring, 0.0);
    for (h..total_toks) |pos| {
        const slot = pos % ring_cap;
        @memcpy(k_ring[slot * kv_stride ..][0..kv_stride], k_all[pos * kv_stride ..][0..kv_stride]);
        @memcpy(v_ring[slot * kv_stride ..][0..kv_stride], v_all[pos * kv_stride ..][0..kv_stride]);
    }

    const got_singleton = try rt.cpuCausalGroupFrontierSdpa(
        allocator,
        q,
        k_pref,
        v_pref,
        k_all[0 .. h * kv_stride],
        v_all[0 .. h * kv_stride],
        k_ring,
        v_ring,
        &.{},
        &.{},
        &.{},
        &.{},
        q_len,
        prefix_len,
        h,
        0,
        chunk_size,
        start_chunk_idx,
        start_tok_pos,
        h,
        ring_cap,
        n_heads,
        n_kv_heads,
        head_dim,
    );
    defer allocator.free(got_singleton);

    // Compare directly against naive full-dense causal reference over [prefix | 0..global_p]
    const scale: f64 = 1.0 / @sqrt(@as(f64, @floatFromInt(head_dim)));
    const gsize = n_heads / n_kv_heads;
    for (0..q_len) |qi| {
        const gp = start_tok_pos + qi;
        const lchunk = (gp / chunk_size) - start_chunk_idx;
        for (0..n_heads) |hi| {
            const kvh = hi / gsize;
            const qv = q[(qi * n_heads + hi) * head_dim ..][0..head_dim];
            var max_l: f64 = -std.math.inf(f64);
            for (0..prefix_len) |j| {
                const kv = k_pref[((lchunk * prefix_len + j) * n_kv_heads + kvh) * head_dim ..][0..head_dim];
                var d: f64 = 0.0;
                for (0..head_dim) |c| d += @as(f64, qv[c]) * @as(f64, kv[c]);
                max_l = @max(max_l, d * scale);
            }
            for (0..gp + 1) |pos| {
                const kv = k_all[(pos * n_kv_heads + kvh) * head_dim ..][0..head_dim];
                var d: f64 = 0.0;
                for (0..head_dim) |c| d += @as(f64, qv[c]) * @as(f64, kv[c]);
                max_l = @max(max_l, d * scale);
            }
            var sum_w: f64 = 0.0;
            var acc: [head_dim]f64 = @splat(0.0);
            for (0..prefix_len) |j| {
                const kv = k_pref[((lchunk * prefix_len + j) * n_kv_heads + kvh) * head_dim ..][0..head_dim];
                const vv = v_pref[((lchunk * prefix_len + j) * n_kv_heads + kvh) * head_dim ..][0..head_dim];
                var d: f64 = 0.0;
                for (0..head_dim) |c| d += @as(f64, qv[c]) * @as(f64, kv[c]);
                const w = @exp(d * scale - max_l);
                sum_w += w;
                for (0..head_dim) |c| acc[c] += w * @as(f64, vv[c]);
            }
            for (0..gp + 1) |pos| {
                const kv = k_all[(pos * n_kv_heads + kvh) * head_dim ..][0..head_dim];
                const vv = v_all[(pos * n_kv_heads + kvh) * head_dim ..][0..head_dim];
                var d: f64 = 0.0;
                for (0..head_dim) |c| d += @as(f64, qv[c]) * @as(f64, kv[c]);
                const w = @exp(d * scale - max_l);
                sum_w += w;
                for (0..head_dim) |c| acc[c] += w * @as(f64, vv[c]);
            }
            const got_row = got_singleton[(qi * n_heads + hi) * head_dim ..][0..head_dim];
            for (0..head_dim) |c| {
                try testing.expectApproxEqAbs(@as(f32, @floatCast(acc[c] / sum_w)), got_row[c], 1e-5);
            }
        }
    }

    // Case B: Huge logits (+500 / -500) + masked (-inf) bg summaries -> finite, exact dominant value!
    var q_huge: [q_stride]f32 = @splat(20.0);
    var k_bg_huge: [2 * kv_stride]f32 = @splat(20.0);
    var v_bg_huge: [2 * kv_stride]f32 = undefined;
    for (0..kv_stride) |j| {
        v_bg_huge[j] = 42.0; // slot 0: masked out by -inf
        v_bg_huge[kv_stride + j] = -7.5; // slot 1: huge positive logit dominates
    }
    const bg_lw_huge = [_]f32{ -1.0e30, 50.0 };
    const bg_ids_huge = [_]u32{ 0, 1 };
    var k_ring_small: [kv_stride]f32 = @splat(-20.0);
    var v_ring_small: [kv_stride]f32 = @splat(99.0);
    const out_huge = try rt.cpuCausalGroupFrontierSdpa(
        allocator,
        &q_huge,
        &.{},
        &.{},
        &.{},
        &.{},
        &k_ring_small,
        &v_ring_small,
        &k_bg_huge,
        &v_bg_huge,
        &bg_lw_huge,
        &bg_ids_huge,
        1,
        0,
        0,
        2,
        4,
        0,
        0,
        0,
        1,
        n_heads,
        n_kv_heads,
        head_dim,
    );
    defer allocator.free(out_huge);
    for (out_huge) |ov| {
        try testing.expect(std.math.isFinite(ov));
        try testing.expectApproxEqAbs(@as(f32, -7.5), ov, 1e-4);
    }

    // Semantic compile-time verification of all GPU test functions (zero GPU execution in CPU test!).
    _ = &gpuTestKernelParityVsCpu;
    _ = &gpuTestPrefixInvariance;
    _ = &gpuTestFixedHistoryChunkEquality;
    _ = &gpuTestAllExactReductionMatchesDD;
    _ = &gpuTestGdnRecGenBoundaryParity;
}

// ============================================================================
// GPU Acceptance Tests (AWSP-P5-G2-PREFILL-GPU)
// ============================================================================

fn gpuTestKernelParityVsCpu() !void {
    const allocator = testing.allocator;
    var device = try metal.Device.initDefault();
    defer device.deinit();
    var kernels = try metal.PhotonKernelLib.init(&device);
    defer kernels.deinit();

    var rng = reference.DeterministicRng.init(2026_5202);
    const n_heads: usize = 4;
    const n_kv_heads: usize = 2;
    const head_dim: usize = 16;
    const q_len: usize = 19;
    const prefix_len: usize = 2;
    const chunk_size: usize = 4;
    const recall_len: usize = 16;
    const bg_count: usize = 6;
    const start_tok_pos: usize = 64;
    const hist_boundary: usize = 48;
    const ring_cap: usize = 48;
    const start_chunk_idx = start_tok_pos / chunk_size;
    const num_chunks = ((start_tok_pos + q_len - 1) / chunk_size) - start_chunk_idx + 1;
    const q_stride = n_heads * head_dim;
    const kv_stride = n_kv_heads * head_dim;

    const q_host = try allocator.alloc(f32, q_len * q_stride);
    defer allocator.free(q_host);
    const kp_host = try allocator.alloc(f32, num_chunks * prefix_len * kv_stride);
    defer allocator.free(kp_host);
    const vp_host = try allocator.alloc(f32, num_chunks * prefix_len * kv_stride);
    defer allocator.free(vp_host);
    const kr_host = try allocator.alloc(f32, recall_len * kv_stride);
    defer allocator.free(kr_host);
    const vr_host = try allocator.alloc(f32, recall_len * kv_stride);
    defer allocator.free(vr_host);
    const kring_host = try allocator.alloc(f32, ring_cap * kv_stride);
    defer allocator.free(kring_host);
    const vring_host = try allocator.alloc(f32, ring_cap * kv_stride);
    defer allocator.free(vring_host);
    const kbg_host = try allocator.alloc(f32, 12 * kv_stride);
    defer allocator.free(kbg_host);
    const vbg_host = try allocator.alloc(f32, 12 * kv_stride);
    defer allocator.free(vbg_host);

    for (q_host) |*v| v.* = rng.nextNormal(0.9);
    for (kp_host) |*v| v.* = rng.nextNormal(0.9);
    for (vp_host) |*v| v.* = rng.nextNormal(0.8);
    for (kr_host) |*v| v.* = rng.nextNormal(0.9);
    for (vr_host) |*v| v.* = rng.nextNormal(0.8);
    for (kring_host) |*v| v.* = rng.nextNormal(0.9);
    for (vring_host) |*v| v.* = rng.nextNormal(0.8);
    for (kbg_host) |*v| v.* = rng.nextNormal(0.7);
    for (vbg_host) |*v| v.* = rng.nextNormal(0.8);

    const bg_lw_host = [_]f32{ 2.7725887, -1.0e30, 5.5451774, 2.7725887, 0.0, 2.7725887 };
    const bg_ids_host = [_]u32{ 0, 2, 9, 4, 7, 11 };

    const ref_out = try rt.cpuCausalGroupFrontierSdpa(
        allocator,
        q_host,
        kp_host,
        vp_host,
        kr_host,
        vr_host,
        kring_host,
        vring_host,
        kbg_host,
        vbg_host,
        &bg_lw_host,
        &bg_ids_host,
        q_len,
        prefix_len,
        recall_len,
        bg_count,
        chunk_size,
        start_chunk_idx,
        start_tok_pos,
        hist_boundary,
        ring_cap,
        n_heads,
        n_kv_heads,
        head_dim,
    );
    defer allocator.free(ref_out);

    var q_buf = try device.allocShared(q_host.len * @sizeOf(f32));
    defer q_buf.deinit();
    try q_buf.writeSlice(f32, q_host);
    var kp_buf = try device.allocShared(kp_host.len * @sizeOf(f32));
    defer kp_buf.deinit();
    try kp_buf.writeSlice(f32, kp_host);
    var vp_buf = try device.allocShared(vp_host.len * @sizeOf(f32));
    defer vp_buf.deinit();
    try vp_buf.writeSlice(f32, vp_host);
    var kr_buf = try device.allocShared(kr_host.len * @sizeOf(f32));
    defer kr_buf.deinit();
    try kr_buf.writeSlice(f32, kr_host);
    var vr_buf = try device.allocShared(vr_host.len * @sizeOf(f32));
    defer vr_buf.deinit();
    try vr_buf.writeSlice(f32, vr_host);
    var kring_buf = try device.allocShared(kring_host.len * @sizeOf(f32));
    defer kring_buf.deinit();
    try kring_buf.writeSlice(f32, kring_host);
    var vring_buf = try device.allocShared(vring_host.len * @sizeOf(f32));
    defer vring_buf.deinit();
    try vring_buf.writeSlice(f32, vring_host);
    var kbg_buf = try device.allocShared(kbg_host.len * @sizeOf(f32));
    defer kbg_buf.deinit();
    try kbg_buf.writeSlice(f32, kbg_host);
    var vbg_buf = try device.allocShared(vbg_host.len * @sizeOf(f32));
    defer vbg_buf.deinit();
    try vbg_buf.writeSlice(f32, vbg_host);
    var lw_buf = try device.allocShared(bg_lw_host.len * @sizeOf(f32));
    defer lw_buf.deinit();
    try lw_buf.writeSlice(f32, &bg_lw_host);
    var ids_buf = try device.allocShared(bg_ids_host.len * @sizeOf(u32));
    defer ids_buf.deinit();
    try ids_buf.writeSlice(u32, &bg_ids_host);
    var out_buf = try device.allocShared(ref_out.len * @sizeOf(f32));
    defer out_buf.deinit();

    {
        var cmd = try device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoderConcurrent();
        try kernels.encodeCausalSdpaGroupFrontier(
            &enc,
            metal.photon_kernels.BufferSlice.whole(&q_buf),
            metal.photon_kernels.BufferSlice.whole(&kp_buf),
            metal.photon_kernels.BufferSlice.whole(&vp_buf),
            metal.photon_kernels.BufferSlice.whole(&kr_buf),
            metal.photon_kernels.BufferSlice.whole(&vr_buf),
            metal.photon_kernels.BufferSlice.whole(&kring_buf),
            metal.photon_kernels.BufferSlice.whole(&vring_buf),
            metal.photon_kernels.BufferSlice.whole(&kbg_buf),
            metal.photon_kernels.BufferSlice.whole(&vbg_buf),
            metal.photon_kernels.BufferSlice.whole(&lw_buf),
            metal.photon_kernels.BufferSlice.whole(&ids_buf),
            metal.photon_kernels.BufferSlice.whole(&out_buf),
            q_len,
            prefix_len,
            recall_len,
            bg_count,
            chunk_size,
            start_chunk_idx,
            start_tok_pos,
            hist_boundary,
            ring_cap,
            n_heads,
            n_kv_heads,
            head_dim,
        );
        enc.end();
        _ = try cmd.commitAndWait(null, "p5_g2_sdpa_parity");
    }

    const got_out = try allocator.alloc(f32, ref_out.len);
    defer allocator.free(got_out);
    try out_buf.readSlice(f32, got_out);
    for (ref_out, got_out) |r, g| {
        try testing.expect(std.math.isFinite(g));
        try testing.expectApproxEqAbs(r, g, 2e-5);
    }
}

fn gpuTestPrefixInvariance() !void {
    const allocator = testing.allocator;
    var device = try metal.Device.initDefault();
    defer device.deinit();
    var kernels = try metal.PhotonKernelLib.init(&device);
    defer kernels.deinit();

    var pw = try buildSyntheticHybridPhotonG2(allocator, 2026_5203, 16, 4);
    defer pw.deinit();
    var gpu_w = try metal.MetalPhotonWeights.uploadFromPhotonWeights(allocator, &device, &pw, .{ .storage_mode = .shared });
    defer gpu_w.deinit();

    // Non-Q-aligned prefix length P=75 (Q=32, B=16, W=16) with two completely different future suffixes!
    const prefix_len: usize = 75;
    var prompt_a: [112]u32 = undefined;
    var prompt_b: [112]u32 = undefined;
    for (0..prefix_len) |i| {
        const t: u32 = @intCast((i * 11 + 3) % 64);
        prompt_a[i] = t;
        prompt_b[i] = t;
    }
    for (prefix_len..prompt_a.len) |i| {
        prompt_a[i] = @intCast((i * 7 + 1) % 64);
        prompt_b[i] = @intCast((63 - (i * 13) % 64));
    }

    const base_cfg = generation.SessionConfig{
        .mode = .hier_gen,
        .max_context_tokens = 256,
        .sampling = .{ .mode = .greedy },
        .sparse_recall_top_k_override = 2,
        .one_softmax_bg_mode = .hier_adaptive,
        .sparse_router_mode = .mean_key_q,
        .recall_repr_mode = .compressed_kv_int8,
        .phase5_prefill_mode = .causal_group_frontier,
        .prefill_group_q = 32,
        .capture_exact_kv_diagnostic = true,
    };

    var sess_prefix = try metal.MetalSession.init(allocator, &device, &kernels, &gpu_w, base_cfg);
    defer sess_prefix.deinit();
    try sess_prefix.prefill(prompt_a[0..prefix_len]);

    var sess_a = try metal.MetalSession.init(allocator, &device, &kernels, &gpu_w, base_cfg);
    defer sess_a.deinit();
    try sess_a.prefill(&prompt_a);

    var sess_b = try metal.MetalSession.init(allocator, &device, &kernels, &gpu_w, base_cfg);
    defer sess_b.deinit();
    try sess_b.prefill(&prompt_b);

    // Every full-attention layer's post-RoPE K/V over ALL `[0..prefix_len)` (including token `prefix_len - 1`!)
    // MUST agree regardless of future suffix under strict `.causal_group_frontier`!
    for (0..4) |li| {
        const is_gdn = (pw.config.dec_gdn_mask[0] & (@as(u64, 1) << @intCast(li))) != 0;
        if (is_gdn) continue;
        var kv_p = try sess_prefix.readOracleExactKvLayer(allocator, li, 0, prefix_len);
        defer kv_p.deinit();
        var kv_a = try sess_a.readOracleExactKvLayer(allocator, li, 0, prefix_len);
        defer kv_a.deinit();
        var kv_b = try sess_b.readOracleExactKvLayer(allocator, li, 0, prefix_len);
        defer kv_b.deinit();
        const k_pa = try p5.computeTensorFidelity(kv_p.k, kv_a.k);
        const v_pa = try p5.computeTensorFidelity(kv_p.v, kv_a.v);
        const k_ab = try p5.computeTensorFidelity(kv_a.k, kv_b.k);
        const v_ab = try p5.computeTensorFidelity(kv_a.v, kv_b.v);
        try testing.expect(k_pa.max_abs_err < 1e-4);
        try testing.expect(v_pa.max_abs_err < 1e-4);
        try testing.expect(k_ab.max_abs_err < 1e-5);
        try testing.expect(v_ab.max_abs_err < 1e-5);
    }

    const prof_p = sess_prefix.prefillProfile();
    try testing.expect(prof_p.gpu_sync_waits > 0);
    try testing.expectEqual(prof_p.gpu_sync_waits, prof_p.command_buffers_submitted);
    try testing.expectEqual(
        prof_p.gpu_sync_waits,
        prof_p.encoder_rollover_syncs + prof_p.routing_readback_syncs + prof_p.other_syncs,
    );
    try testing.expect(prof_p.total_prefill_ns > 0);

    // Also verify prefix-only via chunked prefill stopping at prefix_len matches monolithic prefix_len exactly!
    var sess_chunk_p = try metal.MetalSession.init(allocator, &device, &kernels, &gpu_w, base_cfg);
    defer sess_chunk_p.deinit();
    try sess_chunk_p.beginChunkedPrefill(prompt_b[0..prefix_len], null, 0, null);
    while (!(try sess_chunk_p.stepPrefillChunk(16))) {}

    const lg_p = try sess_prefix.nextLogits();
    const lg_cp = try sess_chunk_p.nextLogits();
    const fid = try p5.computeLogitFidelity(lg_p, lg_cp, prompt_a[prefix_len]);
    try testing.expect(fid.logits.max_abs_err < 2e-4);
    try testing.expect(fid.argmax_match);
    try testing.expectEqualSlices(u32, sess_prefix.activeRecallBlocks(), sess_chunk_p.activeRecallBlocks());
}

fn gpuTestFixedHistoryChunkEquality() !void {
    const allocator = testing.allocator;
    var device = try metal.Device.initDefault();
    defer device.deinit();
    var kernels = try metal.PhotonKernelLib.init(&device);
    defer kernels.deinit();

    var pw = try buildSyntheticHybridPhotonG2(allocator, 2026_5204, 16, 4);
    defer pw.deinit();
    var gpu_w = try metal.MetalPhotonWeights.uploadFromPhotonWeights(allocator, &device, &pw, .{ .storage_mode = .shared });
    defer gpu_w.deinit();

    var prompt: [83]u32 = undefined;
    for (&prompt, 0..) |*tok, i| tok.* = @intCast((i * 19 + 7) % 64);

    const cfg_g2 = generation.SessionConfig{
        .mode = .hier_gen,
        .max_context_tokens = 256,
        .sampling = .{ .mode = .greedy },
        .sparse_recall_top_k_override = 2,
        .one_softmax_bg_mode = .hier_adaptive,
        .sparse_router_mode = .mean_key_q,
        .recall_repr_mode = .compressed_kv_int8,
        .phase5_prefill_mode = .causal_group_frontier,
        .prefill_group_q = 32,
    };

    var sess_full = try metal.MetalSession.init(allocator, &device, &kernels, &gpu_w, cfg_g2);
    defer sess_full.deinit();
    try sess_full.prefill(&prompt);
    const ref_logits = try allocator.dupe(f32, try sess_full.nextLogits());
    defer allocator.free(ref_logits);

    // Verify chunk sizes 1, 7, 16, 63, 64 all match monolithic prefill!
    for ([_]usize{ 1, 7, 16, 63, 64 }) |chunk_sz| {
        var sess_c = try metal.MetalSession.init(allocator, &device, &kernels, &gpu_w, cfg_g2);
        defer sess_c.deinit();
        try sess_c.beginChunkedPrefill(&prompt, null, 0, null);
        while (!(try sess_c.stepPrefillChunk(chunk_sz))) {}

        const got_logits = try sess_c.nextLogits();
        const fid = try p5.computeLogitFidelity(ref_logits, got_logits, prompt[82]);
        try testing.expect(!fid.logits.has_non_finite);
        try testing.expect(fid.logits.max_abs_err < 3e-4);
        try testing.expect(fid.logits.rel_l2 < 3e-4);
        try testing.expect(fid.argmax_match);
        try testing.expectEqualSlices(u32, sess_full.activeRecallBlocks(), sess_c.activeRecallBlocks());

        for (0..4) |li| {
            const is_gdn = (pw.config.dec_gdn_mask[0] & (@as(u64, 1) << @intCast(li))) != 0;
            if (!is_gdn) continue;
            var st_ref = try sess_full.readSwaGdnLayerState(allocator, li);
            defer st_ref.deinit();
            var st_c = try sess_c.readSwaGdnLayerState(allocator, li);
            defer st_c.deinit();
            const ssm_f = try p5.computeTensorFidelity(st_ref.ssm_state, st_c.ssm_state);
            const conv_f = try p5.computeTensorFidelity(st_ref.conv_state, st_c.conv_state);
            try testing.expect(ssm_f.max_abs_err < 3e-4);
            try testing.expect(conv_f.max_abs_err < 3e-4);
        }
    }

    // Verify streamed multi-turn appendTokens in .hier_gen matches monolithic prefill strictly (< 3e-4)!
    var sess_app = try metal.MetalSession.init(allocator, &device, &kernels, &gpu_w, cfg_g2);
    defer sess_app.deinit();
    try sess_app.prefill(prompt[0..29]);
    try sess_app.appendTokens(prompt[29..61]);
    try sess_app.appendTokens(prompt[61..]);
    const app_fid = try p5.computeLogitFidelity(ref_logits, try sess_app.nextLogits(), prompt[82]);
    try testing.expect(!app_fid.logits.has_non_finite);
    try testing.expect(app_fid.logits.max_abs_err < 3e-4);
    try testing.expect(app_fid.logits.rel_l2 < 3e-4);
    try testing.expect(app_fid.argmax_match);
    try testing.expectEqualSlices(u32, sess_full.activeRecallBlocks(), sess_app.activeRecallBlocks());
}

fn gpuTestAllExactReductionMatchesDD() !void {
    const allocator = testing.allocator;
    var device = try metal.Device.initDefault();
    defer device.deinit();
    var kernels = try metal.PhotonKernelLib.init(&device);
    defer kernels.deinit();

    var pw = try buildSyntheticHybridPhotonG2(allocator, 2026_5205, 16, 4);
    defer pw.deinit();
    var gpu_w = try metal.MetalPhotonWeights.uploadFromPhotonWeights(allocator, &device, &pw, .{ .storage_mode = .shared });
    defer gpu_w.deinit();

    var prompt: [80]u32 = undefined;
    for (&prompt, 0..) |*tok, i| tok.* = @intCast((i * 13 + 9) % 64);

    // 1. DD exact dense causal reference
    var sess_dd = try metal.MetalSession.init(allocator, &device, &kernels, &gpu_w, .{
        .mode = .hier_gen,
        .max_context_tokens = 256,
        .sampling = .{ .mode = .greedy },
        .phase5_oracle_mode = .dd,
    });
    defer sess_dd.deinit();
    try sess_dd.prefill(&prompt);

    // 2. G2 causal_group_frontier with K >= total_blocks (5 blocks) + exact_kv_oracle => ZERO summaries!
    var sess_g2_exact = try metal.MetalSession.init(allocator, &device, &kernels, &gpu_w, .{
        .mode = .hier_gen,
        .max_context_tokens = 256,
        .sampling = .{ .mode = .greedy },
        .sparse_recall_top_k_override = 16,
        .one_softmax_bg_mode = .hier_adaptive,
        .sparse_router_mode = .mean_key_q,
        .recall_repr_mode = .exact_kv_oracle,
        .phase5_oracle_mode = .hd,
        .phase5_prefill_mode = .causal_group_frontier,
        .prefill_group_q = 32,
    });
    defer sess_g2_exact.deinit();
    try sess_g2_exact.prefill(&prompt);

    // Zero background summary dispatches because K >= elig_blocks covers [0, h) 100% exactly!
    try testing.expectEqual(@as(u64, 0), sess_g2_exact.gpu_stats.p5_causal_prefill_bg_dispatches);

    const fid = try p5.computeLogitFidelity(try sess_dd.nextLogits(), try sess_g2_exact.nextLogits(), prompt[79]);
    try testing.expect(!fid.logits.has_non_finite);
    try testing.expect(fid.logits.max_abs_err < 2e-4);
    try testing.expect(fid.logits.rel_l2 < 2e-4);
    try testing.expect(fid.kl_ref_to_cand < 1e-8);
    try testing.expect(fid.argmax_match);

    for (0..4) |li| {
        const is_gdn = (pw.config.dec_gdn_mask[0] & (@as(u64, 1) << @intCast(li))) != 0;
        if (is_gdn) {
            var st_dd = try sess_dd.readSwaGdnLayerState(allocator, li);
            defer st_dd.deinit();
            var st_g2 = try sess_g2_exact.readSwaGdnLayerState(allocator, li);
            defer st_g2.deinit();
            const ssm_f = try p5.computeTensorFidelity(st_dd.ssm_state, st_g2.ssm_state);
            const conv_f = try p5.computeTensorFidelity(st_dd.conv_state, st_g2.conv_state);
            try testing.expect(ssm_f.max_abs_err < 2e-4);
            try testing.expect(conv_f.max_abs_err < 2e-4);
        } else {
            var kv_dd = try sess_dd.readOracleExactKvLayer(allocator, li, 0, prompt.len);
            defer kv_dd.deinit();
            var kv_g2 = try sess_g2_exact.readOracleExactKvLayer(allocator, li, 0, prompt.len);
            defer kv_g2.deinit();
            const kf = try p5.computeTensorFidelity(kv_dd.k, kv_g2.k);
            const vf = try p5.computeTensorFidelity(kv_dd.v, kv_g2.v);
            try testing.expect(kf.max_abs_err < 2e-4);
            try testing.expect(vf.max_abs_err < 2e-4);
        }
    }
}

fn gpuTestGdnRecGenBoundaryParity() !void {
    const allocator = testing.allocator;
    var device = try metal.Device.initDefault();
    defer device.deinit();
    var kernels = try metal.PhotonKernelLib.init(&device);
    defer kernels.deinit();

    var pw = try buildSyntheticHybridPhotonG2(allocator, 2026_5206, 16, 4);
    defer pw.deinit();
    var gpu_w = try metal.MetalPhotonWeights.uploadFromPhotonWeights(allocator, &device, &pw, .{ .storage_mode = .shared });
    defer gpu_w.deinit();

    var prompt: [80]u32 = undefined;
    for (&prompt, 0..) |*tok, i| tok.* = @intCast((i * 23 + 11) % 64);

    // 1. DD RecGen reference
    var sess_dd = try metal.MetalSession.init(allocator, &device, &kernels, &gpu_w, .{
        .mode = .rec_gen,
        .max_context_tokens = 256,
        .sampling = .{ .mode = .greedy },
        .phase5_oracle_mode = .dd,
    });
    defer sess_dd.deinit();
    try sess_dd.prefill(&prompt);

    // 2. HD RecGen with all-exact recall (K=16 >= 5 blocks, exact_kv_oracle)
    var sess_hd = try metal.MetalSession.init(allocator, &device, &kernels, &gpu_w, .{
        .mode = .rec_gen,
        .max_context_tokens = 256,
        .sampling = .{ .mode = .greedy },
        .sparse_recall_top_k_override = 16,
        .one_softmax_bg_mode = .hier_adaptive,
        .sparse_router_mode = .mean_key_q,
        .recall_repr_mode = .exact_kv_oracle,
        .phase5_oracle_mode = .hd,
        .prefill_group_q = 32,
    });
    defer sess_hd.deinit();
    try sess_hd.prefill(&prompt);

    // 3. HS RecGen (deployable compressed_kv_int8 + hier_adaptive)
    var sess_hs = try metal.MetalSession.init(allocator, &device, &kernels, &gpu_w, .{
        .mode = .rec_gen,
        .max_context_tokens = 256,
        .sampling = .{ .mode = .greedy },
        .sparse_recall_top_k_override = 2,
        .one_softmax_bg_mode = .hier_adaptive,
        .sparse_router_mode = .mean_key_q,
        .recall_repr_mode = .compressed_kv_int8,
        .phase5_oracle_mode = .hs,
        .prefill_group_q = 32,
    });
    defer sess_hs.deinit();
    try sess_hs.prefill(&prompt);

    // First target logits match between DD and all-exact HD!
    const f0 = try p5.computeLogitFidelity(try sess_dd.nextLogits(), try sess_hd.nextLogits(), prompt[79]);
    try testing.expect(f0.logits.max_abs_err < 2e-4);
    try testing.expect(f0.argmax_match);

    // Run 8 RecGen decode steps on DD, HD, HS: lower_encoder_decode_dispatches MUST be 0 on all three!
    for (0..8) |si| {
        const tok: u32 = @intCast((si * 5 + 1) % 64);
        _ = try sess_dd.stepForcedToken(tok);
        _ = try sess_hd.stepForcedToken(tok);
        _ = try sess_hs.stepForcedToken(tok);
    }
    try testing.expectEqual(@as(u64, 0), sess_dd.gpu_stats.lower_encoder_decode_dispatches);
    try testing.expectEqual(@as(u64, 0), sess_hd.gpu_stats.lower_encoder_decode_dispatches);
    try testing.expectEqual(@as(u64, 0), sess_hs.gpu_stats.lower_encoder_decode_dispatches);

    const f8 = try p5.computeLogitFidelity(try sess_dd.nextLogits(), try sess_hd.nextLogits(), 3);
    try testing.expect(f8.logits.max_abs_err < 3e-4);
    try testing.expect(f8.argmax_match);
}

test "AWSP-P5-G2-PREFILL-GPU: causal group frontier SDPA kernel parity vs CPU reference" {
    try gpuTestKernelParityVsCpu();
}

test "AWSP-P5-G2-PREFILL-GPU: strict prefix invariance under differing future suffixes" {
    try gpuTestPrefixInvariance();
}

test "AWSP-P5-G2-PREFILL-GPU: fixed-history chunk equality across chunk sizes 1, 7, 16, 63, 64 and appendTokens" {
    try gpuTestFixedHistoryChunkEquality();
}

test "AWSP-P5-G2-PREFILL-GPU: all-exact reduction matches DD dense causal reference" {
    try gpuTestAllExactReductionMatchesDD();
}

test "AWSP-P5-G2-PREFILL-GPU: GDN and RecGen boundary parity with zero lower-encoder decode dispatches" {
    try gpuTestGdnRecGenBoundaryParity();
}
