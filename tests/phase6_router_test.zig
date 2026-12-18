const std = @import("std");
const testing = std.testing;
const refract = @import("refract");

const metal = refract.metal;
const p6r = metal.photon_router_p6;
const photon = refract.photon;
const generation = refract.generation;
const mem_tel = metal.memory_telemetry;
const reference = refract.reference;

fn computeExactBlockLogSumExp(
    q_h: []const f32,
    k_tokens: []const f32,
    blk: usize,
    kh: usize,
    block_size: usize,
    n_kv_heads: usize,
    head_dim: usize,
) struct { max_logit: f64, lse: f64 } {
    const kv_stride = n_kv_heads * head_dim;
    const scale: f64 = 1.0 / @sqrt(@as(f64, @floatFromInt(head_dim)));
    var max_s: f64 = -std.math.inf(f64);
    var sum_e: f64 = 0.0;
    for (0..block_size) |s| {
        const base = (blk * block_size + s) * kv_stride + kh * head_dim;
        var dot: f64 = 0.0;
        for (0..head_dim) |d| {
            dot += @as(f64, q_h[d]) * @as(f64, k_tokens[base + d]);
        }
        const sc = dot * scale;
        if (s == 0) {
            max_s = sc;
            sum_e = 1.0;
        } else {
            const nm = @max(max_s, sc);
            sum_e = sum_e * @exp(max_s - nm) + @exp(sc - nm);
            max_s = nm;
        }
    }
    return .{
        .max_logit = max_s,
        .lse = max_s + @log(sum_e),
    };
}

fn allocAndUpload(
    dev: *metal.Device,
    comptime T: type,
    data: []const T,
) !metal.Buffer {
    const byte_len = @max(data.len * @sizeOf(T), @sizeOf(u32));
    var buf = try dev.allocShared(byte_len);
    errdefer buf.deinit();
    if (data.len > 0) {
        try buf.writeSlice(T, data);
    } else {
        @memset(try buf.asBytesMut(), 0);
    }
    return buf;
}

test "P6-G2-certified-outward-extrema-bounds" {
    const allocator = testing.allocator;
    const num_blocks: usize = 24;
    const block_size: usize = 16;
    const n_heads: usize = 12;
    const n_kv_heads: usize = 2; // 6:1 GQA
    const head_dim: usize = 64;
    const kv_stride = n_kv_heads * head_dim;

    var rng = reference.DeterministicRng.init(0x6201_CAFE);
    const k_tokens = try allocator.alloc(f32, num_blocks * block_size * kv_stride);
    defer allocator.free(k_tokens);
    const q = try allocator.alloc(f32, n_heads * head_dim);
    defer allocator.free(q);

    for (q) |*v| v.* = rng.nextNormal(0.9);
    for (k_tokens) |*v| v.* = rng.nextNormal(1.2);

    // Inject adversarial blocks:
    // - block 0: all negative extreme values
    // - block 1: all positive tiny values
    // - block 2: half-block needle (first 8 tokens = +3.5 * q[0], second 8 tokens = -2.5 * q[0])
    for (0..block_size) |s| {
        const b0 = (0 * block_size + s) * kv_stride;
        const b1 = (1 * block_size + s) * kv_stride;
        for (0..kv_stride) |c| {
            k_tokens[b0 + c] = -15.0 - @as(f32, @floatFromInt((s * 7 + c) % 19)) * 0.37;
            k_tokens[b1 + c] = 1.0e-5 + @as(f32, @floatFromInt((s + c) % 5)) * 1.0e-6;
        }
        const b2 = (2 * block_size + s) * kv_stride;
        for (0..head_dim) |d| {
            k_tokens[b2 + d] = if (s < 8) 3.5 * q[d] else -2.5 * q[d];
        }
    }

    var ext1 = try p6r.buildCertifiedExtremaI8(allocator, k_tokens, num_blocks, block_size, 1, n_kv_heads, head_dim);
    defer ext1.deinit();
    var ext2 = try p6r.buildCertifiedExtremaI8(allocator, k_tokens, num_blocks, block_size, 2, n_kv_heads, head_dim);
    defer ext2.deinit();

    // 1. Verify strict outward-rounding interval containment for BOTH sb=1 and sb=2.
    for ([_]*const p6r.CertifiedExtremaI8Store{ &ext1, &ext2 }) |ext| {
        const b_sub = block_size / ext.subblock_count;
        for (0..num_blocks) |blk| {
            for (0..ext.subblock_count) |sb| {
                const entry = blk * ext.subblock_count + sb;
                for (0..n_kv_heads) |kh| {
                    const sc = ext.scales[entry * n_kv_heads + kh];
                    const base = entry * kv_stride + kh * head_dim;
                    for (0..b_sub) |s| {
                        const tok = blk * block_size + sb * b_sub + s;
                        const k_base = tok * kv_stride + kh * head_dim;
                        for (0..head_dim) |d| {
                            const kv = k_tokens[k_base + d];
                            const lo = @as(f32, @floatFromInt(ext.k_min_i8[base + d])) * sc;
                            const hi = @as(f32, @floatFromInt(ext.k_max_i8[base + d])) * sc;
                            try testing.expect(lo <= kv + 1.0e-6);
                            try testing.expect(hi + 1.0e-6 >= kv);
                        }
                    }
                }
            }
        }
    }

    // 2. Verify certified Stage-1 max-logit & log-mass upper bounds across all blocks & heads,
    //    and verify B_sub=8 (sb=2) is strictly tighter than B_sub=16 (sb=1) on half-block needle block 2.
    const gsize = n_heads / n_kv_heads;
    for (0..n_heads) |h| {
        const kh = h / gsize;
        const q_h = q[h * head_dim .. (h + 1) * head_dim];
        for (0..num_blocks) |blk| {
            const exact = computeExactBlockLogSumExp(q_h, k_tokens, blk, kh, block_size, n_kv_heads, head_dim);
            const b1 = p6r.scoreBlockExtremaI8Head(q_h, ext1.k_min_i8, ext1.k_max_i8, ext1.scales, blk, kh, block_size, 1, n_kv_heads, head_dim);
            const b2 = p6r.scoreBlockExtremaI8Head(q_h, ext2.k_min_i8, ext2.k_max_i8, ext2.scales, blk, kh, block_size, 2, n_kv_heads, head_dim);

            try testing.expect(@as(f64, b1.max_logit_ub) + 1.0e-4 >= exact.max_logit);
            try testing.expect(@as(f64, b2.max_logit_ub) + 1.0e-4 >= exact.max_logit);
            try testing.expect(@as(f64, b1.log_mass_ub) + 1.0e-4 >= exact.lse);
            try testing.expect(@as(f64, b2.log_mass_ub) + 1.0e-4 >= exact.lse);
        }
    }
    const b1_needle = p6r.scoreBlockExtremaI8Head(q[0..head_dim], ext1.k_min_i8, ext1.k_max_i8, ext1.scales, 2, 0, block_size, 1, n_kv_heads, head_dim);
    const b2_needle = p6r.scoreBlockExtremaI8Head(q[0..head_dim], ext2.k_min_i8, ext2.k_max_i8, ext2.scales, 2, 0, block_size, 2, n_kv_heads, head_dim);
    try testing.expect(b2_needle.log_mass_ub < b1_needle.log_mass_ub - 0.1);

    // 3. Verify GPU build_kv_extrema_i8_f32 + p6_stage1_score_extrema_i8_f32 parity against CPU (sb=1 and sb=2).
    var dev = try metal.Device.initDefault();
    defer dev.deinit();
    var queue = try metal.CommandQueue.init(&dev);
    defer queue.deinit();
    var lib = try metal.PhotonKernelLib.init(&dev);
    defer lib.deinit();

    var k_buf = try allocAndUpload(&dev, f32, k_tokens);
    defer k_buf.deinit();
    var q_buf = try allocAndUpload(&dev, f32, q);
    defer q_buf.deinit();

    const s1_cpu = try allocator.alloc(f32, n_heads * num_blocks);
    defer allocator.free(s1_cpu);
    const s1_gpu = try allocator.alloc(f32, n_heads * num_blocks);
    defer allocator.free(s1_gpu);

    for ([_]struct { sb: usize, ext: *const p6r.CertifiedExtremaI8Store }{
        .{ .sb = 1, .ext = &ext1 },
        .{ .sb = 2, .ext = &ext2 },
    }) |tc| {
        const entries = num_blocks * tc.sb;
        var k_min_buf = try dev.allocShared(entries * kv_stride);
        defer k_min_buf.deinit();
        var k_max_buf = try dev.allocShared(entries * kv_stride);
        defer k_max_buf.deinit();
        var sc_buf = try dev.allocShared(entries * n_kv_heads * @sizeOf(f32));
        defer sc_buf.deinit();
        var s1_buf = try dev.allocShared(n_heads * num_blocks * @sizeOf(f32));
        defer s1_buf.deinit();

        var cmd = try queue.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoder();
        try lib.encodeBuildKvExtremaI8(
            &enc,
            metal.BufferSlice.whole(&k_buf),
            metal.BufferSlice.whole(&k_min_buf),
            metal.BufferSlice.whole(&k_max_buf),
            metal.BufferSlice.whole(&sc_buf),
            0,
            0,
            num_blocks,
            block_size,
            tc.sb,
            0,
            n_kv_heads,
            head_dim,
        );
        try lib.encodeP6Stage1ScoreExtremaI8(
            &enc,
            metal.BufferSlice.whole(&q_buf),
            metal.BufferSlice.whole(&k_min_buf),
            metal.BufferSlice.whole(&k_max_buf),
            metal.BufferSlice.whole(&sc_buf),
            metal.BufferSlice.whole(&s1_buf),
            num_blocks,
            block_size,
            tc.sb,
            n_heads,
            n_kv_heads,
            head_dim,
        );
        enc.end();
        _ = try cmd.commitAndWait(null, "p6_g2_extrema_parity");

        const gpu_min = try k_min_buf.asSliceConst(i8);
        const gpu_max = try k_max_buf.asSliceConst(i8);
        const gpu_sc = try sc_buf.asSliceConst(f32);
        try testing.expectEqualSlices(i8, tc.ext.k_min_i8, gpu_min[0..tc.ext.k_min_i8.len]);
        try testing.expectEqualSlices(i8, tc.ext.k_max_i8, gpu_max[0..tc.ext.k_max_i8.len]);
        for (tc.ext.scales, 0..) |cs, idx| {
            try testing.expectApproxEqAbs(cs, gpu_sc[idx], 1.0e-6);
        }

        try p6r.cpuStage1ScoreExtremaI8(
            q,
            tc.ext.k_min_i8,
            tc.ext.k_max_i8,
            tc.ext.scales,
            num_blocks,
            block_size,
            tc.sb,
            n_heads,
            n_kv_heads,
            head_dim,
            s1_cpu,
        );
        try s1_buf.readSlice(f32, s1_gpu);
        for (s1_cpu, 0..) |cv, idx| {
            try testing.expectApproxEqAbs(cv, s1_gpu[idx], 2.0e-5);
        }
    }
}

test "P6-G2-submodular-vs-bruteforce-and-ties" {
    const allocator = testing.allocator;

    // 1. Small-N brute-force comparison of greedy capped-submodular F_tau(S) (N=8, K=3, 6 heads).
    const n_cand: usize = 8;
    const n_heads: usize = 6;
    const k_sel: usize = 3;
    const tau: f32 = 0.75;
    const scores = try allocator.alloc(f32, n_heads * n_cand);
    defer allocator.free(scores);

    // Construct multi-head specialized blocks:
    // - block 0 (sink): tiny score -50 everywhere (tests pinning separately below)
    // - heads 0,1 prefer block 2; heads 2,3 prefer block 5; heads 4,5 prefer block 7
    // - block 3 has medium score across all heads (decoy)
    for (0..n_heads) |h| {
        for (0..n_cand) |j| {
            var s: f32 = -4.0;
            if (j == 0) s = -50.0;
            if (j == 3) s = 1.1;
            if ((h == 0 or h == 1) and j == 2) s = 4.2;
            if ((h == 2 or h == 3) and j == 5) s = 4.1;
            if ((h == 4 or h == 5) and j == 7) s = 4.0;
            scores[h * n_cand + j] = s;
        }
    }
    const sl_blocks = [_]u32{ 0, 1, 2, 3, 4, 5, 6, 7 };
    const sl_slots = [_]u32{ 0, 1, 2, 3, 4, 5, 6, 7 };
    const head_w = [_]f32{ 1.2, 1.0, 1.1, 0.9, 1.3, 0.8 };

    // Compute exact normalized probs for brute-force oracle.
    const probs = try allocator.alloc(f32, n_heads * n_cand);
    defer allocator.free(probs);
    for (0..n_heads) |h| {
        var mx: f32 = -std.math.inf(f32);
        for (0..n_cand) |j| mx = @max(mx, scores[h * n_cand + j]);
        var sm: f32 = 0.0;
        for (0..n_cand) |j| {
            probs[h * n_cand + j] = @exp(scores[h * n_cand + j] - mx);
            sm += probs[h * n_cand + j];
        }
        for (0..n_cand) |j| probs[h * n_cand + j] /= sm;
    }

    var opt_val: f64 = -1.0;
    for (0..n_cand) |a| {
        for (a + 1..n_cand) |b| {
            for (b + 1..n_cand) |c| {
                const idx = [_]usize{ a, b, c };
                const v = p6r.evaluateSubmodularObjectiveF64(probs, n_cand, n_heads, &head_w, tau, &idx);
                if (v > opt_val) opt_val = v;
            }
        }
    }

    var out_b: [k_sel]u32 = undefined;
    var out_s: [k_sel]u32 = undefined;
    const cfg_nopin = p6r.RouterP6Config{
        .k_min = k_sel,
        .k_max = k_sel,
        .pin_sink_blocks = 0,
        .submodular_tau = tau,
    };
    const res_nopin = try p6r.cpuSelectSubmodularTopK(
        allocator,
        scores,
        &sl_blocks,
        &sl_slots,
        n_cand,
        n_cand,
        n_heads,
        &head_w,
        cfg_nopin,
        &out_b,
        &out_s,
        null,
    );
    try testing.expectEqual(@as(usize, 3), res_nopin.chosen_k);
    try testing.expectEqualSlices(u32, &[_]u32{ 2, 5, 7 }, &out_b);
    const nemhauser_bound = (1.0 - @exp(@as(f64, -1.0))) * opt_val;
    try testing.expect(res_nopin.coverage_value + 1.0e-5 >= nemhauser_bound);
    try testing.expectApproxEqAbs(opt_val, res_nopin.coverage_value, 1.0e-5);

    // 2. Sink-block-0 pinning even when block 0 has tiny score -50!
    const cfg_pin = p6r.RouterP6Config{
        .k_min = k_sel,
        .k_max = k_sel,
        .pin_sink_blocks = 1,
        .submodular_tau = tau,
    };
    const res_pin = try p6r.cpuSelectSubmodularTopK(
        allocator,
        scores,
        &sl_blocks,
        &sl_slots,
        n_cand,
        n_cand,
        n_heads,
        &head_w,
        cfg_pin,
        &out_b,
        &out_s,
        null,
    );
    try testing.expectEqual(@as(usize, 3), res_pin.chosen_k);
    try testing.expectEqual(@as(u32, 0), out_b[0]); // block 0 pinned unconditionally!

    // 3. Deterministic smallest-blk_id tie-breaking + NaN/-inf sentinel safety.
    const tie_scores = try allocator.alloc(f32, 2 * 6);
    defer allocator.free(tie_scores);
    for (0..2) |h| {
        tie_scores[h * 6 + 0] = -std.math.inf(f32); // sentinel -inf
        tie_scores[h * 6 + 1] = std.math.nan(f32); // sentinel NaN
        tie_scores[h * 6 + 2] = 2.0; // blk 10
        tie_scores[h * 6 + 3] = 2.0; // blk 4 (smaller blk_id must win tie!)
        tie_scores[h * 6 + 4] = 2.0; // blk 7 (second smallest must win next!)
        tie_scores[h * 6 + 5] = 0.1; // blk 1
    }
    const tie_blks = [_]u32{ 9, 8, 10, 4, 7, 1 };
    const tie_slots = [_]u32{ 0, 1, 2, 3, 4, 5 };
    var tie_out_b: [2]u32 = undefined;
    var tie_out_s: [2]u32 = undefined;
    const res_tie = try p6r.cpuSelectSubmodularTopK(
        allocator,
        tie_scores,
        &tie_blks,
        &tie_slots,
        6,
        6,
        2,
        null,
        .{ .k_min = 2, .k_max = 2, .pin_sink_blocks = 0, .submodular_tau = 0.75 },
        &tie_out_b,
        &tie_out_s,
        null,
    );
    try testing.expectEqual(@as(usize, 2), res_tie.chosen_k);
    try testing.expectEqualSlices(u32, &[_]u32{ 4, 7 }, &tie_out_b);

    // 4. Budgeted adaptive-K: early stop on concentrated heads vs saturation on diffuse heads.
    const conc_scores = try allocator.alloc(f32, 4 * 8);
    defer allocator.free(conc_scores);
    const diff_scores = try allocator.alloc(f32, 4 * 8);
    defer allocator.free(diff_scores);
    for (0..4) |h| {
        for (0..8) |j| {
            conc_scores[h * 8 + j] = if (j == 0 or j == 1) 8.0 else -8.0;
            diff_scores[h * 8 + j] = 0.0; // uniform mass = 1/8 per block
        }
    }
    var ad_b: [6]u32 = undefined;
    var ad_s: [6]u32 = undefined;
    const cfg_adapt = p6r.RouterP6Config{
        .k_min = 2,
        .k_max = 6,
        .pin_sink_blocks = 1,
        .submodular_tau = 0.75,
        .adaptive_coverage_threshold = 0.85,
    };
    const res_conc = try p6r.cpuSelectSubmodularTopK(allocator, conc_scores, &sl_blocks, &sl_slots, 8, 8, 4, null, cfg_adapt, &ad_b, &ad_s, null);
    try testing.expectEqual(@as(usize, 2), res_conc.chosen_k);
    try testing.expect(res_conc.adaptive_stopped);
    try testing.expect(!res_conc.budget_saturated);

    const res_diff = try p6r.cpuSelectSubmodularTopK(allocator, diff_scores, &sl_blocks, &sl_slots, 8, 8, 4, null, cfg_adapt, &ad_b, &ad_s, null);
    try testing.expectEqual(@as(usize, 6), res_diff.chosen_k);
    try testing.expect(!res_diff.adaptive_stopped);
    try testing.expect(res_diff.budget_saturated);
}

test "P6-G2-gpu-vs-cpu-e2e-parity" {
    const allocator = testing.allocator;
    const elig_blocks: usize = 40;
    const block_size: usize = 16;
    const subblock_count: usize = 2;
    const n_heads: usize = 12;
    const n_kv_heads: usize = 2;
    const head_dim: usize = 64;
    const kv_stride = n_kv_heads * head_dim;
    const shortlist_cap: usize = 24;
    const k_max: usize = 8;
    const prefix_len: usize = 8;
    const swa_window: usize = 32;
    const ring_cap: usize = 64;
    const start_tok_pos: usize = elig_blocks * block_size + 19;
    const bg_l0_log_w: f32 = @log(@as(f32, @floatFromInt(block_size)));

    var rng = reference.DeterministicRng.init(0x6203_BEEF);
    const q = try allocator.alloc(f32, n_heads * head_dim);
    defer allocator.free(q);
    const k_tokens = try allocator.alloc(f32, elig_blocks * block_size * kv_stride);
    defer allocator.free(k_tokens);
    const v_tokens = try allocator.alloc(f32, elig_blocks * block_size * kv_stride);
    defer allocator.free(v_tokens);
    for (q) |*x| x.* = rng.nextNormal(0.8);
    for (k_tokens) |*x| x.* = rng.nextNormal(0.9);
    for (v_tokens) |*x| x.* = rng.nextNormal(0.7);

    // Plant strong distinct peaks so shortlist & submodular selection have clear margins.
    const gsize = n_heads / n_kv_heads;
    const planted = [_]usize{ 5, 11, 17, 23, 29, 34 };
    for (planted, 0..) |pblk, pi| {
        const h = pi * 2;
        const kh = h / gsize;
        const base = (pblk * block_size + 3) * kv_stride + kh * head_dim;
        for (0..head_dim) |d| {
            k_tokens[base + d] = 2.6 * q[h * head_dim + d];
        }
    }

    // Map blocks to compressed KV slots with a few evicted blocks (INVALID_CKV_SLOT).
    const slot_cap: usize = 34;
    const block_to_slot = try allocator.alloc(u32, elig_blocks);
    defer allocator.free(block_to_slot);
    var next_slot: u32 = 0;
    for (0..elig_blocks) |b| {
        if (b == 3 or b == 14 or b == 25 or b == 31 or b == 37 or b == 39) {
            block_to_slot[b] = p6r.INVALID_CKV_SLOT;
        } else {
            block_to_slot[b] = next_slot;
            next_slot += 1;
        }
    }

    // Mask out 2 blocks (block 6 and block 19) to verify mask handling on both CPU and GPU.
    const block_mask = try allocator.alloc(u32, elig_blocks);
    defer allocator.free(block_mask);
    @memset(block_mask, 1);
    block_mask[6] = 0;
    block_mask[19] = 0;

    // Build CPU reference extrema + compressed INT8 K & V.
    var ext = try p6r.buildCertifiedExtremaI8(allocator, k_tokens, elig_blocks, block_size, subblock_count, n_kv_heads, head_dim);
    defer ext.deinit();
    var ckv_k = try p6r.quantizeKeysToCompressedI8(allocator, k_tokens, block_to_slot, slot_cap, block_size, n_kv_heads, head_dim);
    defer ckv_k.deinit();
    var ckv_v = try p6r.quantizeKeysToCompressedI8(allocator, v_tokens, block_to_slot, slot_cap, block_size, n_kv_heads, head_dim);
    defer ckv_v.deinit();

    // Prefix, SWA ring, and L0/indexed background summaries.
    const k_pref = try allocator.alloc(f32, prefix_len * kv_stride);
    defer allocator.free(k_pref);
    const v_pref = try allocator.alloc(f32, prefix_len * kv_stride);
    defer allocator.free(v_pref);
    const k_ring = try allocator.alloc(f32, ring_cap * kv_stride);
    defer allocator.free(k_ring);
    const v_ring = try allocator.alloc(f32, ring_cap * kv_stride);
    defer allocator.free(v_ring);
    const k_bg = try allocator.alloc(f32, elig_blocks * kv_stride);
    defer allocator.free(k_bg);
    const v_bg = try allocator.alloc(f32, elig_blocks * kv_stride);
    defer allocator.free(v_bg);
    for (k_pref) |*x| x.* = rng.nextNormal(0.6);
    for (v_pref) |*x| x.* = rng.nextNormal(0.6);
    for (k_ring) |*x| x.* = rng.nextNormal(0.6);
    for (v_ring) |*x| x.* = rng.nextNormal(0.6);
    for (k_bg) |*x| x.* = rng.nextNormal(0.4);
    for (v_bg) |*x| x.* = rng.nextNormal(0.4);

    const bg_count: usize = 10;
    const bg_node_ids = [_]u32{ 1, 2, 4, 8, 12, 16, 20, 24, 28, 32 };
    const bg_log_w = [_]f32{ 2.77, 2.77, 3.46, 2.77, -1.0e20, 2.77, 3.46, 2.77, 2.77, 2.77 };

    const cfg = p6r.RouterP6Config{
        .block_size = block_size,
        .subblock_count = subblock_count,
        .shortlist_alpha = 3,
        .max_shortlist = shortlist_cap,
        .k_min = k_max,
        .k_max = k_max,
        .pin_sink_blocks = 1,
        .stage2_inv_temp = 1.0,
        .submodular_tau = 0.75,
        .adaptive_coverage_threshold = 0.0,
        .evicted_slack_bias = 0.5,
        .require_resident_for_exact = true,
    };

    const bitset_words = (elig_blocks + 31) / 32;
    const cpu_sel_blocks = try allocator.alloc(u32, k_max);
    defer allocator.free(cpu_sel_blocks);
    const cpu_sel_slots = try allocator.alloc(u32, k_max);
    defer allocator.free(cpu_sel_slots);
    const cpu_bitset = try allocator.alloc(u32, bitset_words);
    defer allocator.free(cpu_bitset);

    const cpu_res = try p6r.cpuRouteOptionG2B(
        allocator,
        q,
        &ext,
        &ckv_k,
        block_to_slot,
        block_mask,
        elig_blocks,
        n_heads,
        null,
        cfg,
        cpu_sel_blocks,
        cpu_sel_slots,
        cpu_bitset,
    );
    try testing.expectEqual(@as(usize, k_max), cpu_res.chosen_k);
    try testing.expectEqual(@as(u32, 0), cpu_sel_blocks[0]); // sink 0 pinned

    const cpu_sdpa_l0 = try p6r.cpuCausalSdpaSwaCkvI8BgIndirect(
        allocator,
        q,
        k_pref,
        v_pref,
        ckv_k.k_i8,
        ckv_v.k_i8,
        ckv_k.k_scales,
        ckv_v.k_scales,
        cpu_sel_slots,
        cpu_res.chosen_k,
        k_ring,
        v_ring,
        k_bg,
        v_bg,
        &bg_log_w,
        &bg_node_ids,
        cpu_bitset,
        prefix_len,
        elig_blocks,
        bg_count,
        true,
        bg_l0_log_w,
        block_size,
        swa_window,
        start_tok_pos,
        ring_cap,
        n_heads,
        n_kv_heads,
        head_dim,
    );
    defer allocator.free(cpu_sdpa_l0);

    const cpu_sdpa_idx = try p6r.cpuCausalSdpaSwaCkvI8BgIndirect(
        allocator,
        q,
        k_pref,
        v_pref,
        ckv_k.k_i8,
        ckv_v.k_i8,
        ckv_k.k_scales,
        ckv_v.k_scales,
        cpu_sel_slots,
        cpu_res.chosen_k,
        k_ring,
        v_ring,
        k_bg,
        v_bg,
        &bg_log_w,
        &bg_node_ids,
        cpu_bitset,
        prefix_len,
        elig_blocks,
        bg_count,
        false,
        bg_l0_log_w,
        block_size,
        swa_window,
        start_tok_pos,
        ring_cap,
        n_heads,
        n_kv_heads,
        head_dim,
    );
    defer allocator.free(cpu_sdpa_idx);

    // Run ALL 6 Metal kernels in ONE single CommandBuffer (zero intermediate host syncs!).
    var dev = try metal.Device.initDefault();
    defer dev.deinit();
    var queue = try metal.CommandQueue.init(&dev);
    defer queue.deinit();
    var lib = try metal.PhotonKernelLib.init(&dev);
    defer lib.deinit();

    var q_buf = try allocAndUpload(&dev, f32, q);
    defer q_buf.deinit();
    var k_tok_buf = try allocAndUpload(&dev, f32, k_tokens);
    defer k_tok_buf.deinit();
    var k_ckv_i8_buf = try allocAndUpload(&dev, i8, ckv_k.k_i8);
    defer k_ckv_i8_buf.deinit();
    var v_ckv_i8_buf = try allocAndUpload(&dev, i8, ckv_v.k_i8);
    defer v_ckv_i8_buf.deinit();
    var k_ckv_sc_buf = try allocAndUpload(&dev, f32, ckv_k.k_scales);
    defer k_ckv_sc_buf.deinit();
    var v_ckv_sc_buf = try allocAndUpload(&dev, f32, ckv_v.k_scales);
    defer v_ckv_sc_buf.deinit();
    var b2s_buf = try allocAndUpload(&dev, u32, block_to_slot);
    defer b2s_buf.deinit();
    var mask_buf = try allocAndUpload(&dev, u32, block_mask);
    defer mask_buf.deinit();
    var k_pref_buf = try allocAndUpload(&dev, f32, k_pref);
    defer k_pref_buf.deinit();
    var v_pref_buf = try allocAndUpload(&dev, f32, v_pref);
    defer v_pref_buf.deinit();
    var k_ring_buf = try allocAndUpload(&dev, f32, k_ring);
    defer k_ring_buf.deinit();
    var v_ring_buf = try allocAndUpload(&dev, f32, v_ring);
    defer v_ring_buf.deinit();
    var k_bg_buf = try allocAndUpload(&dev, f32, k_bg);
    defer k_bg_buf.deinit();
    var v_bg_buf = try allocAndUpload(&dev, f32, v_bg);
    defer v_bg_buf.deinit();
    var bg_lw_buf = try allocAndUpload(&dev, f32, &bg_log_w);
    defer bg_lw_buf.deinit();
    var bg_nid_buf = try allocAndUpload(&dev, u32, &bg_node_ids);
    defer bg_nid_buf.deinit();

    const ext_entries = elig_blocks * subblock_count;
    var ext_min_buf = try dev.allocShared(ext_entries * kv_stride);
    defer ext_min_buf.deinit();
    var ext_max_buf = try dev.allocShared(ext_entries * kv_stride);
    defer ext_max_buf.deinit();
    var ext_sc_buf = try dev.allocShared(ext_entries * n_kv_heads * @sizeOf(f32));
    defer ext_sc_buf.deinit();
    var s1_scores_buf = try dev.allocShared(n_heads * elig_blocks * @sizeOf(f32));
    defer s1_scores_buf.deinit();
    var s1_prio_buf = try dev.allocShared(elig_blocks * @sizeOf(f32));
    defer s1_prio_buf.deinit();
    var sl_blks_buf = try dev.allocShared(shortlist_cap * @sizeOf(u32));
    defer sl_blks_buf.deinit();
    var sl_slots_buf = try dev.allocShared(shortlist_cap * @sizeOf(u32));
    defer sl_slots_buf.deinit();
    var sl_cnt_buf = try dev.allocShared(@sizeOf(u32));
    defer sl_cnt_buf.deinit();
    var s2_scores_buf = try dev.allocShared(n_heads * shortlist_cap * @sizeOf(f32));
    defer s2_scores_buf.deinit();
    var dummy_hw_buf = try dev.allocShared(n_heads * @sizeOf(f32));
    defer dummy_hw_buf.deinit();
    var sel_blks_buf = try dev.allocShared(k_max * @sizeOf(u32));
    defer sel_blks_buf.deinit();
    var sel_slots_buf = try dev.allocShared(k_max * @sizeOf(u32));
    defer sel_slots_buf.deinit();
    var router_meta_buf = try dev.allocShared(8 * @sizeOf(u32));
    defer router_meta_buf.deinit();
    @memset(try router_meta_buf.asSliceMut(u32), 0);
    var sel_bitset_buf = try dev.allocShared(bitset_words * @sizeOf(u32));
    defer sel_bitset_buf.deinit();
    var sdpa_l0_out_buf = try dev.allocShared(n_heads * head_dim * @sizeOf(f32));
    defer sdpa_l0_out_buf.deinit();
    var sdpa_idx_out_buf = try dev.allocShared(n_heads * head_dim * @sizeOf(f32));
    defer sdpa_idx_out_buf.deinit();

    var cmd = try queue.beginCommandBuffer();
    defer cmd.deinit();
    var enc = try cmd.beginComputeEncoder();

    // 1) Certified extrema
    try lib.encodeBuildKvExtremaI8(
        &enc,
        metal.BufferSlice.whole(&k_tok_buf),
        metal.BufferSlice.whole(&ext_min_buf),
        metal.BufferSlice.whole(&ext_max_buf),
        metal.BufferSlice.whole(&ext_sc_buf),
        0,
        0,
        elig_blocks,
        block_size,
        subblock_count,
        0,
        n_kv_heads,
        head_dim,
    );
    // 2) Stage-1 extrema scoring
    try lib.encodeP6Stage1ScoreExtremaI8(
        &enc,
        metal.BufferSlice.whole(&q_buf),
        metal.BufferSlice.whole(&ext_min_buf),
        metal.BufferSlice.whole(&ext_max_buf),
        metal.BufferSlice.whole(&ext_sc_buf),
        metal.BufferSlice.whole(&s1_scores_buf),
        elig_blocks,
        block_size,
        subblock_count,
        n_heads,
        n_kv_heads,
        head_dim,
    );
    // 3) Stage-1 head-normalized shortlist selection
    try lib.encodeP6Stage1SelectShortlist(
        &enc,
        metal.BufferSlice.whole(&s1_scores_buf),
        metal.BufferSlice.whole(&b2s_buf),
        metal.BufferSlice.whole(&mask_buf),
        metal.BufferSlice.whole(&s1_prio_buf),
        metal.BufferSlice.whole(&sl_blks_buf),
        metal.BufferSlice.whole(&sl_slots_buf),
        metal.BufferSlice.whole(&sl_cnt_buf),
        elig_blocks,
        n_heads,
        shortlist_cap,
        cfg.pin_sink_blocks,
        true,
    );
    // 4) Stage-2 exact token-level LSE over resident compressed_kv_i8
    try lib.encodeP6Stage2ScoreShortlistCkvI8(
        &enc,
        metal.BufferSlice.whole(&q_buf),
        metal.BufferSlice.whole(&k_ckv_i8_buf),
        metal.BufferSlice.whole(&k_ckv_sc_buf),
        metal.BufferSlice.whole(&s1_scores_buf),
        metal.BufferSlice.whole(&sl_blks_buf),
        metal.BufferSlice.whole(&sl_slots_buf),
        metal.BufferSlice.whole(&sl_cnt_buf),
        metal.BufferSlice.whole(&s2_scores_buf),
        elig_blocks,
        shortlist_cap,
        block_size,
        n_heads,
        n_kv_heads,
        head_dim,
        cfg.evicted_slack_bias,
    );
    // 5) Head-normalized capped-submodular Top-K + bitset
    try lib.encodeP6SelectSubmodularTopK(
        &enc,
        metal.BufferSlice.whole(&s2_scores_buf),
        metal.BufferSlice.whole(&sl_blks_buf),
        metal.BufferSlice.whole(&sl_slots_buf),
        metal.BufferSlice.whole(&sl_cnt_buf),
        metal.BufferSlice.whole(&dummy_hw_buf),
        metal.BufferSlice.whole(&sel_blks_buf),
        metal.BufferSlice.whole(&sel_slots_buf),
        metal.BufferSlice.whole(&router_meta_buf),
        metal.BufferSlice.whole(&sel_bitset_buf),
        elig_blocks,
        shortlist_cap,
        n_heads,
        cfg.k_min,
        cfg.k_max,
        cfg.pin_sink_blocks,
        false,
        cfg.require_resident_for_exact,
        true,
        cfg.stage2_inv_temp,
        cfg.submodular_tau,
        cfg.adaptive_coverage_threshold,
    );
    // 6a) Indirect INT8 recall + bitset-disjoint L0 bg SDPA
    try lib.encodeCausalSdpaSwaCkvI8BgIndirect(
        &enc,
        metal.BufferSlice.whole(&q_buf),
        metal.BufferSlice.whole(&k_pref_buf),
        metal.BufferSlice.whole(&v_pref_buf),
        metal.BufferSlice.whole(&k_ckv_i8_buf),
        metal.BufferSlice.whole(&v_ckv_i8_buf),
        metal.BufferSlice.whole(&k_ckv_sc_buf),
        metal.BufferSlice.whole(&v_ckv_sc_buf),
        metal.BufferSlice.whole(&sel_slots_buf),
        metal.BufferSlice.whole(&router_meta_buf),
        metal.BufferSlice.whole(&k_ring_buf),
        metal.BufferSlice.whole(&v_ring_buf),
        metal.BufferSlice.whole(&k_bg_buf),
        metal.BufferSlice.whole(&v_bg_buf),
        metal.BufferSlice.whole(&bg_lw_buf),
        metal.BufferSlice.whole(&bg_nid_buf),
        metal.BufferSlice.whole(&sel_bitset_buf),
        metal.BufferSlice.whole(&sdpa_l0_out_buf),
        prefix_len,
        elig_blocks,
        bg_count,
        true,
        bg_l0_log_w,
        block_size,
        swa_window,
        start_tok_pos,
        ring_cap,
        n_heads,
        n_kv_heads,
        head_dim,
    );
    // 6b) Indirect INT8 recall + indexed hierarchical bg SDPA
    try lib.encodeCausalSdpaSwaCkvI8BgIndirect(
        &enc,
        metal.BufferSlice.whole(&q_buf),
        metal.BufferSlice.whole(&k_pref_buf),
        metal.BufferSlice.whole(&v_pref_buf),
        metal.BufferSlice.whole(&k_ckv_i8_buf),
        metal.BufferSlice.whole(&v_ckv_i8_buf),
        metal.BufferSlice.whole(&k_ckv_sc_buf),
        metal.BufferSlice.whole(&v_ckv_sc_buf),
        metal.BufferSlice.whole(&sel_slots_buf),
        metal.BufferSlice.whole(&router_meta_buf),
        metal.BufferSlice.whole(&k_ring_buf),
        metal.BufferSlice.whole(&v_ring_buf),
        metal.BufferSlice.whole(&k_bg_buf),
        metal.BufferSlice.whole(&v_bg_buf),
        metal.BufferSlice.whole(&bg_lw_buf),
        metal.BufferSlice.whole(&bg_nid_buf),
        metal.BufferSlice.whole(&sel_bitset_buf),
        metal.BufferSlice.whole(&sdpa_idx_out_buf),
        prefix_len,
        elig_blocks,
        bg_count,
        false,
        bg_l0_log_w,
        block_size,
        swa_window,
        start_tok_pos,
        ring_cap,
        n_heads,
        n_kv_heads,
        head_dim,
    );
    enc.end();
    _ = try cmd.commitAndWait(null, "p6_g2_e2e_single_cb");

    var gpu_meta: [4]u32 = undefined;
    try router_meta_buf.readSlice(u32, &gpu_meta);
    try testing.expectEqual(@as(u32, @intCast(cpu_res.chosen_k)), gpu_meta[0]);
    try testing.expectEqual(@as(u32, @intCast(cpu_res.resident_k)), gpu_meta[1]);
    try testing.expectEqual(@as(u32, if (cpu_res.adaptive_stopped) 1 else 0), gpu_meta[2]);
    try testing.expectEqual(@as(u32, if (cpu_res.budget_saturated) 1 else 0), gpu_meta[3]);

    const gpu_sel_blocks = try allocator.alloc(u32, k_max);
    defer allocator.free(gpu_sel_blocks);
    const gpu_sel_slots = try allocator.alloc(u32, k_max);
    defer allocator.free(gpu_sel_slots);
    const gpu_bitset = try allocator.alloc(u32, bitset_words);
    defer allocator.free(gpu_bitset);
    try sel_blks_buf.readSlice(u32, gpu_sel_blocks);
    try sel_slots_buf.readSlice(u32, gpu_sel_slots);
    try sel_bitset_buf.readSlice(u32, gpu_bitset);

    const g_k: usize = gpu_meta[0];
    try testing.expectEqualSlices(u32, cpu_sel_blocks[0..cpu_res.chosen_k], gpu_sel_blocks[0..g_k]);
    try testing.expectEqualSlices(u32, cpu_sel_slots[0..cpu_res.chosen_k], gpu_sel_slots[0..g_k]);
    try testing.expectEqualSlices(u32, cpu_bitset, gpu_bitset);

    // Verify Stage-1 scratch_prio was cleanly restored to finite [0, 1] for all unmasked blocks (including shortlisted/pinned).
    const gpu_prio = try s1_prio_buf.asSliceConst(f32);
    for (0..elig_blocks) |b| {
        if (block_mask[b] == 0) {
            try testing.expect(!std.math.isFinite(gpu_prio[b]));
        } else {
            try testing.expect(std.math.isFinite(gpu_prio[b]));
            try testing.expect(gpu_prio[b] >= 0.0 and gpu_prio[b] <= 1.0001);
        }
    }
    for (planted) |pblk| {
        try testing.expect(gpu_prio[pblk] > 0.01);
    }

    const gpu_sdpa_l0 = try allocator.alloc(f32, n_heads * head_dim);
    defer allocator.free(gpu_sdpa_l0);
    const gpu_sdpa_idx = try allocator.alloc(f32, n_heads * head_dim);
    defer allocator.free(gpu_sdpa_idx);
    try sdpa_l0_out_buf.readSlice(f32, gpu_sdpa_l0);
    try sdpa_idx_out_buf.readSlice(f32, gpu_sdpa_idx);

    var max_err_l0: f32 = 0.0;
    var max_err_idx: f32 = 0.0;
    for (0..n_heads * head_dim) |i| {
        max_err_l0 = @max(max_err_l0, @abs(cpu_sdpa_l0[i] - gpu_sdpa_l0[i]));
        max_err_idx = @max(max_err_idx, @abs(cpu_sdpa_idx[i] - gpu_sdpa_idx[i]));
    }
    try testing.expect(max_err_l0 < 2.0e-4);
    try testing.expect(max_err_idx < 2.0e-4);
}

test "P6-G2-mass-at-k-vs-mean-key-q" {
    const allocator = testing.allocator;
    const elig_blocks: usize = 128;
    const block_size: usize = 16;
    const n_heads: usize = 12;
    const n_kv_heads: usize = 2;
    const head_dim: usize = 64;
    const kv_stride = n_kv_heads * head_dim;
    const gsize = n_heads / n_kv_heads;
    const k_budget: usize = 8;

    var rng = reference.DeterministicRng.init(0x6204_F00D);
    const q = try allocator.alloc(f32, n_heads * head_dim);
    defer allocator.free(q);
    const k_tokens = try allocator.alloc(f32, elig_blocks * block_size * kv_stride);
    defer allocator.free(k_tokens);

    // Partition each KV head's 6 query heads into 3 orthogonal 16-dim subspaces (2 heads/subspace)
    // so all 12 query heads have a sharp planted needle across the 6 needle blocks.
    @memset(q, 0.0);
    for (0..n_heads) |h| {
        const sub = (h % 3) * 16;
        for (0..16) |i| {
            q[h * head_dim + sub + i] = if ((i & 1) == 0) 2.5 else -2.5;
        }
    }
    for (k_tokens) |*x| x.* = rng.nextNormal(0.18);

    // Plant 6 sharp needle blocks (1 per (kv_head, subspace)) where token 0 strongly matches q[h]
    // while tokens 1..15 cancel the block mean to ~0 (the exact failure mode of mean_key_q!).
    const needles = [_]struct { blk: usize, h: usize }{
        .{ .blk = 13, .h = 0 },
        .{ .blk = 31, .h = 1 },
        .{ .blk = 49, .h = 2 },
        .{ .blk = 69, .h = 6 },
        .{ .blk = 91, .h = 7 },
        .{ .blk = 113, .h = 8 },
    };
    for (needles) |nd| {
        const kh = nd.h / gsize;
        const q_h = q[nd.h * head_dim .. (nd.h + 1) * head_dim];
        for (0..block_size) |s| {
            const base = (nd.blk * block_size + s) * kv_stride + kh * head_dim;
            const coeff: f32 = if (s == 0) 2.8 else -(2.8 / 15.0);
            for (0..head_dim) |d| {
                k_tokens[base + d] = coeff * q_h[d];
            }
        }
    }

    // Add 10 high-mean decoy blocks (moderately aligned across all subspaces, no sharp needle) to fool mean_key_q.
    for (0..10) |di| {
        const dblk = 2 + di * 5;
        for (0..block_size) |s| {
            for (0..n_kv_heads) |kh| {
                const base = (dblk * block_size + s) * kv_stride + kh * head_dim;
                for (0..3) |sub_i| {
                    const q_ref = q[(kh * gsize + sub_i) * head_dim .. (kh * gsize + sub_i + 1) * head_dim];
                    for (sub_i * 16 .. (sub_i + 1) * 16) |d| {
                        k_tokens[base + d] = 0.25 * q_ref[d];
                    }
                }
            }
        }
    }

    const block_to_slot = try allocator.alloc(u32, elig_blocks);
    defer allocator.free(block_to_slot);
    for (0..elig_blocks) |b| block_to_slot[b] = @intCast(b);

    var ckv_k = try p6r.quantizeKeysToCompressedI8(allocator, k_tokens, block_to_slot, elig_blocks, block_size, n_kv_heads, head_dim);
    defer ckv_k.deinit();

    // Compute exact full-attention per-head block mass M[h, b] in FP64.
    const exact_mass = try allocator.alloc(f64, n_heads * elig_blocks);
    defer allocator.free(exact_mass);
    for (0..n_heads) |h| {
        const kh = h / gsize;
        const q_h = q[h * head_dim .. (h + 1) * head_dim];
        var lse_b: [elig_blocks]f64 = undefined;
        var mx: f64 = -std.math.inf(f64);
        for (0..elig_blocks) |b| {
            lse_b[b] = computeExactBlockLogSumExp(q_h, k_tokens, b, kh, block_size, n_kv_heads, head_dim).lse;
            if (lse_b[b] > mx) mx = lse_b[b];
        }
        var denom: f64 = 0.0;
        for (0..elig_blocks) |b| denom += @exp(lse_b[b] - mx);
        for (0..elig_blocks) |b| exact_mass[h * elig_blocks + b] = @exp(lse_b[b] - mx) / denom;
    }

    // Baseline: legacy mean_key_q (block mean key dot query, head-summed top-K with sink 0).
    var mean_scores: [elig_blocks]f64 = @splat(0.0);
    const inv_sqrt_d: f64 = 1.0 / @sqrt(@as(f64, @floatFromInt(head_dim)));
    for (0..elig_blocks) |b| {
        for (0..n_heads) |h| {
            const kh = h / gsize;
            const q_h = q[h * head_dim .. (h + 1) * head_dim];
            var dot_sum: f64 = 0.0;
            for (0..block_size) |s| {
                const base = (b * block_size + s) * kv_stride + kh * head_dim;
                for (0..head_dim) |d| dot_sum += @as(f64, q_h[d]) * @as(f64, k_tokens[base + d]);
            }
            mean_scores[b] += (dot_sum / @as(f64, @floatFromInt(block_size))) * inv_sqrt_d;
        }
    }
    var mean_sel: [k_budget]u32 = undefined;
    var used: [elig_blocks]bool = @splat(false);
    mean_sel[0] = 0;
    used[0] = true;
    for (1..k_budget) |ki| {
        var best_b: usize = 0;
        var best_s: f64 = -std.math.inf(f64);
        for (0..elig_blocks) |b| {
            if (!used[b] and mean_scores[b] > best_s) {
                best_s = mean_scores[b];
                best_b = b;
            }
        }
        used[best_b] = true;
        mean_sel[ki] = @intCast(best_b);
    }

    const evalMassAndNeedles = struct {
        fn run(sel: []const u32, em: []const f64, nds: []const @TypeOf(needles[0])) struct { mass: f64, hits: usize } {
            var total_m: f64 = 0.0;
            for (0..n_heads) |h| {
                for (sel) |b| total_m += em[h * elig_blocks + b];
            }
            var hits: usize = 0;
            for (nds) |nd| {
                for (sel) |b| {
                    if (b == nd.blk) {
                        hits += 1;
                        break;
                    }
                }
            }
            return .{ .mass = total_m / @as(f64, @floatFromInt(n_heads)), .hits = hits };
        }
    }.run;

    const mean_eval = evalMassAndNeedles(&mean_sel, exact_mass, &needles);

    // Evaluate Option G2-B for BOTH subblock_count=1 and subblock_count=2.
    for ([_]usize{ 1, 2 }) |sb| {
        var ext = try p6r.buildCertifiedExtremaI8(allocator, k_tokens, elig_blocks, block_size, sb, n_kv_heads, head_dim);
        defer ext.deinit();

        var g2b_sel_b: [k_budget]u32 = undefined;
        var g2b_sel_s: [k_budget]u32 = undefined;
        const cfg = p6r.RouterP6Config{
            .block_size = block_size,
            .subblock_count = sb,
            .shortlist_alpha = 4,
            .max_shortlist = 32,
            .k_min = k_budget,
            .k_max = k_budget,
            .pin_sink_blocks = 1,
            .submodular_tau = 0.75,
        };
        const res = try p6r.cpuRouteOptionG2B(
            allocator,
            q,
            &ext,
            &ckv_k,
            block_to_slot,
            null,
            elig_blocks,
            n_heads,
            null,
            cfg,
            &g2b_sel_b,
            &g2b_sel_s,
            null,
        );
        try testing.expectEqual(@as(usize, k_budget), res.chosen_k);
        const g2b_eval = evalMassAndNeedles(g2b_sel_b[0..res.chosen_k], exact_mass, &needles);

        // Option G2-B must recover 6/6 planted mean-cancelling needles and massively beat mean_key_q Mass@K.
        try testing.expectEqual(@as(usize, needles.len), g2b_eval.hits);
        try testing.expect(mean_eval.hits <= 1);
        try testing.expect(g2b_eval.mass >= 0.90);
        try testing.expect(g2b_eval.mass > mean_eval.mass + 0.45);
    }
}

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

test "P6-G2-session-e2e-memory-and-chunk-parity" {
    const allocator = testing.allocator;
    var device = try metal.Device.initDefault();
    defer device.deinit();
    var kernels = try metal.PhotonKernelLib.init(&device);
    defer kernels.deinit();

    var pw = try buildSyntheticHybridPhotonG2(allocator, 2026_6205, 16, 4);
    defer pw.deinit();
    var gpu_w = try metal.MetalPhotonWeights.uploadFromPhotonWeights(allocator, &device, &pw, .{ .storage_mode = .shared });
    defer gpu_w.deinit();

    const cfg_g2b = generation.SessionConfig{
        .mode = .hier_gen,
        .max_context_tokens = 256,
        .sampling = .{ .mode = .greedy },
        .sparse_recall_top_k_override = 3,
        .one_softmax_bg_mode = .hier_adaptive,
        .sparse_router_mode = .p6_g2b_ckv_i8,
        .recall_repr_mode = .compressed_kv_int8,
        .recall_kv_cache_cap_mib = 16,
        .phase5_prefill_mode = .causal_group_frontier,
        .prefill_group_q = 16,
        .p5_pin_sink_blocks = 1,
        .p5_cache_policy = .causal_salience_hybrid,
        .p6_router_subblock_count = 2,
        .p6_router_shortlist_alpha = 4,
        .p6_router_submodular_tau = 0.75,
        .p6_router_adaptive_cov_thresh = 0.0,
        .p6_router_k_min = 2,
        .p6_router_evicted_slack_bias = 0.0,
    };

    var prompt: [112]u32 = undefined;
    for (&prompt, 0..) |*t, i| t.* = @intCast((i * 13 + 7) % 64);

    // Fail-closed validation: `.p6_g2b_ckv_i8` requires `.compressed_kv_int8` and `subblock_count in {1, 2}`.
    var bad_repr_cfg = cfg_g2b;
    bad_repr_cfg.recall_repr_mode = .stateless_halo;
    try testing.expectError(error.InvalidSessionConfig, metal.MetalSession.init(allocator, &device, &kernels, &gpu_w, bad_repr_cfg));
    var bad_sb_cfg = cfg_g2b;
    bad_sb_cfg.p6_router_subblock_count = 3;
    try testing.expectError(error.InvalidSessionConfig, metal.MetalSession.init(allocator, &device, &kernels, &gpu_w, bad_sb_cfg));

    // Part A: Single-session memory reconciliation (unclassified == 0), zero bg_k_minmax,
    // sink-0 pinning, and lag-0 GPU G2-B decode + causal_salience_hybrid lookup/salience.
    var sess_ref = try metal.MetalSession.init(allocator, &device, &kernels, &gpu_w, cfg_g2b);
    defer sess_ref.deinit();

    const mrep0 = sess_ref.memoryReport();
    try testing.expectEqual(@as(u64, 0), mrep0.bg_k_minmax_allocated_bytes);
    try testing.expect(mrep0.p6_extrema_i8_allocated_bytes > 0);
    try testing.expect(mrep0.p6_router_scratch_allocated_bytes > 0);
    try testing.expect(mrep0.p6_cache_directory_bytes > 0);
    try testing.expect(sess_ref.p6CacheDirectory() != null);
    try testing.expect(sess_ref.p5CacheDirectory() == null);

    var recorder = try mem_tel.MemoryTelemetryRecorder.init(allocator, &device, 25);
    defer recorder.deinit();
    recorder.bindPhotonObjects(&gpu_w, &sess_ref);
    sess_ref.attachMemoryHook(recorder.asPhaseHook());
    defer sess_ref.attachMemoryHook(null);

    try sess_ref.prefill(&prompt);
    try testing.expect(recorder.phases.items.len > 0);
    for (recorder.phases.items) |pr| {
        if (pr.breakdown) |bd| try testing.expect(bd.isFullyReconciled());
    }
    const bd_prefill = mem_tel.capturePhotonBreakdown(&device, &gpu_w, &sess_ref, &.{}, &.{});
    try testing.expect(bd_prefill.isFullyReconciled());

    const ref_prefill_logits = try allocator.dupe(f32, try sess_ref.nextLogits());
    defer allocator.free(ref_prefill_logits);
    for (ref_prefill_logits) |v| try testing.expect(std.math.isFinite(v));

    const prefill_rec = sess_ref.activeRecallBlocks();
    try testing.expect(prefill_rec.len > 0);
    try testing.expectEqual(@as(u32, 0), prefill_rec[0]); // sink block 0 pinned!

    var ref_toks: [6]u32 = undefined;
    for (0..ref_toks.len) |si| {
        const sr = try sess_ref.stepToken();
        ref_toks[si] = sr.token;
        const dec_rec = sess_ref.activeRecallBlocks();
        try testing.expect(dec_rec.len > 0);
        try testing.expectEqual(@as(u32, 0), dec_rec[0]); // sink block 0 pinned in decode!
    }
    const ref_dec_logits = try allocator.dupe(f32, try sess_ref.nextLogits());
    defer allocator.free(ref_dec_logits);
    for (ref_dec_logits) |v| try testing.expect(std.math.isFinite(v));

    const bd_decode = mem_tel.capturePhotonBreakdown(&device, &gpu_w, &sess_ref, &.{}, &.{});
    try testing.expect(bd_decode.isFullyReconciled());
    try testing.expect(sess_ref.p6CacheDirectory().?.total_lookups > 0);

    // Part B: Strict chunked prefill + appendTokens + snapshot rollback invariance.
    var sess_chunk = try metal.MetalSession.init(allocator, &device, &kernels, &gpu_w, cfg_g2b);
    defer sess_chunk.deinit();

    try sess_chunk.prefill(prompt[0..53]);
    try sess_chunk.appendTokens(prompt[53..89]);
    try sess_chunk.appendTokens(prompt[89..112]);

    const chunk_prefill_logits = try sess_chunk.nextLogits();
    var max_pref_err: f32 = 0.0;
    for (ref_prefill_logits, chunk_prefill_logits) |a, b| {
        max_pref_err = @max(max_pref_err, @abs(a - b));
    }
    try testing.expect(max_pref_err < 3.0e-4);

    var snap = try sess_chunk.captureCausalSnapshot(allocator);
    defer snap.deinit();

    var chunk_toks: [6]u32 = undefined;
    for (0..chunk_toks.len) |si| {
        const sr = try sess_chunk.stepToken();
        chunk_toks[si] = sr.token;
    }
    try testing.expectEqualSlices(u32, &ref_toks, &chunk_toks);

    const chunk_dec_logits = try sess_chunk.nextLogits();
    var max_dec_err: f32 = 0.0;
    for (ref_dec_logits, chunk_dec_logits) |a, b| {
        max_dec_err = @max(max_dec_err, @abs(a - b));
    }
    try testing.expect(max_dec_err < 3.0e-4);

    // Rollback to post-prefill snapshot and verify exact replay of all 6 decode tokens!
    try sess_chunk.restoreCausalSnapshot(&snap);
    var replay_toks: [6]u32 = undefined;
    for (0..replay_toks.len) |si| {
        const sr = try sess_chunk.stepToken();
        replay_toks[si] = sr.token;
    }
    try testing.expectEqualSlices(u32, &ref_toks, &replay_toks);
}

test "P6-G2-sticky-gpu-vs-cpu-and-adaptive-purity" {
    const allocator = testing.allocator;
    const elig_blocks: usize = 48;
    const block_size: usize = 16;
    const n_heads: usize = 8;
    const n_kv_heads: usize = 2;
    const head_dim: usize = 32;
    const kv_stride = n_kv_heads * head_dim;
    const shortlist_cap: usize = 16;
    const k_max: usize = 4;

    var rng = reference.DeterministicRng.init(0x627C_1111);
    const k_tokens = try allocator.alloc(f32, elig_blocks * block_size * kv_stride);
    defer allocator.free(k_tokens);
    for (k_tokens) |*v| v.* = rng.nextNormal(0.35);

    const q_needle = try allocator.alloc(f32, n_heads * head_dim);
    defer allocator.free(q_needle);
    const q_punct = try allocator.alloc(f32, n_heads * head_dim);
    defer allocator.free(q_punct);
    for (q_needle) |*v| v.* = rng.nextNormal(0.9);
    for (q_punct) |*v| v.* = rng.nextNormal(0.02); // diffuse punctuation token

    // Plant sharp needle in block 35 (SIMDgroup 1, tid >= 32) for all heads.
    const needle_blk: usize = 35;
    for (0..n_kv_heads) |kh| {
        const base = (needle_blk * block_size + 2) * kv_stride + kh * head_dim;
        const h0 = kh * (n_heads / n_kv_heads);
        for (0..head_dim) |d| {
            k_tokens[base + d] = 4.5 * q_needle[h0 * head_dim + d];
        }
    }

    const block_to_slot = try allocator.alloc(u32, elig_blocks);
    defer allocator.free(block_to_slot);
    for (0..elig_blocks) |b| block_to_slot[b] = @intCast(b);

    var ext = try p6r.buildCertifiedExtremaI8(allocator, k_tokens, elig_blocks, block_size, 1, n_kv_heads, head_dim);
    defer ext.deinit();
    var ckv = try p6r.quantizeKeysToCompressedI8(allocator, k_tokens, block_to_slot, elig_blocks, block_size, n_kv_heads, head_dim);
    defer ckv.deinit();

    const cfg_sticky = p6r.RouterP6Config{
        .block_size = block_size,
        .subblock_count = 1,
        .shortlist_alpha = 4,
        .max_shortlist = shortlist_cap,
        .k_min = k_max,
        .k_max = k_max,
        .pin_sink_blocks = 1,
        .submodular_tau = 0.75,
        .sticky_gamma = 0.85,
        .sticky_beta = 0.50,
    };

    const cpu_sticky = try allocator.alloc(f32, elig_blocks);
    defer allocator.free(cpu_sticky);
    @memset(cpu_sticky, 0.0);

    var cpu_b1: [k_max]u32 = undefined;
    var cpu_s1: [k_max]u32 = undefined;
    const r1 = try p6r.cpuRouteOptionG2BSticky(allocator, q_needle, &ext, &ckv, block_to_slot, null, cpu_sticky, elig_blocks, n_heads, null, cfg_sticky, &cpu_b1, &cpu_s1, null);
    try testing.expectEqual(@as(usize, k_max), r1.chosen_k);
    try testing.expect(cpu_sticky[needle_blk] > 0.80);

    var cpu_b2: [k_max]u32 = undefined;
    var cpu_s2: [k_max]u32 = undefined;
    const r2 = try p6r.cpuRouteOptionG2BSticky(allocator, q_punct, &ext, &ckv, block_to_slot, null, cpu_sticky, elig_blocks, n_heads, null, cfg_sticky, &cpu_b2, &cpu_s2, null);
    try testing.expectEqual(@as(usize, k_max), r2.chosen_k);
    var kept_needle = false;
    for (cpu_b2[0..r2.chosen_k]) |b| {
        if (b == needle_blk) kept_needle = true;
    }
    try testing.expect(kept_needle); // Sticky persistence retains needle block across diffuse punctuation token!

    // Verify Adaptive-K denominator purity (Guardrail #2): high sticky_beta MUST NOT trigger premature early stop on diffuse query!
    const cpu_sticky_adapt = try allocator.alloc(f32, elig_blocks);
    defer allocator.free(cpu_sticky_adapt);
    @memset(cpu_sticky_adapt, 0.0);
    cpu_sticky_adapt[needle_blk] = 0.99;
    var cfg_adapt = cfg_sticky;
    cfg_adapt.k_min = 2;
    cfg_adapt.k_max = k_max;
    cfg_adapt.sticky_beta = 5.0;
    cfg_adapt.adaptive_coverage_threshold = 0.85;
    var ad_b: [k_max]u32 = undefined;
    var ad_s: [k_max]u32 = undefined;
    const r_ad = try p6r.cpuRouteOptionG2BSticky(allocator, q_punct, &ext, &ckv, block_to_slot, null, cpu_sticky_adapt, elig_blocks, n_heads, null, cfg_adapt, &ad_b, &ad_s, null);
    try testing.expect(!r_ad.adaptive_stopped);
    try testing.expectEqual(@as(usize, k_max), r_ad.chosen_k);

    // Live GPU vs CPU 2-step sticky parity!
    var dev = try metal.Device.initDefault();
    defer dev.deinit();
    var queue = try metal.CommandQueue.init(&dev);
    defer queue.deinit();
    var lib = try metal.PhotonKernelLib.init(&dev);
    defer lib.deinit();

    var q1_buf = try allocAndUpload(&dev, f32, q_needle);
    defer q1_buf.deinit();
    var q2_buf = try allocAndUpload(&dev, f32, q_punct);
    defer q2_buf.deinit();
    var k_min_buf = try allocAndUpload(&dev, i8, ext.k_min_i8);
    defer k_min_buf.deinit();
    var k_max_buf = try allocAndUpload(&dev, i8, ext.k_max_i8);
    defer k_max_buf.deinit();
    var ext_sc_buf = try allocAndUpload(&dev, f32, ext.scales);
    defer ext_sc_buf.deinit();
    var ckv_i8_buf = try allocAndUpload(&dev, i8, ckv.k_i8);
    defer ckv_i8_buf.deinit();
    var ckv_sc_buf = try allocAndUpload(&dev, f32, ckv.k_scales);
    defer ckv_sc_buf.deinit();
    var b2s_buf = try allocAndUpload(&dev, u32, block_to_slot);
    defer b2s_buf.deinit();
    var dummy_buf = try dev.allocShared(n_heads * @sizeOf(u32));
    defer dummy_buf.deinit();
    var s1_buf = try dev.allocShared(n_heads * elig_blocks * @sizeOf(f32));
    defer s1_buf.deinit();
    var prio_buf = try dev.allocShared(elig_blocks * @sizeOf(f32));
    defer prio_buf.deinit();
    var sl_b_buf = try dev.allocShared(shortlist_cap * @sizeOf(u32));
    defer sl_b_buf.deinit();
    var sl_s_buf = try dev.allocShared(shortlist_cap * @sizeOf(u32));
    defer sl_s_buf.deinit();
    var sl_cnt_buf = try dev.allocShared(@sizeOf(u32));
    defer sl_cnt_buf.deinit();
    var s2_buf = try dev.allocShared(n_heads * shortlist_cap * @sizeOf(f32));
    defer s2_buf.deinit();
    var sel_b_buf = try dev.allocShared(k_max * @sizeOf(u32));
    defer sel_b_buf.deinit();
    var sel_s_buf = try dev.allocShared(k_max * @sizeOf(u32));
    defer sel_s_buf.deinit();
    var meta_buf = try dev.allocShared(8 * @sizeOf(u32));
    defer meta_buf.deinit();
    @memset(try meta_buf.asSliceMut(u32), 0);
    var bs_buf = try dev.allocShared(((elig_blocks + 31) / 32) * @sizeOf(u32));
    defer bs_buf.deinit();
    var sticky_buf = try dev.allocShared(elig_blocks * @sizeOf(f32));
    defer sticky_buf.deinit();
    @memset(try sticky_buf.asSliceMut(f32), 0.0);

    var cmd = try queue.beginCommandBuffer();
    defer cmd.deinit();
    var enc = try cmd.beginComputeEncoder();
    for ([_]*const metal.Buffer{ &q1_buf, &q2_buf }) |qb| {
        try lib.encodeP6Stage1ScoreExtremaI8(&enc, metal.BufferSlice.whole(qb), metal.BufferSlice.whole(&k_min_buf), metal.BufferSlice.whole(&k_max_buf), metal.BufferSlice.whole(&ext_sc_buf), metal.BufferSlice.whole(&s1_buf), elig_blocks, block_size, 1, n_heads, n_kv_heads, head_dim);
        try lib.encodeP6Stage1SelectShortlistSticky(&enc, metal.BufferSlice.whole(&s1_buf), metal.BufferSlice.whole(&b2s_buf), metal.BufferSlice.whole(&dummy_buf), metal.BufferSlice.whole(&prio_buf), metal.BufferSlice.whole(&sl_b_buf), metal.BufferSlice.whole(&sl_s_buf), metal.BufferSlice.whole(&sl_cnt_buf), metal.BufferSlice.whole(&sticky_buf), elig_blocks, n_heads, shortlist_cap, 1, false, true, cfg_sticky.sticky_gamma);
        try lib.encodeP6Stage2ScoreShortlistCkvI8(&enc, metal.BufferSlice.whole(qb), metal.BufferSlice.whole(&ckv_i8_buf), metal.BufferSlice.whole(&ckv_sc_buf), metal.BufferSlice.whole(&s1_buf), metal.BufferSlice.whole(&sl_b_buf), metal.BufferSlice.whole(&sl_s_buf), metal.BufferSlice.whole(&sl_cnt_buf), metal.BufferSlice.whole(&s2_buf), elig_blocks, shortlist_cap, block_size, n_heads, n_kv_heads, head_dim, 0.0);
        try lib.encodeP6SelectSubmodularTopKSticky(&enc, metal.BufferSlice.whole(&s2_buf), metal.BufferSlice.whole(&sl_b_buf), metal.BufferSlice.whole(&sl_s_buf), metal.BufferSlice.whole(&sl_cnt_buf), metal.BufferSlice.whole(&dummy_buf), metal.BufferSlice.whole(&sel_b_buf), metal.BufferSlice.whole(&sel_s_buf), metal.BufferSlice.whole(&meta_buf), metal.BufferSlice.whole(&bs_buf), metal.BufferSlice.whole(&sticky_buf), elig_blocks, shortlist_cap, n_heads, k_max, k_max, 1, false, true, false, true, 1.0, cfg_sticky.submodular_tau, 0.0, cfg_sticky.sticky_gamma, cfg_sticky.sticky_beta);
    }
    enc.end();
    _ = try cmd.commitAndWait(null, "p6_g2_sticky_2step");

    var gpu_b2: [k_max]u32 = undefined;
    try sel_b_buf.readSlice(u32, &gpu_b2);
    try testing.expectEqualSlices(u32, &cpu_b2, &gpu_b2);

    const gpu_sticky = try sticky_buf.asSliceConst(f32);
    for (cpu_sticky, 0..) |cs, m| {
        try testing.expectApproxEqAbs(cs, gpu_sticky[m], 2.0e-5);
    }
}

test "P6-G2-causal-turn-trigger-and-sticky-g4-invariance" {
    const allocator = testing.allocator;
    var device = try metal.Device.initDefault();
    defer device.deinit();
    var kernels = try metal.PhotonKernelLib.init(&device);
    defer kernels.deinit();

    var pw = try buildSyntheticHybridPhotonG2(allocator, 2026_6273, 16, 4);
    defer pw.deinit();
    var gpu_w = try metal.MetalPhotonWeights.uploadFromPhotonWeights(allocator, &device, &pw, .{ .storage_mode = .shared });
    defer gpu_w.deinit();

    const trigger_toks = [_]u32{ 61, 62 };
    const cfg_w7c = generation.SessionConfig{
        .mode = .hier_gen,
        .max_context_tokens = 256,
        .sampling = .{ .mode = .greedy },
        .sparse_recall_top_k_override = 3,
        .one_softmax_bg_mode = .hier_adaptive,
        .sparse_router_mode = .p6_g2b_ckv_i8,
        .recall_repr_mode = .compressed_kv_int8,
        .recall_kv_cache_cap_mib = 16,
        .phase5_prefill_mode = .causal_group_frontier,
        .prefill_group_q = 16,
        .p5_pin_sink_blocks = 1,
        .p5_cache_policy = .causal_salience_hybrid,
        .p6_router_subblock_count = 2,
        .p6_router_shortlist_alpha = 4,
        .p6_router_submodular_tau = 0.75,
        .p6_causal_turn_trigger_tokens = &trigger_toks,
        .p6_router_sticky_gamma = 0.85,
        .p6_router_sticky_beta = 0.35,
    };

    // Prompt of length 128; prefix [0..112) has turn triggers mid-microgroup at 54 (tok 61)
    // and at 109 (tok 62, followed by 2 trailing tokens 110, 111 mirroring Qwen3.8 `</think>\n\n`).
    var prompt_ext: [128]u32 = undefined;
    for (&prompt_ext, 0..) |*t, i| t.* = @intCast((i * 11 + 3) % 60);
    prompt_ext[54] = 61;
    prompt_ext[109] = 62;
    const prompt = prompt_ext[0..112];

    // 1. Monolithic reference + MemoryTelemetryRecorder reconciliation (`p6_sticky_scores` included!).
    var sess_ref = try metal.MetalSession.init(allocator, &device, &kernels, &gpu_w, cfg_w7c);
    defer sess_ref.deinit();

    var recorder = try mem_tel.MemoryTelemetryRecorder.init(allocator, &device, 25);
    defer recorder.deinit();
    recorder.bindPhotonObjects(&gpu_w, &sess_ref);
    sess_ref.attachMemoryHook(recorder.asPhaseHook());
    defer sess_ref.attachMemoryHook(null);

    try sess_ref.prefill(prompt);
    for (recorder.phases.items) |pr| {
        if (pr.breakdown) |bd| try testing.expect(bd.isFullyReconciled());
    }
    try testing.expect(mem_tel.capturePhotonBreakdown(&device, &gpu_w, &sess_ref, &.{}, &.{}).isFullyReconciled());

    // Verify `p6_sticky_scores` was populated during causal prefill anchors and snapshot host copy.
    try testing.expect(sess_ref.p6_sticky_scores != null);
    const ref_sticky = try allocator.dupe(f32, try sess_ref.p6_sticky_scores.?.asSliceConst(f32));
    defer allocator.free(ref_sticky);
    var any_sticky_nz = false;
    for (ref_sticky) |v| {
        if (v > 0.0) {
            any_sticky_nz = true;
            break;
        }
    }
    try testing.expect(any_sticky_nz);

    const ref_pref_logits = try allocator.dupe(f32, try sess_ref.nextLogits());
    defer allocator.free(ref_pref_logits);

    var ref_toks: [6]u32 = undefined;
    for (0..ref_toks.len) |si| {
        ref_toks[si] = (try sess_ref.stepToken()).token;
    }
    try testing.expect(mem_tel.capturePhotonBreakdown(&device, &gpu_w, &sess_ref, &.{}, &.{}).isFullyReconciled());

    // 2. Chunked + streamed append splitting immediately BEFORE (54), ON (55), AFTER (56, 58) trigger 61,
    //    and BEFORE (109), ON (110), AFTER (111) trigger 62!
    var sess_split = try metal.MetalSession.init(allocator, &device, &kernels, &gpu_w, cfg_w7c);
    defer sess_split.deinit();
    try sess_split.prefill(prompt[0..54]);
    try sess_split.appendTokens(prompt[54..55]);
    try sess_split.appendTokens(prompt[55..56]);
    try sess_split.appendTokens(prompt[56..58]);
    try sess_split.appendTokens(prompt[58..109]);
    try sess_split.appendTokens(prompt[109..110]);
    try sess_split.appendTokens(prompt[110..112]);

    const split_logits = try sess_split.nextLogits();
    var max_split_err: f32 = 0.0;
    for (ref_pref_logits, split_logits) |a, b| max_split_err = @max(max_split_err, @abs(a - b));
    try testing.expect(max_split_err < 3.0e-4);

    // 3. Snapshot + decode + rollback invariance (including `p6_sticky_scores`, `causal_active_anchor_pos`, `causal_turn_countdown`).
    var snap = try sess_split.captureCausalSnapshot(allocator);
    defer snap.deinit();

    var split_toks: [6]u32 = undefined;
    for (0..split_toks.len) |si| split_toks[si] = (try sess_split.stepToken()).token;
    try testing.expectEqualSlices(u32, &ref_toks, &split_toks);

    try sess_split.restoreCausalSnapshot(&snap);
    var replay_toks: [6]u32 = undefined;
    for (0..replay_toks.len) |si| replay_toks[si] = (try sess_split.stepToken()).token;
    try testing.expectEqualSlices(u32, &ref_toks, &replay_toks);

    // 4. Chunked prefill & strict zero-lookahead future-suffix invariance (`stepPrefillChunk` on 112 vs 128).
    // 4a. Complete `stepPrefillChunk(13)` on `prompt[0..112)` matches monolithic `ref_pref_logits`.
    try sess_split.reset();
    if (sess_split.p6_sticky_scores) |*sb| {
        for (try sb.asSliceConst(f32)) |v| try testing.expectEqual(@as(f32, 0.0), v);
    }
    try sess_split.beginChunkedPrefill(prompt, null, 0, null);
    while (!try sess_split.stepPrefillChunk(13)) {}
    const chunked_112_logits = try sess_split.nextLogits();
    var max_c112_err: f32 = 0.0;
    for (ref_pref_logits, chunked_112_logits) |a, b| max_c112_err = @max(max_c112_err, @abs(a - b));
    try testing.expect(max_c112_err < 3.0e-4);

    // 4b. Prefilling `[0..112)` as prefix of two 128-token prompts whose future suffix `[112..128)` differs
    //     (including immediate future trigger tokens `61, 62` at positions `112, 113`) produces identical
    //     causal anchor, countdown, bg block count, and sticky scores at `pos = 112`, and finishing
    //     `prompt_ext[112..128)` matches `restoreCausalSnapshot(&snap)` + `appendTokens(prompt_ext[112..128])`.
    var prompt_ext_b = prompt_ext;
    prompt_ext_b[112] = 61;
    prompt_ext_b[113] = 62;
    for (114..128) |idx| prompt_ext_b[idx] = @intCast((idx * 7 + 5) % 60);

    try sess_split.reset();
    try sess_split.beginChunkedPrefill(&prompt_ext_b, null, 0, null);
    var fed_b: usize = 0;
    while (fed_b < 112) {
        const step = @min(@as(usize, 13), 112 - fed_b);
        const done = try sess_split.stepPrefillChunk(step);
        try testing.expect(!done);
        fed_b += step;
    }
    try testing.expectEqual(snap.causal_active_anchor_pos, sess_split.causal_active_anchor_pos);
    try testing.expectEqual(snap.causal_turn_countdown, sess_split.causal_turn_countdown);
    try testing.expectEqual(snap.bg_blocks_written, sess_split.bg_blocks_written);
    {
        const cur_st = try sess_split.p6_sticky_scores.?.asSliceConst(f32);
        try testing.expectEqual(ref_sticky.len, cur_st.len);
        for (ref_sticky, cur_st) |a, b| try testing.expectApproxEqAbs(a, b, 2.0e-5);
    }

    try sess_split.reset();
    try sess_split.beginChunkedPrefill(&prompt_ext, null, 0, null);
    var fed_a: usize = 0;
    while (fed_a < 112) {
        const step = @min(@as(usize, 13), 112 - fed_a);
        const done = try sess_split.stepPrefillChunk(step);
        try testing.expect(!done);
        fed_a += step;
    }
    try testing.expectEqual(snap.causal_active_anchor_pos, sess_split.causal_active_anchor_pos);
    try testing.expectEqual(snap.causal_turn_countdown, sess_split.causal_turn_countdown);
    try testing.expectEqual(snap.bg_blocks_written, sess_split.bg_blocks_written);
    {
        const cur_st = try sess_split.p6_sticky_scores.?.asSliceConst(f32);
        try testing.expectEqual(ref_sticky.len, cur_st.len);
        for (ref_sticky, cur_st) |a, b| try testing.expectApproxEqAbs(a, b, 2.0e-5);
    }
    while (!try sess_split.stepPrefillChunk(13)) {}
    const ext_chunk_logits = try sess_split.nextLogits();

    try sess_ref.restoreCausalSnapshot(&snap);
    try sess_ref.appendTokens(prompt_ext[112..128]);
    const ext_append_logits = try sess_ref.nextLogits();
    var max_ext_err: f32 = 0.0;
    for (ext_append_logits, ext_chunk_logits) |a, b| max_ext_err = @max(max_ext_err, @abs(a - b));
    try testing.expect(max_ext_err < 3.0e-4);
}

test "P6-G2-gpu-hier-bg-frontier-and-sdpa-parity" {
    const allocator = testing.allocator;
    var dev = try metal.Device.initDefault();
    defer dev.deinit();
    var queue = try metal.CommandQueue.init(&dev);
    defer queue.deinit();
    var lib = try metal.PhotonKernelLib.init(&dev);
    defer lib.deinit();

    // 8250 eligible blocks covers 2 full L3s ([0..4096), [4096..8192)) + 3 L1s + 10 L0s,
    // exercising ALL 4 hierarchical levels (L3, L2, L1, L0) with 6:1 GQA (12 Q / 2 KV heads).
    const elig_blocks: usize = 8250;
    const block_size: usize = 16;
    const subblock_count: usize = 2;
    const n_heads: usize = 12;
    const n_kv_heads: usize = 2;
    const head_dim: usize = 32;
    const kv_stride = n_kv_heads * head_dim;
    const shortlist_cap: usize = 32;
    const k_max: usize = 6;
    const prefix_len: usize = 2;
    const swa_window: usize = 16;
    const ring_cap: usize = 32;
    const start_tok_pos: usize = 132050;

    const bg_l1_base: usize = elig_blocks;
    const l1_total: usize = (elig_blocks + 15) / 16;
    const bg_l2_base: usize = bg_l1_base + l1_total;
    const l2_total: usize = (l1_total + 15) / 16;
    const bg_l3_base: usize = bg_l2_base + l2_total;
    const l3_total: usize = (l2_total + 15) / 16;
    const bg_total_slots: usize = bg_l3_base + l3_total;
    const bg_l0_log_w: f32 = @floatCast(@log(@as(f64, @floatFromInt(block_size))));

    var rng = reference.DeterministicRng.init(0x628C_A110);

    const q = try allocator.alloc(f32, n_heads * head_dim);
    defer allocator.free(q);
    for (q) |*v| v.* = rng.nextNormal(0.6);

    // Build synthetic outward-INT8 extrema directly for all 8250 blocks (16500 subblocks).
    const ext_entries = elig_blocks * subblock_count;
    const ext_min = try allocator.alloc(i8, ext_entries * kv_stride);
    defer allocator.free(ext_min);
    const ext_max = try allocator.alloc(i8, ext_entries * kv_stride);
    defer allocator.free(ext_max);
    const ext_scales = try allocator.alloc(f32, ext_entries * n_kv_heads);
    defer allocator.free(ext_scales);
    for (0..ext_entries) |e| {
        for (0..n_kv_heads) |kh| {
            ext_scales[e * n_kv_heads + kh] = 0.008;
            for (0..head_dim) |d| {
                const idx = e * kv_stride + kh * head_dim + d;
                const a: i8 = @intCast(@as(i32, @intFromFloat(std.math.clamp(rng.nextNormal(18.0), -40.0, 40.0))));
                const b: i8 = @intCast(@as(i32, @intFromFloat(std.math.clamp(rng.nextNormal(18.0), -40.0, 40.0))));
                ext_min[idx] = @min(a, b);
                ext_max[idx] = @max(a, b);
            }
        }
    }

    // Resident blocks strictly inside L3(0) = [0..4096), leaving L3(1) = [4096..8192) untouched (emits L3 node!).
    const res_blks = [_]u32{ 0, 17, 305, 521, 1029, 2048, 3100, 4090 };
    const evicted_needle_blk: u32 = 520;
    const block_to_slot = try allocator.alloc(u32, elig_blocks);
    defer allocator.free(block_to_slot);
    @memset(block_to_slot, p6r.INVALID_CKV_SLOT);
    for (res_blks, 0..) |b, si| block_to_slot[b] = @intCast(si);

    // Quantized compressed_kv_i8 for the 8 resident slots.
    const ckv_rows = res_blks.len * block_size;
    const ckv_k_i8 = try allocator.alloc(i8, ckv_rows * kv_stride);
    defer allocator.free(ckv_k_i8);
    const ckv_v_i8 = try allocator.alloc(i8, ckv_rows * kv_stride);
    defer allocator.free(ckv_v_i8);
    const ckv_k_sc = try allocator.alloc(f32, ckv_rows * n_kv_heads);
    defer allocator.free(ckv_k_sc);
    const ckv_v_sc = try allocator.alloc(f32, ckv_rows * n_kv_heads);
    defer allocator.free(ckv_v_sc);
    @memset(ckv_k_sc, 0.015);
    @memset(ckv_v_sc, 0.015);
    for (ckv_k_i8) |*v| v.* = @intCast(@as(i32, @intFromFloat(std.math.clamp(rng.nextNormal(25.0), -100.0, 100.0))));
    for (ckv_v_i8) |*v| v.* = @intCast(@as(i32, @intFromFloat(std.math.clamp(rng.nextNormal(25.0), -100.0, 100.0))));

    // Plant strong query-aligned signals in resident blocks {17, 305, 1029, 3100} AND in evicted block 520.
    const planted_res = [_]struct { blk: u32, slot: usize, h: usize }{
        .{ .blk = 17, .slot = 1, .h = 0 },
        .{ .blk = 305, .slot = 2, .h = 2 },
        .{ .blk = 1029, .slot = 4, .h = 6 },
        .{ .blk = 3100, .slot = 6, .h = 9 },
    };
    for (planted_res) |pr| {
        const kh = pr.h / (n_heads / n_kv_heads);
        const q_h = q[pr.h * head_dim .. (pr.h + 1) * head_dim];
        // Boost extrema subblock 0
        const e = @as(usize, pr.blk) * subblock_count;
        ext_scales[e * n_kv_heads + kh] = 0.12;
        for (0..head_dim) |d| {
            const qv: i8 = @intCast(@as(i32, @intFromFloat(std.math.clamp(q_h[d] * 80.0, -120.0, 120.0))));
            ext_min[e * kv_stride + kh * head_dim + d] = qv;
            ext_max[e * kv_stride + kh * head_dim + d] = qv;
        }
        // Boost token 0 of resident ckv slot
        const row = pr.slot * block_size;
        ckv_k_sc[row * n_kv_heads + kh] = 0.12;
        for (0..head_dim) |d| {
            const qv: i8 = @intCast(@as(i32, @intFromFloat(std.math.clamp(q_h[d] * 80.0, -120.0, 120.0))));
            ckv_k_i8[row * kv_stride + kh * head_dim + d] = qv;
        }
    }
    // Boost evicted needle block 520 so it enters selected_blocks with slot == INVALID_CKV_SLOT.
    {
        const h_ev: usize = 4;
        const kh = h_ev / (n_heads / n_kv_heads);
        const q_h = q[h_ev * head_dim .. (h_ev + 1) * head_dim];
        const e = @as(usize, evicted_needle_blk) * subblock_count;
        ext_scales[e * n_kv_heads + kh] = 0.16;
        for (0..head_dim) |d| {
            const qv: i8 = @intCast(@as(i32, @intFromFloat(std.math.clamp(q_h[d] * 95.0, -125.0, 125.0))));
            ext_min[e * kv_stride + kh * head_dim + d] = qv;
            ext_max[e * kv_stride + kh * head_dim + d] = qv;
        }
    }

    const k_pref = try allocator.alloc(f32, prefix_len * kv_stride);
    defer allocator.free(k_pref);
    const v_pref = try allocator.alloc(f32, prefix_len * kv_stride);
    defer allocator.free(v_pref);
    const k_ring = try allocator.alloc(f32, ring_cap * kv_stride);
    defer allocator.free(k_ring);
    const v_ring = try allocator.alloc(f32, ring_cap * kv_stride);
    defer allocator.free(v_ring);
    const k_bg = try allocator.alloc(f32, bg_total_slots * kv_stride);
    defer allocator.free(k_bg);
    const v_bg = try allocator.alloc(f32, bg_total_slots * kv_stride);
    defer allocator.free(v_bg);
    for (k_pref) |*v| v.* = rng.nextNormal(0.3);
    for (v_pref) |*v| v.* = rng.nextNormal(0.3);
    for (k_ring) |*v| v.* = rng.nextNormal(0.3);
    for (v_ring) |*v| v.* = rng.nextNormal(0.3);
    for (k_bg) |*v| v.* = rng.nextNormal(0.25);
    for (v_bg) |*v| v.* = rng.nextNormal(0.25);

    const cfg = p6r.RouterP6Config{
        .block_size = block_size,
        .subblock_count = subblock_count,
        .shortlist_alpha = 4,
        .max_shortlist = shortlist_cap,
        .k_min = k_max,
        .k_max = k_max,
        .pin_sink_blocks = 1,
        .require_resident_for_exact = false, // allow evicted block 520 into selected_blocks to test single-counting!
        .submodular_tau = 0.75,
    };

    const ext_store = p6r.CertifiedExtremaI8Store{
        .allocator = allocator,
        .k_min_i8 = ext_min,
        .k_max_i8 = ext_max,
        .scales = ext_scales,
        .num_blocks = elig_blocks,
        .block_size = block_size,
        .subblock_count = subblock_count,
        .n_kv_heads = n_kv_heads,
        .head_dim = head_dim,
    };
    const ckv_store = p6r.CompressedKeyI8Store{
        .allocator = allocator,
        .k_i8 = ckv_k_i8,
        .k_scales = ckv_k_sc,
        .slot_cap = res_blks.len,
        .block_size = block_size,
        .n_kv_heads = n_kv_heads,
        .head_dim = head_dim,
    };
    var cpu_sel_b: [k_max]u32 = undefined;
    var cpu_sel_s: [k_max]u32 = undefined;
    const cpu_res = try p6r.cpuRouteOptionG2B(
        allocator,
        q,
        &ext_store,
        &ckv_store,
        block_to_slot,
        null,
        elig_blocks,
        n_heads,
        null,
        cfg,
        &cpu_sel_b,
        &cpu_sel_s,
        null,
    );
    try testing.expectEqual(@as(usize, k_max), cpu_res.chosen_k);
    try testing.expect(cpu_res.resident_k < cpu_res.chosen_k); // evicted block 520 selected!

    // Upload buffers and execute full 5-kernel GPU pipeline with GPU-emitted hierarchical bg frontier!
    var q_buf = try allocAndUpload(&dev, f32, q);
    defer q_buf.deinit();
    var ext_min_buf = try allocAndUpload(&dev, i8, ext_min);
    defer ext_min_buf.deinit();
    var ext_max_buf = try allocAndUpload(&dev, i8, ext_max);
    defer ext_max_buf.deinit();
    var ext_sc_buf = try allocAndUpload(&dev, f32, ext_scales);
    defer ext_sc_buf.deinit();
    var ckv_k_buf = try allocAndUpload(&dev, i8, ckv_k_i8);
    defer ckv_k_buf.deinit();
    var ckv_v_buf = try allocAndUpload(&dev, i8, ckv_v_i8);
    defer ckv_v_buf.deinit();
    var ckv_ks_buf = try allocAndUpload(&dev, f32, ckv_k_sc);
    defer ckv_ks_buf.deinit();
    var ckv_vs_buf = try allocAndUpload(&dev, f32, ckv_v_sc);
    defer ckv_vs_buf.deinit();
    var b2s_buf = try allocAndUpload(&dev, u32, block_to_slot);
    defer b2s_buf.deinit();
    var k_pref_buf = try allocAndUpload(&dev, f32, k_pref);
    defer k_pref_buf.deinit();
    var v_pref_buf = try allocAndUpload(&dev, f32, v_pref);
    defer v_pref_buf.deinit();
    var k_ring_buf = try allocAndUpload(&dev, f32, k_ring);
    defer k_ring_buf.deinit();
    var v_ring_buf = try allocAndUpload(&dev, f32, v_ring);
    defer v_ring_buf.deinit();
    var k_bg_buf = try allocAndUpload(&dev, f32, k_bg);
    defer k_bg_buf.deinit();
    var v_bg_buf = try allocAndUpload(&dev, f32, v_bg);
    defer v_bg_buf.deinit();

    var dummy_buf = try dev.allocShared(n_heads * @sizeOf(u32));
    defer dummy_buf.deinit();
    var s1_buf = try dev.allocShared(n_heads * elig_blocks * @sizeOf(f32));
    defer s1_buf.deinit();
    var prio_buf = try dev.allocShared(elig_blocks * @sizeOf(f32));
    defer prio_buf.deinit();
    var sl_b_buf = try dev.allocShared(shortlist_cap * @sizeOf(u32));
    defer sl_b_buf.deinit();
    var sl_s_buf = try dev.allocShared(shortlist_cap * @sizeOf(u32));
    defer sl_s_buf.deinit();
    var sl_cnt_buf = try dev.allocShared(@sizeOf(u32));
    defer sl_cnt_buf.deinit();
    var s2_buf = try dev.allocShared(n_heads * shortlist_cap * @sizeOf(f32));
    defer s2_buf.deinit();
    var sel_b_buf = try dev.allocShared(k_max * @sizeOf(u32));
    defer sel_b_buf.deinit();
    var sel_s_buf = try dev.allocShared(k_max * @sizeOf(u32));
    defer sel_s_buf.deinit();
    var meta_buf = try dev.allocShared(8 * @sizeOf(u32));
    defer meta_buf.deinit();
    @memset(try meta_buf.asSliceMut(u32), 0);
    var bs_buf = try dev.allocShared(((elig_blocks + 31) / 32) * @sizeOf(u32));
    defer bs_buf.deinit();
    var bg_ids_buf = try dev.allocShared(elig_blocks * @sizeOf(u32));
    defer bg_ids_buf.deinit();
    var bg_lw_buf = try dev.allocShared(elig_blocks * @sizeOf(f32));
    defer bg_lw_buf.deinit();
    var sdpa_out_buf = try dev.allocShared(n_heads * head_dim * @sizeOf(f32));
    defer sdpa_out_buf.deinit();

    var cmd = try queue.beginCommandBuffer();
    defer cmd.deinit();
    var enc = try cmd.beginComputeEncoder();
    try lib.encodeP6Stage1ScoreExtremaI8(&enc, metal.BufferSlice.whole(&q_buf), metal.BufferSlice.whole(&ext_min_buf), metal.BufferSlice.whole(&ext_max_buf), metal.BufferSlice.whole(&ext_sc_buf), metal.BufferSlice.whole(&s1_buf), elig_blocks, block_size, subblock_count, n_heads, n_kv_heads, head_dim);
    try lib.encodeP6Stage1SelectShortlist(&enc, metal.BufferSlice.whole(&s1_buf), metal.BufferSlice.whole(&b2s_buf), metal.BufferSlice.whole(&dummy_buf), metal.BufferSlice.whole(&prio_buf), metal.BufferSlice.whole(&sl_b_buf), metal.BufferSlice.whole(&sl_s_buf), metal.BufferSlice.whole(&sl_cnt_buf), elig_blocks, n_heads, shortlist_cap, cfg.pin_sink_blocks, false);
    try lib.encodeP6Stage2ScoreShortlistCkvI8(&enc, metal.BufferSlice.whole(&q_buf), metal.BufferSlice.whole(&ckv_k_buf), metal.BufferSlice.whole(&ckv_ks_buf), metal.BufferSlice.whole(&s1_buf), metal.BufferSlice.whole(&sl_b_buf), metal.BufferSlice.whole(&sl_s_buf), metal.BufferSlice.whole(&sl_cnt_buf), metal.BufferSlice.whole(&s2_buf), elig_blocks, shortlist_cap, block_size, n_heads, n_kv_heads, head_dim, 0.0);
    try lib.encodeP6SelectSubmodularTopKFull(
        &enc,
        metal.BufferSlice.whole(&s2_buf),
        metal.BufferSlice.whole(&sl_b_buf),
        metal.BufferSlice.whole(&sl_s_buf),
        metal.BufferSlice.whole(&sl_cnt_buf),
        metal.BufferSlice.whole(&dummy_buf),
        metal.BufferSlice.whole(&sel_b_buf),
        metal.BufferSlice.whole(&sel_s_buf),
        metal.BufferSlice.whole(&meta_buf),
        metal.BufferSlice.whole(&bs_buf),
        metal.BufferSlice.whole(&dummy_buf),
        metal.BufferSlice.whole(&bg_ids_buf),
        metal.BufferSlice.whole(&bg_lw_buf),
        elig_blocks,
        shortlist_cap,
        n_heads,
        k_max,
        k_max,
        cfg.pin_sink_blocks,
        false,
        false,
        false,
        false,
        true,
        bg_l1_base,
        bg_l2_base,
        bg_l3_base,
        bg_l0_log_w,
        elig_blocks,
        1.0,
        cfg.submodular_tau,
        0.0,
        0.0,
        0.0,
    );
    try lib.encodeCausalSdpaSwaCkvI8BgIndirectEx(
        &enc,
        metal.BufferSlice.whole(&q_buf),
        metal.BufferSlice.whole(&k_pref_buf),
        metal.BufferSlice.whole(&v_pref_buf),
        metal.BufferSlice.whole(&ckv_k_buf),
        metal.BufferSlice.whole(&ckv_v_buf),
        metal.BufferSlice.whole(&ckv_ks_buf),
        metal.BufferSlice.whole(&ckv_vs_buf),
        metal.BufferSlice.whole(&sel_s_buf),
        metal.BufferSlice.whole(&meta_buf),
        metal.BufferSlice.whole(&k_ring_buf),
        metal.BufferSlice.whole(&v_ring_buf),
        metal.BufferSlice.whole(&k_bg_buf),
        metal.BufferSlice.whole(&v_bg_buf),
        metal.BufferSlice.whole(&bg_lw_buf),
        metal.BufferSlice.whole(&bg_ids_buf),
        metal.BufferSlice.whole(&bs_buf),
        metal.BufferSlice.whole(&sdpa_out_buf),
        prefix_len,
        elig_blocks,
        0,
        false,
        true,
        bg_l0_log_w,
        block_size,
        swa_window,
        start_tok_pos,
        ring_cap,
        n_heads,
        n_kv_heads,
        head_dim,
    );
    enc.end();
    _ = try cmd.commitAndWait(null, "p6_g2_hier_bg_sdpa_parity");

    var gpu_meta: [8]u32 = undefined;
    try meta_buf.readSlice(u32, &gpu_meta);
    try testing.expectEqual(@as(u32, @intCast(cpu_res.chosen_k)), gpu_meta[0]);
    try testing.expectEqual(@as(u32, @intCast(cpu_res.resident_k)), gpu_meta[1]);
    var gpu_sel_b: [k_max]u32 = undefined;
    var gpu_sel_s: [k_max]u32 = undefined;
    try sel_b_buf.readSlice(u32, &gpu_sel_b);
    try sel_s_buf.readSlice(u32, &gpu_sel_s);
    try testing.expectEqualSlices(u32, cpu_sel_b[0..cpu_res.chosen_k], gpu_sel_b[0..gpu_meta[0]]);
    try testing.expectEqualSlices(u32, cpu_sel_s[0..cpu_res.chosen_k], gpu_sel_s[0..gpu_meta[0]]);

    const bg_count: usize = gpu_meta[4];
    try testing.expectEqual(gpu_meta[4], gpu_meta[5]); // cumulative GPU bg node counter matches!
    try testing.expect(bg_count > 0 and bg_count < 400); // O(1) hierarchical compression vs 8250 L0 blocks!
    const bg_ids = (try bg_ids_buf.asSliceConst(u32))[0..bg_count];
    const bg_lws = (try bg_lw_buf.asSliceConst(f32))[0..bg_count];

    const covered_cnt = try allocator.alloc(u32, elig_blocks);
    defer allocator.free(covered_cnt);
    @memset(covered_cnt, 0);

    var n_l0: usize = 0;
    var n_l1: usize = 0;
    var n_l2: usize = 0;
    var n_l3: usize = 0;
    var total_covered_tokens: usize = 0;
    for (bg_ids, bg_lws) |nid, lw| {
        if (nid >= bg_l3_base) {
            const g3 = nid - bg_l3_base;
            const lo = g3 * 4096;
            const hi = lo + 4096;
            try testing.expect(hi <= elig_blocks);
            try testing.expectApproxEqAbs(@as(f32, @floatCast(@log(@as(f64, @floatFromInt(4096 * block_size))))), lw, 1.0e-4);
            for (lo..hi) |b| covered_cnt[b] += 1;
            total_covered_tokens += 4096 * block_size;
            n_l3 += 1;
        } else if (nid >= bg_l2_base) {
            const g2 = nid - bg_l2_base;
            const lo = g2 * 256;
            const hi = lo + 256;
            try testing.expect(hi <= elig_blocks);
            try testing.expectApproxEqAbs(@as(f32, @floatCast(@log(@as(f64, @floatFromInt(256 * block_size))))), lw, 1.0e-4);
            for (lo..hi) |b| covered_cnt[b] += 1;
            total_covered_tokens += 256 * block_size;
            n_l2 += 1;
        } else if (nid >= bg_l1_base) {
            const g1 = nid - bg_l1_base;
            const lo = g1 * 16;
            const hi = lo + 16;
            try testing.expect(hi <= elig_blocks);
            try testing.expectApproxEqAbs(@as(f32, @floatCast(@log(@as(f64, @floatFromInt(16 * block_size))))), lw, 1.0e-4);
            for (lo..hi) |b| covered_cnt[b] += 1;
            total_covered_tokens += 16 * block_size;
            n_l1 += 1;
        } else {
            try testing.expect(nid < elig_blocks);
            try testing.expectApproxEqAbs(bg_l0_log_w, lw, 1.0e-4);
            covered_cnt[nid] += 1;
            total_covered_tokens += block_size;
            n_l0 += 1;
        }
    }
    try testing.expect(n_l3 >= 1 and n_l2 >= 1 and n_l1 >= 1 and n_l0 >= 1);
    try testing.expectEqual((elig_blocks - cpu_res.resident_k) * block_size, total_covered_tokens);

    // Strictly disjoint from resident selected blocks, single-counting evicted blocks & all other blocks!
    var evicted_was_selected = false;
    for (0..elig_blocks) |b| {
        var is_res_sel = false;
        for (0..gpu_meta[0]) |ci| {
            if (gpu_sel_b[ci] == b) {
                if (gpu_sel_s[ci] != p6r.INVALID_CKV_SLOT) {
                    is_res_sel = true;
                } else if (b == evicted_needle_blk) {
                    evicted_was_selected = true;
                }
            }
        }
        if (is_res_sel) {
            try testing.expectEqual(@as(u32, 0), covered_cnt[b]);
        } else {
            try testing.expectEqual(@as(u32, 1), covered_cnt[b]);
        }
    }
    try testing.expect(evicted_was_selected);
    try testing.expectEqual(@as(u32, 1), covered_cnt[evicted_needle_blk]);

    // Compare GPU branchless 4-region float4/char4 SDPA output against CPU reference SDPA!
    const cpu_sdpa = try p6r.cpuCausalSdpaSwaCkvI8BgIndirect(
        allocator,
        q,
        k_pref,
        v_pref,
        ckv_k_i8,
        ckv_v_i8,
        ckv_k_sc,
        ckv_v_sc,
        &gpu_sel_s,
        gpu_meta[0],
        k_ring,
        v_ring,
        k_bg,
        v_bg,
        bg_lws,
        bg_ids,
        &.{},
        prefix_len,
        elig_blocks,
        bg_count,
        false,
        bg_l0_log_w,
        block_size,
        swa_window,
        start_tok_pos,
        ring_cap,
        n_heads,
        n_kv_heads,
        head_dim,
    );
    defer allocator.free(cpu_sdpa);

    const gpu_sdpa = try sdpa_out_buf.asSliceConst(f32);
    var max_err: f32 = 0.0;
    for (cpu_sdpa, gpu_sdpa) |a, b| max_err = @max(max_err, @abs(a - b));
    try testing.expect(max_err < 2.0e-4);

    // Part B: Exact radix shortlist tie-breaking (all 40 blocks identical Stage-1 score -> smallest blk_ids [0..15]!).
    const tie_elig: usize = 40;
    const tie_cap: usize = 16;
    const tie_s1 = try allocator.alloc(f32, n_heads * tie_elig);
    defer allocator.free(tie_s1);
    @memset(tie_s1, 1.25);
    var tie_s1_buf = try allocAndUpload(&dev, f32, tie_s1);
    defer tie_s1_buf.deinit();
    var tie_b2s_buf = try dev.allocShared(tie_elig * @sizeOf(u32));
    defer tie_b2s_buf.deinit();
    for (try tie_b2s_buf.asSliceMut(u32), 0..) |*s, idx| s.* = @intCast(idx);
    var tie_prio_buf = try dev.allocShared(tie_elig * @sizeOf(f32));
    defer tie_prio_buf.deinit();
    var tie_sl_b_buf = try dev.allocShared(tie_cap * @sizeOf(u32));
    defer tie_sl_b_buf.deinit();
    var tie_sl_s_buf = try dev.allocShared(tie_cap * @sizeOf(u32));
    defer tie_sl_s_buf.deinit();
    var tie_cnt_buf = try dev.allocShared(@sizeOf(u32));
    defer tie_cnt_buf.deinit();

    var cmd2 = try queue.beginCommandBuffer();
    defer cmd2.deinit();
    var enc2 = try cmd2.beginComputeEncoder();
    try lib.encodeP6Stage1SelectShortlist(&enc2, metal.BufferSlice.whole(&tie_s1_buf), metal.BufferSlice.whole(&tie_b2s_buf), metal.BufferSlice.whole(&dummy_buf), metal.BufferSlice.whole(&tie_prio_buf), metal.BufferSlice.whole(&tie_sl_b_buf), metal.BufferSlice.whole(&tie_sl_s_buf), metal.BufferSlice.whole(&tie_cnt_buf), tie_elig, n_heads, tie_cap, 1, false);
    enc2.end();
    _ = try cmd2.commitAndWait(null, "p6_g2_radix_tiebreak");

    const tie_cnt = (try tie_cnt_buf.asSliceConst(u32))[0];
    try testing.expectEqual(@as(u32, tie_cap), tie_cnt);
    const tie_blks = (try tie_sl_b_buf.asSliceConst(u32))[0..tie_cap];
    for (0..tie_cap) |i| {
        try testing.expectEqual(@as(u32, @intCast(i)), tie_blks[i]);
    }
}

test "P6-G2-xlayer-sticky-forward-propagation-and-g4-invariance" {
    const allocator = testing.allocator;
    const elig_blocks: usize = 48;
    const block_size: usize = 16;
    const n_heads: usize = 8;
    const n_kv_heads: usize = 2;
    const head_dim: usize = 32;
    const kv_stride = n_kv_heads * head_dim;
    const shortlist_cap: usize = 16;
    const k_max: usize = 4;

    var rng = reference.DeterministicRng.init(0x628C_B001);
    const k_tokens = try allocator.alloc(f32, elig_blocks * block_size * kv_stride);
    defer allocator.free(k_tokens);
    for (k_tokens) |*v| v.* = rng.nextNormal(0.35);

    const q_l0 = try allocator.alloc(f32, n_heads * head_dim);
    defer allocator.free(q_l0);
    const q_l1 = try allocator.alloc(f32, n_heads * head_dim);
    defer allocator.free(q_l1);
    for (q_l0) |*v| v.* = rng.nextNormal(0.9);
    for (q_l1) |*v| v.* = rng.nextNormal(0.02); // diffuse layer-1 query

    // Plant sharp needle in block 37 (SIMDgroup 1, tid >= 32) matching layer 0 only.
    const needle_blk: usize = 37;
    for (0..n_kv_heads) |kh| {
        const base = (needle_blk * block_size + 3) * kv_stride + kh * head_dim;
        const h0 = kh * (n_heads / n_kv_heads);
        for (0..head_dim) |d| k_tokens[base + d] = 4.5 * q_l0[h0 * head_dim + d];
    }

    const block_to_slot = try allocator.alloc(u32, elig_blocks);
    defer allocator.free(block_to_slot);
    for (0..elig_blocks) |b| block_to_slot[b] = @intCast(b);

    var ext = try p6r.buildCertifiedExtremaI8(allocator, k_tokens, elig_blocks, block_size, 1, n_kv_heads, head_dim);
    defer ext.deinit();
    var ckv = try p6r.quantizeKeysToCompressedI8(allocator, k_tokens, block_to_slot, elig_blocks, block_size, n_kv_heads, head_dim);
    defer ckv.deinit();

    const cfg_xl = p6r.RouterP6Config{
        .block_size = block_size,
        .subblock_count = 1,
        .shortlist_alpha = 4,
        .max_shortlist = shortlist_cap,
        .k_min = k_max,
        .k_max = k_max,
        .pin_sink_blocks = 1,
        .submodular_tau = 0.75,
        .sticky_gamma = 0.85,
        .sticky_beta = 0.50,
        .xlayer_alpha = 0.80,
    };

    const cpu_u_l0 = try allocator.alloc(f32, elig_blocks);
    defer allocator.free(cpu_u_l0);
    const cpu_u_l1 = try allocator.alloc(f32, elig_blocks);
    defer allocator.free(cpu_u_l1);
    const cpu_u_xl = try allocator.alloc(f32, elig_blocks);
    defer allocator.free(cpu_u_xl);
    @memset(cpu_u_l0, 0.0);
    @memset(cpu_u_l1, 0.0);
    @memset(cpu_u_xl, 0.0);
    // Seed a stale non-shortlisted block 5 in xlayer to verify layer 0 decays it ONCE (0.60 * 0.85 = 0.51)
    // and layer 1 does NOT double-decay it!
    cpu_u_xl[5] = 0.60;

    var cpu_b_l0: [k_max]u32 = undefined;
    var cpu_s_l0: [k_max]u32 = undefined;
    const r_l0 = try p6r.cpuRouteOptionG2BStickyXlayer(allocator, q_l0, &ext, &ckv, block_to_slot, null, cpu_u_l0, cpu_u_xl, true, elig_blocks, n_heads, null, cfg_xl, &cpu_b_l0, &cpu_s_l0, null);
    try testing.expectEqual(@as(usize, k_max), r_l0.chosen_k);
    try testing.expect(cpu_u_xl[needle_blk] > 0.80);
    try testing.expectApproxEqAbs(@as(f32, 0.51), cpu_u_xl[5], 1.0e-5);

    var cpu_b_l1: [k_max]u32 = undefined;
    var cpu_s_l1: [k_max]u32 = undefined;
    const r_l1 = try p6r.cpuRouteOptionG2BStickyXlayer(allocator, q_l1, &ext, &ckv, block_to_slot, null, cpu_u_l1, cpu_u_xl, false, elig_blocks, n_heads, null, cfg_xl, &cpu_b_l1, &cpu_s_l1, null);
    try testing.expectEqual(@as(usize, k_max), r_l1.chosen_k);
    // Layer 1 immediately inherits needle_blk = 37 at the SAME token `t` via u_xlayer!
    var l1_inherited = false;
    for (cpu_b_l1[0..r_l1.chosen_k]) |b| {
        if (b == needle_blk) l1_inherited = true;
    }
    try testing.expect(l1_inherited);
    // Layer 1 MUST NOT double-decay u_xlayer[5]!
    try testing.expectApproxEqAbs(@as(f32, 0.51), cpu_u_xl[5], 1.0e-5);

    // Adaptive-K denominator purity under high xlayer_alpha + sticky_beta!
    var cfg_adapt = cfg_xl;
    cfg_adapt.k_min = 2;
    cfg_adapt.sticky_beta = 5.0;
    cfg_adapt.xlayer_alpha = 1.0;
    cfg_adapt.adaptive_coverage_threshold = 0.85;
    const ad_xl = try allocator.alloc(f32, elig_blocks);
    defer allocator.free(ad_xl);
    @memset(ad_xl, 0.0);
    ad_xl[needle_blk] = 0.99;
    var ad_b: [k_max]u32 = undefined;
    var ad_s: [k_max]u32 = undefined;
    const r_ad = try p6r.cpuRouteOptionG2BStickyXlayer(allocator, q_l1, &ext, &ckv, block_to_slot, null, null, ad_xl, false, elig_blocks, n_heads, null, cfg_adapt, &ad_b, &ad_s, null);
    try testing.expect(!r_ad.adaptive_stopped);
    try testing.expectEqual(@as(usize, k_max), r_ad.chosen_k);

    // Live GPU vs CPU 2-layer forward propagation parity (layer 0 -> layer 1 in single CB)!
    var dev = try metal.Device.initDefault();
    defer dev.deinit();
    var lib = try metal.PhotonKernelLib.init(&dev);
    defer lib.deinit();

    {
        var queue = try metal.CommandQueue.init(&dev);
        defer queue.deinit();

        var q0_buf = try allocAndUpload(&dev, f32, q_l0);
        defer q0_buf.deinit();
        var q1_buf = try allocAndUpload(&dev, f32, q_l1);
        defer q1_buf.deinit();
        var k_min_buf = try allocAndUpload(&dev, i8, ext.k_min_i8);
        defer k_min_buf.deinit();
        var k_max_buf = try allocAndUpload(&dev, i8, ext.k_max_i8);
        defer k_max_buf.deinit();
        var ext_sc_buf = try allocAndUpload(&dev, f32, ext.scales);
        defer ext_sc_buf.deinit();
        var ckv_i8_buf = try allocAndUpload(&dev, i8, ckv.k_i8);
        defer ckv_i8_buf.deinit();
        var ckv_sc_buf = try allocAndUpload(&dev, f32, ckv.k_scales);
        defer ckv_sc_buf.deinit();
        var b2s_buf = try allocAndUpload(&dev, u32, block_to_slot);
        defer b2s_buf.deinit();
        var dummy_buf = try dev.allocShared(n_heads * @sizeOf(u32));
        defer dummy_buf.deinit();
        var s1_buf = try dev.allocShared(n_heads * elig_blocks * @sizeOf(f32));
        defer s1_buf.deinit();
        var prio_buf = try dev.allocShared(elig_blocks * @sizeOf(f32));
        defer prio_buf.deinit();
        var sl_b_buf = try dev.allocShared(shortlist_cap * @sizeOf(u32));
        defer sl_b_buf.deinit();
        var sl_s_buf = try dev.allocShared(shortlist_cap * @sizeOf(u32));
        defer sl_s_buf.deinit();
        var sl_cnt_buf = try dev.allocShared(@sizeOf(u32));
        defer sl_cnt_buf.deinit();
        var s2_buf = try dev.allocShared(n_heads * shortlist_cap * @sizeOf(f32));
        defer s2_buf.deinit();
        var sel_b0_buf = try dev.allocShared(k_max * @sizeOf(u32));
        defer sel_b0_buf.deinit();
        var sel_b1_buf = try dev.allocShared(k_max * @sizeOf(u32));
        defer sel_b1_buf.deinit();
        var sel_s_buf = try dev.allocShared(k_max * @sizeOf(u32));
        defer sel_s_buf.deinit();
        var meta_buf = try dev.allocShared(8 * @sizeOf(u32));
        defer meta_buf.deinit();
        @memset(try meta_buf.asSliceMut(u32), 0);
        var bs_buf = try dev.allocShared(((elig_blocks + 31) / 32) * @sizeOf(u32));
        defer bs_buf.deinit();
        var u_l0_buf = try dev.allocShared(elig_blocks * @sizeOf(f32));
        defer u_l0_buf.deinit();
        var u_l1_buf = try dev.allocShared(elig_blocks * @sizeOf(f32));
        defer u_l1_buf.deinit();
        var u_xl_buf = try dev.allocShared(elig_blocks * @sizeOf(f32));
        defer u_xl_buf.deinit();
        @memset(try u_l0_buf.asSliceMut(f32), 0.0);
        @memset(try u_l1_buf.asSliceMut(f32), 0.0);
        const xl_init = try u_xl_buf.asSliceMut(f32);
        @memset(xl_init, 0.0);
        xl_init[5] = 0.60;

        var cmd = try queue.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoder();
        // Layer 0 (`is_first_layer = true` -> `xlayer_pre_decayed = false`, `decay_xlayer = true`)
        try lib.encodeP6Stage1ScoreExtremaI8(&enc, metal.BufferSlice.whole(&q0_buf), metal.BufferSlice.whole(&k_min_buf), metal.BufferSlice.whole(&k_max_buf), metal.BufferSlice.whole(&ext_sc_buf), metal.BufferSlice.whole(&s1_buf), elig_blocks, block_size, 1, n_heads, n_kv_heads, head_dim);
        try lib.encodeP6Stage1SelectShortlistStickyXlayer(&enc, metal.BufferSlice.whole(&s1_buf), metal.BufferSlice.whole(&b2s_buf), metal.BufferSlice.whole(&dummy_buf), metal.BufferSlice.whole(&prio_buf), metal.BufferSlice.whole(&sl_b_buf), metal.BufferSlice.whole(&sl_s_buf), metal.BufferSlice.whole(&sl_cnt_buf), metal.BufferSlice.whole(&u_l0_buf), metal.BufferSlice.whole(&u_xl_buf), elig_blocks, n_heads, shortlist_cap, 1, false, true, cfg_xl.sticky_gamma, true, false, cfg_xl.xlayer_alpha);
        try lib.encodeP6Stage2ScoreShortlistCkvI8(&enc, metal.BufferSlice.whole(&q0_buf), metal.BufferSlice.whole(&ckv_i8_buf), metal.BufferSlice.whole(&ckv_sc_buf), metal.BufferSlice.whole(&s1_buf), metal.BufferSlice.whole(&sl_b_buf), metal.BufferSlice.whole(&sl_s_buf), metal.BufferSlice.whole(&sl_cnt_buf), metal.BufferSlice.whole(&s2_buf), elig_blocks, shortlist_cap, block_size, n_heads, n_kv_heads, head_dim, 0.0);
        try lib.encodeP6SelectSubmodularTopKFullXlayer(&enc, metal.BufferSlice.whole(&s2_buf), metal.BufferSlice.whole(&sl_b_buf), metal.BufferSlice.whole(&sl_s_buf), metal.BufferSlice.whole(&sl_cnt_buf), metal.BufferSlice.whole(&dummy_buf), metal.BufferSlice.whole(&sel_b0_buf), metal.BufferSlice.whole(&sel_s_buf), metal.BufferSlice.whole(&meta_buf), metal.BufferSlice.whole(&bs_buf), metal.BufferSlice.whole(&u_l0_buf), metal.BufferSlice.whole(&dummy_buf), metal.BufferSlice.whole(&dummy_buf), metal.BufferSlice.whole(&u_xl_buf), elig_blocks, shortlist_cap, n_heads, k_max, k_max, 1, false, true, false, true, true, true, false, 0, 0, 0, 0.0, 0, 1.0, cfg_xl.submodular_tau, 0.0, cfg_xl.sticky_gamma, cfg_xl.sticky_beta, cfg_xl.xlayer_alpha);
        // Layer 1 (`is_first_layer = false` -> `xlayer_pre_decayed = true`, `decay_xlayer = false`)
        try lib.encodeP6Stage1ScoreExtremaI8(&enc, metal.BufferSlice.whole(&q1_buf), metal.BufferSlice.whole(&k_min_buf), metal.BufferSlice.whole(&k_max_buf), metal.BufferSlice.whole(&ext_sc_buf), metal.BufferSlice.whole(&s1_buf), elig_blocks, block_size, 1, n_heads, n_kv_heads, head_dim);
        try lib.encodeP6Stage1SelectShortlistStickyXlayer(&enc, metal.BufferSlice.whole(&s1_buf), metal.BufferSlice.whole(&b2s_buf), metal.BufferSlice.whole(&dummy_buf), metal.BufferSlice.whole(&prio_buf), metal.BufferSlice.whole(&sl_b_buf), metal.BufferSlice.whole(&sl_s_buf), metal.BufferSlice.whole(&sl_cnt_buf), metal.BufferSlice.whole(&u_l1_buf), metal.BufferSlice.whole(&u_xl_buf), elig_blocks, n_heads, shortlist_cap, 1, false, true, cfg_xl.sticky_gamma, true, true, cfg_xl.xlayer_alpha);
        try lib.encodeP6Stage2ScoreShortlistCkvI8(&enc, metal.BufferSlice.whole(&q1_buf), metal.BufferSlice.whole(&ckv_i8_buf), metal.BufferSlice.whole(&ckv_sc_buf), metal.BufferSlice.whole(&s1_buf), metal.BufferSlice.whole(&sl_b_buf), metal.BufferSlice.whole(&sl_s_buf), metal.BufferSlice.whole(&sl_cnt_buf), metal.BufferSlice.whole(&s2_buf), elig_blocks, shortlist_cap, block_size, n_heads, n_kv_heads, head_dim, 0.0);
        try lib.encodeP6SelectSubmodularTopKFullXlayer(&enc, metal.BufferSlice.whole(&s2_buf), metal.BufferSlice.whole(&sl_b_buf), metal.BufferSlice.whole(&sl_s_buf), metal.BufferSlice.whole(&sl_cnt_buf), metal.BufferSlice.whole(&dummy_buf), metal.BufferSlice.whole(&sel_b1_buf), metal.BufferSlice.whole(&sel_s_buf), metal.BufferSlice.whole(&meta_buf), metal.BufferSlice.whole(&bs_buf), metal.BufferSlice.whole(&u_l1_buf), metal.BufferSlice.whole(&dummy_buf), metal.BufferSlice.whole(&dummy_buf), metal.BufferSlice.whole(&u_xl_buf), elig_blocks, shortlist_cap, n_heads, k_max, k_max, 1, false, true, false, true, true, false, false, 0, 0, 0, 0.0, 0, 1.0, cfg_xl.submodular_tau, 0.0, cfg_xl.sticky_gamma, cfg_xl.sticky_beta, cfg_xl.xlayer_alpha);
        enc.end();
        _ = try cmd.commitAndWait(null, "p6_g2_xlayer_2layer");

        var gpu_b0: [k_max]u32 = undefined;
        var gpu_b1: [k_max]u32 = undefined;
        try sel_b0_buf.readSlice(u32, &gpu_b0);
        try sel_b1_buf.readSlice(u32, &gpu_b1);
        try testing.expectEqualSlices(u32, &cpu_b_l0, &gpu_b0);
        try testing.expectEqualSlices(u32, &cpu_b_l1, &gpu_b1);

        const gpu_u_l0 = try u_l0_buf.asSliceConst(f32);
        const gpu_u_l1 = try u_l1_buf.asSliceConst(f32);
        const gpu_u_xl = try u_xl_buf.asSliceConst(f32);
        for (0..elig_blocks) |m| {
            try testing.expectApproxEqAbs(cpu_u_l0[m], gpu_u_l0[m], 2.0e-5);
            try testing.expectApproxEqAbs(cpu_u_l1[m], gpu_u_l1[m], 2.0e-5);
            try testing.expectApproxEqAbs(cpu_u_xl[m], gpu_u_xl[m], 2.0e-5);
        }
    }

    // End-to-end MetalSession P6-G4 chunk/rollback invariance & MemoryTelemetryRecorder reconciliation!
    var pw = try buildSyntheticHybridPhotonG2(allocator, 2026_6281, 16, 4);
    defer pw.deinit();
    var gpu_w = try metal.MetalPhotonWeights.uploadFromPhotonWeights(allocator, &dev, &pw, .{ .storage_mode = .shared });
    defer gpu_w.deinit();

    const trigger_toks = [_]u32{ 61, 62 };
    const cfg_sess = generation.SessionConfig{
        .mode = .hier_gen,
        .max_context_tokens = 256,
        .sampling = .{ .mode = .greedy },
        .sparse_recall_top_k_override = 3,
        .one_softmax_bg_mode = .hier_adaptive,
        .sparse_router_mode = .p6_g2b_ckv_i8,
        .recall_repr_mode = .compressed_kv_int8,
        .recall_kv_cache_cap_mib = 16,
        .phase5_prefill_mode = .causal_group_frontier,
        .prefill_group_q = 16,
        .p5_pin_sink_blocks = 1,
        .p5_cache_policy = .causal_salience_hybrid,
        .p6_router_subblock_count = 2,
        .p6_router_shortlist_alpha = 4,
        .p6_router_submodular_tau = 0.75,
        .p6_causal_turn_trigger_tokens = &trigger_toks,
        .p6_router_sticky_gamma = 0.85,
        .p6_router_sticky_beta = 0.35,
        .p6_router_xlayer_alpha = 0.60,
    };
    var bad_hi = cfg_sess;
    bad_hi.p6_router_xlayer_alpha = 1.25;
    try testing.expectError(error.InvalidSessionConfig, metal.MetalSession.init(allocator, &dev, &lib, &gpu_w, bad_hi));
    var bad_lo = cfg_sess;
    bad_lo.p6_router_xlayer_alpha = -0.1;
    try testing.expectError(error.InvalidSessionConfig, metal.MetalSession.init(allocator, &dev, &lib, &gpu_w, bad_lo));

    var prompt: [112]u32 = undefined;
    for (&prompt, 0..) |*t, i| t.* = @intCast((i * 11 + 5) % 60);
    prompt[54] = 61;
    prompt[109] = 62;

    var sess_ref = try metal.MetalSession.init(allocator, &dev, &lib, &gpu_w, cfg_sess);
    defer sess_ref.deinit();
    var recorder = try mem_tel.MemoryTelemetryRecorder.init(allocator, &dev, 25);
    defer recorder.deinit();
    recorder.bindPhotonObjects(&gpu_w, &sess_ref);
    sess_ref.attachMemoryHook(recorder.asPhaseHook());
    defer sess_ref.attachMemoryHook(null);

    try sess_ref.prefill(&prompt);
    for (recorder.phases.items) |pr| {
        if (pr.breakdown) |bd| try testing.expect(bd.isFullyReconciled());
    }
    try testing.expect(mem_tel.capturePhotonBreakdown(&dev, &gpu_w, &sess_ref, &.{}, &.{}).isFullyReconciled());
    try testing.expect(sess_ref.p6_xlayer_sticky != null);
    var any_xl_nz = false;
    for (try sess_ref.p6_xlayer_sticky.?.asSliceConst(f32)) |v| {
        if (v > 0.0) {
            any_xl_nz = true;
            break;
        }
    }
    try testing.expect(any_xl_nz);

    const ref_logits = try allocator.dupe(f32, try sess_ref.nextLogits());
    defer allocator.free(ref_logits);
    var ref_toks: [6]u32 = undefined;
    for (0..ref_toks.len) |si| ref_toks[si] = (try sess_ref.stepToken()).token;
    try testing.expect(mem_tel.capturePhotonBreakdown(&dev, &gpu_w, &sess_ref, &.{}, &.{}).isFullyReconciled());

    var sess_split = try metal.MetalSession.init(allocator, &dev, &lib, &gpu_w, cfg_sess);
    defer sess_split.deinit();
    try sess_split.prefill(prompt[0..54]);
    try sess_split.appendTokens(prompt[54..55]);
    try sess_split.appendTokens(prompt[55..109]);
    try sess_split.appendTokens(prompt[109..112]);

    const split_logits = try sess_split.nextLogits();
    var max_err: f32 = 0.0;
    for (ref_logits, split_logits) |a, b| max_err = @max(max_err, @abs(a - b));
    try testing.expect(max_err < 3.0e-4);

    var snap = try sess_split.captureCausalSnapshot(allocator);
    defer snap.deinit();
    var split_toks: [6]u32 = undefined;
    for (0..split_toks.len) |si| split_toks[si] = (try sess_split.stepToken()).token;
    try testing.expectEqualSlices(u32, &ref_toks, &split_toks);

    try sess_split.restoreCausalSnapshot(&snap);
    var replay_toks: [6]u32 = undefined;
    for (0..replay_toks.len) |si| replay_toks[si] = (try sess_split.stepToken()).token;
    try testing.expectEqualSlices(u32, &ref_toks, &replay_toks);

    try sess_split.reset();
    for (try sess_split.p6_xlayer_sticky.?.asSliceConst(f32)) |v| try testing.expectEqual(@as(f32, 0.0), v);
}

test "P6-G2-decoupled-m64-q16-prefill-parity" {
    const allocator = testing.allocator;

    var dev = try metal.Device.initDefault();
    defer dev.deinit();
    var lib = try metal.PhotonKernelLib.init(&dev);
    defer lib.deinit();

    // Part A: Standalone batched GPU-vs-CPU parity for `causal_sdpa_group_frontier_ckv_i8_indirect_f32`
    // covering: (1) float4/char4 fast path (q_len=8, TG=128, crossing chunk_size=4 boundary, GPU hier bg
    // router_meta[4], resident + evicted INVALID_CKV_SLOT), (2) q_len=1 (TG=256), (3) elig_blocks=0 guard
    // with non-zero router_meta, and (4) scalar fallback (head_dim=10 not divisible by 4).
    {
        var rng = reference.DeterministicRng.init(2026_6291);
        var queue = try metal.CommandQueue.init(&dev);
        defer queue.deinit();

        const CaseSpec = struct {
            q_len: usize,
            n_heads: usize,
            n_kv_heads: usize,
            head_dim: usize,
            elig_blocks: usize,
            bg_count: usize,
            bg_from_meta: bool,
        };
        const cases = [_]CaseSpec{
            .{ .q_len = 8, .n_heads = 12, .n_kv_heads = 2, .head_dim = 64, .elig_blocks = 64, .bg_count = 10, .bg_from_meta = true },
            .{ .q_len = 1, .n_heads = 12, .n_kv_heads = 2, .head_dim = 64, .elig_blocks = 64, .bg_count = 10, .bg_from_meta = true },
            .{ .q_len = 4, .n_heads = 12, .n_kv_heads = 2, .head_dim = 64, .elig_blocks = 0, .bg_count = 10, .bg_from_meta = true },
            .{ .q_len = 4, .n_heads = 4, .n_kv_heads = 2, .head_dim = 10, .elig_blocks = 32, .bg_count = 6, .bg_from_meta = false },
        };

        for (cases) |cs| {
            const prefix_len: usize = 2;
            const chunk_size: usize = 4;
            const start_tok_pos: usize = 42;
            const start_chunk_idx: usize = start_tok_pos / chunk_size;
            const end_chunk_idx: usize = (start_tok_pos + cs.q_len - 1) / chunk_size;
            const num_chunks: usize = end_chunk_idx - start_chunk_idx + 1;
            const hist_boundary: usize = 16;
            const ring_cap: usize = 64;
            const block_size: usize = 16;
            const num_slots: usize = 8;
            const bg_slots: usize = 72;
            const kv_dim = cs.n_kv_heads * cs.head_dim;
            const q_dim = cs.n_heads * cs.head_dim;
            const bg_l0_log_w: f32 = @floatCast(@log(@as(f64, @floatFromInt(block_size))));

            const q_host = try allocator.alloc(f32, cs.q_len * q_dim);
            defer allocator.free(q_host);
            for (q_host) |*v| v.* = rng.nextNormal(0.5);

            const k_pref_host = try allocator.alloc(f32, num_chunks * prefix_len * kv_dim);
            defer allocator.free(k_pref_host);
            const v_pref_host = try allocator.alloc(f32, num_chunks * prefix_len * kv_dim);
            defer allocator.free(v_pref_host);
            for (k_pref_host) |*v| v.* = rng.nextNormal(0.4);
            for (v_pref_host) |*v| v.* = rng.nextNormal(0.4);

            const ckv_rows = num_slots * block_size;
            const ckv_k_i8 = try allocator.alloc(i8, ckv_rows * kv_dim);
            defer allocator.free(ckv_k_i8);
            const ckv_v_i8 = try allocator.alloc(i8, ckv_rows * kv_dim);
            defer allocator.free(ckv_v_i8);
            const ckv_k_sc = try allocator.alloc(f32, ckv_rows * cs.n_kv_heads);
            defer allocator.free(ckv_k_sc);
            const ckv_v_sc = try allocator.alloc(f32, ckv_rows * cs.n_kv_heads);
            defer allocator.free(ckv_v_sc);
            for (ckv_k_i8) |*v| v.* = @intFromFloat(std.math.clamp(rng.nextNormal(48.0), -127.0, 127.0));
            for (ckv_v_i8) |*v| v.* = @intFromFloat(std.math.clamp(rng.nextNormal(48.0), -127.0, 127.0));
            for (ckv_k_sc) |*v| v.* = 0.005 + @abs(rng.nextNormal(0.01));
            for (ckv_v_sc) |*v| v.* = 0.005 + @abs(rng.nextNormal(0.01));

            const k_ring_host = try allocator.alloc(f32, ring_cap * kv_dim);
            defer allocator.free(k_ring_host);
            const v_ring_host = try allocator.alloc(f32, ring_cap * kv_dim);
            defer allocator.free(v_ring_host);
            for (k_ring_host) |*v| v.* = rng.nextNormal(0.4);
            for (v_ring_host) |*v| v.* = rng.nextNormal(0.4);

            const k_bg_host = try allocator.alloc(f32, bg_slots * kv_dim);
            defer allocator.free(k_bg_host);
            const v_bg_host = try allocator.alloc(f32, bg_slots * kv_dim);
            defer allocator.free(v_bg_host);
            for (k_bg_host) |*v| v.* = rng.nextNormal(0.4);
            for (v_bg_host) |*v| v.* = rng.nextNormal(0.4);

            const sel_slots = [_]u32{ 0, 3, p6r.INVALID_CKV_SLOT, 6 };
            const router_meta = [_]u32{ 4, 3, 1, 0, @intCast(cs.bg_count), 0, 0, 0 };
            const bg_ids_host = try allocator.alloc(u32, cs.bg_count);
            defer allocator.free(bg_ids_host);
            const bg_lw_host = try allocator.alloc(f32, cs.bg_count);
            defer allocator.free(bg_lw_host);
            for (0..cs.bg_count) |bi| {
                bg_ids_host[bi] = @intCast((bi * 5 + 2) % bg_slots);
                bg_lw_host[bi] = bg_l0_log_w + @as(f32, @floatFromInt(bi % 3)) * 0.5;
            }
            const dummy_bs = [_]u32{0};

            var q_buf = try allocAndUpload(&dev, f32, q_host);
            defer q_buf.deinit();
            var k_pref_buf = try allocAndUpload(&dev, f32, k_pref_host);
            defer k_pref_buf.deinit();
            var v_pref_buf = try allocAndUpload(&dev, f32, v_pref_host);
            defer v_pref_buf.deinit();
            var ckv_k_buf = try allocAndUpload(&dev, i8, ckv_k_i8);
            defer ckv_k_buf.deinit();
            var ckv_v_buf = try allocAndUpload(&dev, i8, ckv_v_i8);
            defer ckv_v_buf.deinit();
            var ckv_ks_buf = try allocAndUpload(&dev, f32, ckv_k_sc);
            defer ckv_ks_buf.deinit();
            var ckv_vs_buf = try allocAndUpload(&dev, f32, ckv_v_sc);
            defer ckv_vs_buf.deinit();
            var sel_s_buf = try allocAndUpload(&dev, u32, &sel_slots);
            defer sel_s_buf.deinit();
            var meta_buf = try allocAndUpload(&dev, u32, &router_meta);
            defer meta_buf.deinit();
            var k_ring_buf = try allocAndUpload(&dev, f32, k_ring_host);
            defer k_ring_buf.deinit();
            var v_ring_buf = try allocAndUpload(&dev, f32, v_ring_host);
            defer v_ring_buf.deinit();
            var k_bg_buf = try allocAndUpload(&dev, f32, k_bg_host);
            defer k_bg_buf.deinit();
            var v_bg_buf = try allocAndUpload(&dev, f32, v_bg_host);
            defer v_bg_buf.deinit();
            var bg_lw_buf = try allocAndUpload(&dev, f32, bg_lw_host);
            defer bg_lw_buf.deinit();
            var bg_ids_buf = try allocAndUpload(&dev, u32, bg_ids_host);
            defer bg_ids_buf.deinit();
            var bs_buf = try allocAndUpload(&dev, u32, &dummy_bs);
            defer bs_buf.deinit();
            var out_buf = try dev.allocShared(cs.q_len * q_dim * @sizeOf(f32));
            defer out_buf.deinit();

            var cmd = try queue.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoder();
            try lib.encodeCausalSdpaGroupFrontierCkvI8Indirect(
                &enc,
                metal.BufferSlice.whole(&q_buf),
                metal.BufferSlice.whole(&k_pref_buf),
                metal.BufferSlice.whole(&v_pref_buf),
                metal.BufferSlice.whole(&ckv_k_buf),
                metal.BufferSlice.whole(&ckv_v_buf),
                metal.BufferSlice.whole(&ckv_ks_buf),
                metal.BufferSlice.whole(&ckv_vs_buf),
                metal.BufferSlice.whole(&sel_s_buf),
                metal.BufferSlice.whole(&meta_buf),
                metal.BufferSlice.whole(&k_ring_buf),
                metal.BufferSlice.whole(&v_ring_buf),
                metal.BufferSlice.whole(&k_bg_buf),
                metal.BufferSlice.whole(&v_bg_buf),
                metal.BufferSlice.whole(&bg_lw_buf),
                metal.BufferSlice.whole(&bg_ids_buf),
                metal.BufferSlice.whole(&bs_buf),
                metal.BufferSlice.whole(&out_buf),
                cs.q_len,
                prefix_len,
                cs.elig_blocks,
                if (cs.bg_from_meta) 0 else cs.bg_count,
                false,
                cs.bg_from_meta,
                bg_l0_log_w,
                block_size,
                chunk_size,
                start_chunk_idx,
                start_tok_pos,
                hist_boundary,
                ring_cap,
                cs.n_heads,
                cs.n_kv_heads,
                cs.head_dim,
            );
            enc.end();
            _ = try cmd.commitAndWait(null, "p6_g2_batched_indirect_sdpa");

            const gpu_out = try out_buf.asSliceConst(f32);
            var max_err: f32 = 0.0;
            for (0..cs.q_len) |qi| {
                const p_row = start_tok_pos + qi;
                const pref_chunk = (p_row / chunk_size) - start_chunk_idx;
                const pref_off = pref_chunk * prefix_len * kv_dim;
                const cpu_row = try p6r.cpuCausalSdpaSwaCkvI8BgIndirect(
                    allocator,
                    q_host[qi * q_dim .. (qi + 1) * q_dim],
                    k_pref_host[pref_off .. pref_off + prefix_len * kv_dim],
                    v_pref_host[pref_off .. pref_off + prefix_len * kv_dim],
                    ckv_k_i8,
                    ckv_v_i8,
                    ckv_k_sc,
                    ckv_v_sc,
                    &sel_slots,
                    if (cs.elig_blocks > 0) router_meta[0] else 0,
                    k_ring_host,
                    v_ring_host,
                    k_bg_host,
                    v_bg_host,
                    bg_lw_host,
                    bg_ids_host,
                    &dummy_bs,
                    prefix_len,
                    cs.elig_blocks,
                    if (cs.elig_blocks > 0) cs.bg_count else 0,
                    false,
                    bg_l0_log_w,
                    block_size,
                    p_row - hist_boundary,
                    p_row,
                    ring_cap,
                    cs.n_heads,
                    cs.n_kv_heads,
                    cs.head_dim,
                );
                defer allocator.free(cpu_row);
                const gpu_row = gpu_out[qi * q_dim .. (qi + 1) * q_dim];
                for (cpu_row, gpu_row) |c_val, g_val| {
                    try testing.expect(std.math.isFinite(g_val));
                    max_err = @max(max_err, @abs(c_val - g_val));
                }
            }
            try testing.expect(max_err < 2.0e-4);
        }
    }

    // Part B: End-to-end MetalSession decoupled M_tile=64 x Q_route=16 validation, coupled Q=16 equivalence,
    // and full P6-G4 chunk/append/stepPrefillChunk/rollback/reset invariance with xlayer_alpha=0.60!
    var pw = try buildSyntheticHybridPhotonG2(allocator, 2026_6290, 64, 4);
    defer pw.deinit();
    var gpu_w = try metal.MetalPhotonWeights.uploadFromPhotonWeights(allocator, &dev, &pw, .{ .storage_mode = .shared });
    defer gpu_w.deinit();

    const trigger_toks = [_]u32{ 61, 62 };
    const cfg_base = generation.SessionConfig{
        .mode = .hier_gen,
        .max_context_tokens = 384,
        .sampling = .{ .mode = .greedy },
        .sparse_recall_top_k_override = 3,
        .one_softmax_bg_mode = .hier_adaptive,
        .sparse_router_mode = .p6_g2b_ckv_i8,
        .recall_repr_mode = .compressed_kv_int8,
        .recall_kv_cache_cap_mib = 16,
        .phase5_prefill_mode = .causal_group_frontier,
        .prefill_group_q = 64,
        .p6_prefill_route_q = 16,
        .p5_pin_sink_blocks = 1,
        .p5_cache_policy = .causal_salience_hybrid,
        .p6_router_subblock_count = 2,
        .p6_router_shortlist_alpha = 4,
        .p6_router_submodular_tau = 0.75,
        .p6_causal_turn_trigger_tokens = &.{},
        .p6_router_sticky_gamma = 0.85,
        .p6_router_sticky_beta = 0.35,
        .p6_router_xlayer_alpha = 0.0,
    };

    // Fail-closed validation checks for `p6_prefill_route_q`.
    var bad_nondiv = cfg_base;
    bad_nondiv.p6_prefill_route_q = 24;
    try testing.expectError(error.InvalidSessionConfig, metal.MetalSession.init(allocator, &dev, &lib, &gpu_w, bad_nondiv));
    var bad_gt = cfg_base;
    bad_gt.p6_prefill_route_q = 128;
    try testing.expectError(error.InvalidSessionConfig, metal.MetalSession.init(allocator, &dev, &lib, &gpu_w, bad_gt));
    var bad_swa = cfg_base;
    bad_swa.prefill_group_q = 128;
    bad_swa.p6_prefill_route_q = 16;
    try testing.expectError(error.InvalidSessionConfig, metal.MetalSession.init(allocator, &dev, &lib, &gpu_w, bad_swa));
    var bad_router = cfg_base;
    bad_router.sparse_router_mode = .quest_minmax;
    try testing.expectError(error.InvalidSessionConfig, metal.MetalSession.init(allocator, &dev, &lib, &gpu_w, bad_router));

    var prompt: [208]u32 = undefined;
    for (&prompt, 0..) |*t, i| t.* = @intCast((i * 11 + 5) % 60);
    prompt[106] = 61;
    prompt[205] = 62;

    // 1. Equivalence: Decoupled (Q=64, route_q=16, xlayer=0) vs Coupled (Q=16, route_q=0, xlayer=0).
    {
        var sess_dec = try metal.MetalSession.init(allocator, &dev, &lib, &gpu_w, cfg_base);
        defer sess_dec.deinit();
        try testing.expect(sess_dec.p6_xlayer_tile_base == null);
        try testing.expect(sess_dec.p6_xlayer_sub == null);

        var cfg_coupled = cfg_base;
        cfg_coupled.prefill_group_q = 16;
        cfg_coupled.p6_prefill_route_q = 0;
        var sess_cpl = try metal.MetalSession.init(allocator, &dev, &lib, &gpu_w, cfg_coupled);
        defer sess_cpl.deinit();

        try sess_dec.prefill(&prompt);
        try sess_cpl.prefill(&prompt);

        try testing.expect(sess_dec.gpu_stats.compressed_kv_hits > 0);
        try testing.expect(sess_dec.gpu_stats.one_softmax_bg_chunks_attended > 0);
        try testing.expect(sess_dec.activeRecallBlocks().len > 0);
        try testing.expectEqual(@as(u32, 0), sess_dec.activeRecallBlocks()[0]);

        const dec_logits = try sess_dec.nextLogits();
        const cpl_logits = try sess_cpl.nextLogits();
        var max_eq_err: f32 = 0.0;
        for (dec_logits, cpl_logits) |a, b| max_eq_err = @max(max_eq_err, @abs(a - b));
        try testing.expect(max_eq_err < 3.0e-4);

        var dec_toks: [6]u32 = undefined;
        var cpl_toks: [6]u32 = undefined;
        for (0..dec_toks.len) |si| {
            dec_toks[si] = (try sess_dec.stepToken()).token;
            cpl_toks[si] = (try sess_cpl.stepToken()).token;
        }
        try testing.expectEqualSlices(u32, &cpl_toks, &dec_toks);

        const dec_post = try sess_dec.nextLogits();
        const cpl_post = try sess_cpl.nextLogits();
        var max_post_err: f32 = 0.0;
        for (dec_post, cpl_post) |a, b| max_post_err = @max(max_post_err, @abs(a - b));
        try testing.expect(max_post_err < 3.0e-4);
    }

    // 2. Full P6-G4 invariance WITH xlayer_alpha=0.60 + turn triggers (`p6_xlayer_tile_base` & `p6_xlayer_sub` active)
    //    plus MemoryTelemetryRecorder reconciliation (`unclassified == 0`) & mid-tile snapshot rollback!
    var cfg_xl = cfg_base;
    cfg_xl.p6_causal_turn_trigger_tokens = &trigger_toks;
    cfg_xl.p6_router_xlayer_alpha = 0.60;

    var sess_ref = try metal.MetalSession.init(allocator, &dev, &lib, &gpu_w, cfg_xl);
    defer sess_ref.deinit();
    try testing.expect(sess_ref.p6_xlayer_tile_base != null);
    try testing.expect(sess_ref.p6_xlayer_sub != null);

    var recorder = try mem_tel.MemoryTelemetryRecorder.init(allocator, &dev, 25);
    defer recorder.deinit();
    recorder.bindPhotonObjects(&gpu_w, &sess_ref);
    sess_ref.attachMemoryHook(recorder.asPhaseHook());
    defer sess_ref.attachMemoryHook(null);

    try sess_ref.prefill(&prompt);
    for (recorder.phases.items) |pr| {
        if (pr.breakdown) |bd| try testing.expect(bd.isFullyReconciled());
    }
    try testing.expect(mem_tel.capturePhotonBreakdown(&dev, &gpu_w, &sess_ref, &.{}, &.{}).isFullyReconciled());
    try testing.expect(sess_ref.gpu_stats.compressed_kv_hits > 0);
    var any_xl_nz = false;
    for (try sess_ref.p6_xlayer_sticky.?.asSliceConst(f32)) |v| {
        if (v > 0.0) {
            any_xl_nz = true;
            break;
        }
    }
    try testing.expect(any_xl_nz);

    const ref_logits = try allocator.dupe(f32, try sess_ref.nextLogits());
    defer allocator.free(ref_logits);
    var ref_toks: [6]u32 = undefined;
    for (0..ref_toks.len) |si| ref_toks[si] = (try sess_ref.stepToken()).token;
    try testing.expect(mem_tel.capturePhotonBreakdown(&dev, &gpu_w, &sess_ref, &.{}, &.{}).isFullyReconciled());

    // Streamed appendTokens splitting mid-tile, mid-subgroup, and on/around turn-triggers (40, 106, 107, 108, 111, 153, 205, 208),
    // plus mid-tile snapshot at pos 153 (inside tile [128, 192) & inside sub-group [144, 160)) -> rollback -> replay!
    var sess_split = try metal.MetalSession.init(allocator, &dev, &lib, &gpu_w, cfg_xl);
    defer sess_split.deinit();
    try sess_split.prefill(prompt[0..40]);
    try sess_split.appendTokens(prompt[40..106]);
    try sess_split.appendTokens(prompt[106..107]);
    try sess_split.appendTokens(prompt[107..108]);
    try sess_split.appendTokens(prompt[108..111]);
    try sess_split.appendTokens(prompt[111..153]);

    var mid_snap = try sess_split.captureCausalSnapshot(allocator);
    defer mid_snap.deinit();

    try sess_split.appendTokens(prompt[153..205]);
    try sess_split.appendTokens(prompt[205..208]);

    const split_logits = try sess_split.nextLogits();
    var max_split_err: f32 = 0.0;
    for (ref_logits, split_logits) |a, b| max_split_err = @max(max_split_err, @abs(a - b));
    try testing.expect(max_split_err < 3.0e-4);

    var split_toks: [6]u32 = undefined;
    for (0..split_toks.len) |si| split_toks[si] = (try sess_split.stepToken()).token;
    try testing.expectEqualSlices(u32, &ref_toks, &split_toks);

    // Roll back to mid-tile snapshot at pos 153 (`p6_xlayer_tile_base` + incomplete sub-group route [144, 160)),
    // re-append [153..208], and verify exact parity!
    try sess_split.restoreCausalSnapshot(&mid_snap);
    try sess_split.appendTokens(prompt[153..208]);
    const rb_logits = try sess_split.nextLogits();
    var max_rb_err: f32 = 0.0;
    for (ref_logits, rb_logits) |a, b| max_rb_err = @max(max_rb_err, @abs(a - b));
    try testing.expect(max_rb_err < 3.0e-4);
    var rb_toks: [6]u32 = undefined;
    for (0..rb_toks.len) |si| rb_toks[si] = (try sess_split.stepToken()).token;
    try testing.expectEqualSlices(u32, &ref_toks, &rb_toks);

    // Non-aligned `stepPrefillChunk(23)` invariance!
    var sess_chunked = try metal.MetalSession.init(allocator, &dev, &lib, &gpu_w, cfg_xl);
    defer sess_chunked.deinit();
    try sess_chunked.beginChunkedPrefill(&prompt, null, 0, null);
    while (!(try sess_chunked.stepPrefillChunk(23))) {}
    const ch_logits = try sess_chunked.nextLogits();
    var max_ch_err: f32 = 0.0;
    for (ref_logits, ch_logits) |a, b| max_ch_err = @max(max_ch_err, @abs(a - b));
    try testing.expect(max_ch_err < 3.0e-4);
    var ch_toks: [6]u32 = undefined;
    for (0..ch_toks.len) |si| ch_toks[si] = (try sess_chunked.stepToken()).token;
    try testing.expectEqualSlices(u32, &ref_toks, &ch_toks);

    // Verify `reset()` zeroes all three xlayer buffers!
    try sess_split.reset();
    for (try sess_split.p6_xlayer_sticky.?.asSliceConst(f32)) |v| try testing.expectEqual(@as(f32, 0.0), v);
    for (try sess_split.p6_xlayer_tile_base.?.asSliceConst(f32)) |v| try testing.expectEqual(@as(f32, 0.0), v);
    for (try sess_split.p6_xlayer_sub.?.asSliceConst(f32)) |v| try testing.expectEqual(@as(f32, 0.0), v);
}
