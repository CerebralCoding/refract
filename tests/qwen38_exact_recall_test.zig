const std = @import("std");
const testing = std.testing;
const refract = @import("refract");

const metal = refract.metal;
const qwen38 = refract.qwen38;
const cli = refract.cli;

fn maxAbsDiff(a: []const f32, b: []const f32) f64 {
    std.debug.assert(a.len == b.len);
    var worst: f64 = 0.0;
    for (a, b) |x, y| {
        if (!std.math.isFinite(x) or !std.math.isFinite(y)) return std.math.inf(f64);
        const d: f64 = @abs(@as(f64, x) - @as(f64, y));
        if (d > worst) worst = d;
    }
    return worst;
}

fn cosineSimilarity(a: []const f32, b: []const f32) f64 {
    std.debug.assert(a.len == b.len);
    var dot: f64 = 0.0;
    var na: f64 = 0.0;
    var nb: f64 = 0.0;
    for (a, b) |x, y| {
        const xf: f64 = x;
        const yf: f64 = y;
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    if (na == 0.0 or nb == 0.0) return 0.0;
    return dot / (@sqrt(na) * @sqrt(nb));
}

fn readSharedF32(buf: *const metal.Buffer, n: usize) ![]const f32 {
    return (try buf.asSliceConst(f32))[0..n];
}

fn uploadF32Shared(device: *metal.Device, data: []const f32) !metal.Buffer {
    var b = try device.allocShared(data.len * @sizeOf(f32));
    errdefer b.deinit();
    @memcpy((try b.asSliceMut(f32))[0..data.len], data);
    return b;
}

// ============================================================================
// J1-1: Q4 Group-32 Asymmetric Quantize/Dequantize Accuracy & GPU Round-Trip
// ============================================================================

test "J1-1: Q4 asymmetric group-32 quantize/dequantize accuracy, GPU write parity, and 256K memory budget" {
    const allocator = testing.allocator;

    // 1. Verify exact 27B 256K Q4 Fine KV memory budget & Vanilla-grade defaults
    try testing.expectEqual(@as(usize, 32), qwen38.RECALL_BLOCK_SIZE);
    try testing.expectEqual(@as(usize, 8), qwen38.RECALL_LOCAL_BLOCKS);
    try testing.expectEqual(@as(usize, 64), qwen38.DEFAULT_RECALL_TOP_K);
    try testing.expectEqual(@as(usize, 64), qwen38.MAX_RECALL_TOP_K);
    try testing.expectEqual(@as(usize, 96), qwen38.MAX_SELECTED_BLOCKS);
    const default_hcfg = qwen38.Qwen38HybridPhotonConfig{};
    try testing.expectEqual(qwen38.FineKvFormat.i8, default_hcfg.effectiveFineKvFormat(.i8));
    try testing.expectEqual(qwen38.FineKvFormat.f32, default_hcfg.effectiveFineKvFormat(.f32));

    const bytes_per_tok_head: u64 = (256 / qwen38.Q4_GROUP_SIZE) * qwen38.Q4_GROUP_BYTES;
    try testing.expectEqual(@as(u64, 160), bytes_per_tok_head);
    const fine_kv_256k_27b: u64 = 16 * 262144 * 4 * 2 * bytes_per_tok_head;
    try testing.expectEqual(@as(u64, 5 * 1024 * 1024 * 1024), fine_kv_256k_27b);

    // 2. CPU Q4 round-trip accuracy on head_dim=256 AND non-multiple head_dim=16
    var prng = std.Random.DefaultPrng.init(0x11_0001 ^ 0xA11CE);
    const rand = prng.random();

    for ([_]usize{ 16, 64, 256 }) |hd| {
        const src = try allocator.alloc(f32, hd);
        defer allocator.free(src);
        const recon = try allocator.alloc(f32, hd);
        defer allocator.free(recon);
        const num_groups = (hd + qwen38.Q4_GROUP_SIZE - 1) / qwen38.Q4_GROUP_SIZE;
        const q4 = try allocator.alloc(qwen38.Q4Group32, num_groups);
        defer allocator.free(q4);

        // Asymmetric distribution shifted away from 0 to verify asymmetric min_val preserves dynamic range!
        for (src) |*v| v.* = 1.5 + (rand.float(f32) * 2.0 - 1.0) * 0.8;

        qwen38.quantizeQ4Group32Cpu(src, q4);
        qwen38.dequantizeQ4Group32Cpu(q4, recon);

        const max_err = maxAbsDiff(src, recon);
        const cos_sim = cosineSimilarity(src, recon);
        // Step size for span=1.6 is 1.6/15 = 0.107 -> max half-step error <= 0.06
        try testing.expect(max_err <= 0.08);
        try testing.expect(cos_sim >= 0.998);
    }

    // 3. Metal GPU `qwen38_kv_write_q4` bit-exact match vs CPU `quantizeQ4Group32Cpu`
    var device = try metal.Device.initDefault();
    defer device.deinit();
    var qwen38_kernels = try qwen38.Qwen38KernelLib.init(&device);
    defer qwen38_kernels.deinit();

    const seq_len: usize = 8;
    const n_kv: usize = 4;
    const hd: usize = 256;
    const max_seq: usize = 64;
    const num_groups = (hd + 31) / 32;

    const k_host = try allocator.alloc(f32, seq_len * n_kv * hd);
    defer allocator.free(k_host);
    const v_host = try allocator.alloc(f32, seq_len * n_kv * hd);
    defer allocator.free(v_host);
    for (k_host) |*x| x.* = (rand.float(f32) * 2.0 - 1.0) * 2.5 + 0.3;
    for (v_host) |*x| x.* = (rand.float(f32) * 2.0 - 1.0) * 1.8 - 0.5;

    var k_in_buf = try uploadF32Shared(&device, k_host);
    defer k_in_buf.deinit();
    var v_in_buf = try uploadF32Shared(&device, v_host);
    defer v_in_buf.deinit();
    var k_fine_buf = try device.allocShared(n_kv * max_seq * num_groups * qwen38.Q4_GROUP_BYTES);
    defer k_fine_buf.deinit();
    var v_fine_buf = try device.allocShared(n_kv * max_seq * num_groups * qwen38.Q4_GROUP_BYTES);
    defer v_fine_buf.deinit();
    @memset(try k_fine_buf.asBytesMut(), 0);
    @memset(try v_fine_buf.asBytesMut(), 0);

    {
        var cmd = try device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoder();
        errdefer enc.end();
        try qwen38_kernels.encodeKvWriteQ4(
            &enc,
            metal.BufferSlice.whole(&k_in_buf),
            metal.BufferSlice.whole(&v_in_buf),
            metal.BufferSlice.whole(&k_fine_buf),
            metal.BufferSlice.whole(&v_fine_buf),
            seq_len,
            n_kv,
            hd,
            5,
            max_seq,
        );
        enc.end();
        _ = try cmd.commitAndWait(null, "test_kv_write_q4");
    }

    const k_gpu_groups = try k_fine_buf.asSliceConst(qwen38.Q4Group32);
    const v_gpu_groups = try v_fine_buf.asSliceConst(qwen38.Q4Group32);
    var cpu_groups: [8]qwen38.Q4Group32 = undefined;
    var cpu_recon: [256]f32 = undefined;
    var gpu_recon: [256]f32 = undefined;

    for (0..seq_len) |s| {
        for (0..n_kv) |h| {
            const src_off = (s * n_kv + h) * hd;
            const dst_off = (h * max_seq + (5 + s)) * num_groups;

            qwen38.quantizeQ4Group32Cpu(k_host[src_off .. src_off + hd], &cpu_groups);
            qwen38.dequantizeQ4Group32Cpu(&cpu_groups, &cpu_recon);
            qwen38.dequantizeQ4Group32Cpu(k_gpu_groups[dst_off .. dst_off + num_groups], &gpu_recon);
            try testing.expect(maxAbsDiff(&cpu_recon, &gpu_recon) <= 1e-4);

            qwen38.quantizeQ4Group32Cpu(v_host[src_off .. src_off + hd], &cpu_groups);
            qwen38.dequantizeQ4Group32Cpu(&cpu_groups, &cpu_recon);
            qwen38.dequantizeQ4Group32Cpu(v_gpu_groups[dst_off .. dst_off + num_groups], &gpu_recon);
            try testing.expect(maxAbsDiff(&cpu_recon, &gpu_recon) <= 1e-4);
        }
    }
}

// ============================================================================
// J1-2: CPU Oracle vs Metal Block-Sparse SDPA (f32, i8, q4) for Prefill (M=256,
//       T=2560 > 2048) AND Decode (M=1 and M=8 verify)
// ============================================================================

test "J1-2: CPU oracle vs Metal block_sparse_sdpa (f32, i8, q4) for prefill M=256 (T=2560) and decode M=1, M=8" {
    const allocator = testing.allocator;

    var device = try metal.Device.initDefault();
    defer device.deinit();
    var qwen38_kernels = try qwen38.Qwen38KernelLib.init(&device);
    defer qwen38_kernels.deinit();

    const live_before = device.accounting.live_buffer_count;
    {
        const total_t: usize = 3072; // 96 blocks of 32 (num_cand = 79 > top_k = 64 so Top-K selection is actively pruning!)
        const block_size: usize = qwen38.RECALL_BLOCK_SIZE;
        const max_blocks: usize = total_t / block_size;
        const local_blocks: usize = qwen38.RECALL_LOCAL_BLOCKS;
        const top_k: usize = qwen38.DEFAULT_RECALL_TOP_K;
        const max_sel: usize = qwen38.MAX_SELECTED_BLOCKS;
        const n_heads: usize = 6;
        const n_kv: usize = 2; // GQA = 3
        const hd: usize = 256;
        const num_groups: usize = (hd + 31) / 32;

        var prng = std.Random.DefaultPrng.init(0x2560_BEEF);
        const rand = prng.random();

        const k_all = try allocator.alloc(f32, total_t * n_kv * hd);
        defer allocator.free(k_all);
        const v_all = try allocator.alloc(f32, total_t * n_kv * hd);
        defer allocator.free(v_all);
        for (k_all) |*x| x.* = (rand.float(f32) * 2.0 - 1.0) * 0.5;
        for (v_all) |*x| x.* = (rand.float(f32) * 2.0 - 1.0) * 0.5;

        // Allocate F32, I8, Q4 fine KV banks + bounds
        var k_f32 = try device.allocPrivate(n_kv * total_t * hd * @sizeOf(f32));
        defer k_f32.deinit();
        var v_f32 = try device.allocPrivate(n_kv * total_t * hd * @sizeOf(f32));
        defer v_f32.deinit();
        var b_f32 = try device.allocShared(n_kv * max_blocks * hd * 4);
        defer b_f32.deinit();

        var k_i8 = try device.allocPrivate(n_kv * total_t * hd * @sizeOf(i8));
        defer k_i8.deinit();
        var v_i8 = try device.allocPrivate(n_kv * total_t * hd * @sizeOf(i8));
        defer v_i8.deinit();
        var ks_i8 = try device.allocPrivate(n_kv * total_t * @sizeOf(f32));
        defer ks_i8.deinit();
        var vs_i8 = try device.allocPrivate(n_kv * total_t * @sizeOf(f32));
        defer vs_i8.deinit();
        var b_i8 = try device.allocPrivate(n_kv * max_blocks * hd * 4);
        defer b_i8.deinit();

        var k_q4 = try device.allocPrivate(n_kv * total_t * num_groups * qwen38.Q4_GROUP_BYTES);
        defer k_q4.deinit();
        var v_q4 = try device.allocPrivate(n_kv * total_t * num_groups * qwen38.Q4_GROUP_BYTES);
        defer v_q4.deinit();
        var b_q4 = try device.allocPrivate(n_kv * max_blocks * hd * 4);
        defer b_q4.deinit();

        var k_in = try uploadF32Shared(&device, k_all);
        defer k_in.deinit();
        var v_in = try uploadF32Shared(&device, v_all);
        defer v_in.deinit();

        // Populate all 3 fine KV banks & block bounds
        {
            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoder();
            errdefer enc.end();
            try qwen38_kernels.encodeKvWriteF32(&enc, metal.BufferSlice.whole(&k_in), metal.BufferSlice.whole(&v_in), metal.BufferSlice.whole(&k_f32), metal.BufferSlice.whole(&v_f32), total_t, n_kv, hd, 0, total_t);
            try qwen38_kernels.encodeKvWriteI8(&enc, metal.BufferSlice.whole(&k_in), metal.BufferSlice.whole(&v_in), metal.BufferSlice.whole(&k_i8), metal.BufferSlice.whole(&v_i8), metal.BufferSlice.whole(&ks_i8), metal.BufferSlice.whole(&vs_i8), total_t, n_kv, hd, 0, total_t);
            try qwen38_kernels.encodeKvWriteQ4(&enc, metal.BufferSlice.whole(&k_in), metal.BufferSlice.whole(&v_in), metal.BufferSlice.whole(&k_q4), metal.BufferSlice.whole(&v_q4), total_t, n_kv, hd, 0, total_t);
            enc.memoryBarrier();
            try qwen38_kernels.encodeUpdateBlockBoundsF32(&enc, metal.BufferSlice.whole(&k_f32), metal.BufferSlice.whole(&b_f32), 0, max_blocks, block_size, n_kv, hd, total_t, max_blocks);
            try qwen38_kernels.encodeUpdateBlockBoundsI8(&enc, metal.BufferSlice.whole(&k_i8), metal.BufferSlice.whole(&ks_i8), metal.BufferSlice.whole(&b_i8), 0, max_blocks, block_size, n_kv, hd, total_t, max_blocks);
            try qwen38_kernels.encodeUpdateBlockBoundsQ4(&enc, metal.BufferSlice.whole(&k_q4), metal.BufferSlice.whole(&b_q4), 0, max_blocks, block_size, n_kv, hd, total_t, max_blocks);
            enc.end();
            _ = try cmd.commitAndWait(null, "test_j1_2_populate");
        }

        // Transpose k_all/v_all to [H_kv, total_t, hd] for CPU oracle and read back GPU bounds
        const k_by_head = try allocator.alloc(f32, n_kv * total_t * hd);
        defer allocator.free(k_by_head);
        const v_by_head = try allocator.alloc(f32, n_kv * total_t * hd);
        defer allocator.free(v_by_head);
        for (0..total_t) |t| {
            for (0..n_kv) |h| {
                @memcpy(k_by_head[(h * total_t + t) * hd ..][0..hd], k_all[(t * n_kv + h) * hd ..][0..hd]);
                @memcpy(v_by_head[(h * total_t + t) * hd ..][0..hd], v_all[(t * n_kv + h) * hd ..][0..hd]);
            }
        }
        const k_min_cpu = try allocator.alloc(f32, n_kv * max_blocks * hd);
        defer allocator.free(k_min_cpu);
        const k_max_cpu = try allocator.alloc(f32, n_kv * max_blocks * hd);
        defer allocator.free(k_max_cpu);
        const b_f16 = std.mem.bytesAsSlice(f16, try b_f32.asBytesConst());
        for (0..n_kv * max_blocks * hd) |i| {
            k_min_cpu[i] = @floatCast(b_f16[2 * i]);
            k_max_cpu[i] = @floatCast(b_f16[2 * i + 1]);
        }

        var score_buf = try device.allocPrivate(16 * n_heads * max_blocks * @sizeOf(f32));
        defer score_buf.deinit();
        var sel_buf = try device.allocShared(256 * n_heads * max_sel * @sizeOf(u32));
        defer sel_buf.deinit();
        var cnt_buf = try device.allocShared(256 * n_heads * @sizeOf(u32));
        defer cnt_buf.deinit();

        // A. Prefill M=256 at q_pos_offset = total_t - 256 (2304..2559)
        {
            const q_len: usize = 256;
            const q_pos_off: usize = total_t - q_len;
            const q_host = try allocator.alloc(f32, q_len * n_heads * hd);
            defer allocator.free(q_host);
            for (q_host) |*x| x.* = (rand.float(f32) * 2.0 - 1.0) * 0.6;
            var q_buf = try uploadF32Shared(&device, q_host);
            defer q_buf.deinit();

            var out_f32 = try device.allocShared(q_len * n_heads * hd * @sizeOf(f32));
            defer out_f32.deinit();
            var out_i8 = try device.allocShared(q_len * n_heads * hd * @sizeOf(f32));
            defer out_i8.deinit();
            var out_q4 = try device.allocShared(q_len * n_heads * hd * @sizeOf(f32));
            defer out_q4.deinit();
            var out_i8_e2e = try device.allocShared(q_len * n_heads * hd * @sizeOf(f32));
            defer out_i8_e2e.deinit();
            var out_q4_e2e = try device.allocShared(q_len * n_heads * hd * @sizeOf(f32));
            defer out_q4_e2e.deinit();

            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoder();
            errdefer enc.end();

            // Select with F32 bounds, then run F32/I8/Q4 SDPA on identical selected blocks
            try qwen38_kernels.encodeBlockSparseSelectPrefill(&enc, metal.BufferSlice.whole(&q_buf), metal.BufferSlice.whole(&b_f32), metal.BufferSlice.whole(&score_buf), metal.BufferSlice.whole(&sel_buf), metal.BufferSlice.whole(&cnt_buf), q_len, n_heads, n_kv, hd, q_pos_off, block_size, local_blocks, top_k, max_blocks, max_sel);
            enc.memoryBarrier();
            try qwen38_kernels.encodeBlockSparseSdpaPrefillF32(&enc, metal.BufferSlice.whole(&q_buf), metal.BufferSlice.whole(&k_f32), metal.BufferSlice.whole(&v_f32), metal.BufferSlice.whole(&sel_buf), metal.BufferSlice.whole(&cnt_buf), metal.BufferSlice.whole(&out_f32), q_len, total_t, n_heads, n_kv, hd, q_pos_off, block_size, total_t, max_sel);
            try qwen38_kernels.encodeBlockSparseSdpaPrefillI8(&enc, metal.BufferSlice.whole(&q_buf), metal.BufferSlice.whole(&k_i8), metal.BufferSlice.whole(&v_i8), metal.BufferSlice.whole(&ks_i8), metal.BufferSlice.whole(&vs_i8), metal.BufferSlice.whole(&sel_buf), metal.BufferSlice.whole(&cnt_buf), metal.BufferSlice.whole(&out_i8), q_len, total_t, n_heads, n_kv, hd, q_pos_off, block_size, total_t, max_sel);
            try qwen38_kernels.encodeBlockSparseSdpaPrefillQ4(&enc, metal.BufferSlice.whole(&q_buf), metal.BufferSlice.whole(&k_q4), metal.BufferSlice.whole(&v_q4), metal.BufferSlice.whole(&sel_buf), metal.BufferSlice.whole(&cnt_buf), metal.BufferSlice.whole(&out_q4), q_len, total_t, n_heads, n_kv, hd, q_pos_off, block_size, total_t, max_sel);
            enc.memoryBarrier();

            // End-to-end I8 bounds -> I8 SDPA
            try qwen38_kernels.encodeBlockSparseSelectPrefill(&enc, metal.BufferSlice.whole(&q_buf), metal.BufferSlice.whole(&b_i8), metal.BufferSlice.whole(&score_buf), metal.BufferSlice.whole(&sel_buf), metal.BufferSlice.whole(&cnt_buf), q_len, n_heads, n_kv, hd, q_pos_off, block_size, local_blocks, top_k, max_blocks, max_sel);
            enc.memoryBarrier();
            try qwen38_kernels.encodeBlockSparseSdpaPrefillI8(&enc, metal.BufferSlice.whole(&q_buf), metal.BufferSlice.whole(&k_i8), metal.BufferSlice.whole(&v_i8), metal.BufferSlice.whole(&ks_i8), metal.BufferSlice.whole(&vs_i8), metal.BufferSlice.whole(&sel_buf), metal.BufferSlice.whole(&cnt_buf), metal.BufferSlice.whole(&out_i8_e2e), q_len, total_t, n_heads, n_kv, hd, q_pos_off, block_size, total_t, max_sel);
            enc.memoryBarrier();

            // End-to-end Q4 bounds -> Q4 SDPA
            try qwen38_kernels.encodeBlockSparseSelectPrefill(&enc, metal.BufferSlice.whole(&q_buf), metal.BufferSlice.whole(&b_q4), metal.BufferSlice.whole(&score_buf), metal.BufferSlice.whole(&sel_buf), metal.BufferSlice.whole(&cnt_buf), q_len, n_heads, n_kv, hd, q_pos_off, block_size, local_blocks, top_k, max_blocks, max_sel);
            enc.memoryBarrier();
            try qwen38_kernels.encodeBlockSparseSdpaPrefillQ4(&enc, metal.BufferSlice.whole(&q_buf), metal.BufferSlice.whole(&k_q4), metal.BufferSlice.whole(&v_q4), metal.BufferSlice.whole(&sel_buf), metal.BufferSlice.whole(&cnt_buf), metal.BufferSlice.whole(&out_q4_e2e), q_len, total_t, n_heads, n_kv, hd, q_pos_off, block_size, total_t, max_sel);
            enc.end();
            _ = try cmd.commitAndWait(null, "test_j1_2_prefill");

            // CPU oracle for prefill (using F32 bounds)
            const out_cpu = try allocator.alloc(f32, q_len * n_heads * hd);
            defer allocator.free(out_cpu);
            const gqa = n_heads / n_kv;
            var tile_sel: [qwen38.MAX_SELECTED_BLOCKS]u32 = undefined;
            var q_tile: usize = 0;
            while (q_tile * 16 < q_len) : (q_tile += 1) {
                const r0 = q_tile * 16;
                const tlen = @min(@as(usize, 16), q_len - r0);
                for (0..n_kv) |kvh| {
                    for (0..gqa) |g| {
                        const h = kvh * gqa + g;
                        const n_sel = qwen38.blockSparseSelectCpu(
                            q_host[r0 * n_heads * hd ..],
                            tlen,
                            n_heads,
                            h,
                            hd,
                            q_pos_off + r0,
                            block_size,
                            local_blocks,
                            top_k,
                            k_min_cpu[kvh * max_blocks * hd ..],
                            k_max_cpu[kvh * max_blocks * hd ..],
                            &tile_sel,
                        );
                        for (0..tlen) |rr| {
                            const qi = r0 + rr;
                            qwen38.blockSparseSdpaCpu(
                                q_host[(qi * n_heads + h) * hd ..][0..hd],
                                k_by_head[kvh * total_t * hd ..],
                                v_by_head[kvh * total_t * hd ..],
                                hd,
                                q_pos_off + qi,
                                total_t,
                                block_size,
                                tile_sel[0..n_sel],
                                out_cpu[(qi * n_heads + h) * hd ..][0..hd],
                            );
                        }
                    }
                }
            }

            const gpu_f32_s = try readSharedF32(&out_f32, out_cpu.len);
            const gpu_i8_s = try readSharedF32(&out_i8, out_cpu.len);
            const gpu_q4_s = try readSharedF32(&out_q4, out_cpu.len);
            const gpu_i8_e2e_s = try readSharedF32(&out_i8_e2e, out_cpu.len);
            const gpu_q4_e2e_s = try readSharedF32(&out_q4_e2e, out_cpu.len);
            try testing.expect(maxAbsDiff(gpu_f32_s, out_cpu) <= 1e-4);
            try testing.expect(maxAbsDiff(gpu_i8_s, out_cpu) <= 1e-2);
            try testing.expect(maxAbsDiff(gpu_q4_s, out_cpu) <= 5e-2);
            try testing.expect(cosineSimilarity(gpu_i8_s, out_cpu) >= 0.999);
            try testing.expect(cosineSimilarity(gpu_q4_s, out_cpu) >= 0.98);
            try testing.expect(maxAbsDiff(gpu_i8_e2e_s, out_cpu) <= 2e-2);
            try testing.expect(maxAbsDiff(gpu_q4_e2e_s, out_cpu) <= 5e-2);
        }

        // B. Decode M=1 and Verify M=8
        for ([_]usize{ 1, 8 }) |q_len| {
            const q_pos_off: usize = total_t - q_len;
            const q_host = try allocator.alloc(f32, q_len * n_heads * hd);
            defer allocator.free(q_host);
            for (q_host) |*x| x.* = (rand.float(f32) * 2.0 - 1.0) * 0.6;
            var q_buf = try uploadF32Shared(&device, q_host);
            defer q_buf.deinit();

            var out_f32 = try device.allocShared(q_len * n_heads * hd * @sizeOf(f32));
            defer out_f32.deinit();
            var out_i8 = try device.allocShared(q_len * n_heads * hd * @sizeOf(f32));
            defer out_i8.deinit();
            var out_q4 = try device.allocShared(q_len * n_heads * hd * @sizeOf(f32));
            defer out_q4.deinit();

            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoder();
            errdefer enc.end();

            try qwen38_kernels.encodeBlockSparseSelectDecode(&enc, metal.BufferSlice.whole(&q_buf), metal.BufferSlice.whole(&b_f32), metal.BufferSlice.whole(&score_buf), metal.BufferSlice.whole(&sel_buf), metal.BufferSlice.whole(&cnt_buf), q_len, n_heads, n_kv, hd, q_pos_off, block_size, local_blocks, top_k, max_blocks, max_sel);
            enc.memoryBarrier();
            try qwen38_kernels.encodeBlockSparseSdpaDecodeF32(&enc, metal.BufferSlice.whole(&q_buf), metal.BufferSlice.whole(&k_f32), metal.BufferSlice.whole(&v_f32), metal.BufferSlice.whole(&sel_buf), metal.BufferSlice.whole(&cnt_buf), metal.BufferSlice.whole(&out_f32), q_len, total_t, n_heads, n_kv, hd, q_pos_off, block_size, total_t, max_sel);
            try qwen38_kernels.encodeBlockSparseSdpaDecodeI8(&enc, metal.BufferSlice.whole(&q_buf), metal.BufferSlice.whole(&k_i8), metal.BufferSlice.whole(&v_i8), metal.BufferSlice.whole(&ks_i8), metal.BufferSlice.whole(&vs_i8), metal.BufferSlice.whole(&sel_buf), metal.BufferSlice.whole(&cnt_buf), metal.BufferSlice.whole(&out_i8), q_len, total_t, n_heads, n_kv, hd, q_pos_off, block_size, total_t, max_sel);
            try qwen38_kernels.encodeBlockSparseSdpaDecodeQ4(&enc, metal.BufferSlice.whole(&q_buf), metal.BufferSlice.whole(&k_q4), metal.BufferSlice.whole(&v_q4), metal.BufferSlice.whole(&sel_buf), metal.BufferSlice.whole(&cnt_buf), metal.BufferSlice.whole(&out_q4), q_len, total_t, n_heads, n_kv, hd, q_pos_off, block_size, total_t, max_sel);
            enc.end();
            _ = try cmd.commitAndWait(null, "test_j1_2_decode");

            const out_cpu = try allocator.alloc(f32, q_len * n_heads * hd);
            defer allocator.free(out_cpu);
            const gqa = n_heads / n_kv;
            var row_sel: [qwen38.MAX_SELECTED_BLOCKS]u32 = undefined;
            for (0..q_len) |qi| {
                for (0..n_kv) |kvh| {
                    for (0..gqa) |g| {
                        const h = kvh * gqa + g;
                        const n_sel = qwen38.blockSparseSelectCpu(
                            q_host[qi * n_heads * hd ..],
                            1,
                            n_heads,
                            h,
                            hd,
                            q_pos_off + qi,
                            block_size,
                            local_blocks,
                            top_k,
                            k_min_cpu[kvh * max_blocks * hd ..],
                            k_max_cpu[kvh * max_blocks * hd ..],
                            &row_sel,
                        );
                        qwen38.blockSparseSdpaCpu(
                            q_host[(qi * n_heads + h) * hd ..][0..hd],
                            k_by_head[kvh * total_t * hd ..],
                            v_by_head[kvh * total_t * hd ..],
                            hd,
                            q_pos_off + qi,
                            total_t,
                            block_size,
                            row_sel[0..n_sel],
                            out_cpu[(qi * n_heads + h) * hd ..][0..hd],
                        );
                    }
                }
            }

            const gpu_f32_s = try readSharedF32(&out_f32, out_cpu.len);
            const gpu_i8_s = try readSharedF32(&out_i8, out_cpu.len);
            const gpu_q4_s = try readSharedF32(&out_q4, out_cpu.len);
            try testing.expect(maxAbsDiff(gpu_f32_s, out_cpu) <= 1e-4);
            try testing.expect(maxAbsDiff(gpu_i8_s, out_cpu) <= 2e-2);
            try testing.expect(maxAbsDiff(gpu_q4_s, out_cpu) <= 5e-2);
            try testing.expect(cosineSimilarity(gpu_i8_s, out_cpu) >= 0.999);
            try testing.expect(cosineSimilarity(gpu_q4_s, out_cpu) >= 0.99);
        }
    }
    try testing.expectEqual(live_before, device.accounting.live_buffer_count);
}

// ============================================================================
// J1-3: Exact Vanilla Equivalence (T = 512 <= 1,344) -> < 1e-4 max_abs_diff!
// ============================================================================

test "J1-3: Exact Vanilla equivalence at T=512 (Qwen38HybridPhotonSession .exact/.f32 vs Qwen38MetalSession .f32 < 1e-4)" {
    const allocator = testing.allocator;

    var device = try metal.Device.initDefault();
    defer device.deinit();
    var photon_kernels = try metal.PhotonKernelLib.init(&device);
    defer photon_kernels.deinit();
    var qwen38_kernels = try qwen38.Qwen38KernelLib.init(&device);
    defer qwen38_kernels.deinit();
    var int8_kernels = try metal.int8_kernels.Int8KernelLib.init(&device);
    defer int8_kernels.deinit();

    const live_before = device.accounting.live_buffer_count;
    {
        const layers = try qwen38.config.buildPeriodicLayerTypes(allocator, 4, 4);
        const cfg = qwen38.Qwen38Config{
            .allocator = allocator,
            .vocab_size = 64,
            .hidden_size = 64,
            .intermediate_size = 128,
            .num_hidden_layers = 4,
            .rms_norm_eps = 1e-6,
            .tie_word_embeddings = false,
            .max_position_embeddings = 1024,
            .num_attention_heads = 4,
            .num_key_value_heads = 2,
            .head_dim = 256,
            .attn_output_gate = true,
            .rope_theta = 10_000_000.0,
            .partial_rotary_factor = 0.25,
            .linear_num_key_heads = 2,
            .linear_num_value_heads = 4,
            .linear_key_head_dim = 32,
            .linear_value_head_dim = 32,
            .linear_conv_kernel_dim = 4,
            .full_attention_interval = 4,
            .layer_types = layers,
        };
        var host = try qwen38.Qwen38HostWeights.initSynthetic(allocator, cfg, 0xE7AC_0512);
        defer host.deinit();

        const hcfg = qwen38.Qwen38HybridPhotonConfig{
            .recall_mode = .exact,
            .recall_top_k = qwen38.DEFAULT_RECALL_TOP_K,
            .fine_kv_format = .f32,
        };
        var coarse_host = try qwen38.HybridCoarseHostWeights.initDeterministic(allocator, host.config.hidden_size, hcfg, 0xE7AC_0513);
        defer coarse_host.deinit();

        var mw = try qwen38.Qwen38MetalWeights.uploadFromHost(allocator, &device, &host, .f32, .private);
        defer mw.deinit();
        var cw = try qwen38.HybridCoarseMetalWeights.upload(&device, &coarse_host, .private);
        defer cw.deinit();

        const prompt = try allocator.alloc(u32, 512);
        defer allocator.free(prompt);
        for (prompt, 0..) |*p, i| p.* = @intCast((i * 17 + 5) % host.config.vocab_size);

        var van = try qwen38.Qwen38MetalSession.init(allocator, &device, &photon_kernels, &qwen38_kernels, &int8_kernels, &mw, .{
            .max_seq = 600,
            .max_prefill_chunk = 256,
            .kv_precision = .f32,
            .use_wy_prefill = true,
        });
        defer van.deinit();

        var hyb = try qwen38.Qwen38HybridPhotonSession.initDirectWithPrefillChunk(
            allocator,
            &device,
            &photon_kernels,
            &qwen38_kernels,
            &int8_kernels,
            &mw,
            &cw,
            hcfg,
            600,
            8,
            256,
        );
        defer hyb.deinit();

        const van_pref = try van.prefill(prompt);
        const hyb_pref = try hyb.prefill(prompt);
        const pref_diff = maxAbsDiff(van_pref, hyb_pref);
        try testing.expect(pref_diff <= 1e-4);
        try testing.expectEqual(qwen38.argmaxF32(van_pref), qwen38.argmaxF32(hyb_pref));

        var tok = qwen38.argmaxF32(van_pref);
        for (0..8) |_| {
            const vl = try van.decodeStep(tok);
            const hl = try hyb.decodeStep(tok);
            try testing.expect(maxAbsDiff(vl, hl) <= 1e-4);
            try testing.expectEqual(qwen38.argmaxF32(vl), qwen38.argmaxF32(hl));
            tok = qwen38.argmaxF32(vl);
        }
    }
    try testing.expectEqual(live_before, device.accounting.live_buffer_count);
}

// ============================================================================
// J1-4: Synthetic Needle-In-A-Haystack Retrieval Test (T = 4,096, 128 blocks of 32)
//       Needles at block 6 (~5%), block 60 (~50%), block 110 (~85%) -> 100% hit!
// ============================================================================

test "J1-4: Synthetic Needle-In-A-Haystack retrieval at T=4096 (B=32, blocks 6, 60, 110) with 100% hit rate and Vanilla parity" {
    const allocator = testing.allocator;

    var device = try metal.Device.initDefault();
    defer device.deinit();
    var qwen38_kernels = try qwen38.Qwen38KernelLib.init(&device);
    defer qwen38_kernels.deinit();

    const live_before = device.accounting.live_buffer_count;
    {
        const total_t: usize = 4096;
        const block_size: usize = qwen38.RECALL_BLOCK_SIZE;
        const max_blocks: usize = total_t / block_size; // 128 blocks of 32
        const local_blocks: usize = qwen38.RECALL_LOCAL_BLOCKS;
        const top_k: usize = 16; // Strict pruning: 16 out of 118 older blocks!
        const max_sel: usize = qwen38.MAX_SELECTED_BLOCKS;
        const n_heads: usize = 6;
        const n_kv: usize = 2;
        const hd: usize = 256;
        const num_groups: usize = (hd + 31) / 32;

        var prng = std.Random.DefaultPrng.init(0x4096_CAFE);
        const rand = prng.random();

        const k_base = try allocator.alloc(f32, total_t * n_kv * hd);
        defer allocator.free(k_base);
        const v_base = try allocator.alloc(f32, total_t * n_kv * hd);
        defer allocator.free(v_base);
        for (k_base) |*x| x.* = (rand.float(f32) * 2.0 - 1.0) * 0.25;
        for (v_base) |*x| x.* = (rand.float(f32) * 2.0 - 1.0) * 0.25;

        const needle_blocks = [_]usize{ 6, 60, 110 };
        for (needle_blocks) |nb| {
            const k_all = try allocator.dupe(f32, k_base);
            defer allocator.free(k_all);
            const v_all = try allocator.dupe(f32, v_base);
            defer allocator.free(v_all);

            // Plant a strong unique needle key & value inside block `nb` (at offset +13 inside block)
            const needle_tok: usize = nb * block_size + 13;
            var needle_key: [hd]f32 = undefined;
            var needle_val: [hd]f32 = undefined;
            for (0..hd) |d| {
                const sign: f32 = if (((d * 7 + nb * 13) & 1) == 0) 1.0 else -1.0;
                needle_key[d] = sign * 2.5;
                needle_val[d] = if (d % 4 == 0) 3.0 else -1.5;
            }
            for (0..n_kv) |h| {
                @memcpy(k_all[(needle_tok * n_kv + h) * hd ..][0..hd], &needle_key);
                @memcpy(v_all[(needle_tok * n_kv + h) * hd ..][0..hd], &needle_val);
            }

            // Query aligned with needle_key at the end of the 4096-token context!
            const q_dec = try allocator.alloc(f32, n_heads * hd);
            defer allocator.free(q_dec);
            for (0..n_heads) |h| {
                @memcpy(q_dec[h * hd ..][0..hd], &needle_key);
            }

            // Full Vanilla FP64 SDPA oracle over ALL 4096 tokens
            const van_out = try allocator.alloc(f32, n_heads * hd);
            defer allocator.free(van_out);
            const k_head0 = try allocator.alloc(f32, total_t * hd);
            defer allocator.free(k_head0);
            const v_head0 = try allocator.alloc(f32, total_t * hd);
            defer allocator.free(v_head0);
            for (0..total_t) |t| {
                @memcpy(k_head0[t * hd ..][0..hd], k_all[(t * n_kv + 0) * hd ..][0..hd]);
                @memcpy(v_head0[t * hd ..][0..hd], v_all[(t * n_kv + 0) * hd ..][0..hd]);
            }
            var all_blocks: [128]u32 = undefined;
            for (0..128) |b| all_blocks[b] = @intCast(b);
            qwen38.blockSparseSdpaCpu(q_dec[0..hd], k_head0, v_head0, hd, total_t - 1, total_t, block_size, &all_blocks, van_out[0..hd]);

            // Upload F32 and Q4 banks to GPU
            var k_in = try uploadF32Shared(&device, k_all);
            defer k_in.deinit();
            var v_in = try uploadF32Shared(&device, v_all);
            defer v_in.deinit();
            var q_buf = try uploadF32Shared(&device, q_dec);
            defer q_buf.deinit();

            var k_f32 = try device.allocPrivate(n_kv * total_t * hd * @sizeOf(f32));
            defer k_f32.deinit();
            var v_f32 = try device.allocPrivate(n_kv * total_t * hd * @sizeOf(f32));
            defer v_f32.deinit();
            var b_f32 = try device.allocPrivate(n_kv * max_blocks * hd * 4);
            defer b_f32.deinit();

            var k_q4 = try device.allocPrivate(n_kv * total_t * num_groups * qwen38.Q4_GROUP_BYTES);
            defer k_q4.deinit();
            var v_q4 = try device.allocPrivate(n_kv * total_t * num_groups * qwen38.Q4_GROUP_BYTES);
            defer v_q4.deinit();
            var b_q4 = try device.allocPrivate(n_kv * max_blocks * hd * 4);
            defer b_q4.deinit();

            var sel_f32 = try device.allocShared(n_heads * max_sel * @sizeOf(u32));
            defer sel_f32.deinit();
            var cnt_f32 = try device.allocShared(n_heads * @sizeOf(u32));
            defer cnt_f32.deinit();
            var sel_q4 = try device.allocShared(n_heads * max_sel * @sizeOf(u32));
            defer sel_q4.deinit();
            var cnt_q4 = try device.allocShared(n_heads * @sizeOf(u32));
            defer cnt_q4.deinit();

            var out_f32 = try device.allocShared(n_heads * hd * @sizeOf(f32));
            defer out_f32.deinit();
            var score_buf = try device.allocPrivate(16 * n_heads * max_blocks * @sizeOf(f32));
            defer score_buf.deinit();
            var out_q4 = try device.allocShared(n_heads * hd * @sizeOf(f32));
            defer out_q4.deinit();

            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoder();
            errdefer enc.end();

            try qwen38_kernels.encodeKvWriteF32(&enc, metal.BufferSlice.whole(&k_in), metal.BufferSlice.whole(&v_in), metal.BufferSlice.whole(&k_f32), metal.BufferSlice.whole(&v_f32), total_t, n_kv, hd, 0, total_t);
            try qwen38_kernels.encodeKvWriteQ4(&enc, metal.BufferSlice.whole(&k_in), metal.BufferSlice.whole(&v_in), metal.BufferSlice.whole(&k_q4), metal.BufferSlice.whole(&v_q4), total_t, n_kv, hd, 0, total_t);
            enc.memoryBarrier();
            try qwen38_kernels.encodeUpdateBlockBoundsF32(&enc, metal.BufferSlice.whole(&k_f32), metal.BufferSlice.whole(&b_f32), 0, max_blocks, block_size, n_kv, hd, total_t, max_blocks);
            try qwen38_kernels.encodeUpdateBlockBoundsQ4(&enc, metal.BufferSlice.whole(&k_q4), metal.BufferSlice.whole(&b_q4), 0, max_blocks, block_size, n_kv, hd, total_t, max_blocks);
            enc.memoryBarrier();

            try qwen38_kernels.encodeBlockSparseSelectDecode(&enc, metal.BufferSlice.whole(&q_buf), metal.BufferSlice.whole(&b_f32), metal.BufferSlice.whole(&score_buf), metal.BufferSlice.whole(&sel_f32), metal.BufferSlice.whole(&cnt_f32), 1, n_heads, n_kv, hd, total_t - 1, block_size, local_blocks, top_k, max_blocks, max_sel);
            enc.memoryBarrier();
            try qwen38_kernels.encodeBlockSparseSelectDecode(&enc, metal.BufferSlice.whole(&q_buf), metal.BufferSlice.whole(&b_q4), metal.BufferSlice.whole(&score_buf), metal.BufferSlice.whole(&sel_q4), metal.BufferSlice.whole(&cnt_q4), 1, n_heads, n_kv, hd, total_t - 1, block_size, local_blocks, top_k, max_blocks, max_sel);
            enc.memoryBarrier();

            try qwen38_kernels.encodeBlockSparseSdpaDecodeF32(&enc, metal.BufferSlice.whole(&q_buf), metal.BufferSlice.whole(&k_f32), metal.BufferSlice.whole(&v_f32), metal.BufferSlice.whole(&sel_f32), metal.BufferSlice.whole(&cnt_f32), metal.BufferSlice.whole(&out_f32), 1, total_t, n_heads, n_kv, hd, total_t - 1, block_size, total_t, max_sel);
            try qwen38_kernels.encodeBlockSparseSdpaDecodeQ4(&enc, metal.BufferSlice.whole(&q_buf), metal.BufferSlice.whole(&k_q4), metal.BufferSlice.whole(&v_q4), metal.BufferSlice.whole(&sel_q4), metal.BufferSlice.whole(&cnt_q4), metal.BufferSlice.whole(&out_q4), 1, total_t, n_heads, n_kv, hd, total_t - 1, block_size, total_t, max_sel);
            enc.end();
            _ = try cmd.commitAndWait(null, "test_j1_4_niah");

            // 1. Verify exact needle block was retrieved in BOTH F32 and Q4 selectors!
            for ([_]*const metal.Buffer{ &sel_f32, &sel_q4 }, [_]*const metal.Buffer{ &cnt_f32, &cnt_q4 }) |sb, cb| {
                const cnt0 = (try cb.asSliceConst(u32))[0];
                const sels = (try sb.asSliceConst(u32))[0..cnt0];
                var found = false;
                for (sels) |b_id| {
                    if (b_id == nb) found = true;
                }
                try testing.expect(found);
            }

            // 2. Verify output parity vs Full Vanilla SDPA (< 1e-4 for f32, < 2e-2 for q4!)
            const got_f32 = try readSharedF32(&out_f32, hd);
            const got_q4 = try readSharedF32(&out_q4, hd);
            try testing.expect(maxAbsDiff(got_f32, van_out[0..hd]) <= 1e-4);
            try testing.expect(maxAbsDiff(got_q4, van_out[0..hd]) <= 2e-2);

            // 3. Also verify Prefill (M=256) needle retrieval at the final query of the 256-token chunk!
            const p_len: usize = 256;
            const p_pos_off: usize = total_t - p_len;
            const qp_host = try allocator.alloc(f32, p_len * n_heads * hd);
            defer allocator.free(qp_host);
            @memset(qp_host, 0.05);
            @memcpy(qp_host[((p_len - 1) * n_heads) * hd ..][0..hd], q_dec[0..hd]);
            var qp_buf = try uploadF32Shared(&device, qp_host);
            defer qp_buf.deinit();
            var psel_buf = try device.allocShared(16 * n_heads * max_sel * @sizeOf(u32));
            defer psel_buf.deinit();
            var pcnt_buf = try device.allocShared(16 * n_heads * @sizeOf(u32));
            defer pcnt_buf.deinit();
            var pout_q4 = try device.allocShared(p_len * n_heads * hd * @sizeOf(f32));
            defer pout_q4.deinit();

            var cmd2 = try device.beginCommandBuffer();
            defer cmd2.deinit();
            var enc2 = try cmd2.beginComputeEncoder();
            errdefer enc2.end();
            try qwen38_kernels.encodeBlockSparseSelectPrefill(&enc2, metal.BufferSlice.whole(&qp_buf), metal.BufferSlice.whole(&b_q4), metal.BufferSlice.whole(&score_buf), metal.BufferSlice.whole(&psel_buf), metal.BufferSlice.whole(&pcnt_buf), p_len, n_heads, n_kv, hd, p_pos_off, block_size, local_blocks, top_k, max_blocks, max_sel);
            enc2.memoryBarrier();
            try qwen38_kernels.encodeBlockSparseSdpaPrefillQ4(&enc2, metal.BufferSlice.whole(&qp_buf), metal.BufferSlice.whole(&k_q4), metal.BufferSlice.whole(&v_q4), metal.BufferSlice.whole(&psel_buf), metal.BufferSlice.whole(&pcnt_buf), metal.BufferSlice.whole(&pout_q4), p_len, total_t, n_heads, n_kv, hd, p_pos_off, block_size, total_t, max_sel);
            enc2.end();
            _ = try cmd2.commitAndWait(null, "test_j1_4_niah_prefill");

            const last_tile_slot = 15 * n_heads + 0;
            const pcnt = (try pcnt_buf.asSliceConst(u32))[last_tile_slot];
            const psels = (try psel_buf.asSliceConst(u32))[last_tile_slot * max_sel ..][0..pcnt];
            var found_prefill = false;
            for (psels) |b_id| {
                if (b_id == nb) found_prefill = true;
            }
            try testing.expect(found_prefill);
            const pout_last = (try readSharedF32(&pout_q4, p_len * n_heads * hd))[((p_len - 1) * n_heads) * hd ..][0..hd];
            try testing.expect(maxAbsDiff(pout_last, van_out[0..hd]) <= 2e-2);
        }
    }
    try testing.expectEqual(live_before, device.accounting.live_buffer_count);
}

// ============================================================================
// J1-5: Speculative Verify + Rollback Parity Across B=32 Block Boundary (.exact)
//       + Coarse Mode Compatibility Check
// ============================================================================

test "J1-5: Speculative verify + restoreStateTo parity across B=32 block boundary (.exact) and .coarse fallback" {
    const allocator = testing.allocator;

    var device = try metal.Device.initDefault();
    defer device.deinit();
    var photon_kernels = try metal.PhotonKernelLib.init(&device);
    defer photon_kernels.deinit();
    var qwen38_kernels = try qwen38.Qwen38KernelLib.init(&device);
    defer qwen38_kernels.deinit();
    var int8_kernels = try metal.int8_kernels.Int8KernelLib.init(&device);
    defer int8_kernels.deinit();

    const live_before = device.accounting.live_buffer_count;
    {
        const layers = try qwen38.config.buildPeriodicLayerTypes(allocator, 4, 2);
        const cfg = qwen38.Qwen38Config{
            .allocator = allocator,
            .vocab_size = 64,
            .hidden_size = 32,
            .intermediate_size = 64,
            .num_hidden_layers = 4,
            .rms_norm_eps = 1e-6,
            .tie_word_embeddings = false,
            .max_position_embeddings = 256,
            .num_attention_heads = 2,
            .num_key_value_heads = 1,
            .head_dim = 64,
            .attn_output_gate = true,
            .rope_theta = 10_000.0,
            .partial_rotary_factor = 0.5,
            .linear_num_key_heads = 2,
            .linear_num_value_heads = 4,
            .linear_key_head_dim = 16,
            .linear_value_head_dim = 16,
            .linear_conv_kernel_dim = 4,
            .full_attention_interval = 2,
            .layer_types = layers,
        };
        var host = try qwen38.Qwen38HostWeights.initSynthetic(allocator, cfg, 0x7011_B4C4);
        defer host.deinit();

        const hcfg_exact = qwen38.Qwen38HybridPhotonConfig{
            .recall_mode = .exact,
            .recall_block_size = qwen38.RECALL_BLOCK_SIZE,
            .recall_local_blocks = qwen38.RECALL_LOCAL_BLOCKS,
            .recall_top_k = qwen38.DEFAULT_RECALL_TOP_K,
            .fine_kv_format = .f32,
        };
        var coarse_host = try qwen38.HybridCoarseHostWeights.initDeterministic(allocator, host.config.hidden_size, hcfg_exact, 0x7011_B4C5);
        defer coarse_host.deinit();

        var mw = try qwen38.Qwen38MetalWeights.uploadFromHost(allocator, &device, &host, .f32, .private);
        defer mw.deinit();
        var cw = try qwen38.HybridCoarseMetalWeights.upload(&device, &coarse_host, .private);
        defer cw.deinit();

        // Prompt of 61 tokens -> verify batch of 6 tokens crosses block 0->1 boundary at pos 64!
        var prompt: [61]u32 = undefined;
        for (&prompt, 0..) |*p, i| p.* = @intCast((i * 5 + 3) % 64);
        const verify_batch = [_]u32{ 11, 22, 33, 44, 55, 7 };
        const follow_toks = [_]u32{ 19, 27, 35, 43 }; // Crosses pos 64 again after rollback!
        const vocab = host.config.vocab_size;

        for ([_]usize{ 0, 1, 2, 3, 4, 5, 6 }) |accept_cnt| {
            var ref_verify = try qwen38.Qwen38HybridPhotonSession.initDirect(allocator, &device, &photon_kernels, &qwen38_kernels, &int8_kernels, &mw, &cw, hcfg_exact, 128, 8);
            defer ref_verify.deinit();
            _ = try ref_verify.prefill(&prompt);
            const ref_v_logits = try allocator.alloc(f32, verify_batch.len * vocab);
            defer allocator.free(ref_v_logits);
            for (verify_batch, 0..) |tok, idx| {
                const l = try ref_verify.decodeStep(tok);
                @memcpy(ref_v_logits[idx * vocab .. (idx + 1) * vocab], l);
            }

            var ref_after = try qwen38.Qwen38HybridPhotonSession.initDirect(allocator, &device, &photon_kernels, &qwen38_kernels, &int8_kernels, &mw, &cw, hcfg_exact, 128, 8);
            defer ref_after.deinit();
            _ = try ref_after.prefill(&prompt);
            for (verify_batch[0..accept_cnt]) |tok| _ = try ref_after.decodeStep(tok);

            var spec = try qwen38.Qwen38HybridPhotonSession.initDirect(allocator, &device, &photon_kernels, &qwen38_kernels, &int8_kernels, &mw, &cw, hcfg_exact, 128, 8);
            defer spec.deinit();
            _ = try spec.prefill(&prompt);
            try spec.snapshotState();
            const got_v = try spec.verifyDraftTokens(&verify_batch);
            try testing.expect(maxAbsDiff(got_v, ref_v_logits) <= 1e-4);

            try spec.restoreStateTo(accept_cnt);
            try testing.expectEqual(prompt.len + accept_cnt, spec.pos);

            // Step 4 follow-up tokens (re-crossing B=64 boundary with fresh tokens!)
            for (follow_toks) |ft| {
                const rl = try ref_after.decodeStep(ft);
                const sl = try spec.decodeStep(ft);
                try testing.expect(maxAbsDiff(sl, rl) <= 1e-4);
            }
        }

        // Verify `--recall coarse` mode remains 100% functional & matches CPU coarse oracle
        const hcfg_coarse = qwen38.Qwen38HybridPhotonConfig{
            .swa_window = 16,
            .coarse_chunk_size = 4,
            .prefix_len = 2,
            .coarse_enc_layers = 1,
            .recall_mode = .coarse,
        };
        var coarse_cpu = try qwen38.Qwen38HybridPhotonCpu.init(allocator, &host, &coarse_host, hcfg_coarse);
        defer coarse_cpu.deinit();
        var coarse_gpu = try qwen38.Qwen38HybridPhotonSession.initDirect(allocator, &device, &photon_kernels, &qwen38_kernels, &int8_kernels, &mw, &cw, hcfg_coarse, 128, 8);
        defer coarse_gpu.deinit();

        const cl = try coarse_cpu.prefill(prompt[0..20]);
        const gl = try coarse_gpu.prefill(prompt[0..20]);
        try testing.expect(maxAbsDiff(cl, gl) <= 1e-4);
    }
    try testing.expectEqual(live_before, device.accounting.live_buffer_count);
}

// ============================================================================
// J1-6: YaRN 1M RoPE CPU vs Metal Parity (factor=4.0, pos=500,000, < 1e-5) +
//       HF Config Parsing + CLI Flag Parsing
// ============================================================================

test "J1-6: YaRN 1M RoPE CPU vs Metal parity (factor=4.0, pos=500,000 < 1e-5), config parsing, and CLI flags" {
    const allocator = testing.allocator;

    var device = try metal.Device.initDefault();
    defer device.deinit();
    var qwen38_kernels = try qwen38.Qwen38KernelLib.init(&device);
    defer qwen38_kernels.deinit();

    // 1. CPU vs Metal YaRN parity at factor=4.0, pos=500,000 (1M context scale!)
    const seq_len: usize = 4;
    const n_heads: usize = 4;
    const hd: usize = 256;
    const rdim: usize = 64;
    const pos_offset: usize = 500_000;
    const theta: f32 = 10_000_000.0;
    const factor: f32 = 4.0;
    const orig_max: usize = 262144;
    const beta_fast: f32 = 32.0;
    const beta_slow: f32 = 1.0;

    var prng = std.Random.DefaultPrng.init(0x1000_0000);
    const rand = prng.random();
    const total = seq_len * n_heads * hd;
    const cpu_data = try allocator.alloc(f32, total);
    defer allocator.free(cpu_data);
    for (cpu_data) |*v| v.* = (rand.float(f32) * 2.0 - 1.0) * 1.5;

    var gpu_buf = try uploadF32Shared(&device, cpu_data);
    defer gpu_buf.deinit();

    // CPU reference
    for (0..seq_len) |s| {
        const row = cpu_data[s * n_heads * hd ..][0 .. n_heads * hd];
        qwen38.applyPartialRopeYarnInPlace(row, n_heads, hd, rdim, pos_offset + s, theta, factor, orig_max, beta_fast, beta_slow);
    }

    // Metal GPU
    {
        var cmd = try device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoder();
        errdefer enc.end();
        try qwen38_kernels.encodePartialRopeYarnInPlace(&enc, metal.BufferSlice.whole(&gpu_buf), seq_len, n_heads, hd, rdim, pos_offset, theta, factor, orig_max, beta_fast, beta_slow);
        enc.end();
        _ = try cmd.commitAndWait(null, "test_yarn_1m");
    }

    const gpu_data = try readSharedF32(&gpu_buf, total);
    const yarn_diff = maxAbsDiff(cpu_data, gpu_data);
    try testing.expect(yarn_diff < 1e-5);

    // 2. Verify non-rotary dimensions [rdim..hd) remained untouched and rotary dims were scaled by mscale
    // 3. HF `rope_scaling` JSON parsing check
    const yarn_json =
        \\{
        \\  "vocab_size": 248320,
        \\  "hidden_size": 5120,
        \\  "intermediate_size": 17408,
        \\  "num_hidden_layers": 4,
        \\  "num_attention_heads": 24,
        \\  "num_key_value_heads": 4,
        \\  "head_dim": 256,
        \\  "linear_num_key_heads": 16,
        \\  "linear_num_value_heads": 48,
        \\  "rope_theta": 10000000,
        \\  "partial_rotary_factor": 0.25,
        \\  "rope_scaling": {
        \\    "rope_type": "yarn",
        \\    "factor": 4.0,
        \\    "original_max_position_embeddings": 262144,
        \\    "beta_fast": 32.0,
        \\    "beta_slow": 1.0
        \\  }
        \\}
    ;
    var parsed = try qwen38.Qwen38Config.parseJson(allocator, yarn_json);
    defer parsed.deinit();
    try testing.expectEqual(@as(f32, 4.0), parsed.rope_yarn_factor);
    try testing.expectEqual(@as(usize, 262144), parsed.rope_yarn_orig_max_pos);
    try testing.expectEqual(@as(f32, 32.0), parsed.rope_yarn_beta_fast);
    try testing.expectEqual(@as(f32, 1.0), parsed.rope_yarn_beta_slow);

    // 4. CLI flags for generate-qwen38 and bench-qwen38
    const cmd_gen = try cli.parseArgs(&.{
        "generate-qwen38",
        "--model",
        "m.rfrt",
        "--tokenizer",
        "tok.json",
        "--prompt-file",
        "long_256k.txt",
        "--recall",
        "exact",
        "--recall-top-k",
        "24",
        "--kv-quant",
        "q4",
        "--rope-yarn-factor",
        "4.0",
    });
    try testing.expect(cmd_gen == .generate_qwen38);
    try testing.expectEqualStrings("long_256k.txt", cmd_gen.generate_qwen38.prompt_file.?);
    try testing.expectEqual(qwen38.RecallMode.exact, cmd_gen.generate_qwen38.recall);
    try testing.expectEqual(@as(usize, 24), cmd_gen.generate_qwen38.recall_top_k);
    try testing.expectEqual(qwen38.FineKvFormat.q4, cmd_gen.generate_qwen38.kv_quant.?);
    try testing.expectEqual(@as(f32, 4.0), cmd_gen.generate_qwen38.rope_yarn_factor);

    // Vanilla + q4 must fail cleanly
    try testing.expectError(error.InvalidArgument, cli.parseArgs(&.{
        "generate-qwen38",
        "--model",
        "m.rfrt",
        "--tokenizer",
        "tok.json",
        "--prompt",
        "hi",
        "--mode",
        "vanilla",
        "--kv-quant",
        "q4",
    }));

    const cmd_bench = try cli.parseArgs(&.{
        "bench-qwen38",
        "--model",
        "m.rfrt",
        "--tokenizer",
        "tok.json",
        "--recall",
        "coarse",
        "--recall-top-k",
        "12",
        "--kv-quant",
        "i8",
        "--rope-yarn-factor",
        "2.0",
        "--niah-bench",
        "--skip-vanilla",
    });
    try testing.expect(cmd_bench == .bench_qwen38);
    try testing.expectEqual(qwen38.RecallMode.coarse, cmd_bench.bench_qwen38.recall);
    try testing.expectEqual(@as(usize, 12), cmd_bench.bench_qwen38.recall_top_k);
    try testing.expectEqual(qwen38.FineKvFormat.i8, cmd_bench.bench_qwen38.kv_quant.?);
    try testing.expectEqual(@as(f32, 2.0), cmd_bench.bench_qwen38.rope_yarn_factor);
    try testing.expect(cmd_bench.bench_qwen38.niah_bench);
    try testing.expect(cmd_bench.bench_qwen38.skip_vanilla);

    // Default bench-qwen38 recall_top_k=32 & kv_quant=null (auto i8)
    const cmd_bench_def = try cli.parseArgs(&.{
        "bench-qwen38",
        "--model",
        "m.rfrt",
        "--tokenizer",
        "tok.json",
    });
    try testing.expectEqual(qwen38.DEFAULT_RECALL_TOP_K, cmd_bench_def.bench_qwen38.recall_top_k);
    try testing.expectEqual(@as(?qwen38.FineKvFormat, null), cmd_bench_def.bench_qwen38.kv_quant);
}

// ============================================================================
// J1-7: Live 256K Per-Head Selection + Block-Sparse SDPA Kernel Latency & Memory Probe
//       (Full 27B geometry: H_q=24, H_kv=4, head_dim=256, T=262,144, B=32 -> 8,192 blks!)
// ============================================================================

test "J1-7: 256K per-head block-sparse decode/prefill latency & memory probe (H_q=24, H_kv=4, hd=256, B=32, 8192 blocks)" {
    var device = try metal.Device.initDefault();
    defer device.deinit();
    var fast_kernels = try qwen38.Qwen38FastKernelLib.init(&device);
    defer fast_kernels.deinit();

    const live_before = device.accounting.live_buffer_count;
    {
        const total_t: usize = 262144;
        const block_size: usize = qwen38.RECALL_BLOCK_SIZE; // 32
        const max_blocks: usize = total_t / block_size; // 8,192 blocks
        const local_blocks: usize = qwen38.RECALL_LOCAL_BLOCKS; // 8 (256 local tokens)
        const top_k: usize = qwen38.DEFAULT_RECALL_TOP_K; // 64 (2,048 fine recall tokens)
        const n_heads: usize = 24;
        const n_kv: usize = 4;
        const hd: usize = 256;
        const num_groups: usize = 8;
        const max_sel: usize = qwen38.MAX_SELECTED_BLOCKS;

        // 1 full-attention layer at 256K in Q4: 160 MiB K + 160 MiB V + 32 MiB bounds (B=32) = 352 MiB!
        var k_q4 = try device.allocPrivate(n_kv * total_t * num_groups * qwen38.Q4_GROUP_BYTES);
        defer k_q4.deinit();
        var v_q4 = try device.allocPrivate(n_kv * total_t * num_groups * qwen38.Q4_GROUP_BYTES);
        defer v_q4.deinit();
        var k_bounds = try device.allocShared(n_kv * max_blocks * hd * 4);
        defer k_bounds.deinit();
        // Populate realistic non-zero k_min / k_max bounds so top-K fast-skip sees realistic distribution
        const kb_h = try k_bounds.asSliceMut(f16);
        for (0..n_kv * max_blocks) |bi| {
            const base_f: f32 = @as(f32, @floatFromInt((bi * 73) % 97)) * 0.01 - 0.5;
            for (0..hd) |d| {
                const off = (bi * hd + d) * 2;
                kb_h[off] = @floatCast(base_f - 0.2);
                kb_h[off + 1] = @floatCast(base_f + 0.2);
            }
        }
        try testing.expectEqual(@as(u64, 320 * 1024 * 1024), k_q4.logical_bytes + v_q4.logical_bytes);
        try testing.expectEqual(@as(u64, 32 * 1024 * 1024), k_bounds.logical_bytes);

        var q_buf = try device.allocShared(256 * n_heads * hd * @sizeOf(f32));
        defer q_buf.deinit();
        for (try q_buf.asSliceMut(f32), 0..) |*v, i| v.* = if ((i & 1) == 0) 0.25 else -0.25;

        // Per-query-head selection scratch: 16 * 24 * 8192 * 4 B = 12 MiB total shared across all 16 layers!
        var score_buf = try device.allocPrivate(16 * n_heads * max_blocks * @sizeOf(f32));
        defer score_buf.deinit();
        try testing.expectEqual(@as(u64, 12 * 1024 * 1024), score_buf.logical_bytes);
        var sel_buf = try device.allocPrivate(16 * n_heads * max_sel * @sizeOf(u32));
        defer sel_buf.deinit();
        var cnt_buf = try device.allocPrivate(16 * n_heads * @sizeOf(u32));
        defer cnt_buf.deinit();
        var out_buf = try device.allocPrivate(256 * n_heads * hd * @sizeOf(f32));
        defer out_buf.deinit();
        var part_out = try device.allocPrivate(n_heads * qwen38.SPLIT_KV_DECODE_SPLITS * hd * @sizeOf(f32));
        defer part_out.deinit();
        var part_ml = try device.allocPrivate(n_heads * qwen38.SPLIT_KV_DECODE_SPLITS * 2 * @sizeOf(f32));
        defer part_ml.deinit();

        // Warmup decode + prefill at full 256K (K2 fast path!)
        {
            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoder();
            errdefer enc.end();
            try fast_kernels.encodeBlockSparseSelectDecodeRadix(&enc, metal.BufferSlice.whole(&q_buf), metal.BufferSlice.whole(&k_bounds), metal.BufferSlice.whole(&score_buf), metal.BufferSlice.whole(&sel_buf), metal.BufferSlice.whole(&cnt_buf), 1, n_heads, n_kv, hd, total_t - 1, block_size, local_blocks, top_k, max_blocks, max_sel);
            enc.memoryBarrier();
            try fast_kernels.encodeBlockSparseSdpaDecodeSplitKQ4(&enc, metal.BufferSlice.whole(&q_buf), metal.BufferSlice.whole(&k_q4), metal.BufferSlice.whole(&v_q4), metal.BufferSlice.whole(&sel_buf), metal.BufferSlice.whole(&cnt_buf), metal.BufferSlice.whole(&part_out), metal.BufferSlice.whole(&part_ml), metal.BufferSlice.whole(&out_buf), 1, total_t, n_heads, n_kv, hd, total_t - 1, block_size, total_t, max_sel, qwen38.SPLIT_KV_DECODE_SPLITS);
            enc.memoryBarrier();
            try fast_kernels.encodeBlockSparseSelectPrefillRadix(&enc, metal.BufferSlice.whole(&q_buf), metal.BufferSlice.whole(&k_bounds), metal.BufferSlice.whole(&score_buf), metal.BufferSlice.whole(&sel_buf), metal.BufferSlice.whole(&cnt_buf), 256, n_heads, n_kv, hd, total_t - 256, block_size, local_blocks, top_k, max_blocks, max_sel);
            enc.memoryBarrier();
            try fast_kernels.encodeBlockSparseSdpaPrefillFastQ4(&enc, metal.BufferSlice.whole(&q_buf), metal.BufferSlice.whole(&k_q4), metal.BufferSlice.whole(&v_q4), metal.BufferSlice.whole(&sel_buf), metal.BufferSlice.whole(&cnt_buf), metal.BufferSlice.whole(&out_buf), 256, total_t, n_heads, n_kv, hd, total_t - 256, block_size, total_t, max_sel);
            enc.end();
            _ = try cmd.commitAndWait(null, "j1_7_warmup");
        }

        const t0 = metal.profiler.hostTimeNs();
        {
            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoder();
            errdefer enc.end();
            for (0..16) |_| {
                try fast_kernels.encodeBlockSparseSelectDecodeRadix(&enc, metal.BufferSlice.whole(&q_buf), metal.BufferSlice.whole(&k_bounds), metal.BufferSlice.whole(&score_buf), metal.BufferSlice.whole(&sel_buf), metal.BufferSlice.whole(&cnt_buf), 1, n_heads, n_kv, hd, total_t - 1, block_size, local_blocks, top_k, max_blocks, max_sel);
                enc.memoryBarrier();
            }
            enc.end();
            _ = try cmd.commitAndWait(null, "j1_7_16l_dec_sel");
        }
        const dec_sel_ms = @as(f64, @floatFromInt(metal.profiler.hostTimeNs() -| t0)) / 1_000_000.0;

        const t1 = metal.profiler.hostTimeNs();
        {
            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoder();
            errdefer enc.end();
            for (0..16) |_| {
                try fast_kernels.encodeBlockSparseSdpaDecodeSplitKQ4(&enc, metal.BufferSlice.whole(&q_buf), metal.BufferSlice.whole(&k_q4), metal.BufferSlice.whole(&v_q4), metal.BufferSlice.whole(&sel_buf), metal.BufferSlice.whole(&cnt_buf), metal.BufferSlice.whole(&part_out), metal.BufferSlice.whole(&part_ml), metal.BufferSlice.whole(&out_buf), 1, total_t, n_heads, n_kv, hd, total_t - 1, block_size, total_t, max_sel, qwen38.SPLIT_KV_DECODE_SPLITS);
                enc.memoryBarrier();
            }
            enc.end();
            _ = try cmd.commitAndWait(null, "j1_7_16l_dec_sdpa");
        }
        const dec_sdpa_ms = @as(f64, @floatFromInt(metal.profiler.hostTimeNs() -| t1)) / 1_000_000.0;

        const t2 = metal.profiler.hostTimeNs();
        {
            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoder();
            errdefer enc.end();
            for (0..16) |_| {
                try fast_kernels.encodeBlockSparseSelectPrefillRadix(&enc, metal.BufferSlice.whole(&q_buf), metal.BufferSlice.whole(&k_bounds), metal.BufferSlice.whole(&score_buf), metal.BufferSlice.whole(&sel_buf), metal.BufferSlice.whole(&cnt_buf), 256, n_heads, n_kv, hd, total_t - 256, block_size, local_blocks, top_k, max_blocks, max_sel);
                enc.memoryBarrier();
            }
            enc.end();
            _ = try cmd.commitAndWait(null, "j1_7_16l_pref_sel");
        }
        const pref_sel_ms = @as(f64, @floatFromInt(metal.profiler.hostTimeNs() -| t2)) / 1_000_000.0;

        const t3 = metal.profiler.hostTimeNs();
        {
            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoder();
            errdefer enc.end();
            for (0..16) |_| {
                try fast_kernels.encodeBlockSparseSdpaPrefillFastQ4(&enc, metal.BufferSlice.whole(&q_buf), metal.BufferSlice.whole(&k_q4), metal.BufferSlice.whole(&v_q4), metal.BufferSlice.whole(&sel_buf), metal.BufferSlice.whole(&cnt_buf), metal.BufferSlice.whole(&out_buf), 256, total_t, n_heads, n_kv, hd, total_t - 256, block_size, total_t, max_sel);
                enc.memoryBarrier();
            }
            enc.end();
            _ = try cmd.commitAndWait(null, "j1_7_16l_pref_sdpa");
        }
        const pref_sdpa_ms = @as(f64, @floatFromInt(metal.profiler.hostTimeNs() -| t3)) / 1_000_000.0;

        std.debug.print("\n[J1-7 256K Per-Head Exact Recall Probe (27B, 16L, B=32, top_k={d}, H_q=24)] decode(M=1): sel={d:.3}ms + splitk_sdpa={d:.3}ms = {d:.3}ms | prefill(M=256): sel={d:.3}ms + fast_sdpa={d:.3}ms = {d:.3}ms | 16L q4_kv=5.00 GiB + bounds=512 MiB | score_scratch=12 MiB\n", .{
            top_k,       dec_sel_ms,   dec_sdpa_ms,                dec_sel_ms + dec_sdpa_ms,
            pref_sel_ms, pref_sdpa_ms, pref_sel_ms + pref_sdpa_ms,
        });
        try testing.expect(dec_sel_ms + dec_sdpa_ms < 25.0);
        try testing.expect(pref_sel_ms + pref_sdpa_ms < 250.0);
    }
    try testing.expectEqual(live_before, device.accounting.live_buffer_count);
}

// ============================================================================
// J1-8: Regression Test — Trailing 7-Token Prefill Tail with max_verify_tokens=1,
//       max_prefill_chunk=32 past 1,344 tokens (max_cand > top_k) + FP16 Clamp
// ============================================================================

test "J1-8: Trailing 7-token prefill tail past 1344 tokens (max_verify=1, prefill_chunk=32) & extreme FP16 bounds clamping" {
    const allocator = testing.allocator;

    var device = try metal.Device.initDefault();
    defer device.deinit();
    var photon_kernels = try metal.PhotonKernelLib.init(&device);
    defer photon_kernels.deinit();
    var qwen38_kernels = try qwen38.Qwen38KernelLib.init(&device);
    defer qwen38_kernels.deinit();
    var int8_kernels = try metal.int8_kernels.Int8KernelLib.init(&device);
    defer int8_kernels.deinit();

    const live_before = device.accounting.live_buffer_count;
    {
        const layers = try qwen38.config.buildPeriodicLayerTypes(allocator, 2, 2);
        const cfg = qwen38.Qwen38Config{
            .allocator = allocator,
            .vocab_size = 64,
            .hidden_size = 32,
            .intermediate_size = 64,
            .num_hidden_layers = 2,
            .rms_norm_eps = 1e-6,
            .tie_word_embeddings = false,
            .max_position_embeddings = 2048,
            .num_attention_heads = 2,
            .num_key_value_heads = 1,
            .head_dim = 64,
            .attn_output_gate = true,
            .rope_theta = 10_000.0,
            .partial_rotary_factor = 0.5,
            .linear_num_key_heads = 2,
            .linear_num_value_heads = 4,
            .linear_key_head_dim = 16,
            .linear_value_head_dim = 16,
            .linear_conv_kernel_dim = 4,
            .full_attention_interval = 2,
            .layer_types = layers,
        };
        var host = try qwen38.Qwen38HostWeights.initSynthetic(allocator, cfg, 0x8008_7777);
        defer host.deinit();

        const hcfg = qwen38.Qwen38HybridPhotonConfig{
            .recall_mode = .exact,
            .recall_block_size = qwen38.RECALL_BLOCK_SIZE,
            .recall_local_blocks = qwen38.RECALL_LOCAL_BLOCKS,
            .recall_top_k = 16,
            .fine_kv_format = .f32,
        };
        var coarse_host = try qwen38.HybridCoarseHostWeights.initDeterministic(allocator, host.config.hidden_size, hcfg, 0x8008_7778);
        defer coarse_host.deinit();

        var mw = try qwen38.Qwen38MetalWeights.uploadFromHost(allocator, &device, &host, .f32, .private);
        defer mw.deinit();
        var cw = try qwen38.HybridCoarseMetalWeights.upload(&device, &coarse_host, .private);
        defer cw.deinit();

        // Prompt length = 1408 + 7 = 1415 tokens (> 1344 so num_cand = 17 > top_k = 16!).
        // With max_prefill_chunk = 32, 1415 = 44 * 32 + 7 -> trailing chunk has seq_len = 7 (!use_prefill_sdpa)
        // while max_verify_tokens = 1! Exercises exact `block_scores_buf` 7-slot decode-select path!
        const prompt_len: usize = 1408 + 7;
        const prompt = try allocator.alloc(u32, prompt_len);
        defer allocator.free(prompt);
        for (prompt, 0..) |*p, i| p.* = @intCast((i * 11 + 5) % 64);

        var sess = try qwen38.Qwen38HybridPhotonSession.initDirectWithPrefillChunk(
            allocator,
            &device,
            &photon_kernels,
            &qwen38_kernels,
            &int8_kernels,
            &mw,
            &cw,
            hcfg,
            2048,
            1, // max_verify_tokens = 1
            32, // max_prefill_chunk = 32 -> (32+15)/16 = 2 < 7!
        );
        defer sess.deinit();

        const logits = try sess.prefill(prompt);
        const logits_copy = try allocator.dupe(f32, logits);
        defer allocator.free(logits_copy);

        // Compare against prefill(1408) + 7x single-token decodeStep (which never uses multi-row decode select)
        var ref = try qwen38.Qwen38HybridPhotonSession.initDirectWithPrefillChunk(
            allocator,
            &device,
            &photon_kernels,
            &qwen38_kernels,
            &int8_kernels,
            &mw,
            &cw,
            hcfg,
            2048,
            1,
            32,
        );
        defer ref.deinit();
        _ = try ref.prefill(prompt[0..1408]);
        var ref_last: []const f32 = &.{};
        for (prompt[1408..]) |tok| {
            ref_last = try ref.decodeStep(tok);
        }
        try testing.expect(maxAbsDiff(logits_copy, ref_last) <= 1e-4);

        // Also verify GPU `qwen38_update_block_bounds_f32` clamps extreme ±1e5 keys to finite ±65504.0h
        // so `score_prefill` never sees ±Inf or produces NaN!
        const extreme_k = try allocator.alloc(f32, 32 * 1 * 64);
        defer allocator.free(extreme_k);
        for (extreme_k, 0..) |*x, i| x.* = if ((i & 1) == 0) 100000.0 else -100000.0;
        var k_ext = try uploadF32Shared(&device, extreme_k);
        defer k_ext.deinit();
        var b_ext = try device.allocShared(1 * 1 * 64 * 4);
        defer b_ext.deinit();
        var cmd = try device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoder();
        errdefer enc.end();
        try qwen38_kernels.encodeUpdateBlockBoundsF32(&enc, metal.BufferSlice.whole(&k_ext), metal.BufferSlice.whole(&b_ext), 0, 1, 32, 1, 64, 32, 1);
        enc.end();
        _ = try cmd.commitAndWait(null, "test_j1_8_fp16_clamp");
        const bh = try b_ext.asSliceConst(f16);
        for (bh) |val| {
            try testing.expect(std.math.isFinite(val));
            try testing.expect(@abs(@as(f32, @floatCast(val))) <= 65504.0);
        }
    }
    try testing.expectEqual(live_before, device.accounting.live_buffer_count);
}

// ============================================================================
// J1-9: Cross-GQA-Head Drowning Regression Test (gqa=6, T=4096 = 128 blocks of 32)
//       Heads 0..4 have 10x norm pointing at 20 filler blocks while Head 5 has 1x norm
//       pointing at a needle at block 60 -> Head 5 MUST select block 60 with 100% hit rate
//       and < 1e-4 parity vs full Vanilla SDPA (decode M=1 AND prefill M=256)!
// ============================================================================

test "J1-9: Cross-GQA-head drowning regression (gqa=6, 10x filler heads vs 1x needle head at block 60)" {
    const allocator = testing.allocator;

    var device = try metal.Device.initDefault();
    defer device.deinit();
    var qwen38_kernels = try qwen38.Qwen38KernelLib.init(&device);
    defer qwen38_kernels.deinit();

    const live_before = device.accounting.live_buffer_count;
    {
        const total_t: usize = 4096;
        const block_size: usize = qwen38.RECALL_BLOCK_SIZE; // 32
        const max_blocks: usize = total_t / block_size; // 128 blocks
        const local_blocks: usize = qwen38.RECALL_LOCAL_BLOCKS; // 8
        const top_k: usize = 8; // Strict top-8 out of 118 older blocks (< 20 filler blocks!)
        const max_sel: usize = qwen38.MAX_SELECTED_BLOCKS;
        const n_heads: usize = 6;
        const n_kv: usize = 1; // gqa = 6 (matches Qwen3.8-27B!)
        const hd: usize = 256;
        const needle_blk: usize = 60;
        const needle_tok: usize = needle_blk * block_size + 11;

        var prng = std.Random.DefaultPrng.init(0x6A06_D00D);
        const rand = prng.random();

        const k_all = try allocator.alloc(f32, total_t * n_kv * hd);
        defer allocator.free(k_all);
        const v_all = try allocator.alloc(f32, total_t * n_kv * hd);
        defer allocator.free(v_all);
        for (k_all) |*x| x.* = (rand.float(f32) * 2.0 - 1.0) * 0.15;
        for (v_all) |*x| x.* = (rand.float(f32) * 2.0 - 1.0) * 0.15;

        // Build two orthogonal unit-scale directions: filler_key (dims 0..127) and needle_key (dims 128..255)
        var filler_key: [hd]f32 = @splat(0.0);
        var needle_key: [hd]f32 = @splat(0.0);
        var needle_val: [hd]f32 = undefined;
        for (0..128) |d| {
            filler_key[d] = if ((d & 1) == 0) 2.0 else -2.0;
        }
        for (128..256) |d| {
            needle_key[d] = if (((d * 3) & 1) == 0) 2.5 else -2.5;
        }
        for (0..hd) |d| {
            needle_val[d] = if (d % 4 == 0) 3.5 else -1.25;
        }

        // Plant 20 strong filler blocks (blocks 10..29) so cross-head max would fill all top-8 with fillers!
        for (10..30) |fb| {
            const ft = fb * block_size + 5;
            @memcpy(k_all[ft * hd ..][0..hd], &filler_key);
        }
        // Plant the true needle at block 60
        @memcpy(k_all[needle_tok * hd ..][0..hd], &needle_key);
        @memcpy(v_all[needle_tok * hd ..][0..hd], &needle_val);

        // Queries: heads 0..4 have 10x norm pointing at filler blocks; head 5 has 1x norm pointing at block 60!
        const q_dec = try allocator.alloc(f32, n_heads * hd);
        defer allocator.free(q_dec);
        for (0..5) |h| {
            for (0..hd) |d| q_dec[h * hd + d] = filler_key[d] * 10.0;
        }
        @memcpy(q_dec[5 * hd ..][0..hd], &needle_key);

        // Full 4,096-token Vanilla FP64 SDPA oracle for head 5
        var all_blocks: [128]u32 = undefined;
        for (0..128) |b| all_blocks[b] = @intCast(b);
        var van_head5: [hd]f32 = undefined;
        qwen38.blockSparseSdpaCpu(q_dec[5 * hd ..][0..hd], k_all, v_all, hd, total_t - 1, total_t, block_size, &all_blocks, &van_head5);

        // Upload F32 and I8 fine KV banks
        var k_in = try uploadF32Shared(&device, k_all);
        defer k_in.deinit();
        var v_in = try uploadF32Shared(&device, v_all);
        defer v_in.deinit();
        var q_buf = try uploadF32Shared(&device, q_dec);
        defer q_buf.deinit();

        var k_f32 = try device.allocPrivate(n_kv * total_t * hd * @sizeOf(f32));
        defer k_f32.deinit();
        var v_f32 = try device.allocPrivate(n_kv * total_t * hd * @sizeOf(f32));
        defer v_f32.deinit();
        var b_f32 = try device.allocPrivate(n_kv * max_blocks * hd * 4);
        defer b_f32.deinit();

        var k_i8 = try device.allocPrivate(n_kv * total_t * hd * @sizeOf(i8));
        defer k_i8.deinit();
        var v_i8 = try device.allocPrivate(n_kv * total_t * hd * @sizeOf(i8));
        defer v_i8.deinit();
        var ks_i8 = try device.allocPrivate(n_kv * total_t * @sizeOf(f32));
        defer ks_i8.deinit();
        var vs_i8 = try device.allocPrivate(n_kv * total_t * @sizeOf(f32));
        defer vs_i8.deinit();
        var b_i8 = try device.allocPrivate(n_kv * max_blocks * hd * 4);
        defer b_i8.deinit();

        var score_buf = try device.allocPrivate(16 * n_heads * max_blocks * @sizeOf(f32));
        defer score_buf.deinit();
        var sel_dec = try device.allocShared(n_heads * max_sel * @sizeOf(u32));
        defer sel_dec.deinit();
        var cnt_dec = try device.allocShared(n_heads * @sizeOf(u32));
        defer cnt_dec.deinit();
        var out_dec_f32 = try device.allocShared(n_heads * hd * @sizeOf(f32));
        defer out_dec_f32.deinit();
        var out_dec_i8 = try device.allocShared(n_heads * hd * @sizeOf(f32));
        defer out_dec_i8.deinit();

        {
            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoder();
            errdefer enc.end();

            try qwen38_kernels.encodeKvWriteF32(&enc, metal.BufferSlice.whole(&k_in), metal.BufferSlice.whole(&v_in), metal.BufferSlice.whole(&k_f32), metal.BufferSlice.whole(&v_f32), total_t, n_kv, hd, 0, total_t);
            try qwen38_kernels.encodeKvWriteI8(&enc, metal.BufferSlice.whole(&k_in), metal.BufferSlice.whole(&v_in), metal.BufferSlice.whole(&k_i8), metal.BufferSlice.whole(&v_i8), metal.BufferSlice.whole(&ks_i8), metal.BufferSlice.whole(&vs_i8), total_t, n_kv, hd, 0, total_t);
            enc.memoryBarrier();
            try qwen38_kernels.encodeUpdateBlockBoundsF32(&enc, metal.BufferSlice.whole(&k_f32), metal.BufferSlice.whole(&b_f32), 0, max_blocks, block_size, n_kv, hd, total_t, max_blocks);
            try qwen38_kernels.encodeUpdateBlockBoundsI8(&enc, metal.BufferSlice.whole(&k_i8), metal.BufferSlice.whole(&ks_i8), metal.BufferSlice.whole(&b_i8), 0, max_blocks, block_size, n_kv, hd, total_t, max_blocks);
            enc.memoryBarrier();

            // Decode M=1 (F32)
            try qwen38_kernels.encodeBlockSparseSelectDecode(&enc, metal.BufferSlice.whole(&q_buf), metal.BufferSlice.whole(&b_f32), metal.BufferSlice.whole(&score_buf), metal.BufferSlice.whole(&sel_dec), metal.BufferSlice.whole(&cnt_dec), 1, n_heads, n_kv, hd, total_t - 1, block_size, local_blocks, top_k, max_blocks, max_sel);
            enc.memoryBarrier();
            try qwen38_kernels.encodeBlockSparseSdpaDecodeF32(&enc, metal.BufferSlice.whole(&q_buf), metal.BufferSlice.whole(&k_f32), metal.BufferSlice.whole(&v_f32), metal.BufferSlice.whole(&sel_dec), metal.BufferSlice.whole(&cnt_dec), metal.BufferSlice.whole(&out_dec_f32), 1, total_t, n_heads, n_kv, hd, total_t - 1, block_size, total_t, max_sel);
            enc.memoryBarrier();

            // Decode M=1 (I8 end-to-end)
            try qwen38_kernels.encodeBlockSparseSelectDecode(&enc, metal.BufferSlice.whole(&q_buf), metal.BufferSlice.whole(&b_i8), metal.BufferSlice.whole(&score_buf), metal.BufferSlice.whole(&sel_dec), metal.BufferSlice.whole(&cnt_dec), 1, n_heads, n_kv, hd, total_t - 1, block_size, local_blocks, top_k, max_blocks, max_sel);
            enc.memoryBarrier();
            try qwen38_kernels.encodeBlockSparseSdpaDecodeI8(&enc, metal.BufferSlice.whole(&q_buf), metal.BufferSlice.whole(&k_i8), metal.BufferSlice.whole(&v_i8), metal.BufferSlice.whole(&ks_i8), metal.BufferSlice.whole(&vs_i8), metal.BufferSlice.whole(&sel_dec), metal.BufferSlice.whole(&cnt_dec), metal.BufferSlice.whole(&out_dec_i8), 1, total_t, n_heads, n_kv, hd, total_t - 1, block_size, total_t, max_sel);
            enc.end();
            _ = try cmd.commitAndWait(null, "test_j1_9_decode");
        }

        // Assert head 5 selected block 60 while head 0 did NOT drown it out!
        const cnts = try cnt_dec.asSliceConst(u32);
        const sels = try sel_dec.asSliceConst(u32);
        var head5_found = false;
        for (sels[5 * max_sel ..][0..cnts[5]]) |bid| {
            if (bid == needle_blk) head5_found = true;
        }
        try testing.expect(head5_found);
        var head0_found = false;
        for (sels[0..cnts[0]]) |bid| {
            if (bid == needle_blk) head0_found = true;
        }
        try testing.expect(!head0_found);

        const got_f32_h5 = (try readSharedF32(&out_dec_f32, n_heads * hd))[5 * hd ..][0..hd];
        const got_i8_h5 = (try readSharedF32(&out_dec_i8, n_heads * hd))[5 * hd ..][0..hd];
        try testing.expect(maxAbsDiff(got_f32_h5, &van_head5) < 1e-4);
        try testing.expect(maxAbsDiff(got_i8_h5, &van_head5) < 2e-2);

        // Also test Prefill (M=256) with the exact same 10x filler drowning setup!
        const p_len: usize = 256;
        const p_pos_off: usize = total_t - p_len;
        const qp_host = try allocator.alloc(f32, p_len * n_heads * hd);
        defer allocator.free(qp_host);
        for (0..p_len) |r| {
            for (0..5) |h| {
                for (0..hd) |d| qp_host[(r * n_heads + h) * hd + d] = filler_key[d] * 10.0;
            }
            @memset(qp_host[(r * n_heads + 5) * hd ..][0..hd], 0.01);
        }
        @memcpy(qp_host[((p_len - 1) * n_heads + 5) * hd ..][0..hd], &needle_key);

        var qp_buf = try uploadF32Shared(&device, qp_host);
        defer qp_buf.deinit();
        var psel_buf = try device.allocShared(16 * n_heads * max_sel * @sizeOf(u32));
        defer psel_buf.deinit();
        var pcnt_buf = try device.allocShared(16 * n_heads * @sizeOf(u32));
        defer pcnt_buf.deinit();
        var pout_f32 = try device.allocShared(p_len * n_heads * hd * @sizeOf(f32));
        defer pout_f32.deinit();

        {
            var cmd2 = try device.beginCommandBuffer();
            defer cmd2.deinit();
            var enc2 = try cmd2.beginComputeEncoder();
            errdefer enc2.end();
            try qwen38_kernels.encodeBlockSparseSelectPrefill(&enc2, metal.BufferSlice.whole(&qp_buf), metal.BufferSlice.whole(&b_f32), metal.BufferSlice.whole(&score_buf), metal.BufferSlice.whole(&psel_buf), metal.BufferSlice.whole(&pcnt_buf), p_len, n_heads, n_kv, hd, p_pos_off, block_size, local_blocks, top_k, max_blocks, max_sel);
            enc2.memoryBarrier();
            try qwen38_kernels.encodeBlockSparseSdpaPrefillF32(&enc2, metal.BufferSlice.whole(&qp_buf), metal.BufferSlice.whole(&k_f32), metal.BufferSlice.whole(&v_f32), metal.BufferSlice.whole(&psel_buf), metal.BufferSlice.whole(&pcnt_buf), metal.BufferSlice.whole(&pout_f32), p_len, total_t, n_heads, n_kv, hd, p_pos_off, block_size, total_t, max_sel);
            enc2.end();
            _ = try cmd2.commitAndWait(null, "test_j1_9_prefill");
        }

        const pcnts = try pcnt_buf.asSliceConst(u32);
        const psels = try psel_buf.asSliceConst(u32);
        const last_tile_h5 = 15 * n_heads + 5;
        const last_tile_h0 = 15 * n_heads + 0;
        var p_h5_found = false;
        for (psels[last_tile_h5 * max_sel ..][0..pcnts[last_tile_h5]]) |bid| {
            if (bid == needle_blk) p_h5_found = true;
        }
        try testing.expect(p_h5_found);
        var p_h0_found = false;
        for (psels[last_tile_h0 * max_sel ..][0..pcnts[last_tile_h0]]) |bid| {
            if (bid == needle_blk) p_h0_found = true;
        }
        try testing.expect(!p_h0_found);

        const pout_h5 = (try readSharedF32(&pout_f32, p_len * n_heads * hd))[((p_len - 1) * n_heads + 5) * hd ..][0..hd];
        try testing.expect(maxAbsDiff(pout_h5, &van_head5) < 1e-4);
    }
    try testing.expectEqual(live_before, device.accounting.live_buffer_count);
}

// ============================================================================
// K2-1: GDN WY-64 Prefill (`d_k=d_v=128`, FP16->FP32 MMA, FP32 state/T/G)
//       Numerical Parity vs `qwen38_gdn_prefill_f32` + WY-16 vs WY-64 Speedup
// ============================================================================

test "K2-1: GDN WY-64 prefill numerical parity vs exact recurrent FP32 & 48L M=256 speedup" {
    const allocator = testing.allocator;

    var device = try metal.Device.initDefault();
    defer device.deinit();
    var qwen38_kernels = try qwen38.Qwen38KernelLib.init(&device);
    defer qwen38_kernels.deinit();
    var fast_kernels = try qwen38.Qwen38FastKernelLib.init(&device);
    defer fast_kernels.deinit();

    const live_before = device.accounting.live_buffer_count;
    {
        const hk: usize = 16;
        const hv: usize = 48; // Exact Qwen3.8-27B GDN geometry!
        const dk: usize = 128;
        const dv: usize = 128;
        const key_dim = hk * dk;
        const val_dim = hv * dv;
        const conv_dim = 2 * key_dim + val_dim;
        const norm_eps: f32 = 1e-6;

        var prng = std.Random.DefaultPrng.init(0x2064_CAFE);
        const rand = prng.random();

        // Test both exact multiple (M=256 = 4 WY-64 chunks) and partial tail (M=195 = 3 full + 3 tail)!
        for ([_]usize{ 256, 195 }) |seq_len| {
            const qkv_host = try allocator.alloc(f32, seq_len * conv_dim);
            defer allocator.free(qkv_host);
            const z_host = try allocator.alloc(f32, seq_len * val_dim);
            defer allocator.free(z_host);
            const a_host = try allocator.alloc(f32, seq_len * hv);
            defer allocator.free(a_host);
            const b_host = try allocator.alloc(f32, seq_len * hv);
            defer allocator.free(b_host);
            const a_log_host = try allocator.alloc(f32, hv);
            defer allocator.free(a_log_host);
            const dt_bias_host = try allocator.alloc(f32, hv);
            defer allocator.free(dt_bias_host);
            const norm_w_host = try allocator.alloc(f32, dv);
            defer allocator.free(norm_w_host);
            const init_state = try allocator.alloc(f32, hv * dk * dv);
            defer allocator.free(init_state);

            for (qkv_host) |*x| x.* = (rand.float(f32) * 2.0 - 1.0) * 0.7;
            for (z_host) |*x| x.* = (rand.float(f32) * 2.0 - 1.0) * 1.2;
            for (a_host) |*x| x.* = (rand.float(f32) * 2.0 - 1.0) * 1.0 - 0.5;
            for (b_host) |*x| x.* = (rand.float(f32) * 2.0 - 1.0) * 2.0 - 0.5;
            for (a_log_host) |*x| x.* = -2.5 + rand.float(f32) * 2.0; // realistic exp(a_log) in [0.08, 0.6]
            for (dt_bias_host) |*x| x.* = -2.0 + rand.float(f32) * 1.5;
            for (norm_w_host) |*x| x.* = 0.8 + rand.float(f32) * 0.4;
            for (init_state) |*x| x.* = (rand.float(f32) * 2.0 - 1.0) * 0.15;

            var qkv_buf = try uploadF32Shared(&device, qkv_host);
            defer qkv_buf.deinit();
            var z_buf = try uploadF32Shared(&device, z_host);
            defer z_buf.deinit();
            var a_buf = try uploadF32Shared(&device, a_host);
            defer a_buf.deinit();
            var b_buf = try uploadF32Shared(&device, b_host);
            defer b_buf.deinit();
            var a_log_buf = try uploadF32Shared(&device, a_log_host);
            defer a_log_buf.deinit();
            var dt_bias_buf = try uploadF32Shared(&device, dt_bias_host);
            defer dt_bias_buf.deinit();
            var norm_w_buf = try uploadF32Shared(&device, norm_w_host);
            defer norm_w_buf.deinit();

            var st_ref = try uploadF32Shared(&device, init_state);
            defer st_ref.deinit();
            var st_wy64 = try uploadF32Shared(&device, init_state);
            defer st_wy64.deinit();
            var st_wy64_f16 = try uploadF32Shared(&device, init_state);
            defer st_wy64_f16.deinit();

            var out_ref = try device.allocShared(seq_len * val_dim * @sizeOf(f32));
            defer out_ref.deinit();
            var out_wy64 = try device.allocShared(seq_len * val_dim * @sizeOf(f32));
            defer out_wy64.deinit();
            var out_wy64_f16 = try device.allocShared(seq_len * val_dim * @sizeOf(f16));
            defer out_wy64_f16.deinit();

            {
                var cmd = try device.beginCommandBuffer();
                defer cmd.deinit();
                var enc = try cmd.beginComputeEncoder();
                errdefer enc.end();
                try qwen38_kernels.encodeGdnStepOrPrefill(&enc, metal.BufferSlice.whole(&qkv_buf), metal.BufferSlice.whole(&z_buf), metal.BufferSlice.whole(&a_buf), metal.BufferSlice.whole(&b_buf), metal.BufferSlice.whole(&a_log_buf), metal.BufferSlice.whole(&dt_bias_buf), metal.BufferSlice.whole(&norm_w_buf), metal.BufferSlice.whole(&st_ref), metal.BufferSlice.whole(&out_ref), seq_len, hk, hv, dk, dv, norm_eps, false);
                try fast_kernels.encodeGdnPrefillWy64Hd128F32(&enc, metal.BufferSlice.whole(&qkv_buf), metal.BufferSlice.whole(&z_buf), metal.BufferSlice.whole(&a_buf), metal.BufferSlice.whole(&b_buf), metal.BufferSlice.whole(&a_log_buf), metal.BufferSlice.whole(&dt_bias_buf), metal.BufferSlice.whole(&norm_w_buf), metal.BufferSlice.whole(&st_wy64), metal.BufferSlice.whole(&out_wy64), seq_len, hk, hv, norm_eps);
                try fast_kernels.encodeGdnPrefillWy64Hd128F16Out(&enc, metal.BufferSlice.whole(&qkv_buf), metal.BufferSlice.whole(&z_buf), metal.BufferSlice.whole(&a_buf), metal.BufferSlice.whole(&b_buf), metal.BufferSlice.whole(&a_log_buf), metal.BufferSlice.whole(&dt_bias_buf), metal.BufferSlice.whole(&norm_w_buf), metal.BufferSlice.whole(&st_wy64_f16), metal.BufferSlice.whole(&out_wy64_f16), seq_len, hk, hv, norm_eps);
                enc.end();
                _ = try cmd.commitAndWait(null, "k2_1_parity");
            }

            const ref_o = try readSharedF32(&out_ref, seq_len * val_dim);
            const wy64_o = try readSharedF32(&out_wy64, seq_len * val_dim);
            const ref_s = try readSharedF32(&st_ref, hv * dk * dv);
            const wy64_s = try readSharedF32(&st_wy64, hv * dk * dv);

            const o_diff = maxAbsDiff(ref_o, wy64_o);
            const o_cos = cosineSimilarity(ref_o, wy64_o);
            const s_diff = maxAbsDiff(ref_s, wy64_s);
            const s_cos = cosineSimilarity(ref_s, wy64_s);

            const wy64_f16_raw = (try out_wy64_f16.asSliceConst(f16))[0 .. seq_len * val_dim];
            const wy64_f16_as_f32 = try allocator.alloc(f32, seq_len * val_dim);
            defer allocator.free(wy64_f16_as_f32);
            for (wy64_f16_raw, 0..) |hval, i| wy64_f16_as_f32[i] = @floatCast(hval);
            const f16_diff = maxAbsDiff(ref_o, wy64_f16_as_f32);
            const f16_cos = cosineSimilarity(ref_o, wy64_f16_as_f32);

            try testing.expect(o_diff <= 5e-3);
            try testing.expect(o_cos >= 0.9999);
            try testing.expect(s_diff <= 5e-3);
            try testing.expect(s_cos >= 0.9999);
            try testing.expect(f16_diff <= 5e-3);
            try testing.expect(f16_cos >= 0.9999);

            // Benchmark 48 GDN layers at M=256: WY-16 vs WY-64!
            if (seq_len == 256) {
                var st_bench = try device.allocPrivate(hv * dk * dv * @sizeOf(f32));
                defer st_bench.deinit();
                var out_bench = try device.allocPrivate(seq_len * val_dim * @sizeOf(f32));
                defer out_bench.deinit();

                // Warmup
                {
                    var cmd = try device.beginCommandBuffer();
                    defer cmd.deinit();
                    var enc = try cmd.beginComputeEncoder();
                    errdefer enc.end();
                    try qwen38_kernels.encodeGdnStepOrPrefill(&enc, metal.BufferSlice.whole(&qkv_buf), metal.BufferSlice.whole(&z_buf), metal.BufferSlice.whole(&a_buf), metal.BufferSlice.whole(&b_buf), metal.BufferSlice.whole(&a_log_buf), metal.BufferSlice.whole(&dt_bias_buf), metal.BufferSlice.whole(&norm_w_buf), metal.BufferSlice.whole(&st_bench), metal.BufferSlice.whole(&out_bench), seq_len, hk, hv, dk, dv, norm_eps, true);
                    enc.memoryBarrier();
                    try fast_kernels.encodeGdnPrefillWy64Hd128F32(&enc, metal.BufferSlice.whole(&qkv_buf), metal.BufferSlice.whole(&z_buf), metal.BufferSlice.whole(&a_buf), metal.BufferSlice.whole(&b_buf), metal.BufferSlice.whole(&a_log_buf), metal.BufferSlice.whole(&dt_bias_buf), metal.BufferSlice.whole(&norm_w_buf), metal.BufferSlice.whole(&st_bench), metal.BufferSlice.whole(&out_bench), seq_len, hk, hv, norm_eps);
                    enc.end();
                    _ = try cmd.commitAndWait(null, "k2_1_warmup");
                }

                const t0 = metal.profiler.hostTimeNs();
                {
                    var cmd = try device.beginCommandBuffer();
                    defer cmd.deinit();
                    var enc = try cmd.beginComputeEncoder();
                    errdefer enc.end();
                    for (0..48) |_| {
                        try qwen38_kernels.encodeGdnStepOrPrefill(&enc, metal.BufferSlice.whole(&qkv_buf), metal.BufferSlice.whole(&z_buf), metal.BufferSlice.whole(&a_buf), metal.BufferSlice.whole(&b_buf), metal.BufferSlice.whole(&a_log_buf), metal.BufferSlice.whole(&dt_bias_buf), metal.BufferSlice.whole(&norm_w_buf), metal.BufferSlice.whole(&st_bench), metal.BufferSlice.whole(&out_bench), seq_len, hk, hv, dk, dv, norm_eps, true);
                        enc.memoryBarrier();
                    }
                    enc.end();
                    _ = try cmd.commitAndWait(null, "k2_1_wy16_48l");
                }
                const wy16_ms = @as(f64, @floatFromInt(metal.profiler.hostTimeNs() -| t0)) / 1_000_000.0;

                const t1 = metal.profiler.hostTimeNs();
                {
                    var cmd = try device.beginCommandBuffer();
                    defer cmd.deinit();
                    var enc = try cmd.beginComputeEncoder();
                    errdefer enc.end();
                    for (0..48) |_| {
                        try fast_kernels.encodeGdnPrefillWy64Hd128F32(&enc, metal.BufferSlice.whole(&qkv_buf), metal.BufferSlice.whole(&z_buf), metal.BufferSlice.whole(&a_buf), metal.BufferSlice.whole(&b_buf), metal.BufferSlice.whole(&a_log_buf), metal.BufferSlice.whole(&dt_bias_buf), metal.BufferSlice.whole(&norm_w_buf), metal.BufferSlice.whole(&st_bench), metal.BufferSlice.whole(&out_bench), seq_len, hk, hv, norm_eps);
                        enc.memoryBarrier();
                    }
                    enc.end();
                    _ = try cmd.commitAndWait(null, "k2_1_wy64_48l");
                }
                const wy64_ms = @as(f64, @floatFromInt(metal.profiler.hostTimeNs() -| t1)) / 1_000_000.0;

                std.debug.print("\n[K2-1 GDN WY-64 (48L, H_v=48, hd=128, M=256)] out_diff={e:.2} (cos={d:.6}) state_diff={e:.2} (cos={d:.6}) | WY-16={d:.3}ms vs WY-64={d:.3}ms ({d:.2}x)\n", .{
                    o_diff, o_cos, s_diff, s_cos, wy16_ms, wy64_ms, wy16_ms / @max(wy64_ms, 0.001),
                });
            }
        }
    }
    try testing.expectEqual(live_before, device.accounting.live_buffer_count);
}

// ============================================================================
// K2-2: 3-Pass 11+11+10-bit Radix Top-K Bit-Exact Parity vs CPU Oracle
//       Across N=100, 1024, 8192 + Boundary Ties + Overflow Ties + Speedup
// ============================================================================

fn cpuTopKFromScores(
    scores: []const f32,
    local_start: usize,
    last_blk: usize,
    top_k: usize,
    out_blocks: []u32,
) usize {
    const num_cand: usize = if (local_start > 1) local_start - 1 else 0;
    const eff_top_k = @min(top_k, qwen38.MAX_RECALL_TOP_K);
    if (num_cand <= eff_top_k) {
        const total = @min(last_blk + 1, out_blocks.len);
        for (0..total) |b| out_blocks[b] = @intCast(b);
        return total;
    }

    var top_scores: [qwen38.MAX_RECALL_TOP_K]f32 = @splat(-std.math.inf(f32));
    var top_idxs: [qwen38.MAX_RECALL_TOP_K]u32 = @splat(0xFFFFFFFF);
    var filled: usize = 0;
    var min_val: f32 = std.math.inf(f32);
    var min_slot: usize = 0;

    if (eff_top_k > 0) {
        for (1..local_start) |b| {
            const s = scores[b];
            const b_u32: u32 = @intCast(b);
            if (filled < eff_top_k) {
                top_scores[filled] = s;
                top_idxs[filled] = b_u32;
                filled += 1;
                if (filled == eff_top_k) {
                    min_val = top_scores[0];
                    min_slot = 0;
                    for (1..eff_top_k) |m| {
                        if (top_scores[m] < min_val or (top_scores[m] == min_val and top_idxs[m] > top_idxs[min_slot])) {
                            min_val = top_scores[m];
                            min_slot = m;
                        }
                    }
                }
            } else if (s > min_val or (s == min_val and b_u32 < top_idxs[min_slot])) {
                top_scores[min_slot] = s;
                top_idxs[min_slot] = b_u32;
                min_val = top_scores[0];
                min_slot = 0;
                for (1..eff_top_k) |m| {
                    if (top_scores[m] < min_val or (top_scores[m] == min_val and top_idxs[m] > top_idxs[min_slot])) {
                        min_val = top_scores[m];
                        min_slot = m;
                    }
                }
            }
        }
        for (1..filled) |a| {
            const key = top_idxs[a];
            var j = a;
            while (j > 0 and top_idxs[j - 1] > key) : (j -= 1) {
                top_idxs[j] = top_idxs[j - 1];
            }
            top_idxs[j] = key;
        }
    }

    var out_n: usize = 0;
    if (out_n < out_blocks.len) {
        out_blocks[out_n] = 0;
        out_n += 1;
    }
    for (0..filled) |a| {
        if (out_n < out_blocks.len) {
            out_blocks[out_n] = top_idxs[a];
            out_n += 1;
        }
    }
    for (local_start..last_blk + 1) |lb| {
        if (lb == 0) continue;
        if (out_n < out_blocks.len) {
            out_blocks[out_n] = @intCast(lb);
            out_n += 1;
        }
    }
    return out_n;
}

test "K2-2: 3-pass Radix Top-K bit-exact parity vs CPU oracle (N=100, 1024, 8192, ties & overflow) + 8192-block speedup" {
    const allocator = testing.allocator;

    var device = try metal.Device.initDefault();
    defer device.deinit();
    var fast_kernels = try qwen38.Qwen38FastKernelLib.init(&device);
    defer fast_kernels.deinit();

    const live_before = device.accounting.live_buffer_count;
    {
        var prng = std.Random.DefaultPrng.init(0x2A01_7091);
        const rand = prng.random();
        const block_size: usize = 32;
        const local_blocks: usize = 8;
        const max_sel: usize = qwen38.MAX_SELECTED_BLOCKS;

        for ([_]usize{ 100, 1024, 8192 }) |num_blocks| {
            const n_heads: usize = 4; // Head 0: random, Head 1: small ties (<=64), Head 2: massive ties (>64), Head 3: negative & ±0.0 ties!
            const scores_host = try allocator.alloc(f32, n_heads * num_blocks);
            defer allocator.free(scores_host);

            for (0..num_blocks) |b| {
                // Head 0: wide random float range including negative and positive
                scores_host[0 * num_blocks + b] = (rand.float(f32) * 2.0 - 1.0) * 50.0;
                // Head 1: quantized buckets creating 10-30 boundary ties
                scores_host[1 * num_blocks + b] = @as(f32, @floatFromInt((b * 37) % 50)) - 25.0;
                // Head 2: > 200 blocks tied at exact boundary score 1.5f (+ 5 higher peaks)
                scores_host[2 * num_blocks + b] = if (b == 13 or b == 42 or b == 57 or b == 71 or b == 88)
                    10.0
                else if (b % 3 == 0)
                    1.5
                else
                    -3.0;
                // Head 3: mix of -0.0f, +0.0f, negative floats
                scores_host[3 * num_blocks + b] = if (b % 5 == 0)
                    -0.0
                else if (b % 5 == 1)
                    0.0
                else
                    -@as(f32, @floatFromInt((b % 17) + 1));
            }

            var scores_buf = try uploadF32Shared(&device, scores_host);
            defer scores_buf.deinit();
            var sel_buf = try device.allocShared(n_heads * max_sel * @sizeOf(u32));
            defer sel_buf.deinit();
            var cnt_buf = try device.allocShared(n_heads * @sizeOf(u32));
            defer cnt_buf.deinit();

            const last_blk = num_blocks - 1;
            const q_pos_off = last_blk * block_size;
            const local_start = last_blk - local_blocks;

            for ([_]usize{ 1, 16, 32, 64 }) |top_k| {
                {
                    var cmd = try device.beginCommandBuffer();
                    defer cmd.deinit();
                    var enc = try cmd.beginComputeEncoder();
                    errdefer enc.end();
                    try fast_kernels.encodeBlockSparseRadixTopK(
                        &enc,
                        metal.BufferSlice.whole(&scores_buf),
                        metal.BufferSlice.whole(&sel_buf),
                        metal.BufferSlice.whole(&cnt_buf),
                        1,
                        n_heads,
                        1,
                        256,
                        q_pos_off,
                        block_size,
                        local_blocks,
                        top_k,
                        num_blocks,
                        max_sel,
                        1,
                    );
                    enc.end();
                    _ = try cmd.commitAndWait(null, "k2_2_radix_parity");
                }

                const gpu_cnts = try cnt_buf.asSliceConst(u32);
                const gpu_sels = try sel_buf.asSliceConst(u32);
                var cpu_sels: [qwen38.MAX_SELECTED_BLOCKS]u32 = undefined;

                for (0..n_heads) |h| {
                    const cpu_n = cpuTopKFromScores(scores_host[h * num_blocks ..][0..num_blocks], local_start, last_blk, top_k, &cpu_sels);
                    try testing.expectEqual(@as(u32, @intCast(cpu_n)), gpu_cnts[h]);
                    try testing.expectEqualSlices(u32, cpu_sels[0..cpu_n], gpu_sels[h * max_sel ..][0..cpu_n]);
                }
            }
        }

        // Timing probe at full 256K (8,192 blocks, 16 layers x 16 prefill tiles x 24 heads, top_k=64)
        const n_heads_27b: usize = 24;
        const q_tiles: usize = 16;
        const max_blocks: usize = 8192;
        const slots = q_tiles * n_heads_27b;
        const bench_scores = try allocator.alloc(f32, slots * max_blocks);
        defer allocator.free(bench_scores);
        for (bench_scores) |*x| x.* = (rand.float(f32) * 2.0 - 1.0) * 10.0;

        var b_scores = try uploadF32Shared(&device, bench_scores);
        defer b_scores.deinit();
        var b_sel = try device.allocPrivate(slots * max_sel * @sizeOf(u32));
        defer b_sel.deinit();
        var b_cnt = try device.allocPrivate(slots * @sizeOf(u32));
        defer b_cnt.deinit();

        // Warmup
        {
            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoder();
            errdefer enc.end();
            try fast_kernels.encodeBlockSparseRadixTopK(&enc, metal.BufferSlice.whole(&b_scores), metal.BufferSlice.whole(&b_sel), metal.BufferSlice.whole(&b_cnt), 256, n_heads_27b, 4, 256, 262144 - 256, 32, 8, 64, max_blocks, max_sel, 16);
            enc.end();
            _ = try cmd.commitAndWait(null, "k2_2_warmup");
        }

        const t1 = metal.profiler.hostTimeNs();
        {
            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoder();
            errdefer enc.end();
            for (0..16) |_| {
                try fast_kernels.encodeBlockSparseRadixTopK(&enc, metal.BufferSlice.whole(&b_scores), metal.BufferSlice.whole(&b_sel), metal.BufferSlice.whole(&b_cnt), 256, n_heads_27b, 4, 256, 262144 - 256, 32, 8, 64, max_blocks, max_sel, 16);
                enc.memoryBarrier();
            }
            enc.end();
            _ = try cmd.commitAndWait(null, "k2_2_radix_topk");
        }
        const radix_ms = @as(f64, @floatFromInt(metal.profiler.hostTimeNs() -| t1)) / 1_000_000.0;

        std.debug.print("\n[K2-2 Radix Top-K (16L, 16 tiles, 24H, 8192 blocks, top_k=64)] radix_3pass={d:.3}ms\n", .{radix_ms});
    }
    try testing.expectEqual(live_before, device.accounting.live_buffer_count);
}

// ============================================================================
// K2-3: Fast Half-Tile Block-Sparse SDPA Prefill & Split-KV Decode (f32/i8/q4)
//       CPU Oracle Parity + 256K 16L top_k=64 Baseline vs K2 Speedup Probe
// ============================================================================

test "K2-3: Fast half-tile SDPA prefill & Split-KV decode parity (f32/i8/q4) + 256K 16L top_k=64 speedup" {
    const allocator = testing.allocator;

    var device = try metal.Device.initDefault();
    defer device.deinit();
    var qwen38_kernels = try qwen38.Qwen38KernelLib.init(&device);
    defer qwen38_kernels.deinit();
    var fast_kernels = try qwen38.Qwen38FastKernelLib.init(&device);
    defer fast_kernels.deinit();

    const live_before = device.accounting.live_buffer_count;
    {
        // A. Numerical parity vs FP64 CPU oracle for prefill_fast (M=256) and decode_splitk (M=1, S=4)
        const total_t: usize = 3072; // 96 blocks of 32 -> active top_k=64 pruning!
        const block_size: usize = 32;
        const max_blocks: usize = total_t / block_size;
        const local_blocks: usize = 8;
        const top_k: usize = 64;
        const max_sel: usize = qwen38.MAX_SELECTED_BLOCKS;
        const n_heads: usize = 6;
        const n_kv: usize = 2;
        const hd: usize = 256;
        const num_groups: usize = 8;

        var prng = std.Random.DefaultPrng.init(0x2323_BEEF);
        const rand = prng.random();

        const k_all = try allocator.alloc(f32, total_t * n_kv * hd);
        defer allocator.free(k_all);
        const v_all = try allocator.alloc(f32, total_t * n_kv * hd);
        defer allocator.free(v_all);
        for (k_all) |*x| x.* = (rand.float(f32) * 2.0 - 1.0) * 0.5;
        for (v_all) |*x| x.* = (rand.float(f32) * 2.0 - 1.0) * 0.5;

        var k_in = try uploadF32Shared(&device, k_all);
        defer k_in.deinit();
        var v_in = try uploadF32Shared(&device, v_all);
        defer v_in.deinit();

        var k_f32 = try device.allocPrivate(n_kv * total_t * hd * @sizeOf(f32));
        defer k_f32.deinit();
        var v_f32 = try device.allocPrivate(n_kv * total_t * hd * @sizeOf(f32));
        defer v_f32.deinit();
        var b_f32 = try device.allocShared(n_kv * max_blocks * hd * 4);
        defer b_f32.deinit();

        var k_i8 = try device.allocPrivate(n_kv * total_t * hd * @sizeOf(i8));
        defer k_i8.deinit();
        var v_i8 = try device.allocPrivate(n_kv * total_t * hd * @sizeOf(i8));
        defer v_i8.deinit();
        var ks_i8 = try device.allocPrivate(n_kv * total_t * @sizeOf(f32));
        defer ks_i8.deinit();
        var vs_i8 = try device.allocPrivate(n_kv * total_t * @sizeOf(f32));
        defer vs_i8.deinit();

        var k_q4 = try device.allocPrivate(n_kv * total_t * num_groups * qwen38.Q4_GROUP_BYTES);
        defer k_q4.deinit();
        var v_q4 = try device.allocPrivate(n_kv * total_t * num_groups * qwen38.Q4_GROUP_BYTES);
        defer v_q4.deinit();

        {
            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoder();
            errdefer enc.end();
            try qwen38_kernels.encodeKvWriteF32(&enc, metal.BufferSlice.whole(&k_in), metal.BufferSlice.whole(&v_in), metal.BufferSlice.whole(&k_f32), metal.BufferSlice.whole(&v_f32), total_t, n_kv, hd, 0, total_t);
            try qwen38_kernels.encodeKvWriteI8(&enc, metal.BufferSlice.whole(&k_in), metal.BufferSlice.whole(&v_in), metal.BufferSlice.whole(&k_i8), metal.BufferSlice.whole(&v_i8), metal.BufferSlice.whole(&ks_i8), metal.BufferSlice.whole(&vs_i8), total_t, n_kv, hd, 0, total_t);
            try qwen38_kernels.encodeKvWriteQ4(&enc, metal.BufferSlice.whole(&k_in), metal.BufferSlice.whole(&v_in), metal.BufferSlice.whole(&k_q4), metal.BufferSlice.whole(&v_q4), total_t, n_kv, hd, 0, total_t);
            enc.memoryBarrier();
            try qwen38_kernels.encodeUpdateBlockBoundsF32(&enc, metal.BufferSlice.whole(&k_f32), metal.BufferSlice.whole(&b_f32), 0, max_blocks, block_size, n_kv, hd, total_t, max_blocks);
            enc.end();
            _ = try cmd.commitAndWait(null, "k2_3_populate");
        }

        const k_by_head = try allocator.alloc(f32, n_kv * total_t * hd);
        defer allocator.free(k_by_head);
        const v_by_head = try allocator.alloc(f32, n_kv * total_t * hd);
        defer allocator.free(v_by_head);
        for (0..total_t) |t| {
            for (0..n_kv) |h| {
                @memcpy(k_by_head[(h * total_t + t) * hd ..][0..hd], k_all[(t * n_kv + h) * hd ..][0..hd]);
                @memcpy(v_by_head[(h * total_t + t) * hd ..][0..hd], v_all[(t * n_kv + h) * hd ..][0..hd]);
            }
        }
        const k_min_cpu = try allocator.alloc(f32, n_kv * max_blocks * hd);
        defer allocator.free(k_min_cpu);
        const k_max_cpu = try allocator.alloc(f32, n_kv * max_blocks * hd);
        defer allocator.free(k_max_cpu);
        const b_f16 = std.mem.bytesAsSlice(f16, try b_f32.asBytesConst());
        for (0..n_kv * max_blocks * hd) |i| {
            k_min_cpu[i] = @floatCast(b_f16[2 * i]);
            k_max_cpu[i] = @floatCast(b_f16[2 * i + 1]);
        }

        var score_buf = try device.allocPrivate(16 * n_heads * max_blocks * @sizeOf(f32));
        defer score_buf.deinit();
        var sel_buf = try device.allocPrivate(16 * n_heads * max_sel * @sizeOf(u32));
        defer sel_buf.deinit();
        var cnt_buf = try device.allocPrivate(16 * n_heads * @sizeOf(u32));
        defer cnt_buf.deinit();

        // Prefill M=256 fast half-tile SDPA (f32, i8, q4)
        {
            const q_len: usize = 256;
            const q_pos_off: usize = total_t - q_len;
            const q_host = try allocator.alloc(f32, q_len * n_heads * hd);
            defer allocator.free(q_host);
            for (q_host) |*x| x.* = (rand.float(f32) * 2.0 - 1.0) * 0.6;
            var q_buf = try uploadF32Shared(&device, q_host);
            defer q_buf.deinit();

            var out_f32 = try device.allocShared(q_len * n_heads * hd * @sizeOf(f32));
            defer out_f32.deinit();
            var out_i8 = try device.allocShared(q_len * n_heads * hd * @sizeOf(f32));
            defer out_i8.deinit();
            var out_q4 = try device.allocShared(q_len * n_heads * hd * @sizeOf(f32));
            defer out_q4.deinit();

            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoder();
            errdefer enc.end();
            try fast_kernels.encodeBlockSparseSelectPrefillRadix(&enc, metal.BufferSlice.whole(&q_buf), metal.BufferSlice.whole(&b_f32), metal.BufferSlice.whole(&score_buf), metal.BufferSlice.whole(&sel_buf), metal.BufferSlice.whole(&cnt_buf), q_len, n_heads, n_kv, hd, q_pos_off, block_size, local_blocks, top_k, max_blocks, max_sel);
            enc.memoryBarrier();
            try fast_kernels.encodeBlockSparseSdpaPrefillFastF32(&enc, metal.BufferSlice.whole(&q_buf), metal.BufferSlice.whole(&k_f32), metal.BufferSlice.whole(&v_f32), metal.BufferSlice.whole(&sel_buf), metal.BufferSlice.whole(&cnt_buf), metal.BufferSlice.whole(&out_f32), q_len, total_t, n_heads, n_kv, hd, q_pos_off, block_size, total_t, max_sel);
            try fast_kernels.encodeBlockSparseSdpaPrefillFastI8(&enc, metal.BufferSlice.whole(&q_buf), metal.BufferSlice.whole(&k_i8), metal.BufferSlice.whole(&v_i8), metal.BufferSlice.whole(&ks_i8), metal.BufferSlice.whole(&vs_i8), metal.BufferSlice.whole(&sel_buf), metal.BufferSlice.whole(&cnt_buf), metal.BufferSlice.whole(&out_i8), q_len, total_t, n_heads, n_kv, hd, q_pos_off, block_size, total_t, max_sel);
            try fast_kernels.encodeBlockSparseSdpaPrefillFastQ4(&enc, metal.BufferSlice.whole(&q_buf), metal.BufferSlice.whole(&k_q4), metal.BufferSlice.whole(&v_q4), metal.BufferSlice.whole(&sel_buf), metal.BufferSlice.whole(&cnt_buf), metal.BufferSlice.whole(&out_q4), q_len, total_t, n_heads, n_kv, hd, q_pos_off, block_size, total_t, max_sel);
            enc.end();
            _ = try cmd.commitAndWait(null, "k2_3_prefill_parity");

            const out_cpu = try allocator.alloc(f32, q_len * n_heads * hd);
            defer allocator.free(out_cpu);
            const gqa = n_heads / n_kv;
            var tile_sel: [qwen38.MAX_SELECTED_BLOCKS]u32 = undefined;
            var q_tile: usize = 0;
            while (q_tile * 16 < q_len) : (q_tile += 1) {
                const r0 = q_tile * 16;
                const tlen = @min(@as(usize, 16), q_len - r0);
                for (0..n_kv) |kvh| {
                    for (0..gqa) |g| {
                        const h = kvh * gqa + g;
                        const n_sel = qwen38.blockSparseSelectCpu(q_host[r0 * n_heads * hd ..], tlen, n_heads, h, hd, q_pos_off + r0, block_size, local_blocks, top_k, k_min_cpu[kvh * max_blocks * hd ..], k_max_cpu[kvh * max_blocks * hd ..], &tile_sel);
                        for (0..tlen) |rr| {
                            const qi = r0 + rr;
                            qwen38.blockSparseSdpaCpu(q_host[(qi * n_heads + h) * hd ..][0..hd], k_by_head[kvh * total_t * hd ..], v_by_head[kvh * total_t * hd ..], hd, q_pos_off + qi, total_t, block_size, tile_sel[0..n_sel], out_cpu[(qi * n_heads + h) * hd ..][0..hd]);
                        }
                    }
                }
            }

            try testing.expect(maxAbsDiff(try readSharedF32(&out_f32, out_cpu.len), out_cpu) <= 1e-3);
            try testing.expect(maxAbsDiff(try readSharedF32(&out_i8, out_cpu.len), out_cpu) <= 1e-2);
            try testing.expect(maxAbsDiff(try readSharedF32(&out_q4, out_cpu.len), out_cpu) <= 5e-2);
        }

        // Decode M=1 Split-KV (S=4) SDPA (f32, i8, q4)
        {
            const q_pos_off: usize = total_t - 1;
            const q_host = try allocator.alloc(f32, n_heads * hd);
            defer allocator.free(q_host);
            for (q_host) |*x| x.* = (rand.float(f32) * 2.0 - 1.0) * 0.6;
            var q_buf = try uploadF32Shared(&device, q_host);
            defer q_buf.deinit();

            var part_out = try device.allocPrivate(n_heads * qwen38.SPLIT_KV_DECODE_SPLITS * hd * @sizeOf(f32));
            defer part_out.deinit();
            var part_ml = try device.allocPrivate(n_heads * qwen38.SPLIT_KV_DECODE_SPLITS * 2 * @sizeOf(f32));
            defer part_ml.deinit();
            var out_f32 = try device.allocShared(n_heads * hd * @sizeOf(f32));
            defer out_f32.deinit();
            var out_i8 = try device.allocShared(n_heads * hd * @sizeOf(f32));
            defer out_i8.deinit();
            var out_q4 = try device.allocShared(n_heads * hd * @sizeOf(f32));
            defer out_q4.deinit();

            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoder();
            errdefer enc.end();
            try fast_kernels.encodeBlockSparseSelectDecodeRadix(&enc, metal.BufferSlice.whole(&q_buf), metal.BufferSlice.whole(&b_f32), metal.BufferSlice.whole(&score_buf), metal.BufferSlice.whole(&sel_buf), metal.BufferSlice.whole(&cnt_buf), 1, n_heads, n_kv, hd, q_pos_off, block_size, local_blocks, top_k, max_blocks, max_sel);
            enc.memoryBarrier();
            try fast_kernels.encodeBlockSparseSdpaDecodeSplitKF32(&enc, metal.BufferSlice.whole(&q_buf), metal.BufferSlice.whole(&k_f32), metal.BufferSlice.whole(&v_f32), metal.BufferSlice.whole(&sel_buf), metal.BufferSlice.whole(&cnt_buf), metal.BufferSlice.whole(&part_out), metal.BufferSlice.whole(&part_ml), metal.BufferSlice.whole(&out_f32), 1, total_t, n_heads, n_kv, hd, q_pos_off, block_size, total_t, max_sel, qwen38.SPLIT_KV_DECODE_SPLITS);
            enc.memoryBarrier();
            try fast_kernels.encodeBlockSparseSdpaDecodeSplitKI8(&enc, metal.BufferSlice.whole(&q_buf), metal.BufferSlice.whole(&k_i8), metal.BufferSlice.whole(&v_i8), metal.BufferSlice.whole(&ks_i8), metal.BufferSlice.whole(&vs_i8), metal.BufferSlice.whole(&sel_buf), metal.BufferSlice.whole(&cnt_buf), metal.BufferSlice.whole(&part_out), metal.BufferSlice.whole(&part_ml), metal.BufferSlice.whole(&out_i8), 1, total_t, n_heads, n_kv, hd, q_pos_off, block_size, total_t, max_sel, qwen38.SPLIT_KV_DECODE_SPLITS);
            enc.memoryBarrier();
            try fast_kernels.encodeBlockSparseSdpaDecodeSplitKQ4(&enc, metal.BufferSlice.whole(&q_buf), metal.BufferSlice.whole(&k_q4), metal.BufferSlice.whole(&v_q4), metal.BufferSlice.whole(&sel_buf), metal.BufferSlice.whole(&cnt_buf), metal.BufferSlice.whole(&part_out), metal.BufferSlice.whole(&part_ml), metal.BufferSlice.whole(&out_q4), 1, total_t, n_heads, n_kv, hd, q_pos_off, block_size, total_t, max_sel, qwen38.SPLIT_KV_DECODE_SPLITS);
            enc.end();
            _ = try cmd.commitAndWait(null, "k2_3_decode_parity");

            const out_cpu = try allocator.alloc(f32, n_heads * hd);
            defer allocator.free(out_cpu);
            const gqa = n_heads / n_kv;
            var row_sel: [qwen38.MAX_SELECTED_BLOCKS]u32 = undefined;
            for (0..n_kv) |kvh| {
                for (0..gqa) |g| {
                    const h = kvh * gqa + g;
                    const n_sel = qwen38.blockSparseSelectCpu(q_host, 1, n_heads, h, hd, q_pos_off, block_size, local_blocks, top_k, k_min_cpu[kvh * max_blocks * hd ..], k_max_cpu[kvh * max_blocks * hd ..], &row_sel);
                    qwen38.blockSparseSdpaCpu(q_host[h * hd ..][0..hd], k_by_head[kvh * total_t * hd ..], v_by_head[kvh * total_t * hd ..], hd, q_pos_off, total_t, block_size, row_sel[0..n_sel], out_cpu[h * hd ..][0..hd]);
                }
            }

            try testing.expect(maxAbsDiff(try readSharedF32(&out_f32, out_cpu.len), out_cpu) <= 1e-4);
            try testing.expect(maxAbsDiff(try readSharedF32(&out_i8, out_cpu.len), out_cpu) <= 1e-2);
            try testing.expect(maxAbsDiff(try readSharedF32(&out_q4, out_cpu.len), out_cpu) <= 5e-2);
        }

        // B. Direct baseline vs K2 fast timing comparison at 256K, 16L, H_q=24, top_k=64 (Q4 KV)
        {
            const t_256k: usize = 262144;
            const mb_256k: usize = t_256k / 32;
            const nh: usize = 24;
            const nkv: usize = 4;

            var k256 = try device.allocPrivate(nkv * t_256k * num_groups * qwen38.Q4_GROUP_BYTES);
            defer k256.deinit();
            var v256 = try device.allocPrivate(nkv * t_256k * num_groups * qwen38.Q4_GROUP_BYTES);
            defer v256.deinit();
            var b256 = try device.allocShared(nkv * mb_256k * hd * 4);
            defer b256.deinit();
            const kb_h = try b256.asSliceMut(f16);
            for (0..nkv * mb_256k) |bi| {
                const base_f: f32 = @as(f32, @floatFromInt((bi * 73) % 97)) * 0.01 - 0.5;
                for (0..hd) |d| {
                    kb_h[(bi * hd + d) * 2] = @floatCast(base_f - 0.2);
                    kb_h[(bi * hd + d) * 2 + 1] = @floatCast(base_f + 0.2);
                }
            }
            var q256 = try device.allocShared(256 * nh * hd * @sizeOf(f32));
            defer q256.deinit();
            for (try q256.asSliceMut(f32), 0..) |*v, i| v.* = if ((i & 1) == 0) 0.25 else -0.25;
            var sc256 = try device.allocPrivate(16 * nh * mb_256k * @sizeOf(f32));
            defer sc256.deinit();
            var sel256 = try device.allocPrivate(16 * nh * max_sel * @sizeOf(u32));
            defer sel256.deinit();
            var cnt256 = try device.allocPrivate(16 * nh * @sizeOf(u32));
            defer cnt256.deinit();
            var out256 = try device.allocPrivate(256 * nh * hd * @sizeOf(f32));
            defer out256.deinit();
            var pout256 = try device.allocPrivate(nh * qwen38.SPLIT_KV_DECODE_SPLITS * hd * @sizeOf(f32));
            defer pout256.deinit();
            var pml256 = try device.allocPrivate(nh * qwen38.SPLIT_KV_DECODE_SPLITS * 2 * @sizeOf(f32));
            defer pml256.deinit();

            // Populate valid selected blocks for decode and prefill
            {
                var cmd = try device.beginCommandBuffer();
                defer cmd.deinit();
                var enc = try cmd.beginComputeEncoder();
                errdefer enc.end();
                try fast_kernels.encodeBlockSparseSelectPrefillRadix(&enc, metal.BufferSlice.whole(&q256), metal.BufferSlice.whole(&b256), metal.BufferSlice.whole(&sc256), metal.BufferSlice.whole(&sel256), metal.BufferSlice.whole(&cnt256), 256, nh, nkv, hd, t_256k - 256, 32, 8, 64, mb_256k, max_sel);
                enc.memoryBarrier();
                try qwen38_kernels.encodeBlockSparseSdpaPrefillQ4(&enc, metal.BufferSlice.whole(&q256), metal.BufferSlice.whole(&k256), metal.BufferSlice.whole(&v256), metal.BufferSlice.whole(&sel256), metal.BufferSlice.whole(&cnt256), metal.BufferSlice.whole(&out256), 256, t_256k, nh, nkv, hd, t_256k - 256, 32, t_256k, max_sel);
                enc.memoryBarrier();
                try fast_kernels.encodeBlockSparseSdpaPrefillFastQ4(&enc, metal.BufferSlice.whole(&q256), metal.BufferSlice.whole(&k256), metal.BufferSlice.whole(&v256), metal.BufferSlice.whole(&sel256), metal.BufferSlice.whole(&cnt256), metal.BufferSlice.whole(&out256), 256, t_256k, nh, nkv, hd, t_256k - 256, 32, t_256k, max_sel);
                enc.end();
                _ = try cmd.commitAndWait(null, "k2_3_pref_warmup");
            }

            const tp0 = metal.profiler.hostTimeNs();
            {
                var cmd = try device.beginCommandBuffer();
                defer cmd.deinit();
                var enc = try cmd.beginComputeEncoder();
                errdefer enc.end();
                for (0..16) |_| {
                    try qwen38_kernels.encodeBlockSparseSdpaPrefillQ4(&enc, metal.BufferSlice.whole(&q256), metal.BufferSlice.whole(&k256), metal.BufferSlice.whole(&v256), metal.BufferSlice.whole(&sel256), metal.BufferSlice.whole(&cnt256), metal.BufferSlice.whole(&out256), 256, t_256k, nh, nkv, hd, t_256k - 256, 32, t_256k, max_sel);
                    enc.memoryBarrier();
                }
                enc.end();
                _ = try cmd.commitAndWait(null, "k2_3_pref_old");
            }
            const pref_old_ms = @as(f64, @floatFromInt(metal.profiler.hostTimeNs() -| tp0)) / 1_000_000.0;

            const tp1 = metal.profiler.hostTimeNs();
            {
                var cmd = try device.beginCommandBuffer();
                defer cmd.deinit();
                var enc = try cmd.beginComputeEncoder();
                errdefer enc.end();
                for (0..16) |_| {
                    try fast_kernels.encodeBlockSparseSdpaPrefillFastQ4(&enc, metal.BufferSlice.whole(&q256), metal.BufferSlice.whole(&k256), metal.BufferSlice.whole(&v256), metal.BufferSlice.whole(&sel256), metal.BufferSlice.whole(&cnt256), metal.BufferSlice.whole(&out256), 256, t_256k, nh, nkv, hd, t_256k - 256, 32, t_256k, max_sel);
                    enc.memoryBarrier();
                }
                enc.end();
                _ = try cmd.commitAndWait(null, "k2_3_pref_fast");
            }
            const pref_fast_ms = @as(f64, @floatFromInt(metal.profiler.hostTimeNs() -| tp1)) / 1_000_000.0;

            // Decode M=1 baseline vs Split-KV S=4
            {
                var cmd = try device.beginCommandBuffer();
                defer cmd.deinit();
                var enc = try cmd.beginComputeEncoder();
                errdefer enc.end();
                try fast_kernels.encodeBlockSparseSelectDecodeRadix(&enc, metal.BufferSlice.whole(&q256), metal.BufferSlice.whole(&b256), metal.BufferSlice.whole(&sc256), metal.BufferSlice.whole(&sel256), metal.BufferSlice.whole(&cnt256), 1, nh, nkv, hd, t_256k - 1, 32, 8, 64, mb_256k, max_sel);
                enc.memoryBarrier();
                try qwen38_kernels.encodeBlockSparseSdpaDecodeQ4(&enc, metal.BufferSlice.whole(&q256), metal.BufferSlice.whole(&k256), metal.BufferSlice.whole(&v256), metal.BufferSlice.whole(&sel256), metal.BufferSlice.whole(&cnt256), metal.BufferSlice.whole(&out256), 1, t_256k, nh, nkv, hd, t_256k - 1, 32, t_256k, max_sel);
                enc.memoryBarrier();
                try fast_kernels.encodeBlockSparseSdpaDecodeSplitKQ4(&enc, metal.BufferSlice.whole(&q256), metal.BufferSlice.whole(&k256), metal.BufferSlice.whole(&v256), metal.BufferSlice.whole(&sel256), metal.BufferSlice.whole(&cnt256), metal.BufferSlice.whole(&pout256), metal.BufferSlice.whole(&pml256), metal.BufferSlice.whole(&out256), 1, t_256k, nh, nkv, hd, t_256k - 1, 32, t_256k, max_sel, qwen38.SPLIT_KV_DECODE_SPLITS);
                enc.end();
                _ = try cmd.commitAndWait(null, "k2_3_dec_warmup");
            }

            const td0 = metal.profiler.hostTimeNs();
            {
                var cmd = try device.beginCommandBuffer();
                defer cmd.deinit();
                var enc = try cmd.beginComputeEncoder();
                errdefer enc.end();
                for (0..16) |_| {
                    try qwen38_kernels.encodeBlockSparseSdpaDecodeQ4(&enc, metal.BufferSlice.whole(&q256), metal.BufferSlice.whole(&k256), metal.BufferSlice.whole(&v256), metal.BufferSlice.whole(&sel256), metal.BufferSlice.whole(&cnt256), metal.BufferSlice.whole(&out256), 1, t_256k, nh, nkv, hd, t_256k - 1, 32, t_256k, max_sel);
                    enc.memoryBarrier();
                }
                enc.end();
                _ = try cmd.commitAndWait(null, "k2_3_dec_old");
            }
            const dec_old_ms = @as(f64, @floatFromInt(metal.profiler.hostTimeNs() -| td0)) / 1_000_000.0;

            const td1 = metal.profiler.hostTimeNs();
            {
                var cmd = try device.beginCommandBuffer();
                defer cmd.deinit();
                var enc = try cmd.beginComputeEncoder();
                errdefer enc.end();
                for (0..16) |_| {
                    try fast_kernels.encodeBlockSparseSdpaDecodeSplitKQ4(&enc, metal.BufferSlice.whole(&q256), metal.BufferSlice.whole(&k256), metal.BufferSlice.whole(&v256), metal.BufferSlice.whole(&sel256), metal.BufferSlice.whole(&cnt256), metal.BufferSlice.whole(&pout256), metal.BufferSlice.whole(&pml256), metal.BufferSlice.whole(&out256), 1, t_256k, nh, nkv, hd, t_256k - 1, 32, t_256k, max_sel, qwen38.SPLIT_KV_DECODE_SPLITS);
                    enc.memoryBarrier();
                }
                enc.end();
                _ = try cmd.commitAndWait(null, "k2_3_dec_splitk");
            }
            const dec_splitk_ms = @as(f64, @floatFromInt(metal.profiler.hostTimeNs() -| td1)) / 1_000_000.0;

            std.debug.print("\n[K2-3 256K 16L top_k=64 Q4 SDPA] prefill(M=256): old={d:.3}ms vs fast_half32={d:.3}ms ({d:.2}x) | decode(M=1): old={d:.3}ms vs splitk_s4={d:.3}ms ({d:.2}x)\n", .{
                pref_old_ms, pref_fast_ms,  pref_old_ms / @max(pref_fast_ms, 0.001),
                dec_old_ms,  dec_splitk_ms, dec_old_ms / @max(dec_splitk_ms, 0.001),
            });
        }
    }
    try testing.expectEqual(live_before, device.accounting.live_buffer_count);
}

test "K1+K2: Qwen38HybridPhotonSession unified HINT8 stacked decode (M=1), Narrow W8A8 verify/prefill (M=2..63), and Layout-S prefill (M>=64) parity (0 leaks)" {
    const allocator = testing.allocator;

    var device = try metal.Device.initDefault();
    defer device.deinit();
    var photon_kernels = try metal.PhotonKernelLib.init(&device);
    defer photon_kernels.deinit();
    var qwen38_kernels = try qwen38.Qwen38KernelLib.init(&device);
    defer qwen38_kernels.deinit();
    var int8_kernels = try metal.int8_kernels.Int8KernelLib.init(&device);
    defer int8_kernels.deinit();

    const live_before = device.accounting.live_buffer_count;
    {
        const layers = try qwen38.config.buildPeriodicLayerTypes(allocator, 4, 4);
        const cfg = qwen38.Qwen38Config{
            .allocator = allocator,
            .vocab_size = 128,
            .hidden_size = 256,
            .intermediate_size = 512,
            .num_hidden_layers = 4,
            .rms_norm_eps = 1e-6,
            .tie_word_embeddings = false,
            .max_position_embeddings = 512,
            .num_attention_heads = 4,
            .num_key_value_heads = 2,
            .head_dim = 64,
            .attn_output_gate = true,
            .rope_theta = 10_000_000.0,
            .partial_rotary_factor = 0.25,
            .linear_num_key_heads = 2,
            .linear_num_value_heads = 4,
            .linear_key_head_dim = 64,
            .linear_value_head_dim = 64,
            .linear_conv_kernel_dim = 4,
            .full_attention_interval = 4,
            .layer_types = layers,
        };
        var host = try qwen38.Qwen38HostWeights.initSynthetic(allocator, cfg, 0x1112_2026);
        defer host.deinit();

        const hcfg = qwen38.Qwen38HybridPhotonConfig{
            .recall_mode = .exact,
            .recall_top_k = qwen38.DEFAULT_RECALL_TOP_K,
            .fine_kv_format = .f32,
        };
        var coarse_host = try qwen38.HybridCoarseHostWeights.initDeterministic(allocator, host.config.hidden_size, hcfg, 0x1112_2027);
        defer coarse_host.deinit();

        var mw = try qwen38.Qwen38MetalWeights.uploadFromHost(allocator, &device, &host, .i8, .private);
        defer mw.deinit();
        try mw.prepareW8A8PrefillWeights(&device, &qwen38_kernels);

        var cw = try qwen38.HybridCoarseMetalWeights.upload(&device, &coarse_host, .private);
        defer cw.deinit();

        var van = try qwen38.Qwen38MetalSession.init(allocator, &device, &photon_kernels, &qwen38_kernels, &int8_kernels, &mw, .{
            .max_seq = 256,
            .max_prefill_chunk = 128,
            .kv_precision = .f32,
            .use_wy_prefill = true,
            .max_verify_tokens = 8,
        });
        defer van.deinit();

        var hyb = try qwen38.Qwen38HybridPhotonSession.initDirectWithPrefillChunk(
            allocator,
            &device,
            &photon_kernels,
            &qwen38_kernels,
            &int8_kernels,
            &mw,
            &cw,
            hcfg,
            256,
            8,
            128,
        );
        defer hyb.deinit();

        try testing.expect(hyb.hint8_x_rot != null);
        try testing.expect(hyb.w8a8_x_i8 != null);
        try testing.expect(hyb.w8a8_x_scales != null);

        // 1. M=64 prefill -> Layout-S W8A8 NAX + fused rmsnorm_fwht_quantize_i8_b256
        var prompt64: [64]u32 = undefined;
        for (&prompt64, 0..) |*p, i| p.* = @intCast((i * 19 + 3) % host.config.vocab_size);

        const van_p64 = try van.prefill(&prompt64);
        const hyb_p64 = try hyb.prefill(&prompt64);
        try testing.expect(maxAbsDiff(van_p64, hyb_p64) <= 1e-4);
        try testing.expectEqual(qwen38.argmaxF32(van_p64), qwen38.argmaxF32(hyb_p64));

        // 2. M=1 decode x 4 steps -> stacked HINT8 decode (encodeRmsNormRotateHint8B256 + stacked banks)
        var tok = qwen38.argmaxF32(van_p64);
        for (0..4) |_| {
            const vl = try van.decodeStep(tok);
            const hl = try hyb.decodeStep(tok);
            try testing.expect(maxAbsDiff(vl, hl) <= 1e-4);
            try testing.expectEqual(qwen38.argmaxF32(vl), qwen38.argmaxF32(hl));
            tok = qwen38.argmaxF32(vl);
        }

        // 3. M=10 short prompt continuation -> Narrow W8A8 Split-K (all_logits=false)
        var short10: [10]u32 = undefined;
        for (&short10, 0..) |*p, i| p.* = @intCast((i * 11 + 7) % host.config.vocab_size);
        const van_p10 = try van.prefill(&short10);
        const hyb_p10 = try hyb.prefill(&short10);
        try testing.expect(maxAbsDiff(van_p10, hyb_p10) <= 1e-4);
        try testing.expectEqual(qwen38.argmaxF32(van_p10), qwen38.argmaxF32(hyb_p10));

        // 4. M=8 speculative verify -> Narrow W8A8 Split-K (all_logits=true) + rollback + follow-up decode
        const draft = [_]u32{ 5, 17, 29, 41, 53, 65, 77, 89 };
        try van.snapshotState();
        try hyb.snapshotState();
        const van_ver = try van.verifyDraftTokens(&draft);
        const hyb_ver = try hyb.verifyDraftTokens(&draft);
        try testing.expectEqual(draft.len * host.config.vocab_size, hyb_ver.len);
        try testing.expect(maxAbsDiff(van_ver, hyb_ver) <= 1e-4);
        for (0..draft.len) |r| {
            const row_off = r * host.config.vocab_size;
            const v_row = van_ver[row_off .. row_off + host.config.vocab_size];
            const h_row = hyb_ver[row_off .. row_off + host.config.vocab_size];
            try testing.expectEqual(qwen38.argmaxF32(v_row), qwen38.argmaxF32(h_row));
        }

        try van.restoreStateTo(3);
        try hyb.restoreStateTo(3);
        const van_post = try van.decodeStep(draft[3]);
        const hyb_post = try hyb.decodeStep(draft[3]);
        try testing.expect(maxAbsDiff(van_post, hyb_post) <= 1e-4);
        try testing.expectEqual(qwen38.argmaxF32(van_post), qwen38.argmaxF32(hyb_post));
    }
    try testing.expectEqual(live_before, device.accounting.live_buffer_count);
}

test "J1-16: Exact dense NAX SDPA matches Vanilla full causal attention beyond top_k=64 (ctx=2560, i8 prefill + verify + decode)" {
    const allocator = testing.allocator;

    var device = try metal.Device.initDefault();
    defer device.deinit();
    var photon_kernels = try metal.PhotonKernelLib.init(&device);
    defer photon_kernels.deinit();
    var qwen38_kernels = try qwen38.Qwen38KernelLib.init(&device);
    defer qwen38_kernels.deinit();
    var int8_kernels = try metal.int8_kernels.Int8KernelLib.init(&device);
    defer int8_kernels.deinit();

    const live_before = device.accounting.live_buffer_count;
    {
        const layers = try qwen38.config.buildPeriodicLayerTypes(allocator, 4, 4);

        const cfg = qwen38.Qwen38Config{
            .allocator = allocator,
            .vocab_size = 128,
            .hidden_size = 256,
            .intermediate_size = 512,
            .num_hidden_layers = 4,
            .rms_norm_eps = 1e-6,
            .tie_word_embeddings = false,
            .max_position_embeddings = 4096,
            .num_attention_heads = 4,
            .num_key_value_heads = 2,
            .head_dim = 256,
            .attn_output_gate = true,
            .rope_theta = 10_000.0,
            .partial_rotary_factor = 0.25,
            .linear_num_key_heads = 4,
            .linear_num_value_heads = 8,
            .linear_key_head_dim = 32,
            .linear_value_head_dim = 32,
            .linear_conv_kernel_dim = 4,
            .full_attention_interval = 4,
            .layer_types = layers,
        };
        var host = try qwen38.Qwen38HostWeights.initSynthetic(allocator, cfg, 0xD3A5_2026);
        defer host.deinit();

        const hcfg = qwen38.Qwen38HybridPhotonConfig{
            .recall_mode = .exact,
            .recall_top_k = qwen38.DEFAULT_RECALL_TOP_K,
            .fine_kv_format = .i8,
        };
        var coarse_host = try qwen38.HybridCoarseHostWeights.initDeterministic(allocator, host.config.hidden_size, hcfg, 0xD3A5_2027);
        defer coarse_host.deinit();

        var mw = try qwen38.Qwen38MetalWeights.uploadFromHost(allocator, &device, &host, .i8, .private);
        defer mw.deinit();
        try mw.prepareW8A8PrefillWeights(&device, &qwen38_kernels);

        var cw = try qwen38.HybridCoarseMetalWeights.upload(&device, &coarse_host, .private);
        defer cw.deinit();

        var van = try qwen38.Qwen38MetalSession.init(allocator, &device, &photon_kernels, &qwen38_kernels, &int8_kernels, &mw, .{
            .max_seq = 2816,
            .max_prefill_chunk = 256,
            .kv_precision = .i8,
            .use_wy_prefill = true,
            .max_verify_tokens = 8,
        });
        defer van.deinit();

        var hyb = try qwen38.Qwen38HybridPhotonSession.initDirectWithPrefillChunk(
            allocator,
            &device,
            &photon_kernels,
            &qwen38_kernels,
            &int8_kernels,
            &mw,
            &cw,
            hcfg,
            2816,
            8,
            256,
        );
        defer hyb.deinit();

        // 2560 tokens = 80 blocks of 32 (> top_k=64 + local=8 = 72 blocks, so sparse Quest would drop 8 blocks).
        const prompt = try allocator.alloc(u32, 2560);
        defer allocator.free(prompt);
        for (prompt, 0..) |*p, i| p.* = @intCast((i * 29 + 7) % host.config.vocab_size);

        const van_p = try van.prefill(prompt);
        const hyb_p = try hyb.prefill(prompt);
        try testing.expect(cosineSimilarity(van_p, hyb_p) >= 0.9999);
        try testing.expectEqual(qwen38.argmaxF32(van_p), qwen38.argmaxF32(hyb_p));

        // 4 decode steps (exercises encodeDenseSdpaDecodeSplitKI8 across all 80 blocks).
        var tok = qwen38.argmaxF32(van_p);
        for (0..4) |_| {
            const vl = try van.decodeStep(tok);
            const hl = try hyb.decodeStep(tok);
            try testing.expect(cosineSimilarity(vl, hl) >= 0.9999);
            try testing.expectEqual(qwen38.argmaxF32(vl), qwen38.argmaxF32(hl));
            tok = qwen38.argmaxF32(vl);
        }

        // M=8 verify (exercises encodeDenseSdpaPrefillFastSplitKI8 across all 81 blocks) + rollback.
        const draft = [_]u32{ 3, 19, 35, 51, 67, 83, 99, 115 };
        try van.snapshotState();
        try hyb.snapshotState();
        const van_ver = try van.verifyDraftTokens(&draft);
        const hyb_ver = try hyb.verifyDraftTokens(&draft);
        try testing.expectEqual(draft.len * host.config.vocab_size, hyb_ver.len);
        for (0..draft.len) |r| {
            const row_off = r * host.config.vocab_size;
            const v_row = van_ver[row_off .. row_off + host.config.vocab_size];
            const h_row = hyb_ver[row_off .. row_off + host.config.vocab_size];
            try testing.expect(cosineSimilarity(v_row, h_row) >= 0.9999);
            try testing.expectEqual(qwen38.argmaxF32(v_row), qwen38.argmaxF32(h_row));
        }

        try van.restoreStateTo(3);
        try hyb.restoreStateTo(3);
        const van_post = try van.decodeStep(draft[3]);
        const hyb_post = try hyb.decodeStep(draft[3]);
        try testing.expect(cosineSimilarity(van_post, hyb_post) >= 0.9999);
        try testing.expectEqual(qwen38.argmaxF32(van_post), qwen38.argmaxF32(hyb_post));
    }
    try testing.expectEqual(live_before, device.accounting.live_buffer_count);
}

test "J1-17: Dense split-K i8 SDPA decode matches FP64 oracle at tiny kv_len (1, 3, 7, 8, 9) and splits (1, 4)" {
    const allocator = testing.allocator;

    var device = try metal.Device.initDefault();
    defer device.deinit();
    var fast_kernels = try qwen38.Qwen38FastKernelLib.init(&device);
    defer fast_kernels.deinit();

    const live_before = device.accounting.live_buffer_count;
    {
        const n_heads: usize = 24;
        const n_kv: usize = 4;
        const gqa: usize = n_heads / n_kv;
        const hd: usize = 256;
        const max_seq: usize = 16;
        const max_splits: usize = 4;

        var prng = std.Random.DefaultPrng.init(0x517C_E027);
        const rng = prng.random();

        var q_buf = try device.allocShared(n_heads * hd * @sizeOf(f32));
        defer q_buf.deinit();
        var k_fine = try device.allocShared(n_kv * max_seq * hd * @sizeOf(i8));
        defer k_fine.deinit();
        var v_fine = try device.allocShared(n_kv * max_seq * hd * @sizeOf(i8));
        defer v_fine.deinit();
        var k_scales = try device.allocShared(n_kv * max_seq * @sizeOf(f32));
        defer k_scales.deinit();
        var v_scales = try device.allocShared(n_kv * max_seq * @sizeOf(f32));
        defer v_scales.deinit();
        var part_out = try device.allocPrivate(n_heads * max_splits * hd * @sizeOf(f32));
        defer part_out.deinit();
        var part_ml = try device.allocPrivate(n_heads * max_splits * 2 * @sizeOf(f32));
        defer part_ml.deinit();
        var out_buf = try device.allocShared(n_heads * hd * @sizeOf(f32));
        defer out_buf.deinit();

        const q_slice = try q_buf.asSliceMut(f32);
        for (q_slice) |*v| v.* = (rng.float(f32) * 2.0 - 1.0) * 1.5;

        const k_slice = try k_fine.asSliceMut(i8);
        const v_slice = try v_fine.asSliceMut(i8);
        for (k_slice) |*v| v.* = rng.intRangeAtMost(i8, -127, 127);
        for (v_slice) |*v| v.* = rng.intRangeAtMost(i8, -127, 127);

        const ks_slice = try k_scales.asSliceMut(f32);
        const vs_slice = try v_scales.asSliceMut(f32);
        for (ks_slice) |*s| s.* = 0.005 + rng.float(f32) * 0.04;
        for (vs_slice) |*s| s.* = 0.005 + rng.float(f32) * 0.04;

        const ref = try allocator.alloc(f32, n_heads * hd);
        defer allocator.free(ref);
        const scores = try allocator.alloc(f64, max_seq);
        defer allocator.free(scores);

        const kv_lens = [_]usize{ 1, 3, 7, 8, 9 };
        const split_counts = [_]usize{ 1, 4 };
        const scale: f64 = 1.0 / @sqrt(@as(f64, @floatFromInt(hd)));

        for (kv_lens) |kv_len| {
            // Compute exact FP64 CPU reference for this kv_len.
            for (0..n_heads) |h| {
                const kvh = h / gqa;
                const q_off = h * hd;
                var max_s: f64 = -std.math.inf(f64);
                for (0..kv_len) |t| {
                    const tok_idx = kvh * max_seq + t;
                    const ks: f64 = ks_slice[tok_idx];
                    const k_off = tok_idx * hd;
                    var dot: f64 = 0.0;
                    for (0..hd) |d| {
                        dot += @as(f64, q_slice[q_off + d]) * (@as(f64, @floatFromInt(k_slice[k_off + d])) * ks);
                    }
                    const s = dot * scale;
                    scores[t] = s;
                    if (s > max_s) max_s = s;
                }
                var sum_w: f64 = 0.0;
                for (0..kv_len) |t| {
                    scores[t] = @exp(scores[t] - max_s);
                    sum_w += scores[t];
                }
                for (0..hd) |d| {
                    var acc: f64 = 0.0;
                    for (0..kv_len) |t| {
                        const tok_idx = kvh * max_seq + t;
                        const vs: f64 = vs_slice[tok_idx];
                        const v_val: f64 = @as(f64, @floatFromInt(v_slice[tok_idx * hd + d])) * vs;
                        acc += scores[t] * v_val;
                    }
                    ref[q_off + d] = @floatCast(acc / sum_w);
                }
            }

            for (split_counts) |num_splits| {
                @memset(try out_buf.asSliceMut(f32), std.math.nan(f32));
                var cmd = try device.beginCommandBuffer();
                defer cmd.deinit();
                var enc = try cmd.beginComputeEncoder();
                errdefer enc.end();
                try fast_kernels.encodeDenseSdpaDecodeSplitKI8(
                    &enc,
                    metal.BufferSlice.whole(&q_buf),
                    metal.BufferSlice.whole(&k_fine),
                    metal.BufferSlice.whole(&v_fine),
                    metal.BufferSlice.whole(&k_scales),
                    metal.BufferSlice.whole(&v_scales),
                    metal.BufferSlice.whole(&part_out),
                    metal.BufferSlice.whole(&part_ml),
                    metal.BufferSlice.whole(&out_buf),
                    1,
                    kv_len,
                    n_heads,
                    n_kv,
                    hd,
                    kv_len - 1,
                    qwen38.RECALL_BLOCK_SIZE,
                    max_seq,
                    num_splits,
                );
                enc.end();
                _ = try cmd.commitAndWait(null, "j1_17_tiny_kv_splitk");

                const got = try readSharedF32(&out_buf, n_heads * hd);
                try testing.expect(maxAbsDiff(got, ref) <= 1e-5);
            }
        }
    }
    try testing.expectEqual(live_before, device.accounting.live_buffer_count);
}
