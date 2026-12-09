const std = @import("std");
const testing = std.testing;
const refract = @import("refract");

const metal = refract.metal;
const model = refract.model;
const photon = refract.photon;
const generation = refract.generation;
const reference = refract.reference;
const conversion = refract.conversion;

const Device = metal.Device;
const PhotonKernelLib = metal.PhotonKernelLib;
const Int8KernelLib = metal.int8_kernels.Int8KernelLib;
const BufferSlice = metal.BufferSlice;
const SplitKScratchBuffers = metal.SplitKScratchBuffers;
const MetalPhotonWeights = metal.MetalPhotonWeights;
const MetalSession = metal.MetalSession;

fn maxAbsDiff(a: []const f32, b: []const f32) f32 {
    std.debug.assert(a.len == b.len);
    var m: f32 = 0.0;
    for (a, b) |x, y| {
        const d = @abs(x - y);
        if (d > m) m = d;
    }
    return m;
}

fn fillDeterministic(buf: []f32, seed: u64, scale: f32) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    for (buf) |*v| {
        v.* = (rng.float(f32) * 2.0 - 1.0) * scale;
    }
}

fn cpuSdpaSingleQRef(
    allocator: std.mem.Allocator,
    q: []const f32,
    k_cache: []const f32,
    v_cache: []const f32,
    kv_len: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    q_pos_offset: usize,
) ![]f32 {
    const out = try allocator.alloc(f32, n_heads * head_dim);
    @memset(out, 0.0);

    const valid_kv = @min(kv_len, q_pos_offset + 1);
    if (valid_kv == 0) return out;

    const group_size = n_heads / n_kv_heads;
    const scale: f64 = 1.0 / @sqrt(@as(f64, @floatFromInt(head_dim)));
    const scores = try allocator.alloc(f64, valid_kv);
    defer allocator.free(scores);

    for (0..n_heads) |h| {
        const kvh = h / group_size;
        const q_row = q[h * head_dim ..][0..head_dim];

        var max_score: f64 = -std.math.inf(f64);
        for (0..valid_kv) |kp| {
            const k_row = k_cache[(kp * n_kv_heads + kvh) * head_dim ..][0..head_dim];
            var dot: f64 = 0.0;
            for (0..head_dim) |d| {
                dot += @as(f64, q_row[d]) * @as(f64, k_row[d]);
            }
            const s = dot * scale;
            scores[kp] = s;
            if (s > max_score) max_score = s;
        }

        var sum_exp: f64 = 0.0;
        for (scores) |*s| {
            const w = @exp(s.* - max_score);
            s.* = w;
            sum_exp += w;
        }

        const inv_sum = if (sum_exp > 0.0) 1.0 / sum_exp else 0.0;
        const out_row = out[h * head_dim ..][0..head_dim];
        for (0..head_dim) |d| {
            var acc: f64 = 0.0;
            for (0..valid_kv) |kp| {
                const v_val = v_cache[(kp * n_kv_heads + kvh) * head_dim + d];
                acc += (scores[kp] * inv_sum) * @as(f64, v_val);
            }
            out_row[d] = @floatCast(acc);
        }
    }
    return out;
}

test "Split-K FlashDecoding numerical parity (FP32 & INT8 KV across GQA 9:3, 15:5, 32:32 and kv_len 256..8192)" {
    const allocator = testing.allocator;

    var device = try Device.initDefault();
    defer device.deinit();
    var kernels = try PhotonKernelLib.init(&device);
    defer kernels.deinit();

    const Geom = struct {
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
    };
    const geoms = [_]Geom{
        .{ .n_heads = 9, .n_kv_heads = 3, .head_dim = 64 }, // SmolLM2-135M
        .{ .n_heads = 15, .n_kv_heads = 5, .head_dim = 64 }, // SmolLM2-360M
        .{ .n_heads = 32, .n_kv_heads = 32, .head_dim = 64 }, // SmolLM2-1.7B
    };
    const kv_lens = [_]usize{ 256, 512, 2048, 8192 };

    for (geoms, 0..) |g, gi| {
        const q_elems = g.n_heads * g.head_dim;
        const kv_dim = g.n_kv_heads * g.head_dim;
        const max_splits = metal.SPLITK_MAX_SPLITS;

        const q_host = try allocator.alloc(f32, q_elems);
        defer allocator.free(q_host);
        fillDeterministic(q_host, 0x5110_0001 + gi * 100, 0.35);

        const max_kv: usize = 8192;
        const k_host = try allocator.alloc(f32, max_kv * kv_dim);
        defer allocator.free(k_host);
        const v_host = try allocator.alloc(f32, max_kv * kv_dim);
        defer allocator.free(v_host);
        fillDeterministic(k_host, 0x5110_0002 + gi * 100, 0.35);
        fillDeterministic(v_host, 0x5110_0003 + gi * 100, 0.35);

        var q_buf = try device.allocShared(q_elems * @sizeOf(f32));
        defer q_buf.deinit();
        try q_buf.writeSlice(f32, q_host);

        var k_f32_buf = try device.allocShared(max_kv * kv_dim * @sizeOf(f32));
        defer k_f32_buf.deinit();
        try k_f32_buf.writeSlice(f32, k_host);

        var v_f32_buf = try device.allocShared(max_kv * kv_dim * @sizeOf(f32));
        defer v_f32_buf.deinit();
        try v_f32_buf.writeSlice(f32, v_host);

        // Quantize full KV buffer into INT8 on GPU once via `kv_cache_append_i8_f32`.
        var k_i8_buf = try device.allocPrivate(max_kv * kv_dim);
        defer k_i8_buf.deinit();
        var v_i8_buf = try device.allocPrivate(max_kv * kv_dim);
        defer v_i8_buf.deinit();
        var k_scales_buf = try device.allocPrivate(max_kv * g.n_kv_heads * @sizeOf(f32));
        defer k_scales_buf.deinit();
        var v_scales_buf = try device.allocPrivate(max_kv * g.n_kv_heads * @sizeOf(f32));
        defer v_scales_buf.deinit();

        {
            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoder();
            try kernels.encodeKvCacheAppendI8(
                &enc,
                BufferSlice.whole(&k_f32_buf),
                BufferSlice.whole(&v_f32_buf),
                BufferSlice.whole(&k_i8_buf),
                BufferSlice.whole(&v_i8_buf),
                BufferSlice.whole(&k_scales_buf),
                BufferSlice.whole(&v_scales_buf),
                max_kv,
                g.n_kv_heads,
                g.head_dim,
                0,
                max_kv,
            );
            enc.end();
            _ = try cmd.commitAndWait(null, "splitk_test_quantize_kv");
        }

        var partial_max_buf = try device.allocPrivate(g.n_heads * max_splits * @sizeOf(f32));
        defer partial_max_buf.deinit();
        var partial_sum_buf = try device.allocPrivate(g.n_heads * max_splits * @sizeOf(f32));
        defer partial_sum_buf.deinit();
        var partial_out_buf = try device.allocPrivate(g.n_heads * max_splits * g.head_dim * @sizeOf(f32));
        defer partial_out_buf.deinit();
        const splitk = SplitKScratchBuffers{
            .partial_max = BufferSlice.whole(&partial_max_buf),
            .partial_sum = BufferSlice.whole(&partial_sum_buf),
            .partial_out = BufferSlice.whole(&partial_out_buf),
            .max_splits = max_splits,
        };

        var out_single_f32 = try device.allocShared(q_elems * @sizeOf(f32));
        defer out_single_f32.deinit();
        var out_split_f32 = try device.allocShared(q_elems * @sizeOf(f32));
        defer out_split_f32.deinit();
        var out_single_i8 = try device.allocShared(q_elems * @sizeOf(f32));
        defer out_single_i8.deinit();
        var out_split_i8 = try device.allocShared(q_elems * @sizeOf(f32));
        defer out_split_i8.deinit();

        for (kv_lens) |kv_len| {
            const q_pos = kv_len - 1;
            const num_splits: usize = if (kv_len < metal.SPLITK_MIN_KV_LEN)
                4 // explicitly exercise Split-K at kv_len=256 as well
            else
                PhotonKernelLib.splitKNumSplits(kv_len, g.n_heads, max_splits);

            {
                var cmd = try device.beginCommandBuffer();
                defer cmd.deinit();
                var enc = try cmd.beginComputeEncoderConcurrent();
                try kernels.encodeCausalSdpa(
                    &enc,
                    BufferSlice.whole(&q_buf),
                    BufferSlice.whole(&k_f32_buf),
                    BufferSlice.whole(&v_f32_buf),
                    BufferSlice.whole(&out_single_f32),
                    1,
                    kv_len,
                    g.n_heads,
                    g.n_kv_heads,
                    g.head_dim,
                    q_pos,
                );
                try kernels.encodeCausalSdpaSplitK(
                    &enc,
                    BufferSlice.whole(&q_buf),
                    BufferSlice.whole(&k_f32_buf),
                    BufferSlice.whole(&v_f32_buf),
                    splitk,
                    BufferSlice.whole(&out_split_f32),
                    kv_len,
                    g.n_heads,
                    g.n_kv_heads,
                    g.head_dim,
                    q_pos,
                    num_splits,
                );
                enc.memoryBarrier();
                try kernels.encodeCausalSdpaKvI8(
                    &enc,
                    BufferSlice.whole(&q_buf),
                    BufferSlice.whole(&k_i8_buf),
                    BufferSlice.whole(&v_i8_buf),
                    BufferSlice.whole(&k_scales_buf),
                    BufferSlice.whole(&v_scales_buf),
                    BufferSlice.whole(&out_single_i8),
                    1,
                    kv_len,
                    g.n_heads,
                    g.n_kv_heads,
                    g.head_dim,
                    q_pos,
                );
                try kernels.encodeCausalSdpaSplitKKvI8(
                    &enc,
                    BufferSlice.whole(&q_buf),
                    BufferSlice.whole(&k_i8_buf),
                    BufferSlice.whole(&v_i8_buf),
                    BufferSlice.whole(&k_scales_buf),
                    BufferSlice.whole(&v_scales_buf),
                    splitk,
                    BufferSlice.whole(&out_split_i8),
                    kv_len,
                    g.n_heads,
                    g.n_kv_heads,
                    g.head_dim,
                    q_pos,
                    num_splits,
                );
                enc.end();
                _ = try cmd.commitAndWait(null, "splitk_parity_pair");
            }

            const cpu_ref = try cpuSdpaSingleQRef(
                allocator,
                q_host,
                k_host[0 .. kv_len * kv_dim],
                v_host[0 .. kv_len * kv_dim],
                kv_len,
                g.n_heads,
                g.n_kv_heads,
                g.head_dim,
                q_pos,
            );
            defer allocator.free(cpu_ref);

            const s_f32 = try out_single_f32.asSliceConst(f32);
            const k_f32 = try out_split_f32.asSliceConst(f32);
            const s_i8 = try out_single_i8.asSliceConst(f32);
            const k_i8 = try out_split_i8.asSliceConst(f32);

            // FP32 Split-K vs single-pass SDPA & CPU f64 reference <= 1e-5
            try testing.expect(maxAbsDiff(s_f32, k_f32) <= 1e-5);
            try testing.expect(maxAbsDiff(cpu_ref, k_f32) <= 1e-5);

            // INT8 KV Split-K vs single-pass INT8 KV SDPA <= 1e-5, and vs FP32 CPU reference <= 5e-4
            try testing.expect(maxAbsDiff(s_i8, k_i8) <= 1e-5);
            try testing.expect(maxAbsDiff(cpu_ref, k_i8) <= 5e-4);
        }
    }

    try testing.expectEqual(@as(usize, 0), device.accounting.live_buffer_count);
}

test "Split-K FlashDecoding edge cases (empty splits, NaN future causal bound, head_dim > 256, >64 splits)" {
    const allocator = testing.allocator;

    var device = try Device.initDefault();
    defer device.deinit();
    var kernels = try PhotonKernelLib.init(&device);
    defer kernels.deinit();

    // Case A: q_pos_offset = 0 with kv_len = 512, num_splits = 16 -> splits 1..15 empty, future KV = NaN
    {
        const n_heads: usize = 9;
        const n_kv_heads: usize = 3;
        const head_dim: usize = 64;
        const kv_len: usize = 512;
        const num_splits: usize = 16;

        const q_host = try allocator.alloc(f32, n_heads * head_dim);
        defer allocator.free(q_host);
        const k_host = try allocator.alloc(f32, kv_len * n_kv_heads * head_dim);
        defer allocator.free(k_host);
        const v_host = try allocator.alloc(f32, kv_len * n_kv_heads * head_dim);
        defer allocator.free(v_host);

        fillDeterministic(q_host, 9001, 0.5);
        @memset(k_host, std.math.nan(f32));
        @memset(v_host, std.math.nan(f32));
        fillDeterministic(k_host[0 .. n_kv_heads * head_dim], 9002, 0.5);
        fillDeterministic(v_host[0 .. n_kv_heads * head_dim], 9003, 0.5);

        var q_buf = try device.allocShared(q_host.len * @sizeOf(f32));
        defer q_buf.deinit();
        try q_buf.writeSlice(f32, q_host);
        var k_buf = try device.allocShared(k_host.len * @sizeOf(f32));
        defer k_buf.deinit();
        try k_buf.writeSlice(f32, k_host);
        var v_buf = try device.allocShared(v_host.len * @sizeOf(f32));
        defer v_buf.deinit();
        try v_buf.writeSlice(f32, v_host);

        var p_max = try device.allocPrivate(n_heads * num_splits * @sizeOf(f32));
        defer p_max.deinit();
        var p_sum = try device.allocPrivate(n_heads * num_splits * @sizeOf(f32));
        defer p_sum.deinit();
        var p_out = try device.allocPrivate(n_heads * num_splits * head_dim * @sizeOf(f32));
        defer p_out.deinit();
        var out_buf = try device.allocShared(q_host.len * @sizeOf(f32));
        defer out_buf.deinit();

        var cmd = try device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoderConcurrent();
        try kernels.encodeCausalSdpaSplitK(
            &enc,
            BufferSlice.whole(&q_buf),
            BufferSlice.whole(&k_buf),
            BufferSlice.whole(&v_buf),
            .{
                .partial_max = BufferSlice.whole(&p_max),
                .partial_sum = BufferSlice.whole(&p_sum),
                .partial_out = BufferSlice.whole(&p_out),
                .max_splits = num_splits,
            },
            BufferSlice.whole(&out_buf),
            kv_len,
            n_heads,
            n_kv_heads,
            head_dim,
            0, // valid_kv == 1!
            num_splits,
        );
        enc.end();
        _ = try cmd.commitAndWait(null, "splitk_empty_splits_nan_future");

        const got = try out_buf.asSliceConst(f32);
        const group_size = n_heads / n_kv_heads;
        for (0..n_heads) |h| {
            const kvh = h / group_size;
            const expected_v = v_host[kvh * head_dim ..][0..head_dim];
            const actual_v = got[h * head_dim ..][0..head_dim];
            for (actual_v) |val| try testing.expect(std.math.isFinite(val));
            try testing.expect(maxAbsDiff(expected_v, actual_v) <= 1e-6);
        }
    }

    // Case B: head_dim = 288 (> 256 fallback) AND num_splits = 72 (> 64 tg_w fallback)
    {
        const n_heads: usize = 4;
        const n_kv_heads: usize = 2;
        const head_dim: usize = 288;
        const kv_len: usize = 512;
        const num_splits: usize = 72;

        const q_host = try allocator.alloc(f32, n_heads * head_dim);
        defer allocator.free(q_host);
        const k_host = try allocator.alloc(f32, kv_len * n_kv_heads * head_dim);
        defer allocator.free(k_host);
        const v_host = try allocator.alloc(f32, kv_len * n_kv_heads * head_dim);
        defer allocator.free(v_host);
        fillDeterministic(q_host, 9101, 0.25);
        fillDeterministic(k_host, 9102, 0.25);
        fillDeterministic(v_host, 9103, 0.25);

        var q_buf = try device.allocShared(q_host.len * @sizeOf(f32));
        defer q_buf.deinit();
        try q_buf.writeSlice(f32, q_host);
        var k_buf = try device.allocShared(k_host.len * @sizeOf(f32));
        defer k_buf.deinit();
        try k_buf.writeSlice(f32, k_host);
        var v_buf = try device.allocShared(v_host.len * @sizeOf(f32));
        defer v_buf.deinit();
        try v_buf.writeSlice(f32, v_host);

        var k_i8_buf = try device.allocPrivate(kv_len * n_kv_heads * head_dim);
        defer k_i8_buf.deinit();
        var v_i8_buf = try device.allocPrivate(kv_len * n_kv_heads * head_dim);
        defer v_i8_buf.deinit();
        var ks_buf = try device.allocPrivate(kv_len * n_kv_heads * @sizeOf(f32));
        defer ks_buf.deinit();
        var vs_buf = try device.allocPrivate(kv_len * n_kv_heads * @sizeOf(f32));
        defer vs_buf.deinit();

        var p_max = try device.allocPrivate(n_heads * num_splits * @sizeOf(f32));
        defer p_max.deinit();
        var p_sum = try device.allocPrivate(n_heads * num_splits * @sizeOf(f32));
        defer p_sum.deinit();
        var p_out = try device.allocPrivate(n_heads * num_splits * head_dim * @sizeOf(f32));
        defer p_out.deinit();
        const splitk = SplitKScratchBuffers{
            .partial_max = BufferSlice.whole(&p_max),
            .partial_sum = BufferSlice.whole(&p_sum),
            .partial_out = BufferSlice.whole(&p_out),
            .max_splits = num_splits,
        };

        var out_f32 = try device.allocShared(q_host.len * @sizeOf(f32));
        defer out_f32.deinit();
        var out_i8 = try device.allocShared(q_host.len * @sizeOf(f32));
        defer out_i8.deinit();
        var out_i8_single = try device.allocShared(q_host.len * @sizeOf(f32));
        defer out_i8_single.deinit();

        var cmd = try device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoderConcurrent();
        try kernels.encodeKvCacheAppendI8(
            &enc,
            BufferSlice.whole(&k_buf),
            BufferSlice.whole(&v_buf),
            BufferSlice.whole(&k_i8_buf),
            BufferSlice.whole(&v_i8_buf),
            BufferSlice.whole(&ks_buf),
            BufferSlice.whole(&vs_buf),
            kv_len,
            n_kv_heads,
            head_dim,
            0,
            kv_len,
        );
        enc.memoryBarrier();
        try kernels.encodeCausalSdpaSplitK(
            &enc,
            BufferSlice.whole(&q_buf),
            BufferSlice.whole(&k_buf),
            BufferSlice.whole(&v_buf),
            splitk,
            BufferSlice.whole(&out_f32),
            kv_len,
            n_heads,
            n_kv_heads,
            head_dim,
            kv_len - 1,
            num_splits,
        );
        enc.memoryBarrier();
        try kernels.encodeCausalSdpaKvI8(
            &enc,
            BufferSlice.whole(&q_buf),
            BufferSlice.whole(&k_i8_buf),
            BufferSlice.whole(&v_i8_buf),
            BufferSlice.whole(&ks_buf),
            BufferSlice.whole(&vs_buf),
            BufferSlice.whole(&out_i8_single),
            1,
            kv_len,
            n_heads,
            n_kv_heads,
            head_dim,
            kv_len - 1,
        );
        try kernels.encodeCausalSdpaSplitKKvI8(
            &enc,
            BufferSlice.whole(&q_buf),
            BufferSlice.whole(&k_i8_buf),
            BufferSlice.whole(&v_i8_buf),
            BufferSlice.whole(&ks_buf),
            BufferSlice.whole(&vs_buf),
            splitk,
            BufferSlice.whole(&out_i8),
            kv_len,
            n_heads,
            n_kv_heads,
            head_dim,
            kv_len - 1,
            num_splits,
        );
        enc.end();
        _ = try cmd.commitAndWait(null, "splitk_large_hd_and_splits");

        const cpu_ref = try cpuSdpaSingleQRef(allocator, q_host, k_host, v_host, kv_len, n_heads, n_kv_heads, head_dim, kv_len - 1);
        defer allocator.free(cpu_ref);

        try testing.expect(maxAbsDiff(cpu_ref, try out_f32.asSliceConst(f32)) <= 1e-5);
        try testing.expect(maxAbsDiff(try out_i8_single.asSliceConst(f32), try out_i8.asSliceConst(f32)) <= 1e-5);
        try testing.expect(maxAbsDiff(cpu_ref, try out_i8.asSliceConst(f32)) <= 5e-4);
    }

    try testing.expectEqual(@as(usize, 0), device.accounting.live_buffer_count);
}

test "Exact receptive-tail SWA + Lightning Indexer recall prefill CPU-vs-Metal parity (prompt >> N*W+1)" {
    const allocator = testing.allocator;

    // N=2, W=16 -> receptive_len = 33; prompts 80 & 115 force tail_tok_start > 0 AND compact recall!
    var cfg = try photon.PhotonConfig.initLevels(&.{ 4, 4 }, &.{ 2, 2 }, .{
        .vocab_size = 64,
        .d_0_enc = 16,
        .d_model = 32,
        .d_ff = 64,
        .n_heads = 4,
        .n_kv_heads = 2,
        .head_dim = 8,
        .n_layers = 2,
        .level1_chunker_type = .rmsnorm_linear,
        .local_swa_window = 16,
        .sparse_recall_top_k = 4,
        .lightning_indexer_dim = 16,
        .lightning_indexer_heads = 4,
    });
    cfg.d_0_dec = 32;

    var cpu_weights = try reference.initSyntheticWeights(allocator, cfg, 0x7A11_0001);
    defer cpu_weights.deinit();

    var device = try Device.initDefault();
    defer device.deinit();
    var kernels = try PhotonKernelLib.init(&device);
    defer kernels.deinit();

    for ([_]usize{ 80, 115 }) |plen| {
        const prompt = try reference.generateTokens(allocator, cfg.vocab_size, plen, 0x7A11_1000 + plen);
        defer allocator.free(prompt);

        const max_ctx = plen + 32;
        const scfg = generation.SessionConfig{
            .mode = .rec_gen,
            .max_context_tokens = max_ctx,
            .ignore_eos = true,
            .retain_encoder_for_multiturn = true,
            .sparse_recall_top_k_override = 4,
            .sampling = .{ .mode = .greedy },
        };

        var cpu_sess = try generation.GenerationSession.init(allocator, &cpu_weights, scfg);
        defer cpu_sess.deinit();
        try generation.runPrefill(&cpu_sess, prompt);
        _ = cpu_sess.releaseLowerEncoders();

        var gpu_weights = try MetalPhotonWeights.uploadFromPhotonWeights(allocator, &device, &cpu_weights, .{});
        defer gpu_weights.deinit();
        var gpu_sess = try MetalSession.init(allocator, &device, &kernels, &gpu_weights, scfg);
        defer gpu_sess.deinit();
        try gpu_sess.prefill(prompt);
        _ = gpu_sess.releaseLowerEncodersAndWeights(&gpu_weights);

        const prefill_diff = maxAbsDiff(try cpu_sess.nextLogits(), try gpu_sess.nextLogits());
        try testing.expect(prefill_diff <= 1e-4);

        // Step 20 decode tokens (crossing both C_1=4 and B=16 boundaries + triggering recall rematerialization)
        for (0..20) |_| {
            const c_step = try generation.stepToken(&cpu_sess);
            const g_step = try gpu_sess.stepToken();
            try testing.expectEqual(c_step.token, g_step.token);
            const step_diff = maxAbsDiff(try cpu_sess.nextLogits(), try gpu_sess.nextLogits());
            try testing.expect(step_diff <= 1e-4);
        }

        try testing.expectEqual(@as(u64, 0), gpu_sess.gpu_stats.lower_encoder_decode_dispatches);
    }

    try testing.expectEqual(@as(usize, 0), device.accounting.live_buffer_count);
}

test "SmolPHOTON RecGen (W=128, kv-i8, K=4, lower release) 32K & 64K long-context smoke, Split-K activation & O(T/16)/O(1) scaling" {
    const allocator = testing.allocator;

    var cfg = try photon.PhotonConfig.initLevels(&.{ 4, 4 }, &.{ 2, 2 }, .{
        .vocab_size = 256,
        .d_0_enc = 32,
        .d_model = 64,
        .d_ff = 128,
        .n_heads = 4,
        .n_kv_heads = 2,
        .head_dim = 16,
        .n_layers = 2,
        .level1_chunker_type = .rmsnorm_linear,
        .local_swa_window = 128,
        .sparse_recall_top_k = 4,
        .lightning_indexer_dim = 32,
        .lightning_indexer_heads = 4,
    });
    cfg.d_0_dec = 64;

    var cpu_weights = try reference.initSyntheticWeights(allocator, cfg, 0x64C7_0001);
    defer cpu_weights.deinit();

    var device = try Device.initDefault();
    defer device.deinit();
    var kernels = try PhotonKernelLib.init(&device);
    defer kernels.deinit();
    var int8 = try Int8KernelLib.init(&device);
    defer int8.deinit();

    const full_prompt = try reference.generateTokens(allocator, cfg.vocab_size, 65472, 0x64C7_0002);
    defer allocator.free(full_prompt);

    const RunSummary = struct {
        enc_top_len: usize,
        enc_kv_alloc: u64,
        lower_enc_alloc: u64,
        dec_kv_alloc: u64,
        swa_alloc: u64,
        recall_alloc: u64,
        idx_alloc: u64,
        splitk_dispatches: u64,
        lower_dispatches: u64,
    };

    var summaries: [2]RunSummary = undefined;
    const specs = [_]struct { max_seq: usize, prompt_len: usize }{
        .{ .max_seq = 32768, .prompt_len = 32704 },
        .{ .max_seq = 65536, .prompt_len = 65472 },
    };

    for (specs, 0..) |sp, idx| {
        const live_before = device.accounting.live_buffer_count;
        {
            var gpu_weights = try MetalPhotonWeights.uploadFromPhotonWeights(allocator, &device, &cpu_weights, .{
                .precision = .i8_row_f16,
            });
            defer gpu_weights.deinit();

            var sess = try MetalSession.initWithKvPrecision(
                allocator,
                &device,
                &kernels,
                &int8,
                &gpu_weights,
                .{
                    .mode = .rec_gen,
                    .max_context_tokens = sp.max_seq,
                    .ignore_eos = true,
                    .retain_encoder_for_multiturn = true,
                    .sparse_recall_top_k_override = 4,
                    .sampling = .{ .mode = .greedy },
                },
                .i8,
            );
            defer sess.deinit();

            try sess.prefill(full_prompt[0..sp.prompt_len]);
            const rel = sess.releaseLowerEncodersAndWeights(&gpu_weights);
            try testing.expect(rel.totalAllocatedBytesReleased() > 0);

            // Decode 32 tokens = 2 meta-context rollovers -> enc[2] executes q_len==1 at kv_len=2045..4094 >= 512 (Split-K!)
            for (0..32) |_| {
                _ = try sess.stepToken();
                const logits = try sess.nextLogits();
                for (logits) |v| try testing.expect(std.math.isFinite(v));
            }

            const mem = sess.memoryReport();
            summaries[idx] = .{
                .enc_top_len = sess.encoderKvLen(1),
                .enc_kv_alloc = mem.enc_kv_allocated_bytes,
                .lower_enc_alloc = mem.lower_enc_kv_allocated_bytes,
                .dec_kv_alloc = mem.dec_kv_allocated_bytes,
                .swa_alloc = sess.swaKvAllocatedBytes(),
                .recall_alloc = sess.recallKvAllocatedBytes(),
                .idx_alloc = sess.indexerKvAllocatedBytes(),
                .splitk_dispatches = sess.gpu_stats.splitk_sdpa_dispatches,
                .lower_dispatches = sess.gpu_stats.lower_encoder_decode_dispatches,
            };
        }
        try testing.expectEqual(live_before, device.accounting.live_buffer_count);
    }

    // Verify O(T/16) top-level encoder KV scaling (32704+32)/16 = 2046 vs (65472+32)/16 = 4094
    try testing.expectEqual(@as(usize, (32704 + 32) / 16), summaries[0].enc_top_len);
    try testing.expectEqual(@as(usize, (65472 + 32) / 16), summaries[1].enc_top_len);
    try testing.expectEqual(@as(u64, 0), summaries[0].lower_enc_alloc);
    try testing.expectEqual(@as(u64, 0), summaries[1].lower_enc_alloc);

    // Verify dec_kv, swa_ring, recall_kv stay strictly O(1) from 32K -> 64K
    try testing.expectEqual(summaries[0].dec_kv_alloc, summaries[1].dec_kv_alloc);
    try testing.expectEqual(summaries[0].swa_alloc, summaries[1].swa_alloc);
    try testing.expectEqual(summaries[0].recall_alloc, summaries[1].recall_alloc);
    try testing.expect(summaries[1].enc_kv_alloc >= summaries[0].enc_kv_alloc);
    try testing.expect(summaries[1].idx_alloc >= summaries[0].idx_alloc);

    // Verify Split-K FlashDecoding actually activated in enc[2] decode AND 0 lower-encoder dispatches
    try testing.expect(summaries[0].splitk_dispatches > 0);
    try testing.expect(summaries[1].splitk_dispatches > 0);
    try testing.expectEqual(@as(u64, 0), summaries[0].lower_dispatches);
    try testing.expectEqual(@as(u64, 0), summaries[1].lower_dispatches);
    try testing.expectEqual(@as(usize, 0), device.accounting.live_buffer_count);
}

test "tiled FlashAttention-2 INT8 KV prefill SDPA matches CPU reference across GQA and incremental offsets" {
    const allocator = testing.allocator;

    var device = try Device.initDefault();
    defer device.deinit();
    var kernels = try PhotonKernelLib.init(&device);
    defer kernels.deinit();

    const Case = struct {
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        q_len: usize,
        q_pos_offset: usize,
        kv_len: usize,
    };
    const cases = [_]Case{
        .{ .n_heads = 9, .n_kv_heads = 3, .head_dim = 64, .q_len = 13, .q_pos_offset = 0, .kv_len = 13 },
        .{ .n_heads = 9, .n_kv_heads = 3, .head_dim = 64, .q_len = 37, .q_pos_offset = 128, .kv_len = 165 },
        .{ .n_heads = 15, .n_kv_heads = 5, .head_dim = 64, .q_len = 64, .q_pos_offset = 96, .kv_len = 160 },
        .{ .n_heads = 32, .n_kv_heads = 32, .head_dim = 64, .q_len = 24, .q_pos_offset = 200, .kv_len = 224 },
    };

    for (cases, 0..) |c, ci| {
        const live_before = device.accounting.live_buffer_count;
        var prng = std.Random.DefaultPrng.init(0xF1A5_0001 + @as(u64, ci) * 31337);
        const rng = prng.random();

        const q_host = try allocator.alloc(f32, c.q_len * c.n_heads * c.head_dim);
        defer allocator.free(q_host);
        const k_host = try allocator.alloc(f32, c.kv_len * c.n_kv_heads * c.head_dim);
        defer allocator.free(k_host);
        const v_host = try allocator.alloc(f32, c.kv_len * c.n_kv_heads * c.head_dim);
        defer allocator.free(v_host);
        for (q_host) |*x| x.* = (rng.float(f32) * 2.0 - 1.0) * 0.45;
        for (k_host) |*x| x.* = (rng.float(f32) * 2.0 - 1.0) * 0.45;
        for (v_host) |*x| x.* = (rng.float(f32) * 2.0 - 1.0) * 0.45;

        const out_ref = try allocator.alloc(f32, c.q_len * c.n_heads * c.head_dim);
        defer allocator.free(out_ref);
        const scale: f64 = 1.0 / @sqrt(@as(f64, @floatFromInt(c.head_dim)));
        const group_size = c.n_heads / c.n_kv_heads;
        for (0..c.q_len) |qi| {
            const valid_kv = @min(c.kv_len, c.q_pos_offset + qi + 1);
            for (0..c.n_heads) |h| {
                const kvh = h / group_size;
                const q_row = q_host[(qi * c.n_heads + h) * c.head_dim ..][0..c.head_dim];
                var max_s: f64 = -std.math.inf(f64);
                const scores = try allocator.alloc(f64, valid_kv);
                defer allocator.free(scores);
                for (0..valid_kv) |kp| {
                    const k_row = k_host[(kp * c.n_kv_heads + kvh) * c.head_dim ..][0..c.head_dim];
                    var dot: f64 = 0.0;
                    for (0..c.head_dim) |d| dot += @as(f64, q_row[d]) * @as(f64, k_row[d]);
                    scores[kp] = dot * scale;
                    if (scores[kp] > max_s) max_s = scores[kp];
                }
                var sum_e: f64 = 0.0;
                for (scores) |*s| {
                    s.* = @exp(s.* - max_s);
                    sum_e += s.*;
                }
                const out_row = out_ref[(qi * c.n_heads + h) * c.head_dim ..][0..c.head_dim];
                @memset(out_row, 0.0);
                for (0..valid_kv) |kp| {
                    const w = scores[kp] / sum_e;
                    const v_row = v_host[(kp * c.n_kv_heads + kvh) * c.head_dim ..][0..c.head_dim];
                    for (0..c.head_dim) |d| out_row[d] += @floatCast(w * @as(f64, v_row[d]));
                }
            }
        }

        {
            var q_buf = try device.allocShared(q_host.len * @sizeOf(f32));
            defer q_buf.deinit();
            var k_f32 = try device.allocShared(k_host.len * @sizeOf(f32));
            defer k_f32.deinit();
            var v_f32 = try device.allocShared(v_host.len * @sizeOf(f32));
            defer v_f32.deinit();
            var k_i8 = try device.allocShared(k_host.len * @sizeOf(i8));
            defer k_i8.deinit();
            var v_i8 = try device.allocShared(v_host.len * @sizeOf(i8));
            defer v_i8.deinit();
            var k_sc = try device.allocShared(c.kv_len * c.n_kv_heads * @sizeOf(f32));
            defer k_sc.deinit();
            var v_sc = try device.allocShared(c.kv_len * c.n_kv_heads * @sizeOf(f32));
            defer v_sc.deinit();
            var out_buf = try device.allocShared(q_host.len * @sizeOf(f32));
            defer out_buf.deinit();

            try q_buf.writeSlice(f32, q_host);
            try k_f32.writeSlice(f32, k_host);
            try v_f32.writeSlice(f32, v_host);

            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            {
                var enc = try cmd.beginComputeEncoderConcurrent();
                errdefer enc.end();
                try kernels.encodeKvCacheAppendI8(
                    &enc,
                    BufferSlice.whole(&k_f32),
                    BufferSlice.whole(&v_f32),
                    BufferSlice.whole(&k_i8),
                    BufferSlice.whole(&v_i8),
                    BufferSlice.whole(&k_sc),
                    BufferSlice.whole(&v_sc),
                    c.kv_len,
                    c.n_kv_heads,
                    c.head_dim,
                    0,
                    c.kv_len,
                );
                enc.memoryBarrier();
                try kernels.encodeCausalSdpaKvI8(
                    &enc,
                    BufferSlice.whole(&q_buf),
                    BufferSlice.whole(&k_i8),
                    BufferSlice.whole(&v_i8),
                    BufferSlice.whole(&k_sc),
                    BufferSlice.whole(&v_sc),
                    BufferSlice.whole(&out_buf),
                    c.q_len,
                    c.kv_len,
                    c.n_heads,
                    c.n_kv_heads,
                    c.head_dim,
                    c.q_pos_offset,
                );
                enc.memoryBarrier();
                enc.end();
            }
            _ = try cmd.commitAndWait(null, "test_tiled_prefill_kv_i8");

            // Exact FP64 CPU reference over the dequantized INT8 KV (proves kernel math <= 1e-5).
            const k_q = try k_i8.asSliceConst(i8);
            const v_q = try v_i8.asSliceConst(i8);
            const ks_s = try k_sc.asSliceConst(f32);
            const vs_s = try v_sc.asSliceConst(f32);
            const out_deq_ref = try allocator.alloc(f32, c.q_len * c.n_heads * c.head_dim);
            defer allocator.free(out_deq_ref);
            for (0..c.q_len) |qi| {
                const valid_kv = @min(c.kv_len, c.q_pos_offset + qi + 1);
                for (0..c.n_heads) |h| {
                    const kvh = h / group_size;
                    const q_row = q_host[(qi * c.n_heads + h) * c.head_dim ..][0..c.head_dim];
                    var max_s: f64 = -std.math.inf(f64);
                    const scores = try allocator.alloc(f64, valid_kv);
                    defer allocator.free(scores);
                    for (0..valid_kv) |kp| {
                        const k_row = k_q[(kp * c.n_kv_heads + kvh) * c.head_dim ..][0..c.head_dim];
                        const ks: f64 = ks_s[kp * c.n_kv_heads + kvh];
                        var dot: f64 = 0.0;
                        for (0..c.head_dim) |d| dot += @as(f64, q_row[d]) * (@as(f64, @floatFromInt(k_row[d])) * ks);
                        scores[kp] = dot * scale;
                        if (scores[kp] > max_s) max_s = scores[kp];
                    }
                    var sum_e: f64 = 0.0;
                    for (scores) |*s| {
                        s.* = @exp(s.* - max_s);
                        sum_e += s.*;
                    }
                    const out_row = out_deq_ref[(qi * c.n_heads + h) * c.head_dim ..][0..c.head_dim];
                    @memset(out_row, 0.0);
                    for (0..valid_kv) |kp| {
                        const w = scores[kp] / sum_e;
                        const v_row = v_q[(kp * c.n_kv_heads + kvh) * c.head_dim ..][0..c.head_dim];
                        const vs: f64 = vs_s[kp * c.n_kv_heads + kvh];
                        for (0..c.head_dim) |d| out_row[d] += @floatCast(w * (@as(f64, @floatFromInt(v_row[d])) * vs));
                    }
                }
            }

            const got = try out_buf.asSliceConst(f32);
            const err_exact = maxAbsDiff(got, out_deq_ref);
            try testing.expect(err_exact <= 1e-5);

            const err_vs_f32 = maxAbsDiff(got, out_ref);
            // At q_pos_offset==0, token 0 has valid_kv=1 (no averaging: single-element INT8 step <= 0.45/254 = 1.77e-3).
            const f32_tol: f64 = if (c.q_pos_offset == 0) 2.5e-3 else 5e-4;
            try testing.expect(err_vs_f32 <= f32_tol);
        }
        try testing.expectEqual(live_before, device.accounting.live_buffer_count);
    }
    try testing.expectEqual(@as(usize, 0), device.accounting.live_buffer_count);
}

test "tiled FlashAttention-2 FP32 prefill SDPA matches CPU reference across GQA and incremental offsets" {
    const allocator = testing.allocator;

    var device = try Device.initDefault();
    defer device.deinit();
    var kernels = try PhotonKernelLib.init(&device);
    defer kernels.deinit();

    const Case = struct {
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        q_len: usize,
        q_pos_offset: usize,
        kv_len: usize,
    };
    const cases = [_]Case{
        .{ .n_heads = 9, .n_kv_heads = 3, .head_dim = 64, .q_len = 37, .q_pos_offset = 128, .kv_len = 165 },
        .{ .n_heads = 15, .n_kv_heads = 5, .head_dim = 64, .q_len = 64, .q_pos_offset = 192, .kv_len = 256 },
        .{ .n_heads = 32, .n_kv_heads = 32, .head_dim = 64, .q_len = 24, .q_pos_offset = 200, .kv_len = 224 },
    };

    for (cases, 0..) |c, ci| {
        const live_before = device.accounting.live_buffer_count;
        var prng = std.Random.DefaultPrng.init(0xF32A_0001 + @as(u64, ci) * 9973);
        const rng = prng.random();

        const q_host = try allocator.alloc(f32, c.q_len * c.n_heads * c.head_dim);
        defer allocator.free(q_host);
        const k_host = try allocator.alloc(f32, c.kv_len * c.n_kv_heads * c.head_dim);
        defer allocator.free(k_host);
        const v_host = try allocator.alloc(f32, c.kv_len * c.n_kv_heads * c.head_dim);
        defer allocator.free(v_host);
        for (q_host) |*x| x.* = (rng.float(f32) * 2.0 - 1.0) * 0.45;
        for (k_host) |*x| x.* = (rng.float(f32) * 2.0 - 1.0) * 0.45;
        for (v_host) |*x| x.* = (rng.float(f32) * 2.0 - 1.0) * 0.45;

        const out_ref = try allocator.alloc(f32, c.q_len * c.n_heads * c.head_dim);
        defer allocator.free(out_ref);
        const scale: f64 = 1.0 / @sqrt(@as(f64, @floatFromInt(c.head_dim)));
        const group_size = c.n_heads / c.n_kv_heads;
        for (0..c.q_len) |qi| {
            const valid_kv = @min(c.kv_len, c.q_pos_offset + qi + 1);
            for (0..c.n_heads) |h| {
                const kvh = h / group_size;
                const q_row = q_host[(qi * c.n_heads + h) * c.head_dim ..][0..c.head_dim];
                var max_s: f64 = -std.math.inf(f64);
                const scores = try allocator.alloc(f64, valid_kv);
                defer allocator.free(scores);
                for (0..valid_kv) |kp| {
                    const k_row = k_host[(kp * c.n_kv_heads + kvh) * c.head_dim ..][0..c.head_dim];
                    var dot: f64 = 0.0;
                    for (0..c.head_dim) |d| dot += @as(f64, q_row[d]) * @as(f64, k_row[d]);
                    scores[kp] = dot * scale;
                    if (scores[kp] > max_s) max_s = scores[kp];
                }
                var sum_e: f64 = 0.0;
                for (scores) |*s| {
                    s.* = @exp(s.* - max_s);
                    sum_e += s.*;
                }
                const out_row = out_ref[(qi * c.n_heads + h) * c.head_dim ..][0..c.head_dim];
                @memset(out_row, 0.0);
                for (0..valid_kv) |kp| {
                    const w = scores[kp] / sum_e;
                    const v_row = v_host[(kp * c.n_kv_heads + kvh) * c.head_dim ..][0..c.head_dim];
                    for (0..c.head_dim) |d| out_row[d] += @floatCast(w * @as(f64, v_row[d]));
                }
            }
        }

        {
            var q_buf = try device.allocShared(q_host.len * @sizeOf(f32));
            defer q_buf.deinit();
            var k_buf = try device.allocShared(k_host.len * @sizeOf(f32));
            defer k_buf.deinit();
            var v_buf = try device.allocShared(v_host.len * @sizeOf(f32));
            defer v_buf.deinit();
            var out_buf = try device.allocShared(q_host.len * @sizeOf(f32));
            defer out_buf.deinit();
            try q_buf.writeSlice(f32, q_host);
            try k_buf.writeSlice(f32, k_host);
            try v_buf.writeSlice(f32, v_host);

            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoderConcurrent();
            try kernels.encodeCausalSdpa(
                &enc,
                BufferSlice.whole(&q_buf),
                BufferSlice.whole(&k_buf),
                BufferSlice.whole(&v_buf),
                BufferSlice.whole(&out_buf),
                c.q_len,
                c.kv_len,
                c.n_heads,
                c.n_kv_heads,
                c.head_dim,
                c.q_pos_offset,
            );
            enc.end();
            _ = try cmd.commitAndWait(null, "test_tiled_prefill_f32");

            const got = try out_buf.asSliceConst(f32);
            try testing.expect(maxAbsDiff(got, out_ref) <= 1e-5);
        }
        try testing.expectEqual(live_before, device.accounting.live_buffer_count);
    }
    try testing.expectEqual(@as(usize, 0), device.accounting.live_buffer_count);
}

test "Tier 2B: per-token --needle-answer-weight finite-difference vs Metal analytic backward parity (CE + full KL, <= 1.5e-3, 0 leaks)" {
    const allocator = testing.allocator;

    var cfg = try photon.PhotonConfig.initLevels(&.{ 2, 2 }, &.{ 2, 2 }, .{
        .vocab_size = 32,
        .d_0_enc = 16,
        .d_model = 16,
        .d_ff = 32,
        .n_heads = 4,
        .n_kv_heads = 2,
        .head_dim = 4,
        .n_layers = 2,
        .level1_chunker_type = .rmsnorm_linear,
        .local_swa_window = 8,
        .sparse_recall_top_k = 2,
        .lightning_indexer_dim = 8,
        .lightning_indexer_heads = 2,
    });
    cfg.d_0_dec = 16;

    var weights = try reference.initSyntheticWeights(allocator, cfg, 0x72B0_0001);
    defer weights.deinit();

    var device = try Device.initDefault();
    defer device.deinit();
    {
        var train_kernels = try metal.TrainKernelLib.init(&device);
        defer train_kernels.deinit();
        var photon_kernels = try PhotonKernelLib.init(&device);
        defer photon_kernels.deinit();

        const seq_len: usize = 24;
        const batch_size: usize = 2;
        const t0 = try reference.generateTokens(allocator, cfg.vocab_size, seq_len, 0x72B0_1001);
        defer allocator.free(t0);
        const t1 = try reference.generateTokens(allocator, cfg.vocab_size, seq_len, 0x72B0_1002);
        defer allocator.free(t1);
        const batch = [_][]const u32{ t0, t1 };

        // Window 0: single-span answer tokens [18..21); Window 1: 2-span Multi-Needle answer tokens [14..16) & [20..22)
        const needle_tgts = [_]?conversion.metal_distill.NeedleSupervisionTarget{
            .{
                .answer_meta_start = 4,
                .answer_meta_end = 5,
                .needle_block_start = 0,
                .needle_block_end = 0,
                .answer_tok_start = 18,
                .answer_tok_end = 21,
            },
            .{
                .answer_meta_start = 3,
                .answer_meta_end = 3,
                .needle_block_start = 0,
                .needle_block_end = 0,
                .answer_tok_start = 14,
                .answer_tok_end = 16,
                .has_second_span = true,
                .second_span = .{
                    .answer_meta_start = 5,
                    .answer_meta_end = 5,
                    .needle_block_start = 1,
                    .needle_block_end = 1,
                    .answer_tok_start = 20,
                    .answer_tok_end = 22,
                },
            },
        };

        var engine = try conversion.metal_distill.MetalDistillEngine.initWithPrecision(
            allocator,
            &device,
            &train_kernels,
            &photon_kernels,
            null,
            cfg,
            .f32,
        );
        defer engine.deinit();
        try engine.uploadWeights(&weights);

        // Synthetic fixed teacher logits for exact full-vocab weighted CE + KL verification
        const t_logits_host = try allocator.alloc(f32, batch_size * seq_len * cfg.vocab_size);
        defer allocator.free(t_logits_host);
        fillDeterministic(t_logits_host, 0x72B0_2001, 0.8);
        var t_logits_buf = try device.allocShared(t_logits_host.len * @sizeOf(f32));
        defer t_logits_buf.deinit();
        try t_logits_buf.writeSlice(f32, t_logits_host);

        const mask = conversion.calibrate.TrainableMask.phase2FullBackbone(&cfg, true);
        const step_opts = conversion.metal_distill.DistillStepOptions{
            .needle_targets = &needle_tgts,
            .needle_answer_weight = 15.0,
        };

        // Test both pure CE and combined CE + full teacher KL
        const modes = [_]struct {
            lcfg: conversion.calibrate.DistillLossConfig,
            src: conversion.metal_distill.DistillTargetSource,
        }{
            .{
                .lcfg = .{ .lambda_ce = 1.0, .lambda_kl = 0.0, .temperature = 1.0, .loss_cfg = .{ .alpha = 0.0, .stop_grad_target = true } },
                .src = .none,
            },
            .{
                .lcfg = .{ .lambda_ce = 0.5, .lambda_kl = 0.5, .temperature = 2.0, .loss_cfg = .{ .alpha = 0.0, .stop_grad_target = true } },
                .src = .{ .online_teacher_logits = BufferSlice.whole(&t_logits_buf) },
            },
        };

        for (modes) |m| {
            engine.params.zeroAllGrads();
            _ = try engine.forwardBackwardBatchDistillEx(&batch, &mask, m.src, m.lcfg, 0.5, true, step_opts);

            // Check analytic vs central finite-difference gradients across lm_head, dec[1] w_q, dec[1] w_v, conv[1]
            const Probe = struct { w: []f32, g: []const f32, idx: usize };
            const probes = [_]Probe{
                .{ .w = engine.params.w.lm_head.data, .g = engine.params.g.lm_head.data, .idx = 17 },
                .{ .w = engine.params.w.levels[0].decoder.layers[0].w_q.data, .g = engine.params.g.levels[0].decoder.layers[0].w_q.data, .idx = 11 },
                .{ .w = engine.params.w.levels[0].decoder.layers[1].w_v.data, .g = engine.params.g.levels[0].decoder.layers[1].w_v.data, .idx = 5 },
                .{ .w = engine.params.w.levels[0].converter.weight.data, .g = engine.params.g.levels[0].converter.weight.data, .idx = 23 },
            };

            const eps: f32 = 2e-3;
            const use_kl = (m.lcfg.lambda_kl > 0.0);
            const eff_ce: f64 = if (use_kl) m.lcfg.lambda_ce else 1.0;
            const eff_kl: f64 = if (use_kl) m.lcfg.lambda_kl else 0.0;
            const tau2: f64 = @as(f64, m.lcfg.temperature) * @as(f64, m.lcfg.temperature);

            for (probes) |pr| {
                const analytic: f64 = @floatCast(pr.g[pr.idx]);
                const orig = pr.w[pr.idx];

                pr.w[pr.idx] = orig + eps;
                const mp = try engine.forwardBackwardBatchDistillEx(&batch, &mask, m.src, m.lcfg, 0.5, false, step_opts);
                const lp = eff_ce * mp.token_nll + eff_kl * tau2 * mp.kl_loss;

                pr.w[pr.idx] = orig - eps;
                const mm = try engine.forwardBackwardBatchDistillEx(&batch, &mask, m.src, m.lcfg, 0.5, false, step_opts);
                const lm = eff_ce * mm.token_nll + eff_kl * tau2 * mm.kl_loss;

                pr.w[pr.idx] = orig;

                const fd = (lp - lm) / (2.0 * @as(f64, eps));
                const abs_err = @abs(analytic - fd);
                const rel_err = abs_err / @max(@abs(fd), 1e-3);
                try testing.expect(abs_err <= 1.5e-3 or rel_err <= 1.5e-3);
            }
        }
    }
    try testing.expectEqual(@as(usize, 0), device.accounting.live_buffer_count);
}

test "Tier 2B: T = 2,048 forward+backward smoke (W=128, Lightning Indexer, H=16 halo, answer-weight, 0 leaks)" {
    const allocator = testing.allocator;

    var cfg = try photon.PhotonConfig.initLevels(&.{ 4, 4 }, &.{ 2, 2 }, .{
        .vocab_size = 64,
        .d_0_enc = 16,
        .d_model = 32,
        .d_ff = 64,
        .n_heads = 4,
        .n_kv_heads = 2,
        .head_dim = 8,
        .n_layers = 2,
        .level1_chunker_type = .rmsnorm_linear,
        .local_swa_window = 128,
        .sparse_recall_top_k = 4,
        .lightning_indexer_dim = 16,
        .lightning_indexer_heads = 4,
    });
    cfg.d_0_dec = 32;

    var weights = try reference.initSyntheticWeights(allocator, cfg, 0x2048_0001);
    defer weights.deinit();

    var device = try Device.initDefault();
    defer device.deinit();
    {
        var train_kernels = try metal.TrainKernelLib.init(&device);
        defer train_kernels.deinit();
        var photon_kernels = try PhotonKernelLib.init(&device);
        defer photon_kernels.deinit();

        const seq_len: usize = 2048;
        const seq = try reference.generateTokens(allocator, cfg.vocab_size, seq_len, 0x2048_0002);
        defer allocator.free(seq);
        const batch = [_][]const u32{seq};

        const needle_tgts = [_]?conversion.metal_distill.NeedleSupervisionTarget{
            .{
                .answer_meta_start = 126,
                .answer_meta_end = 126,
                .needle_block_start = 25,
                .needle_block_end = 26,
                .answer_tok_start = 2020,
                .answer_tok_end = 2026,
                .has_second_span = true,
                .second_span = .{
                    .answer_meta_start = 127,
                    .answer_meta_end = 127,
                    .needle_block_start = 82,
                    .needle_block_end = 83,
                    .answer_tok_start = 2036,
                    .answer_tok_end = 2042,
                },
            },
        };

        var engine = try conversion.metal_distill.MetalDistillEngine.initWithPrecision(
            allocator,
            &device,
            &train_kernels,
            &photon_kernels,
            null,
            cfg,
            .f32,
        );
        defer engine.deinit();
        try engine.uploadWeights(&weights);
        engine.params.zeroAllGrads();

        const mask = conversion.calibrate.TrainableMask.phase2FullBackbone(&cfg, true);
        const lcfg = conversion.calibrate.DistillLossConfig{
            .lambda_ce = 1.0,
            .lambda_kl = 0.0,
            .temperature = 1.0,
            .loss_cfg = .{ .alpha = 0.25, .stop_grad_target = true, .rec_loss_mode = .jepa_smooth_l1 },
        };

        const res = try engine.forwardBackwardBatchDistillEx(&batch, &mask, .none, lcfg, 1.0, true, .{
            .needle_targets = &needle_tgts,
            .needle_answer_weight = 20.0,
            .indexer_loss_weight = 1.0,
        });

        try testing.expect(std.math.isFinite(res.token_nll) and res.token_nll > 0.0);
        try testing.expect(std.math.isFinite(res.rec_loss) and res.rec_loss >= 0.0);
        try testing.expect(std.math.isFinite(res.indexer_needle_loss) and res.indexer_needle_loss > 0.0);
        try testing.expectEqual(@as(usize, 2), res.indexer_needle_count);

        var dec1_grad_sq: f64 = 0.0;
        for (engine.params.g.levels[0].decoder.layers[0].w_q.data) |v| {
            try testing.expect(std.math.isFinite(v));
            dec1_grad_sq += @as(f64, v) * @as(f64, v);
        }
        try testing.expect(dec1_grad_sq > 0.0);

        var idx_grad_sq: f64 = 0.0;
        for (engine.params.g.indexer_w_q.?.data) |v| {
            try testing.expect(std.math.isFinite(v));
            idx_grad_sq += @as(f64, v) * @as(f64, v);
        }
        try testing.expect(idx_grad_sq > 0.0);
    }
    try testing.expectEqual(@as(usize, 0), device.accounting.live_buffer_count);
}

test "Tier 2A: deterministic NIAH depth-grid & Multi-Needle causality and strict train/eval tag disjointness" {
    const allocator = testing.allocator;

    // 1. Strict case-insensitive disjointness between train and eval tag namespaces
    for (conversion.metal_distill.NEEDLE_TRAIN_TAGS) |tt| {
        for (conversion.metal_distill.NEEDLE_EVAL_TAGS) |et| {
            try testing.expect(!std.ascii.eqlIgnoreCase(tt, et));
        }
    }

    const tok = model.Tokenizer{ .byte = .{} };
    const haystack = try allocator.alloc(u32, 16384);
    defer allocator.free(haystack);
    const prose = "The quick brown fox jumps over the lazy dog in a quiet valley of tall pines. ";
    for (0..haystack.len) |i| {
        haystack[i] = prose[i % prose.len];
    }

    const swa_w: u32 = 128;
    const meta_stride: usize = 16;

    // 2. Verify NIAH depth grid across 1K, 2K, 4K, 8K x 10%, 30%, 50%, 70%, 90%
    const lengths = [_]usize{ 1024, 2048, 4096, 8192 };
    const depths = [_]usize{ 10, 30, 50, 70, 90 };
    for (lengths) |seq_len| {
        for (depths) |d_pct| {
            const seed = 0xD157_0001 + @as(u64, seq_len) * 100 + @as(u64, d_pct);
            var eval_set = try conversion.metal_distill.buildNiahDepthTrials(
                allocator,
                &tok,
                haystack,
                seq_len,
                d_pct,
                2,
                swa_w,
                meta_stride,
                seed,
                true,
            );
            defer eval_set.deinit();

            var eval_set_rep = try conversion.metal_distill.buildNiahDepthTrials(
                allocator,
                &tok,
                haystack,
                seq_len,
                d_pct,
                2,
                swa_w,
                meta_stride,
                seed,
                true,
            );
            defer eval_set_rep.deinit();

            var train_set = try conversion.metal_distill.buildNiahDepthTrials(
                allocator,
                &tok,
                haystack,
                seq_len,
                d_pct,
                2,
                swa_w,
                meta_stride,
                seed,
                false,
            );
            defer train_set.deinit();

            for (eval_set.trials, eval_set_rep.trials) |tr, tr2| {
                try testing.expectEqual(seq_len, tr.tokens.len);
                try testing.expectEqualSlices(u32, tr.tokens, tr2.tokens);
                try testing.expect(tr.distance >= 160);
                try testing.expect(tr.distance > swa_w);
                try testing.expectEqualSlices(
                    u32,
                    tr.tokens[tr.needle_code_start .. tr.needle_code_start + tr.needle_code_len],
                    tr.tokens[tr.answer_start .. tr.answer_start + tr.answer_len],
                );
                const q_meta = (tr.answer_start - 1) / meta_stride;
                const elig = photon.ops.eligibleRecallBlockCount(q_meta, meta_stride, swa_w);
                const blk_end = (tr.needle_code_start + tr.needle_code_len - 1) / meta_stride;
                try testing.expect(blk_end < elig);

                const decoded = try tok.decode(allocator, tr.tokens);
                defer allocator.free(decoded);
                for (conversion.metal_distill.NEEDLE_TRAIN_TAGS) |tt| {
                    try testing.expect(std.mem.indexOf(u8, decoded, tt) == null);
                }
            }
            for (train_set.trials) |tr| {
                const decoded = try tok.decode(allocator, tr.tokens);
                defer allocator.free(decoded);
                for (conversion.metal_distill.NEEDLE_EVAL_TAGS) |et| {
                    try testing.expect(std.mem.indexOf(u8, decoded, et) == null);
                }
            }
        }
    }

    // 3. Verify 2-Fact Multi-Needle causality, verbatim codes, block eligibility, and tag disjointness at 2K & 4K
    for ([_]usize{ 2048, 4096 }) |seq_len| {
        var mset = try conversion.metal_distill.buildMultiNeedleTrials(
            allocator,
            &tok,
            haystack,
            seq_len,
            4,
            swa_w,
            meta_stride,
            0xD157_2001 + @as(u64, seq_len),
            true,
        );
        defer mset.deinit();

        for (mset.trials) |tr| {
            try testing.expectEqual(seq_len, tr.tokens.len);
            try testing.expect(tr.distance1 >= 160 and tr.distance2 >= 160);
            try testing.expect(tr.needle2_code_start > tr.needle1_code_start + tr.needle1_code_len);
            try testing.expect(tr.answer2_start > tr.answer1_start + tr.answer1_len);
            try testing.expectEqualSlices(
                u32,
                tr.tokens[tr.needle1_code_start .. tr.needle1_code_start + tr.needle1_code_len],
                tr.tokens[tr.answer1_start .. tr.answer1_start + tr.answer1_len],
            );
            try testing.expectEqualSlices(
                u32,
                tr.tokens[tr.needle2_code_start .. tr.needle2_code_start + tr.needle2_code_len],
                tr.tokens[tr.answer2_start .. tr.answer2_start + tr.answer2_len],
            );
            const q1_meta = (tr.answer1_start - 1) / meta_stride;
            const elig1 = photon.ops.eligibleRecallBlockCount(q1_meta, meta_stride, swa_w);
            try testing.expect((tr.needle1_code_start + tr.needle1_code_len - 1) / meta_stride < elig1);
            try testing.expect((tr.needle2_code_start + tr.needle2_code_len - 1) / meta_stride < elig1);

            const decoded = try tok.decode(allocator, tr.tokens);
            defer allocator.free(decoded);
            for (conversion.metal_distill.NEEDLE_TRAIN_TAGS) |tt| {
                try testing.expect(std.mem.indexOf(u8, decoded, tt) == null);
            }
        }
    }
}
