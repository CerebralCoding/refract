const std = @import("std");
const testing = std.testing;
const refract = @import("refract");
const metal = refract.metal;
const ops = refract.photon.ops;
const core = refract.core;
const photon = refract.photon;

const BufferSlice = metal.BufferSlice;
const PhotonKernelLib = metal.PhotonKernelLib;

fn fillDeterministic(dst: []f32, seed: u64, scale: f32) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const rand = prng.random();
    for (dst) |*v| {
        const u = rand.float(f32) * 2.0 - 1.0;
        v.* = u * scale;
    }
}

fn fillPositive(dst: []f32, seed: u64, lo: f32, hi: f32) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const rand = prng.random();
    for (dst) |*v| {
        v.* = lo + rand.float(f32) * (hi - lo);
    }
}

fn maxAbsDiff(a: []const f32, b: []const f32) f64 {
    std.debug.assert(a.len == b.len);
    var max_err: f64 = 0.0;
    for (a, b) |x, y| {
        if (!std.math.isFinite(x) or !std.math.isFinite(y)) {
            return std.math.inf(f64);
        }
        const diff: f64 = @abs(@as(f64, x) - @as(f64, y));
        if (diff > max_err) max_err = diff;
    }
    return max_err;
}

fn printStat(comptime fmt: []const u8, args: anytype) void {
    if (std.c.getenv("REFRACT_KERNEL_STATS") != null) {
        std.debug.print(fmt, args);
    }
}

fn allocAndUpload(device: *metal.Device, comptime T: type, data: []const T) !metal.Buffer {
    var buf = try device.allocShared(data.len * @sizeOf(T));
    errdefer buf.deinit();
    try buf.writeSlice(T, data);
    return buf;
}

/// Independent FP32 CPU causal SDPA reference matching `refract.photon.ops.causalAttention`
/// with explicit `q_len`, `kv_len`, and `q_pos_offset` (prefill, incremental, and cached decode).
fn cpuCausalSdpaRef(
    allocator: std.mem.Allocator,
    q: []const f32,
    k_cache: []const f32,
    v_cache: []const f32,
    q_len: usize,
    kv_len: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    q_pos_offset: usize,
    out: []f32,
) !void {
    const group_size = n_heads / n_kv_heads;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim)));
    const scores = try allocator.alloc(f32, kv_len);
    defer allocator.free(scores);

    for (0..q_len) |q_idx| {
        const q_abs = q_pos_offset + q_idx;
        const valid_kv = @min(kv_len, q_abs + 1);
        for (0..n_heads) |h| {
            const kv_h = h / group_size;
            const q_vec = q[(q_idx * n_heads + h) * head_dim ..][0..head_dim];
            const out_head = out[(q_idx * n_heads + h) * head_dim ..][0..head_dim];

            if (valid_kv == 0) {
                @memset(out_head, 0.0);
                continue;
            }

            var max_score: f32 = -std.math.inf(f32);
            for (0..valid_kv) |k_pos| {
                const k_vec = k_cache[(k_pos * n_kv_heads + kv_h) * head_dim ..][0..head_dim];
                var dot: f32 = 0.0;
                for (0..head_dim) |d| {
                    dot += q_vec[d] * k_vec[d];
                }
                const s = dot * scale;
                scores[k_pos] = s;
                if (s > max_score) max_score = s;
            }

            var sum_exp: f32 = 0.0;
            for (0..valid_kv) |k_pos| {
                const e = @exp(scores[k_pos] - max_score);
                scores[k_pos] = e;
                sum_exp += e;
            }
            const inv_sum = 1.0 / sum_exp;

            @memset(out_head, 0.0);
            for (0..valid_kv) |k_pos| {
                const prob = scores[k_pos] * inv_sum;
                const v_vec = v_cache[(k_pos * n_kv_heads + kv_h) * head_dim ..][0..head_dim];
                for (0..head_dim) |d| {
                    out_head[d] += prob * v_vec[d];
                }
            }
        }
    }
}

test "metal kernel rmsnorm_f32 CPU/GPU parity across tiny, odd, and realistic dims" {
    var device = try metal.Device.initDefault();
    defer device.deinit();
    var kernels = try PhotonKernelLib.init(&device);
    defer kernels.deinit();
    var profiler = metal.Profiler.init(true);

    const Case = struct { rows: usize, dim: usize, eps: f32 };
    const cases = [_]Case{
        .{ .rows = 1, .dim = 4, .eps = 1e-5 },
        .{ .rows = 1, .dim = 8, .eps = 1e-5 },
        .{ .rows = 7, .dim = 12, .eps = 1e-5 },
        .{ .rows = 3, .dim = 13, .eps = 1e-6 },
        .{ .rows = 5, .dim = 15, .eps = 1e-5 },
        .{ .rows = 16, .dim = 16, .eps = 1e-5 },
        .{ .rows = 7, .dim = 48, .eps = 1e-5 },
        .{ .rows = 33, .dim = 64, .eps = 1e-6 },
        .{ .rows = 16, .dim = 576, .eps = 1e-5 },
        .{ .rows = 7, .dim = 1664, .eps = 1e-5 },
        .{ .rows = 4, .dim = 6656, .eps = 1e-5 }, // published 600M level-2 chunker flat_in = 4 * 1664
    };

    var worst_err: f64 = 0.0;
    for (cases, 0..) |tc, idx| {
        const total = tc.rows * tc.dim;
        const x = try testing.allocator.alloc(f32, total);
        defer testing.allocator.free(x);
        const w = try testing.allocator.alloc(f32, tc.dim);
        defer testing.allocator.free(w);
        const cpu_out = try testing.allocator.alloc(f32, total);
        defer testing.allocator.free(cpu_out);
        const gpu_out = try testing.allocator.alloc(f32, total);
        defer testing.allocator.free(gpu_out);

        fillDeterministic(x, 0x1000 + idx, 1.5);
        fillPositive(w, 0x2000 + idx, 0.5, 1.5);
        ops.rmsNormRows(x, w, tc.eps, tc.rows, tc.dim, cpu_out);

        var x_buf = try allocAndUpload(&device, f32, x);
        defer x_buf.deinit();
        var w_buf = try allocAndUpload(&device, f32, w);
        defer w_buf.deinit();
        var out_buf = try device.allocShared(total * @sizeOf(f32));
        defer out_buf.deinit();

        var cmd = try device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoder();
        try kernels.encodeRmsNorm(
            &enc,
            BufferSlice.whole(&x_buf),
            BufferSlice.whole(&w_buf),
            BufferSlice.whole(&out_buf),
            tc.rows,
            tc.dim,
            tc.eps,
        );
        enc.end();
        const timing = try PhotonKernelLib.submitAndProfile(&cmd, &profiler, "rmsnorm_f32");
        try testing.expectEqual(@as(u32, 1), timing.dispatch_count);

        try out_buf.readSlice(f32, gpu_out);
        const err = maxAbsDiff(cpu_out, gpu_out);
        if (err > worst_err) worst_err = err;
        try testing.expect(err <= 1e-5);

        // Verify in-place aliasing (`out == x`) produces identical output.
        var cmd_ip = try device.beginCommandBuffer();
        defer cmd_ip.deinit();
        var enc_ip = try cmd_ip.beginComputeEncoder();
        try kernels.encodeRmsNorm(
            &enc_ip,
            BufferSlice.whole(&x_buf),
            BufferSlice.whole(&w_buf),
            BufferSlice.whole(&x_buf),
            tc.rows,
            tc.dim,
            tc.eps,
        );
        enc_ip.end();
        _ = try PhotonKernelLib.submitAndProfile(&cmd_ip, &profiler, "rmsnorm_f32_inplace");
        try x_buf.readSlice(f32, gpu_out);
        try testing.expect(maxAbsDiff(cpu_out, gpu_out) <= 1e-5);
    }

    printStat("[G4-KERNELS] rmsnorm_f32: worst_max_abs_err={e:.3} total_gpu_ns={d}\n", .{ worst_err, profiler.summary().total_gpu_duration_ns });
    try testing.expectEqual(@as(usize, 0), device.accounting.live_buffer_count);
}

test "metal kernel rope_f32 CPU/GPU parity and chunk-boundary pos_offset=0 reset" {
    var device = try metal.Device.initDefault();
    defer device.deinit();
    var kernels = try PhotonKernelLib.init(&device);
    defer kernels.deinit();
    var profiler = metal.Profiler.init(true);

    const Case = struct { seq: usize, heads: usize, head_dim: usize, pos_offset: usize, theta: f32 };
    const cases = [_]Case{
        .{ .seq = 7, .heads = 4, .head_dim = 4, .pos_offset = 0, .theta = 10000.0 },
        .{ .seq = 7, .heads = 2, .head_dim = 4, .pos_offset = 11, .theta = 10000.0 },
        .{ .seq = 16, .heads = 4, .head_dim = 16, .pos_offset = 0, .theta = 10000.0 },
        .{ .seq = 1, .heads = 2, .head_dim = 16, .pos_offset = 37, .theta = 10000.0 },
        .{ .seq = 16, .heads = 32, .head_dim = 52, .pos_offset = 0, .theta = 10000.0 },
        .{ .seq = 33, .heads = 32, .head_dim = 60, .pos_offset = 19, .theta = 500000.0 },
    };

    var worst_err: f64 = 0.0;
    for (cases, 0..) |tc, idx| {
        const total = tc.seq * tc.heads * tc.head_dim;
        const cpu_buf = try testing.allocator.alloc(f32, total);
        defer testing.allocator.free(cpu_buf);
        const gpu_out = try testing.allocator.alloc(f32, total);
        defer testing.allocator.free(gpu_out);

        fillDeterministic(cpu_buf, 0x3000 + idx, 1.0);
        var dev_buf = try allocAndUpload(&device, f32, cpu_buf);
        defer dev_buf.deinit();

        ops.applyRopeInPlace(cpu_buf, tc.seq, tc.heads, tc.head_dim, tc.pos_offset, tc.theta);

        var cmd = try device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoder();
        try kernels.encodeRopeInPlace(
            &enc,
            BufferSlice.whole(&dev_buf),
            tc.seq,
            tc.heads,
            tc.head_dim,
            tc.pos_offset,
            tc.theta,
        );
        enc.end();
        _ = try PhotonKernelLib.submitAndProfile(&cmd, &profiler, "rope_f32");

        try dev_buf.readSlice(f32, gpu_out);
        const err = maxAbsDiff(cpu_buf, gpu_out);
        if (err > worst_err) worst_err = err;
        try testing.expect(err <= 1e-5);
    }

    // Verify local decoder chunk-boundary reset (`pos_offset = 0`):
    // Two identical chunks at different buffer offsets with `pos_offset = 0` must match bit-for-bit,
    // and differ from `pos_offset = chunk_len`.
    {
        const seq_len: usize = 5;
        const heads: usize = 4;
        const head_dim: usize = 52;
        const chunk_elems = seq_len * heads * head_dim;
        const chunk_bytes = chunk_elems * @sizeOf(f32);

        const base = try testing.allocator.alloc(f32, chunk_elems);
        defer testing.allocator.free(base);
        fillDeterministic(base, 0x3999, 1.0);

        const combined = try testing.allocator.alloc(f32, chunk_elems * 3);
        defer testing.allocator.free(combined);
        @memcpy(combined[0..chunk_elems], base);
        @memcpy(combined[chunk_elems .. 2 * chunk_elems], base);
        @memcpy(combined[2 * chunk_elems .. 3 * chunk_elems], base);

        var buf = try allocAndUpload(&device, f32, combined);
        defer buf.deinit();

        var cmd = try device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoder();
        try kernels.encodeRopeInPlace(&enc, BufferSlice.at(&buf, 0), seq_len, heads, head_dim, 0, 10000.0);
        try kernels.encodeRopeInPlace(&enc, BufferSlice.at(&buf, chunk_bytes), seq_len, heads, head_dim, 0, 10000.0);
        try kernels.encodeRopeInPlace(&enc, BufferSlice.at(&buf, 2 * chunk_bytes), seq_len, heads, head_dim, seq_len, 10000.0);
        enc.end();
        _ = try PhotonKernelLib.submitAndProfile(&cmd, &profiler, "rope_chunk_reset");

        try buf.readSlice(f32, combined);
        // Chunk 0 and Chunk 1 both had pos_offset=0 -> exact 0.0 diff.
        try testing.expectEqual(@as(f64, 0.0), maxAbsDiff(combined[0..chunk_elems], combined[chunk_elems .. 2 * chunk_elems]));
        // Chunk 2 had pos_offset=5 -> must differ materially from pos_offset=0.
        try testing.expect(maxAbsDiff(combined[0..chunk_elems], combined[2 * chunk_elems .. 3 * chunk_elems]) > 1e-2);
    }

    printStat("[G4-KERNELS] rope_f32: worst_max_abs_err={e:.3} total_gpu_ns={d}\n", .{ worst_err, profiler.summary().total_gpu_duration_ns });
    try testing.expectEqual(@as(usize, 0), device.accounting.live_buffer_count);
}

test "metal kernels silu_mul_f32, residual_add_f32, and embed_lookup_f32 CPU/GPU parity" {
    var device = try metal.Device.initDefault();
    defer device.deinit();
    var kernels = try PhotonKernelLib.init(&device);
    defer kernels.deinit();
    var profiler = metal.Profiler.init(true);

    // 1. silu_mul_f32 & residual_add_f32
    const counts = [_]usize{ 1, 13, 48, 576, 1664 * 7 };
    var worst_silu_err: f64 = 0.0;
    var worst_add_err: f64 = 0.0;
    for (counts, 0..) |n, idx| {
        const a = try testing.allocator.alloc(f32, n);
        defer testing.allocator.free(a);
        const b = try testing.allocator.alloc(f32, n);
        defer testing.allocator.free(b);
        const cpu_silu = try testing.allocator.alloc(f32, n);
        defer testing.allocator.free(cpu_silu);
        const cpu_add = try testing.allocator.alloc(f32, n);
        defer testing.allocator.free(cpu_add);
        const gpu_out = try testing.allocator.alloc(f32, n);
        defer testing.allocator.free(gpu_out);

        fillDeterministic(a, 0x4000 + idx, 4.0);
        fillDeterministic(b, 0x5000 + idx, 2.0);
        for (0..n) |i| {
            const g = a[i];
            cpu_silu[i] = (g / (1.0 + @exp(-g))) * b[i];
            cpu_add[i] = a[i] + b[i];
        }

        var a_buf = try allocAndUpload(&device, f32, a);
        defer a_buf.deinit();
        var b_buf = try allocAndUpload(&device, f32, b);
        defer b_buf.deinit();
        var silu_buf = try device.allocShared(n * @sizeOf(f32));
        defer silu_buf.deinit();
        var add_buf = try device.allocShared(n * @sizeOf(f32));
        defer add_buf.deinit();

        var cmd = try device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoder();
        try kernels.encodeSiluMul(&enc, BufferSlice.whole(&a_buf), BufferSlice.whole(&b_buf), BufferSlice.whole(&silu_buf), n);
        try kernels.encodeResidualAdd(&enc, BufferSlice.whole(&a_buf), BufferSlice.whole(&b_buf), BufferSlice.whole(&add_buf), n);
        enc.end();
        const timing = try PhotonKernelLib.submitAndProfile(&cmd, &profiler, "silu_and_add");
        try testing.expectEqual(@as(u32, 2), timing.dispatch_count);

        try silu_buf.readSlice(f32, gpu_out);
        const s_err = maxAbsDiff(cpu_silu, gpu_out);
        if (s_err > worst_silu_err) worst_silu_err = s_err;
        try testing.expect(s_err <= 1e-5);

        try add_buf.readSlice(f32, gpu_out);
        const a_err = maxAbsDiff(cpu_add, gpu_out);
        if (a_err > worst_add_err) worst_add_err = a_err;
        try testing.expectEqual(@as(f64, 0.0), a_err);
    }

    // 2. embed_lookup_f32 across odd / non-power-of-2 D_0_enc (4, 8, 13, 15, 416, 480) and D (576, 1664)
    const embed_dims = [_]usize{ 4, 8, 13, 15, 416, 480, 576, 1664 };
    const seq_lens = [_]usize{ 1, 7, 16, 33 };
    const vocab_size: usize = 64;
    var worst_embed_err: f64 = 0.0;

    for (embed_dims, 0..) |dim, d_idx| {
        const table = try testing.allocator.alloc(f32, vocab_size * dim);
        defer testing.allocator.free(table);
        fillDeterministic(table, 0x6000 + d_idx, 1.0);
        var table_buf = try allocAndUpload(&device, f32, table);
        defer table_buf.deinit();

        for (seq_lens, 0..) |seq_len, s_idx| {
            const tokens = try testing.allocator.alloc(u32, seq_len);
            defer testing.allocator.free(tokens);
            for (tokens, 0..) |*t, i| {
                t.* = @intCast((i * 13 + d_idx * 7 + s_idx * 3) % vocab_size);
            }
            const cpu_out = try testing.allocator.alloc(f32, seq_len * dim);
            defer testing.allocator.free(cpu_out);
            const gpu_out = try testing.allocator.alloc(f32, seq_len * dim);
            defer testing.allocator.free(gpu_out);

            try ops.embedLookup(tokens, table, vocab_size, dim, cpu_out);

            var tok_buf = try allocAndUpload(&device, u32, tokens);
            defer tok_buf.deinit();
            var out_buf = try device.allocShared(seq_len * dim * @sizeOf(f32));
            defer out_buf.deinit();

            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoder();
            try kernels.encodeEmbedLookup(&enc, BufferSlice.whole(&tok_buf), BufferSlice.whole(&table_buf), BufferSlice.whole(&out_buf), seq_len, vocab_size, dim);
            enc.end();
            _ = try PhotonKernelLib.submitAndProfile(&cmd, &profiler, "embed_lookup_f32");

            try out_buf.readSlice(f32, gpu_out);
            const e_err = maxAbsDiff(cpu_out, gpu_out);
            if (e_err > worst_embed_err) worst_embed_err = e_err;
            try testing.expectEqual(@as(f64, 0.0), e_err);
        }
    }

    printStat("[G4-KERNELS] silu_mul={e:.3} residual_add={e:.3} embed_lookup={e:.3} total_gpu_ns={d}\n", .{ worst_silu_err, worst_add_err, worst_embed_err, profiler.summary().total_gpu_duration_ns });
    try testing.expectEqual(@as(usize, 0), device.accounting.live_buffer_count);
}

test "metal kernels matvec_f32 and matmul_f32 CPU/GPU parity with and without bias" {
    var device = try metal.Device.initDefault();
    defer device.deinit();
    var kernels = try PhotonKernelLib.init(&device);
    defer kernels.deinit();
    var profiler = metal.Profiler.init(true);

    const Case = struct { m: usize, n: usize, k: usize, tol: f64 };
    const cases = [_]Case{
        // Tiny & odd / non-divisible dimensions (<= 1e-5)
        .{ .m = 1, .n = 8, .k = 4, .tol = 1e-5 },
        .{ .m = 1, .n = 13, .k = 15, .tol = 1e-5 },
        .{ .m = 7, .n = 12, .k = 13, .tol = 1e-5 },
        .{ .m = 7, .n = 48, .k = 64, .tol = 1e-5 },
        .{ .m = 16, .n = 52, .k = 48, .tol = 1e-5 },
        .{ .m = 33, .n = 60, .k = 64, .tol = 1e-5 },
        // Realistic PHOTON hidden dimensions (<= 1e-4 for large K)
        .{ .m = 1, .n = 576, .k = 576, .tol = 1e-4 },
        .{ .m = 7, .n = 576, .k = 576, .tol = 1e-4 },
        .{ .m = 16, .n = 1664, .k = 576, .tol = 1e-4 },
        .{ .m = 1, .n = 1664, .k = 1664, .tol = 1e-4 },
        .{ .m = 33, .n = 576, .k = 1664, .tol = 1e-4 },
    };

    var worst_mv_small: f64 = 0.0;
    var worst_mm_small: f64 = 0.0;
    var worst_mv_large: f64 = 0.0;
    var worst_mm_large: f64 = 0.0;

    for (cases, 0..) |tc, idx| {
        const x = try testing.allocator.alloc(f32, tc.m * tc.k);
        defer testing.allocator.free(x);
        const w = try testing.allocator.alloc(f32, tc.n * tc.k);
        defer testing.allocator.free(w);
        const bias = try testing.allocator.alloc(f32, tc.n);
        defer testing.allocator.free(bias);
        const cpu_no_bias = try testing.allocator.alloc(f32, tc.m * tc.n);
        defer testing.allocator.free(cpu_no_bias);
        const cpu_with_bias = try testing.allocator.alloc(f32, tc.m * tc.n);
        defer testing.allocator.free(cpu_with_bias);
        const gpu_mv = try testing.allocator.alloc(f32, tc.m * tc.n);
        defer testing.allocator.free(gpu_mv);
        const gpu_mm = try testing.allocator.alloc(f32, tc.m * tc.n);
        defer testing.allocator.free(gpu_mm);

        // Scale weights as 1/sqrt(K) (standard init scale) for well-conditioned FP32 sums.
        const w_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(tc.k)));
        fillDeterministic(x, 0x7000 + idx, 0.8);
        fillDeterministic(w, 0x8000 + idx, w_scale);
        fillDeterministic(bias, 0x9000 + idx, 0.25);

        ops.linear(x, w, null, tc.m, tc.k, tc.n, cpu_no_bias);
        ops.linear(x, w, bias, tc.m, tc.k, tc.n, cpu_with_bias);

        var x_buf = try allocAndUpload(&device, f32, x);
        defer x_buf.deinit();
        var w_buf = try allocAndUpload(&device, f32, w);
        defer w_buf.deinit();
        var b_buf = try allocAndUpload(&device, f32, bias);
        defer b_buf.deinit();
        var mv_buf = try device.allocShared(tc.m * tc.n * @sizeOf(f32));
        defer mv_buf.deinit();
        var mm_buf = try device.allocShared(tc.m * tc.n * @sizeOf(f32));
        defer mm_buf.deinit();

        // Without bias: encode both matvec and matmul in one command buffer.
        {
            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoder();
            try kernels.encodeMatvec(&enc, BufferSlice.whole(&x_buf), BufferSlice.whole(&w_buf), null, BufferSlice.whole(&mv_buf), tc.m, tc.n, tc.k);
            try kernels.encodeMatmul(&enc, BufferSlice.whole(&x_buf), BufferSlice.whole(&w_buf), null, BufferSlice.whole(&mm_buf), tc.m, tc.n, tc.k);
            enc.end();
            _ = try PhotonKernelLib.submitAndProfile(&cmd, &profiler, "linear_nobias");

            try mv_buf.readSlice(f32, gpu_mv);
            try mm_buf.readSlice(f32, gpu_mm);
            const mv_err = maxAbsDiff(cpu_no_bias, gpu_mv);
            const mm_err = maxAbsDiff(cpu_no_bias, gpu_mm);
            if (tc.k <= 64) {
                worst_mv_small = @max(worst_mv_small, mv_err);
                worst_mm_small = @max(worst_mm_small, mm_err);
            } else {
                worst_mv_large = @max(worst_mv_large, mv_err);
                worst_mm_large = @max(worst_mm_large, mm_err);
            }
            try testing.expect(mv_err <= tc.tol);
            try testing.expect(mm_err <= tc.tol);
        }

        // With bias: encode both matvec and matmul in one command buffer.
        {
            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoder();
            try kernels.encodeMatvec(&enc, BufferSlice.whole(&x_buf), BufferSlice.whole(&w_buf), BufferSlice.whole(&b_buf), BufferSlice.whole(&mv_buf), tc.m, tc.n, tc.k);
            try kernels.encodeMatmul(&enc, BufferSlice.whole(&x_buf), BufferSlice.whole(&w_buf), BufferSlice.whole(&b_buf), BufferSlice.whole(&mm_buf), tc.m, tc.n, tc.k);
            enc.end();
            _ = try PhotonKernelLib.submitAndProfile(&cmd, &profiler, "linear_bias");

            try mv_buf.readSlice(f32, gpu_mv);
            try mm_buf.readSlice(f32, gpu_mm);
            const mv_err = maxAbsDiff(cpu_with_bias, gpu_mv);
            const mm_err = maxAbsDiff(cpu_with_bias, gpu_mm);
            if (tc.k <= 64) {
                worst_mv_small = @max(worst_mv_small, mv_err);
                worst_mm_small = @max(worst_mm_small, mm_err);
            } else {
                worst_mv_large = @max(worst_mv_large, mv_err);
                worst_mm_large = @max(worst_mm_large, mm_err);
            }
            try testing.expect(mv_err <= tc.tol);
            try testing.expect(mm_err <= tc.tol);
        }
    }

    printStat("[G4-KERNELS] matvec(small={e:.3}, large={e:.3}) matmul(small={e:.3}, large={e:.3}) total_gpu_ns={d}\n", .{
        worst_mv_small,
        worst_mv_large,
        worst_mm_small,
        worst_mm_large,
        profiler.summary().total_gpu_duration_ns,
    });
    try testing.expectEqual(@as(usize, 0), device.accounting.live_buffer_count);
}

test "metal kernel causal_sdpa_f32 prefill, incremental, cached decode, GQA, and strict causality" {
    var device = try metal.Device.initDefault();
    defer device.deinit();
    var kernels = try PhotonKernelLib.init(&device);
    defer kernels.deinit();
    var profiler = metal.Profiler.init(true);

    const Case = struct {
        q_len: usize,
        kv_len: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        q_pos_offset: usize,
    };
    const cases = [_]Case{
        // Prefill (MHA & GQA, tiny + non-power-of-2 head dims 4, 16, 52, 60)
        .{ .q_len = 1, .kv_len = 1, .n_heads = 4, .n_kv_heads = 2, .head_dim = 4, .q_pos_offset = 0 },
        .{ .q_len = 7, .kv_len = 7, .n_heads = 4, .n_kv_heads = 2, .head_dim = 4, .q_pos_offset = 0 },
        .{ .q_len = 16, .kv_len = 16, .n_heads = 4, .n_kv_heads = 2, .head_dim = 16, .q_pos_offset = 0 },
        .{ .q_len = 16, .kv_len = 16, .n_heads = 8, .n_kv_heads = 4, .head_dim = 52, .q_pos_offset = 0 },
        .{ .q_len = 11, .kv_len = 11, .n_heads = 8, .n_kv_heads = 2, .head_dim = 60, .q_pos_offset = 0 },
        // Incremental prefill (q_pos_offset > 0)
        .{ .q_len = 5, .kv_len = 17, .n_heads = 4, .n_kv_heads = 2, .head_dim = 52, .q_pos_offset = 12 },
        .{ .q_len = 7, .kv_len = 23, .n_heads = 8, .n_kv_heads = 2, .head_dim = 60, .q_pos_offset = 16 },
        // Single-token cached decode (q_len = 1 attending 0..kv_len-1 across all 4 SIMD-group counts)
        .{ .q_len = 1, .kv_len = 1, .n_heads = 4, .n_kv_heads = 2, .head_dim = 16, .q_pos_offset = 0 },
        .{ .q_len = 1, .kv_len = 2, .n_heads = 4, .n_kv_heads = 2, .head_dim = 16, .q_pos_offset = 1 },
        .{ .q_len = 1, .kv_len = 3, .n_heads = 4, .n_kv_heads = 2, .head_dim = 16, .q_pos_offset = 2 },
        .{ .q_len = 1, .kv_len = 4, .n_heads = 4, .n_kv_heads = 2, .head_dim = 16, .q_pos_offset = 3 },
        .{ .q_len = 1, .kv_len = 5, .n_heads = 4, .n_kv_heads = 2, .head_dim = 16, .q_pos_offset = 4 },
        .{ .q_len = 1, .kv_len = 17, .n_heads = 4, .n_kv_heads = 2, .head_dim = 16, .q_pos_offset = 16 },
        .{ .q_len = 1, .kv_len = 65, .n_heads = 32, .n_kv_heads = 32, .head_dim = 52, .q_pos_offset = 64 },
        .{ .q_len = 1, .kv_len = 33, .n_heads = 32, .n_kv_heads = 8, .head_dim = 60, .q_pos_offset = 32 },
        // Large head_dim > 256 fallback path
        .{ .q_len = 5, .kv_len = 9, .n_heads = 2, .n_kv_heads = 1, .head_dim = 320, .q_pos_offset = 4 },
    };

    var worst_err: f64 = 0.0;
    for (cases, 0..) |tc, idx| {
        const q_elems = tc.q_len * tc.n_heads * tc.head_dim;
        const kv_elems = tc.kv_len * tc.n_kv_heads * tc.head_dim;

        const q = try testing.allocator.alloc(f32, q_elems);
        defer testing.allocator.free(q);
        const k_cache = try testing.allocator.alloc(f32, kv_elems);
        defer testing.allocator.free(k_cache);
        const v_cache = try testing.allocator.alloc(f32, kv_elems);
        defer testing.allocator.free(v_cache);
        const cpu_out = try testing.allocator.alloc(f32, q_elems);
        defer testing.allocator.free(cpu_out);
        const gpu_out = try testing.allocator.alloc(f32, q_elems);
        defer testing.allocator.free(gpu_out);

        fillDeterministic(q, 0xA000 + idx, 0.9);
        fillDeterministic(k_cache, 0xB000 + idx, 0.9);
        fillDeterministic(v_cache, 0xC000 + idx, 0.9);

        try cpuCausalSdpaRef(
            testing.allocator,
            q,
            k_cache,
            v_cache,
            tc.q_len,
            tc.kv_len,
            tc.n_heads,
            tc.n_kv_heads,
            tc.head_dim,
            tc.q_pos_offset,
            cpu_out,
        );

        var q_buf = try allocAndUpload(&device, f32, q);
        defer q_buf.deinit();
        var k_buf = try allocAndUpload(&device, f32, k_cache);
        defer k_buf.deinit();
        var v_buf = try allocAndUpload(&device, f32, v_cache);
        defer v_buf.deinit();
        var out_buf = try device.allocShared(q_elems * @sizeOf(f32));
        defer out_buf.deinit();

        var cmd = try device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoder();
        try kernels.encodeCausalSdpa(
            &enc,
            BufferSlice.whole(&q_buf),
            BufferSlice.whole(&k_buf),
            BufferSlice.whole(&v_buf),
            BufferSlice.whole(&out_buf),
            tc.q_len,
            tc.kv_len,
            tc.n_heads,
            tc.n_kv_heads,
            tc.head_dim,
            tc.q_pos_offset,
        );
        enc.end();
        _ = try PhotonKernelLib.submitAndProfile(&cmd, &profiler, "causal_sdpa_f32");

        try out_buf.readSlice(f32, gpu_out);
        const err = maxAbsDiff(cpu_out, gpu_out);
        if (err > worst_err) worst_err = err;
        try testing.expect(err <= 1e-5);
    }

    // Strict causality test: corrupting future KV entries (`k_pos > q_pos_offset + q_idx`)
    // with NaN and huge values MUST produce exact 0.0 difference on earlier queries.
    {
        const q_len: usize = 8;
        const kv_len: usize = 12;
        const n_heads: usize = 4;
        const n_kv_heads: usize = 2;
        const head_dim: usize = 52;
        const q_pos_offset: usize = 2;
        const q_elems = q_len * n_heads * head_dim;
        const kv_elems = kv_len * n_kv_heads * head_dim;

        const q = try testing.allocator.alloc(f32, q_elems);
        defer testing.allocator.free(q);
        const k_base = try testing.allocator.alloc(f32, kv_elems);
        defer testing.allocator.free(k_base);
        const v_base = try testing.allocator.alloc(f32, kv_elems);
        defer testing.allocator.free(v_base);
        const k_pert = try testing.allocator.alloc(f32, kv_elems);
        defer testing.allocator.free(k_pert);
        const v_pert = try testing.allocator.alloc(f32, kv_elems);
        defer testing.allocator.free(v_pert);
        const out_base = try testing.allocator.alloc(f32, q_elems);
        defer testing.allocator.free(out_base);
        const out_pert = try testing.allocator.alloc(f32, q_elems);
        defer testing.allocator.free(out_pert);

        fillDeterministic(q, 0xD001, 0.8);
        fillDeterministic(k_base, 0xD002, 0.8);
        fillDeterministic(v_base, 0xD003, 0.8);
        @memcpy(k_pert, k_base);
        @memcpy(v_pert, v_base);

        // Corrupt positions k_pos >= 6 (so queries with q_pos_offset + q_idx < 6, i.e., q_idx = 0..3, MUST be untouched).
        const kv_row = n_kv_heads * head_dim;
        for (6..kv_len) |kp| {
            for (0..kv_row) |c| {
                k_pert[kp * kv_row + c] = if (c % 2 == 0) std.math.nan(f32) else 1.0e6;
                v_pert[kp * kv_row + c] = if (c % 2 == 0) -1.0e6 else std.math.nan(f32);
            }
        }

        var q_buf = try allocAndUpload(&device, f32, q);
        defer q_buf.deinit();
        var kb_buf = try allocAndUpload(&device, f32, k_base);
        defer kb_buf.deinit();
        var vb_buf = try allocAndUpload(&device, f32, v_base);
        defer vb_buf.deinit();
        var kp_buf = try allocAndUpload(&device, f32, k_pert);
        defer kp_buf.deinit();
        var vp_buf = try allocAndUpload(&device, f32, v_pert);
        defer vp_buf.deinit();
        var ob_buf = try device.allocShared(q_elems * @sizeOf(f32));
        defer ob_buf.deinit();
        var op_buf = try device.allocShared(q_elems * @sizeOf(f32));
        defer op_buf.deinit();

        var cmd = try device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoder();
        try kernels.encodeCausalSdpa(&enc, BufferSlice.whole(&q_buf), BufferSlice.whole(&kb_buf), BufferSlice.whole(&vb_buf), BufferSlice.whole(&ob_buf), q_len, kv_len, n_heads, n_kv_heads, head_dim, q_pos_offset);
        try kernels.encodeCausalSdpa(&enc, BufferSlice.whole(&q_buf), BufferSlice.whole(&kp_buf), BufferSlice.whole(&vp_buf), BufferSlice.whole(&op_buf), q_len, kv_len, n_heads, n_kv_heads, head_dim, q_pos_offset);
        enc.end();
        _ = try PhotonKernelLib.submitAndProfile(&cmd, &profiler, "causal_sdpa_strict_causality");

        try ob_buf.readSlice(f32, out_base);
        try op_buf.readSlice(f32, out_pert);

        const q_row = n_heads * head_dim;
        // Queries q_idx = 0..3 have q_abs = 2..5 < 6 -> MUST match with exact 0.0 difference!
        const prefix_elems = 4 * q_row;
        try testing.expectEqual(@as(f64, 0.0), maxAbsDiff(out_base[0..prefix_elems], out_pert[0..prefix_elems]));
    }

    // High-magnitude dot-product stability test (online softmax must not overflow to Inf/NaN).
    {
        const q_len: usize = 6;
        const kv_len: usize = 10;
        const n_heads: usize = 4;
        const n_kv_heads: usize = 2;
        const head_dim: usize = 52;
        const q_elems = q_len * n_heads * head_dim;
        const kv_elems = kv_len * n_kv_heads * head_dim;

        const q = try testing.allocator.alloc(f32, q_elems);
        defer testing.allocator.free(q);
        const k = try testing.allocator.alloc(f32, kv_elems);
        defer testing.allocator.free(k);
        const v = try testing.allocator.alloc(f32, kv_elems);
        defer testing.allocator.free(v);
        const cpu_out = try testing.allocator.alloc(f32, q_elems);
        defer testing.allocator.free(cpu_out);
        const gpu_out = try testing.allocator.alloc(f32, q_elems);
        defer testing.allocator.free(gpu_out);

        fillDeterministic(q, 0xD101, 6.0);
        fillDeterministic(k, 0xD102, 6.0);
        fillDeterministic(v, 0xD103, 1.0);
        try cpuCausalSdpaRef(testing.allocator, q, k, v, q_len, kv_len, n_heads, n_kv_heads, head_dim, 4, cpu_out);

        var q_buf = try allocAndUpload(&device, f32, q);
        defer q_buf.deinit();
        var k_buf = try allocAndUpload(&device, f32, k);
        defer k_buf.deinit();
        var v_buf = try allocAndUpload(&device, f32, v);
        defer v_buf.deinit();
        var out_buf = try device.allocShared(q_elems * @sizeOf(f32));
        defer out_buf.deinit();

        var cmd = try device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoder();
        try kernels.encodeCausalSdpa(&enc, BufferSlice.whole(&q_buf), BufferSlice.whole(&k_buf), BufferSlice.whole(&v_buf), BufferSlice.whole(&out_buf), q_len, kv_len, n_heads, n_kv_heads, head_dim, 4);
        enc.end();
        _ = try PhotonKernelLib.submitAndProfile(&cmd, &profiler, "causal_sdpa_high_mag");

        try out_buf.readSlice(f32, gpu_out);
        const err = maxAbsDiff(cpu_out, gpu_out);
        if (err > worst_err) worst_err = err;
        try testing.expect(err <= 1e-5);
    }

    printStat("[G4-KERNELS] causal_sdpa_f32: worst_max_abs_err={e:.3} causality_diff=0.0 total_gpu_ns={d}\n", .{ worst_err, profiler.summary().total_gpu_duration_ns });
    try testing.expectEqual(@as(usize, 0), device.accounting.live_buffer_count);
}

test "metal kernels chunk_concat, chunk_rmsnorm_proj, converter_proj, and kv_cache_append parity" {
    var device = try metal.Device.initDefault();
    defer device.deinit();
    var kernels = try PhotonKernelLib.init(&device);
    defer kernels.deinit();
    var profiler = metal.Profiler.init(true);

    // 1. chunk_concat_f32 (level-1 concat with odd/non-power-of-2 D_0_enc)
    const concat_dims = [_]usize{ 4, 8, 13, 15, 416, 480 };
    var worst_concat_err: f64 = 0.0;
    for (concat_dims, 0..) |d_in, idx| {
        const chunk_size: usize = 4;
        const num_chunks: usize = 3;
        const src_row_offset: usize = 2;
        const total_in_rows = src_row_offset + num_chunks * chunk_size + 1;
        const out_elems = num_chunks * chunk_size * d_in;

        const input = try testing.allocator.alloc(f32, total_in_rows * d_in);
        defer testing.allocator.free(input);
        const cpu_out = try testing.allocator.alloc(f32, out_elems);
        defer testing.allocator.free(cpu_out);
        const gpu_out = try testing.allocator.alloc(f32, out_elems);
        defer testing.allocator.free(gpu_out);

        fillDeterministic(input, 0xE000 + idx, 1.0);
        const chunker_concat = photon.ChunkerWeights{ .concat = {} };
        try ops.chunkerForward(
            testing.allocator,
            &chunker_concat,
            input[src_row_offset * d_in ..],
            num_chunks,
            chunk_size,
            d_in,
            chunk_size * d_in,
            1e-5,
            cpu_out,
        );

        var in_buf = try allocAndUpload(&device, f32, input);
        defer in_buf.deinit();
        var out_buf = try device.allocShared(out_elems * @sizeOf(f32));
        defer out_buf.deinit();

        var cmd = try device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoder();
        try kernels.encodeChunkConcat(&enc, BufferSlice.whole(&in_buf), BufferSlice.whole(&out_buf), num_chunks, chunk_size, d_in, src_row_offset);
        enc.end();
        _ = try PhotonKernelLib.submitAndProfile(&cmd, &profiler, "chunk_concat_f32");

        try out_buf.readSlice(f32, gpu_out);
        const err = maxAbsDiff(cpu_out, gpu_out);
        worst_concat_err = @max(worst_concat_err, err);
        try testing.expectEqual(@as(f64, 0.0), err);
    }

    // 2. chunk_rmsnorm_proj (level-2+ rmsnorm_linear chunker in single command buffer)
    const ChunkerCase = struct { num_chunks: usize, chunk_size: usize, d_in: usize, d_out: usize, tol: f64 };
    const chunker_cases = [_]ChunkerCase{
        .{ .num_chunks = 1, .chunk_size = 4, .d_in = 16, .d_out = 16, .tol = 1e-5 },
        .{ .num_chunks = 5, .chunk_size = 4, .d_in = 48, .d_out = 48, .tol = 1e-5 },
        .{ .num_chunks = 3, .chunk_size = 4, .d_in = 576, .d_out = 576, .tol = 1e-4 },
    };
    var worst_chunker_err: f64 = 0.0;
    for (chunker_cases, 0..) |tc, idx| {
        const flat_in = tc.chunk_size * tc.d_in;
        var norm_w = try core.HostTensor.allocZeroed(testing.allocator, .f32, &.{flat_in});
        defer norm_w.deinit();
        var proj_w = try core.HostTensor.allocZeroed(testing.allocator, .f32, &.{ tc.d_out, flat_in });
        defer proj_w.deinit();
        var proj_b = try core.HostTensor.allocZeroed(testing.allocator, .f32, &.{tc.d_out});
        defer proj_b.deinit();

        fillPositive(try norm_w.asSliceMut(f32), 0xE100 + idx, 0.6, 1.4);
        fillDeterministic(try proj_w.asSliceMut(f32), 0xE200 + idx, 1.0 / @sqrt(@as(f32, @floatFromInt(flat_in))));
        fillDeterministic(try proj_b.asSliceMut(f32), 0xE300 + idx, 0.2);

        const input = try testing.allocator.alloc(f32, tc.num_chunks * flat_in);
        defer testing.allocator.free(input);
        const cpu_out = try testing.allocator.alloc(f32, tc.num_chunks * tc.d_out);
        defer testing.allocator.free(cpu_out);
        const gpu_out = try testing.allocator.alloc(f32, tc.num_chunks * tc.d_out);
        defer testing.allocator.free(gpu_out);
        fillDeterministic(input, 0xE400 + idx, 1.0);

        const cw = photon.ChunkerWeights{
            .rmsnorm_linear = .{
                .norm_weight = norm_w,
                .proj_weight = proj_w,
                .proj_bias = proj_b,
            },
        };
        try ops.chunkerForward(testing.allocator, &cw, input, tc.num_chunks, tc.chunk_size, tc.d_in, tc.d_out, 1e-5, cpu_out);

        var in_buf = try allocAndUpload(&device, f32, input);
        defer in_buf.deinit();
        var nw_buf = try allocAndUpload(&device, f32, try norm_w.asSliceConst(f32));
        defer nw_buf.deinit();
        var pw_buf = try allocAndUpload(&device, f32, try proj_w.asSliceConst(f32));
        defer pw_buf.deinit();
        var pb_buf = try allocAndUpload(&device, f32, try proj_b.asSliceConst(f32));
        defer pb_buf.deinit();
        var scratch_buf = try device.allocShared(tc.num_chunks * flat_in * @sizeOf(f32));
        defer scratch_buf.deinit();
        var out_buf = try device.allocShared(tc.num_chunks * tc.d_out * @sizeOf(f32));
        defer out_buf.deinit();

        var cmd = try device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoder();
        try kernels.encodeChunkRmsNormProj(
            &enc,
            BufferSlice.whole(&in_buf),
            BufferSlice.whole(&nw_buf),
            BufferSlice.whole(&pw_buf),
            BufferSlice.whole(&pb_buf),
            BufferSlice.whole(&scratch_buf),
            BufferSlice.whole(&out_buf),
            tc.num_chunks,
            tc.chunk_size,
            tc.d_in,
            tc.d_out,
            1e-5,
        );
        enc.end();
        const timing = try PhotonKernelLib.submitAndProfile(&cmd, &profiler, "chunk_rmsnorm_proj");
        try testing.expectEqual(@as(u32, 2), timing.dispatch_count);

        try out_buf.readSlice(f32, gpu_out);
        const err = maxAbsDiff(cpu_out, gpu_out);
        worst_chunker_err = @max(worst_chunker_err, err);
        try testing.expect(err <= tc.tol);
    }

    // 3. converter_proj_f32 (R^D -> R^{R_l * D} with bias, both direct and batched)
    const ConvCase = struct { num_chunks: usize, d_in: usize, prefix_len: usize, d_out: usize, tol: f64 };
    const conv_cases = [_]ConvCase{
        .{ .num_chunks = 1, .d_in = 16, .prefix_len = 2, .d_out = 16, .tol = 1e-5 },
        .{ .num_chunks = 4, .d_in = 48, .prefix_len = 3, .d_out = 48, .tol = 1e-5 },
        .{ .num_chunks = 1, .d_in = 576, .prefix_len = 2, .d_out = 576, .tol = 1e-4 },
        .{ .num_chunks = 12, .d_in = 576, .prefix_len = 2, .d_out = 576, .tol = 1e-4 },
        .{ .num_chunks = 2, .d_in = 1664, .prefix_len = 2, .d_out = 1664, .tol = 1e-4 },
    };
    var worst_conv_err: f64 = 0.0;
    for (conv_cases, 0..) |tc, idx| {
        const expanded = tc.prefix_len * tc.d_out;
        var cw_weight = try core.HostTensor.allocZeroed(testing.allocator, .f32, &.{ expanded, tc.d_in });
        defer cw_weight.deinit();
        var cw_bias = try core.HostTensor.allocZeroed(testing.allocator, .f32, &.{expanded});
        defer cw_bias.deinit();

        fillDeterministic(try cw_weight.asSliceMut(f32), 0xE500 + idx, 1.0 / @sqrt(@as(f32, @floatFromInt(tc.d_in))));
        fillDeterministic(try cw_bias.asSliceMut(f32), 0xE600 + idx, 0.25);

        const latents = try testing.allocator.alloc(f32, tc.num_chunks * tc.d_in);
        defer testing.allocator.free(latents);
        const cpu_out = try testing.allocator.alloc(f32, tc.num_chunks * expanded);
        defer testing.allocator.free(cpu_out);
        const gpu_out = try testing.allocator.alloc(f32, tc.num_chunks * expanded);
        defer testing.allocator.free(gpu_out);
        fillDeterministic(latents, 0xE700 + idx, 1.0);

        const conv = photon.ConverterWeights{ .weight = cw_weight, .bias = cw_bias };
        try ops.converterForward(&conv, latents, tc.num_chunks, tc.d_in, tc.prefix_len, tc.d_out, cpu_out);

        var lat_buf = try allocAndUpload(&device, f32, latents);
        defer lat_buf.deinit();
        var w_buf = try allocAndUpload(&device, f32, try cw_weight.asSliceConst(f32));
        defer w_buf.deinit();
        var b_buf = try allocAndUpload(&device, f32, try cw_bias.asSliceConst(f32));
        defer b_buf.deinit();
        var out_buf = try device.allocShared(tc.num_chunks * expanded * @sizeOf(f32));
        defer out_buf.deinit();

        var cmd = try device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoder();
        try kernels.encodeConverterProj(&enc, BufferSlice.whole(&lat_buf), BufferSlice.whole(&w_buf), BufferSlice.whole(&b_buf), BufferSlice.whole(&out_buf), tc.num_chunks, tc.d_in, tc.prefix_len, tc.d_out);
        enc.end();
        _ = try PhotonKernelLib.submitAndProfile(&cmd, &profiler, "converter_proj_f32");

        try out_buf.readSlice(f32, gpu_out);
        const err = maxAbsDiff(cpu_out, gpu_out);
        worst_conv_err = @max(worst_conv_err, err);
        try testing.expect(err <= tc.tol);

        // For num_chunks > 8, also explicitly verify `converter_proj_f32` direct kernel path.
        if (tc.num_chunks > 8) {
            var cmd_direct = try device.beginCommandBuffer();
            defer cmd_direct.deinit();
            var enc_direct = try cmd_direct.beginComputeEncoder();
            try kernels.encodeConverterProjDirect(&enc_direct, BufferSlice.whole(&lat_buf), BufferSlice.whole(&w_buf), BufferSlice.whole(&b_buf), BufferSlice.whole(&out_buf), tc.num_chunks, tc.d_in, tc.prefix_len, tc.d_out);
            enc_direct.end();
            _ = try PhotonKernelLib.submitAndProfile(&cmd_direct, &profiler, "converter_proj_f32_direct");

            try out_buf.readSlice(f32, gpu_out);
            const direct_err = maxAbsDiff(cpu_out, gpu_out);
            worst_conv_err = @max(worst_conv_err, direct_err);
            try testing.expect(direct_err <= tc.tol);
        }
    }

    // 3b. pos_linear chunker (`add_row_broadcast_f32` + `linear` with bias)
    {
        const num_chunks: usize = 5;
        const chunk_size: usize = 4;
        const d_in: usize = 16;
        const d_out: usize = 16;
        const flat_in = chunk_size * d_in;

        var pos_emb = try core.HostTensor.allocZeroed(testing.allocator, .f32, &.{ chunk_size, d_in });
        defer pos_emb.deinit();
        var proj_w = try core.HostTensor.allocZeroed(testing.allocator, .f32, &.{ d_out, flat_in });
        defer proj_w.deinit();
        var proj_b = try core.HostTensor.allocZeroed(testing.allocator, .f32, &.{d_out});
        defer proj_b.deinit();

        fillDeterministic(try pos_emb.asSliceMut(f32), 0xE801, 0.5);
        fillDeterministic(try proj_w.asSliceMut(f32), 0xE802, 0.125);
        fillDeterministic(try proj_b.asSliceMut(f32), 0xE803, 0.2);

        const input = try testing.allocator.alloc(f32, num_chunks * flat_in);
        defer testing.allocator.free(input);
        const cpu_out = try testing.allocator.alloc(f32, num_chunks * d_out);
        defer testing.allocator.free(cpu_out);
        const gpu_out = try testing.allocator.alloc(f32, num_chunks * d_out);
        defer testing.allocator.free(gpu_out);
        fillDeterministic(input, 0xE804, 1.0);

        const cw = photon.ChunkerWeights{
            .pos_linear = .{
                .pos_emb = pos_emb,
                .proj_weight = proj_w,
                .proj_bias = proj_b,
            },
        };
        try ops.chunkerForward(testing.allocator, &cw, input, num_chunks, chunk_size, d_in, d_out, 1e-5, cpu_out);

        var in_buf = try allocAndUpload(&device, f32, input);
        defer in_buf.deinit();
        var pe_buf = try allocAndUpload(&device, f32, try pos_emb.asSliceConst(f32));
        defer pe_buf.deinit();
        var pw_buf = try allocAndUpload(&device, f32, try proj_w.asSliceConst(f32));
        defer pw_buf.deinit();
        var pb_buf = try allocAndUpload(&device, f32, try proj_b.asSliceConst(f32));
        defer pb_buf.deinit();
        var shifted_buf = try device.allocShared(num_chunks * flat_in * @sizeOf(f32));
        defer shifted_buf.deinit();
        var out_buf = try device.allocShared(num_chunks * d_out * @sizeOf(f32));
        defer out_buf.deinit();

        var cmd = try device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoder();
        try kernels.encodeAddRowBroadcast(&enc, BufferSlice.whole(&in_buf), BufferSlice.whole(&pe_buf), BufferSlice.whole(&shifted_buf), num_chunks, flat_in);
        try kernels.encodeLinear(&enc, BufferSlice.whole(&shifted_buf), BufferSlice.whole(&pw_buf), BufferSlice.whole(&pb_buf), BufferSlice.whole(&out_buf), num_chunks, d_out, flat_in);
        enc.end();
        _ = try PhotonKernelLib.submitAndProfile(&cmd, &profiler, "chunk_pos_linear");

        try out_buf.readSlice(f32, gpu_out);
        try testing.expect(maxAbsDiff(cpu_out, gpu_out) <= 1e-5);
    }

    // 4. kv_cache_append_f32 (multi-step prefill + decode append + OOB rejection)
    {
        const max_seq: usize = 16;
        const n_kv_heads: usize = 4;
        const head_dim: usize = 52;
        const kv_row = n_kv_heads * head_dim;

        const k_prefill = try testing.allocator.alloc(f32, 5 * kv_row);
        defer testing.allocator.free(k_prefill);
        const v_prefill = try testing.allocator.alloc(f32, 5 * kv_row);
        defer testing.allocator.free(v_prefill);
        const k_step = try testing.allocator.alloc(f32, kv_row);
        defer testing.allocator.free(k_step);
        const v_step = try testing.allocator.alloc(f32, kv_row);
        defer testing.allocator.free(v_step);
        const k_read = try testing.allocator.alloc(f32, max_seq * kv_row);
        defer testing.allocator.free(k_read);
        const v_read = try testing.allocator.alloc(f32, max_seq * kv_row);
        defer testing.allocator.free(v_read);

        fillDeterministic(k_prefill, 0xF100, 1.0);
        fillDeterministic(v_prefill, 0xF200, 1.0);
        fillDeterministic(k_step, 0xF300, 1.0);
        fillDeterministic(v_step, 0xF400, 1.0);

        var kp_buf = try allocAndUpload(&device, f32, k_prefill);
        defer kp_buf.deinit();
        var vp_buf = try allocAndUpload(&device, f32, v_prefill);
        defer vp_buf.deinit();
        var ks_buf = try allocAndUpload(&device, f32, k_step);
        defer ks_buf.deinit();
        var vs_buf = try allocAndUpload(&device, f32, v_step);
        defer vs_buf.deinit();
        var kc_buf = try device.allocShared(max_seq * kv_row * @sizeOf(f32));
        defer kc_buf.deinit();
        var vc_buf = try device.allocShared(max_seq * kv_row * @sizeOf(f32));
        defer vc_buf.deinit();

        var cmd = try device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoder();
        try kernels.encodeKvCacheAppend(&enc, BufferSlice.whole(&kp_buf), BufferSlice.whole(&vp_buf), BufferSlice.whole(&kc_buf), BufferSlice.whole(&vc_buf), 5, n_kv_heads, head_dim, 0, max_seq);
        try kernels.encodeKvCacheAppend(&enc, BufferSlice.whole(&ks_buf), BufferSlice.whole(&vs_buf), BufferSlice.whole(&kc_buf), BufferSlice.whole(&vc_buf), 1, n_kv_heads, head_dim, 5, max_seq);
        // Out-of-bounds append must fail explicitly before dispatching.
        try testing.expectError(
            error.InvalidTransferRange,
            kernels.encodeKvCacheAppend(&enc, BufferSlice.whole(&ks_buf), BufferSlice.whole(&vs_buf), BufferSlice.whole(&kc_buf), BufferSlice.whole(&vc_buf), 1, n_kv_heads, head_dim, max_seq, max_seq),
        );
        enc.end();
        _ = try PhotonKernelLib.submitAndProfile(&cmd, &profiler, "kv_cache_append_f32");

        try kc_buf.readSlice(f32, k_read);
        try vc_buf.readSlice(f32, v_read);
        try testing.expectEqual(@as(f64, 0.0), maxAbsDiff(k_prefill, k_read[0 .. 5 * kv_row]));
        try testing.expectEqual(@as(f64, 0.0), maxAbsDiff(v_prefill, v_read[0 .. 5 * kv_row]));
        try testing.expectEqual(@as(f64, 0.0), maxAbsDiff(k_step, k_read[5 * kv_row .. 6 * kv_row]));
        try testing.expectEqual(@as(f64, 0.0), maxAbsDiff(v_step, v_read[5 * kv_row .. 6 * kv_row]));
    }

    printStat("[G4-KERNELS] chunk_concat={e:.3} chunk_rmsnorm_proj={e:.3} converter_proj={e:.3} kv_append=0.0 total_gpu_ns={d}\n", .{
        worst_concat_err,
        worst_chunker_err,
        worst_conv_err,
        profiler.summary().total_gpu_duration_ns,
    });
    try testing.expectEqual(@as(usize, 0), device.accounting.live_buffer_count);
}

fn runTransformerBlockParityCase(
    device: *metal.Device,
    kernels: *const PhotonKernelLib,
    cfg: metal.TransformerLayerConfig,
    prefill_len: usize,
    decode_steps: usize,
    seed: u64,
) !struct { prefill_err: f64, decode_err: f64, prefill_gpu_ns: u64, decode_gpu_ns: u64 } {
    const total_seq = prefill_len + decode_steps;
    const d = cfg.d_model;
    const d_ff = cfg.d_ff;
    const q_dim = cfg.n_heads * cfg.head_dim;
    const kv_dim = cfg.n_kv_heads * cfg.head_dim;
    const max_seq = total_seq + 4;

    // Host synthetic weights & inputs (explicitly synthetic test fixture).
    const attn_norm = try testing.allocator.alloc(f32, d);
    defer testing.allocator.free(attn_norm);
    const w_q = try testing.allocator.alloc(f32, q_dim * d);
    defer testing.allocator.free(w_q);
    const w_k = try testing.allocator.alloc(f32, kv_dim * d);
    defer testing.allocator.free(w_k);
    const w_v = try testing.allocator.alloc(f32, kv_dim * d);
    defer testing.allocator.free(w_v);
    const w_o = try testing.allocator.alloc(f32, d * q_dim);
    defer testing.allocator.free(w_o);
    const ffn_norm = try testing.allocator.alloc(f32, d);
    defer testing.allocator.free(ffn_norm);
    const w_gate = try testing.allocator.alloc(f32, d_ff * d);
    defer testing.allocator.free(w_gate);
    const w_up = try testing.allocator.alloc(f32, d_ff * d);
    defer testing.allocator.free(w_up);
    const w_down = try testing.allocator.alloc(f32, d * d_ff);
    defer testing.allocator.free(w_down);
    const full_in = try testing.allocator.alloc(f32, total_seq * d);
    defer testing.allocator.free(full_in);

    const s_d: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(d)));
    const s_ff: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(d_ff)));
    fillPositive(attn_norm, seed + 1, 0.7, 1.3);
    fillDeterministic(w_q, seed + 2, s_d);
    fillDeterministic(w_k, seed + 3, s_d);
    fillDeterministic(w_v, seed + 4, s_d);
    fillDeterministic(w_o, seed + 5, s_d);
    fillPositive(ffn_norm, seed + 6, 0.7, 1.3);
    fillDeterministic(w_gate, seed + 7, s_d);
    fillDeterministic(w_up, seed + 8, s_d);
    fillDeterministic(w_down, seed + 9, s_ff);
    fillDeterministic(full_in, seed + 10, 0.8);

    // Uncached FP32 CPU reference using `refract.photon.ops` over the full `total_seq` sequence.
    const cpu_normed = try testing.allocator.alloc(f32, total_seq * d);
    defer testing.allocator.free(cpu_normed);
    const cpu_attn = try testing.allocator.alloc(f32, total_seq * d);
    defer testing.allocator.free(cpu_attn);
    const cpu_mid = try testing.allocator.alloc(f32, total_seq * d);
    defer testing.allocator.free(cpu_mid);
    const cpu_ffn = try testing.allocator.alloc(f32, total_seq * d);
    defer testing.allocator.free(cpu_ffn);
    const cpu_out = try testing.allocator.alloc(f32, total_seq * d);
    defer testing.allocator.free(cpu_out);

    ops.rmsNormRows(full_in, attn_norm, cfg.norm_eps, total_seq, d, cpu_normed);
    try ops.causalAttention(
        testing.allocator,
        cpu_normed,
        w_q,
        w_k,
        w_v,
        w_o,
        total_seq,
        d,
        cfg.n_heads,
        cfg.n_kv_heads,
        cfg.head_dim,
        0,
        cfg.rope_theta,
        cpu_attn,
    );
    for (0..total_seq * d) |i| cpu_mid[i] = full_in[i] + cpu_attn[i];
    ops.rmsNormRows(cpu_mid, ffn_norm, cfg.norm_eps, total_seq, d, cpu_normed);
    try ops.swigluFfn(testing.allocator, cpu_normed, w_gate, w_up, w_down, total_seq, d, d_ff, cpu_ffn);
    for (0..total_seq * d) |i| cpu_out[i] = cpu_mid[i] + cpu_ffn[i];

    // Upload weights and allocate Metal scratch + persistent GPU KV cache buffers.
    var b_attn_norm = try allocAndUpload(device, f32, attn_norm);
    defer b_attn_norm.deinit();
    var b_wq = try allocAndUpload(device, f32, w_q);
    defer b_wq.deinit();
    var b_wk = try allocAndUpload(device, f32, w_k);
    defer b_wk.deinit();
    var b_wv = try allocAndUpload(device, f32, w_v);
    defer b_wv.deinit();
    var b_wo = try allocAndUpload(device, f32, w_o);
    defer b_wo.deinit();
    var b_ffn_norm = try allocAndUpload(device, f32, ffn_norm);
    defer b_ffn_norm.deinit();
    var b_wgate = try allocAndUpload(device, f32, w_gate);
    defer b_wgate.deinit();
    var b_wup = try allocAndUpload(device, f32, w_up);
    defer b_wup.deinit();
    var b_wdown = try allocAndUpload(device, f32, w_down);
    defer b_wdown.deinit();

    var b_in = try allocAndUpload(device, f32, full_in);
    defer b_in.deinit();
    var b_out = try device.allocShared(total_seq * d * @sizeOf(f32));
    defer b_out.deinit();

    // Scratch buffers sized for max(prefill_len, 1).
    var s_normed = try device.allocShared(prefill_len * d * @sizeOf(f32));
    defer s_normed.deinit();
    var s_q = try device.allocShared(prefill_len * q_dim * @sizeOf(f32));
    defer s_q.deinit();
    var s_k = try device.allocShared(prefill_len * kv_dim * @sizeOf(f32));
    defer s_k.deinit();
    var s_v = try device.allocShared(prefill_len * kv_dim * @sizeOf(f32));
    defer s_v.deinit();
    var s_ctx = try device.allocShared(prefill_len * q_dim * @sizeOf(f32));
    defer s_ctx.deinit();
    var s_sub = try device.allocShared(prefill_len * d * @sizeOf(f32));
    defer s_sub.deinit();
    var s_mid = try device.allocShared(prefill_len * d * @sizeOf(f32));
    defer s_mid.deinit();
    var s_gate = try device.allocShared(prefill_len * d_ff * @sizeOf(f32));
    defer s_gate.deinit();
    var s_up = try device.allocShared(prefill_len * d_ff * @sizeOf(f32));
    defer s_up.deinit();

    // GPU-only private KV cache buffers (proving zero CPU round-trips for KV state!).
    var k_cache = try device.allocPrivate(max_seq * kv_dim * @sizeOf(f32));
    defer k_cache.deinit();
    var v_cache = try device.allocPrivate(max_seq * kv_dim * @sizeOf(f32));
    defer v_cache.deinit();

    const weights = metal.TransformerLayerBuffers{
        .attn_norm = BufferSlice.whole(&b_attn_norm),
        .w_q = BufferSlice.whole(&b_wq),
        .w_k = BufferSlice.whole(&b_wk),
        .w_v = BufferSlice.whole(&b_wv),
        .w_o = BufferSlice.whole(&b_wo),
        .ffn_norm = BufferSlice.whole(&b_ffn_norm),
        .w_gate = BufferSlice.whole(&b_wgate),
        .w_up = BufferSlice.whole(&b_wup),
        .w_down = BufferSlice.whole(&b_wdown),
    };
    const scratch = metal.TransformerScratchBuffers{
        .normed = BufferSlice.whole(&s_normed),
        .q = BufferSlice.whole(&s_q),
        .k = BufferSlice.whole(&s_k),
        .v = BufferSlice.whole(&s_v),
        .attn_ctx = BufferSlice.whole(&s_ctx),
        .sub_out = BufferSlice.whole(&s_sub),
        .mid = BufferSlice.whole(&s_mid),
        .ffn_gate = BufferSlice.whole(&s_gate),
        .ffn_up = BufferSlice.whole(&s_up),
    };
    const kv = metal.KvCacheBuffers{
        .k_cache = BufferSlice.whole(&k_cache),
        .v_cache = BufferSlice.whole(&v_cache),
        .max_seq = max_seq,
    };

    // Phase 1: Full prefill in ONE single Metal command buffer (16 dispatches, zero intermediate sync).
    var prefill_profiler = metal.Profiler.init(true);
    var cmd_prefill = try device.beginCommandBuffer();
    defer cmd_prefill.deinit();
    var enc_prefill = try cmd_prefill.beginComputeEncoder();
    try kernels.encodeTransformerLayer(
        &enc_prefill,
        cfg,
        weights,
        scratch,
        kv,
        BufferSlice.whole(&b_in),
        BufferSlice.whole(&b_out),
        prefill_len,
        0,
        0,
    );
    enc_prefill.end();
    const prefill_timing = try PhotonKernelLib.submitAndProfile(&cmd_prefill, &prefill_profiler, "transformer_prefill");
    try testing.expectEqual(@as(usize, 1), prefill_profiler.samples().len); // command_buffers == 1
    try testing.expectEqual(@as(u32, 16), prefill_timing.dispatch_count);
    try testing.expect(prefill_timing.gpu_timestamps_valid);
    try testing.expect(prefill_timing.gpu_duration_ns > 0);

    // Phase 2: Single-token cached decode steps, each in ONE single Metal command buffer.
    var decode_gpu_ns: u64 = 0;
    for (0..decode_steps) |step| {
        const pos = prefill_len + step;
        const row_byte_off: u64 = @intCast(pos * d * @sizeOf(f32));

        var step_profiler = metal.Profiler.init(true);
        var cmd_dec = try device.beginCommandBuffer();
        defer cmd_dec.deinit();
        var enc_dec = try cmd_dec.beginComputeEncoder();
        try kernels.encodeTransformerLayer(
            &enc_dec,
            cfg,
            weights,
            scratch,
            kv,
            BufferSlice.at(&b_in, row_byte_off),
            BufferSlice.at(&b_out, row_byte_off),
            1,
            pos,
            pos,
        );
        enc_dec.end();
        const dec_timing = try PhotonKernelLib.submitAndProfile(&cmd_dec, &step_profiler, "transformer_decode_step");
        try testing.expectEqual(@as(usize, 1), step_profiler.samples().len); // command_buffers == 1
        try testing.expectEqual(@as(u32, 16), dec_timing.dispatch_count);
        try testing.expect(dec_timing.gpu_timestamps_valid);
        try testing.expect(dec_timing.gpu_duration_ns > 0);
        decode_gpu_ns += dec_timing.gpu_duration_ns;
    }

    const gpu_out = try testing.allocator.alloc(f32, total_seq * d);
    defer testing.allocator.free(gpu_out);
    try b_out.readSlice(f32, gpu_out);

    const prefill_err = maxAbsDiff(cpu_out[0 .. prefill_len * d], gpu_out[0 .. prefill_len * d]);
    const decode_err = maxAbsDiff(cpu_out[prefill_len * d ..], gpu_out[prefill_len * d ..]);
    try testing.expect(prefill_err <= 1e-4);
    try testing.expect(decode_err <= 1e-4);

    return .{
        .prefill_err = prefill_err,
        .decode_err = decode_err,
        .prefill_gpu_ns = prefill_timing.gpu_duration_ns,
        .decode_gpu_ns = decode_gpu_ns,
    };
}

test "single-command-buffer full Transformer block prefill + cached decode CPU/Metal parity and zero buffer leaks" {
    var device = try metal.Device.initDefault();
    defer device.deinit();
    var kernels = try PhotonKernelLib.init(&device);
    defer kernels.deinit();

    // Case 1: Tiny GQA block (D=64, d_ff=128, 4/2 heads, head_dim=16)
    const r1 = try runTransformerBlockParityCase(
        &device,
        &kernels,
        .{
            .d_model = 64,
            .d_ff = 128,
            .n_heads = 4,
            .n_kv_heads = 2,
            .head_dim = 16,
            .norm_eps = 1e-5,
            .rope_theta = 10000.0,
        },
        7,
        3,
        0x5100,
    );

    // Case 2: Realistic PHOTON non-power-of-2 head_dim=52 GQA block (D=416, d_ff=1024, 8/4 heads)
    const r2 = try runTransformerBlockParityCase(
        &device,
        &kernels,
        .{
            .d_model = 416,
            .d_ff = 1024,
            .n_heads = 8,
            .n_kv_heads = 4,
            .head_dim = 52,
            .norm_eps = 1e-5,
            .rope_theta = 10000.0,
        },
        9,
        2,
        0x5200,
    );

    // Also verify encoding BOTH prefill and a subsequent cached decode step inside a SINGLE
    // command buffer (`command_buffers == 1`, `dispatches == 32`) produces identical results.
    {
        const cfg = metal.TransformerLayerConfig{
            .d_model = 48,
            .d_ff = 96,
            .n_heads = 4,
            .n_kv_heads = 2,
            .head_dim = 12,
            .norm_eps = 1e-5,
            .rope_theta = 10000.0,
        };
        const prefill_len: usize = 5;
        const total_seq: usize = 6;
        const d = cfg.d_model;
        const d_ff = cfg.d_ff;
        const q_dim = cfg.n_heads * cfg.head_dim;
        const kv_dim = cfg.n_kv_heads * cfg.head_dim;

        const attn_norm = try testing.allocator.alloc(f32, d);
        defer testing.allocator.free(attn_norm);
        const w_q = try testing.allocator.alloc(f32, q_dim * d);
        defer testing.allocator.free(w_q);
        const w_k = try testing.allocator.alloc(f32, kv_dim * d);
        defer testing.allocator.free(w_k);
        const w_v = try testing.allocator.alloc(f32, kv_dim * d);
        defer testing.allocator.free(w_v);
        const w_o = try testing.allocator.alloc(f32, d * q_dim);
        defer testing.allocator.free(w_o);
        const ffn_norm = try testing.allocator.alloc(f32, d);
        defer testing.allocator.free(ffn_norm);
        const w_gate = try testing.allocator.alloc(f32, d_ff * d);
        defer testing.allocator.free(w_gate);
        const w_up = try testing.allocator.alloc(f32, d_ff * d);
        defer testing.allocator.free(w_up);
        const w_down = try testing.allocator.alloc(f32, d * d_ff);
        defer testing.allocator.free(w_down);
        const full_in = try testing.allocator.alloc(f32, total_seq * d);
        defer testing.allocator.free(full_in);

        fillPositive(attn_norm, 0x5301, 0.8, 1.2);
        fillDeterministic(w_q, 0x5302, 0.15);
        fillDeterministic(w_k, 0x5303, 0.15);
        fillDeterministic(w_v, 0x5304, 0.15);
        fillDeterministic(w_o, 0x5305, 0.15);
        fillPositive(ffn_norm, 0x5306, 0.8, 1.2);
        fillDeterministic(w_gate, 0x5307, 0.15);
        fillDeterministic(w_up, 0x5308, 0.15);
        fillDeterministic(w_down, 0x5309, 0.1);
        fillDeterministic(full_in, 0x5310, 0.8);

        const cpu_normed = try testing.allocator.alloc(f32, total_seq * d);
        defer testing.allocator.free(cpu_normed);
        const cpu_attn = try testing.allocator.alloc(f32, total_seq * d);
        defer testing.allocator.free(cpu_attn);
        const cpu_mid = try testing.allocator.alloc(f32, total_seq * d);
        defer testing.allocator.free(cpu_mid);
        const cpu_ffn = try testing.allocator.alloc(f32, total_seq * d);
        defer testing.allocator.free(cpu_ffn);
        const cpu_out = try testing.allocator.alloc(f32, total_seq * d);
        defer testing.allocator.free(cpu_out);

        ops.rmsNormRows(full_in, attn_norm, cfg.norm_eps, total_seq, d, cpu_normed);
        try ops.causalAttention(testing.allocator, cpu_normed, w_q, w_k, w_v, w_o, total_seq, d, cfg.n_heads, cfg.n_kv_heads, cfg.head_dim, 0, cfg.rope_theta, cpu_attn);
        for (0..total_seq * d) |i| cpu_mid[i] = full_in[i] + cpu_attn[i];
        ops.rmsNormRows(cpu_mid, ffn_norm, cfg.norm_eps, total_seq, d, cpu_normed);
        try ops.swigluFfn(testing.allocator, cpu_normed, w_gate, w_up, w_down, total_seq, d, d_ff, cpu_ffn);
        for (0..total_seq * d) |i| cpu_out[i] = cpu_mid[i] + cpu_ffn[i];

        var b_attn_norm = try allocAndUpload(&device, f32, attn_norm);
        defer b_attn_norm.deinit();
        var b_wq = try allocAndUpload(&device, f32, w_q);
        defer b_wq.deinit();
        var b_wk = try allocAndUpload(&device, f32, w_k);
        defer b_wk.deinit();
        var b_wv = try allocAndUpload(&device, f32, w_v);
        defer b_wv.deinit();
        var b_wo = try allocAndUpload(&device, f32, w_o);
        defer b_wo.deinit();
        var b_ffn_norm = try allocAndUpload(&device, f32, ffn_norm);
        defer b_ffn_norm.deinit();
        var b_wgate = try allocAndUpload(&device, f32, w_gate);
        defer b_wgate.deinit();
        var b_wup = try allocAndUpload(&device, f32, w_up);
        defer b_wup.deinit();
        var b_wdown = try allocAndUpload(&device, f32, w_down);
        defer b_wdown.deinit();
        var b_in = try allocAndUpload(&device, f32, full_in);
        defer b_in.deinit();
        var b_out = try device.allocShared(total_seq * d * @sizeOf(f32));
        defer b_out.deinit();

        var s_normed = try device.allocShared(prefill_len * d * @sizeOf(f32));
        defer s_normed.deinit();
        var s_q = try device.allocShared(prefill_len * q_dim * @sizeOf(f32));
        defer s_q.deinit();
        var s_k = try device.allocShared(prefill_len * kv_dim * @sizeOf(f32));
        defer s_k.deinit();
        var s_v = try device.allocShared(prefill_len * kv_dim * @sizeOf(f32));
        defer s_v.deinit();
        var s_ctx = try device.allocShared(prefill_len * q_dim * @sizeOf(f32));
        defer s_ctx.deinit();
        var s_sub = try device.allocShared(prefill_len * d * @sizeOf(f32));
        defer s_sub.deinit();
        var s_mid = try device.allocShared(prefill_len * d * @sizeOf(f32));
        defer s_mid.deinit();
        var s_gate = try device.allocShared(prefill_len * d_ff * @sizeOf(f32));
        defer s_gate.deinit();
        var s_up = try device.allocShared(prefill_len * d_ff * @sizeOf(f32));
        defer s_up.deinit();
        var k_cache = try device.allocPrivate(total_seq * kv_dim * @sizeOf(f32));
        defer k_cache.deinit();
        var v_cache = try device.allocPrivate(total_seq * kv_dim * @sizeOf(f32));
        defer v_cache.deinit();

        const weights = metal.TransformerLayerBuffers{
            .attn_norm = BufferSlice.whole(&b_attn_norm),
            .w_q = BufferSlice.whole(&b_wq),
            .w_k = BufferSlice.whole(&b_wk),
            .w_v = BufferSlice.whole(&b_wv),
            .w_o = BufferSlice.whole(&b_wo),
            .ffn_norm = BufferSlice.whole(&b_ffn_norm),
            .w_gate = BufferSlice.whole(&b_wgate),
            .w_up = BufferSlice.whole(&b_wup),
            .w_down = BufferSlice.whole(&b_wdown),
        };
        const scratch = metal.TransformerScratchBuffers{
            .normed = BufferSlice.whole(&s_normed),
            .q = BufferSlice.whole(&s_q),
            .k = BufferSlice.whole(&s_k),
            .v = BufferSlice.whole(&s_v),
            .attn_ctx = BufferSlice.whole(&s_ctx),
            .sub_out = BufferSlice.whole(&s_sub),
            .mid = BufferSlice.whole(&s_mid),
            .ffn_gate = BufferSlice.whole(&s_gate),
            .ffn_up = BufferSlice.whole(&s_up),
        };
        const kv = metal.KvCacheBuffers{
            .k_cache = BufferSlice.whole(&k_cache),
            .v_cache = BufferSlice.whole(&v_cache),
            .max_seq = total_seq,
        };

        var single_cb_profiler = metal.Profiler.init(true);
        var cmd = try device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoder();
        // Prefill 5 tokens + cached decode 1 token inside ONE single command buffer!
        try kernels.encodeTransformerLayer(&enc, cfg, weights, scratch, kv, BufferSlice.whole(&b_in), BufferSlice.whole(&b_out), prefill_len, 0, 0);
        const dec_off: u64 = @intCast(prefill_len * d * @sizeOf(f32));
        try kernels.encodeTransformerLayer(&enc, cfg, weights, scratch, kv, BufferSlice.at(&b_in, dec_off), BufferSlice.at(&b_out, dec_off), 1, prefill_len, prefill_len);
        enc.end();
        const combined_timing = try PhotonKernelLib.submitAndProfile(&cmd, &single_cb_profiler, "transformer_prefill_plus_decode_single_cb");

        try testing.expectEqual(@as(usize, 1), single_cb_profiler.samples().len);
        try testing.expectEqual(@as(u32, 32), combined_timing.dispatch_count);
        try testing.expect(combined_timing.gpu_timestamps_valid);
        try testing.expect(combined_timing.gpu_duration_ns > 0);

        const gpu_out = try testing.allocator.alloc(f32, total_seq * d);
        defer testing.allocator.free(gpu_out);
        try b_out.readSlice(f32, gpu_out);
        const combined_err = maxAbsDiff(cpu_out, gpu_out);
        try testing.expect(combined_err <= 1e-4);

        printStat("[G4-KERNELS] transformer_block: tiny(prefill={e:.3} decode={e:.3} gpu_ns={d}/{d}) realistic416(prefill={e:.3} decode={e:.3} gpu_ns={d}/{d}) single_cb_32disp(err={e:.3} gpu_ns={d})\n", .{
            r1.prefill_err,
            r1.decode_err,
            r1.prefill_gpu_ns,
            r1.decode_gpu_ns,
            r2.prefill_err,
            r2.decode_err,
            r2.prefill_gpu_ns,
            r2.decode_gpu_ns,
            combined_err,
            combined_timing.gpu_duration_ns,
        });
    }

    // Strict zero-leak check after teardown of all temporary buffers.
    try testing.expectEqual(@as(usize, 0), device.accounting.live_buffer_count);
    try testing.expectEqual(@as(u64, 0), device.accounting.totalAllocatedBytes());
}
