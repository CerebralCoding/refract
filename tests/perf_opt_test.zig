const std = @import("std");
const testing = std.testing;
const refract = @import("refract");

const core = refract.core;
const quant = core.quant;
const photon = refract.photon;
const reference = refract.reference;
const generation = refract.generation;
const metal = refract.metal;

const Device = metal.Device;
const PhotonKernelLib = metal.PhotonKernelLib;
const Int8KernelLib = metal.int8_kernels.Int8KernelLib;
const MetalQuantizedMatrixI8 = metal.int8_kernels.MetalQuantizedMatrixI8;
const MetalPhotonWeights = metal.MetalPhotonWeights;
const MetalSession = metal.MetalSession;
const BufferSlice = metal.BufferSlice;

fn fillDeterministicF32(dst: []f32, seed: u64, scale: f32) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    for (dst) |*v| {
        v.* = (rng.float(f32) * 2.0 - 1.0) * scale;
    }
}

fn expectNearSlice(ref: []const f32, got: []const f32, abs_tol: f64) !void {
    try testing.expectEqual(ref.len, got.len);
    var max_err: f64 = 0.0;
    var worst_idx: usize = 0;
    for (ref, got, 0..) |r, g, i| {
        try testing.expect(std.math.isFinite(g));
        const err = @abs(@as(f64, r) - @as(f64, g));
        if (err > max_err) {
            max_err = err;
            worst_idx = i;
        }
    }
    if (max_err > abs_tol) {
        std.debug.print(
            "perf_opt parity mismatch at idx {d}: ref={d:.6} got={d:.6} abs_err={e:.3} > tol={e:.3}\n",
            .{ worst_idx, ref[worst_idx], got[worst_idx], max_err, abs_tol },
        );
        return error.TestExpectedEqual;
    }
}

test "perf_opt: fused INT8 matvec QKV, SwiGLU, AddResidual (M=1 and M=2..3, aligned & odd dims)" {
    const allocator = testing.allocator;
    var device = try Device.initDefault();
    defer device.deinit();

    const live_before = device.accounting.live_buffer_count;
    {
        var ik = try Int8KernelLib.init(&device);
        defer ik.deinit();

        const cases = [_]struct { m: usize, n_q: usize, n_kv: usize, k: usize }{
            .{ .m = 1, .n_q = 192, .n_kv = 64, .k = 128 },
            .{ .m = 1, .n_q = 37, .n_kv = 19, .k = 71 },
            .{ .m = 2, .n_q = 128, .n_kv = 64, .k = 128 },
            .{ .m = 3, .n_q = 41, .n_kv = 17, .k = 67 },
            .{ .m = 4, .n_q = 64, .n_kv = 32, .k = 96 },
        };

        for (cases, 0..) |c, ci| {
            const x = try allocator.alloc(f32, c.m * c.k);
            defer allocator.free(x);
            fillDeterministicF32(x, 1000 + ci, 0.5);

            const wq_f = try allocator.alloc(f32, c.n_q * c.k);
            defer allocator.free(wq_f);
            const wk_f = try allocator.alloc(f32, c.n_kv * c.k);
            defer allocator.free(wk_f);
            const wv_f = try allocator.alloc(f32, c.n_kv * c.k);
            defer allocator.free(wv_f);
            fillDeterministicF32(wq_f, 2000 + ci, 0.25);
            fillDeterministicF32(wk_f, 3000 + ci, 0.25);
            fillDeterministicF32(wv_f, 4000 + ci, 0.25);

            var qq = try quant.quantizeRowWiseI8(allocator, wq_f, c.n_q, c.k);
            defer qq.deinit();
            var qk = try quant.quantizeRowWiseI8(allocator, wk_f, c.n_kv, c.k);
            defer qk.deinit();
            var qv = try quant.quantizeRowWiseI8(allocator, wv_f, c.n_kv, c.k);
            defer qv.deinit();

            const ref_q = try allocator.alloc(f32, c.m * c.n_q);
            defer allocator.free(ref_q);
            const ref_k = try allocator.alloc(f32, c.m * c.n_kv);
            defer allocator.free(ref_k);
            const ref_v = try allocator.alloc(f32, c.m * c.n_kv);
            defer allocator.free(ref_v);
            try quant.matmulI8Ref(x, &qq, null, ref_q, c.m);
            try quant.matmulI8Ref(x, &qk, null, ref_k, c.m);
            try quant.matmulI8Ref(x, &qv, null, ref_v, c.m);

            var mq = try MetalQuantizedMatrixI8.upload(&device, &qq, .private);
            defer mq.deinit();
            var mk = try MetalQuantizedMatrixI8.upload(&device, &qk, .private);
            defer mk.deinit();
            var mv = try MetalQuantizedMatrixI8.upload(&device, &qv, .private);
            defer mv.deinit();

            var bx = try device.allocShared(x.len * @sizeOf(f32));
            defer bx.deinit();
            try bx.writeSlice(f32, x);
            var bq = try device.allocShared(ref_q.len * @sizeOf(f32));
            defer bq.deinit();
            var bk = try device.allocShared(ref_k.len * @sizeOf(f32));
            defer bk.deinit();
            var bv = try device.allocShared(ref_v.len * @sizeOf(f32));
            defer bv.deinit();

            // 1. Fused QKV
            {
                var cmd = try device.beginCommandBuffer();
                defer cmd.deinit();
                var enc = try cmd.beginComputeEncoder();
                try ik.encodeMatvecQkv(
                    &enc,
                    BufferSlice.whole(&bx),
                    mq.weightsSlice(),
                    mq.scalesSlice(),
                    mk.weightsSlice(),
                    mk.scalesSlice(),
                    mv.weightsSlice(),
                    mv.scalesSlice(),
                    BufferSlice.whole(&bq),
                    BufferSlice.whole(&bk),
                    BufferSlice.whole(&bv),
                    c.m,
                    c.n_q,
                    c.n_kv,
                    c.k,
                );
                enc.end();
                _ = try PhotonKernelLib.submitAndProfile(&cmd, null, "test_qkv");
            }
            try expectNearSlice(ref_q, try bq.asSliceConst(f32), 1e-4);
            try expectNearSlice(ref_k, try bk.asSliceConst(f32), 1e-4);
            try expectNearSlice(ref_v, try bv.asSliceConst(f32), 1e-4);

            // 2. Fused SwiGLU (using W_k as gate, W_v as up)
            const ref_swi = try allocator.alloc(f32, c.m * c.n_kv);
            defer allocator.free(ref_swi);
            for (ref_k, ref_v, ref_swi) |g, u, *o| {
                o.* = (g / (1.0 + @exp(-g))) * u;
            }
            {
                var cmd = try device.beginCommandBuffer();
                defer cmd.deinit();
                var enc = try cmd.beginComputeEncoder();
                try ik.encodeMatvecSwiGlu(
                    &enc,
                    BufferSlice.whole(&bx),
                    mk.weightsSlice(),
                    mk.scalesSlice(),
                    mv.weightsSlice(),
                    mv.scalesSlice(),
                    BufferSlice.whole(&bk),
                    c.m,
                    c.n_kv,
                    c.k,
                );
                enc.end();
                _ = try PhotonKernelLib.submitAndProfile(&cmd, null, "test_swiglu");
            }
            try expectNearSlice(ref_swi, try bk.asSliceConst(f32), 1e-4);

            // 3. Fused AddResidual (with bias)
            const res = try allocator.alloc(f32, c.m * c.n_q);
            defer allocator.free(res);
            fillDeterministicF32(res, 5000 + ci, 0.7);
            const bias = try allocator.alloc(f32, c.n_q);
            defer allocator.free(bias);
            fillDeterministicF32(bias, 6000 + ci, 0.2);

            const ref_add = try allocator.alloc(f32, c.m * c.n_q);
            defer allocator.free(ref_add);
            try quant.matmulI8Ref(x, &qq, bias, ref_add, c.m);
            for (ref_add, res) |*o, r| o.* += r;

            var bres = try device.allocShared(res.len * @sizeOf(f32));
            defer bres.deinit();
            try bres.writeSlice(f32, res);
            var bbias = try device.allocShared(bias.len * @sizeOf(f32));
            defer bbias.deinit();
            try bbias.writeSlice(f32, bias);

            {
                var cmd = try device.beginCommandBuffer();
                defer cmd.deinit();
                var enc = try cmd.beginComputeEncoder();
                try ik.encodeMatvecPerRowAddResidual(
                    &enc,
                    BufferSlice.whole(&bx),
                    mq.weightsSlice(),
                    mq.scalesSlice(),
                    BufferSlice.whole(&bbias),
                    BufferSlice.whole(&bres),
                    BufferSlice.whole(&bq),
                    c.m,
                    c.n_q,
                    c.k,
                );
                enc.end();
                _ = try PhotonKernelLib.submitAndProfile(&cmd, null, "test_add_res");
            }
            try expectNearSlice(ref_add, try bq.asSliceConst(f32), 1e-4);
        }
    }
    try testing.expectEqual(live_before, device.accounting.live_buffer_count);
}

test "perf_opt: fused ops (residual_add_rmsnorm[_f16], silu_mul_f16, rope_qk_append[_i8/ring], strided_tail_indexed)" {
    const allocator = testing.allocator;
    var device = try Device.initDefault();
    defer device.deinit();

    const live_before = device.accounting.live_buffer_count;
    {
        var kernels = try PhotonKernelLib.init(&device);
        defer kernels.deinit();

        // 1. residual_add_rmsnorm_f32 + rmsnorm_f32_to_f16 + residual_add_rmsnorm_f32_to_f16 + silu_mul_f32_to_f16
        const rows: usize = 5;
        const dim: usize = 131; // deliberately non-multiple of 4
        const eps: f32 = 1e-5;
        const a = try allocator.alloc(f32, rows * dim);
        defer allocator.free(a);
        const b = try allocator.alloc(f32, rows * dim);
        defer allocator.free(b);
        const w = try allocator.alloc(f32, dim);
        defer allocator.free(w);
        fillDeterministicF32(a, 7101, 0.9);
        fillDeterministicF32(b, 7102, 0.7);
        fillDeterministicF32(w, 7103, 1.2);

        const ref_sum = try allocator.alloc(f32, rows * dim);
        defer allocator.free(ref_sum);
        const ref_norm = try allocator.alloc(f32, rows * dim);
        defer allocator.free(ref_norm);
        const ref_silu = try allocator.alloc(f32, rows * dim);
        defer allocator.free(ref_silu);
        for (0..rows) |r| {
            var ss: f64 = 0.0;
            for (0..dim) |c| {
                const s = a[r * dim + c] + b[r * dim + c];
                ref_sum[r * dim + c] = s;
                ss += @as(f64, s) * @as(f64, s);
                ref_silu[r * dim + c] = (a[r * dim + c] / (1.0 + @exp(-a[r * dim + c]))) * b[r * dim + c];
            }
            const inv: f32 = @floatCast(1.0 / @sqrt(ss / @as(f64, @floatFromInt(dim)) + @as(f64, eps)));
            for (0..dim) |c| {
                ref_norm[r * dim + c] = ref_sum[r * dim + c] * inv * w[c];
            }
        }

        var ba = try device.allocShared(a.len * @sizeOf(f32));
        defer ba.deinit();
        try ba.writeSlice(f32, a);
        var bb = try device.allocShared(b.len * @sizeOf(f32));
        defer bb.deinit();
        try bb.writeSlice(f32, b);
        var bw = try device.allocShared(w.len * @sizeOf(f32));
        defer bw.deinit();
        try bw.writeSlice(f32, w);
        var bsum = try device.allocShared(a.len * @sizeOf(f32));
        defer bsum.deinit();
        var bnorm = try device.allocShared(a.len * @sizeOf(f32));
        defer bnorm.deinit();
        var bf16_a = try device.allocShared(a.len * @sizeOf(u16));
        defer bf16_a.deinit();
        var bf16_b = try device.allocShared(a.len * @sizeOf(u16));
        defer bf16_b.deinit();
        var bf16_c = try device.allocShared(a.len * @sizeOf(u16));
        defer bf16_c.deinit();

        {
            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoder();
            try kernels.encodeResidualAddRmsNorm(&enc, BufferSlice.whole(&ba), BufferSlice.whole(&bb), BufferSlice.whole(&bw), BufferSlice.whole(&bsum), BufferSlice.whole(&bnorm), rows, dim, eps);
            enc.memoryBarrier();
            try kernels.encodeResidualAddRmsNormToF16(&enc, BufferSlice.whole(&ba), BufferSlice.whole(&bb), BufferSlice.whole(&bw), BufferSlice.whole(&bsum), BufferSlice.whole(&bf16_a), rows, dim, eps);
            try kernels.encodeRmsNormToF16(&enc, BufferSlice.whole(&bsum), BufferSlice.whole(&bw), BufferSlice.whole(&bf16_b), rows, dim, eps);
            try kernels.encodeSiluMulToF16(&enc, BufferSlice.whole(&ba), BufferSlice.whole(&bb), BufferSlice.whole(&bf16_c), rows * dim);
            enc.end();
            _ = try PhotonKernelLib.submitAndProfile(&cmd, null, "test_fused_norms");
        }

        try expectNearSlice(ref_sum, try bsum.asSliceConst(f32), 1e-5);
        try expectNearSlice(ref_norm, try bnorm.asSliceConst(f32), 1e-5);
        const f16_a = try bf16_a.asSliceConst(u16);
        const f16_b = try bf16_b.asSliceConst(u16);
        const f16_c = try bf16_c.asSliceConst(u16);
        for (0..rows * dim) |i| {
            const va: f32 = @floatCast(@as(f16, @bitCast(f16_a[i])));
            const vb: f32 = @floatCast(@as(f16, @bitCast(f16_b[i])));
            const vc: f32 = @floatCast(@as(f16, @bitCast(f16_c[i])));
            try testing.expectApproxEqAbs(@as(f32, @floatCast(@as(f16, @floatCast(ref_norm[i])))), va, 2e-3);
            try testing.expectApproxEqAbs(@as(f32, @floatCast(@as(f16, @floatCast(ref_norm[i])))), vb, 2e-3);
            try testing.expectApproxEqAbs(@as(f32, @floatCast(@as(f16, @floatCast(ref_silu[i])))), vc, 2e-3);
        }

        // 2. Fused rope_qk_swa_ring_append_f32 vs separate rope + kv_ring_append
        const seq_len: usize = 3;
        const n_heads: usize = 6;
        const n_kv: usize = 2;
        const hd: usize = 64;
        const ring_cap: usize = 17;
        const tok_pos: usize = 15; // wraps across ring boundary!
        const rope_pos: usize = 17;

        const q_in = try allocator.alloc(f32, seq_len * n_heads * hd);
        defer allocator.free(q_in);
        const k_in = try allocator.alloc(f32, seq_len * n_kv * hd);
        defer allocator.free(k_in);
        const v_in = try allocator.alloc(f32, seq_len * n_kv * hd);
        defer allocator.free(v_in);
        fillDeterministicF32(q_in, 7201, 0.8);
        fillDeterministicF32(k_in, 7202, 0.8);
        fillDeterministicF32(v_in, 7203, 0.8);

        var q_ref = try device.allocShared(q_in.len * @sizeOf(f32));
        defer q_ref.deinit();
        try q_ref.writeSlice(f32, q_in);
        var k_ref = try device.allocShared(k_in.len * @sizeOf(f32));
        defer k_ref.deinit();
        try k_ref.writeSlice(f32, k_in);
        var v_buf = try device.allocShared(v_in.len * @sizeOf(f32));
        defer v_buf.deinit();
        try v_buf.writeSlice(f32, v_in);
        var kr_ref = try device.allocShared(ring_cap * n_kv * hd * @sizeOf(f32));
        defer kr_ref.deinit();
        @memset(try kr_ref.asSliceMut(f32), 0.0);
        var vr_ref = try device.allocShared(ring_cap * n_kv * hd * @sizeOf(f32));
        defer vr_ref.deinit();
        @memset(try vr_ref.asSliceMut(f32), 0.0);

        var q_got = try device.allocShared(q_in.len * @sizeOf(f32));
        defer q_got.deinit();
        try q_got.writeSlice(f32, q_in);
        var k_got = try device.allocShared(k_in.len * @sizeOf(f32));
        defer k_got.deinit();
        try k_got.writeSlice(f32, k_in);
        var kr_got = try device.allocShared(ring_cap * n_kv * hd * @sizeOf(f32));
        defer kr_got.deinit();
        @memset(try kr_got.asSliceMut(f32), 0.0);
        var vr_got = try device.allocShared(ring_cap * n_kv * hd * @sizeOf(f32));
        defer vr_got.deinit();
        @memset(try vr_got.asSliceMut(f32), 0.0);

        {
            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoder();
            try kernels.encodeRopeInPlace(&enc, BufferSlice.whole(&q_ref), seq_len, n_heads, hd, rope_pos, 10000.0);
            try kernels.encodeRopeInPlace(&enc, BufferSlice.whole(&k_ref), seq_len, n_kv, hd, rope_pos, 10000.0);
            enc.memoryBarrier();
            try kernels.encodeKvRingAppend(&enc, BufferSlice.whole(&k_ref), BufferSlice.whole(&v_buf), BufferSlice.whole(&kr_ref), BufferSlice.whole(&vr_ref), seq_len, n_kv, hd, tok_pos, ring_cap);
            try kernels.encodeRopeQkSwaRingAppend(&enc, BufferSlice.whole(&q_got), BufferSlice.whole(&k_got), BufferSlice.whole(&v_buf), BufferSlice.whole(&kr_got), BufferSlice.whole(&vr_got), seq_len, n_heads, n_kv, hd, rope_pos, tok_pos, ring_cap, 10000.0);
            enc.end();
            _ = try PhotonKernelLib.submitAndProfile(&cmd, null, "test_rope_ring");
        }
        try expectNearSlice(try q_ref.asSliceConst(f32), try q_got.asSliceConst(f32), 1e-6);
        try expectNearSlice(try kr_ref.asSliceConst(f32), try kr_got.asSliceConst(f32), 1e-6);
        try expectNearSlice(try vr_ref.asSliceConst(f32), try vr_got.asSliceConst(f32), 1e-6);

        // 3. Fused rope_qk_kv_append_i8_f32 vs separate rope + kv_cache_append_i8
        try q_got.writeSlice(f32, q_in);
        try k_got.writeSlice(f32, k_in);
        var ki8_ref = try device.allocShared(ring_cap * n_kv * hd);
        defer ki8_ref.deinit();
        var vi8_ref = try device.allocShared(ring_cap * n_kv * hd);
        defer vi8_ref.deinit();
        var ks_ref = try device.allocShared(ring_cap * n_kv * @sizeOf(f32));
        defer ks_ref.deinit();
        var vs_ref = try device.allocShared(ring_cap * n_kv * @sizeOf(f32));
        defer vs_ref.deinit();

        var ki8_got = try device.allocShared(ring_cap * n_kv * hd);
        defer ki8_got.deinit();
        var vi8_got = try device.allocShared(ring_cap * n_kv * hd);
        defer vi8_got.deinit();
        var ks_got = try device.allocShared(ring_cap * n_kv * @sizeOf(f32));
        defer ks_got.deinit();
        var vs_got = try device.allocShared(ring_cap * n_kv * @sizeOf(f32));
        defer vs_got.deinit();
        @memset(try ki8_ref.asBytesMut(), 0);
        @memset(try vi8_ref.asBytesMut(), 0);
        @memset(try ki8_got.asBytesMut(), 0);
        @memset(try vi8_got.asBytesMut(), 0);
        @memset(try ks_ref.asSliceMut(f32), 0.0);
        @memset(try vs_ref.asSliceMut(f32), 0.0);
        @memset(try ks_got.asSliceMut(f32), 0.0);
        @memset(try vs_got.asSliceMut(f32), 0.0);

        {
            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoder();
            try kernels.encodeKvCacheAppendI8(&enc, BufferSlice.whole(&k_ref), BufferSlice.whole(&v_buf), BufferSlice.whole(&ki8_ref), BufferSlice.whole(&vi8_ref), BufferSlice.whole(&ks_ref), BufferSlice.whole(&vs_ref), seq_len, n_kv, hd, 4, ring_cap);
            try kernels.encodeRopeQkKvAppendI8(&enc, BufferSlice.whole(&q_got), BufferSlice.whole(&k_got), BufferSlice.whole(&v_buf), BufferSlice.whole(&ki8_got), BufferSlice.whole(&vi8_got), BufferSlice.whole(&ks_got), BufferSlice.whole(&vs_got), seq_len, n_heads, n_kv, hd, rope_pos, 4, ring_cap, 10000.0);
            enc.end();
            _ = try PhotonKernelLib.submitAndProfile(&cmd, null, "test_rope_kvi8");
        }
        try expectNearSlice(try q_ref.asSliceConst(f32), try q_got.asSliceConst(f32), 1e-6);
        try expectNearSlice(try ks_ref.asSliceConst(f32), try ks_got.asSliceConst(f32), 1e-6);
        try expectNearSlice(try vs_ref.asSliceConst(f32), try vs_got.asSliceConst(f32), 1e-6);
        try testing.expectEqualSlices(u8, try ki8_ref.asBytesConst(), try ki8_got.asBytesConst());
        try testing.expectEqualSlices(u8, try vi8_ref.asBytesConst(), try vi8_got.asBytesConst());

        // 4. kv_cache_append_strided_tail_indexed_f32 scattering non-contiguous slots [3, 0, 2]
        const n_blk: usize = 3;
        const span_len: usize = 8;
        const keep_tail: usize = 4;
        const kv_dim: usize = 16;
        const max_seq: usize = 4 * keep_tail;
        const k_src_host = try allocator.alloc(f32, n_blk * span_len * kv_dim);
        defer allocator.free(k_src_host);
        const v_src_host = try allocator.alloc(f32, n_blk * span_len * kv_dim);
        defer allocator.free(v_src_host);
        fillDeterministicF32(k_src_host, 7301, 1.0);
        fillDeterministicF32(v_src_host, 7302, 1.0);

        var bk_src = try device.allocShared(k_src_host.len * @sizeOf(f32));
        defer bk_src.deinit();
        try bk_src.writeSlice(f32, k_src_host);
        var bv_src = try device.allocShared(v_src_host.len * @sizeOf(f32));
        defer bv_src.deinit();
        try bv_src.writeSlice(f32, v_src_host);
        var bk_dst = try device.allocShared(max_seq * kv_dim * @sizeOf(f32));
        defer bk_dst.deinit();
        var bv_dst = try device.allocShared(max_seq * kv_dim * @sizeOf(f32));
        defer bv_dst.deinit();
        @memset(try bk_dst.asSliceMut(f32), -99.0);
        @memset(try bv_dst.asSliceMut(f32), -99.0);
        var bslots = try device.allocShared(n_blk * @sizeOf(u32));
        defer bslots.deinit();
        const dst_slots = [_]u32{ 3, 0, 2 };
        try bslots.writeSlice(u32, &dst_slots);

        {
            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoder();
            try kernels.encodeKvCacheAppendStridedTailIndexed(&enc, BufferSlice.whole(&bk_src), BufferSlice.whole(&bv_src), BufferSlice.whole(&bk_dst), BufferSlice.whole(&bv_dst), BufferSlice.whole(&bslots), n_blk, span_len, keep_tail, 2, 8, max_seq);
            enc.end();
            _ = try PhotonKernelLib.submitAndProfile(&cmd, null, "test_tail_indexed");
        }
        const k_dst_slice = try bk_dst.asSliceConst(f32);
        const v_dst_slice = try bv_dst.asSliceConst(f32);
        for (dst_slots, 0..) |slot, bi| {
            for (0..keep_tail) |ti| {
                const src_row = bi * span_len + (span_len - keep_tail) + ti;
                const dst_row = @as(usize, slot) * keep_tail + ti;
                try testing.expectEqualSlices(f32, k_src_host[src_row * kv_dim .. (src_row + 1) * kv_dim], k_dst_slice[dst_row * kv_dim .. (dst_row + 1) * kv_dim]);
                try testing.expectEqualSlices(f32, v_src_host[src_row * kv_dim .. (src_row + 1) * kv_dim], v_dst_slice[dst_row * kv_dim .. (dst_row + 1) * kv_dim]);
            }
        }
        // Unwritten slot 1 must remain untouched (-99.0)
        for (k_dst_slice[keep_tail * kv_dim .. 2 * keep_tail * kv_dim]) |v| {
            try testing.expectEqual(@as(f32, -99.0), v);
        }
    }
    try testing.expectEqual(live_before, device.accounting.live_buffer_count);
}

test "perf_opt: 2-stage GPU argmax_f32 matches CPU greedy with exact tie-breaking and non-finite detection" {
    const allocator = testing.allocator;
    var device = try Device.initDefault();
    defer device.deinit();

    const live_before = device.accounting.live_buffer_count;
    {
        var kernels = try PhotonKernelLib.init(&device);
        defer kernels.deinit();

        const vocabs = [_]usize{ 17, 4096, 49152 };
        var scratch_vals = try device.allocPrivate(metal.photon_kernels.ARGMAX_MAX_BLOCKS * @sizeOf(f32));
        defer scratch_vals.deinit();
        var scratch_idxs = try device.allocPrivate(metal.photon_kernels.ARGMAX_MAX_BLOCKS * @sizeOf(u32));
        defer scratch_idxs.deinit();
        var out_tok = try device.allocShared(@sizeOf(u32));
        defer out_tok.deinit();

        for (vocabs, 0..) |v, vi| {
            var logits_buf = try device.allocShared(v * @sizeOf(f32));
            defer logits_buf.deinit();
            const logits = try logits_buf.asSliceMut(f32);
            fillDeterministicF32(logits, 8100 + vi, 5.0);

            // Case A: standard random logits
            var greedy = try generation.Sampler.init(.{ .mode = .greedy });
            const cpu_tok = try greedy.sample(allocator, logits);
            {
                var cmd = try device.beginCommandBuffer();
                defer cmd.deinit();
                var enc = try cmd.beginComputeEncoder();
                try kernels.encodeArgmax(&enc, BufferSlice.whole(&logits_buf), BufferSlice.whole(&scratch_vals), BufferSlice.whole(&scratch_idxs), BufferSlice.whole(&out_tok), v);
                enc.end();
                _ = try PhotonKernelLib.submitAndProfile(&cmd, null, "argmax_rand");
            }
            try testing.expectEqual(cpu_tok, (try out_tok.asSliceConst(u32))[0]);

            // Case B: exact lowest-index tie across distant stage-1 blocks
            @memset(logits, -10.0);
            const first_tie: usize = if (v > 10) 7 else 1;
            const second_tie: usize = v - 2;
            logits[first_tie] = 3.25;
            logits[second_tie] = 3.25;
            {
                var cmd = try device.beginCommandBuffer();
                defer cmd.deinit();
                var enc = try cmd.beginComputeEncoder();
                try kernels.encodeArgmax(&enc, BufferSlice.whole(&logits_buf), BufferSlice.whole(&scratch_vals), BufferSlice.whole(&scratch_idxs), BufferSlice.whole(&out_tok), v);
                enc.end();
                _ = try PhotonKernelLib.submitAndProfile(&cmd, null, "argmax_tie");
            }
            try testing.expectEqual(@as(u32, @intCast(first_tie)), (try out_tok.asSliceConst(u32))[0]);

            // Case C: non-finite detection (NaN and +Inf)
            logits[v / 2] = std.math.nan(f32);
            {
                var cmd = try device.beginCommandBuffer();
                defer cmd.deinit();
                var enc = try cmd.beginComputeEncoder();
                try kernels.encodeArgmax(&enc, BufferSlice.whole(&logits_buf), BufferSlice.whole(&scratch_vals), BufferSlice.whole(&scratch_idxs), BufferSlice.whole(&out_tok), v);
                enc.end();
                _ = try PhotonKernelLib.submitAndProfile(&cmd, null, "argmax_nan");
            }
            try testing.expectEqual(metal.photon_kernels.ARGMAX_NON_FINITE_SENTINEL, (try out_tok.asSliceConst(u32))[0]);

            logits[v / 2] = std.math.inf(f32);
            {
                var cmd = try device.beginCommandBuffer();
                defer cmd.deinit();
                var enc = try cmd.beginComputeEncoder();
                try kernels.encodeArgmax(&enc, BufferSlice.whole(&logits_buf), BufferSlice.whole(&scratch_vals), BufferSlice.whole(&scratch_idxs), BufferSlice.whole(&out_tok), v);
                enc.end();
                _ = try PhotonKernelLib.submitAndProfile(&cmd, null, "argmax_inf");
            }
            try testing.expectEqual(metal.photon_kernels.ARGMAX_NON_FINITE_SENTINEL, (try out_tok.asSliceConst(u32))[0]);
        }
    }
    try testing.expectEqual(live_before, device.accounting.live_buffer_count);
}

test "perf_opt: multi-step fused CB greedy decode bit-identical to single-step (with & without mid-batch EOS)" {
    const allocator = testing.allocator;
    var device = try Device.initDefault();
    defer device.deinit();

    const live_before = device.accounting.live_buffer_count;
    {
        var kernels = try PhotonKernelLib.init(&device);
        defer kernels.deinit();
        var ik = try Int8KernelLib.init(&device);
        defer ik.deinit();

        const cfg = try photon.PhotonConfig.initLevels(&.{ 4, 4 }, &.{ 2, 2 }, .{
            .vocab_size = 128,
            .d_0_enc = 32,
            .d_model = 128,
            .d_ff = 256,
            .n_heads = 4,
            .n_kv_heads = 2,
            .head_dim = 32,
            .n_layers = 2,
            .local_swa_window = 32,
            .sparse_recall_top_k = 2,
            .lightning_indexer_dim = 32,
            .lightning_indexer_heads = 2,
        });
        var cpu_w = try reference.initSyntheticWeights(allocator, cfg, 9001);
        defer cpu_w.deinit();
        var gpu_w = try MetalPhotonWeights.uploadFromPhotonWeights(allocator, &device, &cpu_w, .{
            .precision = .i8_row_f16,
        });
        defer gpu_w.deinit();

        const prompt = try reference.generateTokens(allocator, cfg.vocab_size, 96, 9002);
        defer allocator.free(prompt);

        // 1. K=0 and K=4 ignore_eos=true over 36 tokens (crosses multiple C_1=4 & meta=16 boundaries)
        for ([_]u32{ 0, 2 }) |k_val| {
            var sess_single = try MetalSession.initWithKvPrecision(allocator, &device, &kernels, &ik, &gpu_w, .{
                .mode = .rec_gen,
                .max_context_tokens = 256,
                .ignore_eos = true,
                .sparse_recall_top_k_override = k_val,
                .sampling = .{ .mode = .greedy },
            }, .i8);
            defer sess_single.deinit();

            var sess_fused = try MetalSession.initWithKvPrecision(allocator, &device, &kernels, &ik, &gpu_w, .{
                .mode = .rec_gen,
                .max_context_tokens = 256,
                .ignore_eos = true,
                .sparse_recall_top_k_override = k_val,
                .sampling = .{ .mode = .greedy },
            }, .i8);
            defer sess_fused.deinit();

            try sess_single.prefill(prompt);
            try sess_fused.prefill(prompt);

            var single_toks: [36]u32 = undefined;
            for (0..36) |i| {
                const st = try sess_single.stepToken();
                single_toks[i] = st.token;
            }

            var fused_res = try sess_fused.generate(allocator, .{
                .max_new_tokens = 36,
                .capture_pre_sample_logits = false,
            });
            defer fused_res.deinit();

            try testing.expectEqualSlices(u32, &single_toks, fused_res.tokens);
            try testing.expectEqual(sess_single.counters, sess_fused.counters);
            try expectNearSlice(try sess_single.nextLogits(), try sess_fused.nextLogits(), 0.0);
            // Multi-step fusion must submit far fewer CBs than 36
            try testing.expect(sess_fused.gpu_stats.decode_command_buffers <= 8);
        }

        // 2. Mid-batch EOS trigger: pick the 4th emitted token (`idx == 3`) as `eos_token_id`
        //    so EOS hits inside the first 8-step fused batch!
        var probe_sess = try MetalSession.initWithKvPrecision(allocator, &device, &kernels, &ik, &gpu_w, .{
            .mode = .rec_gen,
            .max_context_tokens = 256,
            .ignore_eos = true,
            .sparse_recall_top_k_override = 0,
            .sampling = .{ .mode = .greedy },
        }, .i8);
        defer probe_sess.deinit();
        try probe_sess.prefill(prompt);
        var target_eos: u32 = 0;
        for (0..4) |i| {
            const st = try probe_sess.stepToken();
            if (i == 3) target_eos = st.token;
        }

        var eos_single = try MetalSession.initWithKvPrecision(allocator, &device, &kernels, &ik, &gpu_w, .{
            .mode = .rec_gen,
            .max_context_tokens = 256,
            .eos_token_id = target_eos,
            .ignore_eos = false,
            .sparse_recall_top_k_override = 0,
            .sampling = .{ .mode = .greedy },
        }, .i8);
        defer eos_single.deinit();

        var eos_fused = try MetalSession.initWithKvPrecision(allocator, &device, &kernels, &ik, &gpu_w, .{
            .mode = .rec_gen,
            .max_context_tokens = 256,
            .eos_token_id = target_eos,
            .ignore_eos = false,
            .sparse_recall_top_k_override = 0,
            .sampling = .{ .mode = .greedy },
        }, .i8);
        defer eos_fused.deinit();

        try eos_single.prefill(prompt);
        try eos_fused.prefill(prompt);

        var single_eos_toks: std.ArrayList(u32) = .empty;
        defer single_eos_toks.deinit(allocator);
        for (0..16) |_| {
            const st = try eos_single.stepToken();
            try single_eos_toks.append(allocator, st.token);
            if (st.is_eos) break;
        }

        var fused_eos_res = try eos_fused.generate(allocator, .{
            .max_new_tokens = 16,
            .capture_pre_sample_logits = false,
        });
        defer fused_eos_res.deinit();

        try testing.expectEqual(generation.StopReason.eos, fused_eos_res.stop_reason);
        try testing.expectEqualSlices(u32, single_eos_toks.items, fused_eos_res.tokens);
        try testing.expectEqual(eos_single.counters, eos_fused.counters);
        try expectNearSlice(try eos_single.nextLogits(), try eos_fused.nextLogits(), 0.0);
        const rec_s = try eos_single.readActiveTokenRec(allocator);
        defer allocator.free(rec_s);
        const rec_f = try eos_fused.readActiveTokenRec(allocator);
        defer allocator.free(rec_f);
        try expectNearSlice(rec_s, rec_f, 0.0);
    }
    try testing.expectEqual(live_before, device.accounting.live_buffer_count);
}

test "perf_opt: incremental recall-slot dedup cache is 0.0 ULP bit-identical and resets cleanly" {
    const allocator = testing.allocator;
    var device = try Device.initDefault();
    defer device.deinit();

    const live_before = device.accounting.live_buffer_count;
    {
        var kernels = try PhotonKernelLib.init(&device);
        defer kernels.deinit();
        var ik = try Int8KernelLib.init(&device);
        defer ik.deinit();

        const cfg = try photon.PhotonConfig.initLevels(&.{ 4, 4 }, &.{ 2, 2 }, .{
            .vocab_size = 128,
            .d_0_enc = 64,
            .d_model = 256,
            .d_ff = 512,
            .n_heads = 4,
            .n_kv_heads = 2,
            .head_dim = 64,
            .n_layers = 2,
            .local_swa_window = 32,
            .sparse_recall_top_k = 4,
            .lightning_indexer_dim = 32,
            .lightning_indexer_heads = 2,
        });
        var cpu_w = try reference.initSyntheticWeights(allocator, cfg, 9501);
        defer cpu_w.deinit();
        var gpu_w = try MetalPhotonWeights.uploadFromPhotonWeights(allocator, &device, &cpu_w, .{
            .precision = .i8_row_f16,
        });
        defer gpu_w.deinit();

        // 160-token prompt (> W=32) + 48 decode tokens (3 meta-boundaries of 16 tokens each)
        const prompt = try reference.generateTokens(allocator, cfg.vocab_size, 160, 9502);
        defer allocator.free(prompt);

        var sess_full = try MetalSession.initWithKvPrecision(allocator, &device, &kernels, &ik, &gpu_w, .{
            .mode = .rec_gen,
            .max_context_tokens = 320,
            .ignore_eos = true,
            .sparse_recall_top_k_override = 4,
            .sampling = .{ .mode = .greedy },
        }, .i8);
        defer sess_full.deinit();
        sess_full.setRecallDedupEnabled(false);

        var sess_dedup = try MetalSession.initWithKvPrecision(allocator, &device, &kernels, &ik, &gpu_w, .{
            .mode = .rec_gen,
            .max_context_tokens = 320,
            .ignore_eos = true,
            .sparse_recall_top_k_override = 4,
            .sampling = .{ .mode = .greedy },
        }, .i8);
        defer sess_dedup.deinit();
        sess_dedup.setRecallDedupEnabled(true);

        try sess_full.prefill(prompt);
        try sess_dedup.prefill(prompt);

        var res_full = try sess_full.generate(allocator, .{ .max_new_tokens = 48, .capture_pre_sample_logits = false });
        defer res_full.deinit();
        var res_dedup = try sess_dedup.generate(allocator, .{ .max_new_tokens = 48, .capture_pre_sample_logits = false });
        defer res_dedup.deinit();

        // Exact 0.0 ULP bit-identical tokens, counters, and final logits
        try testing.expectEqualSlices(u32, res_full.tokens, res_dedup.tokens);
        try testing.expectEqual(sess_full.counters, sess_dedup.counters);
        try expectNearSlice(try sess_full.nextLogits(), try sess_dedup.nextLogits(), 0.0);

        // Dedup cache must have reused at least some slots vs full re-materialization
        try testing.expectEqual(@as(u64, 0), sess_full.gpu_stats.recall_blocks_reused);
        try testing.expect(sess_dedup.gpu_stats.recall_blocks_reused > 0);
        try testing.expect(sess_dedup.gpu_stats.recall_blocks_materialized < sess_full.gpu_stats.recall_blocks_materialized);

        // Verify reset() & cancel() cleanly invalidate resident cache and re-run matches bit-identically
        try sess_dedup.reset();
        try testing.expectEqual(@as(usize, 0), sess_dedup.resident_recall_count);
        try sess_dedup.prefill(prompt);
        var res_after_reset = try sess_dedup.generate(allocator, .{ .max_new_tokens = 48, .capture_pre_sample_logits = false });
        defer res_after_reset.deinit();
        try testing.expectEqualSlices(u32, res_full.tokens, res_after_reset.tokens);
        try expectNearSlice(try sess_full.nextLogits(), try sess_dedup.nextLogits(), 0.0);

        sess_dedup.cancel();
        try testing.expectEqual(@as(usize, 0), sess_dedup.resident_recall_count);
    }
    try testing.expectEqual(live_before, device.accounting.live_buffer_count);
}
