const std = @import("std");
const testing = std.testing;
const refract = @import("refract");

const core = refract.core;
const quant = core.quant;
const metal = refract.metal;
const int8 = metal.int8_kernels;
const gdn = metal.gdn_kernels;
const pk = metal.photon_kernels;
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
            "parity mismatch at idx {d}: ref={d:.6} got={d:.6} abs_err={e:.3} > tol={e:.3}\n",
            .{ worst_idx, ref[worst_idx], got[worst_idx], max_err, abs_tol },
        );
        return error.TestExpectedEqual;
    }
}

fn relRmsError(ref: []const f32, got: []const f32) f64 {
    std.debug.assert(ref.len == got.len);
    var num: f64 = 0.0;
    var den: f64 = 0.0;
    for (ref, got) |r, g| {
        const d = @as(f64, r) - @as(f64, g);
        num += d * d;
        den += @as(f64, r) * @as(f64, r);
    }
    return if (den > 0.0) @sqrt(num / den) else @sqrt(num);
}

fn cpuMatmulRowMajor(
    x: []const f32,
    w: []const f32,
    bias: ?[]const f32,
    out: []f32,
    m: usize,
    n: usize,
    k: usize,
) void {
    for (0..m) |mi| {
        for (0..n) |ni| {
            var acc: f64 = if (bias) |b| @as(f64, b[ni]) else 0.0;
            for (0..k) |ki| {
                acc += @as(f64, x[mi * k + ki]) * @as(f64, w[ni * k + ki]);
            }
            out[mi * n + ni] = @floatCast(acc);
        }
    }
}

fn cpuSoftplusF64(x: f64) f64 {
    return if (x > 20.0) x else @log(1.0 + @exp(x));
}

fn cpuGdnConvRef(
    qkv_in: []const f32,
    conv_w: []const f32,
    conv_state: []f32,
    qkv_out: []f32,
    seq_len: usize,
    conv_dim: usize,
    kernel_size: usize,
) void {
    const hist_len = kernel_size - 1;
    for (0..conv_dim) |c| {
        const w_base = c * kernel_size;
        var hist: [8]f64 = @splat(0.0);
        for (0..hist_len) |j| hist[j] = conv_state[w_base + j];
        for (0..seq_len) |t| {
            const x_cur: f64 = qkv_in[t * conv_dim + c];
            var acc: f64 = 0.0;
            for (0..hist_len) |j| acc += @as(f64, conv_w[w_base + j]) * hist[j];
            acc += @as(f64, conv_w[w_base + hist_len]) * x_cur;
            qkv_out[t * conv_dim + c] = @floatCast(acc / (1.0 + @exp(-acc)));
            if (hist_len > 0) {
                for (0..hist_len - 1) |j| hist[j] = hist[j + 1];
                hist[hist_len - 1] = x_cur;
            }
        }
        for (0..hist_len) |j| conv_state[w_base + j] = @floatCast(hist[j]);
    }
}

fn cpuGdnRecurrenceRef(
    allocator: std.mem.Allocator,
    qkv_conv: []const f32,
    z_in: []const f32,
    a_in: []const f32,
    b_in: []const f32,
    a_log: []const f32,
    dt_bias: []const f32,
    norm_w: []const f32,
    state: []f32,
    out: []f32,
    seq_len: usize,
    num_k_heads: usize,
    num_v_heads: usize,
    d_k: usize,
    d_v: usize,
    norm_eps: f32,
) !void {
    const key_dim = num_k_heads * d_k;
    const val_dim = num_v_heads * d_v;
    const conv_dim = 2 * key_dim + val_dim;
    const gva = num_v_heads / num_k_heads;
    const q_scale: f64 = 1.0 / @sqrt(@as(f64, @floatFromInt(d_k)));

    const q_hat = try allocator.alloc(f64, d_k);
    defer allocator.free(q_hat);
    const k_hat = try allocator.alloc(f64, d_k);
    defer allocator.free(k_hat);
    const o_buf = try allocator.alloc(f64, d_v);
    defer allocator.free(o_buf);

    for (0..seq_len) |t| {
        const qkv_t = qkv_conv[t * conv_dim ..];
        for (0..num_v_heads) |h_v| {
            const h_k = h_v / gva;
            const q_ptr = qkv_t[h_k * d_k ..][0..d_k];
            const k_ptr = qkv_t[key_dim + h_k * d_k ..][0..d_k];
            const v_ptr = qkv_t[2 * key_dim + h_v * d_v ..][0..d_v];
            const z_ptr = z_in[t * val_dim + h_v * d_v ..][0..d_v];
            const S_h = state[h_v * d_k * d_v ..][0 .. d_k * d_v];
            const out_h = out[t * val_dim + h_v * d_v ..][0..d_v];

            var q_sq: f64 = 0.0;
            var k_sq: f64 = 0.0;
            for (0..d_k) |i| {
                q_sq += @as(f64, q_ptr[i]) * @as(f64, q_ptr[i]);
                k_sq += @as(f64, k_ptr[i]) * @as(f64, k_ptr[i]);
            }
            const inv_q = (1.0 / @sqrt(q_sq + 1e-6)) * q_scale;
            const inv_k = 1.0 / @sqrt(k_sq + 1e-6);
            for (0..d_k) |i| {
                q_hat[i] = @as(f64, q_ptr[i]) * inv_q;
                k_hat[i] = @as(f64, k_ptr[i]) * inv_k;
            }

            const ab_idx = t * num_v_heads + h_v;
            const beta: f64 = 1.0 / (1.0 + @exp(-@as(f64, b_in[ab_idx])));
            const g_val: f64 = -@exp(@as(f64, a_log[h_v])) * cpuSoftplusF64(@as(f64, a_in[ab_idx]) + @as(f64, dt_bias[h_v]));
            const decay: f64 = @exp(g_val);

            var o_sq: f64 = 0.0;
            for (0..d_v) |j| {
                var kv_mem: f64 = 0.0;
                for (0..d_k) |i| {
                    kv_mem += (@as(f64, S_h[i * d_v + j]) * decay) * k_hat[i];
                }
                const delta_j = (@as(f64, v_ptr[j]) - kv_mem) * beta;
                var o_j: f64 = 0.0;
                for (0..d_k) |i| {
                    const s_new = @as(f64, S_h[i * d_v + j]) * decay + k_hat[i] * delta_j;
                    S_h[i * d_v + j] = @floatCast(s_new);
                    o_j += s_new * q_hat[i];
                }
                o_buf[j] = o_j;
                o_sq += o_j * o_j;
            }

            const inv_rms = 1.0 / @sqrt(o_sq / @as(f64, @floatFromInt(d_v)) + @as(f64, norm_eps));
            for (0..d_v) |j| {
                const zj: f64 = z_ptr[j];
                const silu_z = zj / (1.0 + @exp(-zj));
                out_h[j] = @floatCast(o_buf[j] * inv_rms * @as(f64, norm_w[j]) * silu_z);
            }
        }
    }
}

fn cpuPartialRopeInPlace(
    data: []f32,
    seq_len: usize,
    n_heads: usize,
    head_dim: usize,
    rotary_dim: usize,
    pos_offset: usize,
    rope_theta: f32,
) void {
    const half_rot = rotary_dim / 2;
    for (0..seq_len) |s| {
        const pos: f64 = @floatFromInt(pos_offset + s);
        for (0..n_heads) |h| {
            const base = (s * n_heads + h) * head_dim;
            for (0..half_rot) |i| {
                const exponent = @as(f64, @floatFromInt(2 * i)) / @as(f64, @floatFromInt(rotary_dim));
                const inv_freq = 1.0 / std.math.pow(f64, @as(f64, rope_theta), exponent);
                const angle = pos * inv_freq;
                const c = @cos(angle);
                const sn = @sin(angle);
                const x0: f64 = data[base + i];
                const x1: f64 = data[base + i + half_rot];
                data[base + i] = @floatCast(x0 * c - x1 * sn);
                data[base + i + half_rot] = @floatCast(x1 * c + x0 * sn);
            }
        }
    }
}

fn cpuCausalSdpaRef(
    allocator: std.mem.Allocator,
    q: []const f32,
    k_cache: []const f32,
    v_cache: []const f32,
    out: []f32,
    q_len: usize,
    kv_len: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    q_pos_offset: usize,
) !void {
    const scale: f64 = 1.0 / @sqrt(@as(f64, @floatFromInt(head_dim)));
    const gqa = n_heads / n_kv_heads;
    const scores = try allocator.alloc(f64, kv_len);
    defer allocator.free(scores);

    for (0..q_len) |qi| {
        const valid_kv = @min(kv_len, q_pos_offset + qi + 1);
        for (0..n_heads) |h| {
            const kvh = h / gqa;
            const q_base = (qi * n_heads + h) * head_dim;
            var max_s: f64 = -std.math.inf(f64);
            for (0..valid_kv) |kp| {
                const k_base = (kp * n_kv_heads + kvh) * head_dim;
                var dot: f64 = 0.0;
                for (0..head_dim) |d| dot += @as(f64, q[q_base + d]) * @as(f64, k_cache[k_base + d]);
                const s = dot * scale;
                scores[kp] = s;
                if (s > max_s) max_s = s;
            }
            var sum_e: f64 = 0.0;
            for (0..valid_kv) |kp| {
                scores[kp] = @exp(scores[kp] - max_s);
                sum_e += scores[kp];
            }
            const inv_sum = if (sum_e > 0.0) 1.0 / sum_e else 0.0;
            for (0..head_dim) |d| {
                var acc: f64 = 0.0;
                for (0..valid_kv) |kp| {
                    const v_base = (kp * n_kv_heads + kvh) * head_dim;
                    acc += scores[kp] * inv_sum * @as(f64, v_cache[v_base + d]);
                }
                out[q_base + d] = @floatCast(acc);
            }
        }
    }
}

test "GdnKernelLib init, conv1d+silu, recurrence step/prefill (hd=16 & hd=128), full Q/KV prep, partial RoPE, and output gate parity" {
    const allocator = testing.allocator;
    var device = try metal.Device.initDefault();
    defer device.deinit();

    var lib = try gdn.GdnKernelLib.init(&device);
    defer lib.deinit();

    // 1. GDN Conv1D + SiLU + Recurrence (both tiny hd=16 and Qwen3.8 hd=128 fast paths)
    for ([_]struct { hk: usize, hv: usize, dk: usize, dv: usize, seq: usize }{
        .{ .hk = 2, .hv = 6, .dk = 16, .dv = 16, .seq = 5 },
        .{ .hk = 2, .hv = 4, .dk = 128, .dv = 128, .seq = 18 },
    }) |cfg| {
        const key_dim = cfg.hk * cfg.dk;
        const val_dim = cfg.hv * cfg.dv;
        const conv_dim = 2 * key_dim + val_dim;
        const k_sz: usize = 4;
        const norm_eps: f32 = 1e-6;

        const qkv_in = try allocator.alloc(f32, cfg.seq * conv_dim);
        defer allocator.free(qkv_in);
        const conv_w = try allocator.alloc(f32, conv_dim * k_sz);
        defer allocator.free(conv_w);
        const conv_state_init = try allocator.alloc(f32, conv_dim * k_sz);
        defer allocator.free(conv_state_init);
        const z_in = try allocator.alloc(f32, cfg.seq * val_dim);
        defer allocator.free(z_in);
        const a_in = try allocator.alloc(f32, cfg.seq * cfg.hv);
        defer allocator.free(a_in);
        const b_in = try allocator.alloc(f32, cfg.seq * cfg.hv);
        defer allocator.free(b_in);
        const a_log = try allocator.alloc(f32, cfg.hv);
        defer allocator.free(a_log);
        const dt_bias = try allocator.alloc(f32, cfg.hv);
        defer allocator.free(dt_bias);
        const norm_w = try allocator.alloc(f32, cfg.dv);
        defer allocator.free(norm_w);
        const ssm_init = try allocator.alloc(f32, cfg.hv * cfg.dk * cfg.dv);
        defer allocator.free(ssm_init);

        fillDeterministicF32(qkv_in, 0x1100 + cfg.dk, 0.5);
        fillDeterministicF32(conv_w, 0x1200 + cfg.dk, 0.4);
        fillDeterministicF32(conv_state_init, 0x1300 + cfg.dk, 0.3);
        fillDeterministicF32(z_in, 0x1400 + cfg.dk, 0.6);
        fillDeterministicF32(a_in, 0x1500 + cfg.dk, 0.5);
        fillDeterministicF32(b_in, 0x1600 + cfg.dk, 0.5);
        fillDeterministicF32(a_log, 0x1700 + cfg.dk, 0.3);
        fillDeterministicF32(dt_bias, 0x1800 + cfg.dk, 0.2);
        fillDeterministicF32(norm_w, 0x1900 + cfg.dk, 0.8);
        fillDeterministicF32(ssm_init, 0x1A00 + cfg.dk, 0.1);

        // CPU FP64 reference
        const cpu_conv_state = try allocator.dupe(f32, conv_state_init);
        defer allocator.free(cpu_conv_state);
        const cpu_qkv_conv = try allocator.alloc(f32, cfg.seq * conv_dim);
        defer allocator.free(cpu_qkv_conv);
        cpuGdnConvRef(qkv_in, conv_w, cpu_conv_state, cpu_qkv_conv, cfg.seq, conv_dim, k_sz);

        const cpu_ssm = try allocator.dupe(f32, ssm_init);
        defer allocator.free(cpu_ssm);
        const cpu_out = try allocator.alloc(f32, cfg.seq * val_dim);
        defer allocator.free(cpu_out);
        try cpuGdnRecurrenceRef(
            allocator,
            cpu_qkv_conv,
            z_in,
            a_in,
            b_in,
            a_log,
            dt_bias,
            norm_w,
            cpu_ssm,
            cpu_out,
            cfg.seq,
            cfg.hk,
            cfg.hv,
            cfg.dk,
            cfg.dv,
            norm_eps,
        );

        // GPU buffers
        var b_qkv_in = try device.allocShared(qkv_in.len * @sizeOf(f32));
        defer b_qkv_in.deinit();
        try b_qkv_in.writeSlice(f32, qkv_in);
        var b_conv_w = try device.allocShared(conv_w.len * @sizeOf(f32));
        defer b_conv_w.deinit();
        try b_conv_w.writeSlice(f32, conv_w);
        var b_conv_st = try device.allocShared(conv_state_init.len * @sizeOf(f32));
        defer b_conv_st.deinit();
        try b_conv_st.writeSlice(f32, conv_state_init);
        var b_qkv_conv = try device.allocShared(qkv_in.len * @sizeOf(f32));
        defer b_qkv_conv.deinit();

        var b_z = try device.allocShared(z_in.len * @sizeOf(f32));
        defer b_z.deinit();
        try b_z.writeSlice(f32, z_in);
        var b_a = try device.allocShared(a_in.len * @sizeOf(f32));
        defer b_a.deinit();
        try b_a.writeSlice(f32, a_in);
        var b_b = try device.allocShared(b_in.len * @sizeOf(f32));
        defer b_b.deinit();
        try b_b.writeSlice(f32, b_in);
        var b_alog = try device.allocShared(a_log.len * @sizeOf(f32));
        defer b_alog.deinit();
        try b_alog.writeSlice(f32, a_log);
        var b_dt = try device.allocShared(dt_bias.len * @sizeOf(f32));
        defer b_dt.deinit();
        try b_dt.writeSlice(f32, dt_bias);
        var b_nw = try device.allocShared(norm_w.len * @sizeOf(f32));
        defer b_nw.deinit();
        try b_nw.writeSlice(f32, norm_w);
        var b_ssm = try device.allocShared(ssm_init.len * @sizeOf(f32));
        defer b_ssm.deinit();
        try b_ssm.writeSlice(f32, ssm_init);
        var b_out = try device.allocShared(cpu_out.len * @sizeOf(f32));
        defer b_out.deinit();

        // A. Multi-token prefill (WY enabled)
        {
            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoder();
            try lib.encodeGdnConvPrefill(&enc, BufferSlice.whole(&b_qkv_in), BufferSlice.whole(&b_conv_w), BufferSlice.whole(&b_conv_st), BufferSlice.whole(&b_qkv_conv), cfg.seq, conv_dim, k_sz);
            enc.memoryBarrier();
            try lib.encodeGdnPrefill(&enc, BufferSlice.whole(&b_qkv_conv), BufferSlice.whole(&b_z), BufferSlice.whole(&b_a), BufferSlice.whole(&b_b), BufferSlice.whole(&b_alog), BufferSlice.whole(&b_dt), BufferSlice.whole(&b_nw), BufferSlice.whole(&b_ssm), BufferSlice.whole(&b_out), cfg.seq, cfg.hk, cfg.hv, cfg.dk, cfg.dv, norm_eps, true);
            enc.end();
            _ = try cmd.commitAndWait(null, "test_gdn_prefill");
        }
        const gpu_qkv_conv = try allocator.alloc(f32, cpu_qkv_conv.len);
        defer allocator.free(gpu_qkv_conv);
        try b_qkv_conv.readSlice(f32, gpu_qkv_conv);
        try expectNearSlice(cpu_qkv_conv, gpu_qkv_conv, 1e-5);

        const gpu_conv_st = try allocator.alloc(f32, cpu_conv_state.len);
        defer allocator.free(gpu_conv_st);
        try b_conv_st.readSlice(f32, gpu_conv_st);
        try expectNearSlice(cpu_conv_state, gpu_conv_st, 1e-6);

        const gpu_out = try allocator.alloc(f32, cpu_out.len);
        defer allocator.free(gpu_out);
        try b_out.readSlice(f32, gpu_out);
        try expectNearSlice(cpu_out, gpu_out, 5e-4);

        const gpu_ssm = try allocator.alloc(f32, cpu_ssm.len);
        defer allocator.free(gpu_ssm);
        try b_ssm.readSlice(f32, gpu_ssm);
        try expectNearSlice(cpu_ssm, gpu_ssm, 5e-4);

        // B. Single-token step-by-step parity (exercises encodeGdnConvStep + encodeGdnStep)
        try b_conv_st.writeSlice(f32, conv_state_init);
        try b_ssm.writeSlice(f32, ssm_init);
        {
            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoder();
            for (0..cfg.seq) |t| {
                const qkv_off: u64 = @intCast(t * conv_dim * @sizeOf(f32));
                const z_off: u64 = @intCast(t * val_dim * @sizeOf(f32));
                const ab_off: u64 = @intCast(t * cfg.hv * @sizeOf(f32));
                try lib.encodeGdnConvStep(&enc, BufferSlice.at(&b_qkv_in, qkv_off), BufferSlice.whole(&b_conv_w), BufferSlice.whole(&b_conv_st), BufferSlice.at(&b_qkv_conv, qkv_off), conv_dim, k_sz);
                enc.memoryBarrier();
                try lib.encodeGdnStep(&enc, BufferSlice.at(&b_qkv_conv, qkv_off), BufferSlice.at(&b_z, z_off), BufferSlice.at(&b_a, ab_off), BufferSlice.at(&b_b, ab_off), BufferSlice.whole(&b_alog), BufferSlice.whole(&b_dt), BufferSlice.whole(&b_nw), BufferSlice.whole(&b_ssm), BufferSlice.at(&b_out, z_off), cfg.hk, cfg.hv, cfg.dk, cfg.dv, norm_eps);
                enc.memoryBarrier();
            }
            enc.end();
            _ = try cmd.commitAndWait(null, "test_gdn_steps");
        }
        try b_out.readSlice(f32, gpu_out);
        try expectNearSlice(cpu_out, gpu_out, 1e-4);
        try b_ssm.readSlice(f32, gpu_ssm);
        try expectNearSlice(cpu_ssm, gpu_ssm, 1e-4);
    }

    // 2. Full Q Prep (split [Q, Gate] + RMSNorm + Partial RoPE, head_dim=256, rotary_dim=64) + Output Gate + Full KV Prep
    {
        const seq_len: usize = 3;
        const n_heads: usize = 4;
        const n_kv_heads: usize = 2;
        const head_dim: usize = 256;
        const rotary_dim: usize = 64;
        const pos_offset: usize = 17;
        const max_seq: usize = 32;
        const eps: f32 = 1e-6;
        const rope_theta: f32 = 10_000_000.0;

        const q_src = try allocator.alloc(f32, seq_len * n_heads * 2 * head_dim);
        defer allocator.free(q_src);
        const q_norm_w = try allocator.alloc(f32, head_dim);
        defer allocator.free(q_norm_w);
        const k_in = try allocator.alloc(f32, seq_len * n_kv_heads * head_dim);
        defer allocator.free(k_in);
        const v_in = try allocator.alloc(f32, seq_len * n_kv_heads * head_dim);
        defer allocator.free(v_in);
        const k_norm_w = try allocator.alloc(f32, head_dim);
        defer allocator.free(k_norm_w);

        fillDeterministicF32(q_src, 0x2001, 0.7);
        fillDeterministicF32(q_norm_w, 0x2002, 1.1);
        fillDeterministicF32(k_in, 0x2003, 0.7);
        fillDeterministicF32(v_in, 0x2004, 0.7);
        fillDeterministicF32(k_norm_w, 0x2005, 1.1);

        // CPU reference for FullQPrep
        const ref_q = try allocator.alloc(f32, seq_len * n_heads * head_dim);
        defer allocator.free(ref_q);
        const ref_gate = try allocator.alloc(f32, seq_len * n_heads * head_dim);
        defer allocator.free(ref_gate);
        for (0..seq_len) |s| {
            for (0..n_heads) |h| {
                const dst_base = (s * n_heads + h) * head_dim;
                const src_base = dst_base * 2;
                var sq: f64 = 0.0;
                for (0..head_dim) |d| {
                    const v: f64 = q_src[src_base + d];
                    sq += v * v;
                    ref_gate[dst_base + d] = q_src[src_base + head_dim + d];
                }
                const inv_rms = 1.0 / @sqrt(sq / @as(f64, @floatFromInt(head_dim)) + @as(f64, eps));
                for (0..head_dim) |d| {
                    ref_q[dst_base + d] = @floatCast(@as(f64, q_src[src_base + d]) * inv_rms * @as(f64, q_norm_w[d]));
                }
            }
        }
        cpuPartialRopeInPlace(ref_q, seq_len, n_heads, head_dim, rotary_dim, pos_offset, rope_theta);

        var b_q_src = try device.allocShared(q_src.len * @sizeOf(f32));
        defer b_q_src.deinit();
        try b_q_src.writeSlice(f32, q_src);
        var b_qn = try device.allocShared(q_norm_w.len * @sizeOf(f32));
        defer b_qn.deinit();
        try b_qn.writeSlice(f32, q_norm_w);
        var b_q_out = try device.allocShared(ref_q.len * @sizeOf(f32));
        defer b_q_out.deinit();
        var b_gate_out = try device.allocShared(ref_gate.len * @sizeOf(f32));
        defer b_gate_out.deinit();

        // Also test standalone encodePartialRopeInPlace + encodeAttnOutputGate
        const rope_in = try allocator.dupe(f32, ref_gate);
        defer allocator.free(rope_in);
        const ref_rope = try allocator.dupe(f32, rope_in);
        defer allocator.free(ref_rope);
        cpuPartialRopeInPlace(ref_rope, seq_len, n_heads, head_dim, rotary_dim, pos_offset, rope_theta);

        var b_rope = try device.allocShared(rope_in.len * @sizeOf(f32));
        defer b_rope.deinit();
        try b_rope.writeSlice(f32, rope_in);

        // FullKvPrep buffers (head-major [n_kv_heads, max_seq, head_dim])
        var b_kin = try device.allocShared(k_in.len * @sizeOf(f32));
        defer b_kin.deinit();
        try b_kin.writeSlice(f32, k_in);
        var b_vin = try device.allocShared(v_in.len * @sizeOf(f32));
        defer b_vin.deinit();
        try b_vin.writeSlice(f32, v_in);
        var b_kn = try device.allocShared(k_norm_w.len * @sizeOf(f32));
        defer b_kn.deinit();
        try b_kn.writeSlice(f32, k_norm_w);
        var b_k_fine = try device.allocShared(n_kv_heads * max_seq * head_dim);
        defer b_k_fine.deinit();
        var b_v_fine = try device.allocShared(n_kv_heads * max_seq * head_dim);
        defer b_v_fine.deinit();
        var b_k_sc = try device.allocShared(n_kv_heads * max_seq * @sizeOf(f32));
        defer b_k_sc.deinit();
        var b_v_sc = try device.allocShared(n_kv_heads * max_seq * @sizeOf(f32));
        defer b_v_sc.deinit();

        {
            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoder();
            try lib.encodeFullQPrep(&enc, BufferSlice.whole(&b_q_src), BufferSlice.whole(&b_qn), BufferSlice.whole(&b_q_out), BufferSlice.whole(&b_gate_out), seq_len, n_heads, head_dim, rotary_dim, pos_offset, true, eps, rope_theta);
            try lib.encodePartialRopeInPlace(&enc, BufferSlice.whole(&b_rope), seq_len, n_heads, head_dim, rotary_dim, pos_offset, rope_theta);
            try lib.encodeFullKvPrep(&enc, BufferSlice.whole(&b_kin), BufferSlice.whole(&b_vin), BufferSlice.whole(&b_kn), BufferSlice.whole(&b_k_fine), BufferSlice.whole(&b_v_fine), BufferSlice.whole(&b_k_sc), BufferSlice.whole(&b_v_sc), seq_len, n_kv_heads, head_dim, rotary_dim, pos_offset, pos_offset, max_seq, eps, rope_theta);
            enc.end();
            _ = try cmd.commitAndWait(null, "test_gdn_full_prep");
        }

        const got_q = try allocator.alloc(f32, ref_q.len);
        defer allocator.free(got_q);
        try b_q_out.readSlice(f32, got_q);
        try expectNearSlice(ref_q, got_q, 1e-5);

        const got_gate = try allocator.alloc(f32, ref_gate.len);
        defer allocator.free(got_gate);
        try b_gate_out.readSlice(f32, got_gate);
        try expectNearSlice(ref_gate, got_gate, 0.0);

        const got_rope = try allocator.alloc(f32, ref_rope.len);
        defer allocator.free(got_rope);
        try b_rope.readSlice(f32, got_rope);
        try expectNearSlice(ref_rope, got_rope, 1e-5);
        // Verify untouched tail [rotary_dim..head_dim) is bit-identical
        for (0..seq_len * n_heads) |row| {
            for (rotary_dim..head_dim) |d| {
                try testing.expectEqual(rope_in[row * head_dim + d], got_rope[row * head_dim + d]);
            }
        }

        // Verify FullKvPrep dequantized K matches RMSNorm + partial RoPE
        const ref_k = try allocator.alloc(f32, k_in.len);
        defer allocator.free(ref_k);
        for (0..seq_len) |s| {
            for (0..n_kv_heads) |h| {
                const base = (s * n_kv_heads + h) * head_dim;
                var sq: f64 = 0.0;
                for (0..head_dim) |d| sq += @as(f64, k_in[base + d]) * @as(f64, k_in[base + d]);
                const inv_rms = 1.0 / @sqrt(sq / @as(f64, @floatFromInt(head_dim)) + @as(f64, eps));
                for (0..head_dim) |d| ref_k[base + d] = @floatCast(@as(f64, k_in[base + d]) * inv_rms * @as(f64, k_norm_w[d]));
            }
        }
        cpuPartialRopeInPlace(ref_k, seq_len, n_kv_heads, head_dim, rotary_dim, pos_offset, rope_theta);

        const got_kf = try allocator.alloc(i8, n_kv_heads * max_seq * head_dim);
        defer allocator.free(got_kf);
        try b_k_fine.readSlice(i8, got_kf);
        const got_ks = try allocator.alloc(f32, n_kv_heads * max_seq);
        defer allocator.free(got_ks);
        try b_k_sc.readSlice(f32, got_ks);
        for (0..seq_len) |s| {
            for (0..n_kv_heads) |h| {
                const tok_slot = h * max_seq + (pos_offset + s);
                const sc = got_ks[tok_slot];
                for (0..head_dim) |d| {
                    const deq = @as(f32, @floatFromInt(got_kf[tok_slot * head_dim + d])) * sc;
                    const ref_v = ref_k[(s * n_kv_heads + h) * head_dim + d];
                    try testing.expect(@abs(deq - ref_v) <= sc * 0.55 + 1e-4);
                }
            }
        }

        // Verify encodeAttnOutputGate: q_out *= sigmoid(gate_out)
        const ref_gated = try allocator.alloc(f32, ref_q.len);
        defer allocator.free(ref_gated);
        for (ref_q, ref_gate, ref_gated) |qv, gv, *dst| {
            const sig: f64 = 1.0 / (1.0 + @exp(-@as(f64, gv)));
            dst.* = @floatCast(@as(f64, qv) * sig);
        }
        {
            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoder();
            try lib.encodeAttnOutputGate(&enc, BufferSlice.whole(&b_q_out), BufferSlice.whole(&b_gate_out), ref_q.len);
            enc.end();
            _ = try cmd.commitAndWait(null, "test_gdn_output_gate");
        }
        try b_q_out.readSlice(f32, got_q);
        try expectNearSlice(ref_gated, got_q, 1e-5);
    }
}

test "HINT8-PC inline GEMV, NAX W8A8 inline matmul, and scratch-backed dispatch parity vs FP32 CPU reference" {
    const allocator = testing.allocator;
    var device = try metal.Device.initDefault();
    defer device.deinit();

    var lib = try int8.Int8KernelLib.init(&device);
    defer lib.deinit();

    try testing.expect(lib.hasHint8PcInline());

    const seed = int8.default_hadamard_seed;

    for ([_]struct { m: usize, n: usize, k: usize, with_bias: bool }{
        .{ .m = 1, .n = 77, .k = 512, .with_bias = false },
        .{ .m = 1, .n = 128, .k = 1024, .with_bias = true },
        .{ .m = 5, .n = 77, .k = 512, .with_bias = true },
        .{ .m = 3, .n = 65, .k = 8448, .with_bias = false },
        .{ .m = 9, .n = 77, .k = 512, .with_bias = false },
        .{ .m = 16, .n = 97, .k = 768, .with_bias = false },
        .{ .m = 19, .n = 128, .k = 512, .with_bias = false },
        .{ .m = 64, .n = 135, .k = 512, .with_bias = true },
    }) |shape| {
        const x = try allocator.alloc(f32, shape.m * shape.k);
        defer allocator.free(x);
        const w_f32 = try allocator.alloc(f32, shape.n * shape.k);
        defer allocator.free(w_f32);
        const bias = try allocator.alloc(f32, shape.n);
        defer allocator.free(bias);

        fillDeterministicF32(x, 0x3100 + shape.m * 17 + shape.n, 0.7);
        fillDeterministicF32(w_f32, 0x4100 + shape.k + shape.n, 0.4);
        fillDeterministicF32(bias, 0x5100 + shape.n, 0.3);

        // Pack canonical HINT8-PC and cross-check exact match with core.quant.packHint8PcCpu
        var packed_w = try int8.packWeightsHint8Pc(allocator, w_f32, shape.n, shape.k, seed);
        defer packed_w.deinit();
        try testing.expect(packed_w.is_per_channel);
        try testing.expectEqual(shape.n, packed_w.scales.len);

        const core_bytes = try quant.packHint8PcCpu(allocator, w_f32, shape.n, shape.k, seed);
        defer allocator.free(core_bytes);
        const core_w_i8: []const i8 = @ptrCast(core_bytes[0 .. shape.n * shape.k]);
        try testing.expectEqualSlices(i8, core_w_i8, packed_w.data);

        // Dequantized FP32 reference (exact mathematical target of W8A32 GEMV) & original FP32 reference
        const w_deq = try quant.dequantHint8PcCpu(allocator, core_bytes, shape.n, shape.k, seed);
        defer allocator.free(w_deq);

        const ref_deq = try allocator.alloc(f32, shape.m * shape.n);
        defer allocator.free(ref_deq);
        cpuMatmulRowMajor(x, w_deq, if (shape.with_bias) bias else null, ref_deq, shape.m, shape.n, shape.k);

        const ref_fp32 = try allocator.alloc(f32, shape.m * shape.n);
        defer allocator.free(ref_fp32);
        cpuMatmulRowMajor(x, w_f32, if (shape.with_bias) bias else null, ref_fp32, shape.m, shape.n, shape.k);

        var mw = try int8.MetalW8A8HadamardMatrix.upload(&device, &packed_w, .shared);
        defer mw.deinit();
        try testing.expect(mw.is_per_channel);
        const mq = mw.asHint8QuantizedView();
        try testing.expect(mq.isHint8Pc());
        try testing.expect(!mq.isHint8B256());

        var b_x = try device.allocShared(x.len * @sizeOf(f32));
        defer b_x.deinit();
        try b_x.writeSlice(f32, x);
        var b_bias = try device.allocShared(bias.len * @sizeOf(f32));
        defer b_bias.deinit();
        try b_bias.writeSlice(f32, bias);
        var b_out = try device.allocShared(ref_deq.len * @sizeOf(f32));
        defer b_out.deinit();
        const bias_slice: ?BufferSlice = if (shape.with_bias) BufferSlice.whole(&b_bias) else null;

        const got = try allocator.alloc(f32, ref_deq.len);
        defer allocator.free(got);
        const inline_pc = try allocator.alloc(f32, ref_deq.len);
        defer allocator.free(inline_pc);

        // A. Zero-scratch inline GEMV (`encodeGemvHint8PcInline`): W8A32 exact match to dequantized weights!
        {
            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoder();
            try lib.encodeGemvHint8PcInline(&enc, BufferSlice.whole(&b_x), mw.weightsSlice(), mw.scalesSlice(), bias_slice, BufferSlice.whole(&b_out), shape.m, shape.n, shape.k, seed);
            enc.end();
            _ = try cmd.commitAndWait(null, "test_hint8_pc_gemv_inline");
        }
        try b_out.readSlice(f32, got);
        try expectNearSlice(ref_deq, got, 5e-4);
        try testing.expect(relRmsError(ref_fp32, got) < 0.015);

        // B. Zero-scratch inline NAX W8A8 matmul (`encodeMatmulHint8PcInline` & F16In) when Apple10+ NAX is present
        if (lib.hasHint8PcInlineNax()) {
            {
                var cmd = try device.beginCommandBuffer();
                defer cmd.deinit();
                var enc = try cmd.beginComputeEncoder();
                try lib.encodeMatmulHint8PcInline(&enc, BufferSlice.whole(&b_x), mw.weightsSlice(), mw.scalesSlice(), bias_slice, BufferSlice.whole(&b_out), shape.m, shape.n, shape.k, seed);
                enc.end();
                _ = try cmd.commitAndWait(null, "test_hint8_pc_matmul_inline_nax");
            }
            try b_out.readSlice(f32, got);
            @memcpy(inline_pc, got);
            try testing.expect(relRmsError(ref_fp32, got) < 0.02);
            try testing.expect(relRmsError(ref_deq, got) < 0.015);

            const x_f16 = try allocator.alloc(f16, shape.m * shape.k);
            defer allocator.free(x_f16);
            for (x, 0..) |v, idx| x_f16[idx] = @floatCast(v);
            var b_xf16 = try device.allocShared(shape.m * shape.k * @sizeOf(f16));
            defer b_xf16.deinit();
            try b_xf16.writeSlice(f16, x_f16);
            {
                var cmd = try device.beginCommandBuffer();
                defer cmd.deinit();
                var enc = try cmd.beginComputeEncoder();
                try lib.encodeMatmulHint8PcInlineF16In(&enc, BufferSlice.whole(&b_xf16), mw.weightsSlice(), mw.scalesSlice(), bias_slice, BufferSlice.whole(&b_out), shape.m, shape.n, shape.k, seed);
                enc.end();
                _ = try cmd.commitAndWait(null, "test_hint8_pc_matmul_inline_f16in_nax");
            }
            try b_out.readSlice(f32, got);
            try testing.expect(relRmsError(ref_fp32, got) < 0.02);
            try testing.expect(relRmsError(ref_deq, got) < 0.015);
        }

        // C. Unified `encodeLinear` (via MetalQuantizedMatrixI8) & `encodeLinearHint8PcWithScratch`
        {
            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoder();
            try lib.encodeLinear(&enc, BufferSlice.whole(&b_x), &mq, bias_slice, BufferSlice.whole(&b_out), shape.m);
            enc.end();
            _ = try cmd.commitAndWait(null, "test_hint8_pc_encode_linear");
        }
        try b_out.readSlice(f32, got);
        try testing.expect(relRmsError(ref_fp32, got) < 0.02);

        if (lib.hasFp16PcNax() and (shape.m == 9 or shape.m == 16)) {
            const bs = BufferSlice.whole;
            var rot = try device.allocShared(x.len * @sizeOf(f32));
            defer rot.deinit();
            var half = try device.allocShared(x.len * @sizeOf(f16));
            defer half.deinit();
            var residual = try device.allocShared(ref_deq.len * @sizeOf(f32));
            defer residual.deinit();
            try residual.writeSlice(f32, ref_deq);
            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoder();
            try lib.encodeRotateHint8B256(&enc, bs(&b_x), bs(&rot), shape.m, shape.k, seed);
            enc.memoryBarrier();
            try lib.encodeCastF32ToF16(&enc, bs(&rot), bs(&half), x.len);
            enc.memoryBarrier();
            try lib.encodeMatmulI8Fp16Pc(&enc, bs(&half), mw.weightsSlice(), mw.scalesSlice(), bs(&b_out), shape.m, shape.n, shape.k);
            try lib.encodeMatmulI8Fp16PcAddResidual(&enc, bs(&half), mw.weightsSlice(), mw.scalesSlice(), bs(&residual), bs(&residual), shape.m, shape.n, shape.k);
            enc.end();
            _ = try cmd.commitAndWait(null, "test_hint8_pc_fp16_nax");
            try b_out.readSlice(f32, got);
            try testing.expect(relRmsError(ref_deq, got) < 0.0005);
            try residual.readSlice(f32, got);
            for (got) |*y| y.* *= 0.5;
            try testing.expect(relRmsError(ref_deq, got) < 0.0005);
        }

        if (lib.hasW8A8PcNax()) {
            const padded_m = std.mem.alignForward(usize, shape.m, 16);
            var b_rot = try device.allocShared(shape.m * shape.k * @sizeOf(f32));
            defer b_rot.deinit();
            var b_xi8 = try device.allocShared(padded_m * shape.k);
            defer b_xi8.deinit();
            var b_xsc = try device.allocShared(padded_m * @sizeOf(f32));
            defer b_xsc.deinit();

            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoder();
            try lib.encodeLinearHint8PcWithScratch(&enc, BufferSlice.whole(&b_x), BufferSlice.whole(&b_rot), BufferSlice.whole(&b_xi8), BufferSlice.whole(&b_xsc), mw.weightsSlice(), mw.scalesSlice(), bias_slice, BufferSlice.whole(&b_out), shape.m, shape.n, shape.k, seed);
            enc.end();
            _ = try cmd.commitAndWait(null, "test_hint8_pc_with_scratch");

            try b_out.readSlice(f32, got);
            if (shape.m > 1 and lib.hasHint8PcInlineNax()) {
                try testing.expect(relRmsError(inline_pc, got) < 1e-6);
            }
            try testing.expect(relRmsError(ref_fp32, got) < 0.02);
        }
    }
}

test "head_dim = 256 causal SDPA, KV-I8 prefill & decode, Split-K, SWA, and partial RoPE parity" {
    const allocator = testing.allocator;
    var device = try metal.Device.initDefault();
    defer device.deinit();

    var lib = try pk.PhotonKernelLib.init(&device);
    defer lib.deinit();

    const head_dim: usize = 256;
    const rotary_dim: usize = 64;
    const n_heads: usize = 6;
    const n_kv_heads: usize = 2;
    const kv_len: usize = 24;
    const q_len: usize = 12; // >= 8 triggers tiled causal_sdpa_kv_i8_prefill_f32!
    const q_pos_offset: usize = kv_len - q_len;

    const q = try allocator.alloc(f32, q_len * n_heads * head_dim);
    defer allocator.free(q);
    const k = try allocator.alloc(f32, kv_len * n_kv_heads * head_dim);
    defer allocator.free(k);
    const v = try allocator.alloc(f32, kv_len * n_kv_heads * head_dim);
    defer allocator.free(v);

    fillDeterministicF32(q, 0x6001, 0.5);
    fillDeterministicF32(k, 0x6002, 0.5);
    fillDeterministicF32(v, 0x6003, 0.5);

    var b_q = try device.allocShared(q.len * @sizeOf(f32));
    defer b_q.deinit();
    try b_q.writeSlice(f32, q);
    var b_k = try device.allocShared(k.len * @sizeOf(f32));
    defer b_k.deinit();
    try b_k.writeSlice(f32, k);
    var b_v = try device.allocShared(v.len * @sizeOf(f32));
    defer b_v.deinit();
    try b_v.writeSlice(f32, v);
    var b_out = try device.allocShared(q.len * @sizeOf(f32));
    defer b_out.deinit();

    // 1. FP32 Causal SDPA (head_dim = 256)
    const ref_sdpa = try allocator.alloc(f32, q.len);
    defer allocator.free(ref_sdpa);
    try cpuCausalSdpaRef(allocator, q, k, v, ref_sdpa, q_len, kv_len, n_heads, n_kv_heads, head_dim, q_pos_offset);

    {
        var cmd = try device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoder();
        try lib.encodeCausalSdpa(&enc, BufferSlice.whole(&b_q), BufferSlice.whole(&b_k), BufferSlice.whole(&b_v), BufferSlice.whole(&b_out), q_len, kv_len, n_heads, n_kv_heads, head_dim, q_pos_offset);
        enc.end();
        _ = try cmd.commitAndWait(null, "test_hd256_sdpa_f32");
    }
    const got_sdpa = try allocator.alloc(f32, q.len);
    defer allocator.free(got_sdpa);
    try b_out.readSlice(f32, got_sdpa);
    try expectNearSlice(ref_sdpa, got_sdpa, 1e-5);

    // 2. INT8 KV Append + Tiled Prefill SDPA (head_dim = 256, q_len = 12) + Single-token Decode SDPA
    var b_k_i8 = try device.allocShared(kv_len * n_kv_heads * head_dim);
    defer b_k_i8.deinit();
    var b_v_i8 = try device.allocShared(kv_len * n_kv_heads * head_dim);
    defer b_v_i8.deinit();
    var b_k_sc = try device.allocShared(kv_len * n_kv_heads * @sizeOf(f32));
    defer b_k_sc.deinit();
    var b_v_sc = try device.allocShared(kv_len * n_kv_heads * @sizeOf(f32));
    defer b_v_sc.deinit();

    {
        var cmd = try device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoder();
        try lib.encodeKvCacheAppendI8(&enc, BufferSlice.whole(&b_k), BufferSlice.whole(&b_v), BufferSlice.whole(&b_k_i8), BufferSlice.whole(&b_v_i8), BufferSlice.whole(&b_k_sc), BufferSlice.whole(&b_v_sc), kv_len, n_kv_heads, head_dim, 0, kv_len);
        enc.memoryBarrier();
        try lib.encodeCausalSdpaKvI8(&enc, BufferSlice.whole(&b_q), BufferSlice.whole(&b_k_i8), BufferSlice.whole(&b_v_i8), BufferSlice.whole(&b_k_sc), BufferSlice.whole(&b_v_sc), BufferSlice.whole(&b_out), q_len, kv_len, n_heads, n_kv_heads, head_dim, q_pos_offset);
        enc.end();
        _ = try cmd.commitAndWait(null, "test_hd256_sdpa_kvi8_prefill");
    }
    try b_out.readSlice(f32, got_sdpa);
    // Dequantize GPU INT8 KV cache to get exact target for INT8 SDPA
    const k_i8_host = try allocator.alloc(i8, kv_len * n_kv_heads * head_dim);
    defer allocator.free(k_i8_host);
    const v_i8_host = try allocator.alloc(i8, kv_len * n_kv_heads * head_dim);
    defer allocator.free(v_i8_host);
    const k_sc_host = try allocator.alloc(f32, kv_len * n_kv_heads);
    defer allocator.free(k_sc_host);
    const v_sc_host = try allocator.alloc(f32, kv_len * n_kv_heads);
    defer allocator.free(v_sc_host);
    try b_k_i8.readSlice(i8, k_i8_host);
    try b_v_i8.readSlice(i8, v_i8_host);
    try b_k_sc.readSlice(f32, k_sc_host);
    try b_v_sc.readSlice(f32, v_sc_host);

    const k_deq = try allocator.alloc(f32, k.len);
    defer allocator.free(k_deq);
    const v_deq = try allocator.alloc(f32, v.len);
    defer allocator.free(v_deq);
    for (0..kv_len * n_kv_heads) |row| {
        for (0..head_dim) |d| {
            k_deq[row * head_dim + d] = @as(f32, @floatFromInt(k_i8_host[row * head_dim + d])) * k_sc_host[row];
            v_deq[row * head_dim + d] = @as(f32, @floatFromInt(v_i8_host[row * head_dim + d])) * v_sc_host[row];
        }
    }
    const ref_sdpa_i8 = try allocator.alloc(f32, q.len);
    defer allocator.free(ref_sdpa_i8);
    try cpuCausalSdpaRef(allocator, q, k_deq, v_deq, ref_sdpa_i8, q_len, kv_len, n_heads, n_kv_heads, head_dim, q_pos_offset);
    try expectNearSlice(ref_sdpa_i8, got_sdpa, 1e-5);
    try testing.expect(relRmsError(ref_sdpa, got_sdpa) < 0.02);

    // 3. Split-K FP32 & INT8 Decode SDPA (head_dim = 256, num_splits = 4)
    const num_splits: usize = 4;
    var b_pmax = try device.allocShared(n_heads * num_splits * @sizeOf(f32));
    defer b_pmax.deinit();
    var b_psum = try device.allocShared(n_heads * num_splits * @sizeOf(f32));
    defer b_psum.deinit();
    var b_pout = try device.allocShared(n_heads * num_splits * head_dim * @sizeOf(f32));
    defer b_pout.deinit();
    const splitk = pk.SplitKScratchBuffers{
        .partial_max = BufferSlice.whole(&b_pmax),
        .partial_sum = BufferSlice.whole(&b_psum),
        .partial_out = BufferSlice.whole(&b_pout),
        .max_splits = num_splits,
    };
    const last_q_off: u64 = @intCast((q_len - 1) * n_heads * head_dim * @sizeOf(f32));
    const single_len = n_heads * head_dim;
    var b_single_out = try device.allocShared(single_len * @sizeOf(f32));
    defer b_single_out.deinit();
    const got_single = try allocator.alloc(f32, single_len);
    defer allocator.free(got_single);

    {
        var cmd = try device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoder();
        try lib.encodeCausalSdpaSplitK(&enc, BufferSlice.at(&b_q, last_q_off), BufferSlice.whole(&b_k), BufferSlice.whole(&b_v), splitk, BufferSlice.whole(&b_single_out), kv_len, n_heads, n_kv_heads, head_dim, kv_len - 1, num_splits);
        enc.end();
        _ = try cmd.commitAndWait(null, "test_hd256_splitk_f32");
    }
    try b_single_out.readSlice(f32, got_single);
    try expectNearSlice(ref_sdpa[(q_len - 1) * single_len ..][0..single_len], got_single, 1e-5);

    {
        var cmd = try device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoder();
        try lib.encodeCausalSdpaSplitKKvI8(&enc, BufferSlice.at(&b_q, last_q_off), BufferSlice.whole(&b_k_i8), BufferSlice.whole(&b_v_i8), BufferSlice.whole(&b_k_sc), BufferSlice.whole(&b_v_sc), splitk, BufferSlice.whole(&b_single_out), kv_len, n_heads, n_kv_heads, head_dim, kv_len - 1, num_splits);
        enc.end();
        _ = try cmd.commitAndWait(null, "test_hd256_splitk_kvi8");
    }
    try b_single_out.readSlice(f32, got_single);
    try expectNearSlice(ref_sdpa_i8[(q_len - 1) * single_len ..][0..single_len], got_single, 1e-5);

    // 4. Split-Region SWA (head_dim = 256, q_len = 1 ring decode with 256 threads / 8 SGs!)
    {
        const prefix_len: usize = 2;
        const chunk_size: usize = 4;
        const swa_window: usize = 6;
        const ring_cap: usize = swa_window + 1;
        const tok_pos: usize = 10; // wraps around ring_cap=7!
        const win_start = tok_pos - swa_window; // 4..10 (7 tokens)

        const k_pref = try allocator.alloc(f32, prefix_len * n_kv_heads * head_dim);
        defer allocator.free(k_pref);
        const v_pref = try allocator.alloc(f32, prefix_len * n_kv_heads * head_dim);
        defer allocator.free(v_pref);
        fillDeterministicF32(k_pref, 0x7001, 0.5);
        fillDeterministicF32(v_pref, 0x7002, 0.5);

        const k_ring = try allocator.alloc(f32, ring_cap * n_kv_heads * head_dim);
        defer allocator.free(k_ring);
        const v_ring = try allocator.alloc(f32, ring_cap * n_kv_heads * head_dim);
        defer allocator.free(v_ring);
        const kv_row_elems = n_kv_heads * head_dim;
        for (win_start..tok_pos + 1) |tp| {
            const slot = tp % ring_cap;
            @memcpy(k_ring[slot * kv_row_elems ..][0..kv_row_elems], k[tp * kv_row_elems ..][0..kv_row_elems]);
            @memcpy(v_ring[slot * kv_row_elems ..][0..kv_row_elems], v[tp * kv_row_elems ..][0..kv_row_elems]);
        }

        // Build contiguous [k_pref; k[4..10]] for CPU reference
        const total_keys = prefix_len + (tok_pos - win_start + 1);
        const k_cat = try allocator.alloc(f32, total_keys * kv_row_elems);
        defer allocator.free(k_cat);
        const v_cat = try allocator.alloc(f32, total_keys * kv_row_elems);
        defer allocator.free(v_cat);
        @memcpy(k_cat[0 .. prefix_len * kv_row_elems], k_pref);
        @memcpy(v_cat[0 .. prefix_len * kv_row_elems], v_pref);
        @memcpy(k_cat[prefix_len * kv_row_elems ..], k[win_start * kv_row_elems .. (tok_pos + 1) * kv_row_elems]);
        @memcpy(v_cat[prefix_len * kv_row_elems ..], v[win_start * kv_row_elems .. (tok_pos + 1) * kv_row_elems]);

        const ref_swa = try allocator.alloc(f32, single_len);
        defer allocator.free(ref_swa);
        try cpuCausalSdpaRef(allocator, q[0..single_len], k_cat, v_cat, ref_swa, 1, total_keys, n_heads, n_kv_heads, head_dim, total_keys - 1);

        var b_kp = try device.allocShared(k_pref.len * @sizeOf(f32));
        defer b_kp.deinit();
        try b_kp.writeSlice(f32, k_pref);
        var b_vp = try device.allocShared(v_pref.len * @sizeOf(f32));
        defer b_vp.deinit();
        try b_vp.writeSlice(f32, v_pref);
        var b_kr = try device.allocShared(k_ring.len * @sizeOf(f32));
        defer b_kr.deinit();
        try b_kr.writeSlice(f32, k_ring);
        var b_vr = try device.allocShared(v_ring.len * @sizeOf(f32));
        defer b_vr.deinit();
        try b_vr.writeSlice(f32, v_ring);

        var cmd = try device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoder();
        try lib.encodeCausalSdpaSwa(&enc, BufferSlice.whole(&b_q), BufferSlice.whole(&b_kp), BufferSlice.whole(&b_vp), BufferSlice.whole(&b_kr), BufferSlice.whole(&b_vr), BufferSlice.whole(&b_single_out), 1, prefix_len, chunk_size, swa_window, tok_pos, ring_cap, n_heads, n_kv_heads, head_dim);
        enc.end();
        _ = try cmd.commitAndWait(null, "test_hd256_swa");

        try b_single_out.readSlice(f32, got_single);
        try expectNearSlice(ref_swa, got_single, 1e-5);
    }

    // 5. Fused Partial-RoPE + Linear FP32 & INT8 KV Append (`head_dim = 256, rotary_dim = 64`)
    {
        const seq_p: usize = 3;
        const pos_p: usize = 9;
        const theta: f32 = 10_000_000.0;
        const qp_init = try allocator.alloc(f32, seq_p * n_heads * head_dim);
        defer allocator.free(qp_init);
        const kp_init = try allocator.alloc(f32, seq_p * n_kv_heads * head_dim);
        defer allocator.free(kp_init);
        const vp_init = try allocator.alloc(f32, seq_p * n_kv_heads * head_dim);
        defer allocator.free(vp_init);
        fillDeterministicF32(qp_init, 0x8001, 0.6);
        fillDeterministicF32(kp_init, 0x8002, 0.6);
        fillDeterministicF32(vp_init, 0x8003, 0.6);

        const ref_qp = try allocator.dupe(f32, qp_init);
        defer allocator.free(ref_qp);
        const ref_kp = try allocator.dupe(f32, kp_init);
        defer allocator.free(ref_kp);
        cpuPartialRopeInPlace(ref_qp, seq_p, n_heads, head_dim, rotary_dim, pos_p, theta);
        cpuPartialRopeInPlace(ref_kp, seq_p, n_kv_heads, head_dim, rotary_dim, pos_p, theta);

        var b_qp = try device.allocShared(qp_init.len * @sizeOf(f32));
        defer b_qp.deinit();
        try b_qp.writeSlice(f32, qp_init);
        var b_kp_in = try device.allocShared(kp_init.len * @sizeOf(f32));
        defer b_kp_in.deinit();
        try b_kp_in.writeSlice(f32, kp_init);
        var b_vp_in = try device.allocShared(vp_init.len * @sizeOf(f32));
        defer b_vp_in.deinit();
        try b_vp_in.writeSlice(f32, vp_init);
        var b_kc = try device.allocShared(kp_init.len * @sizeOf(f32));
        defer b_kc.deinit();
        var b_vc = try device.allocShared(vp_init.len * @sizeOf(f32));
        defer b_vc.deinit();

        {
            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoder();
            try lib.encodeRopeQkKvAppendPartial(&enc, BufferSlice.whole(&b_qp), BufferSlice.whole(&b_kp_in), BufferSlice.whole(&b_vp_in), BufferSlice.whole(&b_kc), BufferSlice.whole(&b_vc), seq_p, n_heads, n_kv_heads, head_dim, rotary_dim, pos_p, 0, seq_p, theta, 1.0);
            enc.end();
            _ = try cmd.commitAndWait(null, "test_hd256_partial_rope_kv_f32");
        }
        const got_qp = try allocator.alloc(f32, ref_qp.len);
        defer allocator.free(got_qp);
        const got_kc = try allocator.alloc(f32, ref_kp.len);
        defer allocator.free(got_kc);
        const got_vc = try allocator.alloc(f32, vp_init.len);
        defer allocator.free(got_vc);
        try b_qp.readSlice(f32, got_qp);
        try b_kc.readSlice(f32, got_kc);
        try b_vc.readSlice(f32, got_vc);
        try expectNearSlice(ref_qp, got_qp, 1e-5);
        try expectNearSlice(ref_kp, got_kc, 1e-5);
        try expectNearSlice(vp_init, got_vc, 0.0);

        // Verify untouched tail [rotary_dim..head_dim) is bit-identical on both Q and K
        for (0..seq_p * n_kv_heads) |row| {
            for (rotary_dim..head_dim) |d| {
                try testing.expectEqual(kp_init[row * head_dim + d], got_kc[row * head_dim + d]);
            }
        }

        // Also test fused Partial-RoPE + INT8 KV Append (`encodeRopeQkKvAppendI8Partial`)
        try b_qp.writeSlice(f32, qp_init);
        var b_kc_i8 = try device.allocShared(kp_init.len);
        defer b_kc_i8.deinit();
        var b_vc_i8 = try device.allocShared(vp_init.len);
        defer b_vc_i8.deinit();
        var b_ks_p = try device.allocShared(seq_p * n_kv_heads * @sizeOf(f32));
        defer b_ks_p.deinit();
        var b_vs_p = try device.allocShared(seq_p * n_kv_heads * @sizeOf(f32));
        defer b_vs_p.deinit();

        {
            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoder();
            try lib.encodeRopeQkKvAppendI8Partial(&enc, BufferSlice.whole(&b_qp), BufferSlice.whole(&b_kp_in), BufferSlice.whole(&b_vp_in), BufferSlice.whole(&b_kc_i8), BufferSlice.whole(&b_vc_i8), BufferSlice.whole(&b_ks_p), BufferSlice.whole(&b_vs_p), seq_p, n_heads, n_kv_heads, head_dim, rotary_dim, pos_p, 0, seq_p, theta, 1.0);
            enc.end();
            _ = try cmd.commitAndWait(null, "test_hd256_partial_rope_kv_i8");
        }
        try b_qp.readSlice(f32, got_qp);
        try expectNearSlice(ref_qp, got_qp, 1e-5);

        const got_kci8 = try allocator.alloc(i8, kp_init.len);
        defer allocator.free(got_kci8);
        const got_ksp = try allocator.alloc(f32, seq_p * n_kv_heads);
        defer allocator.free(got_ksp);
        try b_kc_i8.readSlice(i8, got_kci8);
        try b_ks_p.readSlice(f32, got_ksp);
        for (0..seq_p * n_kv_heads) |row| {
            const sc = got_ksp[row];
            for (0..head_dim) |d| {
                const deq = @as(f32, @floatFromInt(got_kci8[row * head_dim + d])) * sc;
                try testing.expect(@abs(deq - ref_kp[row * head_dim + d]) <= sc * 0.55 + 1e-4);
            }
        }
    }
}
