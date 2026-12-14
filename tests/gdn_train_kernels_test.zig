const std = @import("std");
const testing = std.testing;
const refract = @import("refract");

const metal = refract.metal;
const BufferSlice = metal.BufferSlice;
const TrainKernelLib = metal.TrainKernelLib;

fn fillDeterministic(dst: []f32, seed: u64, scale: f32) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const rand = prng.random();
    for (dst) |*v| {
        v.* = (rand.float(f32) * 2.0 - 1.0) * scale;
    }
}

fn maxAbsDiff(a: []const f32, b: []const f32) f64 {
    std.debug.assert(a.len == b.len);
    var max_err: f64 = 0.0;
    for (a, b) |x, y| {
        if (!std.math.isFinite(x) or !std.math.isFinite(y)) return std.math.inf(f64);
        const diff: f64 = @abs(@as(f64, x) - @as(f64, y));
        if (diff > max_err) max_err = diff;
    }
    return max_err;
}

fn maxAbsDiffF64(a: []const f32, b: []const f64) f64 {
    std.debug.assert(a.len == b.len);
    var max_err: f64 = 0.0;
    for (a, b) |x, y| {
        if (!std.math.isFinite(x) or !std.math.isFinite(y)) return std.math.inf(f64);
        const diff: f64 = @abs(@as(f64, x) - y);
        if (diff > max_err) max_err = diff;
    }
    return max_err;
}

fn allocAndUpload(device: *metal.Device, data: []const f32) !metal.Buffer {
    var buf = try device.allocShared(data.len * @sizeOf(f32));
    errdefer buf.deinit();
    try buf.writeSlice(f32, data);
    return buf;
}

fn siluF64(x: f64) f64 {
    return x / (1.0 + @exp(-x));
}

fn sigmoidF64(x: f64) f64 {
    return 1.0 / (1.0 + @exp(-x));
}

fn softplusF64(x: f64) f64 {
    return if (x > 20.0) x else std.math.log1p(@exp(x));
}

fn dotF64(a: []const f64, b: []const f32) f64 {
    var acc: f64 = 0.0;
    for (a, b) |x, y| acc += x * @as(f64, y);
    return acc;
}

// ---------------------------------------------------------------------------
// FP64 CPU Reference Oracles for GDN, Output Gate, Partial RoPE, and SDPA
// ---------------------------------------------------------------------------

fn cpuConv1dSiluFwd(
    qkv_raw: []const f64,
    conv_w: []const f64,
    qkv_silu: []f64,
    conv_pre: []f64,
    B: usize,
    T: usize,
    conv_dim: usize,
    K: usize,
) void {
    for (0..B) |b| {
        const seq_base = b * T * conv_dim;
        for (0..T) |t| {
            for (0..conv_dim) |c| {
                var acc: f64 = 0.0;
                for (0..K) |j| {
                    const lag = (K - 1) - j;
                    if (t >= lag) {
                        acc += conv_w[c * K + j] * qkv_raw[seq_base + (t - lag) * conv_dim + c];
                    }
                }
                const idx = seq_base + t * conv_dim + c;
                conv_pre[idx] = acc;
                qkv_silu[idx] = siluF64(acc);
            }
        }
    }
}

fn cpuGatePrepFwd(
    a_in: []const f64,
    b_in: []const f64,
    a_log: []const f64,
    dt_bias: []const f64,
    g_out: []f64,
    beta_out: []f64,
    rows: usize,
    H_v: usize,
) void {
    for (0..rows) |r| {
        for (0..H_v) |h| {
            const idx = r * H_v + h;
            const x = a_in[idx] + dt_bias[h];
            g_out[idx] = -@exp(a_log[h]) * softplusF64(x);
            beta_out[idx] = sigmoidF64(b_in[idx]);
        }
    }
}

fn cpuRecurrenceFwd(
    allocator: std.mem.Allocator,
    qkv_silu: []const f64,
    g_in: []const f64,
    beta_in: []const f64,
    o_out: []f64,
    B: usize,
    T: usize,
    H_k: usize,
    H_v: usize,
    d_k: usize,
    d_v: usize,
    eps: f64,
) !void {
    const key_dim = H_k * d_k;
    const val_dim = H_v * d_v;
    const conv_dim = 2 * key_dim + val_dim;
    const gva = H_v / H_k;
    const q_scale = 1.0 / @sqrt(@as(f64, @floatFromInt(d_k)));

    const S = try allocator.alloc(f64, d_k * d_v);
    defer allocator.free(S);
    const q_hat = try allocator.alloc(f64, d_k);
    defer allocator.free(q_hat);
    const k_hat = try allocator.alloc(f64, d_k);
    defer allocator.free(k_hat);

    for (0..B) |b| {
        for (0..H_v) |h_v| {
            const h_k = h_v / gva;
            @memset(S, 0.0);
            for (0..T) |t| {
                const row = b * T + t;
                const q_ptr = qkv_silu[row * conv_dim + h_k * d_k ..][0..d_k];
                const k_ptr = qkv_silu[row * conv_dim + key_dim + h_k * d_k ..][0..d_k];
                const v_ptr = qkv_silu[row * conv_dim + 2 * key_dim + h_v * d_v ..][0..d_v];

                var q_sq: f64 = 0.0;
                var k_sq: f64 = 0.0;
                for (0..d_k) |i| {
                    q_sq += q_ptr[i] * q_ptr[i];
                    k_sq += k_ptr[i] * k_ptr[i];
                }
                const inv_q = q_scale / @sqrt(q_sq + eps);
                const inv_k = 1.0 / @sqrt(k_sq + eps);
                for (0..d_k) |i| {
                    q_hat[i] = q_ptr[i] * inv_q;
                    k_hat[i] = k_ptr[i] * inv_k;
                }

                const gb_idx = row * H_v + h_v;
                const decay = @exp(g_in[gb_idx]);
                const beta = beta_in[gb_idx];

                const o_row = o_out[row * val_dim + h_v * d_v ..][0..d_v];
                for (0..d_v) |j| {
                    var pred: f64 = 0.0;
                    for (0..d_k) |i| {
                        const sd = S[i * d_v + j] * decay;
                        S[i * d_v + j] = sd;
                        pred += sd * k_hat[i];
                    }
                    const delta = (v_ptr[j] - pred) * beta;
                    var oj: f64 = 0.0;
                    for (0..d_k) |i| {
                        const sn = S[i * d_v + j] + k_hat[i] * delta;
                        S[i * d_v + j] = sn;
                        oj += sn * q_hat[i];
                    }
                    o_row[j] = oj;
                }
            }
        }
    }
}

fn cpuGatedRmsNormFwd(
    o_in: []const f64,
    z_in: []const f64,
    weight: []const f64,
    out: []f64,
    inv_rms_out: []f64,
    total_heads: usize,
    head_dim: usize,
    eps: f64,
) void {
    for (0..total_heads) |r| {
        const base = r * head_dim;
        var sq: f64 = 0.0;
        for (0..head_dim) |d| sq += o_in[base + d] * o_in[base + d];
        const inv_rms = 1.0 / @sqrt(sq / @as(f64, @floatFromInt(head_dim)) + eps);
        inv_rms_out[r] = inv_rms;
        for (0..head_dim) |d| {
            out[base + d] = (o_in[base + d] * inv_rms * weight[d]) * siluF64(z_in[base + d]);
        }
    }
}

fn cpuCausalAttnFwd(
    q: []const f64,
    k: []const f64,
    v: []const f64,
    out: []f64,
    B: usize,
    T: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
) void {
    const group = n_heads / n_kv_heads;
    const scale = 1.0 / @sqrt(@as(f64, @floatFromInt(head_dim)));
    for (0..B) |b| {
        const q_seq = b * T * n_heads * head_dim;
        const kv_seq = b * T * n_kv_heads * head_dim;
        for (0..n_heads) |h| {
            const kvh = h / group;
            for (0..T) |qp| {
                const q_vec = q[q_seq + (qp * n_heads + h) * head_dim ..][0..head_dim];
                const o_vec = out[q_seq + (qp * n_heads + h) * head_dim ..][0..head_dim];
                var max_s: f64 = -std.math.inf(f64);
                var scores: [64]f64 = undefined;
                std.debug.assert(qp < scores.len);
                for (0..qp + 1) |kp| {
                    const k_vec = k[kv_seq + (kp * n_kv_heads + kvh) * head_dim ..][0..head_dim];
                    var dot: f64 = 0.0;
                    for (0..head_dim) |d| dot += q_vec[d] * k_vec[d];
                    const s = dot * scale;
                    scores[kp] = s;
                    if (s > max_s) max_s = s;
                }
                var sum_e: f64 = 0.0;
                for (0..qp + 1) |kp| {
                    scores[kp] = @exp(scores[kp] - max_s);
                    sum_e += scores[kp];
                }
                @memset(o_vec, 0.0);
                for (0..qp + 1) |kp| {
                    const p = scores[kp] / sum_e;
                    const v_vec = v[kv_seq + (kp * n_kv_heads + kvh) * head_dim ..][0..head_dim];
                    for (0..head_dim) |d| o_vec[d] += p * v_vec[d];
                }
            }
        }
    }
}

fn cpuSwaAttnFwd(
    q: []const f64,
    k: []const f64,
    v: []const f64,
    out: []f64,
    B: usize,
    num_chunks: usize,
    prefix_len: usize,
    chunk_size: usize,
    num_tokens: usize,
    swa_window: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
) void {
    const pref_rows = num_chunks * prefix_len;
    const seq_rows = pref_rows + num_tokens;
    const group = n_heads / n_kv_heads;
    const scale = 1.0 / @sqrt(@as(f64, @floatFromInt(head_dim)));

    for (0..B) |b| {
        const q_seq = b * seq_rows * n_heads * head_dim;
        const kv_seq = b * seq_rows * n_kv_heads * head_dim;
        for (0..n_heads) |h| {
            const kvh = h / group;
            for (0..seq_rows) |row| {
                const q_vec = q[q_seq + (row * n_heads + h) * head_dim ..][0..head_dim];
                const o_vec = out[q_seq + (row * n_heads + h) * head_dim ..][0..head_dim];
                var k_chunk: usize = 0;
                var num_pref: usize = 0;
                var tok_start: usize = 0;
                var num_tok: usize = 0;
                if (row < pref_rows) {
                    k_chunk = row / prefix_len;
                    num_pref = (row % prefix_len) + 1;
                } else {
                    const p = row - pref_rows;
                    k_chunk = p / chunk_size;
                    num_pref = prefix_len;
                    tok_start = if (p > swa_window) p - swa_window else 0;
                    num_tok = p - tok_start + 1;
                }
                const total_k = num_pref + num_tok;
                var scores: [64]f64 = undefined;
                var k_rows: [64]usize = undefined;
                std.debug.assert(total_k <= scores.len);
                var max_s: f64 = -std.math.inf(f64);
                for (0..total_k) |ki| {
                    const kr = if (ki < num_pref)
                        k_chunk * prefix_len + ki
                    else
                        pref_rows + tok_start + (ki - num_pref);
                    k_rows[ki] = kr;
                    const k_vec = k[kv_seq + (kr * n_kv_heads + kvh) * head_dim ..][0..head_dim];
                    var dot: f64 = 0.0;
                    for (0..head_dim) |d| dot += q_vec[d] * k_vec[d];
                    const s = dot * scale;
                    scores[ki] = s;
                    if (s > max_s) max_s = s;
                }
                var sum_e: f64 = 0.0;
                for (0..total_k) |ki| {
                    scores[ki] = @exp(scores[ki] - max_s);
                    sum_e += scores[ki];
                }
                @memset(o_vec, 0.0);
                for (0..total_k) |ki| {
                    const p = scores[ki] / sum_e;
                    const v_vec = v[kv_seq + (k_rows[ki] * n_kv_heads + kvh) * head_dim ..][0..head_dim];
                    for (0..head_dim) |d| o_vec[d] += p * v_vec[d];
                }
            }
        }
    }
}

fn toF64(allocator: std.mem.Allocator, src: []const f32) ![]f64 {
    const dst = try allocator.alloc(f64, src.len);
    for (src, dst) |v, *d| d.* = @as(f64, v);
    return dst;
}

// ---------------------------------------------------------------------------
// Test 1: GDN Conv1D + SiLU Forward & Exact Backward (Finite Difference)
// ---------------------------------------------------------------------------

test "gdn train: conv1d_silu forward CPU FP64 parity and backward finite-difference gradients" {
    const allocator = testing.allocator;
    var device = try metal.Device.initDefault();
    defer device.deinit();
    var kernels = try TrainKernelLib.init(&device);
    defer kernels.deinit();

    const Case = struct { B: usize, T: usize, C: usize, K: usize };
    const cases = [_]Case{
        .{ .B = 2, .T = 7, .C = 19, .K = 4 },
        .{ .B = 1, .T = 2, .C = 37, .K = 4 }, // T < K and C > 32
        .{ .B = 2, .T = 5, .C = 12, .K = 1 },
        .{ .B = 1, .T = 6, .C = 11, .K = 6 },
    };

    for (cases, 0..) |cs, ci| {
        const elems = cs.B * cs.T * cs.C;
        const w_elems = cs.C * cs.K;

        const x_f32 = try allocator.alloc(f32, elems);
        defer allocator.free(x_f32);
        const w_f32 = try allocator.alloc(f32, w_elems);
        defer allocator.free(w_f32);
        const dy_f32 = try allocator.alloc(f32, elems);
        defer allocator.free(dy_f32);
        fillDeterministic(x_f32, 0x1100 + ci, 0.7);
        fillDeterministic(w_f32, 0x1200 + ci, 0.6);
        fillDeterministic(dy_f32, 0x1300 + ci, 0.5);

        const x_f64 = try toF64(allocator, x_f32);
        defer allocator.free(x_f64);
        const w_f64 = try toF64(allocator, w_f32);
        defer allocator.free(w_f64);
        const ref_silu = try allocator.alloc(f64, elems);
        defer allocator.free(ref_silu);
        const ref_pre = try allocator.alloc(f64, elems);
        defer allocator.free(ref_pre);
        cpuConv1dSiluFwd(x_f64, w_f64, ref_silu, ref_pre, cs.B, cs.T, cs.C, cs.K);

        var x_buf = try allocAndUpload(&device, x_f32);
        defer x_buf.deinit();
        var w_buf = try allocAndUpload(&device, w_f32);
        defer w_buf.deinit();
        var dy_buf = try allocAndUpload(&device, dy_f32);
        defer dy_buf.deinit();
        var y_buf = try device.allocShared(elems * @sizeOf(f32));
        defer y_buf.deinit();
        var pre_buf = try device.allocShared(elems * @sizeOf(f32));
        defer pre_buf.deinit();
        var dx_buf = try device.allocShared(elems * @sizeOf(f32));
        defer dx_buf.deinit();
        var dw_buf = try device.allocShared(w_elems * @sizeOf(f32));
        defer dw_buf.deinit();

        var cmd = try device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoder();
        try kernels.encodeGdnConv1dSiluFwd(
            &enc,
            BufferSlice.whole(&x_buf),
            BufferSlice.whole(&w_buf),
            BufferSlice.whole(&y_buf),
            BufferSlice.whole(&pre_buf),
            cs.B,
            cs.T,
            cs.C,
            cs.K,
        );
        try kernels.encodeGdnConv1dSiluBwd(
            &enc,
            BufferSlice.whole(&x_buf),
            BufferSlice.whole(&pre_buf),
            BufferSlice.whole(&w_buf),
            BufferSlice.whole(&dy_buf),
            BufferSlice.whole(&dx_buf),
            BufferSlice.whole(&dw_buf),
            cs.B,
            cs.T,
            cs.C,
            cs.K,
            false,
            false,
        );
        enc.end();
        _ = try TrainKernelLib.submitAndProfile(&cmd, null, "gdn_conv_test");

        const gpu_silu = try allocator.alloc(f32, elems);
        defer allocator.free(gpu_silu);
        const gpu_pre = try allocator.alloc(f32, elems);
        defer allocator.free(gpu_pre);
        const gpu_dx = try allocator.alloc(f32, elems);
        defer allocator.free(gpu_dx);
        const gpu_dw = try allocator.alloc(f32, w_elems);
        defer allocator.free(gpu_dw);

        try y_buf.readSlice(f32, gpu_silu);
        try pre_buf.readSlice(f32, gpu_pre);
        try dx_buf.readSlice(f32, gpu_dx);
        try dw_buf.readSlice(f32, gpu_dw);

        try testing.expect(maxAbsDiffF64(gpu_silu, ref_silu) <= 1e-5);
        try testing.expect(maxAbsDiffF64(gpu_pre, ref_pre) <= 1e-5);

        // Central finite-difference verification of d_qkv_raw and d_conv_w
        const eps_fd: f64 = 1e-5;
        const tmp_silu = try allocator.alloc(f64, elems);
        defer allocator.free(tmp_silu);
        const tmp_pre = try allocator.alloc(f64, elems);
        defer allocator.free(tmp_pre);

        var max_dx_err: f64 = 0.0;
        for (0..elems) |i| {
            const orig = x_f64[i];
            x_f64[i] = orig + eps_fd;
            cpuConv1dSiluFwd(x_f64, w_f64, tmp_silu, tmp_pre, cs.B, cs.T, cs.C, cs.K);
            const lp = dotF64(tmp_silu, dy_f32);
            x_f64[i] = orig - eps_fd;
            cpuConv1dSiluFwd(x_f64, w_f64, tmp_silu, tmp_pre, cs.B, cs.T, cs.C, cs.K);
            const lm = dotF64(tmp_silu, dy_f32);
            x_f64[i] = orig;
            const fd = (lp - lm) / (2.0 * eps_fd);
            max_dx_err = @max(max_dx_err, @abs(@as(f64, gpu_dx[i]) - fd));
        }
        try testing.expect(max_dx_err < 1e-3);

        var max_dw_err: f64 = 0.0;
        for (0..w_elems) |i| {
            const orig = w_f64[i];
            w_f64[i] = orig + eps_fd;
            cpuConv1dSiluFwd(x_f64, w_f64, tmp_silu, tmp_pre, cs.B, cs.T, cs.C, cs.K);
            const lp = dotF64(tmp_silu, dy_f32);
            w_f64[i] = orig - eps_fd;
            cpuConv1dSiluFwd(x_f64, w_f64, tmp_silu, tmp_pre, cs.B, cs.T, cs.C, cs.K);
            const lm = dotF64(tmp_silu, dy_f32);
            w_f64[i] = orig;
            const fd = (lp - lm) / (2.0 * eps_fd);
            max_dw_err = @max(max_dw_err, @abs(@as(f64, gpu_dw[i]) - fd));
        }
        try testing.expect(max_dw_err < 1e-3);

        // Test accumulate_dx=true, accumulate_dw=true doubles the gradients cleanly
        var cmd2 = try device.beginCommandBuffer();
        defer cmd2.deinit();
        var enc2 = try cmd2.beginComputeEncoder();
        try kernels.encodeGdnConv1dSiluBwd(
            &enc2,
            BufferSlice.whole(&x_buf),
            BufferSlice.whole(&pre_buf),
            BufferSlice.whole(&w_buf),
            BufferSlice.whole(&dy_buf),
            BufferSlice.whole(&dx_buf),
            BufferSlice.whole(&dw_buf),
            cs.B,
            cs.T,
            cs.C,
            cs.K,
            true,
            true,
        );
        enc2.end();
        _ = try TrainKernelLib.submitAndProfile(&cmd2, null, "gdn_conv_accum");

        const gpu_dx2 = try allocator.alloc(f32, elems);
        defer allocator.free(gpu_dx2);
        const gpu_dw2 = try allocator.alloc(f32, w_elems);
        defer allocator.free(gpu_dw2);
        try dx_buf.readSlice(f32, gpu_dx2);
        try dw_buf.readSlice(f32, gpu_dw2);
        for (gpu_dx, gpu_dx2) |a, b| try testing.expect(@abs(b - 2.0 * a) <= 1e-5);
        for (gpu_dw, gpu_dw2) |a, b| try testing.expect(@abs(b - 2.0 * a) <= 1e-5);
    }

    try testing.expectEqual(@as(usize, 0), device.accounting.live_buffer_count);
}

// ---------------------------------------------------------------------------
// Test 2: GDN Gate Prep Forward & Exact Backward (Finite Difference)
// ---------------------------------------------------------------------------

test "gdn train: gate_prep forward CPU FP64 parity and backward finite-difference gradients" {
    const allocator = testing.allocator;
    var device = try metal.Device.initDefault();
    defer device.deinit();
    var kernels = try TrainKernelLib.init(&device);
    defer kernels.deinit();

    const rows: usize = 17;
    const H_v: usize = 6;
    const elems = rows * H_v;

    const a_f32 = try allocator.alloc(f32, elems);
    defer allocator.free(a_f32);
    const b_f32 = try allocator.alloc(f32, elems);
    defer allocator.free(b_f32);
    const a_log_f32 = try allocator.alloc(f32, H_v);
    defer allocator.free(a_log_f32);
    const dt_bias_f32 = try allocator.alloc(f32, H_v);
    defer allocator.free(dt_bias_f32);
    const dg_f32 = try allocator.alloc(f32, elems);
    defer allocator.free(dg_f32);
    const dbeta_f32 = try allocator.alloc(f32, elems);
    defer allocator.free(dbeta_f32);

    fillDeterministic(a_f32, 0x2100, 1.5);
    fillDeterministic(b_f32, 0x2200, 1.5);
    fillDeterministic(a_log_f32, 0x2300, 0.5);
    fillDeterministic(dt_bias_f32, 0x2400, 0.8);
    fillDeterministic(dg_f32, 0x2500, 0.6);
    fillDeterministic(dbeta_f32, 0x2600, 0.6);
    // Exercise the x > 20.0 linear branch of softplus explicitly
    a_f32[0] = 25.0;
    a_f32[elems - 1] = -8.0;

    const a_f64 = try toF64(allocator, a_f32);
    defer allocator.free(a_f64);
    const b_f64 = try toF64(allocator, b_f32);
    defer allocator.free(b_f64);
    const alog_f64 = try toF64(allocator, a_log_f32);
    defer allocator.free(alog_f64);
    const dt_f64 = try toF64(allocator, dt_bias_f32);
    defer allocator.free(dt_f64);

    const ref_g = try allocator.alloc(f64, elems);
    defer allocator.free(ref_g);
    const ref_beta = try allocator.alloc(f64, elems);
    defer allocator.free(ref_beta);
    cpuGatePrepFwd(a_f64, b_f64, alog_f64, dt_f64, ref_g, ref_beta, rows, H_v);

    {
        var a_buf = try allocAndUpload(&device, a_f32);
        defer a_buf.deinit();
        var b_buf = try allocAndUpload(&device, b_f32);
        defer b_buf.deinit();
        var alog_buf = try allocAndUpload(&device, a_log_f32);
        defer alog_buf.deinit();
        var dt_buf = try allocAndUpload(&device, dt_bias_f32);
        defer dt_buf.deinit();
        var dg_buf = try allocAndUpload(&device, dg_f32);
        defer dg_buf.deinit();
        var dbeta_buf = try allocAndUpload(&device, dbeta_f32);
        defer dbeta_buf.deinit();

        var g_buf = try device.allocShared(elems * @sizeOf(f32));
        defer g_buf.deinit();
        var beta_buf = try device.allocShared(elems * @sizeOf(f32));
        defer beta_buf.deinit();
        var da_buf = try device.allocShared(elems * @sizeOf(f32));
        defer da_buf.deinit();
        var db_buf = try device.allocShared(elems * @sizeOf(f32));
        defer db_buf.deinit();
        var dalog_buf = try device.allocShared(H_v * @sizeOf(f32));
        defer dalog_buf.deinit();
        var ddt_buf = try device.allocShared(H_v * @sizeOf(f32));
        defer ddt_buf.deinit();

        var cmd = try device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoder();
        try kernels.encodeGdnGatePrepFwd(
            &enc,
            BufferSlice.whole(&a_buf),
            BufferSlice.whole(&b_buf),
            BufferSlice.whole(&alog_buf),
            BufferSlice.whole(&dt_buf),
            BufferSlice.whole(&g_buf),
            BufferSlice.whole(&beta_buf),
            rows,
            H_v,
        );
        try kernels.encodeGdnGatePrepBwd(
            &enc,
            BufferSlice.whole(&a_buf),
            BufferSlice.whole(&b_buf),
            BufferSlice.whole(&alog_buf),
            BufferSlice.whole(&dt_buf),
            BufferSlice.whole(&dg_buf),
            BufferSlice.whole(&dbeta_buf),
            BufferSlice.whole(&da_buf),
            BufferSlice.whole(&db_buf),
            BufferSlice.whole(&dalog_buf),
            BufferSlice.whole(&ddt_buf),
            rows,
            H_v,
            false,
            false,
        );
        enc.end();
        _ = try TrainKernelLib.submitAndProfile(&cmd, null, "gdn_gate_prep_test");

        const gpu_g = try allocator.alloc(f32, elems);
        defer allocator.free(gpu_g);
        const gpu_beta = try allocator.alloc(f32, elems);
        defer allocator.free(gpu_beta);
        const gpu_da = try allocator.alloc(f32, elems);
        defer allocator.free(gpu_da);
        const gpu_db = try allocator.alloc(f32, elems);
        defer allocator.free(gpu_db);
        const gpu_dalog = try allocator.alloc(f32, H_v);
        defer allocator.free(gpu_dalog);
        const gpu_ddt = try allocator.alloc(f32, H_v);
        defer allocator.free(gpu_ddt);

        try g_buf.readSlice(f32, gpu_g);
        try beta_buf.readSlice(f32, gpu_beta);
        try da_buf.readSlice(f32, gpu_da);
        try db_buf.readSlice(f32, gpu_db);
        try dalog_buf.readSlice(f32, gpu_dalog);
        try ddt_buf.readSlice(f32, gpu_ddt);

        try testing.expect(maxAbsDiffF64(gpu_g, ref_g) <= 1e-5);
        try testing.expect(maxAbsDiffF64(gpu_beta, ref_beta) <= 1e-5);

        const eps_fd: f64 = 1e-5;
        const tg = try allocator.alloc(f64, elems);
        defer allocator.free(tg);
        const tb = try allocator.alloc(f64, elems);
        defer allocator.free(tb);

        // Check d_a, d_b, d_a_log, d_dt_bias via central FD
        for (0..elems) |i| {
            const oa = a_f64[i];
            a_f64[i] = oa + eps_fd;
            cpuGatePrepFwd(a_f64, b_f64, alog_f64, dt_f64, tg, tb, rows, H_v);
            const lp = dotF64(tg, dg_f32) + dotF64(tb, dbeta_f32);
            a_f64[i] = oa - eps_fd;
            cpuGatePrepFwd(a_f64, b_f64, alog_f64, dt_f64, tg, tb, rows, H_v);
            const lm = dotF64(tg, dg_f32) + dotF64(tb, dbeta_f32);
            a_f64[i] = oa;
            try testing.expect(@abs(@as(f64, gpu_da[i]) - (lp - lm) / (2.0 * eps_fd)) < 1e-3);

            const ob = b_f64[i];
            b_f64[i] = ob + eps_fd;
            cpuGatePrepFwd(a_f64, b_f64, alog_f64, dt_f64, tg, tb, rows, H_v);
            const bp = dotF64(tg, dg_f32) + dotF64(tb, dbeta_f32);
            b_f64[i] = ob - eps_fd;
            cpuGatePrepFwd(a_f64, b_f64, alog_f64, dt_f64, tg, tb, rows, H_v);
            const bm = dotF64(tg, dg_f32) + dotF64(tb, dbeta_f32);
            b_f64[i] = ob;
            try testing.expect(@abs(@as(f64, gpu_db[i]) - (bp - bm) / (2.0 * eps_fd)) < 1e-3);
        }

        for (0..H_v) |h| {
            const oal = alog_f64[h];
            alog_f64[h] = oal + eps_fd;
            cpuGatePrepFwd(a_f64, b_f64, alog_f64, dt_f64, tg, tb, rows, H_v);
            const lp = dotF64(tg, dg_f32) + dotF64(tb, dbeta_f32);
            alog_f64[h] = oal - eps_fd;
            cpuGatePrepFwd(a_f64, b_f64, alog_f64, dt_f64, tg, tb, rows, H_v);
            const lm = dotF64(tg, dg_f32) + dotF64(tb, dbeta_f32);
            alog_f64[h] = oal;
            try testing.expect(@abs(@as(f64, gpu_dalog[h]) - (lp - lm) / (2.0 * eps_fd)) < 1e-3);

            const odt = dt_f64[h];
            dt_f64[h] = odt + eps_fd;
            cpuGatePrepFwd(a_f64, b_f64, alog_f64, dt_f64, tg, tb, rows, H_v);
            const dp = dotF64(tg, dg_f32) + dotF64(tb, dbeta_f32);
            dt_f64[h] = odt - eps_fd;
            cpuGatePrepFwd(a_f64, b_f64, alog_f64, dt_f64, tg, tb, rows, H_v);
            const dm = dotF64(tg, dg_f32) + dotF64(tb, dbeta_f32);
            dt_f64[h] = odt;
            try testing.expect(@abs(@as(f64, gpu_ddt[h]) - (dp - dm) / (2.0 * eps_fd)) < 1e-3);
        }

        // Verify accumulate_dx=true, accumulate_dw=true
        var cmd2 = try device.beginCommandBuffer();
        defer cmd2.deinit();
        var enc2 = try cmd2.beginComputeEncoder();
        try kernels.encodeGdnGatePrepBwd(
            &enc2,
            BufferSlice.whole(&a_buf),
            BufferSlice.whole(&b_buf),
            BufferSlice.whole(&alog_buf),
            BufferSlice.whole(&dt_buf),
            BufferSlice.whole(&dg_buf),
            BufferSlice.whole(&dbeta_buf),
            BufferSlice.whole(&da_buf),
            BufferSlice.whole(&db_buf),
            BufferSlice.whole(&dalog_buf),
            BufferSlice.whole(&ddt_buf),
            rows,
            H_v,
            true,
            true,
        );
        enc2.end();
        _ = try TrainKernelLib.submitAndProfile(&cmd2, null, "gdn_gate_prep_accum");
        const gpu_dalog2 = try allocator.alloc(f32, H_v);
        defer allocator.free(gpu_dalog2);
        const gpu_ddt2 = try allocator.alloc(f32, H_v);
        defer allocator.free(gpu_ddt2);
        try dalog_buf.readSlice(f32, gpu_dalog2);
        try ddt_buf.readSlice(f32, gpu_ddt2);
        for (gpu_dalog, gpu_dalog2) |x, y| try testing.expect(@abs(y - 2.0 * x) <= 1e-4);
        for (gpu_ddt, gpu_ddt2) |x, y| try testing.expect(@abs(y - 2.0 * x) <= 1e-4);
    }

    try testing.expectEqual(@as(usize, 0), device.accounting.live_buffer_count);
}

// ---------------------------------------------------------------------------
// Test 3: GDN Recurrence Forward & Exact Backward (GQA + Chunk Checkpoints)
// ---------------------------------------------------------------------------

test "gdn train: recurrence forward CPU FP64 parity and backward finite-difference gradients" {
    const allocator = testing.allocator;
    var device = try metal.Device.initDefault();
    defer device.deinit();
    var kernels = try TrainKernelLib.init(&device);
    defer kernels.deinit();

    const B: usize = 2;
    const T: usize = 11;
    const H_k: usize = 2;
    const H_v: usize = 6; // 3:1 GQA matching Qwen3.8
    const d_k: usize = 8;
    const d_v: usize = 12; // non-square d_k != d_v
    const conv_dim = 2 * H_k * d_k + H_v * d_v;
    const val_dim = H_v * d_v;
    const qkv_elems = B * T * conv_dim;
    const gb_elems = B * T * H_v;
    const o_elems = B * T * val_dim;
    const eps: f32 = 1e-6;

    const qkv_f32 = try allocator.alloc(f32, qkv_elems);
    defer allocator.free(qkv_f32);
    const g_f32 = try allocator.alloc(f32, gb_elems);
    defer allocator.free(g_f32);
    const beta_f32 = try allocator.alloc(f32, gb_elems);
    defer allocator.free(beta_f32);
    const do_f32 = try allocator.alloc(f32, o_elems);
    defer allocator.free(do_f32);

    fillDeterministic(qkv_f32, 0x3100, 0.8);
    fillDeterministic(g_f32, 0x3200, 0.5);
    for (g_f32) |*v| v.* = -@abs(v.*) - 0.05; // strictly negative decay log-gate
    g_f32[3] = -14.0; // extreme near-zero decay to confirm zero division-by-decay instability
    fillDeterministic(beta_f32, 0x3300, 0.4);
    for (beta_f32) |*v| v.* = 0.5 + v.*; // in (0.1, 0.9)
    fillDeterministic(do_f32, 0x3400, 0.6);

    const qkv_f64 = try toF64(allocator, qkv_f32);
    defer allocator.free(qkv_f64);
    const g_f64 = try toF64(allocator, g_f32);
    defer allocator.free(g_f64);
    const beta_f64 = try toF64(allocator, beta_f32);
    defer allocator.free(beta_f64);

    const ref_o = try allocator.alloc(f64, o_elems);
    defer allocator.free(ref_o);
    try cpuRecurrenceFwd(allocator, qkv_f64, g_f64, beta_f64, ref_o, B, T, H_k, H_v, d_k, d_v, eps);

    // Precompute central finite-difference reference gradients on FP64 CPU
    const eps_fd: f64 = 1e-5;
    const tmp_o = try allocator.alloc(f64, o_elems);
    defer allocator.free(tmp_o);
    const fd_dqkv = try allocator.alloc(f64, qkv_elems);
    defer allocator.free(fd_dqkv);
    const fd_dg = try allocator.alloc(f64, gb_elems);
    defer allocator.free(fd_dg);
    const fd_dbeta = try allocator.alloc(f64, gb_elems);
    defer allocator.free(fd_dbeta);

    for (0..qkv_elems) |i| {
        const orig = qkv_f64[i];
        qkv_f64[i] = orig + eps_fd;
        try cpuRecurrenceFwd(allocator, qkv_f64, g_f64, beta_f64, tmp_o, B, T, H_k, H_v, d_k, d_v, eps);
        const lp = dotF64(tmp_o, do_f32);
        qkv_f64[i] = orig - eps_fd;
        try cpuRecurrenceFwd(allocator, qkv_f64, g_f64, beta_f64, tmp_o, B, T, H_k, H_v, d_k, d_v, eps);
        const lm = dotF64(tmp_o, do_f32);
        qkv_f64[i] = orig;
        fd_dqkv[i] = (lp - lm) / (2.0 * eps_fd);
    }
    for (0..gb_elems) |i| {
        const og = g_f64[i];
        g_f64[i] = og + eps_fd;
        try cpuRecurrenceFwd(allocator, qkv_f64, g_f64, beta_f64, tmp_o, B, T, H_k, H_v, d_k, d_v, eps);
        const gp = dotF64(tmp_o, do_f32);
        g_f64[i] = og - eps_fd;
        try cpuRecurrenceFwd(allocator, qkv_f64, g_f64, beta_f64, tmp_o, B, T, H_k, H_v, d_k, d_v, eps);
        const gm = dotF64(tmp_o, do_f32);
        g_f64[i] = og;
        fd_dg[i] = (gp - gm) / (2.0 * eps_fd);

        const ob = beta_f64[i];
        beta_f64[i] = ob + eps_fd;
        try cpuRecurrenceFwd(allocator, qkv_f64, g_f64, beta_f64, tmp_o, B, T, H_k, H_v, d_k, d_v, eps);
        const bp = dotF64(tmp_o, do_f32);
        beta_f64[i] = ob - eps_fd;
        try cpuRecurrenceFwd(allocator, qkv_f64, g_f64, beta_f64, tmp_o, B, T, H_k, H_v, d_k, d_v, eps);
        const bm = dotF64(tmp_o, do_f32);
        beta_f64[i] = ob;
        fd_dbeta[i] = (bp - bm) / (2.0 * eps_fd);
    }

    {
        var qkv_buf = try allocAndUpload(&device, qkv_f32);
        defer qkv_buf.deinit();
        var g_buf = try allocAndUpload(&device, g_f32);
        defer g_buf.deinit();
        var beta_buf = try allocAndUpload(&device, beta_f32);
        defer beta_buf.deinit();
        var do_buf = try allocAndUpload(&device, do_f32);
        defer do_buf.deinit();

        var o_buf = try device.allocShared(o_elems * @sizeOf(f32));
        defer o_buf.deinit();
        var dqkv_buf = try device.allocShared(qkv_elems * @sizeOf(f32));
        defer dqkv_buf.deinit();
        var dg_buf = try device.allocShared(gb_elems * @sizeOf(f32));
        defer dg_buf.deinit();
        var dbeta_buf = try device.allocShared(gb_elems * @sizeOf(f32));
        defer dbeta_buf.deinit();

        const qk_scratch_elems = TrainKernelLib.gdnRecurrenceBwdQkScratchElems(B, T, H_v, d_k);
        var dq_hat_buf = try device.allocShared(qk_scratch_elems * @sizeOf(f32));
        defer dq_hat_buf.deinit();
        var dk_hat_buf = try device.allocShared(qk_scratch_elems * @sizeOf(f32));
        defer dk_hat_buf.deinit();

        const gpu_o = try allocator.alloc(f32, o_elems);
        defer allocator.free(gpu_o);
        const gpu_dqkv = try allocator.alloc(f32, qkv_elems);
        defer allocator.free(gpu_dqkv);
        const gpu_dg = try allocator.alloc(f32, gb_elems);
        defer allocator.free(gpu_dg);
        const gpu_dbeta = try allocator.alloc(f32, gb_elems);
        defer allocator.free(gpu_dbeta);

        // Verify across multiple checkpoint intervals: C = 1, 3, 16 (sub-chunked C > 8!)
        // Use concurrent compute encoder with explicit memory barriers matching metal_trainer.zig!
        const chunk_sizes = [_]usize{ 1, 3, 16 };
        for (chunk_sizes) |cs| {
            const ckpt_elems = TrainKernelLib.gdnRecurrenceCkptElems(B, T, H_v, d_k, d_v, cs);
            const state_scratch_elems = TrainKernelLib.gdnRecurrenceBwdStateScratchElems(B, H_v, d_k, d_v, cs);
            var ckpt_buf = try device.allocShared(ckpt_elems * @sizeOf(f32));
            defer ckpt_buf.deinit();
            var state_scratch_buf = try device.allocShared(state_scratch_elems * @sizeOf(f32));
            defer state_scratch_buf.deinit();

            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoderConcurrent();
            try kernels.encodeGdnRecurrenceFwd(
                &enc,
                BufferSlice.whole(&qkv_buf),
                BufferSlice.whole(&g_buf),
                BufferSlice.whole(&beta_buf),
                BufferSlice.whole(&o_buf),
                BufferSlice.whole(&ckpt_buf),
                B,
                T,
                H_k,
                H_v,
                d_k,
                d_v,
                cs,
                eps,
            );
            enc.memoryBarrier();
            try kernels.encodeGdnRecurrenceBwd(
                &enc,
                BufferSlice.whole(&qkv_buf),
                BufferSlice.whole(&g_buf),
                BufferSlice.whole(&beta_buf),
                BufferSlice.whole(&ckpt_buf),
                BufferSlice.whole(&do_buf),
                BufferSlice.whole(&state_scratch_buf),
                BufferSlice.whole(&dq_hat_buf),
                BufferSlice.whole(&dk_hat_buf),
                BufferSlice.whole(&dqkv_buf),
                BufferSlice.whole(&dg_buf),
                BufferSlice.whole(&dbeta_buf),
                B,
                T,
                H_k,
                H_v,
                d_k,
                d_v,
                cs,
                eps,
            );
            enc.end();
            _ = try TrainKernelLib.submitAndProfile(&cmd, null, "gdn_recurrence_test");

            try o_buf.readSlice(f32, gpu_o);
            try dqkv_buf.readSlice(f32, gpu_dqkv);
            try dg_buf.readSlice(f32, gpu_dg);
            try dbeta_buf.readSlice(f32, gpu_dbeta);

            try testing.expect(maxAbsDiffF64(gpu_o, ref_o) <= 1e-5);
            try testing.expect(maxAbsDiffF64(gpu_dqkv, fd_dqkv) < 1e-3);
            try testing.expect(maxAbsDiffF64(gpu_dg, fd_dg) < 1e-3);
            try testing.expect(maxAbsDiffF64(gpu_dbeta, fd_dbeta) < 1e-3);
        }
    }

    try testing.expectEqual(@as(usize, 0), device.accounting.live_buffer_count);
}

// ---------------------------------------------------------------------------
// Test 4: GDN Gated RMSNorm Forward & Exact Backward (Finite Difference)
// ---------------------------------------------------------------------------

test "gdn train: gated_rmsnorm forward CPU FP64 parity and backward finite-difference gradients" {
    const allocator = testing.allocator;
    var device = try metal.Device.initDefault();
    defer device.deinit();
    var kernels = try TrainKernelLib.init(&device);
    defer kernels.deinit();

    const head_dims = [_]usize{ 16, 37 };
    const total_heads: usize = 30;
    const eps: f32 = 1e-6;

    for (head_dims, 0..) |hd, ci| {
        const elems = total_heads * hd;
        const o_f32 = try allocator.alloc(f32, elems);
        defer allocator.free(o_f32);
        const z_f32 = try allocator.alloc(f32, elems);
        defer allocator.free(z_f32);
        const w_f32 = try allocator.alloc(f32, hd);
        defer allocator.free(w_f32);
        const dy_f32 = try allocator.alloc(f32, elems);
        defer allocator.free(dy_f32);

        fillDeterministic(o_f32, 0x4100 + ci, 0.8);
        fillDeterministic(z_f32, 0x4200 + ci, 1.2);
        fillDeterministic(w_f32, 0x4300 + ci, 0.7);
        fillDeterministic(dy_f32, 0x4400 + ci, 0.5);

        const o_f64 = try toF64(allocator, o_f32);
        defer allocator.free(o_f64);
        const z_f64 = try toF64(allocator, z_f32);
        defer allocator.free(z_f64);
        const w_f64 = try toF64(allocator, w_f32);
        defer allocator.free(w_f64);
        const ref_out = try allocator.alloc(f64, elems);
        defer allocator.free(ref_out);
        const ref_inv = try allocator.alloc(f64, total_heads);
        defer allocator.free(ref_inv);
        cpuGatedRmsNormFwd(o_f64, z_f64, w_f64, ref_out, ref_inv, total_heads, hd, eps);

        var o_buf = try allocAndUpload(&device, o_f32);
        defer o_buf.deinit();
        var z_buf = try allocAndUpload(&device, z_f32);
        defer z_buf.deinit();
        var w_buf = try allocAndUpload(&device, w_f32);
        defer w_buf.deinit();
        var dy_buf = try allocAndUpload(&device, dy_f32);
        defer dy_buf.deinit();

        var out_buf = try device.allocShared(elems * @sizeOf(f32));
        defer out_buf.deinit();
        var inv_buf = try device.allocShared(total_heads * @sizeOf(f32));
        defer inv_buf.deinit();
        var do_buf = try device.allocShared(elems * @sizeOf(f32));
        defer do_buf.deinit();
        var dz_buf = try device.allocShared(elems * @sizeOf(f32));
        defer dz_buf.deinit();
        var dw_buf = try device.allocShared(hd * @sizeOf(f32));
        defer dw_buf.deinit();

        var cmd = try device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoder();
        try kernels.encodeGdnGatedRmsNormFwd(
            &enc,
            BufferSlice.whole(&o_buf),
            BufferSlice.whole(&z_buf),
            BufferSlice.whole(&w_buf),
            BufferSlice.whole(&out_buf),
            BufferSlice.whole(&inv_buf),
            total_heads,
            hd,
            eps,
        );
        try kernels.encodeGdnGatedRmsNormBwd(
            &enc,
            BufferSlice.whole(&o_buf),
            BufferSlice.whole(&z_buf),
            BufferSlice.whole(&w_buf),
            BufferSlice.whole(&inv_buf),
            BufferSlice.whole(&dy_buf),
            BufferSlice.whole(&do_buf),
            BufferSlice.whole(&dz_buf),
            BufferSlice.whole(&dw_buf),
            total_heads,
            hd,
            false,
            false,
        );
        enc.end();
        _ = try TrainKernelLib.submitAndProfile(&cmd, null, "gdn_gated_rmsnorm_test");

        const gpu_out = try allocator.alloc(f32, elems);
        defer allocator.free(gpu_out);
        const gpu_inv = try allocator.alloc(f32, total_heads);
        defer allocator.free(gpu_inv);
        const gpu_do = try allocator.alloc(f32, elems);
        defer allocator.free(gpu_do);
        const gpu_dz = try allocator.alloc(f32, elems);
        defer allocator.free(gpu_dz);
        const gpu_dw = try allocator.alloc(f32, hd);
        defer allocator.free(gpu_dw);

        try out_buf.readSlice(f32, gpu_out);
        try inv_buf.readSlice(f32, gpu_inv);
        try do_buf.readSlice(f32, gpu_do);
        try dz_buf.readSlice(f32, gpu_dz);
        try dw_buf.readSlice(f32, gpu_dw);

        try testing.expect(maxAbsDiffF64(gpu_out, ref_out) <= 1e-5);
        try testing.expect(maxAbsDiffF64(gpu_inv, ref_inv) <= 1e-5);

        const eps_fd: f64 = 1e-5;
        const tmp_out = try allocator.alloc(f64, elems);
        defer allocator.free(tmp_out);
        const tmp_inv = try allocator.alloc(f64, total_heads);
        defer allocator.free(tmp_inv);

        // Check d_o, d_z on first 3 heads and ALL d_w elements
        for (0..@min(elems, 3 * hd)) |i| {
            const oo = o_f64[i];
            o_f64[i] = oo + eps_fd;
            cpuGatedRmsNormFwd(o_f64, z_f64, w_f64, tmp_out, tmp_inv, total_heads, hd, eps);
            const lp = dotF64(tmp_out, dy_f32);
            o_f64[i] = oo - eps_fd;
            cpuGatedRmsNormFwd(o_f64, z_f64, w_f64, tmp_out, tmp_inv, total_heads, hd, eps);
            const lm = dotF64(tmp_out, dy_f32);
            o_f64[i] = oo;
            try testing.expect(@abs(@as(f64, gpu_do[i]) - (lp - lm) / (2.0 * eps_fd)) < 1e-3);

            const oz = z_f64[i];
            z_f64[i] = oz + eps_fd;
            cpuGatedRmsNormFwd(o_f64, z_f64, w_f64, tmp_out, tmp_inv, total_heads, hd, eps);
            const zp = dotF64(tmp_out, dy_f32);
            z_f64[i] = oz - eps_fd;
            cpuGatedRmsNormFwd(o_f64, z_f64, w_f64, tmp_out, tmp_inv, total_heads, hd, eps);
            const zm = dotF64(tmp_out, dy_f32);
            z_f64[i] = oz;
            try testing.expect(@abs(@as(f64, gpu_dz[i]) - (zp - zm) / (2.0 * eps_fd)) < 1e-3);
        }

        for (0..hd) |d| {
            const ow = w_f64[d];
            w_f64[d] = ow + eps_fd;
            cpuGatedRmsNormFwd(o_f64, z_f64, w_f64, tmp_out, tmp_inv, total_heads, hd, eps);
            const lp = dotF64(tmp_out, dy_f32);
            w_f64[d] = ow - eps_fd;
            cpuGatedRmsNormFwd(o_f64, z_f64, w_f64, tmp_out, tmp_inv, total_heads, hd, eps);
            const lm = dotF64(tmp_out, dy_f32);
            w_f64[d] = ow;
            try testing.expect(@abs(@as(f64, gpu_dw[d]) - (lp - lm) / (2.0 * eps_fd)) < 1e-3);
        }
    }

    try testing.expectEqual(@as(usize, 0), device.accounting.live_buffer_count);
}

// ---------------------------------------------------------------------------
// Test 4b: End-to-End Composed GDN Chain (Conv1D -> GatePrep -> Recurrence -> GatedRMSNorm)
// ---------------------------------------------------------------------------

fn cpuGdnChainFwd(
    allocator: std.mem.Allocator,
    qkv_raw: []const f64,
    conv_w: []const f64,
    a_in: []const f64,
    b_in: []const f64,
    a_log: []const f64,
    dt_bias: []const f64,
    z_in: []const f64,
    norm_w: []const f64,
    y_out: []f64,
    B: usize,
    T: usize,
    H_k: usize,
    H_v: usize,
    d_k: usize,
    d_v: usize,
    K: usize,
    eps: f64,
) !void {
    const conv_dim = 2 * H_k * d_k + H_v * d_v;
    const val_dim = H_v * d_v;
    const rows = B * T;

    const qkv_silu = try allocator.alloc(f64, rows * conv_dim);
    defer allocator.free(qkv_silu);
    const conv_pre = try allocator.alloc(f64, rows * conv_dim);
    defer allocator.free(conv_pre);
    const g = try allocator.alloc(f64, rows * H_v);
    defer allocator.free(g);
    const beta = try allocator.alloc(f64, rows * H_v);
    defer allocator.free(beta);
    const o = try allocator.alloc(f64, rows * val_dim);
    defer allocator.free(o);
    const inv_rms = try allocator.alloc(f64, rows * H_v);
    defer allocator.free(inv_rms);

    cpuConv1dSiluFwd(qkv_raw, conv_w, qkv_silu, conv_pre, B, T, conv_dim, K);
    cpuGatePrepFwd(a_in, b_in, a_log, dt_bias, g, beta, rows, H_v);
    try cpuRecurrenceFwd(allocator, qkv_silu, g, beta, o, B, T, H_k, H_v, d_k, d_v, eps);
    cpuGatedRmsNormFwd(o, z_in, norm_w, y_out, inv_rms, rows * H_v, d_v, eps);
}

test "gdn train: end-to-end composed GDN pipeline (conv1d -> gate_prep -> recurrence -> gated_rmsnorm) FD check" {
    const allocator = testing.allocator;
    var device = try metal.Device.initDefault();
    defer device.deinit();
    var kernels = try TrainKernelLib.init(&device);
    defer kernels.deinit();

    const B: usize = 2;
    const T: usize = 9;
    const H_k: usize = 2;
    const H_v: usize = 4;
    const d_k: usize = 8;
    const d_v: usize = 8;
    const K: usize = 4;
    const chunk_size: usize = 4;
    const conv_dim = 2 * H_k * d_k + H_v * d_v;
    const val_dim = H_v * d_v;
    const rows = B * T;
    const eps: f32 = 1e-6;

    const qkv_raw = try allocator.alloc(f32, rows * conv_dim);
    defer allocator.free(qkv_raw);
    const conv_w = try allocator.alloc(f32, conv_dim * K);
    defer allocator.free(conv_w);
    const a_in = try allocator.alloc(f32, rows * H_v);
    defer allocator.free(a_in);
    const b_in = try allocator.alloc(f32, rows * H_v);
    defer allocator.free(b_in);
    const a_log = try allocator.alloc(f32, H_v);
    defer allocator.free(a_log);
    const dt_bias = try allocator.alloc(f32, H_v);
    defer allocator.free(dt_bias);
    const z_in = try allocator.alloc(f32, rows * val_dim);
    defer allocator.free(z_in);
    const norm_w = try allocator.alloc(f32, d_v);
    defer allocator.free(norm_w);
    const dy = try allocator.alloc(f32, rows * val_dim);
    defer allocator.free(dy);

    fillDeterministic(qkv_raw, 0x9100, 0.6);
    fillDeterministic(conv_w, 0x9200, 0.5);
    fillDeterministic(a_in, 0x9300, 0.8);
    fillDeterministic(b_in, 0x9400, 0.8);
    fillDeterministic(a_log, 0x9500, 0.4);
    fillDeterministic(dt_bias, 0x9600, 0.4);
    fillDeterministic(z_in, 0x9700, 0.8);
    fillDeterministic(norm_w, 0x9800, 0.7);
    fillDeterministic(dy, 0x9900, 0.5);

    const gpu_y = try allocator.alloc(f32, rows * val_dim);
    defer allocator.free(gpu_y);
    const gpu_dqkv = try allocator.alloc(f32, rows * conv_dim);
    defer allocator.free(gpu_dqkv);
    const gpu_dcw = try allocator.alloc(f32, conv_dim * K);
    defer allocator.free(gpu_dcw);
    const gpu_da = try allocator.alloc(f32, rows * H_v);
    defer allocator.free(gpu_da);
    const gpu_db = try allocator.alloc(f32, rows * H_v);
    defer allocator.free(gpu_db);
    const gpu_dalog = try allocator.alloc(f32, H_v);
    defer allocator.free(gpu_dalog);
    const gpu_ddt = try allocator.alloc(f32, H_v);
    defer allocator.free(gpu_ddt);
    const gpu_dz = try allocator.alloc(f32, rows * val_dim);
    defer allocator.free(gpu_dz);
    const gpu_dnw = try allocator.alloc(f32, d_v);
    defer allocator.free(gpu_dnw);

    {
        var qkv_raw_buf = try allocAndUpload(&device, qkv_raw);
        defer qkv_raw_buf.deinit();
        var conv_w_buf = try allocAndUpload(&device, conv_w);
        defer conv_w_buf.deinit();
        var a_buf = try allocAndUpload(&device, a_in);
        defer a_buf.deinit();
        var b_buf = try allocAndUpload(&device, b_in);
        defer b_buf.deinit();
        var alog_buf = try allocAndUpload(&device, a_log);
        defer alog_buf.deinit();
        var dt_buf = try allocAndUpload(&device, dt_bias);
        defer dt_buf.deinit();
        var z_buf = try allocAndUpload(&device, z_in);
        defer z_buf.deinit();
        var nw_buf = try allocAndUpload(&device, norm_w);
        defer nw_buf.deinit();
        var dy_buf = try allocAndUpload(&device, dy);
        defer dy_buf.deinit();

        var qkv_silu_buf = try device.allocShared(rows * conv_dim * @sizeOf(f32));
        defer qkv_silu_buf.deinit();
        var conv_pre_buf = try device.allocShared(rows * conv_dim * @sizeOf(f32));
        defer conv_pre_buf.deinit();
        var g_buf = try device.allocShared(rows * H_v * @sizeOf(f32));
        defer g_buf.deinit();
        var beta_buf = try device.allocShared(rows * H_v * @sizeOf(f32));
        defer beta_buf.deinit();
        var o_buf = try device.allocShared(rows * val_dim * @sizeOf(f32));
        defer o_buf.deinit();
        var y_buf = try device.allocShared(rows * val_dim * @sizeOf(f32));
        defer y_buf.deinit();
        var inv_rms_buf = try device.allocShared(rows * H_v * @sizeOf(f32));
        defer inv_rms_buf.deinit();

        const ckpt_elems = TrainKernelLib.gdnRecurrenceCkptElems(B, T, H_v, d_k, d_v, chunk_size);
        const state_scratch_elems = TrainKernelLib.gdnRecurrenceBwdStateScratchElems(B, H_v, d_k, d_v, chunk_size);
        const qk_scratch_elems = TrainKernelLib.gdnRecurrenceBwdQkScratchElems(B, T, H_v, d_k);
        var ckpt_buf = try device.allocShared(ckpt_elems * @sizeOf(f32));
        defer ckpt_buf.deinit();
        var state_scratch_buf = try device.allocShared(state_scratch_elems * @sizeOf(f32));
        defer state_scratch_buf.deinit();
        var dq_hat_buf = try device.allocShared(qk_scratch_elems * @sizeOf(f32));
        defer dq_hat_buf.deinit();
        var dk_hat_buf = try device.allocShared(qk_scratch_elems * @sizeOf(f32));
        defer dk_hat_buf.deinit();

        var do_buf = try device.allocShared(rows * val_dim * @sizeOf(f32));
        defer do_buf.deinit();
        var dz_buf = try device.allocShared(rows * val_dim * @sizeOf(f32));
        defer dz_buf.deinit();
        var dnw_buf = try device.allocShared(d_v * @sizeOf(f32));
        defer dnw_buf.deinit();
        var dqkv_silu_buf = try device.allocShared(rows * conv_dim * @sizeOf(f32));
        defer dqkv_silu_buf.deinit();
        var dg_buf = try device.allocShared(rows * H_v * @sizeOf(f32));
        defer dg_buf.deinit();
        var dbeta_buf = try device.allocShared(rows * H_v * @sizeOf(f32));
        defer dbeta_buf.deinit();
        var da_buf = try device.allocShared(rows * H_v * @sizeOf(f32));
        defer da_buf.deinit();
        var db_buf = try device.allocShared(rows * H_v * @sizeOf(f32));
        defer db_buf.deinit();
        var dalog_buf = try device.allocShared(H_v * @sizeOf(f32));
        defer dalog_buf.deinit();
        var ddt_buf = try device.allocShared(H_v * @sizeOf(f32));
        defer ddt_buf.deinit();
        var dqkv_raw_buf = try device.allocShared(rows * conv_dim * @sizeOf(f32));
        defer dqkv_raw_buf.deinit();
        var dconv_w_buf = try device.allocShared(conv_dim * K * @sizeOf(f32));
        defer dconv_w_buf.deinit();

        var cmd = try device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoder();
        try kernels.encodeGdnConv1dSiluFwd(&enc, BufferSlice.whole(&qkv_raw_buf), BufferSlice.whole(&conv_w_buf), BufferSlice.whole(&qkv_silu_buf), BufferSlice.whole(&conv_pre_buf), B, T, conv_dim, K);
        try kernels.encodeGdnGatePrepFwd(&enc, BufferSlice.whole(&a_buf), BufferSlice.whole(&b_buf), BufferSlice.whole(&alog_buf), BufferSlice.whole(&dt_buf), BufferSlice.whole(&g_buf), BufferSlice.whole(&beta_buf), rows, H_v);
        try kernels.encodeGdnRecurrenceFwd(&enc, BufferSlice.whole(&qkv_silu_buf), BufferSlice.whole(&g_buf), BufferSlice.whole(&beta_buf), BufferSlice.whole(&o_buf), BufferSlice.whole(&ckpt_buf), B, T, H_k, H_v, d_k, d_v, chunk_size, eps);
        try kernels.encodeGdnGatedRmsNormFwd(&enc, BufferSlice.whole(&o_buf), BufferSlice.whole(&z_buf), BufferSlice.whole(&nw_buf), BufferSlice.whole(&y_buf), BufferSlice.whole(&inv_rms_buf), rows * H_v, d_v, eps);
        try kernels.encodeGdnGatedRmsNormBwd(&enc, BufferSlice.whole(&o_buf), BufferSlice.whole(&z_buf), BufferSlice.whole(&nw_buf), BufferSlice.whole(&inv_rms_buf), BufferSlice.whole(&dy_buf), BufferSlice.whole(&do_buf), BufferSlice.whole(&dz_buf), BufferSlice.whole(&dnw_buf), rows * H_v, d_v, false, false);
        try kernels.encodeGdnRecurrenceBwd(&enc, BufferSlice.whole(&qkv_silu_buf), BufferSlice.whole(&g_buf), BufferSlice.whole(&beta_buf), BufferSlice.whole(&ckpt_buf), BufferSlice.whole(&do_buf), BufferSlice.whole(&state_scratch_buf), BufferSlice.whole(&dq_hat_buf), BufferSlice.whole(&dk_hat_buf), BufferSlice.whole(&dqkv_silu_buf), BufferSlice.whole(&dg_buf), BufferSlice.whole(&dbeta_buf), B, T, H_k, H_v, d_k, d_v, chunk_size, eps);
        try kernels.encodeGdnGatePrepBwd(&enc, BufferSlice.whole(&a_buf), BufferSlice.whole(&b_buf), BufferSlice.whole(&alog_buf), BufferSlice.whole(&dt_buf), BufferSlice.whole(&dg_buf), BufferSlice.whole(&dbeta_buf), BufferSlice.whole(&da_buf), BufferSlice.whole(&db_buf), BufferSlice.whole(&dalog_buf), BufferSlice.whole(&ddt_buf), rows, H_v, false, false);
        try kernels.encodeGdnConv1dSiluBwd(&enc, BufferSlice.whole(&qkv_raw_buf), BufferSlice.whole(&conv_pre_buf), BufferSlice.whole(&conv_w_buf), BufferSlice.whole(&dqkv_silu_buf), BufferSlice.whole(&dqkv_raw_buf), BufferSlice.whole(&dconv_w_buf), B, T, conv_dim, K, false, false);
        enc.end();
        _ = try TrainKernelLib.submitAndProfile(&cmd, null, "gdn_chain_test");

        try y_buf.readSlice(f32, gpu_y);
        try dqkv_raw_buf.readSlice(f32, gpu_dqkv);
        try dconv_w_buf.readSlice(f32, gpu_dcw);
        try da_buf.readSlice(f32, gpu_da);
        try db_buf.readSlice(f32, gpu_db);
        try dalog_buf.readSlice(f32, gpu_dalog);
        try ddt_buf.readSlice(f32, gpu_ddt);
        try dz_buf.readSlice(f32, gpu_dz);
        try dnw_buf.readSlice(f32, gpu_dnw);
    }

    const qkv_f64 = try toF64(allocator, qkv_raw);
    defer allocator.free(qkv_f64);
    const cw_f64 = try toF64(allocator, conv_w);
    defer allocator.free(cw_f64);
    const a_f64 = try toF64(allocator, a_in);
    defer allocator.free(a_f64);
    const b_f64 = try toF64(allocator, b_in);
    defer allocator.free(b_f64);
    const alog_f64 = try toF64(allocator, a_log);
    defer allocator.free(alog_f64);
    const dt_f64 = try toF64(allocator, dt_bias);
    defer allocator.free(dt_f64);
    const z_f64 = try toF64(allocator, z_in);
    defer allocator.free(z_f64);
    const nw_f64 = try toF64(allocator, norm_w);
    defer allocator.free(nw_f64);
    const ref_y = try allocator.alloc(f64, rows * val_dim);
    defer allocator.free(ref_y);

    try cpuGdnChainFwd(allocator, qkv_f64, cw_f64, a_f64, b_f64, alog_f64, dt_f64, z_f64, nw_f64, ref_y, B, T, H_k, H_v, d_k, d_v, K, eps);
    try testing.expect(maxAbsDiffF64(gpu_y, ref_y) <= 1e-5);

    const eps_fd: f64 = 1e-5;
    const tmp_y = try allocator.alloc(f64, rows * val_dim);
    defer allocator.free(tmp_y);

    // Check ALL parameters (a_log, dt_bias, norm_w, conv_w samples) + input slices via central FD
    for (0..H_v) |h| {
        const o1 = alog_f64[h];
        alog_f64[h] = o1 + eps_fd;
        try cpuGdnChainFwd(allocator, qkv_f64, cw_f64, a_f64, b_f64, alog_f64, dt_f64, z_f64, nw_f64, tmp_y, B, T, H_k, H_v, d_k, d_v, K, eps);
        const lp = dotF64(tmp_y, dy);
        alog_f64[h] = o1 - eps_fd;
        try cpuGdnChainFwd(allocator, qkv_f64, cw_f64, a_f64, b_f64, alog_f64, dt_f64, z_f64, nw_f64, tmp_y, B, T, H_k, H_v, d_k, d_v, K, eps);
        const lm = dotF64(tmp_y, dy);
        alog_f64[h] = o1;
        try testing.expect(@abs(@as(f64, gpu_dalog[h]) - (lp - lm) / (2.0 * eps_fd)) < 1e-3);

        const o2 = dt_f64[h];
        dt_f64[h] = o2 + eps_fd;
        try cpuGdnChainFwd(allocator, qkv_f64, cw_f64, a_f64, b_f64, alog_f64, dt_f64, z_f64, nw_f64, tmp_y, B, T, H_k, H_v, d_k, d_v, K, eps);
        const dp = dotF64(tmp_y, dy);
        dt_f64[h] = o2 - eps_fd;
        try cpuGdnChainFwd(allocator, qkv_f64, cw_f64, a_f64, b_f64, alog_f64, dt_f64, z_f64, nw_f64, tmp_y, B, T, H_k, H_v, d_k, d_v, K, eps);
        const dm = dotF64(tmp_y, dy);
        dt_f64[h] = o2;
        try testing.expect(@abs(@as(f64, gpu_ddt[h]) - (dp - dm) / (2.0 * eps_fd)) < 1e-3);
    }

    for (0..d_v) |d| {
        const ow = nw_f64[d];
        nw_f64[d] = ow + eps_fd;
        try cpuGdnChainFwd(allocator, qkv_f64, cw_f64, a_f64, b_f64, alog_f64, dt_f64, z_f64, nw_f64, tmp_y, B, T, H_k, H_v, d_k, d_v, K, eps);
        const lp = dotF64(tmp_y, dy);
        nw_f64[d] = ow - eps_fd;
        try cpuGdnChainFwd(allocator, qkv_f64, cw_f64, a_f64, b_f64, alog_f64, dt_f64, z_f64, nw_f64, tmp_y, B, T, H_k, H_v, d_k, d_v, K, eps);
        const lm = dotF64(tmp_y, dy);
        nw_f64[d] = ow;
        try testing.expect(@abs(@as(f64, gpu_dnw[d]) - (lp - lm) / (2.0 * eps_fd)) < 1e-3);
    }

    for ([_]usize{ 0, 17, 63, 128, 255 }) |idx| {
        if (idx < cw_f64.len) {
            const oc = cw_f64[idx];
            cw_f64[idx] = oc + eps_fd;
            try cpuGdnChainFwd(allocator, qkv_f64, cw_f64, a_f64, b_f64, alog_f64, dt_f64, z_f64, nw_f64, tmp_y, B, T, H_k, H_v, d_k, d_v, K, eps);
            const lp = dotF64(tmp_y, dy);
            cw_f64[idx] = oc - eps_fd;
            try cpuGdnChainFwd(allocator, qkv_f64, cw_f64, a_f64, b_f64, alog_f64, dt_f64, z_f64, nw_f64, tmp_y, B, T, H_k, H_v, d_k, d_v, K, eps);
            const lm = dotF64(tmp_y, dy);
            cw_f64[idx] = oc;
            try testing.expect(@abs(@as(f64, gpu_dcw[idx]) - (lp - lm) / (2.0 * eps_fd)) < 1e-3);
        }
    }

    for ([_]usize{ 0, 12, 33, 210, 500, rows * conv_dim - 1 }) |idx| {
        const ox = qkv_f64[idx];
        qkv_f64[idx] = ox + eps_fd;
        try cpuGdnChainFwd(allocator, qkv_f64, cw_f64, a_f64, b_f64, alog_f64, dt_f64, z_f64, nw_f64, tmp_y, B, T, H_k, H_v, d_k, d_v, K, eps);
        const lp = dotF64(tmp_y, dy);
        qkv_f64[idx] = ox - eps_fd;
        try cpuGdnChainFwd(allocator, qkv_f64, cw_f64, a_f64, b_f64, alog_f64, dt_f64, z_f64, nw_f64, tmp_y, B, T, H_k, H_v, d_k, d_v, K, eps);
        const lm = dotF64(tmp_y, dy);
        qkv_f64[idx] = ox;
        try testing.expect(@abs(@as(f64, gpu_dqkv[idx]) - (lp - lm) / (2.0 * eps_fd)) < 1e-3);
    }

    for ([_]usize{ 0, 5, 19, rows * H_v - 1 }) |idx| {
        const oa = a_f64[idx];
        a_f64[idx] = oa + eps_fd;
        try cpuGdnChainFwd(allocator, qkv_f64, cw_f64, a_f64, b_f64, alog_f64, dt_f64, z_f64, nw_f64, tmp_y, B, T, H_k, H_v, d_k, d_v, K, eps);
        const ap = dotF64(tmp_y, dy);
        a_f64[idx] = oa - eps_fd;
        try cpuGdnChainFwd(allocator, qkv_f64, cw_f64, a_f64, b_f64, alog_f64, dt_f64, z_f64, nw_f64, tmp_y, B, T, H_k, H_v, d_k, d_v, K, eps);
        const am = dotF64(tmp_y, dy);
        a_f64[idx] = oa;
        try testing.expect(@abs(@as(f64, gpu_da[idx]) - (ap - am) / (2.0 * eps_fd)) < 1e-3);

        const ob = b_f64[idx];
        b_f64[idx] = ob + eps_fd;
        try cpuGdnChainFwd(allocator, qkv_f64, cw_f64, a_f64, b_f64, alog_f64, dt_f64, z_f64, nw_f64, tmp_y, B, T, H_k, H_v, d_k, d_v, K, eps);
        const bp = dotF64(tmp_y, dy);
        b_f64[idx] = ob - eps_fd;
        try cpuGdnChainFwd(allocator, qkv_f64, cw_f64, a_f64, b_f64, alog_f64, dt_f64, z_f64, nw_f64, tmp_y, B, T, H_k, H_v, d_k, d_v, K, eps);
        const bm = dotF64(tmp_y, dy);
        b_f64[idx] = ob;
        try testing.expect(@abs(@as(f64, gpu_db[idx]) - (bp - bm) / (2.0 * eps_fd)) < 1e-3);
    }

    for ([_]usize{ 0, 29, rows * val_dim - 1 }) |idx| {
        const oz = z_f64[idx];
        z_f64[idx] = oz + eps_fd;
        try cpuGdnChainFwd(allocator, qkv_f64, cw_f64, a_f64, b_f64, alog_f64, dt_f64, z_f64, nw_f64, tmp_y, B, T, H_k, H_v, d_k, d_v, K, eps);
        const zp = dotF64(tmp_y, dy);
        z_f64[idx] = oz - eps_fd;
        try cpuGdnChainFwd(allocator, qkv_f64, cw_f64, a_f64, b_f64, alog_f64, dt_f64, z_f64, nw_f64, tmp_y, B, T, H_k, H_v, d_k, d_v, K, eps);
        const zm = dotF64(tmp_y, dy);
        z_f64[idx] = oz;
        try testing.expect(@abs(@as(f64, gpu_dz[idx]) - (zp - zm) / (2.0 * eps_fd)) < 1e-3);
    }

    try testing.expectEqual(@as(usize, 0), device.accounting.live_buffer_count);
}

// ---------------------------------------------------------------------------
// Test 5: Full-Attention Split Q/Gate, Merge dQ/dGate, Output Gate & Partial RoPE
// ---------------------------------------------------------------------------

test "gdn train: split_q_gate, output gate, and partial RoPE (standard, SWA, recall) parity and gradients" {
    const allocator = testing.allocator;
    var device = try metal.Device.initDefault();
    defer device.deinit();
    var kernels = try TrainKernelLib.init(&device);
    defer kernels.deinit();

    // 5A. Split Q/Gate -> Output Gate Fwd/Bwd -> Merge dQ/dGate with head_dim = 256
    {
        const rows: usize = 5;
        const n_heads: usize = 4;
        const hd: usize = 256;
        const q_elems = rows * n_heads * hd;
        const qproj_elems = q_elems * 2;

        const qproj_f32 = try allocator.alloc(f32, qproj_elems);
        defer allocator.free(qproj_f32);
        const ctx_f32 = try allocator.alloc(f32, q_elems);
        defer allocator.free(ctx_f32);
        const dout_f32 = try allocator.alloc(f32, q_elems);
        defer allocator.free(dout_f32);
        const dq_in_f32 = try allocator.alloc(f32, q_elems);
        defer allocator.free(dq_in_f32);

        fillDeterministic(qproj_f32, 0x5100, 0.9);
        fillDeterministic(ctx_f32, 0x5200, 0.8);
        fillDeterministic(dout_f32, 0x5300, 0.6);
        fillDeterministic(dq_in_f32, 0x5400, 0.7);

        var qproj_buf = try allocAndUpload(&device, qproj_f32);
        defer qproj_buf.deinit();
        var ctx_buf = try allocAndUpload(&device, ctx_f32);
        defer ctx_buf.deinit();
        var dout_buf = try allocAndUpload(&device, dout_f32);
        defer dout_buf.deinit();
        var dq_in_buf = try allocAndUpload(&device, dq_in_f32);
        defer dq_in_buf.deinit();

        var q_buf = try device.allocShared(q_elems * @sizeOf(f32));
        defer q_buf.deinit();
        var gate_buf = try device.allocShared(q_elems * @sizeOf(f32));
        defer gate_buf.deinit();
        var out_buf = try device.allocShared(q_elems * @sizeOf(f32));
        defer out_buf.deinit();
        var dctx_buf = try device.allocShared(q_elems * @sizeOf(f32));
        defer dctx_buf.deinit();
        var dgate_buf = try device.allocShared(q_elems * @sizeOf(f32));
        defer dgate_buf.deinit();
        var dqproj_buf = try device.allocShared(qproj_elems * @sizeOf(f32));
        defer dqproj_buf.deinit();

        var cmd = try device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoder();
        try kernels.encodeSplitQGate(&enc, BufferSlice.whole(&qproj_buf), BufferSlice.whole(&q_buf), BufferSlice.whole(&gate_buf), rows, n_heads, hd);
        try kernels.encodeAttnOutputGateFwd(&enc, BufferSlice.whole(&ctx_buf), BufferSlice.whole(&gate_buf), BufferSlice.whole(&out_buf), q_elems);
        try kernels.encodeAttnOutputGateBwd(&enc, BufferSlice.whole(&dout_buf), BufferSlice.whole(&ctx_buf), BufferSlice.whole(&gate_buf), BufferSlice.whole(&dctx_buf), BufferSlice.whole(&dgate_buf), q_elems);
        try kernels.encodeMergeDqDgate(&enc, BufferSlice.whole(&dq_in_buf), BufferSlice.whole(&dgate_buf), BufferSlice.whole(&dqproj_buf), rows, n_heads, hd);
        enc.end();
        _ = try TrainKernelLib.submitAndProfile(&cmd, null, "q_gate_test");

        const gpu_q = try allocator.alloc(f32, q_elems);
        defer allocator.free(gpu_q);
        const gpu_gate = try allocator.alloc(f32, q_elems);
        defer allocator.free(gpu_gate);
        const gpu_out = try allocator.alloc(f32, q_elems);
        defer allocator.free(gpu_out);
        const gpu_dctx = try allocator.alloc(f32, q_elems);
        defer allocator.free(gpu_dctx);
        const gpu_dgate = try allocator.alloc(f32, q_elems);
        defer allocator.free(gpu_dgate);
        const gpu_dqproj = try allocator.alloc(f32, qproj_elems);
        defer allocator.free(gpu_dqproj);

        try q_buf.readSlice(f32, gpu_q);
        try gate_buf.readSlice(f32, gpu_gate);
        try out_buf.readSlice(f32, gpu_out);
        try dctx_buf.readSlice(f32, gpu_dctx);
        try dgate_buf.readSlice(f32, gpu_dgate);
        try dqproj_buf.readSlice(f32, gpu_dqproj);

        for (0..rows * n_heads) |rh| {
            for (0..hd) |d| {
                const qi = rh * hd + d;
                const pi = rh * 2 * hd + d;
                try testing.expectEqual(qproj_f32[pi], gpu_q[qi]);
                try testing.expectEqual(qproj_f32[pi + hd], gpu_gate[qi]);
                const sig = sigmoidF64(@as(f64, gpu_gate[qi]));
                const ref_y = @as(f64, ctx_f32[qi]) * sig;
                const ref_dc = @as(f64, dout_f32[qi]) * sig;
                const ref_dg = @as(f64, dout_f32[qi]) * @as(f64, ctx_f32[qi]) * sig * (1.0 - sig);
                try testing.expect(@abs(@as(f64, gpu_out[qi]) - ref_y) <= 1e-5);
                try testing.expect(@abs(@as(f64, gpu_dctx[qi]) - ref_dc) <= 1e-5);
                try testing.expect(@abs(@as(f64, gpu_dgate[qi]) - ref_dg) <= 1e-5);
                try testing.expectEqual(dq_in_f32[qi], gpu_dqproj[pi]);
                try testing.expectEqual(gpu_dgate[qi], gpu_dqproj[pi + hd]);
            }
        }
    }

    // 5B. Batched Partial RoPE (Standard, SWA, Recall-Block) with head_dim = 256, rotary_dim = 64
    {
        const B: usize = 2;
        const T: usize = 6;
        const n_heads: usize = 4;
        const hd: usize = 256;
        const rdim: usize = 64; // 0.25 * 256 matching Qwen3.8-27B
        const pos_offset: usize = 13;
        const theta: f32 = 10_000_000.0;
        const elems = B * T * n_heads * hd;

        const orig = try allocator.alloc(f32, elems);
        defer allocator.free(orig);
        fillDeterministic(orig, 0x5500, 1.0);

        const cpu_rot = try allocator.dupe(f32, orig);
        defer allocator.free(cpu_rot);
        for (0..B) |b| {
            for (0..T) |s| {
                const row_off = (b * T + s) * n_heads * hd;
                refract.qwen38.gdn_cpu.applyPartialRopeInPlace(
                    cpu_rot[row_off .. row_off + n_heads * hd],
                    n_heads,
                    hd,
                    rdim,
                    pos_offset + s,
                    theta,
                );
            }
        }

        var data_buf = try allocAndUpload(&device, orig);
        defer data_buf.deinit();

        // Forward partial RoPE
        var cmd1 = try device.beginCommandBuffer();
        defer cmd1.deinit();
        var enc1 = try cmd1.beginComputeEncoder();
        try kernels.encodeBatchedPartialRope(&enc1, BufferSlice.whole(&data_buf), B, T, n_heads, hd, rdim, pos_offset, theta, true);
        enc1.end();
        _ = try TrainKernelLib.submitAndProfile(&cmd1, null, "partial_rope_fwd");

        const gpu_rot = try allocator.alloc(f32, elems);
        defer allocator.free(gpu_rot);
        try data_buf.readSlice(f32, gpu_rot);
        try testing.expect(maxAbsDiff(gpu_rot, cpu_rot) <= 1e-5);

        // Verify non-rotary tail [64..256) is bit-identical to original
        for (0..B * T * n_heads) |rh| {
            const base = rh * hd;
            for (rdim..hd) |d| {
                try testing.expectEqual(orig[base + d], gpu_rot[base + d]);
            }
        }

        // Backward partial RoPE (transpose/inverse) recovers original
        var cmd2 = try device.beginCommandBuffer();
        defer cmd2.deinit();
        var enc2 = try cmd2.beginComputeEncoder();
        try kernels.encodeBatchedPartialRope(&enc2, BufferSlice.whole(&data_buf), B, T, n_heads, hd, rdim, pos_offset, theta, false);
        enc2.end();
        _ = try TrainKernelLib.submitAndProfile(&cmd2, null, "partial_rope_bwd");

        const gpu_inv = try allocator.alloc(f32, elems);
        defer allocator.free(gpu_inv);
        try data_buf.readSlice(f32, gpu_inv);
        try testing.expect(maxAbsDiff(gpu_inv, orig) <= 1e-5);
    }

    // 5C. SWA Partial RoPE & Recall-Block Partial RoPE (head_dim = 256, rotary_dim = 64)
    {
        const B: usize = 2;
        const num_chunks: usize = 2;
        const prefix_len: usize = 2;
        const chunk_size: usize = 4;
        const num_tokens: usize = 8;
        const seq_rows = num_chunks * prefix_len + num_tokens;
        const n_heads: usize = 3;
        const hd: usize = 256;
        const rdim: usize = 64;
        const theta: f32 = 10_000_000.0;
        const elems = B * seq_rows * n_heads * hd;

        const orig = try allocator.alloc(f32, elems);
        defer allocator.free(orig);
        fillDeterministic(orig, 0x5600, 1.0);

        const cpu_rot = try allocator.dupe(f32, orig);
        defer allocator.free(cpu_rot);
        const pref_rows = num_chunks * prefix_len;
        for (0..B) |b| {
            for (0..seq_rows) |r| {
                const pos: usize = if (r < pref_rows)
                    (r / prefix_len) * chunk_size + (r % prefix_len)
                else
                    (r - pref_rows) + prefix_len;
                const row_off = (b * seq_rows + r) * n_heads * hd;
                refract.qwen38.gdn_cpu.applyPartialRopeInPlace(
                    cpu_rot[row_off .. row_off + n_heads * hd],
                    n_heads,
                    hd,
                    rdim,
                    pos,
                    theta,
                );
            }
        }

        var swa_buf = try allocAndUpload(&device, orig);
        defer swa_buf.deinit();

        var cmd = try device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoder();
        try kernels.encodeBatchedSwaPartialRope(&enc, BufferSlice.whole(&swa_buf), B, num_chunks, prefix_len, chunk_size, num_tokens, n_heads, hd, rdim, theta, true);
        enc.end();
        _ = try TrainKernelLib.submitAndProfile(&cmd, null, "swa_partial_rope_fwd");

        const gpu_swa = try allocator.alloc(f32, elems);
        defer allocator.free(gpu_swa);
        try swa_buf.readSlice(f32, gpu_swa);
        try testing.expect(maxAbsDiff(gpu_swa, cpu_rot) <= 1e-5);

        // Invert via dir=-1
        var cmd2 = try device.beginCommandBuffer();
        defer cmd2.deinit();
        var enc2 = try cmd2.beginComputeEncoder();
        try kernels.encodeBatchedSwaPartialRope(&enc2, BufferSlice.whole(&swa_buf), B, num_chunks, prefix_len, chunk_size, num_tokens, n_heads, hd, rdim, theta, false);
        enc2.end();
        _ = try TrainKernelLib.submitAndProfile(&cmd2, null, "swa_partial_rope_bwd");
        try swa_buf.readSlice(f32, gpu_swa);
        try testing.expect(maxAbsDiff(gpu_swa, orig) <= 1e-5);
    }

    {
        const B: usize = 2;
        const num_blocks: usize = 3;
        const block_len: usize = 4;
        const block_stride: usize = 4;
        const rope_base: usize = 2;
        const n_heads: usize = 2;
        const hd: usize = 256;
        const rdim: usize = 64;
        const theta: f32 = 10_000_000.0;
        const total_rows = B * num_blocks * block_len;
        const elems = total_rows * n_heads * hd;

        const orig = try allocator.alloc(f32, elems);
        defer allocator.free(orig);
        fillDeterministic(orig, 0x5700, 1.0);

        const cpu_rot = try allocator.dupe(f32, orig);
        defer allocator.free(cpu_rot);
        for (0..B) |s| {
            for (0..num_blocks) |m| {
                for (0..block_len) |bl| {
                    const row = (s * num_blocks + m) * block_len + bl;
                    const pos = m * block_stride + bl + rope_base;
                    refract.qwen38.gdn_cpu.applyPartialRopeInPlace(
                        cpu_rot[row * n_heads * hd ..][0 .. n_heads * hd],
                        n_heads,
                        hd,
                        rdim,
                        pos,
                        theta,
                    );
                }
            }
        }

        var rec_buf = try allocAndUpload(&device, orig);
        defer rec_buf.deinit();

        var cmd = try device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoder();
        try kernels.encodeBatchedRecallBlockPartialRope(&enc, BufferSlice.whole(&rec_buf), B, num_blocks, block_len, block_stride, rope_base, n_heads, hd, rdim, theta, true);
        enc.end();
        _ = try TrainKernelLib.submitAndProfile(&cmd, null, "recall_partial_rope_fwd");

        const gpu_rec = try allocator.alloc(f32, elems);
        defer allocator.free(gpu_rec);
        try rec_buf.readSlice(f32, gpu_rec);
        try testing.expect(maxAbsDiff(gpu_rec, cpu_rot) <= 1e-5);

        var cmd2 = try device.beginCommandBuffer();
        defer cmd2.deinit();
        var enc2 = try cmd2.beginComputeEncoder();
        try kernels.encodeBatchedRecallBlockPartialRope(&enc2, BufferSlice.whole(&rec_buf), B, num_blocks, block_len, block_stride, rope_base, n_heads, hd, rdim, theta, false);
        enc2.end();
        _ = try TrainKernelLib.submitAndProfile(&cmd2, null, "recall_partial_rope_bwd");
        try rec_buf.readSlice(f32, gpu_rec);
        try testing.expect(maxAbsDiff(gpu_rec, orig) <= 1e-5);
    }

    try testing.expectEqual(@as(usize, 0), device.accounting.live_buffer_count);
}

// ---------------------------------------------------------------------------
// Test 6: Full Qwen3.8-27B GDN Dims (H_k=16, H_v=48, d_k=128, d_v=128) &
//         head_dim = 256 Causal & SWA Attention Forward + Backward Parity
// ---------------------------------------------------------------------------

test "gdn train: Qwen3.8-27B full GDN dims (16/48, 128/128) and head_dim=256 causal & SWA attention" {
    const allocator = testing.allocator;
    var device = try metal.Device.initDefault();
    defer device.deinit();
    var kernels = try TrainKernelLib.init(&device);
    defer kernels.deinit();

    // 6A. Full Qwen3.8-27B GDN dimensions: H_k=16, H_v=48, d_k=128, d_v=128, K=4, T=20, chunk_size=16
    {
        const B: usize = 1;
        const T: usize = 20;
        const H_k: usize = 16;
        const H_v: usize = 48;
        const d_k: usize = 128;
        const d_v: usize = 128;
        const K: usize = 4;
        const chunk_size: usize = 16;
        const key_dim = H_k * d_k;
        const val_dim = H_v * d_v;
        const conv_dim = 2 * key_dim + val_dim; // 10240
        const rows = B * T;
        const eps: f32 = 1e-6;

        const qkv_raw = try allocator.alloc(f32, rows * conv_dim);
        defer allocator.free(qkv_raw);
        const conv_w = try allocator.alloc(f32, conv_dim * K);
        defer allocator.free(conv_w);
        const a_in = try allocator.alloc(f32, rows * H_v);
        defer allocator.free(a_in);
        const b_in = try allocator.alloc(f32, rows * H_v);
        defer allocator.free(b_in);
        const a_log = try allocator.alloc(f32, H_v);
        defer allocator.free(a_log);
        const dt_bias = try allocator.alloc(f32, H_v);
        defer allocator.free(dt_bias);
        const z_in = try allocator.alloc(f32, rows * val_dim);
        defer allocator.free(z_in);
        const norm_w = try allocator.alloc(f32, d_v);
        defer allocator.free(norm_w);
        const dy = try allocator.alloc(f32, rows * val_dim);
        defer allocator.free(dy);

        fillDeterministic(qkv_raw, 0x6100, 0.25);
        fillDeterministic(conv_w, 0x6200, 0.25);
        fillDeterministic(a_in, 0x6300, 0.5);
        fillDeterministic(b_in, 0x6400, 0.5);
        fillDeterministic(a_log, 0x6500, 0.3);
        fillDeterministic(dt_bias, 0x6600, 0.3);
        fillDeterministic(z_in, 0x6700, 0.5);
        fillDeterministic(norm_w, 0x6800, 0.8);
        fillDeterministic(dy, 0x6900, 0.25);

        var qkv_raw_buf = try allocAndUpload(&device, qkv_raw);
        defer qkv_raw_buf.deinit();
        var conv_w_buf = try allocAndUpload(&device, conv_w);
        defer conv_w_buf.deinit();
        var a_buf = try allocAndUpload(&device, a_in);
        defer a_buf.deinit();
        var b_buf = try allocAndUpload(&device, b_in);
        defer b_buf.deinit();
        var alog_buf = try allocAndUpload(&device, a_log);
        defer alog_buf.deinit();
        var dt_buf = try allocAndUpload(&device, dt_bias);
        defer dt_buf.deinit();
        var z_buf = try allocAndUpload(&device, z_in);
        defer z_buf.deinit();
        var nw_buf = try allocAndUpload(&device, norm_w);
        defer nw_buf.deinit();
        var dy_buf = try allocAndUpload(&device, dy);
        defer dy_buf.deinit();

        var qkv_silu_buf = try device.allocShared(rows * conv_dim * @sizeOf(f32));
        defer qkv_silu_buf.deinit();
        var conv_pre_buf = try device.allocShared(rows * conv_dim * @sizeOf(f32));
        defer conv_pre_buf.deinit();
        var g_buf = try device.allocShared(rows * H_v * @sizeOf(f32));
        defer g_buf.deinit();
        var beta_buf = try device.allocShared(rows * H_v * @sizeOf(f32));
        defer beta_buf.deinit();
        var o_buf = try device.allocShared(rows * val_dim * @sizeOf(f32));
        defer o_buf.deinit();
        var y_buf = try device.allocShared(rows * val_dim * @sizeOf(f32));
        defer y_buf.deinit();
        var inv_rms_buf = try device.allocShared(rows * H_v * @sizeOf(f32));
        defer inv_rms_buf.deinit();

        const ckpt_elems = TrainKernelLib.gdnRecurrenceCkptElems(B, T, H_v, d_k, d_v, chunk_size);
        const state_scratch_elems = TrainKernelLib.gdnRecurrenceBwdStateScratchElems(B, H_v, d_k, d_v, chunk_size);
        const qk_scratch_elems = TrainKernelLib.gdnRecurrenceBwdQkScratchElems(B, T, H_v, d_k);
        var ckpt_buf = try device.allocShared(ckpt_elems * @sizeOf(f32));
        defer ckpt_buf.deinit();
        var state_scratch_buf = try device.allocShared(state_scratch_elems * @sizeOf(f32));
        defer state_scratch_buf.deinit();
        var dq_hat_buf = try device.allocShared(qk_scratch_elems * @sizeOf(f32));
        defer dq_hat_buf.deinit();
        var dk_hat_buf = try device.allocShared(qk_scratch_elems * @sizeOf(f32));
        defer dk_hat_buf.deinit();

        var do_buf = try device.allocShared(rows * val_dim * @sizeOf(f32));
        defer do_buf.deinit();
        var dz_buf = try device.allocShared(rows * val_dim * @sizeOf(f32));
        defer dz_buf.deinit();
        var dnw_buf = try device.allocShared(d_v * @sizeOf(f32));
        defer dnw_buf.deinit();
        var dqkv_silu_buf = try device.allocShared(rows * conv_dim * @sizeOf(f32));
        defer dqkv_silu_buf.deinit();
        var dg_buf = try device.allocShared(rows * H_v * @sizeOf(f32));
        defer dg_buf.deinit();
        var dbeta_buf = try device.allocShared(rows * H_v * @sizeOf(f32));
        defer dbeta_buf.deinit();
        var da_buf = try device.allocShared(rows * H_v * @sizeOf(f32));
        defer da_buf.deinit();
        var db_buf = try device.allocShared(rows * H_v * @sizeOf(f32));
        defer db_buf.deinit();
        var dalog_buf = try device.allocShared(H_v * @sizeOf(f32));
        defer dalog_buf.deinit();
        var ddt_buf = try device.allocShared(H_v * @sizeOf(f32));
        defer ddt_buf.deinit();
        var dqkv_raw_buf = try device.allocShared(rows * conv_dim * @sizeOf(f32));
        defer dqkv_raw_buf.deinit();
        var dconv_w_buf = try device.allocShared(conv_dim * K * @sizeOf(f32));
        defer dconv_w_buf.deinit();

        var cmd = try device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoder();
        // Forward
        try kernels.encodeGdnConv1dSiluFwd(&enc, BufferSlice.whole(&qkv_raw_buf), BufferSlice.whole(&conv_w_buf), BufferSlice.whole(&qkv_silu_buf), BufferSlice.whole(&conv_pre_buf), B, T, conv_dim, K);
        try kernels.encodeGdnGatePrepFwd(&enc, BufferSlice.whole(&a_buf), BufferSlice.whole(&b_buf), BufferSlice.whole(&alog_buf), BufferSlice.whole(&dt_buf), BufferSlice.whole(&g_buf), BufferSlice.whole(&beta_buf), rows, H_v);
        try kernels.encodeGdnRecurrenceFwd(&enc, BufferSlice.whole(&qkv_silu_buf), BufferSlice.whole(&g_buf), BufferSlice.whole(&beta_buf), BufferSlice.whole(&o_buf), BufferSlice.whole(&ckpt_buf), B, T, H_k, H_v, d_k, d_v, chunk_size, eps);
        try kernels.encodeGdnGatedRmsNormFwd(&enc, BufferSlice.whole(&o_buf), BufferSlice.whole(&z_buf), BufferSlice.whole(&nw_buf), BufferSlice.whole(&y_buf), BufferSlice.whole(&inv_rms_buf), rows * H_v, d_v, eps);
        // Backward
        try kernels.encodeGdnGatedRmsNormBwd(&enc, BufferSlice.whole(&o_buf), BufferSlice.whole(&z_buf), BufferSlice.whole(&nw_buf), BufferSlice.whole(&inv_rms_buf), BufferSlice.whole(&dy_buf), BufferSlice.whole(&do_buf), BufferSlice.whole(&dz_buf), BufferSlice.whole(&dnw_buf), rows * H_v, d_v, false, false);
        try kernels.encodeGdnRecurrenceBwd(&enc, BufferSlice.whole(&qkv_silu_buf), BufferSlice.whole(&g_buf), BufferSlice.whole(&beta_buf), BufferSlice.whole(&ckpt_buf), BufferSlice.whole(&do_buf), BufferSlice.whole(&state_scratch_buf), BufferSlice.whole(&dq_hat_buf), BufferSlice.whole(&dk_hat_buf), BufferSlice.whole(&dqkv_silu_buf), BufferSlice.whole(&dg_buf), BufferSlice.whole(&dbeta_buf), B, T, H_k, H_v, d_k, d_v, chunk_size, eps);
        try kernels.encodeGdnGatePrepBwd(&enc, BufferSlice.whole(&a_buf), BufferSlice.whole(&b_buf), BufferSlice.whole(&alog_buf), BufferSlice.whole(&dt_buf), BufferSlice.whole(&dg_buf), BufferSlice.whole(&dbeta_buf), BufferSlice.whole(&da_buf), BufferSlice.whole(&db_buf), BufferSlice.whole(&dalog_buf), BufferSlice.whole(&ddt_buf), rows, H_v, false, false);
        try kernels.encodeGdnConv1dSiluBwd(&enc, BufferSlice.whole(&qkv_raw_buf), BufferSlice.whole(&conv_pre_buf), BufferSlice.whole(&conv_w_buf), BufferSlice.whole(&dqkv_silu_buf), BufferSlice.whole(&dqkv_raw_buf), BufferSlice.whole(&dconv_w_buf), B, T, conv_dim, K, false, false);
        enc.end();
        _ = try TrainKernelLib.submitAndProfile(&cmd, null, "qwen38_27b_gdn_full_fwd_bwd");

        const out_y = try allocator.alloc(f32, rows * val_dim);
        defer allocator.free(out_y);
        const out_dqkv_raw = try allocator.alloc(f32, rows * conv_dim);
        defer allocator.free(out_dqkv_raw);
        const out_dconv_w = try allocator.alloc(f32, conv_dim * K);
        defer allocator.free(out_dconv_w);
        const out_dnw = try allocator.alloc(f32, d_v);
        defer allocator.free(out_dnw);
        const out_dalog = try allocator.alloc(f32, H_v);
        defer allocator.free(out_dalog);

        try y_buf.readSlice(f32, out_y);
        try dqkv_raw_buf.readSlice(f32, out_dqkv_raw);
        try dconv_w_buf.readSlice(f32, out_dconv_w);
        try dnw_buf.readSlice(f32, out_dnw);
        try dalog_buf.readSlice(f32, out_dalog);

        var y_norm: f64 = 0.0;
        for (out_y) |v| {
            try testing.expect(std.math.isFinite(v));
            y_norm += @abs(@as(f64, v));
        }
        try testing.expect(y_norm > 0.0);

        var grad_norm: f64 = 0.0;
        for (out_dqkv_raw) |v| {
            try testing.expect(std.math.isFinite(v));
            grad_norm += @abs(@as(f64, v));
        }
        for (out_dconv_w) |v| try testing.expect(std.math.isFinite(v));
        for (out_dnw) |v| try testing.expect(std.math.isFinite(v));
        for (out_dalog) |v| try testing.expect(std.math.isFinite(v));
        try testing.expect(grad_norm > 0.0);
    }

    // 6A2. Exact multi-segment (seg=0..3, col_sg=0..3) d_k=128, d_v=128 forward parity + FD backward check
    {
        const B: usize = 1;
        const T: usize = 10;
        const H_k: usize = 2;
        const H_v: usize = 4;
        const d_k: usize = 128;
        const d_v: usize = 128;
        const chunk_size: usize = 4;
        const key_dim = H_k * d_k;
        const val_dim = H_v * d_v;
        const conv_dim = 2 * key_dim + val_dim;
        const qkv_elems = B * T * conv_dim;
        const gb_elems = B * T * H_v;
        const o_elems = B * T * val_dim;
        const eps: f32 = 1e-6;

        const qkv_f32 = try allocator.alloc(f32, qkv_elems);
        defer allocator.free(qkv_f32);
        const g_f32 = try allocator.alloc(f32, gb_elems);
        defer allocator.free(g_f32);
        const beta_f32 = try allocator.alloc(f32, gb_elems);
        defer allocator.free(beta_f32);
        const do_f32 = try allocator.alloc(f32, o_elems);
        defer allocator.free(do_f32);

        fillDeterministic(qkv_f32, 0x6A00, 0.5);
        fillDeterministic(g_f32, 0x6B00, 0.4);
        for (g_f32) |*v| v.* = -@abs(v.*) - 0.05;
        fillDeterministic(beta_f32, 0x6C00, 0.35);
        for (beta_f32) |*v| v.* = 0.5 + v.*;
        fillDeterministic(do_f32, 0x6D00, 0.5);

        const gpu_o = try allocator.alloc(f32, o_elems);
        defer allocator.free(gpu_o);
        const gpu_dqkv = try allocator.alloc(f32, qkv_elems);
        defer allocator.free(gpu_dqkv);
        const gpu_dg = try allocator.alloc(f32, gb_elems);
        defer allocator.free(gpu_dg);
        const gpu_dbeta = try allocator.alloc(f32, gb_elems);
        defer allocator.free(gpu_dbeta);

        {
            var qkv_buf = try allocAndUpload(&device, qkv_f32);
            defer qkv_buf.deinit();
            var g_buf = try allocAndUpload(&device, g_f32);
            defer g_buf.deinit();
            var beta_buf = try allocAndUpload(&device, beta_f32);
            defer beta_buf.deinit();
            var do_buf = try allocAndUpload(&device, do_f32);
            defer do_buf.deinit();

            var o_buf = try device.allocShared(o_elems * @sizeOf(f32));
            defer o_buf.deinit();
            var ckpt_buf = try device.allocShared(TrainKernelLib.gdnRecurrenceCkptElems(B, T, H_v, d_k, d_v, chunk_size) * @sizeOf(f32));
            defer ckpt_buf.deinit();
            var state_scratch_buf = try device.allocShared(TrainKernelLib.gdnRecurrenceBwdStateScratchElems(B, H_v, d_k, d_v, chunk_size) * @sizeOf(f32));
            defer state_scratch_buf.deinit();
            var dq_hat_buf = try device.allocShared(TrainKernelLib.gdnRecurrenceBwdQkScratchElems(B, T, H_v, d_k) * @sizeOf(f32));
            defer dq_hat_buf.deinit();
            var dk_hat_buf = try device.allocShared(TrainKernelLib.gdnRecurrenceBwdQkScratchElems(B, T, H_v, d_k) * @sizeOf(f32));
            defer dk_hat_buf.deinit();
            var dqkv_buf = try device.allocShared(qkv_elems * @sizeOf(f32));
            defer dqkv_buf.deinit();
            var dg_buf = try device.allocShared(gb_elems * @sizeOf(f32));
            defer dg_buf.deinit();
            var dbeta_buf = try device.allocShared(gb_elems * @sizeOf(f32));
            defer dbeta_buf.deinit();

            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoder();
            try kernels.encodeGdnRecurrenceFwd(&enc, BufferSlice.whole(&qkv_buf), BufferSlice.whole(&g_buf), BufferSlice.whole(&beta_buf), BufferSlice.whole(&o_buf), BufferSlice.whole(&ckpt_buf), B, T, H_k, H_v, d_k, d_v, chunk_size, eps);
            try kernels.encodeGdnRecurrenceBwd(&enc, BufferSlice.whole(&qkv_buf), BufferSlice.whole(&g_buf), BufferSlice.whole(&beta_buf), BufferSlice.whole(&ckpt_buf), BufferSlice.whole(&do_buf), BufferSlice.whole(&state_scratch_buf), BufferSlice.whole(&dq_hat_buf), BufferSlice.whole(&dk_hat_buf), BufferSlice.whole(&dqkv_buf), BufferSlice.whole(&dg_buf), BufferSlice.whole(&dbeta_buf), B, T, H_k, H_v, d_k, d_v, chunk_size, eps);
            enc.end();
            _ = try TrainKernelLib.submitAndProfile(&cmd, null, "gdn_hd128_exact_parity");

            try o_buf.readSlice(f32, gpu_o);
            try dqkv_buf.readSlice(f32, gpu_dqkv);
            try dg_buf.readSlice(f32, gpu_dg);
            try dbeta_buf.readSlice(f32, gpu_dbeta);
        }

        const qkv_f64 = try toF64(allocator, qkv_f32);
        defer allocator.free(qkv_f64);
        const g_f64 = try toF64(allocator, g_f32);
        defer allocator.free(g_f64);
        const beta_f64 = try toF64(allocator, beta_f32);
        defer allocator.free(beta_f64);
        const ref_o = try allocator.alloc(f64, o_elems);
        defer allocator.free(ref_o);
        try cpuRecurrenceFwd(allocator, qkv_f64, g_f64, beta_f64, ref_o, B, T, H_k, H_v, d_k, d_v, eps);
        try testing.expect(maxAbsDiffF64(gpu_o, ref_o) <= 1e-5);

        // Spot-check central FD across ALL 4 row segments (0,31,32,63,64,95,96,127) and ALL 4 col groups!
        const eps_fd: f64 = 1e-4;
        const tmp_o = try allocator.alloc(f64, o_elems);
        defer allocator.free(tmp_o);
        const lanes = [_]usize{ 0, 31, 32, 63, 64, 95, 96, 127 };
        for (lanes) |lane_i| {
            // Check Q, K, and V at t = 5
            const q_idx = 5 * conv_dim + 1 * d_k + lane_i;
            const k_idx = 5 * conv_dim + key_dim + 1 * d_k + lane_i;
            const v_idx = 5 * conv_dim + 2 * key_dim + 3 * d_v + lane_i;
            for ([_]usize{ q_idx, k_idx, v_idx }) |idx| {
                const orig = qkv_f64[idx];
                qkv_f64[idx] = orig + eps_fd;
                try cpuRecurrenceFwd(allocator, qkv_f64, g_f64, beta_f64, tmp_o, B, T, H_k, H_v, d_k, d_v, eps);
                const lp = dotF64(tmp_o, do_f32);
                qkv_f64[idx] = orig - eps_fd;
                try cpuRecurrenceFwd(allocator, qkv_f64, g_f64, beta_f64, tmp_o, B, T, H_k, H_v, d_k, d_v, eps);
                const lm = dotF64(tmp_o, do_f32);
                qkv_f64[idx] = orig;
                try testing.expect(@abs(@as(f64, gpu_dqkv[idx]) - (lp - lm) / (2.0 * eps_fd)) < 1e-3);
            }
        }
        for ([_]usize{ 0, 3, 5, 9 }) |t_idx| {
            const gb_i = t_idx * H_v + 3;
            const og = g_f64[gb_i];
            g_f64[gb_i] = og + eps_fd;
            try cpuRecurrenceFwd(allocator, qkv_f64, g_f64, beta_f64, tmp_o, B, T, H_k, H_v, d_k, d_v, eps);
            const gp = dotF64(tmp_o, do_f32);
            g_f64[gb_i] = og - eps_fd;
            try cpuRecurrenceFwd(allocator, qkv_f64, g_f64, beta_f64, tmp_o, B, T, H_k, H_v, d_k, d_v, eps);
            const gm = dotF64(tmp_o, do_f32);
            g_f64[gb_i] = og;
            try testing.expect(@abs(@as(f64, gpu_dg[gb_i]) - (gp - gm) / (2.0 * eps_fd)) < 1e-3);

            const ob = beta_f64[gb_i];
            beta_f64[gb_i] = ob + eps_fd;
            try cpuRecurrenceFwd(allocator, qkv_f64, g_f64, beta_f64, tmp_o, B, T, H_k, H_v, d_k, d_v, eps);
            const bp = dotF64(tmp_o, do_f32);
            beta_f64[gb_i] = ob - eps_fd;
            try cpuRecurrenceFwd(allocator, qkv_f64, g_f64, beta_f64, tmp_o, B, T, H_k, H_v, d_k, d_v, eps);
            const bm = dotF64(tmp_o, do_f32);
            beta_f64[gb_i] = ob;
            try testing.expect(@abs(@as(f64, gpu_dbeta[gb_i]) - (bp - bm) / (2.0 * eps_fd)) < 1e-3);
        }
    }

    // 6B. head_dim = 256 Batched Causal GQA Attention Forward + Backward (24:4 Qwen3.8-27B GQA & FD check)
    {
        const B: usize = 1;
        const T: usize = 6;
        const n_heads: usize = 24;
        const n_kv_heads: usize = 4;
        const hd: usize = 256;
        const q_elems = B * T * n_heads * hd;
        const kv_elems = B * T * n_kv_heads * hd;
        const tri_len = T * (T + 1) / 2;
        const prob_elems = B * n_heads * tri_len;

        const q_f32 = try allocator.alloc(f32, q_elems);
        defer allocator.free(q_f32);
        const k_f32 = try allocator.alloc(f32, kv_elems);
        defer allocator.free(k_f32);
        const v_f32 = try allocator.alloc(f32, kv_elems);
        defer allocator.free(v_f32);
        const dctx_f32 = try allocator.alloc(f32, q_elems);
        defer allocator.free(dctx_f32);

        fillDeterministic(q_f32, 0x7100, 0.5);
        fillDeterministic(k_f32, 0x7200, 0.5);
        fillDeterministic(v_f32, 0x7300, 0.5);
        fillDeterministic(dctx_f32, 0x7400, 0.5);

        const q_f64 = try toF64(allocator, q_f32);
        defer allocator.free(q_f64);
        const k_f64 = try toF64(allocator, k_f32);
        defer allocator.free(k_f64);
        const v_f64 = try toF64(allocator, v_f32);
        defer allocator.free(v_f64);
        const ref_ctx = try allocator.alloc(f64, q_elems);
        defer allocator.free(ref_ctx);
        cpuCausalAttnFwd(q_f64, k_f64, v_f64, ref_ctx, B, T, n_heads, n_kv_heads, hd);

        var q_buf = try allocAndUpload(&device, q_f32);
        defer q_buf.deinit();
        var k_buf = try allocAndUpload(&device, k_f32);
        defer k_buf.deinit();
        var v_buf = try allocAndUpload(&device, v_f32);
        defer v_buf.deinit();
        var dctx_buf = try allocAndUpload(&device, dctx_f32);
        defer dctx_buf.deinit();

        var ctx_buf = try device.allocShared(q_elems * @sizeOf(f32));
        defer ctx_buf.deinit();
        var probs_buf = try device.allocShared(prob_elems * @sizeOf(f32));
        defer probs_buf.deinit();
        var dot_pd_buf = try device.allocShared(B * T * n_heads * @sizeOf(f32));
        defer dot_pd_buf.deinit();
        var dq_buf = try device.allocShared(q_elems * @sizeOf(f32));
        defer dq_buf.deinit();
        var dk_buf = try device.allocShared(kv_elems * @sizeOf(f32));
        defer dk_buf.deinit();
        var dv_buf = try device.allocShared(kv_elems * @sizeOf(f32));
        defer dv_buf.deinit();

        var cmd = try device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoder();
        try kernels.encodeBatchedCausalAttnFwd(&enc, BufferSlice.whole(&q_buf), BufferSlice.whole(&k_buf), BufferSlice.whole(&v_buf), BufferSlice.whole(&ctx_buf), BufferSlice.whole(&probs_buf), B, T, n_heads, n_kv_heads, hd);
        try kernels.encodeBatchedCausalAttnBwd(&enc, BufferSlice.whole(&q_buf), BufferSlice.whole(&k_buf), BufferSlice.whole(&v_buf), BufferSlice.whole(&probs_buf), BufferSlice.whole(&ctx_buf), BufferSlice.whole(&dctx_buf), BufferSlice.whole(&dot_pd_buf), BufferSlice.whole(&dq_buf), BufferSlice.whole(&dk_buf), BufferSlice.whole(&dv_buf), B, T, n_heads, n_kv_heads, hd);
        enc.end();
        _ = try TrainKernelLib.submitAndProfile(&cmd, null, "causal_attn_hd256_test");

        const gpu_ctx = try allocator.alloc(f32, q_elems);
        defer allocator.free(gpu_ctx);
        const gpu_dq = try allocator.alloc(f32, q_elems);
        defer allocator.free(gpu_dq);
        const gpu_dk = try allocator.alloc(f32, kv_elems);
        defer allocator.free(gpu_dk);
        const gpu_dv = try allocator.alloc(f32, kv_elems);
        defer allocator.free(gpu_dv);
        try ctx_buf.readSlice(f32, gpu_ctx);
        try dq_buf.readSlice(f32, gpu_dq);
        try dk_buf.readSlice(f32, gpu_dk);
        try dv_buf.readSlice(f32, gpu_dv);

        try testing.expect(maxAbsDiffF64(gpu_ctx, ref_ctx) <= 1e-5);

        // Spot-check FD across low, mid, and high (d=255) lanes of head_dim=256!
        const eps_fd: f64 = 1e-4;
        const tmp_ctx = try allocator.alloc(f64, q_elems);
        defer allocator.free(tmp_ctx);
        const check_dims = [_]usize{ 0, 31, 64, 127, 191, 255 };
        for (check_dims) |d| {
            const qi = (4 * n_heads + 19) * hd + d;
            const oq = q_f64[qi];
            q_f64[qi] = oq + eps_fd;
            cpuCausalAttnFwd(q_f64, k_f64, v_f64, tmp_ctx, B, T, n_heads, n_kv_heads, hd);
            const qp = dotF64(tmp_ctx, dctx_f32);
            q_f64[qi] = oq - eps_fd;
            cpuCausalAttnFwd(q_f64, k_f64, v_f64, tmp_ctx, B, T, n_heads, n_kv_heads, hd);
            const qm = dotF64(tmp_ctx, dctx_f32);
            q_f64[qi] = oq;
            try testing.expect(@abs(@as(f64, gpu_dq[qi]) - (qp - qm) / (2.0 * eps_fd)) < 1e-3);

            const ki = (2 * n_kv_heads + 3) * hd + d;
            const ok = k_f64[ki];
            k_f64[ki] = ok + eps_fd;
            cpuCausalAttnFwd(q_f64, k_f64, v_f64, tmp_ctx, B, T, n_heads, n_kv_heads, hd);
            const kp = dotF64(tmp_ctx, dctx_f32);
            k_f64[ki] = ok - eps_fd;
            cpuCausalAttnFwd(q_f64, k_f64, v_f64, tmp_ctx, B, T, n_heads, n_kv_heads, hd);
            const km = dotF64(tmp_ctx, dctx_f32);
            k_f64[ki] = ok;
            try testing.expect(@abs(@as(f64, gpu_dk[ki]) - (kp - km) / (2.0 * eps_fd)) < 1e-3);

            const ov = v_f64[ki];
            v_f64[ki] = ov + eps_fd;
            cpuCausalAttnFwd(q_f64, k_f64, v_f64, tmp_ctx, B, T, n_heads, n_kv_heads, hd);
            const vp = dotF64(tmp_ctx, dctx_f32);
            v_f64[ki] = ov - eps_fd;
            cpuCausalAttnFwd(q_f64, k_f64, v_f64, tmp_ctx, B, T, n_heads, n_kv_heads, hd);
            const vm = dotF64(tmp_ctx, dctx_f32);
            v_f64[ki] = ov;
            try testing.expect(@abs(@as(f64, gpu_dv[ki]) - (vp - vm) / (2.0 * eps_fd)) < 1e-3);
        }
    }

    // 6C. head_dim = 256 Batched SWA Prefix Attention Forward + Backward Parity
    {
        const B: usize = 1;
        const num_chunks: usize = 2;
        const prefix_len: usize = 2;
        const chunk_size: usize = 4;
        const num_tokens: usize = 8;
        const swa_window: usize = 3;
        const seq_rows = num_chunks * prefix_len + num_tokens;
        const n_heads: usize = 6;
        const n_kv_heads: usize = 2;
        const hd: usize = 256;
        const max_keys = prefix_len + swa_window + 1;
        const q_elems = B * seq_rows * n_heads * hd;
        const kv_elems = B * seq_rows * n_kv_heads * hd;

        const q_f32 = try allocator.alloc(f32, q_elems);
        defer allocator.free(q_f32);
        const k_f32 = try allocator.alloc(f32, kv_elems);
        defer allocator.free(k_f32);
        const v_f32 = try allocator.alloc(f32, kv_elems);
        defer allocator.free(v_f32);
        const dctx_f32 = try allocator.alloc(f32, q_elems);
        defer allocator.free(dctx_f32);

        fillDeterministic(q_f32, 0x8100, 0.5);
        fillDeterministic(k_f32, 0x8200, 0.5);
        fillDeterministic(v_f32, 0x8300, 0.5);
        fillDeterministic(dctx_f32, 0x8400, 0.5);

        const q_f64 = try toF64(allocator, q_f32);
        defer allocator.free(q_f64);
        const k_f64 = try toF64(allocator, k_f32);
        defer allocator.free(k_f64);
        const v_f64 = try toF64(allocator, v_f32);
        defer allocator.free(v_f64);
        const ref_ctx = try allocator.alloc(f64, q_elems);
        defer allocator.free(ref_ctx);
        cpuSwaAttnFwd(q_f64, k_f64, v_f64, ref_ctx, B, num_chunks, prefix_len, chunk_size, num_tokens, swa_window, n_heads, n_kv_heads, hd);

        var q_buf = try allocAndUpload(&device, q_f32);
        defer q_buf.deinit();
        var k_buf = try allocAndUpload(&device, k_f32);
        defer k_buf.deinit();
        var v_buf = try allocAndUpload(&device, v_f32);
        defer v_buf.deinit();
        var dctx_buf = try allocAndUpload(&device, dctx_f32);
        defer dctx_buf.deinit();

        var ctx_buf = try device.allocShared(q_elems * @sizeOf(f32));
        defer ctx_buf.deinit();
        var probs_buf = try device.allocShared(B * n_heads * seq_rows * max_keys * @sizeOf(f32));
        defer probs_buf.deinit();
        var dot_pd_buf = try device.allocShared(B * seq_rows * n_heads * @sizeOf(f32));
        defer dot_pd_buf.deinit();
        var dq_buf = try device.allocShared(q_elems * @sizeOf(f32));
        defer dq_buf.deinit();
        var dk_buf = try device.allocShared(kv_elems * @sizeOf(f32));
        defer dk_buf.deinit();
        var dv_buf = try device.allocShared(kv_elems * @sizeOf(f32));
        defer dv_buf.deinit();

        var cmd = try device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoder();
        try kernels.encodeBatchedSwaPrefixAttnFwd(&enc, BufferSlice.whole(&q_buf), BufferSlice.whole(&k_buf), BufferSlice.whole(&v_buf), BufferSlice.whole(&ctx_buf), BufferSlice.whole(&probs_buf), B, num_chunks, prefix_len, chunk_size, num_tokens, swa_window, n_heads, n_kv_heads, hd);
        try kernels.encodeBatchedSwaPrefixAttnBwd(&enc, BufferSlice.whole(&q_buf), BufferSlice.whole(&k_buf), BufferSlice.whole(&v_buf), BufferSlice.whole(&probs_buf), BufferSlice.whole(&ctx_buf), BufferSlice.whole(&dctx_buf), BufferSlice.whole(&dot_pd_buf), BufferSlice.whole(&dq_buf), BufferSlice.whole(&dk_buf), BufferSlice.whole(&dv_buf), B, num_chunks, prefix_len, chunk_size, num_tokens, swa_window, n_heads, n_kv_heads, hd);
        enc.end();
        _ = try TrainKernelLib.submitAndProfile(&cmd, null, "swa_attn_hd256_test");

        const gpu_ctx = try allocator.alloc(f32, q_elems);
        defer allocator.free(gpu_ctx);
        const gpu_dq = try allocator.alloc(f32, q_elems);
        defer allocator.free(gpu_dq);
        const gpu_dk = try allocator.alloc(f32, kv_elems);
        defer allocator.free(gpu_dk);
        const gpu_dv = try allocator.alloc(f32, kv_elems);
        defer allocator.free(gpu_dv);
        try ctx_buf.readSlice(f32, gpu_ctx);
        try dq_buf.readSlice(f32, gpu_dq);
        try dk_buf.readSlice(f32, gpu_dk);
        try dv_buf.readSlice(f32, gpu_dv);

        try testing.expect(maxAbsDiffF64(gpu_ctx, ref_ctx) <= 1e-5);

        const eps_fd: f64 = 1e-4;
        const tmp_ctx = try allocator.alloc(f64, q_elems);
        defer allocator.free(tmp_ctx);
        const check_dims = [_]usize{ 0, 63, 128, 255 };
        for (check_dims) |d| {
            const qi = (7 * n_heads + 4) * hd + d;
            const oq = q_f64[qi];
            q_f64[qi] = oq + eps_fd;
            cpuSwaAttnFwd(q_f64, k_f64, v_f64, tmp_ctx, B, num_chunks, prefix_len, chunk_size, num_tokens, swa_window, n_heads, n_kv_heads, hd);
            const qp = dotF64(tmp_ctx, dctx_f32);
            q_f64[qi] = oq - eps_fd;
            cpuSwaAttnFwd(q_f64, k_f64, v_f64, tmp_ctx, B, num_chunks, prefix_len, chunk_size, num_tokens, swa_window, n_heads, n_kv_heads, hd);
            const qm = dotF64(tmp_ctx, dctx_f32);
            q_f64[qi] = oq;
            try testing.expect(@abs(@as(f64, gpu_dq[qi]) - (qp - qm) / (2.0 * eps_fd)) < 1e-3);

            // Check both a prefix key (row=1) and a token key (row=6)
            for ([_]usize{ 1, 6 }) |kr| {
                const ki = (kr * n_kv_heads + 1) * hd + d;
                const ok = k_f64[ki];
                k_f64[ki] = ok + eps_fd;
                cpuSwaAttnFwd(q_f64, k_f64, v_f64, tmp_ctx, B, num_chunks, prefix_len, chunk_size, num_tokens, swa_window, n_heads, n_kv_heads, hd);
                const kp = dotF64(tmp_ctx, dctx_f32);
                k_f64[ki] = ok - eps_fd;
                cpuSwaAttnFwd(q_f64, k_f64, v_f64, tmp_ctx, B, num_chunks, prefix_len, chunk_size, num_tokens, swa_window, n_heads, n_kv_heads, hd);
                const km = dotF64(tmp_ctx, dctx_f32);
                k_f64[ki] = ok;
                try testing.expect(@abs(@as(f64, gpu_dk[ki]) - (kp - km) / (2.0 * eps_fd)) < 1e-3);

                const ov = v_f64[ki];
                v_f64[ki] = ov + eps_fd;
                cpuSwaAttnFwd(q_f64, k_f64, v_f64, tmp_ctx, B, num_chunks, prefix_len, chunk_size, num_tokens, swa_window, n_heads, n_kv_heads, hd);
                const vp = dotF64(tmp_ctx, dctx_f32);
                v_f64[ki] = ov - eps_fd;
                cpuSwaAttnFwd(q_f64, k_f64, v_f64, tmp_ctx, B, num_chunks, prefix_len, chunk_size, num_tokens, swa_window, n_heads, n_kv_heads, hd);
                const vm = dotF64(tmp_ctx, dctx_f32);
                v_f64[ki] = ov;
                try testing.expect(@abs(@as(f64, gpu_dv[ki]) - (vp - vm) / (2.0 * eps_fd)) < 1e-3);
            }
        }
    }

    try testing.expectEqual(@as(usize, 0), device.accounting.live_buffer_count);
}
