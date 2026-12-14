const std = @import("std");
const Io = std.Io;
const testing = std.testing;
const refract = @import("refract");

const core = refract.core;
const metal = refract.metal;
const qwen38 = refract.qwen38;
const qwen4 = refract.qwen4;
const cli = refract.cli;

fn quantizeAffineU8G64(
    allocator: std.mem.Allocator,
    src_f32: []const f32,
    rows: usize,
    cols: usize,
) !struct { w: []u8, s: []u16, b: []u16, deq: []f32 } {
    const G = qwen4.config.AFFINE_GROUP_SIZE;
    const groups = cols / G;
    const w = try allocator.alloc(u8, rows * cols);
    errdefer allocator.free(w);
    const s = try allocator.alloc(u16, rows * groups);
    errdefer allocator.free(s);
    const b = try allocator.alloc(u16, rows * groups);
    errdefer allocator.free(b);
    const deq = try allocator.alloc(f32, rows * cols);
    errdefer allocator.free(deq);

    for (0..rows) |r| {
        for (0..groups) |g| {
            const base = r * cols + g * G;
            var min_v: f32 = src_f32[base];
            var max_v: f32 = src_f32[base];
            for (1..G) |j| {
                const v = src_f32[base + j];
                if (v < min_v) min_v = v;
                if (v > max_v) max_v = v;
            }
            const span = max_v - min_v;
            const scale_f32: f32 = if (span > 1e-12) span / 255.0 else 0.0;
            const sb16 = qwen4.config.f32ToBf16(scale_f32);
            const bb16 = qwen4.config.f32ToBf16(min_v);
            s[r * groups + g] = sb16;
            b[r * groups + g] = bb16;
            const sr = qwen4.config.bf16ToF32(sb16);
            const br = qwen4.config.bf16ToF32(bb16);
            const inv_s: f32 = if (sr > 0.0) 1.0 / sr else 0.0;
            for (0..G) |j| {
                const qf = std.math.clamp((src_f32[base + j] - br) * inv_s, 0.0, 255.0);
                const qi: u8 = @intFromFloat(@round(qf));
                w[base + j] = qi;
                deq[base + j] = @as(f32, @floatFromInt(qi)) * sr + br;
            }
        }
    }
    return .{ .w = w, .s = s, .b = b, .deq = deq };
}

fn evalOutputMse(
    x: []const f32,
    w_ref: []const f32,
    w_cmp: []const f32,
    n_samples: usize,
    rows: usize,
    cols: usize,
) f64 {
    var mse: f64 = 0.0;
    for (0..n_samples) |s| {
        const xr = x[s * cols ..][0..cols];
        for (0..rows) |r| {
            const off = r * cols;
            var y_ref: f64 = 0.0;
            var y_cmp: f64 = 0.0;
            for (0..cols) |c| {
                const xv: f64 = xr[c];
                y_ref += xv * @as(f64, w_ref[off + c]);
                y_cmp += xv * @as(f64, w_cmp[off + c]);
            }
            const diff = y_cmp - y_ref;
            mse += diff * diff;
        }
    }
    return mse / @as(f64, @floatFromInt(n_samples * rows));
}

test "GPTQ-HINT8-1: multithreaded SIMD HINT8-PC GPTQ beats RTN (FP32 and Affine-U8-G64 sources) and matches split layout bit-for-bit" {
    const allocator = testing.allocator;
    const rows: usize = 128;
    const cols: usize = 1024;
    const n_calib: usize = 192;
    const B = core.quant.HINT8_BLOCK_SIZE;
    const num_blocks = cols / B;

    var prng = std.Random.DefaultPrng.init(0x4750_5451);
    const rng = prng.random();

    // Correlated low-rank activation manifold (rank-16 + small noise)
    const rank: usize = 16;
    const basis = try allocator.alloc(f32, rank * cols);
    defer allocator.free(basis);
    for (basis) |*v| v.* = rng.float(f32) * 2.0 - 1.0;

    const x_calib = try allocator.alloc(f32, n_calib * cols);
    defer allocator.free(x_calib);
    for (0..n_calib) |s| {
        var z: [rank]f32 = undefined;
        for (&z) |*zv| zv.* = (rng.float(f32) * 2.0 - 1.0) * 3.0;
        for (0..cols) |c| {
            var acc: f32 = (rng.float(f32) * 2.0 - 1.0) * 0.04;
            for (0..rank) |l| acc += z[l] * basis[l * cols + c];
            x_calib[s * cols + c] = acc;
        }
    }

    // Weight matrix with realistic block-scale variation across columns (amplifies per-row scale error)
    const weights = try allocator.alloc(f32, rows * cols);
    defer allocator.free(weights);
    for (0..rows) |r| {
        for (0..cols) |c| {
            const blk_amp: f32 = if ((c / 64) == (r % 16)) 2.5 else 0.35;
            weights[r * cols + c] = (rng.float(f32) * 2.0 - 1.0) * blk_amp;
        }
    }

    // 1. Accumulate rotated block Hessians & build reusable plan
    const hessians = try allocator.alloc(f64, num_blocks * B * B);
    defer allocator.free(hessians);
    try core.quant.accumulateRotatedHessiansCpu(allocator, x_calib, n_calib, cols, core.quant.HINT8_DEFAULT_SEED, hessians);

    var plan = try core.quant.Hint8GptqPlan.init(allocator, hessians, cols, 0.01);
    defer plan.deinit(allocator);
    for (plan.use_gptq) |ok| try testing.expect(ok);

    // 2. Compare RTN vs GPTQ (packed & split)
    const packed_rtn = try core.quant.packHint8PcCpu(allocator, weights, rows, cols, core.quant.HINT8_DEFAULT_SEED);
    defer allocator.free(packed_rtn);
    const packed_gptq = try core.quant.packHint8PcGptqCpu(allocator, weights, hessians, rows, cols, core.quant.HINT8_DEFAULT_SEED, 0.01);
    defer allocator.free(packed_gptq);

    const split_i8 = try allocator.alloc(i8, rows * cols);
    defer allocator.free(split_i8);
    const split_sc = try allocator.alloc(f32, rows);
    defer allocator.free(split_sc);
    try core.quant.packHint8PcGptqWithPlanSplitCpu(allocator, &plan, weights, rows, cols, core.quant.HINT8_DEFAULT_SEED, split_i8, split_sc);

    // Split output must be 100% bit-identical to packed output
    try testing.expectEqualSlices(u8, packed_gptq[0 .. rows * cols], std.mem.sliceAsBytes(split_i8));
    try testing.expectEqualSlices(u8, packed_gptq[rows * cols ..], std.mem.sliceAsBytes(split_sc));

    const w_rtn = try core.quant.dequantHint8PcCpu(allocator, packed_rtn, rows, cols, core.quant.HINT8_DEFAULT_SEED);
    defer allocator.free(w_rtn);
    const w_gptq = try core.quant.dequantHint8PcSplitCpu(allocator, split_i8, split_sc, rows, cols, core.quant.HINT8_DEFAULT_SEED);
    defer allocator.free(w_gptq);

    const mse_rtn = evalOutputMse(x_calib, weights, w_rtn, n_calib, rows, cols);
    const mse_gptq = evalOutputMse(x_calib, weights, w_gptq, n_calib, rows, cols);
    try testing.expect(mse_rtn > 0.0 and std.math.isFinite(mse_gptq));
    try testing.expect(mse_gptq < 0.5 * mse_rtn);

    // 3. Affine-U8-G64 -> HINT8-PC requantization: GPTQ must still strictly beat RTN!
    const a8 = try quantizeAffineU8G64(allocator, weights, rows, cols);
    defer allocator.free(a8.w);
    defer allocator.free(a8.s);
    defer allocator.free(a8.b);
    defer allocator.free(a8.deq);

    const a8_rtn_packed = try core.quant.packHint8PcCpu(allocator, a8.deq, rows, cols, core.quant.HINT8_DEFAULT_SEED);
    defer allocator.free(a8_rtn_packed);
    const a8_gptq_packed = try core.quant.packHint8PcGptqWithPlanCpu(allocator, &plan, a8.deq, rows, cols, core.quant.HINT8_DEFAULT_SEED);
    defer allocator.free(a8_gptq_packed);

    const a8_w_rtn = try core.quant.dequantHint8PcCpu(allocator, a8_rtn_packed, rows, cols, core.quant.HINT8_DEFAULT_SEED);
    defer allocator.free(a8_w_rtn);
    const a8_w_gptq = try core.quant.dequantHint8PcCpu(allocator, a8_gptq_packed, rows, cols, core.quant.HINT8_DEFAULT_SEED);
    defer allocator.free(a8_w_gptq);

    const a8_mse_rtn = evalOutputMse(x_calib, a8.deq, a8_w_rtn, n_calib, rows, cols);
    const a8_mse_gptq = evalOutputMse(x_calib, a8.deq, a8_w_gptq, n_calib, rows, cols);
    try testing.expect(a8_mse_gptq < 0.5 * a8_mse_rtn);

    // 4. Selected-row Hessian + blending helper
    var sel_rows: [32]u32 = undefined;
    for (0..32) |i| sel_rows[i] = @intCast(i * 3);
    const h_sel = try allocator.alloc(f64, num_blocks * B * B);
    defer allocator.free(h_sel);
    try core.quant.accumulateRotatedHessiansSelectedCpu(allocator, x_calib, &sel_rows, cols, core.quant.HINT8_DEFAULT_SEED, h_sel);
    core.quant.blendHessiansInPlace(h_sel, hessians, 0.15);
    var sel_plan = try core.quant.Hint8GptqPlan.init(allocator, h_sel, cols, 0.01);
    defer sel_plan.deinit(allocator);
    for (sel_plan.use_gptq) |ok| try testing.expect(ok);

    // 5. Singular/zero Hessian falls back bit-identically to RTN
    const zero_h = try allocator.alloc(f64, num_blocks * B * B);
    defer allocator.free(zero_h);
    @memset(zero_h, 0.0);
    const packed_zero = try core.quant.packHint8PcGptqCpu(allocator, weights, zero_h, rows, cols, core.quant.HINT8_DEFAULT_SEED, 0.01);
    defer allocator.free(packed_zero);
    try testing.expectEqualSlices(u8, packed_rtn, packed_zero);

    std.debug.print(
        "\n[GPTQ-HINT8-1] HINT8-PC GPTQ vs RTN (N={d}, K={d}): fp32_ratio={d:.3}x (-{d:.1}% MSE) | a8g64_requant_ratio={d:.3}x (-{d:.1}% MSE)\n",
        .{
            rows,
            cols,
            mse_gptq / mse_rtn,
            (1.0 - mse_gptq / mse_rtn) * 100.0,
            a8_mse_gptq / a8_mse_rtn,
            (1.0 - a8_mse_gptq / a8_mse_rtn) * 100.0,
        },
    );
}

test "GPTQ-HINT8-2: converter CLI flags (--gptq, --gptq-scope, --calib-tokens, --calib-file, --gptq-damp) and corpus JSON extraction" {
    const allocator = testing.allocator;
    const io = testing.io;

    // 1. convert-qwen4 default & explicit flags
    {
        const def_args = [_][]const u8{
            "convert-qwen4",
            "--source",
            "src_q4",
            "--output",
            "out_q4.rfrt",
            "--gptq",
        };
        const def_cmd = try cli.parseArgs(&def_args);
        switch (def_cmd) {
            .convert_qwen4 => |o| {
                try testing.expect(o.use_gptq);
                try testing.expectEqual(qwen4.convert.GptqScope.trunk, o.gptq_scope);
                try testing.expectEqual(@as(usize, 512), o.calib_tokens);
            },
            else => return error.TestUnexpectedResult,
        }

        const args = [_][]const u8{
            "convert-qwen4",
            "--source",
            "src_q4",
            "--output",
            "out_q4.rfrt",
            "--gptq",
            "--gptq-scope",
            "all",
            "--calib-tokens",
            "128",
            "--calib-file",
            "calib.json",
            "--gptq-damp",
            "0.025",
        };
        const cmd = try cli.parseArgs(&args);
        switch (cmd) {
            .convert_qwen4 => |o| {
                try testing.expect(o.use_gptq);
                try testing.expectEqual(qwen4.convert.GptqScope.all, o.gptq_scope);
                try testing.expectEqual(@as(usize, 128), o.calib_tokens);
                try testing.expectEqualStrings("calib.json", o.calib_file.?);
                try testing.expectApproxEqAbs(@as(f64, 0.025), o.gptq_damp_ratio, 1e-9);
            },
            else => return error.TestUnexpectedResult,
        }
    }

    // 2. convert-qwen38 valid flags
    {
        const args = [_][]const u8{
            "convert-qwen38",
            "--teacher-dir",
            "src_q38",
            "--out",
            "out_q38.rfrt",
            "--gptq",
            "--calib-file",
            "wiki.json",
            "--gptq-damp",
            "0.02",
        };
        const cmd = try cli.parseArgs(&args);
        switch (cmd) {
            .convert_qwen38 => |o| {
                try testing.expect(o.use_gptq);
                try testing.expectEqualStrings("wiki.json", o.calib_file.?);
                try testing.expectApproxEqAbs(@as(f64, 0.02), o.gptq_damp_ratio, 1e-9);
            },
            else => return error.TestUnexpectedResult,
        }
    }

    // 3. eval-ppl valid & negative CLI flag checks
    {
        const args = [_][]const u8{
            "eval-ppl",
            "--model",
            "m.rfrt",
            "--tokenizer",
            "tok.json",
            "--text-file",
            "val.json",
            "--max-tokens",
            "256",
            "--kv-quant",
            "f32",
        };
        const cmd = try cli.parseArgs(&args);
        switch (cmd) {
            .eval_ppl => |o| {
                try testing.expectEqualStrings("m.rfrt", o.model_path);
                try testing.expectEqualStrings("tok.json", o.tokenizer_path);
                try testing.expectEqualStrings("val.json", o.text_file);
                try testing.expectEqual(@as(usize, 256), o.max_tokens);
                try testing.expectEqual(metal.KvPrecision.f32, o.kv_quant);
            },
            else => return error.TestUnexpectedResult,
        }

        const bad_max = [_][]const u8{ "eval-ppl", "--model", "m", "--tokenizer", "t", "--text-file", "x", "--max-tokens", "1" };
        try testing.expectError(error.InvalidArgument, cli.parseArgs(&bad_max));
    }

    // 4. Negative flag checks
    {
        const bad_scope = [_][]const u8{ "convert-qwen4", "--source", "a", "--output", "b", "--gptq-scope", "bogus" };
        try testing.expectError(error.InvalidArgument, cli.parseArgs(&bad_scope));

        const bad_damp = [_][]const u8{ "convert-qwen4", "--source", "a", "--output", "b", "--gptq-damp", "0" };
        try testing.expectError(error.InvalidArgument, cli.parseArgs(&bad_damp));

        const bad_toks = [_][]const u8{ "convert-qwen4", "--source", "a", "--output", "b", "--calib-tokens", "0" };
        try testing.expectError(error.InvalidArgument, cli.parseArgs(&bad_toks));
    }

    // 4. HuggingFace dataset-server JSON extraction via `readCalibrationCorpusText`
    const tmp_path = "zig-out/test_gptq_calib_corpus.json";
    Io.Dir.cwd().createDirPath(io, "zig-out") catch {};
    defer Io.Dir.cwd().deleteFile(io, tmp_path) catch {};
    {
        var f = try Io.Dir.cwd().createFile(io, tmp_path, .{ .truncate = true });
        defer f.close(io);
        try f.writeStreamingAll(io,
            \\{"rows":[{"row":{"text":"Hello Refract GPTQ"}},{"row":{"text":""}},{"row":{"text":"Pure 8-bit HINT8-PC."}}]}
        );
    }
    const extracted = try qwen38.convert.readCalibrationCorpusText(allocator, io, tmp_path);
    defer allocator.free(extracted);
    try testing.expectEqualStrings("Hello Refract GPTQ\nPure 8-bit HINT8-PC.\n", extracted);
}

const SyntheticTensorSpec = struct {
    name: []const u8,
    dtype: []const u8,
    shape: []const usize,
    bytes: []u8,
};

fn writeSyntheticSafetensorsDir(
    allocator: std.mem.Allocator,
    io: Io,
    dir_path: []const u8,
    config_json: []const u8,
    tensors: []const SyntheticTensorSpec,
) !void {
    try Io.Dir.cwd().createDirPath(io, dir_path);
    var dir = try Io.Dir.cwd().openDir(io, dir_path, .{});
    defer dir.close(io);

    {
        var cf = try dir.createFile(io, "config.json", .{ .truncate = true });
        defer cf.close(io);
        try cf.writeStreamingAll(io, config_json);
    }

    // Build safetensors header JSON & index JSON
    var hdr: std.ArrayList(u8) = .empty;
    defer hdr.deinit(allocator);
    var idx_json: std.ArrayList(u8) = .empty;
    defer idx_json.deinit(allocator);

    try hdr.append(allocator, '{');
    try idx_json.appendSlice(allocator, "{\"metadata\":{},\"weight_map\":{");

    var offset: u64 = 0;
    for (tensors, 0..) |t, ti| {
        if (ti > 0) {
            try hdr.append(allocator, ',');
            try idx_json.append(allocator, ',');
        }
        const end = offset + t.bytes.len;
        const idx_entry = try std.fmt.allocPrint(allocator, "\"{s}\":\"model-00001-of-00001.safetensors\"", .{t.name});
        defer allocator.free(idx_entry);
        try idx_json.appendSlice(allocator, idx_entry);

        const prefix = try std.fmt.allocPrint(allocator, "\"{s}\":{{\"dtype\":\"{s}\",\"shape\":[", .{ t.name, t.dtype });
        defer allocator.free(prefix);
        try hdr.appendSlice(allocator, prefix);
        for (t.shape, 0..) |dim, di| {
            if (di > 0) try hdr.append(allocator, ',');
            const ds = try std.fmt.allocPrint(allocator, "{d}", .{dim});
            defer allocator.free(ds);
            try hdr.appendSlice(allocator, ds);
        }
        const suffix = try std.fmt.allocPrint(allocator, "],\"data_offsets\":[{d},{d}]}}", .{ offset, end });
        defer allocator.free(suffix);
        try hdr.appendSlice(allocator, suffix);
        offset = end;
    }
    try hdr.append(allocator, '}');
    try idx_json.appendSlice(allocator, "}}");

    {
        var ixf = try dir.createFile(io, "model.safetensors.index.json", .{ .truncate = true });
        defer ixf.close(io);
        try ixf.writeStreamingAll(io, idx_json.items);
    }

    {
        var sf = try dir.createFile(io, "model-00001-of-00001.safetensors", .{ .truncate = true });
        defer sf.close(io);
        var len_buf: [8]u8 = undefined;
        std.mem.writeInt(u64, &len_buf, @intCast(hdr.items.len), .little);
        try sf.writeStreamingAll(io, &len_buf);
        try sf.writeStreamingAll(io, hdr.items);
        for (tensors) |t| {
            try sf.writeStreamingAll(io, t.bytes);
        }
    }
}

fn readQ4Hint8TensorDequant(
    allocator: std.mem.Allocator,
    rfrt: *qwen4.Q4RfrtFile,
    prefix: []const u8,
    rows: usize,
    cols: usize,
) ![]f32 {
    var wb: [128]u8 = undefined;
    var sb: [128]u8 = undefined;
    const w_ent = rfrt.find(std.fmt.bufPrint(&wb, "{s}.weight", .{prefix}) catch unreachable) orelse return error.MissingTensor;
    const s_ent = rfrt.find(std.fmt.bufPrint(&sb, "{s}.scales", .{prefix}) catch unreachable) orelse return error.MissingTensor;

    const w_raw = try allocator.alloc(u8, @intCast(w_ent.byte_len));
    defer allocator.free(w_raw);
    try rfrt.readEntryInto(w_ent, w_raw);
    const s_raw = try allocator.alloc(u8, @intCast(s_ent.byte_len));
    defer allocator.free(s_raw);
    try rfrt.readEntryInto(s_ent, s_raw);

    const w_i8: []const i8 = @ptrCast(w_raw);
    const s_f32: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, s_raw));
    return core.quant.dequantHint8PcSplitCpu(allocator, w_i8, s_f32, rows, cols, qwen4.config.HINT8_SEED);
}

test "GPTQ-HINT8-3: streaming convert-qwen4 --gptq reduces MSE vs RTN, preserves RFRT v1 layout, and executes cleanly on Metal with 0 leaks" {
    const allocator = testing.allocator;
    const io = testing.io;

    var device = try metal.Device.initDefault();
    defer device.deinit();
    const live_before = device.accounting.live_buffer_count;

    // Minimal valid 2-layer Qwen4-MoE (L0=GDN, L1=QSA, D=256, hc=2, lr=256, E=4, top_k=2, V=512)
    const vocab: usize = 512;
    const d: usize = 256;
    const hc: usize = 2;
    const hc_dim: usize = hc * d; // 512
    const lr: usize = 256;
    const n_exp: usize = 4;
    const moe_ff: usize = 256;
    const sh_ff: usize = 256;
    const gdn_nk: usize = 2;
    const gdn_nv: usize = 4;
    const gdn_dk: usize = 64;
    const gdn_dv: usize = 64;
    const gdn_ck: usize = 4;
    const gdn_conv_dim: usize = 2 * (gdn_nk * gdn_dk) + (gdn_nv * gdn_dv); // 512
    const gdn_val_dim: usize = gdn_nv * gdn_dv; // 256
    const n_h: usize = 4;
    const n_kv: usize = 2;
    const hd: usize = 64;
    const q_dim: usize = n_h * hd; // 256
    const q_proj_out: usize = 2 * q_dim; // 512
    const kv_dim: usize = n_kv * hd; // 128
    const idx_nh: usize = 2;
    const idx_hd: usize = 64;
    const idx_out: usize = (idx_nh + 1) * idx_hd; // 192

    const cfg_json =
        \\{
        \\  "model_type": "qwen4_moe",
        \\  "tie_word_embeddings": false,
        \\  "quantization": { "bits": 8, "group_size": 64, "mode": "affine" },
        \\  "text_config": {
        \\    "model_type": "qwen4_moe_text",
        \\    "vocab_size": 512,
        \\    "hidden_size": 256,
        \\    "num_hidden_layers": 2,
        \\    "num_attention_heads": 4,
        \\    "num_key_value_heads": 2,
        \\    "head_dim": 64,
        \\    "linear_num_key_heads": 2,
        \\    "linear_num_value_heads": 4,
        \\    "linear_key_head_dim": 64,
        \\    "linear_value_head_dim": 64,
        \\    "linear_conv_kernel_dim": 4,
        \\    "layer_types": ["linear_attention", "full_attention"],
        \\    "output_gate_type": "sigmoid",
        \\    "hc_count": 2,
        \\    "hc_lowrank": 256,
        \\    "num_experts": 4,
        \\    "num_experts_per_tok": 2,
        \\    "moe_intermediate_size": 256,
        \\    "shared_expert_intermediate_size": 256,
        \\    "indexer_n_heads": 2,
        \\    "indexer_kv_heads": 1,
        \\    "indexer_head_dim": 64,
        \\    "indexer_compress_ratio": 4,
        \\    "indexer_budget": 128,
        \\    "bos_token_id": 1,
        \\    "eos_token_id": 2,
        \\    "rms_norm_eps": 1e-6,
        \\    "partial_rotary_factor": 0.25,
        \\    "rope_theta": 1000000.0
        \\  }
        \\}
    ;

    var prng = std.Random.DefaultPrng.init(0x5134_6770);
    const rng = prng.random();

    var specs: std.ArrayList(SyntheticTensorSpec) = .empty;
    var owned_names: std.ArrayList([]u8) = .empty;
    var owned_shapes: std.ArrayList([]usize) = .empty;
    defer {
        for (specs.items) |sp| allocator.free(sp.bytes);
        specs.deinit(allocator);
        for (owned_names.items) |n| allocator.free(n);
        owned_names.deinit(allocator);
        for (owned_shapes.items) |sh| allocator.free(sh);
        owned_shapes.deinit(allocator);
    }

    const Builder = struct {
        alloc: std.mem.Allocator,
        rng: std.Random,
        specs: *std.ArrayList(SyntheticTensorSpec),
        names: *std.ArrayList([]u8),
        shapes: *std.ArrayList([]usize),

        fn addBf16Const(self: *@This(), name: []const u8, shape: []const usize, val: f32) !void {
            var numel: usize = 1;
            for (shape) |x| numel *= x;
            const raw = try self.alloc.alloc(u8, numel * 2);
            errdefer self.alloc.free(raw);
            const b = qwen4.config.f32ToBf16(val);
            for (0..numel) |i| std.mem.writeInt(u16, raw[i * 2 ..][0..2], b, .little);
            const ncopy = try self.alloc.dupe(u8, name);
            errdefer self.alloc.free(ncopy);
            const shcopy = try self.alloc.dupe(usize, shape);
            errdefer self.alloc.free(shcopy);
            try self.names.append(self.alloc, ncopy);
            try self.shapes.append(self.alloc, shcopy);
            try self.specs.append(self.alloc, .{ .name = ncopy, .dtype = "BF16", .shape = shcopy, .bytes = raw });
        }

        fn addBf16Rand(self: *@This(), name: []const u8, shape: []const usize, scale: f32) ![]f32 {
            var numel: usize = 1;
            for (shape) |x| numel *= x;
            const f32s = try self.alloc.alloc(f32, numel);
            errdefer self.alloc.free(f32s);
            const raw = try self.alloc.alloc(u8, numel * 2);
            errdefer self.alloc.free(raw);
            const cols = shape[shape.len - 1];
            for (0..numel) |i| {
                const col = i % cols;
                const row = i / cols;
                // Mild group amplitude variation to reflect real outlier structure
                const amp: f32 = if ((col / 64) == (row % 4)) scale * 4.0 else scale;
                const v = (self.rng.float(f32) * 2.0 - 1.0) * amp;
                const b = qwen4.config.f32ToBf16(v);
                std.mem.writeInt(u16, raw[i * 2 ..][0..2], b, .little);
                f32s[i] = qwen4.config.bf16ToF32(b);
            }
            const ncopy = try self.alloc.dupe(u8, name);
            errdefer self.alloc.free(ncopy);
            const shcopy = try self.alloc.dupe(usize, shape);
            errdefer self.alloc.free(shcopy);
            try self.names.append(self.alloc, ncopy);
            try self.shapes.append(self.alloc, shcopy);
            try self.specs.append(self.alloc, .{ .name = ncopy, .dtype = "BF16", .shape = shcopy, .bytes = raw });
            return f32s;
        }

        fn addA8G64(self: *@This(), prefix: []const u8, src_f32: []const f32, rows: usize, cols: usize) ![]f32 {
            const G = qwen4.config.AFFINE_GROUP_SIZE;
            const groups = cols / G;
            const a8 = try quantizeAffineU8G64(self.alloc, src_f32, rows, cols);
            errdefer self.alloc.free(a8.deq);

            const s_bytes = try self.alloc.dupe(u8, std.mem.sliceAsBytes(a8.s));
            self.alloc.free(a8.s);
            errdefer self.alloc.free(s_bytes);
            const b_bytes = try self.alloc.dupe(u8, std.mem.sliceAsBytes(a8.b));
            self.alloc.free(a8.b);
            errdefer self.alloc.free(b_bytes);

            const wn = try std.fmt.allocPrint(self.alloc, "{s}.weight", .{prefix});
            try self.names.append(self.alloc, wn);
            const wsh = try self.alloc.dupe(usize, &.{ rows, cols });
            try self.shapes.append(self.alloc, wsh);
            try self.specs.append(self.alloc, .{ .name = wn, .dtype = "U8", .shape = wsh, .bytes = a8.w });

            const sn = try std.fmt.allocPrint(self.alloc, "{s}.scales", .{prefix});
            try self.names.append(self.alloc, sn);
            const ssh = try self.alloc.dupe(usize, &.{ rows, groups });
            try self.shapes.append(self.alloc, ssh);
            try self.specs.append(self.alloc, .{ .name = sn, .dtype = "BF16", .shape = ssh, .bytes = s_bytes });

            const bn = try std.fmt.allocPrint(self.alloc, "{s}.biases", .{prefix});
            try self.names.append(self.alloc, bn);
            const bsh = try self.alloc.dupe(usize, &.{ rows, groups });
            try self.shapes.append(self.alloc, bsh);
            try self.specs.append(self.alloc, .{ .name = bn, .dtype = "BF16", .shape = bsh, .bytes = b_bytes });

            return a8.deq;
        }
    };

    var b = Builder{
        .alloc = allocator,
        .rng = rng,
        .specs = &specs,
        .names = &owned_names,
        .shapes = &owned_shapes,
    };

    // Correlated low-rank token embeddings (rank-8) so calibration Hessians are strongly structured!
    const emb_basis = try allocator.alloc(f32, 8 * d);
    defer allocator.free(emb_basis);
    for (emb_basis) |*v| v.* = (rng.float(f32) * 2.0 - 1.0) * 0.6;
    const emb_f32 = try allocator.alloc(f32, vocab * d);
    defer allocator.free(emb_f32);
    for (0..vocab) |ti| {
        var z: [8]f32 = undefined;
        for (&z) |*zv| zv.* = rng.float(f32) * 2.0 - 1.0;
        for (0..d) |c| {
            var acc: f32 = (rng.float(f32) * 2.0 - 1.0) * 0.02;
            for (0..8) |l| acc += z[l] * emb_basis[l * d + c];
            emb_f32[ti * d + c] = acc;
        }
    }
    const emb_deq = try b.addA8G64("model.embed_tokens", emb_f32, vocab, d);
    defer allocator.free(emb_deq);

    // Keep reference FP32 of L0.attn_hc.down (exact first linear after norm!) and L0.gdn.qkv (BF16) + L1.attn.q (a8g64!)
    var l0_hc_down_ref: []f32 = &.{};
    defer allocator.free(l0_hc_down_ref);
    var l0_gdn_qkv_ref: []f32 = &.{};
    defer allocator.free(l0_gdn_qkv_ref);

    for (0..2) |li| {
        var pfx_buf: [64]u8 = undefined;
        const pfx = std.fmt.bufPrint(&pfx_buf, "model.layers.{d}", .{li}) catch unreachable;
        var nb: [160]u8 = undefined;

        // attn_hyper_connection
        try b.addBf16Const(std.fmt.bufPrint(&nb, "{s}.attn_hyper_connection.hc_norm.weight", .{pfx}) catch unreachable, &.{hc_dim}, 1.0);
        const ahc_down = try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.attn_hyper_connection.input_mix_weight_down.weight", .{pfx}) catch unreachable, &.{ lr + hc, hc_dim }, 0.08);
        if (li == 0) {
            l0_hc_down_ref = ahc_down;
        } else {
            allocator.free(ahc_down);
        }
        allocator.free(try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.attn_hyper_connection.input_mix_weight_up.weight", .{pfx}) catch unreachable, &.{ hc_dim, lr }, 0.08));

        if (li == 0) {
            // GDN layer (BF16 source weights)
            l0_gdn_qkv_ref = try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.linear_attn.in_proj_qkv.weight", .{pfx}) catch unreachable, &.{ gdn_conv_dim, d }, 0.08);
            allocator.free(try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.linear_attn.in_proj_z.weight", .{pfx}) catch unreachable, &.{ gdn_val_dim, d }, 0.08));
            allocator.free(try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.linear_attn.in_proj_b.weight", .{pfx}) catch unreachable, &.{ gdn_nv, d }, 0.08));
            allocator.free(try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.linear_attn.in_proj_a.weight", .{pfx}) catch unreachable, &.{ gdn_nv, d }, 0.08));
            try b.addBf16Const(std.fmt.bufPrint(&nb, "{s}.linear_attn.conv1d.weight", .{pfx}) catch unreachable, &.{ gdn_conv_dim, gdn_ck }, 0.1);
            try b.addBf16Const(std.fmt.bufPrint(&nb, "{s}.linear_attn.dt_bias", .{pfx}) catch unreachable, &.{gdn_nv}, 0.0);
            try b.addBf16Const(std.fmt.bufPrint(&nb, "{s}.linear_attn.A_log", .{pfx}) catch unreachable, &.{gdn_nv}, -1.0);
            try b.addBf16Const(std.fmt.bufPrint(&nb, "{s}.linear_attn.norm.weight", .{pfx}) catch unreachable, &.{gdn_dv}, 1.0);
            allocator.free(try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.linear_attn.out_proj.weight", .{pfx}) catch unreachable, &.{ d, gdn_val_dim }, 0.08));
        } else {
            // QSA layer (mix of Affine-U8-G64 source weights like real MLX-8bit Qwen4!)
            const q_tmp = try allocator.alloc(f32, q_proj_out * d);
            defer allocator.free(q_tmp);
            for (0..q_proj_out * d) |i| {
                const amp: f32 = if (((i % d) / 64) == ((i / d) % 4)) 0.32 else 0.08;
                q_tmp[i] = (rng.float(f32) * 2.0 - 1.0) * amp;
            }
            allocator.free(try b.addA8G64(std.fmt.bufPrint(&nb, "{s}.self_attn.q_proj", .{pfx}) catch unreachable, q_tmp, q_proj_out, d));
            allocator.free(try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.self_attn.k_proj.weight", .{pfx}) catch unreachable, &.{ kv_dim, d }, 0.08));
            allocator.free(try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.self_attn.v_proj.weight", .{pfx}) catch unreachable, &.{ kv_dim, d }, 0.08));
            allocator.free(try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.self_attn.o_proj.weight", .{pfx}) catch unreachable, &.{ d, q_dim }, 0.08));
            try b.addBf16Const(std.fmt.bufPrint(&nb, "{s}.self_attn.q_norm.weight", .{pfx}) catch unreachable, &.{hd}, 1.0);
            try b.addBf16Const(std.fmt.bufPrint(&nb, "{s}.self_attn.k_norm.weight", .{pfx}) catch unreachable, &.{hd}, 1.0);
            allocator.free(try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.self_attn.indexer.index_qk_proj.weight", .{pfx}) catch unreachable, &.{ idx_out, d }, 0.08));
            try b.addBf16Const(std.fmt.bufPrint(&nb, "{s}.self_attn.indexer.q_layernorm.weight", .{pfx}) catch unreachable, &.{idx_hd}, 1.0);
            try b.addBf16Const(std.fmt.bufPrint(&nb, "{s}.self_attn.indexer.k_layernorm.weight", .{pfx}) catch unreachable, &.{idx_hd}, 1.0);
        }

        // mlp_hyper_connection + MoE
        try b.addBf16Const(std.fmt.bufPrint(&nb, "{s}.mlp_hyper_connection.hc_norm.weight", .{pfx}) catch unreachable, &.{hc_dim}, 1.0);
        allocator.free(try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.mlp_hyper_connection.input_mix_weight_down.weight", .{pfx}) catch unreachable, &.{ lr + hc, hc_dim }, 0.08));
        allocator.free(try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.mlp_hyper_connection.input_mix_weight_up.weight", .{pfx}) catch unreachable, &.{ hc_dim, lr }, 0.08));

        allocator.free(try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.mlp.gate.weight", .{pfx}) catch unreachable, &.{ n_exp, d }, 0.1));
        allocator.free(try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.mlp.switch_mlp.gate_proj.weight", .{pfx}) catch unreachable, &.{ n_exp, moe_ff, d }, 0.08));
        allocator.free(try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.mlp.switch_mlp.up_proj.weight", .{pfx}) catch unreachable, &.{ n_exp, moe_ff, d }, 0.08));
        allocator.free(try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.mlp.switch_mlp.down_proj.weight", .{pfx}) catch unreachable, &.{ n_exp, d, moe_ff }, 0.08));
        allocator.free(try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.mlp.shared_expert.gate_proj.weight", .{pfx}) catch unreachable, &.{ sh_ff, d }, 0.08));
        allocator.free(try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.mlp.shared_expert.up_proj.weight", .{pfx}) catch unreachable, &.{ sh_ff, d }, 0.08));
        allocator.free(try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.mlp.shared_expert.down_proj.weight", .{pfx}) catch unreachable, &.{ d, sh_ff }, 0.08));
        allocator.free(try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.mlp.shared_expert_gate.weight", .{pfx}) catch unreachable, &.{d}, 0.1));
    }

    // Final hc_mixer & lm_head
    try b.addBf16Const("model.hyper_connection_mixer.hc_norm.weight", &.{hc_dim}, 1.0);
    allocator.free(try b.addBf16Rand("model.hyper_connection_mixer.input_mix_weight_down.weight", &.{ lr, hc_dim }, 0.08));
    allocator.free(try b.addBf16Rand("model.hyper_connection_mixer.input_mix_weight_up.weight", &.{ hc_dim, lr }, 0.08));
    allocator.free(try b.addBf16Rand("lm_head.weight", &.{ vocab, d }, 0.08));

    const src_dir = "zig-out/test_q4_gptq_src";
    const rtn_path = "zig-out/test_q4_gptq_rtn.rfrt";
    const gptq_path = "zig-out/test_q4_gptq_all.rfrt";
    const trunk_path = "zig-out/test_q4_gptq_trunk.rfrt";
    defer {
        Io.Dir.cwd().deleteTree(io, src_dir) catch {};
        Io.Dir.cwd().deleteFile(io, rtn_path) catch {};
        Io.Dir.cwd().deleteFile(io, gptq_path) catch {};
        Io.Dir.cwd().deleteFile(io, trunk_path) catch {};
    }

    try writeSyntheticSafetensorsDir(allocator, io, src_dir, cfg_json, specs.items);

    const t_cal: usize = 64;
    const rep_rtn = try qwen4.convert.convertMlxDirToRfrtWithOpts(allocator, &device, Io.Dir.cwd(), io, src_dir, rtn_path, .{
        .use_gptq = false,
    });
    try testing.expect(!rep_rtn.use_gptq);

    const rep_gptq = try qwen4.convert.convertMlxDirToRfrtWithOpts(allocator, &device, Io.Dir.cwd(), io, src_dir, gptq_path, .{
        .use_gptq = true,
        .calib_tokens = t_cal,
        .gptq_scope = .all,
    });
    try testing.expect(rep_gptq.use_gptq);
    try testing.expectEqual(t_cal, rep_gptq.calib_tokens);
    try testing.expect(rep_gptq.gptq_tensors > 20);
    // Exact RFRT v1 binary layout compatibility!
    try testing.expectEqual(rep_rtn.total_tensors, rep_gptq.total_tensors);
    try testing.expectEqual(rep_rtn.file_size, rep_gptq.file_size);
    try testing.expectEqual(rep_rtn.gpu_bytes, rep_gptq.gpu_bytes);

    const rep_trunk = try qwen4.convert.convertMlxDirToRfrtWithOpts(allocator, &device, Io.Dir.cwd(), io, src_dir, trunk_path, .{
        .use_gptq = true,
        .calib_tokens = t_cal,
        .gptq_scope = .trunk,
    });
    try testing.expect(rep_trunk.use_gptq);
    try testing.expect(rep_trunk.gptq_tensors < rep_gptq.gptq_tensors);
    try testing.expectEqual(rep_rtn.file_size, rep_trunk.file_size);

    // Measure exact calibration-input output MSE on L0.attn_hc.down (first linear after GroupRMSNorm)
    const x_hc0 = try allocator.alloc(f32, t_cal * hc_dim);
    defer allocator.free(x_hc0);
    const norm_ones = try allocator.alloc(f32, hc_dim);
    defer allocator.free(norm_ones);
    @memset(norm_ones, 1.0);
    const hyp_row = try allocator.alloc(f32, hc_dim);
    defer allocator.free(hyp_row);
    for (0..t_cal) |ti| {
        const tok: usize = if (ti == 0) 1 else (ti * 131 + 17) % vocab;
        for (0..hc) |c| @memcpy(hyp_row[c * d ..][0..d], emb_deq[tok * d ..][0..d]);
        qwen4.cpu_oracle.groupRmsNormF64(hyp_row, norm_ones, x_hc0[ti * hc_dim ..][0..hc_dim], hc, d, 1e-6);
    }

    var rfrt_rtn = try qwen4.Q4RfrtFile.open(allocator, Io.Dir.cwd(), io, rtn_path);
    defer rfrt_rtn.deinit();
    var rfrt_gptq = try qwen4.Q4RfrtFile.open(allocator, Io.Dir.cwd(), io, gptq_path);
    defer rfrt_gptq.deinit();

    const w_hc_rtn = try readQ4Hint8TensorDequant(allocator, &rfrt_rtn, "L0.attn_hc.down", lr + hc, hc_dim);
    defer allocator.free(w_hc_rtn);
    const w_hc_gptq = try readQ4Hint8TensorDequant(allocator, &rfrt_gptq, "L0.attn_hc.down", lr + hc, hc_dim);
    defer allocator.free(w_hc_gptq);

    const mse_hc_rtn = evalOutputMse(x_hc0, l0_hc_down_ref, w_hc_rtn, t_cal, lr + hc, hc_dim);
    const mse_hc_gptq = evalOutputMse(x_hc0, l0_hc_down_ref, w_hc_gptq, t_cal, lr + hc, hc_dim);
    try testing.expect(mse_hc_rtn > 0.0 and std.math.isFinite(mse_hc_gptq));
    try testing.expect(mse_hc_gptq < mse_hc_rtn);

    // Load GPTQ `.rfrt` directly into live Metal Qwen4 runtime and run prefill + decode (0 leaks!)
    {
        var q4_kernels = try qwen4.Qwen4KernelLib.init(&device);
        defer q4_kernels.deinit();
        var q38_kernels = try qwen38.Qwen38KernelLib.init(&device);
        defer q38_kernels.deinit();
        var weights = try qwen4.metal_weights.Qwen4MetalWeights.loadFromRfrt(allocator, &device, Io.Dir.cwd(), io, gptq_path);
        defer weights.deinit();

        var sess = try qwen4.Qwen4MetalSession.init(allocator, &device, &q4_kernels, &q38_kernels, &weights, .{
            .max_seq = 64,
            .kv_precision = .i8,
        });
        defer sess.deinit();

        const prompt = [_]u32{ 1, 17, 42, 99 };
        const logits0 = try sess.prefill(&prompt);
        try testing.expectEqual(vocab, logits0.len);
        for (logits0) |v| try testing.expect(std.math.isFinite(v));

        const next_tok = try sess.decodeStepGreedy(42);
        try testing.expect(next_tok < vocab);
    }

    try testing.expectEqual(live_before, device.accounting.live_buffer_count);
    std.debug.print(
        "\n[GPTQ-HINT8-3] Qwen4 streaming --gptq (L0.attn_hc.down): mse_rtn={e:.4} mse_gptq={e:.4} ratio={d:.3}x (-{d:.1}% MSE) | gptq_tensors={d} (all) / {d} (trunk)\n",
        .{
            mse_hc_rtn,
            mse_hc_gptq,
            mse_hc_gptq / mse_hc_rtn,
            (1.0 - mse_hc_gptq / mse_hc_rtn) * 100.0,
            rep_gptq.gptq_tensors,
            rep_trunk.gptq_tensors,
        },
    );
}

test "GPTQ-HINT8-4: native official HF BF16 Qwen4 conversion (sharded Engram, fused experts, block_inject, norm fold, multi-domain GPTQ, 0 leaks)" {
    const allocator = testing.allocator;
    const io = testing.io;

    var device = try metal.Device.initDefault();
    defer device.deinit();
    const live_before = device.accounting.live_buffer_count;

    // 2-layer official HF BF16 Qwen4-MoE with PLE (layer 1, 4 heads x 64 dim sharded into 4 shards),
    // fused `experts.gate_up_proj` + `experts.down_proj`, separate `block_inject_weight`,
    // zero-centered RMSNorms (`mean ~ 0.0`), `model.language_model.*`, `model.visual.*`, `mtp.*`,
    // and `generation_config.json` stop tokens.
    const vocab: usize = 512;
    const d: usize = 256;
    const hc: usize = 2;
    const hc_dim: usize = hc * d; // 512
    const lr: usize = 256;
    const n_exp: usize = 4;
    const moe_ff: usize = 256;
    const sh_ff: usize = 256;
    const gdn_nk: usize = 2;
    const gdn_nv: usize = 4;
    const gdn_dk: usize = 64;
    const gdn_dv: usize = 64;
    const gdn_ck: usize = 4;
    const gdn_conv_dim: usize = 2 * (gdn_nk * gdn_dk) + (gdn_nv * gdn_dv); // 512
    const gdn_val_dim: usize = gdn_nv * gdn_dv; // 256
    const n_h: usize = 4;
    const n_kv: usize = 2;
    const hd: usize = 64;
    const q_dim: usize = n_h * hd; // 256
    const q_proj_out: usize = 2 * q_dim; // 512
    const kv_dim: usize = n_kv * hd; // 128
    const idx_nh: usize = 2;
    const idx_hd: usize = 64;
    const idx_out: usize = (idx_nh + 1) * idx_hd; // 192
    const ple_dim: usize = 256;
    const ple_ck: usize = 4;
    const ngram_heads: usize = 4; // (ngram_size=3 - 1) * heads_per_ngram=2
    const ngram_hdim: usize = ple_dim / ngram_heads; // 64
    const vis_d: usize = 64;
    const vis_ff: usize = 128;
    const vis_patch_in: usize = 3 * 2 * 8 * 8;
    const vis_merge_dim: usize = vis_d * 4;

    const cfg_json =
        \\{
        \\  "model_type": "qwen4_moe",
        \\  "tie_word_embeddings": false,
        \\  "image_token_id": 500,
        \\  "video_token_id": 501,
        \\  "vision_start_token_id": 502,
        \\  "vision_end_token_id": 503,
        \\  "text_config": {
        \\    "model_type": "qwen4_moe_text",
        \\    "dtype": "bfloat16",
        \\    "vocab_size": 512,
        \\    "hidden_size": 256,
        \\    "num_hidden_layers": 2,
        \\    "num_attention_heads": 4,
        \\    "num_key_value_heads": 2,
        \\    "head_dim": 64,
        \\    "linear_num_key_heads": 2,
        \\    "linear_num_value_heads": 4,
        \\    "linear_key_head_dim": 64,
        \\    "linear_value_head_dim": 64,
        \\    "linear_conv_kernel_dim": 4,
        \\    "layer_types": ["linear_attention", "full_attention"],
        \\    "output_gate_type": "sigmoid",
        \\    "hc_count": 2,
        \\    "hc_lowrank": 256,
        \\    "num_experts": 4,
        \\    "num_experts_per_tok": 2,
        \\    "moe_intermediate_size": 256,
        \\    "shared_expert_intermediate_size": 256,
        \\    "indexer_n_heads": 2,
        \\    "indexer_kv_heads": 1,
        \\    "indexer_head_dim": 64,
        \\    "indexer_compress_ratio": 4,
        \\    "indexer_budget": 128,
        \\    "ple_layer_ids": [2],
        \\    "ple_embed_dim": 256,
        \\    "ple_conv_kernel_size": 4,
        \\    "ngram_size": 3,
        \\    "heads_per_ngram": 2,
        \\    "ngram_vocab_size_base": 64,
        \\    "mtp_num_hidden_layers": 1,
        \\    "bos_token_id": 1,
        \\    "eos_token_id": 2,
        \\    "rms_norm_eps": 1e-6,
        \\    "partial_rotary_factor": 0.25,
        \\    "rope_theta": 1000000.0
        \\  },
        \\  "vision_config": {
        \\    "depth": 1,
        \\    "hidden_size": 64,
        \\    "intermediate_size": 128,
        \\    "num_heads": 4,
        \\    "in_channels": 3,
        \\    "patch_size": 8,
        \\    "spatial_merge_size": 2,
        \\    "temporal_patch_size": 2,
        \\    "out_hidden_size": 256,
        \\    "num_position_embeddings": 16
        \\  }
        \\}
    ;

    var parsed_cfg = try qwen4.Qwen4Config.parseFromJson(allocator, cfg_json);
    defer parsed_cfg.deinit();
    const hash_spec = qwen4.EngramHashSpec.init(&parsed_cfg, 0);

    var prng = std.Random.DefaultPrng.init(0xBF16_4004);
    const rng = prng.random();

    var specs: std.ArrayList(SyntheticTensorSpec) = .empty;
    var owned_names: std.ArrayList([]u8) = .empty;
    var owned_shapes: std.ArrayList([]usize) = .empty;
    defer {
        for (specs.items) |sp| allocator.free(sp.bytes);
        specs.deinit(allocator);
        for (owned_names.items) |n| allocator.free(n);
        owned_names.deinit(allocator);
        for (owned_shapes.items) |sh| allocator.free(sh);
        owned_shapes.deinit(allocator);
    }

    const Builder = struct {
        alloc: std.mem.Allocator,
        rng: std.Random,
        specs: *std.ArrayList(SyntheticTensorSpec),
        names: *std.ArrayList([]u8),
        shapes: *std.ArrayList([]usize),

        fn addRaw(self: *@This(), name: []const u8, dtype: []const u8, shape: []const usize, raw: []u8) !void {
            errdefer self.alloc.free(raw);
            const ncopy = try self.alloc.dupe(u8, name);
            errdefer self.alloc.free(ncopy);
            const shcopy = try self.alloc.dupe(usize, shape);
            errdefer self.alloc.free(shcopy);
            try self.names.append(self.alloc, ncopy);
            try self.shapes.append(self.alloc, shcopy);
            try self.specs.append(self.alloc, .{ .name = ncopy, .dtype = dtype, .shape = shcopy, .bytes = raw });
        }

        fn addBf16Const(self: *@This(), name: []const u8, shape: []const usize, val: f32) !void {
            var numel: usize = 1;
            for (shape) |x| numel *= x;
            const raw = try self.alloc.alloc(u8, numel * 2);
            const b = qwen4.config.f32ToBf16(val);
            for (0..numel) |i| std.mem.writeInt(u16, raw[i * 2 ..][0..2], b, .little);
            try self.addRaw(name, "BF16", shape, raw);
        }

        fn addF32Const(self: *@This(), name: []const u8, shape: []const usize, val: f32) !void {
            var numel: usize = 1;
            for (shape) |x| numel *= x;
            const raw = try self.alloc.alloc(u8, numel * 4);
            const bits: u32 = @bitCast(val);
            for (0..numel) |i| std.mem.writeInt(u32, raw[i * 4 ..][0..4], bits, .little);
            try self.addRaw(name, "F32", shape, raw);
        }

        fn addI64Slice(self: *@This(), name: []const u8, vals: []const i64) !void {
            const raw = try self.alloc.alloc(u8, vals.len * 8);
            for (vals, 0..) |v, i| std.mem.writeInt(i64, raw[i * 8 ..][0..8], v, .little);
            try self.addRaw(name, "I64", &.{vals.len}, raw);
        }

        fn addBf16Rand(self: *@This(), name: []const u8, shape: []const usize, scale: f32) ![]f32 {
            var numel: usize = 1;
            for (shape) |x| numel *= x;
            const f32s = try self.alloc.alloc(f32, numel);
            errdefer self.alloc.free(f32s);
            const raw = try self.alloc.alloc(u8, numel * 2);
            const cols = shape[shape.len - 1];
            for (0..numel) |i| {
                const col = i % cols;
                const row = i / cols;
                const amp: f32 = if ((col / 64) == (row % 4)) scale * 4.0 else scale;
                const v = (self.rng.float(f32) * 2.0 - 1.0) * amp;
                const b = qwen4.config.f32ToBf16(v);
                std.mem.writeInt(u16, raw[i * 2 ..][0..2], b, .little);
                f32s[i] = qwen4.config.bf16ToF32(b);
            }
            try self.addRaw(name, "BF16", shape, raw);
            return f32s;
        }
    };

    var b = Builder{
        .alloc = allocator,
        .rng = rng,
        .specs = &specs,
        .names = &owned_names,
        .shapes = &owned_shapes,
    };

    // 1. BF16 `embed_tokens.weight` (low-rank correlated so GPTQ Hessians are structured)
    const emb_basis = try allocator.alloc(f32, 8 * d);
    defer allocator.free(emb_basis);
    for (emb_basis) |*v| v.* = (rng.float(f32) * 2.0 - 1.0) * 0.6;
    const emb_raw = try allocator.alloc(u8, vocab * d * 2);
    const emb_f32 = try allocator.alloc(f32, vocab * d);
    defer allocator.free(emb_f32);
    for (0..vocab) |ti| {
        var z: [8]f32 = undefined;
        for (&z) |*zv| zv.* = rng.float(f32) * 2.0 - 1.0;
        for (0..d) |c| {
            var acc: f32 = (rng.float(f32) * 2.0 - 1.0) * 0.02;
            for (0..8) |l| acc += z[l] * emb_basis[l * d + c];
            const bv = qwen4.config.f32ToBf16(acc);
            std.mem.writeInt(u16, emb_raw[(ti * d + c) * 2 ..][0..2], bv, .little);
            emb_f32[ti * d + c] = qwen4.config.bf16ToF32(bv);
        }
    }
    try b.addRaw("model.language_model.embed_tokens.weight", "BF16", &.{ vocab, d }, emb_raw);

    // 2. Two layers (L0=GDN, L1=QSA) with zero-centered RMSNorms (`0.05` -> folded `1.05`),
    //    separate `block_inject_weight`, and fused BF16 `experts.{gate_up_proj,down_proj}`!
    var l0_hc_down_ref = try allocator.alloc(f32, (lr + hc) * hc_dim);
    defer allocator.free(l0_hc_down_ref);

    for (0..2) |li| {
        var pfx_buf: [64]u8 = undefined;
        const pfx = std.fmt.bufPrint(&pfx_buf, "model.language_model.layers.{d}", .{li}) catch unreachable;
        var nb: [192]u8 = undefined;

        try b.addBf16Const(std.fmt.bufPrint(&nb, "{s}.attn_hyper_connection.hc_norm.weight", .{pfx}) catch unreachable, &.{hc_dim}, 0.05);
        const ahc_down = try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.attn_hyper_connection.input_mix_weight_down.weight", .{pfx}) catch unreachable, &.{ lr, hc_dim }, 0.08);
        defer allocator.free(ahc_down);
        const ahc_inj = try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.attn_hyper_connection.block_inject_weight.weight", .{pfx}) catch unreachable, &.{ hc, hc_dim }, 0.08);
        defer allocator.free(ahc_inj);
        if (li == 0) {
            @memcpy(l0_hc_down_ref[0 .. lr * hc_dim], ahc_down);
            @memcpy(l0_hc_down_ref[lr * hc_dim ..], ahc_inj);
        }
        allocator.free(try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.attn_hyper_connection.input_mix_weight_up.weight", .{pfx}) catch unreachable, &.{ hc_dim, lr }, 0.08));

        if (li == 0) {
            allocator.free(try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.linear_attn.in_proj_qkv.weight", .{pfx}) catch unreachable, &.{ gdn_conv_dim, d }, 0.08));
            allocator.free(try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.linear_attn.in_proj_z.weight", .{pfx}) catch unreachable, &.{ gdn_val_dim, d }, 0.08));
            allocator.free(try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.linear_attn.in_proj_b.weight", .{pfx}) catch unreachable, &.{ gdn_nv, d }, 0.08));
            allocator.free(try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.linear_attn.in_proj_a.weight", .{pfx}) catch unreachable, &.{ gdn_nv, d }, 0.08));
            try b.addBf16Const(std.fmt.bufPrint(&nb, "{s}.linear_attn.conv1d.weight", .{pfx}) catch unreachable, &.{ gdn_conv_dim, 1, gdn_ck }, 0.1);
            try b.addF32Const(std.fmt.bufPrint(&nb, "{s}.linear_attn.dt_bias", .{pfx}) catch unreachable, &.{gdn_nv}, 0.0);
            try b.addF32Const(std.fmt.bufPrint(&nb, "{s}.linear_attn.A_log", .{pfx}) catch unreachable, &.{gdn_nv}, -1.0);
            try b.addBf16Const(std.fmt.bufPrint(&nb, "{s}.linear_attn.norm.weight", .{pfx}) catch unreachable, &.{gdn_dv}, 1.0);
            allocator.free(try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.linear_attn.out_proj.weight", .{pfx}) catch unreachable, &.{ d, gdn_val_dim }, 0.08));
        } else {
            allocator.free(try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.self_attn.q_proj.weight", .{pfx}) catch unreachable, &.{ q_proj_out, d }, 0.08));
            allocator.free(try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.self_attn.k_proj.weight", .{pfx}) catch unreachable, &.{ kv_dim, d }, 0.08));
            allocator.free(try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.self_attn.v_proj.weight", .{pfx}) catch unreachable, &.{ kv_dim, d }, 0.08));
            allocator.free(try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.self_attn.o_proj.weight", .{pfx}) catch unreachable, &.{ d, q_dim }, 0.08));
            try b.addBf16Const(std.fmt.bufPrint(&nb, "{s}.self_attn.q_norm.weight", .{pfx}) catch unreachable, &.{hd}, 0.05);
            try b.addBf16Const(std.fmt.bufPrint(&nb, "{s}.self_attn.k_norm.weight", .{pfx}) catch unreachable, &.{hd}, 0.05);
            allocator.free(try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.self_attn.indexer.index_qk_proj.weight", .{pfx}) catch unreachable, &.{ idx_out, d }, 0.08));
            try b.addBf16Const(std.fmt.bufPrint(&nb, "{s}.self_attn.indexer.q_layernorm.weight", .{pfx}) catch unreachable, &.{idx_hd}, 0.05);
            try b.addBf16Const(std.fmt.bufPrint(&nb, "{s}.self_attn.indexer.k_layernorm.weight", .{pfx}) catch unreachable, &.{idx_hd}, 0.05);
        }

        try b.addBf16Const(std.fmt.bufPrint(&nb, "{s}.mlp_hyper_connection.hc_norm.weight", .{pfx}) catch unreachable, &.{hc_dim}, 0.05);
        allocator.free(try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.mlp_hyper_connection.input_mix_weight_down.weight", .{pfx}) catch unreachable, &.{ lr, hc_dim }, 0.08));
        allocator.free(try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.mlp_hyper_connection.block_inject_weight.weight", .{pfx}) catch unreachable, &.{ hc, hc_dim }, 0.08));
        allocator.free(try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.mlp_hyper_connection.input_mix_weight_up.weight", .{pfx}) catch unreachable, &.{ hc_dim, lr }, 0.08));

        allocator.free(try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.mlp.gate.weight", .{pfx}) catch unreachable, &.{ n_exp, d }, 0.1));
        // L0 uses `[E, 2*ff, D]` / `[E, D, ff]`; L1 tests transposed `[E, D, 2*ff]` / `[E, ff, D]`!
        if (li == 0) {
            allocator.free(try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.mlp.experts.gate_up_proj", .{pfx}) catch unreachable, &.{ n_exp, 2 * moe_ff, d }, 0.08));
            allocator.free(try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.mlp.experts.down_proj", .{pfx}) catch unreachable, &.{ n_exp, d, moe_ff }, 0.08));
        } else {
            allocator.free(try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.mlp.experts.gate_up_proj", .{pfx}) catch unreachable, &.{ n_exp, d, 2 * moe_ff }, 0.08));
            allocator.free(try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.mlp.experts.down_proj", .{pfx}) catch unreachable, &.{ n_exp, moe_ff, d }, 0.08));
        }
        allocator.free(try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.mlp.shared_expert.gate_proj.weight", .{pfx}) catch unreachable, &.{ sh_ff, d }, 0.08));
        allocator.free(try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.mlp.shared_expert.up_proj.weight", .{pfx}) catch unreachable, &.{ sh_ff, d }, 0.08));
        allocator.free(try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.mlp.shared_expert.down_proj.weight", .{pfx}) catch unreachable, &.{ d, sh_ff }, 0.08));
        allocator.free(try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.mlp.shared_expert_gate.weight", .{pfx}) catch unreachable, &.{ 1, d }, 0.1));
    }

    // 3. PLE with sharded BF16 `ngram_embedding.shard_0..3.weight` + I64 metadata
    {
        const ple_pfx = "model.language_model.layers.1.ple";
        var nb: [192]u8 = undefined;
        allocator.free(try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.key_proj.weight", .{ple_pfx}) catch unreachable, &.{ hc_dim, ple_dim }, 0.08));
        allocator.free(try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.value_proj.weight", .{ple_pfx}) catch unreachable, &.{ d, ple_dim }, 0.08));
        try b.addBf16Const(std.fmt.bufPrint(&nb, "{s}.norm_key.weight", .{ple_pfx}) catch unreachable, &.{hc_dim}, 0.05);
        try b.addBf16Const(std.fmt.bufPrint(&nb, "{s}.norm_query.weight", .{ple_pfx}) catch unreachable, &.{hc_dim}, 0.05);
        try b.addBf16Const(std.fmt.bufPrint(&nb, "{s}.norm_conv.weight", .{ple_pfx}) catch unreachable, &.{hc_dim}, 0.05);
        try b.addBf16Const(std.fmt.bufPrint(&nb, "{s}.conv1d.weight", .{ple_pfx}) catch unreachable, &.{ hc_dim, 1, ple_ck }, 0.1);

        var head_offs: [ngram_heads]i64 = undefined;
        var head_vszs: [ngram_heads]i64 = undefined;
        var total_ng_rows: usize = 0;
        for (0..ngram_heads) |h| {
            head_offs[h] = @intCast(total_ng_rows);
            head_vszs[h] = @intCast(hash_spec.head_vocab_sizes[h]);
            total_ng_rows += @intCast(hash_spec.head_vocab_sizes[h]);
        }
        var muls: [3]i64 = undefined;
        for (0..3) |i| muls[i] = @intCast(hash_spec.multipliers[i]);

        try b.addI64Slice(std.fmt.bufPrint(&nb, "{s}.ple_embedding.layer_multipliers", .{ple_pfx}) catch unreachable, &muls);
        try b.addI64Slice(std.fmt.bufPrint(&nb, "{s}.ple_embedding.ngram_heads_offsets", .{ple_pfx}) catch unreachable, &head_offs);
        try b.addI64Slice(std.fmt.bufPrint(&nb, "{s}.ple_embedding.ngram_heads_vocab_sizes", .{ple_pfx}) catch unreachable, &head_vszs);

        // Split total rows across 4 shards (with padding on last shard, just like Qwen4's 128-part split!)
        const num_shards: usize = 4;
        const rows_per_shard = (total_ng_rows + num_shards - 1) / num_shards;
        for (0..num_shards) |si| {
            allocator.free(try b.addBf16Rand(
                std.fmt.bufPrint(&nb, "{s}.ple_embedding.ngram_embedding.shard_{d}.weight", .{ ple_pfx, si }) catch unreachable,
                &.{ rows_per_shard, ngram_hdim },
                0.2,
            ));
        }
    }

    // 4. Final hc_mixer, lm_head, MTP (with fused experts), and `model.visual.*`
    try b.addBf16Const("model.language_model.hyper_connection_mixer.hc_norm.weight", &.{hc_dim}, 0.05);
    allocator.free(try b.addBf16Rand("model.language_model.hyper_connection_mixer.input_mix_weight_down.weight", &.{ lr, hc_dim }, 0.08));
    allocator.free(try b.addBf16Rand("model.language_model.hyper_connection_mixer.input_mix_weight_up.weight", &.{ hc_dim, lr }, 0.08));
    allocator.free(try b.addBf16Rand("lm_head.weight", &.{ vocab, d }, 0.08));

    // MTP
    {
        var nb: [192]u8 = undefined;
        try b.addBf16Const("mtp.pre_fc_norm_embedding.weight", &.{d}, 0.05);
        try b.addBf16Const("mtp.pre_fc_norm_hidden.weight", &.{hc_dim}, 0.05);
        allocator.free(try b.addBf16Rand("mtp.fc_embedding.weight", &.{ d, d }, 0.08));
        allocator.free(try b.addBf16Rand("mtp.fc_hidden.weight", &.{ d, d }, 0.08));
        const mp = "mtp.layers.0";
        try b.addBf16Const(std.fmt.bufPrint(&nb, "{s}.attn_hyper_connection.hc_norm.weight", .{mp}) catch unreachable, &.{hc_dim}, 0.05);
        allocator.free(try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.attn_hyper_connection.input_mix_weight_down.weight", .{mp}) catch unreachable, &.{ lr, hc_dim }, 0.08));
        allocator.free(try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.attn_hyper_connection.block_inject_weight.weight", .{mp}) catch unreachable, &.{ hc, hc_dim }, 0.08));
        allocator.free(try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.attn_hyper_connection.input_mix_weight_up.weight", .{mp}) catch unreachable, &.{ hc_dim, lr }, 0.08));
        allocator.free(try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.self_attn.q_proj.weight", .{mp}) catch unreachable, &.{ q_proj_out, d }, 0.08));
        allocator.free(try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.self_attn.k_proj.weight", .{mp}) catch unreachable, &.{ kv_dim, d }, 0.08));
        allocator.free(try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.self_attn.v_proj.weight", .{mp}) catch unreachable, &.{ kv_dim, d }, 0.08));
        allocator.free(try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.self_attn.o_proj.weight", .{mp}) catch unreachable, &.{ d, q_dim }, 0.08));
        try b.addBf16Const(std.fmt.bufPrint(&nb, "{s}.self_attn.q_norm.weight", .{mp}) catch unreachable, &.{hd}, 0.05);
        try b.addBf16Const(std.fmt.bufPrint(&nb, "{s}.self_attn.k_norm.weight", .{mp}) catch unreachable, &.{hd}, 0.05);
        allocator.free(try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.self_attn.indexer.index_qk_proj.weight", .{mp}) catch unreachable, &.{ idx_out, d }, 0.08));
        try b.addBf16Const(std.fmt.bufPrint(&nb, "{s}.self_attn.indexer.q_layernorm.weight", .{mp}) catch unreachable, &.{idx_hd}, 1.0);
        try b.addBf16Const(std.fmt.bufPrint(&nb, "{s}.self_attn.indexer.k_layernorm.weight", .{mp}) catch unreachable, &.{idx_hd}, 1.0);
        try b.addBf16Const(std.fmt.bufPrint(&nb, "{s}.mlp_hyper_connection.hc_norm.weight", .{mp}) catch unreachable, &.{hc_dim}, 0.05);
        allocator.free(try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.mlp_hyper_connection.input_mix_weight_down.weight", .{mp}) catch unreachable, &.{ lr, hc_dim }, 0.08));
        allocator.free(try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.mlp_hyper_connection.block_inject_weight.weight", .{mp}) catch unreachable, &.{ hc, hc_dim }, 0.08));
        allocator.free(try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.mlp_hyper_connection.input_mix_weight_up.weight", .{mp}) catch unreachable, &.{ hc_dim, lr }, 0.08));
        allocator.free(try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.mlp.gate.weight", .{mp}) catch unreachable, &.{ n_exp, d }, 0.1));
        allocator.free(try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.mlp.experts.gate_up_proj", .{mp}) catch unreachable, &.{ n_exp, 2 * moe_ff, d }, 0.08));
        allocator.free(try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.mlp.experts.down_proj", .{mp}) catch unreachable, &.{ n_exp, d, moe_ff }, 0.08));
        allocator.free(try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.mlp.shared_expert.gate_proj.weight", .{mp}) catch unreachable, &.{ sh_ff, d }, 0.08));
        allocator.free(try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.mlp.shared_expert.up_proj.weight", .{mp}) catch unreachable, &.{ sh_ff, d }, 0.08));
        allocator.free(try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.mlp.shared_expert.down_proj.weight", .{mp}) catch unreachable, &.{ d, sh_ff }, 0.08));
        allocator.free(try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.mlp.shared_expert_gate.weight", .{mp}) catch unreachable, &.{ 1, d }, 0.1));
        try b.addBf16Const("mtp.hyper_connection_mixer.hc_norm.weight", &.{hc_dim}, 0.05);
        allocator.free(try b.addBf16Rand("mtp.hyper_connection_mixer.input_mix_weight_down.weight", &.{ lr, hc_dim }, 0.08));
        allocator.free(try b.addBf16Rand("mtp.hyper_connection_mixer.input_mix_weight_up.weight", &.{ hc_dim, lr }, 0.08));
    }

    // Vision (`model.visual.*`)
    {
        allocator.free(try b.addBf16Rand("model.visual.patch_embed.proj.weight", &.{ vis_d, 3, 2, 8, 8 }, 0.05));
        try b.addBf16Const("model.visual.patch_embed.proj.bias", &.{vis_d}, 0.0);
        allocator.free(try b.addBf16Rand("model.visual.pos_embed.weight", &.{ 16, vis_d }, 0.05));
        try b.addBf16Const("model.visual.blocks.0.norm1.weight", &.{vis_d}, 1.0);
        try b.addBf16Const("model.visual.blocks.0.norm1.bias", &.{vis_d}, 0.0);
        allocator.free(try b.addBf16Rand("model.visual.blocks.0.attn.qkv.weight", &.{ 3 * vis_d, vis_d }, 0.05));
        try b.addBf16Const("model.visual.blocks.0.attn.qkv.bias", &.{3 * vis_d}, 0.0);
        allocator.free(try b.addBf16Rand("model.visual.blocks.0.attn.proj.weight", &.{ vis_d, vis_d }, 0.05));
        try b.addBf16Const("model.visual.blocks.0.attn.proj.bias", &.{vis_d}, 0.0);
        try b.addBf16Const("model.visual.blocks.0.norm2.weight", &.{vis_d}, 1.0);
        try b.addBf16Const("model.visual.blocks.0.norm2.bias", &.{vis_d}, 0.0);
        allocator.free(try b.addBf16Rand("model.visual.blocks.0.mlp.linear_fc1.weight", &.{ vis_ff, vis_d }, 0.05));
        try b.addBf16Const("model.visual.blocks.0.mlp.linear_fc1.bias", &.{vis_ff}, 0.0);
        allocator.free(try b.addBf16Rand("model.visual.blocks.0.mlp.linear_fc2.weight", &.{ vis_d, vis_ff }, 0.05));
        try b.addBf16Const("model.visual.blocks.0.mlp.linear_fc2.bias", &.{vis_d}, 0.0);
        try b.addBf16Const("model.visual.merger.norm.weight", &.{vis_d}, 1.0);
        try b.addBf16Const("model.visual.merger.norm.bias", &.{vis_d}, 0.0);
        allocator.free(try b.addBf16Rand("model.visual.merger.linear_fc1.weight", &.{ vis_merge_dim, vis_merge_dim }, 0.05));
        try b.addBf16Const("model.visual.merger.linear_fc1.bias", &.{vis_merge_dim}, 0.0);
        allocator.free(try b.addBf16Rand("model.visual.merger.linear_fc2.weight", &.{ d, vis_merge_dim }, 0.05));
        try b.addBf16Const("model.visual.merger.linear_fc2.bias", &.{d}, 0.0);
        _ = vis_patch_in;
    }

    const src_dir = "zig-out/test_q4_bf16_hf_src";
    const rtn_path = "zig-out/test_q4_bf16_hf_rtn.rfrt";
    const gptq_path = "zig-out/test_q4_bf16_hf_gptq.rfrt";
    defer {
        Io.Dir.cwd().deleteTree(io, src_dir) catch {};
        Io.Dir.cwd().deleteFile(io, rtn_path) catch {};
        Io.Dir.cwd().deleteFile(io, gptq_path) catch {};
    }

    try writeSyntheticSafetensorsDir(allocator, io, src_dir, cfg_json, specs.items);
    {
        var sdir = try Io.Dir.cwd().openDir(io, src_dir, .{});
        defer sdir.close(io);
        var gf = try sdir.createFile(io, "generation_config.json", .{ .truncate = true });
        defer gf.close(io);
        try gf.writeStreamingAll(io, "{\"eos_token_id\": [-1, 5000000000, 510, 2]}");
    }

    const rep_rtn = try qwen4.convert.convertMlxDirToRfrtWithOpts(allocator, &device, Io.Dir.cwd(), io, src_dir, rtn_path, .{
        .use_gptq = false,
    });
    try testing.expect(rep_rtn.has_ple);
    try testing.expect(rep_rtn.has_mtp);
    try testing.expect(rep_rtn.has_vision);
    try testing.expect(rep_rtn.mtp_norms_folded);
    try testing.expectEqual(@as(usize, ngram_heads * 3), rep_rtn.host_mmap_tensors);

    const t_cal: usize = 64;
    const rep_gptq = try qwen4.convert.convertMlxDirToRfrtWithOpts(allocator, &device, Io.Dir.cwd(), io, src_dir, gptq_path, .{
        .use_gptq = true,
        .calib_tokens = t_cal,
        .gptq_scope = .trunk,
    });
    try testing.expect(rep_gptq.use_gptq);
    try testing.expectEqual(rep_rtn.file_size, rep_gptq.file_size);
    try testing.expectEqual(rep_rtn.total_tensors, rep_gptq.total_tensors);

    // Verify `generation_config.json` stop tokens & auto-folded norms (`0.05 -> 1.05`)
    {
        var rfrt = try qwen4.Q4RfrtFile.open(allocator, Io.Dir.cwd(), io, gptq_path);
        defer rfrt.deinit();
        try testing.expectEqual(@as(usize, 2), rfrt.header.config.stop_token_count);
        try testing.expectEqual(@as(u32, 510), rfrt.header.config.stop_token_ids[0]);
        try testing.expectEqual(@as(u32, 2), rfrt.header.config.stop_token_ids[1]);
        try testing.expectEqual(@as(u32, 2), rfrt.header.config.eos_token_id);

        const norm_ent = rfrt.find("L0.attn_hc.hc_norm") orelse return error.MissingTensor;
        const norm_raw = try allocator.alloc(u8, @intCast(norm_ent.byte_len));
        defer allocator.free(norm_raw);
        try rfrt.readEntryInto(norm_ent, norm_raw);
        const norm_u16: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, norm_raw));
        try testing.expectApproxEqAbs(@as(f32, 1.05), qwen4.config.bf16ToF32(norm_u16[0]), 0.02);

        // Verify MTP probes q_norm (0-centered -> folded to 1.05) and idx_qn (1-centered -> NOT double-folded) independently
        const mtp_qn_ent = rfrt.find("mtp.L0.attn.q_norm") orelse return error.MissingTensor;
        const mtp_qn_raw = try allocator.alloc(u8, @intCast(mtp_qn_ent.byte_len));
        defer allocator.free(mtp_qn_raw);
        try rfrt.readEntryInto(mtp_qn_ent, mtp_qn_raw);
        const mtp_qn_u16: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, mtp_qn_raw));
        try testing.expectApproxEqAbs(@as(f32, 1.05), qwen4.config.bf16ToF32(mtp_qn_u16[0]), 0.02);

        const mtp_idx_ent = rfrt.find("mtp.L0.attn.idx_qn") orelse return error.MissingTensor;
        const mtp_idx_raw = try allocator.alloc(u8, @intCast(mtp_idx_ent.byte_len));
        defer allocator.free(mtp_idx_raw);
        try rfrt.readEntryInto(mtp_idx_ent, mtp_idx_raw);
        const mtp_idx_u16: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, mtp_idx_raw));
        try testing.expectApproxEqAbs(@as(f32, 1.0), qwen4.config.bf16ToF32(mtp_idx_u16[0]), 0.02);
    }

    // Verify GPTQ strictly beats RTN on L0.attn_hc.down (folded norm `1.05` + BF16 embed_tokens)
    const x_hc0 = try allocator.alloc(f32, t_cal * hc_dim);
    defer allocator.free(x_hc0);
    const norm_folded = try allocator.alloc(f32, hc_dim);
    defer allocator.free(norm_folded);
    @memset(norm_folded, 1.05);
    const hyp_row = try allocator.alloc(f32, hc_dim);
    defer allocator.free(hyp_row);
    for (0..t_cal) |ti| {
        const tok: usize = if (ti == 0) 1 else (ti * 131 + 17) % vocab;
        for (0..hc) |c| @memcpy(hyp_row[c * d ..][0..d], emb_f32[tok * d ..][0..d]);
        qwen4.cpu_oracle.groupRmsNormF64(hyp_row, norm_folded, x_hc0[ti * hc_dim ..][0..hc_dim], hc, d, 1e-6);
    }

    var rfrt_rtn = try qwen4.Q4RfrtFile.open(allocator, Io.Dir.cwd(), io, rtn_path);
    defer rfrt_rtn.deinit();
    var rfrt_gptq = try qwen4.Q4RfrtFile.open(allocator, Io.Dir.cwd(), io, gptq_path);
    defer rfrt_gptq.deinit();

    const w_hc_rtn = try readQ4Hint8TensorDequant(allocator, &rfrt_rtn, "L0.attn_hc.down", lr + hc, hc_dim);
    defer allocator.free(w_hc_rtn);
    const w_hc_gptq = try readQ4Hint8TensorDequant(allocator, &rfrt_gptq, "L0.attn_hc.down", lr + hc, hc_dim);
    defer allocator.free(w_hc_gptq);

    const mse_rtn = evalOutputMse(x_hc0, l0_hc_down_ref, w_hc_rtn, t_cal, lr + hc, hc_dim);
    const mse_gptq = evalOutputMse(x_hc0, l0_hc_down_ref, w_hc_gptq, t_cal, lr + hc, hc_dim);
    try testing.expect(mse_rtn > 0.0 and std.math.isFinite(mse_gptq));
    try testing.expect(mse_gptq < mse_rtn);

    // Load converted `.rfrt` (with sharded-Engram mmap, fused experts, MTP, vision) into Metal & run prefill+decode!
    {
        var q4_kernels = try qwen4.Qwen4KernelLib.init(&device);
        defer q4_kernels.deinit();
        var q38_kernels = try qwen38.Qwen38KernelLib.init(&device);
        defer q38_kernels.deinit();
        var weights = try qwen4.metal_weights.Qwen4MetalWeights.loadFromRfrt(allocator, &device, Io.Dir.cwd(), io, gptq_path);
        defer weights.deinit();
        try testing.expect(weights.engram_mmap != null);
        try testing.expect(weights.vision != null);
        try testing.expect(weights.mtp != null);

        var sess = try qwen4.Qwen4MetalSession.init(allocator, &device, &q4_kernels, &q38_kernels, &weights, .{
            .max_seq = 64,
            .kv_precision = .i8,
        });
        defer sess.deinit();

        const prompt = [_]u32{ 1, 17, 42, 99, 123 };
        const logits0 = try sess.prefill(&prompt);
        try testing.expectEqual(vocab, logits0.len);
        for (logits0) |v| try testing.expect(std.math.isFinite(v));
        const next_tok = try sess.decodeStepGreedy(42);
        try testing.expect(next_tok < vocab);
    }

    try testing.expectEqual(live_before, device.accounting.live_buffer_count);
    std.debug.print(
        "\n[GPTQ-HINT8-4] Native HF BF16 Qwen4 (sharded Engram + fused experts + MTP + vision): mse_rtn={e:.4} mse_gptq={e:.4} ratio={d:.3}x (-{d:.1}% MSE)\n",
        .{ mse_rtn, mse_gptq, mse_gptq / mse_rtn, (1.0 - mse_gptq / mse_rtn) * 100.0 },
    );
}

test "GPTQ-HINT8-5: buildQ4CalibrationTokens multi-file tail cycling and all-empty-file safety" {
    const allocator = testing.allocator;
    const io = testing.io;
    const bpe_mod = refract.model.bpe_tokenizer;

    const tmp_dir = "zig-out/test_q4_calib_tokens";
    Io.Dir.cwd().deleteTree(io, tmp_dir) catch {};
    try Io.Dir.cwd().createDirPath(io, tmp_dir);
    defer Io.Dir.cwd().deleteTree(io, tmp_dir) catch {};

    // Write minimal byte-level BPE tokenizer.json (0=<|endoftext|>, 1=<|bos|>, 2..257=all 256 byte pieces)
    var tok_json: std.ArrayList(u8) = .empty;
    defer tok_json.deinit(allocator);
    try tok_json.appendSlice(allocator,
        \\{"version":"1.0","added_tokens":[{"id":0,"content":"<|endoftext|>","special":true},{"id":1,"content":"<|bos|>","special":true}],"model":{"type":"BPE","vocab":{"<|endoftext|>":0,"<|bos|>":1
    );
    var num_buf: [32]u8 = undefined;
    for (0..256) |b| {
        var utf8_buf: [4]u8 = undefined;
        const piece = bpe_mod.byteToUtf8(@intCast(b), &utf8_buf);
        try tok_json.appendSlice(allocator, ",\"");
        for (piece) |ch| {
            switch (ch) {
                '"' => try tok_json.appendSlice(allocator, "\\\""),
                '\\' => try tok_json.appendSlice(allocator, "\\\\"),
                else => try tok_json.append(allocator, ch),
            }
        }
        const id_str = std.fmt.bufPrint(&num_buf, "\":{d}", .{2 + b}) catch unreachable;
        try tok_json.appendSlice(allocator, id_str);
    }
    try tok_json.appendSlice(allocator, "},\"merges\":[]}}");

    {
        var d = try Io.Dir.cwd().openDir(io, tmp_dir, .{});
        defer d.close(io);
        try d.writeFile(io, .{ .sub_path = "tokenizer.json", .data = tok_json.items });
        try d.writeFile(io, .{ .sub_path = "a.txt", .data = "abcd" });
        try d.writeFile(io, .{ .sub_path = "empty1.txt", .data = "" });
        try d.writeFile(io, .{ .sub_path = "empty2.txt", .data = "" });
    }

    const vocab_size: usize = 260;
    const bos_id: u32 = 1;
    const t_cal: usize = 10;

    // 1. Multi-file tail cycling: a.txt fills quota=5 -> [99,100,101,102,99], empty1.txt skipped -> tail cycles out[1..6]
    {
        const toks = try qwen4.convert.buildQ4CalibrationTokens(
            allocator,
            Io.Dir.cwd(),
            io,
            tmp_dir,
            "zig-out/test_q4_calib_tokens/a.txt,zig-out/test_q4_calib_tokens/empty1.txt",
            vocab_size,
            bos_id,
            t_cal,
        );
        defer allocator.free(toks);
        const expected = [_]u32{ 1, 99, 100, 101, 102, 99, 99, 100, 101, 102 };
        try testing.expectEqualSlices(u32, &expected, toks);
    }

    // 2. All-empty multi-file safety: filled == 1 must fall through cleanly to deterministic initialized tokens
    {
        const toks = try qwen4.convert.buildQ4CalibrationTokens(
            allocator,
            Io.Dir.cwd(),
            io,
            tmp_dir,
            "zig-out/test_q4_calib_tokens/empty1.txt,zig-out/test_q4_calib_tokens/empty2.txt",
            vocab_size,
            bos_id,
            t_cal,
        );
        defer allocator.free(toks);
        try testing.expectEqual(bos_id, toks[0]);
        for (1..t_cal) |i| {
            try testing.expectEqual(@as(u32, @intCast((i * 131 + 17) % vocab_size)), toks[i]);
        }
    }
}
