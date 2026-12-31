const std = @import("std");
const testing = std.testing;
const refract = @import("refract");

const core = refract.core;
const model = refract.model;
const photon = refract.photon;
const reference = refract.reference;
const gen = refract.generation;
const metal = refract.metal;
const sched = refract.scheduler;
const conversion = refract.conversion;
const teacher = conversion.teacher;
const conv_init = conversion.init;
const calibrate = conversion.calibrate;
const metal_distill = conversion.metal_distill;

const PhotonConfig = photon.PhotonConfig;
const PhotonWeights = photon.PhotonWeights;
const RopeScaling = photon.RopeScaling;
const GenerationSession = gen.GenerationSession;
const MetalPhotonWeights = metal.MetalPhotonWeights;
const MetalSession = metal.MetalSession;
const PhotonKernelLib = metal.PhotonKernelLib;
const Int8KernelLib = metal.int8_kernels.Int8KernelLib;
const TrainKernelLib = metal.TrainKernelLib;
const BufferSlice = metal.BufferSlice;
const ConcurrentScheduler = sched.ConcurrentScheduler;

const PARITY_TOL: f64 = 1e-4;

fn maxAbsDiff(a: []const f32, b: []const f32) f64 {
    std.debug.assert(a.len == b.len);
    var worst: f64 = 0.0;
    for (a, b) |x, y| {
        if (!std.math.isFinite(x) or !std.math.isFinite(y)) {
            return std.math.inf(f64);
        }
        const d: f64 = @abs(@as(f64, x) - @as(f64, y));
        if (d > worst) worst = d;
    }
    return worst;
}

fn makeFamilyPhotonConfig(opts: struct {
    d_model: usize = 32,
    d_0_enc: usize = 16,
    d_ff: usize = 64,
    n_heads: usize = 4,
    n_kv_heads: usize = 2,
    head_dim: usize = 8,
    n_layers: usize = 1,
    has_qkv_bias: bool = false,
    has_qk_norm: bool = false,
}) PhotonConfig {
    return PhotonConfig.initLevels(&.{ 2, 2 }, &.{ 2, 2 }, .{
        .vocab_size = 64,
        .d_0_enc = opts.d_0_enc,
        .d_model = opts.d_model,
        .d_ff = opts.d_ff,
        .n_heads = opts.n_heads,
        .n_kv_heads = opts.n_kv_heads,
        .head_dim = opts.head_dim,
        .n_layers = opts.n_layers,
        .rope_theta = 100000.0,
        .norm_eps = 1e-5,
        .local_swa_window = 16,
        .sparse_recall_top_k = 2,
        .lightning_indexer_dim = 16,
        .lightning_indexer_heads = 2,
        .has_qkv_bias = opts.has_qkv_bias,
        .has_qk_norm = opts.has_qk_norm,
    }) catch unreachable;
}

fn makeCustomTeacher(
    allocator: std.mem.Allocator,
    cfg: teacher.TeacherConfig,
    seed: u64,
) !teacher.TeacherWeights {
    var w = try teacher.TeacherWeights.allocZeroed(allocator, cfg);
    errdefer w.deinit();

    var rng = reference.DeterministicRng.init(seed);
    for (try w.embed_tokens.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.15);
    if (w.lm_head) |*h| {
        for (try h.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.15) + 0.05;
    }
    for (try w.final_norm.asSliceMut(f32)) |*v| v.* = rng.nextUniform(0.9, 1.1);

    for (w.layers) |*layer| {
        for (try layer.attn_norm.asSliceMut(f32)) |*v| v.* = rng.nextUniform(0.9, 1.1);
        for (try layer.w_q.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.08);
        for (try layer.w_k.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.08);
        for (try layer.w_v.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.08);
        for (try layer.w_o.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.05);
        if (layer.q_bias) |*b| for (try b.asSliceMut(f32)) |*v| {
            v.* = rng.nextNormal(0.06);
        };
        if (layer.k_bias) |*b| for (try b.asSliceMut(f32)) |*v| {
            v.* = rng.nextNormal(0.06);
        };
        if (layer.v_bias) |*b| for (try b.asSliceMut(f32)) |*v| {
            v.* = rng.nextNormal(0.06);
        };
        if (layer.q_norm) |*n| for (try n.asSliceMut(f32)) |*v| {
            v.* = rng.nextUniform(0.85, 1.15);
        };
        if (layer.k_norm) |*n| for (try n.asSliceMut(f32)) |*v| {
            v.* = rng.nextUniform(0.85, 1.15);
        };
        for (try layer.ffn_norm.asSliceMut(f32)) |*v| v.* = rng.nextUniform(0.9, 1.1);
        for (try layer.w_gate.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.08);
        for (try layer.w_up.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.08);
        for (try layer.w_down.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.05);
    }
    return w;
}

test "model_families: RFRT v1 round-trip, validation, and backward-compat across QKV-bias, QK-norm, and explicit head_dim" {
    const allocator = testing.allocator;

    // 1. Backward compatibility: existing SmolPHOTON-L2-U7 layout has flags == 0 and exact 165,633,412 params.
    {
        const smol_cfg = conv_init.smolPhotonL2U7Config();
        try testing.expect(!smol_cfg.has_qkv_bias);
        try testing.expect(!smol_cfg.has_qk_norm);
        const smol_meta = try gen.configToMeta(&smol_cfg, 8192);
        try testing.expectEqual(conv_init.SMOLPHOTON_L2_U7_EXACT_PARAMS, try smol_meta.totalParameters());
    }

    const Case = struct {
        cfg: PhotonConfig,
        expected_flags: u32,
        seed: u64,
    };
    const cases = [_]Case{
        // (a) QKV bias only (Qwen2.5 style)
        .{
            .cfg = makeFamilyPhotonConfig(.{ .has_qkv_bias = true }),
            .expected_flags = model.FLAG_HAS_QKV_BIAS,
            .seed = 71001,
        },
        // (b) QK-RMSNorm only (Qwen3 style)
        .{
            .cfg = makeFamilyPhotonConfig(.{ .has_qk_norm = true }),
            .expected_flags = model.FLAG_HAS_QK_NORM,
            .seed = 71002,
        },
        // (c1) Explicit head_dim != D/H with d_q > d_model (Qwen3-0.6B geometry ratio: D=32, H=4, head_dim=16 => d_q=64)
        .{
            .cfg = makeFamilyPhotonConfig(.{ .d_model = 32, .d_0_enc = 16, .n_heads = 4, .n_kv_heads = 2, .head_dim = 16 }),
            .expected_flags = 0,
            .seed = 71003,
        },
        // (c2) Explicit head_dim != D/H with d_q < d_model (D=64, H=2, KV=1, head_dim=16 => d_q=32)
        .{
            .cfg = makeFamilyPhotonConfig(.{ .d_model = 64, .d_0_enc = 32, .d_ff = 128, .n_heads = 2, .n_kv_heads = 1, .head_dim = 16 }),
            .expected_flags = 0,
            .seed = 71004,
        },
        // (d) Combined: QKV-bias + QK-norm + d_q > d_model
        .{
            .cfg = makeFamilyPhotonConfig(.{ .d_model = 32, .d_0_enc = 16, .n_heads = 4, .n_kv_heads = 2, .head_dim = 16, .has_qkv_bias = true, .has_qk_norm = true }),
            .expected_flags = model.FLAG_HAS_QKV_BIAS | model.FLAG_HAS_QK_NORM,
            .seed = 71005,
        },
    };

    for (cases) |tc| {
        try tc.cfg.validate();
        const breakdown = try photon.param_count.compute(&tc.cfg);
        var w = try reference.initSyntheticWeights(allocator, tc.cfg, tc.seed);
        defer w.deinit();
        try testing.expectEqual(breakdown.total, w.totalParams());

        const bytes = try gen.saveWeightsToBytes(allocator, &w, .{ .provenance_seed = tc.seed, .max_seq_len = 256 });
        defer allocator.free(bytes);

        var reader = try model.CheckpointReader.openBorrowed(allocator, bytes);
        defer reader.deinit();
        try testing.expectEqual(tc.expected_flags, reader.flags());
        try testing.expectEqual(tc.cfg.has_qkv_bias, reader.hasQkvBias());
        try testing.expectEqual(tc.cfg.has_qk_norm, reader.hasQkNorm());
        try testing.expectEqual(breakdown.total, reader.totalParameters());

        var loaded = try gen.loadWeightsFromReader(allocator, &reader);
        defer loaded.deinit();
        try testing.expectEqual(tc.cfg.has_qkv_bias, loaded.weights.config.has_qkv_bias);
        try testing.expectEqual(tc.cfg.has_qk_norm, loaded.weights.config.has_qk_norm);
        try testing.expectEqual(tc.cfg.head_dim, loaded.weights.config.head_dim);

        // Verify optional tensors survived bit-identically.
        for (w.levels, loaded.weights.levels) |*orig_lvl, *load_lvl| {
            for (orig_lvl.encoder.layers, load_lvl.encoder.layers) |*ol, *ll| {
                if (tc.cfg.has_qkv_bias) {
                    try testing.expectEqualSlices(f32, try ol.q_bias.?.asSliceConst(f32), try ll.q_bias.?.asSliceConst(f32));
                    try testing.expectEqualSlices(f32, try ol.k_bias.?.asSliceConst(f32), try ll.k_bias.?.asSliceConst(f32));
                    try testing.expectEqualSlices(f32, try ol.v_bias.?.asSliceConst(f32), try ll.v_bias.?.asSliceConst(f32));
                } else {
                    try testing.expect(ll.q_bias == null);
                }
                if (tc.cfg.has_qk_norm) {
                    try testing.expectEqualSlices(f32, try ol.q_norm.?.asSliceConst(f32), try ll.q_norm.?.asSliceConst(f32));
                    try testing.expectEqualSlices(f32, try ol.k_norm.?.asSliceConst(f32), try ll.k_norm.?.asSliceConst(f32));
                } else {
                    try testing.expect(ll.q_norm == null);
                }
            }
        }
    }

    // (e) Negative validation tests: flag/manifest mismatch must be rejected!
    {
        const resignTrailer = struct {
            fn run(buf: []u8) void {
                const payload_len = buf.len - model.SHA256_SIZE;
                var digest: [model.SHA256_SIZE]u8 = undefined;
                std.crypto.hash.sha2.Sha256.hash(buf[0..payload_len], &digest, .{});
                @memcpy(buf[payload_len..], &digest);
            }
        }.run;

        const plain_cfg = makeFamilyPhotonConfig(.{});
        var w = try reference.initSyntheticWeights(allocator, plain_cfg, 71099);
        defer w.deinit();
        const bytes = try gen.saveWeightsToBytes(allocator, &w, .{ .provenance_seed = 71099, .max_seq_len = 256 });
        defer allocator.free(bytes);

        // Flip FLAG_HAS_QKV_BIAS in header (offset 8..12) and recompute trailer SHA-256 -> manifest must reject missing biases.
        const bad_bias = try allocator.dupe(u8, bytes);
        defer allocator.free(bad_bias);
        std.mem.writeInt(u32, bad_bias[8..12], model.FLAG_HAS_QKV_BIAS, .little);
        resignTrailer(bad_bias);
        try testing.expectError(error.MissingTensor, model.CheckpointReader.openBorrowed(allocator, bad_bias));

        // Flip FLAG_HAS_QK_NORM in header -> manifest must reject missing qk_norm tensors.
        const bad_norm = try allocator.dupe(u8, bytes);
        defer allocator.free(bad_norm);
        std.mem.writeInt(u32, bad_norm[8..12], model.FLAG_HAS_QK_NORM, .little);
        resignTrailer(bad_norm);
        try testing.expectError(error.MissingTensor, model.CheckpointReader.openBorrowed(allocator, bad_norm));

        // Extra bias tensors present while FLAG_HAS_QKV_BIAS == 0 -> manifest must reject unexpected tensors!
        const bias_cfg = makeFamilyPhotonConfig(.{ .has_qkv_bias = true });
        var wb = try reference.initSyntheticWeights(allocator, bias_cfg, 71100);
        defer wb.deinit();
        const bias_bytes = try gen.saveWeightsToBytes(allocator, &wb, .{ .provenance_seed = 71100, .max_seq_len = 256 });
        defer allocator.free(bias_bytes);
        const cleared_bias = try allocator.dupe(u8, bias_bytes);
        defer allocator.free(cleared_bias);
        std.mem.writeInt(u32, cleared_bias[8..12], 0, .little);
        resignTrailer(cleared_bias);
        try testing.expectError(error.UnexpectedTensor, model.CheckpointReader.openBorrowed(allocator, cleared_bias));
    }
}

test "model_families: HF config.json parsing for Qwen2.5, Qwen3, Llama-3.1/3.2 rope_scaling (llama3/linear/yarn), and untied lm_head" {
    const allocator = testing.allocator;

    // 1. Qwen2.5-0.5B-Instruct (qwen2 defaults has_qkv_bias=true even if attention_bias omitted)
    const qwen25_json =
        \\{
        \\  "architectures": ["Qwen2ForCausalLM"],
        \\  "hidden_act": "silu",
        \\  "hidden_size": 896,
        \\  "intermediate_size": 4864,
        \\  "max_position_embeddings": 32768,
        \\  "model_type": "qwen2",
        \\  "num_attention_heads": 14,
        \\  "num_hidden_layers": 24,
        \\  "num_key_value_heads": 2,
        \\  "rms_norm_eps": 1e-06,
        \\  "rope_theta": 1000000.0,
        \\  "tie_word_embeddings": true,
        \\  "vocab_size": 151936
        \\}
    ;
    const q25 = try teacher.TeacherConfig.parseConfigJson(allocator, qwen25_json);
    try testing.expect(q25.has_qkv_bias);
    try testing.expect(!q25.has_qk_norm);
    try testing.expectEqual(@as(usize, 64), q25.head_dim);
    try testing.expect(q25.tie_word_embeddings);
    try testing.expect(!q25.rope_scaling.isScaled());

    // 2. Qwen3-0.6B (explicit head_dim=128 != D/H=64 -> d_q=2048 != D=1024; has_qk_norm=true)
    const qwen3_json =
        \\{
        \\  "architectures": ["Qwen3ForCausalLM"],
        \\  "attention_bias": false,
        \\  "head_dim": 128,
        \\  "hidden_act": "silu",
        \\  "hidden_size": 1024,
        \\  "intermediate_size": 3072,
        \\  "max_position_embeddings": 40960,
        \\  "model_type": "qwen3",
        \\  "num_attention_heads": 16,
        \\  "num_hidden_layers": 28,
        \\  "num_key_value_heads": 8,
        \\  "rms_norm_eps": 1e-06,
        \\  "rope_theta": 1000000,
        \\  "tie_word_embeddings": true,
        \\  "vocab_size": 151936
        \\}
    ;
    const q3 = try teacher.TeacherConfig.parseConfigJson(allocator, qwen3_json);
    try testing.expect(!q3.has_qkv_bias);
    try testing.expect(q3.has_qk_norm);
    try testing.expectEqual(@as(usize, 128), q3.head_dim);
    try testing.expectEqual(@as(usize, 2048), q3.n_heads * q3.head_dim);
    try testing.expect(q3.n_heads * q3.head_dim != q3.d_model);

    // 3. Llama-3.1-8B with llama3 smooth-step rope_scaling and untied lm_head
    const llama31_json =
        \\{
        \\  "architectures": ["LlamaForCausalLM"],
        \\  "attention_bias": false,
        \\  "hidden_act": "silu",
        \\  "hidden_size": 4096,
        \\  "intermediate_size": 14336,
        \\  "max_position_embeddings": 131072,
        \\  "model_type": "llama",
        \\  "num_attention_heads": 32,
        \\  "num_hidden_layers": 32,
        \\  "num_key_value_heads": 8,
        \\  "rms_norm_eps": 1e-05,
        \\  "rope_theta": 500000.0,
        \\  "rope_scaling": {
        \\    "factor": 8.0,
        \\    "high_freq_factor": 4.0,
        \\    "low_freq_factor": 1.0,
        \\    "original_max_position_embeddings": 8192,
        \\    "rope_type": "llama3"
        \\  },
        \\  "tie_word_embeddings": false,
        \\  "vocab_size": 128256
        \\}
    ;
    const l31 = try teacher.TeacherConfig.parseConfigJson(allocator, llama31_json);
    try testing.expect(!l31.tie_word_embeddings);
    try testing.expectEqual(photon.RopeScalingKind.llama3, l31.rope_scaling.kind);
    try testing.expectApproxEqAbs(@as(f32, 8.0), l31.rope_scaling.factor, 1e-6);
    try testing.expectApproxEqAbs(@as(f32, 1.0), l31.rope_scaling.low_freq_factor, 1e-6);
    try testing.expectApproxEqAbs(@as(f32, 4.0), l31.rope_scaling.high_freq_factor, 1e-6);
    try testing.expectEqual(@as(usize, 8192), l31.rope_scaling.original_max_position_embeddings);

    // Verify exact Llama-3 smooth-step frequency behavior:
    // pair 0 (highest freq) must be unchanged; pair 63 (lowest freq) must be base / 8.0!
    const f_base_0 = photon.ops.ropeInvFreqAt(0, 128, 500000.0, .{});
    const f_l3_0 = photon.ops.ropeInvFreqAt(0, 128, 500000.0, l31.rope_scaling);
    try testing.expectApproxEqAbs(f_base_0, f_l3_0, 1e-7);

    const f_base_last = photon.ops.ropeInvFreqAt(63, 128, 500000.0, .{});
    const f_l3_last = photon.ops.ropeInvFreqAt(63, 128, 500000.0, l31.rope_scaling);
    try testing.expectApproxEqAbs(f_base_last / 8.0, f_l3_last, 1e-10);

    // 4. Linear & YaRN JSON parsing
    const linear_json =
        \\{
        \\  "model_type": "llama", "vocab_size": 1000, "hidden_size": 64, "intermediate_size": 128,
        \\  "num_attention_heads": 4, "num_hidden_layers": 4, "rope_theta": 10000.0,
        \\  "rope_scaling": { "type": "linear", "factor": 4.0 }
        \\}
    ;
    const lin_cfg = try teacher.TeacherConfig.parseConfigJson(allocator, linear_json);
    try testing.expectEqual(photon.RopeScalingKind.linear, lin_cfg.rope_scaling.kind);
    try testing.expectApproxEqAbs(@as(f32, 4.0), lin_cfg.rope_scaling.factor, 1e-6);
    try testing.expectApproxEqAbs(
        photon.ops.ropeInvFreqAt(3, 16, 10000.0, .{}) / 4.0,
        photon.ops.ropeInvFreqAt(3, 16, 10000.0, lin_cfg.rope_scaling),
        1e-7,
    );

    const yarn_json =
        \\{
        \\  "model_type": "qwen2", "vocab_size": 1000, "hidden_size": 64, "intermediate_size": 128,
        \\  "num_attention_heads": 4, "num_hidden_layers": 4, "rope_theta": 1000000.0,
        \\  "rope_scaling": { "rope_type": "yarn", "factor": 4.0, "original_max_position_embeddings": 32768 }
        \\}
    ;
    const yarn_cfg = try teacher.TeacherConfig.parseConfigJson(allocator, yarn_json);
    try testing.expectEqual(photon.RopeScalingKind.yarn, yarn_cfg.rope_scaling.kind);
    try testing.expect(yarn_cfg.rope_scaling.attention_factor > 1.0);
}

test "model_families: CPU-vs-Metal RoPE scaling parity (llama3, linear, yarn) on kernel and MetalTeacherRunner" {
    const allocator = testing.allocator;

    var device = try metal.Device.initDefault();
    defer device.deinit();
    var kernels = try PhotonKernelLib.init(&device);
    defer kernels.deinit();
    var train_kernels = try TrainKernelLib.init(&device);
    defer train_kernels.deinit();

    const live_before = device.accounting.live_buffer_count;
    const scalings = [_]RopeScaling{
        .{ .kind = .linear, .factor = 4.0 },
        .{ .kind = .llama3, .factor = 8.0, .low_freq_factor = 1.0, .high_freq_factor = 4.0, .original_max_position_embeddings = 64 },
        .{ .kind = .yarn, .factor = 4.0, .original_max_position_embeddings = 64, .beta_fast = 32.0, .beta_slow = 1.0, .attention_factor = RopeScaling.computeYarnMscale(4.0, 1.0) },
    };

    // 1. Direct kernel parity at pos_offset=0 and pos_offset=512
    const seq_len: usize = 12;
    const n_heads: usize = 4;
    const head_dim: usize = 16;
    const n_elems = seq_len * n_heads * head_dim;

    for (scalings, 0..) |sc, si| {
        for ([_]usize{ 0, 512 }) |pos_off| {
            var rng = reference.DeterministicRng.init(72000 + si * 10 + pos_off);
            const cpu_buf = try allocator.alloc(f32, n_elems);
            defer allocator.free(cpu_buf);
            for (cpu_buf) |*v| v.* = rng.nextNormal(1.0);

            var gpu_buf = try device.allocShared(n_elems * @sizeOf(f32));
            defer gpu_buf.deinit();
            @memcpy(try gpu_buf.asSliceMut(f32), cpu_buf);

            photon.ops.applyRopeScaledInPlace(cpu_buf, seq_len, n_heads, head_dim, pos_off, 10000.0, sc);

            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            {
                var enc = try cmd.beginComputeEncoder();
                try kernels.encodeRopeScaledInPlace(&enc, BufferSlice.whole(&gpu_buf), seq_len, n_heads, head_dim, pos_off, 10000.0, sc);
                enc.end();
            }
            _ = try PhotonKernelLib.submitAndProfile(&cmd, null, "test_rope_scaled");

            const err = maxAbsDiff(cpu_buf, try gpu_buf.asSliceConst(f32));
            try testing.expect(err <= 1e-5);
        }

        // 2. Full Teacher CPU vs MetalTeacherRunner parity with scaled RoPE
        const t_cfg = teacher.TeacherConfig{
            .vocab_size = 48,
            .d_model = 32,
            .d_ff = 64,
            .n_heads = 4,
            .n_kv_heads = 2,
            .head_dim = 16, // explicit head_dim != D/H
            .n_layers = 4,
            .rope_theta = 50000.0,
            .rope_scaling = sc,
            .norm_eps = 1e-5,
            .tie_word_embeddings = false,
            .has_qkv_bias = (si == 0),
            .has_qk_norm = (si == 2),
        };
        var tw = try makeCustomTeacher(allocator, t_cfg, 73000 + si);
        defer tw.deinit();

        const toks = [_]u32{ 1, 7, 13, 29, 4, 19, 31, 8 };
        const cpu_logits = try allocator.alloc(f32, toks.len * t_cfg.vocab_size);
        defer allocator.free(cpu_logits);
        try teacher.forwardLogits(allocator, &tw, &toks, cpu_logits, 2);

        var tr = try metal_distill.MetalTeacherRunner.init(allocator, &device, &train_kernels, &kernels, null, &tw);
        defer tr.deinit();
        const gpu_logits = try tr.forwardBatchLogits(&.{&toks});

        const err = maxAbsDiff(cpu_logits, gpu_logits.data);
        try testing.expect(err <= PARITY_TOL);
    }

    try testing.expectEqual(live_before, device.accounting.live_buffer_count);
}

test "model_families: untied lm_head end-to-end across Teacher, MetalTeacherRunner, Converter, and RFRT" {
    const allocator = testing.allocator;

    var device = try metal.Device.initDefault();
    defer device.deinit();
    var kernels = try PhotonKernelLib.init(&device);
    defer kernels.deinit();
    var train_kernels = try TrainKernelLib.init(&device);
    defer train_kernels.deinit();
    const live_before = device.accounting.live_buffer_count;

    const t_cfg = teacher.TeacherConfig{
        .vocab_size = 64,
        .d_model = 32,
        .d_ff = 64,
        .n_heads = 4,
        .n_kv_heads = 2,
        .head_dim = 16, // d_q = 64 != d_model = 32
        .n_layers = 4,
        .rope_theta = 100000.0,
        .norm_eps = 1e-6,
        .tie_word_embeddings = false,
        .has_qkv_bias = true,
        .has_qk_norm = true,
    };
    var tw = try makeCustomTeacher(allocator, t_cfg, 74001);
    defer tw.deinit();
    try testing.expect(tw.lm_head != null);
    try testing.expectEqual(t_cfg.totalParams(), tw.totalParams());

    // Confirm embed_tokens != lm_head
    const emb_s = try tw.embed_tokens.asSliceConst(f32);
    const lmh_s = try tw.lm_head.?.asSliceConst(f32);
    try testing.expect(maxAbsDiff(emb_s, lmh_s) > 0.1);

    // CPU vs MetalTeacherRunner parity with untied lm_head + QKV bias + QK norm + d_q > D
    const toks = [_]u32{ 2, 11, 23, 37, 5, 41, 17, 9 };
    const cpu_logits = try allocator.alloc(f32, toks.len * t_cfg.vocab_size);
    defer allocator.free(cpu_logits);
    try teacher.forwardLogits(allocator, &tw, &toks, cpu_logits, 2);

    {
        var tr = try metal_distill.MetalTeacherRunner.init(allocator, &device, &train_kernels, &kernels, null, &tw);
        defer tr.deinit();
        const gpu_logits = try tr.forwardBatchLogits(&.{&toks});
        try testing.expect(maxAbsDiff(cpu_logits, gpu_logits.data) <= PARITY_TOL);
    }

    // Convert untied teacher -> PHOTON and confirm dec_embed == teacher.embed_tokens and lm_head == teacher.lm_head
    const target_cfg = try conv_init.buildL2TargetConfig(t_cfg, 1, 2, 2, 2, 2);
    try testing.expect(target_cfg.has_qkv_bias);
    try testing.expect(target_cfg.has_qk_norm);
    try testing.expectEqual(@as(usize, 16), target_cfg.head_dim);

    var pw = try conv_init.initPhotonFromTeacher(allocator, &tw, target_cfg, .{
        .seed = 42,
        .use_svd_enc_embed = false,
        .layer_map_mode = .unet,
    });
    defer pw.deinit();
    try testing.expectEqualSlices(f32, emb_s, try pw.dec_embed.asSliceConst(f32));
    try testing.expectEqualSlices(f32, lmh_s, try pw.lm_head.asSliceConst(f32));

    // Round-trip through RFRT v1 and verify untied lm_head survives bit-identically
    const rfrt_bytes = try gen.saveWeightsToBytes(allocator, &pw, .{ .provenance_seed = 42, .max_seq_len = 256 });
    defer allocator.free(rfrt_bytes);
    var reader = try model.CheckpointReader.openBorrowed(allocator, rfrt_bytes);
    defer reader.deinit();
    try testing.expectEqual(model.FLAG_HAS_QKV_BIAS | model.FLAG_HAS_QK_NORM, reader.flags());
    var loaded = try gen.loadWeightsFromReader(allocator, &reader);
    defer loaded.deinit();
    try testing.expectEqualSlices(f32, emb_s, try loaded.weights.dec_embed.asSliceConst(f32));
    try testing.expectEqualSlices(f32, lmh_s, try loaded.weights.lm_head.asSliceConst(f32));

    try testing.expectEqual(live_before, device.accounting.live_buffer_count);
}

test "model_families: CPU-vs-Metal RecGen, i8-nax16, kv-i8, and batched_nax parity for QKV-bias, QK-norm, and explicit head_dim" {
    const allocator = testing.allocator;

    var device = try metal.Device.initDefault();
    defer device.deinit();
    var kernels = try PhotonKernelLib.init(&device);
    defer kernels.deinit();
    var int8 = try Int8KernelLib.init(&device);
    defer int8.deinit();

    const live_before = device.accounting.live_buffer_count;

    const Case = struct {
        cfg: PhotonConfig,
        seed: u64,
    };
    const cases = [_]Case{
        .{ .cfg = makeFamilyPhotonConfig(.{ .has_qkv_bias = true }), .seed = 75001 },
        .{ .cfg = makeFamilyPhotonConfig(.{ .has_qk_norm = true }), .seed = 75002 },
        .{ .cfg = makeFamilyPhotonConfig(.{ .d_model = 32, .d_0_enc = 16, .n_heads = 4, .n_kv_heads = 2, .head_dim = 16 }), .seed = 75003 },
        .{ .cfg = makeFamilyPhotonConfig(.{ .d_model = 64, .d_0_enc = 32, .d_ff = 128, .n_heads = 2, .n_kv_heads = 1, .head_dim = 16 }), .seed = 75004 },
        .{ .cfg = makeFamilyPhotonConfig(.{ .d_model = 32, .d_0_enc = 16, .n_heads = 4, .n_kv_heads = 2, .head_dim = 16, .has_qkv_bias = true, .has_qk_norm = true }), .seed = 75005 },
    };

    const prompt_a = [_]u32{ 3, 11, 25, 42, 7, 19 };
    const prompt_b = [_]u32{ 5, 17, 29, 31, 2 };
    const gen_steps: usize = 8;

    for (cases) |tc| {
        var cpu_w = try reference.initSyntheticWeights(allocator, tc.cfg, tc.seed);
        defer cpu_w.deinit();

        // 1. Exact FP32 CPU vs Metal RecGen parity
        var gpu_w_f32 = try MetalPhotonWeights.uploadFromPhotonWeights(allocator, &device, &cpu_w, .{});
        defer gpu_w_f32.deinit();

        const sess_cfg = gen.SessionConfig{
            .mode = .rec_gen,
            .max_context_tokens = 64,
            .ignore_eos = true,
            .sampling = .{ .mode = .greedy },
        };
        var cpu_sess = try GenerationSession.init(allocator, &cpu_w, sess_cfg);
        defer cpu_sess.deinit();
        var gpu_sess = try MetalSession.init(allocator, &device, &kernels, &gpu_w_f32, sess_cfg);
        defer gpu_sess.deinit();

        try gen.runPrefill(&cpu_sess, &prompt_a);
        try gpu_sess.prefill(&prompt_a);
        try testing.expect(maxAbsDiff(try cpu_sess.nextLogits(), try gpu_sess.nextLogits()) <= PARITY_TOL);

        var cpu_res = try gen.generate(allocator, &cpu_sess, .{ .max_new_tokens = gen_steps, .capture_pre_sample_logits = true });
        defer cpu_res.deinit();
        var gpu_res = try gpu_sess.generate(allocator, .{ .max_new_tokens = gen_steps, .capture_pre_sample_logits = true });
        defer gpu_res.deinit();

        try testing.expectEqualSlices(u32, cpu_res.tokens, gpu_res.tokens);
        try testing.expect(maxAbsDiff(cpu_res.pre_sample_logits.?, gpu_res.pre_sample_logits.?) <= PARITY_TOL);
        try testing.expectEqual(@as(u64, 0), gpu_sess.counters.enc_decode_invocations[0]);

        // 2. i8-nax16 + kv-i8 solo & batched_nax multi-session parity
        var gpu_w_i8 = try MetalPhotonWeights.uploadFromPhotonWeights(allocator, &device, &cpu_w, .{ .precision = .i8_row_f16 });
        defer gpu_w_i8.deinit();

        var solo_a_toks: []u32 = &.{};
        var solo_a_logits: []f32 = &.{};
        {
            var s_i8 = try MetalSession.initWithKvPrecision(allocator, &device, &kernels, &int8, &gpu_w_i8, sess_cfg, .i8);
            defer s_i8.deinit();
            try s_i8.prefill(&prompt_a);
            const r_i8 = try s_i8.generate(allocator, .{ .max_new_tokens = gen_steps, .capture_pre_sample_logits = true });
            solo_a_toks = r_i8.tokens;
            solo_a_logits = r_i8.pre_sample_logits.?;
            try testing.expectEqual(@as(u64, 0), s_i8.counters.enc_decode_invocations[0]);
        }
        defer allocator.free(solo_a_toks);
        defer allocator.free(solo_a_logits);

        for (solo_a_logits) |v| try testing.expect(std.math.isFinite(v));

        var scheduler = try ConcurrentScheduler.init(allocator, &device, &kernels, &gpu_w_i8, .{
            .max_concurrency = 2,
            .execution_mode = .batched_nax,
            .kv_precision = .i8,
            .borrowed_int8_kernels = &int8,
        });
        defer scheduler.deinit();

        const id_a = try scheduler.submit(.{
            .prompt = &prompt_a,
            .max_new_tokens = gen_steps,
            .session_config = sess_cfg,
            .capture_pre_sample_logits = true,
        });
        _ = try scheduler.submit(.{
            .prompt = &prompt_b,
            .max_new_tokens = gen_steps,
            .session_config = sess_cfg,
        });
        const metrics = try scheduler.runAll();
        try testing.expectEqual(@as(u64, 2), metrics.total_requests_completed);

        const batch_a_toks = try scheduler.requestTokens(id_a);
        const batch_a_logits = (try scheduler.requestCapturedLogits(id_a)).?;
        try testing.expectEqualSlices(u32, solo_a_toks, batch_a_toks);
        try testing.expect(maxAbsDiff(solo_a_logits, batch_a_logits) <= 2e-3);
    }

    try testing.expectEqual(live_before, device.accounting.live_buffer_count);
}

test "model_families: finite-difference backward gradient check for q/k/v_bias, q_norm/k_norm, and d_q != d_model in metal_distill" {
    const allocator = testing.allocator;

    var device = try metal.Device.initDefault();
    defer device.deinit();
    var kernels = try PhotonKernelLib.init(&device);
    defer kernels.deinit();
    var train_kernels = try TrainKernelLib.init(&device);
    defer train_kernels.deinit();

    const live_before = device.accounting.live_buffer_count;

    // Combined QKV-bias + QK-RMSNorm + d_q (64) != d_model (32)
    const cfg = makeFamilyPhotonConfig(.{
        .d_model = 32,
        .d_0_enc = 16,
        .d_ff = 48,
        .n_heads = 4,
        .n_kv_heads = 2,
        .head_dim = 16,
        .n_layers = 1,
        .has_qkv_bias = true,
        .has_qk_norm = true,
    });
    var w = try reference.initSyntheticWeights(allocator, cfg, 76001);
    defer w.deinit();

    var all_grads = try PhotonWeights.allocZeroed(allocator, cfg);
    defer all_grads.deinit();

    const mask = calibrate.TrainableMask.phase2FullBackbone(&cfg, true);
    const tokens = [_]u32{ 3, 14, 27, 9, 41, 5, 18, 33 };
    const loss_cfg = calibrate.DistillLossConfig{
        .lambda_ce = 1.0,
        .lambda_kl = 0.0,
        .temperature = 1.0,
        .loss_cfg = .{ .alpha = 0.25, .stop_grad_target = false },
    };

    _ = try metal_distill.photonForwardBackwardDistillMetal(
        allocator,
        &device,
        &train_kernels,
        &kernels,
        &w,
        &mask,
        &all_grads,
        &tokens,
        null,
        null,
        0,
        loss_cfg,
        1.0,
    );

    // Central finite-difference check on dec[1].l0.{q_bias, k_bias, v_bias, q_norm, k_norm, w_q, w_o}
    const evalLoss = struct {
        fn run(
            alloc: std.mem.Allocator,
            dev: *metal.Device,
            tk: *const TrainKernelLib,
            pk: *const PhotonKernelLib,
            weights: *const PhotonWeights,
            m: *const calibrate.TrainableMask,
            toks: []const u32,
            lc: calibrate.DistillLossConfig,
        ) !f64 {
            var eng = try metal_distill.MetalDistillEngine.initWithPrecision(alloc, dev, tk, pk, null, weights.config, .f32);
            defer eng.deinit();
            try eng.uploadWeights(weights);
            const batch = [_][]const u32{toks};
            const res = try eng.forwardBackwardBatchDistill(&batch, m, .none, lc, 1.0, false);
            return res.token_nll + @as(f64, lc.loss_cfg.alpha) * res.rec_loss;
        }
    }.run;

    const eps: f32 = 1e-3;
    const dec_l0 = &w.levels[0].decoder.layers[0];
    const g_l0 = &all_grads.levels[0].decoder.layers[0];
    const enc_l0 = &w.levels[0].encoder.layers[0];
    const ge_l0 = &all_grads.levels[0].encoder.layers[0];

    const probes = [_]struct { param: []f32, grad: []const f32, idx: usize }{
        .{ .param = try dec_l0.q_bias.?.asSliceMut(f32), .grad = try g_l0.q_bias.?.asSliceConst(f32), .idx = 3 },
        .{ .param = try dec_l0.k_bias.?.asSliceMut(f32), .grad = try g_l0.k_bias.?.asSliceConst(f32), .idx = 5 },
        .{ .param = try dec_l0.v_bias.?.asSliceMut(f32), .grad = try g_l0.v_bias.?.asSliceConst(f32), .idx = 7 },
        .{ .param = try dec_l0.q_norm.?.asSliceMut(f32), .grad = try g_l0.q_norm.?.asSliceConst(f32), .idx = 4 },
        .{ .param = try dec_l0.k_norm.?.asSliceMut(f32), .grad = try g_l0.k_norm.?.asSliceConst(f32), .idx = 6 },
        .{ .param = try dec_l0.w_q.asSliceMut(f32), .grad = try g_l0.w_q.asSliceConst(f32), .idx = 19 },
        .{ .param = try dec_l0.w_o.asSliceMut(f32), .grad = try g_l0.w_o.asSliceConst(f32), .idx = 23 },
        .{ .param = try enc_l0.q_bias.?.asSliceMut(f32), .grad = try ge_l0.q_bias.?.asSliceConst(f32), .idx = 2 },
        .{ .param = try enc_l0.q_norm.?.asSliceMut(f32), .grad = try ge_l0.q_norm.?.asSliceConst(f32), .idx = 5 },
    };

    for (probes) |pr| {
        const orig = pr.param[pr.idx];
        pr.param[pr.idx] = orig + eps;
        const lp = try evalLoss(allocator, &device, &train_kernels, &kernels, &w, &mask, &tokens, loss_cfg);
        pr.param[pr.idx] = orig - eps;
        const lm = try evalLoss(allocator, &device, &train_kernels, &kernels, &w, &mask, &tokens, loss_cfg);
        pr.param[pr.idx] = orig;

        const fd = (lp - lm) / (2.0 * @as(f64, eps));
        const analytic = @as(f64, pr.grad[pr.idx]);
        const diff = @abs(fd - analytic);
        const tol = 2e-3 + 2e-2 * @max(@abs(fd), @abs(analytic));
        try testing.expect(diff <= tol);
    }

    try testing.expectEqual(live_before, device.accounting.live_buffer_count);
}

test "model_families: freeze-backbone memory pruning and chunked vocabulary CE/KL loss exactness" {
    const allocator = testing.allocator;

    var device = try metal.Device.initDefault();
    defer device.deinit();
    var kernels = try PhotonKernelLib.init(&device);
    defer kernels.deinit();
    var train_kernels = try TrainKernelLib.init(&device);
    defer train_kernels.deinit();

    const live_before = device.accounting.live_buffer_count;

    const cfg = makeFamilyPhotonConfig(.{
        .d_model = 32,
        .d_0_enc = 16,
        .d_ff = 64,
        .n_heads = 4,
        .n_kv_heads = 2,
        .head_dim = 16,
        .n_layers = 2,
        .has_qkv_bias = true,
        .has_qk_norm = true,
    });
    var w = try reference.initSyntheticWeights(allocator, cfg, 77001);
    defer w.deinit();

    // 1. Freeze-backbone memory pruning check (BF16-NAX if supported, else F32)
    const freeze_mask = calibrate.TrainableMask.armBAdaptersOnly(&cfg);
    {
        var full_eng = try metal_distill.MetalDistillEngine.initWithPrecision(allocator, &device, &train_kernels, &kernels, null, cfg, .bf16_nax);
        defer full_eng.deinit();
        var masked_eng = try metal_distill.MetalDistillEngine.initWithPrecisionAndMask(allocator, &device, &train_kernels, &kernels, null, cfg, .bf16_nax, &freeze_mask);
        defer masked_eng.deinit();

        const full_ms = full_eng.paramMemoryStats();
        const mask_ms = masked_eng.paramMemoryStats();
        try testing.expect(mask_ms.grad_bytes < full_ms.grad_bytes);
        if (masked_eng.precision == .bf16_nax) {
            try testing.expect(mask_ms.param_bytes < full_ms.param_bytes);
        }
        try testing.expect(mask_ms.totalBytes() < full_ms.totalBytes());
    }

    // 2. Smoke run calibratePhotonMetal with frozen backbone & verify 0.0 delta on all frozen backbone weights
    {
        var w_train = try w.clone(allocator);
        defer w_train.deinit();
        const win0 = [_]u32{ 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41, 45, 49, 53, 57, 61 };
        const win1 = [_]u32{ 2, 6, 10, 14, 18, 22, 26, 30, 34, 38, 42, 46, 50, 54, 58, 62 };
        const windows = [_][]const u32{ &win0, &win1 };

        const summary = try metal_distill.calibratePhotonMetal(
            allocator,
            &device,
            &train_kernels,
            &kernels,
            null,
            &w_train,
            freeze_mask,
            &windows,
            null,
            null,
            &windows,
            .{
                .steps = 3,
                .batch_size = 2,
                .adapter_lr = 1e-3,
                .min_lr = 1e-4,
                .log_every = 0,
                .eval_every = 0,
                .precision = .bf16_nax,
                .distill = .{ .lambda_ce = 1.0, .lambda_kl = 0.0, .temperature = 1.0 },
            },
            null,
        );
        try testing.expectEqual(@as(usize, 3), summary.steps_run);
        try testing.expect(std.math.isFinite(summary.final_step_nll));

        // Frozen backbone layers (including q/k/v_bias and q/k_norm) must be bit-identical!
        for (w.levels, w_train.levels) |*bl, *al| {
            for (bl.encoder.layers, al.encoder.layers) |*b_lay, *a_lay| {
                try testing.expectEqualSlices(f32, try b_lay.w_q.asSliceConst(f32), try a_lay.w_q.asSliceConst(f32));
                try testing.expectEqualSlices(f32, try b_lay.q_bias.?.asSliceConst(f32), try a_lay.q_bias.?.asSliceConst(f32));
                try testing.expectEqualSlices(f32, try b_lay.q_norm.?.asSliceConst(f32), try a_lay.q_norm.?.asSliceConst(f32));
            }
            for (bl.decoder.layers, al.decoder.layers) |*b_lay, *a_lay| {
                try testing.expectEqualSlices(f32, try b_lay.w_o.asSliceConst(f32), try a_lay.w_o.asSliceConst(f32));
                try testing.expectEqualSlices(f32, try b_lay.k_bias.?.asSliceConst(f32), try a_lay.k_bias.?.asSliceConst(f32));
                try testing.expectEqualSlices(f32, try b_lay.k_norm.?.asSliceConst(f32), try a_lay.k_norm.?.asSliceConst(f32));
            }
        }
        // Trainable converter weights must have actually moved!
        try testing.expect(maxAbsDiff(
            try w.levels[0].converter.weight.asSliceConst(f32),
            try w_train.levels[0].converter.weight.asSliceConst(f32),
        ) > 0.0);
    }

    // 3. Chunked vocabulary CE/KL loss exactness vs unchunked + bounded logit buffer verification
    {
        const full_mask = calibrate.TrainableMask.phase2FullBackbone(&cfg, true);
        const win0 = [_]u32{ 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41, 45, 49, 53, 57, 61 };
        const win1 = [_]u32{ 2, 6, 10, 14, 18, 22, 26, 30, 34, 38, 42, 46, 50, 54, 58, 62 };
        const batch = [_][]const u32{ &win0, &win1 };
        const d_cfg = calibrate.DistillLossConfig{
            .lambda_ce = 0.5,
            .lambda_kl = 0.5,
            .temperature = 2.0,
            .loss_cfg = .{ .alpha = 0.25, .stop_grad_target = true },
        };

        // Create a matching teacher for full-vocab online KL check
        const t_cfg = teacher.TeacherConfig{
            .vocab_size = cfg.vocab_size,
            .d_model = cfg.d_model,
            .d_ff = cfg.d_ff,
            .n_heads = cfg.n_heads,
            .n_kv_heads = cfg.n_kv_heads,
            .head_dim = cfg.head_dim,
            .n_layers = 4,
            .has_qkv_bias = true,
            .has_qk_norm = true,
        };
        var tw = try makeCustomTeacher(allocator, t_cfg, 77009);
        defer tw.deinit();
        var tr = try metal_distill.MetalTeacherRunner.init(allocator, &device, &train_kernels, &kernels, null, &tw);
        defer tr.deinit();
        const t_logits = try tr.forwardBatchLogits(&batch);

        var eng_full = try metal_distill.MetalDistillEngine.initWithPrecision(allocator, &device, &train_kernels, &kernels, null, cfg, .f32);
        defer eng_full.deinit();
        try eng_full.uploadWeights(&w);
        eng_full.params.zeroAllGrads();
        const res_full = try eng_full.forwardBackwardBatchDistillEx(
            &batch,
            &full_mask,
            .{ .online_teacher_logits = t_logits.slice },
            d_cfg,
            0.5,
            true,
            .{ .logit_chunk_rows = 0, .retain_full_logits = true },
        );
        var g_full = try PhotonWeights.allocZeroed(allocator, cfg);
        defer g_full.deinit();
        try eng_full.params.downloadAllGrads(&g_full);

        var eng_chunk = try metal_distill.MetalDistillEngine.initWithPrecision(allocator, &device, &train_kernels, &kernels, null, cfg, .f32);
        defer eng_chunk.deinit();
        try eng_chunk.uploadWeights(&w);
        eng_chunk.params.zeroAllGrads();
        const res_chunk = try eng_chunk.forwardBackwardBatchDistillEx(
            &batch,
            &full_mask,
            .{ .online_teacher_logits = t_logits.slice },
            d_cfg,
            0.5,
            true,
            .{ .logit_chunk_rows = 5 }, // non-dividing chunk size over 32 rows (5+5+5+5+5+5+2)
        );
        var g_chunk = try PhotonWeights.allocZeroed(allocator, cfg);
        defer g_chunk.deinit();
        try eng_chunk.params.downloadAllGrads(&g_chunk);

        try testing.expectEqual(@as(usize, 32), eng_full.last_logit_alloc_rows);
        try testing.expectEqual(@as(usize, 5), eng_chunk.last_logit_alloc_rows);
        try testing.expect(eng_chunk.act_arena.capacity < eng_full.act_arena.capacity);
        try testing.expect(@abs(res_full.token_nll - res_chunk.token_nll) <= 1e-5);
        try testing.expect(@abs(res_full.kl_loss - res_chunk.kl_loss) <= 1e-5);
        try testing.expect(@abs(res_full.rec_loss - res_chunk.rec_loss) <= 1e-5);
        try testing.expect(maxAbsDiff(try g_full.lm_head.asSliceConst(f32), try g_chunk.lm_head.asSliceConst(f32)) <= 1e-5);
        try testing.expect(maxAbsDiff(try g_full.dec_embed.asSliceConst(f32), try g_chunk.dec_embed.asSliceConst(f32)) <= 1e-5);
        try testing.expect(maxAbsDiff(
            try g_full.levels[0].decoder.layers[0].q_bias.?.asSliceConst(f32),
            try g_chunk.levels[0].decoder.layers[0].q_bias.?.asSliceConst(f32),
        ) <= 1e-5);
        try testing.expect(maxAbsDiff(
            try g_full.levels[0].decoder.layers[0].q_norm.?.asSliceConst(f32),
            try g_chunk.levels[0].decoder.layers[0].q_norm.?.asSliceConst(f32),
        ) <= 1e-5);
    }

    try testing.expectEqual(live_before, device.accounting.live_buffer_count);
}

test "model_families: freeze-backbone bf16-nax JEPA EMA lower-encoder parity (frozen encoder + frozen chunker)" {
    const allocator = testing.allocator;

    var device = try metal.Device.initDefault();
    defer device.deinit();
    var kernels = try PhotonKernelLib.init(&device);
    defer kernels.deinit();
    var train_kernels = try TrainKernelLib.init(&device);
    defer train_kernels.deinit();

    const live_before = device.accounting.live_buffer_count;

    // L=2 with non-concat rmsnorm_linear chunker at level 0 so EmaLowerEncoder runs both chunker and encoder.
    const cfg = try PhotonConfig.initLevels(&.{ 2, 2 }, &.{ 1, 1 }, .{
        .vocab_size = 64,
        .d_0_enc = 32,
        .d_model = 32,
        .d_ff = 64,
        .n_heads = 4,
        .n_kv_heads = 2,
        .head_dim = 16,
        .n_layers = 2,
        .level1_chunker_type = .rmsnorm_linear,
        .chunker_type = .rmsnorm_linear,
        .has_qkv_bias = true,
        .has_qk_norm = true,
    });
    try testing.expectEqual(photon.ChunkerType.rmsnorm_linear, cfg.chunkerTypeAt(0));
    var w = try reference.initSyntheticWeights(allocator, cfg, 77055);
    defer w.deinit();

    const win0 = [_]u32{ 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41, 45, 49, 53, 57, 61 };
    const win1 = [_]u32{ 2, 6, 10, 14, 18, 22, 26, 30, 34, 38, 42, 46, 50, 54, 58, 62 };
    const batch = [_][]const u32{ &win0, &win1 };

    const jepa_cfg = calibrate.DistillLossConfig{
        .lambda_ce = 1.0,
        .lambda_kl = 0.0,
        .temperature = 1.0,
        .loss_cfg = .{
            .alpha = 0.5,
            .stop_grad_target = true,
            .rec_loss_mode = .jepa_smooth_l1,
            .rec_ema_decay = 0.996,
        },
    };

    const full_mask = calibrate.TrainableMask.phase2FullBackbone(&cfg, true);
    const freeze_backbone_mask = calibrate.TrainableMask.armBAdaptersOnly(&cfg);
    var freeze_with_chunker_mask = freeze_backbone_mask;
    freeze_with_chunker_mask.chunker[0] = false; // also freeze non-concat lower-level chunker

    {
        // Reference unmasked BF16-NAX engine with JEPA EMA lower encoder
        var eng_full = try metal_distill.MetalDistillEngine.initWithPrecision(allocator, &device, &train_kernels, &kernels, null, cfg, .bf16_nax);
        defer eng_full.deinit();
        try eng_full.uploadWeights(&w);
        try eng_full.initEmaLowerEncoder();
        eng_full.params.zeroAllGrads();
        const res_full = try eng_full.forwardBackwardBatchDistillEx(&batch, &full_mask, .none, jepa_cfg, 1.0, true, .{ .use_ema_target = true });

        // Masked engine 1: --freeze-backbone (frozen lower encoder 2D weights omitted from FP32)
        var eng_fb = try metal_distill.MetalDistillEngine.initWithPrecisionAndMask(allocator, &device, &train_kernels, &kernels, null, cfg, .bf16_nax, &freeze_backbone_mask);
        defer eng_fb.deinit();
        try eng_fb.uploadWeights(&w);
        var full_rows: [win0.len * 32]f32 = undefined;
        var frozen_rows: [win0.len * 32]f32 = undefined;
        try eng_full.params.embedLookupDec(&win0, &full_rows);
        try eng_fb.params.embedLookupDec(&win0, &frozen_rows);
        try testing.expectEqualSlices(f32, &full_rows, &frozen_rows);
        try testing.expectEqualSlices(f32, try w.dec_embed.asSliceConst(f32), eng_full.params.w.dec_embed.data);
        try eng_fb.initEmaLowerEncoder();
        eng_fb.params.zeroAllGrads();
        const res_fb = try eng_fb.forwardBackwardBatchDistillEx(&batch, &freeze_backbone_mask, .none, jepa_cfg, 1.0, true, .{ .use_ema_target = true });

        try testing.expect(res_full.rec_loss > 0.0);
        try testing.expect(@abs(res_full.rec_loss - res_fb.rec_loss) <= 1e-5);
        try testing.expect(@abs(res_full.token_nll - res_fb.token_nll) <= 1e-5);

        // Update EMA on both (weights unchanged) and confirm frozen BF16 EMA weights remain exact!
        try eng_full.updateEmaLowerEncoder(0.996);
        try eng_fb.updateEmaLowerEncoder(0.996);
        eng_full.params.zeroAllGrads();
        eng_fb.params.zeroAllGrads();
        const res_full2 = try eng_full.forwardBackwardBatchDistillEx(&batch, &full_mask, .none, jepa_cfg, 1.0, true, .{ .use_ema_target = true });
        const res_fb2 = try eng_fb.forwardBackwardBatchDistillEx(&batch, &freeze_backbone_mask, .none, jepa_cfg, 1.0, true, .{ .use_ema_target = true });
        try testing.expect(@abs(res_full2.rec_loss - res_fb2.rec_loss) <= 1e-5);

        // Masked engine 2: both lower encoder AND non-concat lower chunker frozen (no panic/OOB in init/update!)
        var eng_fc = try metal_distill.MetalDistillEngine.initWithPrecisionAndMask(allocator, &device, &train_kernels, &kernels, null, cfg, .bf16_nax, &freeze_with_chunker_mask);
        defer eng_fc.deinit();
        try eng_fc.uploadWeights(&w);
        try eng_fc.initEmaLowerEncoder();
        eng_fc.params.zeroAllGrads();
        const res_fc = try eng_fc.forwardBackwardBatchDistillEx(&batch, &freeze_with_chunker_mask, .none, jepa_cfg, 1.0, true, .{ .use_ema_target = true });
        try testing.expect(@abs(res_full.rec_loss - res_fc.rec_loss) <= 1e-5);
        try eng_fc.updateEmaLowerEncoder(0.996);
        eng_fc.params.zeroAllGrads();
        const res_fc2 = try eng_fc.forwardBackwardBatchDistillEx(&batch, &freeze_with_chunker_mask, .none, jepa_cfg, 1.0, true, .{ .use_ema_target = true });
        try testing.expect(@abs(res_full2.rec_loss - res_fc2.rec_loss) <= 1e-5);
    }

    // End-to-end calibratePhotonMetal with default JEPA EMA + frozen encoder + frozen lower chunker
    var w_train = try w.clone(allocator);
    defer w_train.deinit();
    const summary = try metal_distill.calibratePhotonMetal(
        allocator,
        &device,
        &train_kernels,
        &kernels,
        null,
        &w_train,
        freeze_with_chunker_mask,
        &batch,
        null,
        null,
        &batch,
        .{
            .steps = 3,
            .batch_size = 2,
            .adapter_lr = 1e-3,
            .min_lr = 1e-4,
            .log_every = 0,
            .eval_every = 0,
            .precision = .bf16_nax,
            .distill = jepa_cfg,
        },
        null,
    );
    try testing.expectEqual(@as(usize, 3), summary.steps_run);
    try testing.expect(std.math.isFinite(summary.final_step_nll));
    try testing.expectEqualSlices(
        f32,
        try w.levels[0].chunker.rmsnorm_linear.proj_weight.asSliceConst(f32),
        try w_train.levels[0].chunker.rmsnorm_linear.proj_weight.asSliceConst(f32),
    );
    try testing.expectEqualSlices(
        f32,
        try w.levels[0].encoder.layers[0].w_q.asSliceConst(f32),
        try w_train.levels[0].encoder.layers[0].w_q.asSliceConst(f32),
    );

    try testing.expectEqual(live_before, device.accounting.live_buffer_count);
}
