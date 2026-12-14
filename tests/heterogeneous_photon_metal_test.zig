const std = @import("std");
const testing = std.testing;
const refract = @import("refract");

const core = refract.core;
const photon = refract.photon;
const model = refract.model;
const generation = refract.generation;
const metal = refract.metal;
const cli = refract.cli;
const serve = refract.serve;
const Io = std.Io;

const PhotonConfig = photon.PhotonConfig;
const GenerationSession = generation.GenerationSession;
const GenerationCounters = generation.GenerationCounters;
const GenerationMode = generation.GenerationMode;
const MetalPhotonWeights = metal.MetalPhotonWeights;
const MetalSession = metal.MetalSession;
const PhotonKernelLib = metal.PhotonKernelLib;
const Int8KernelLib = metal.int8_kernels.Int8KernelLib;

const FP32_PARITY_TOL: f64 = 1e-3;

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

fn cosineSimilarityF32(a: []const f32, b: []const f32) f64 {
    std.debug.assert(a.len == b.len and a.len > 0);
    var dot: f64 = 0.0;
    var na: f64 = 0.0;
    var nb: f64 = 0.0;
    for (a, b) |av, bv| {
        if (!std.math.isFinite(av) or !std.math.isFinite(bv)) return -1.0;
        const af: f64 = av;
        const bf: f64 = bv;
        dot += af * bf;
        na += af * af;
        nb += bf * bf;
    }
    const denom = @max(@sqrt(na) * @sqrt(nb), 1e-12);
    return dot / denom;
}

fn expectCountersEqual(expected: GenerationCounters, actual: GenerationCounters) !void {
    try testing.expectEqualSlices(u64, &expected.encoder_invocations, &actual.encoder_invocations);
    try testing.expectEqualSlices(u64, &expected.enc_prefill_invocations, &actual.enc_prefill_invocations);
    try testing.expectEqualSlices(u64, &expected.enc_decode_invocations, &actual.enc_decode_invocations);
    try testing.expectEqualSlices(u64, &expected.chunker_invocations, &actual.chunker_invocations);
    try testing.expectEqualSlices(u64, &expected.chunker_prefill_invocations, &actual.chunker_prefill_invocations);
    try testing.expectEqualSlices(u64, &expected.chunker_decode_invocations, &actual.chunker_decode_invocations);
    try testing.expectEqualSlices(u64, &expected.converter_invocations, &actual.converter_invocations);
    try testing.expectEqualSlices(u64, &expected.decoder_local_steps, &actual.decoder_local_steps);
    try testing.expectEqualSlices(u64, &expected.cache_updates, &actual.cache_updates);
    try testing.expectEqualSlices(u64, &expected.dec_kv_resets, &actual.dec_kv_resets);
    try testing.expectEqual(expected.tokens_ingested, actual.tokens_ingested);
    try testing.expectEqual(expected.tokens_prefilled, actual.tokens_prefilled);
    try testing.expectEqual(expected.tokens_emitted, actual.tokens_emitted);
    try testing.expectEqual(expected.eos_hit, actual.eos_hit);
    try testing.expectEqual(expected.recgen_bottleneck_updates, actual.recgen_bottleneck_updates);
}

fn fillTensorDeterministic(rng: std.Random, t: *core.HostTensor, scale: f32) void {
    const slice = t.asSliceMut(f32) catch unreachable;
    for (slice) |*v| {
        v.* = (rng.float(f32) * 2.0 - 1.0) * scale;
    }
}

fn fillTensorConst(t: *core.HostTensor, val: f32) void {
    const slice = t.asSliceMut(f32) catch unreachable;
    @memset(slice, val);
}

fn initDeterministicHeteroWeights(
    allocator: std.mem.Allocator,
    cfg: PhotonConfig,
    seed: u64,
    weight_scale: f32,
) !photon.PhotonWeights {
    var w = try photon.PhotonWeights.allocZeroed(allocator, cfg);
    errdefer w.deinit();
    w.is_synthetic_fixture = true;

    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();

    fillTensorDeterministic(rng, &w.enc_embed, 0.25);
    fillTensorDeterministic(rng, &w.dec_embed, 0.25);
    fillTensorDeterministic(rng, &w.lm_head, weight_scale);
    if (w.start_latent) |*sl| fillTensorDeterministic(rng, sl, 0.25);
    fillTensorDeterministic(rng, &w.indexer_w_q, weight_scale);
    fillTensorDeterministic(rng, &w.indexer_w_k, weight_scale);
    fillTensorConst(&w.indexer_w_head, 1.0 / @as(f32, @floatFromInt(cfg.lightning_indexer_heads)));

    for (w.levels) |*lvl| {
        switch (lvl.chunker) {
            .concat => {},
            .rmsnorm_linear => |*cw| {
                fillTensorConst(&cw.norm_weight, 1.0);
                fillTensorDeterministic(rng, &cw.proj_weight, weight_scale);
                fillTensorDeterministic(rng, &cw.proj_bias, 0.03);
            },
            .pos_linear => |*cw| {
                fillTensorDeterministic(rng, &cw.pos_emb, 0.1);
                fillTensorDeterministic(rng, &cw.proj_weight, weight_scale);
                fillTensorDeterministic(rng, &cw.proj_bias, 0.03);
            },
            .linear => |*cw| {
                fillTensorDeterministic(rng, &cw.proj_weight, weight_scale);
                fillTensorDeterministic(rng, &cw.proj_bias, 0.03);
            },
        }
        fillTensorDeterministic(rng, &lvl.converter.weight, weight_scale);
        fillTensorDeterministic(rng, &lvl.converter.bias, 0.03);

        const stacks = [_]*photon.TransformerStackWeights{ &lvl.encoder, &lvl.decoder };
        for (stacks) |st| {
            fillTensorConst(&st.final_norm, 1.0);
            for (st.layers) |*layer| {
                fillTensorConst(&layer.attn_norm, 1.0);
                fillTensorConst(&layer.ffn_norm, 1.0);
                fillTensorDeterministic(rng, &layer.w_gate, weight_scale);
                fillTensorDeterministic(rng, &layer.w_up, weight_scale);
                fillTensorDeterministic(rng, &layer.w_down, weight_scale);
                if (layer.layer_kind == .linear_attention) {
                    const gdn = &layer.gdn.?;
                    fillTensorDeterministic(rng, &gdn.in_proj_qkv, weight_scale);
                    fillTensorDeterministic(rng, &gdn.in_proj_z, weight_scale);
                    fillTensorDeterministic(rng, &gdn.in_proj_b, weight_scale);
                    fillTensorDeterministic(rng, &gdn.in_proj_a, weight_scale);
                    fillTensorDeterministic(rng, &gdn.conv1d_weight, 0.2);
                    fillTensorDeterministic(rng, &gdn.a_log, 0.25);
                    fillTensorDeterministic(rng, &gdn.dt_bias, 0.15);
                    fillTensorConst(&gdn.norm_weight, 1.0);
                    fillTensorDeterministic(rng, &gdn.out_proj, weight_scale);
                } else {
                    fillTensorDeterministic(rng, &layer.w_q, weight_scale);
                    fillTensorDeterministic(rng, &layer.w_k, weight_scale);
                    fillTensorDeterministic(rng, &layer.w_v, weight_scale);
                    fillTensorDeterministic(rng, &layer.w_o, weight_scale);
                    if (layer.q_bias) |*t| fillTensorDeterministic(rng, t, 0.03);
                    if (layer.k_bias) |*t| fillTensorDeterministic(rng, t, 0.03);
                    if (layer.v_bias) |*t| fillTensorDeterministic(rng, t, 0.03);
                    if (layer.q_norm) |*t| fillTensorConst(t, 1.0);
                    if (layer.k_norm) |*t| fillTensorConst(t, 1.0);
                }
            }
        }
    }

    return w;
}

/// Heterogeneous L=2 `[GDN, GDN, GDN, Full]` with `attn_output_gate=true` and `partial_rotary_factor=0.5`.
fn heteroL2Config() PhotonConfig {
    const mask4 = PhotonConfig.periodicGdnMask(4, 4); // 0b0111 = [GDN, GDN, GDN, Full]
    return PhotonConfig.initLevels(&.{ 2, 2 }, &.{ 2, 2 }, .{
        .vocab_size = 32,
        .d_0_enc = 8,
        .d_model = 16,
        .d_ff = 32,
        .n_heads = 4,
        .n_kv_heads = 2,
        .head_dim = 8,
        .enc_layers = &.{ 4, 4 },
        .dec_layers = &.{ 4, 4 },
        .rope_theta = 10_000_000.0,
        .norm_eps = 1e-6,
        .local_swa_window = 4,
        .sparse_recall_top_k = 2,
        .lightning_indexer_dim = 8,
        .lightning_indexer_heads = 2,
        .has_qk_norm = true,
        .has_attn_output_gate = true,
        .partial_rotary_factor = 0.5, // rotary_dim = 4 < head_dim = 8
        .has_gdn_layers = true,
        .enc_gdn_mask = &.{ mask4, mask4 },
        .dec_gdn_mask = &.{ mask4, mask4 },
        .linear_num_key_heads = 2,
        .linear_num_value_heads = 4,
        .linear_key_head_dim = 4,
        .linear_value_head_dim = 4,
        .linear_conv_kernel_dim = 4,
    }) catch unreachable;
}

/// Heterogeneous L=2 `[GDN, GDN, GDN, Full]` sized for canonical on-disk `HINT8-PC` (`K % 256 == 0`).
fn heteroHint8PcL2Config() PhotonConfig {
    const mask4 = PhotonConfig.periodicGdnMask(4, 4);
    return PhotonConfig.initLevels(&.{ 4, 2 }, &.{ 2, 2 }, .{
        .vocab_size = 64,
        .d_0_enc = 64,
        .d_model = 256,
        .d_ff = 256,
        .n_heads = 4,
        .n_kv_heads = 2,
        .head_dim = 64,
        .enc_layers = &.{ 4, 4 },
        .dec_layers = &.{ 4, 4 },
        .rope_theta = 10_000_000.0,
        .norm_eps = 1e-6,
        .local_swa_window = 8,
        .sparse_recall_top_k = 2,
        .lightning_indexer_dim = 16,
        .lightning_indexer_heads = 4,
        .has_qk_norm = true,
        .has_attn_output_gate = true,
        .partial_rotary_factor = 0.25, // rotary_dim = 16
        .has_gdn_layers = true,
        .enc_gdn_mask = &.{ mask4, mask4 },
        .dec_gdn_mask = &.{ mask4, mask4 },
        .linear_num_key_heads = 2,
        .linear_num_value_heads = 4,
        .linear_key_head_dim = 64,
        .linear_value_head_dim = 64,
        .linear_conv_kernel_dim = 4,
    }) catch unreachable;
}

/// Heterogeneous L=2 config matching Qwen3.8 head geometry (`head_dim=256`, `rotary_dim=64`,
/// `attn_output_gate=true`, `GDN d_k=128, d_v=128`) for live Metal KV-I8 & WY/pingpong GDN checks.
fn heteroHead256L2Config() PhotonConfig {
    const mask4 = PhotonConfig.periodicGdnMask(4, 4);
    return PhotonConfig.initLevels(&.{ 4, 2 }, &.{ 2, 2 }, .{
        .vocab_size = 64,
        .d_0_enc = 64,
        .d_model = 256,
        .d_ff = 256,
        .n_heads = 2,
        .n_kv_heads = 1,
        .head_dim = 256,
        .enc_layers = &.{ 4, 4 },
        .dec_layers = &.{ 4, 4 },
        .rope_theta = 10_000_000.0,
        .norm_eps = 1e-6,
        .local_swa_window = 8,
        .sparse_recall_top_k = 2,
        .lightning_indexer_dim = 16,
        .lightning_indexer_heads = 4,
        .has_qk_norm = true,
        .has_attn_output_gate = true,
        .partial_rotary_factor = 0.25, // rotary_dim = 64
        .has_gdn_layers = true,
        .enc_gdn_mask = &.{ mask4, mask4 },
        .dec_gdn_mask = &.{ mask4, mask4 },
        .linear_num_key_heads = 1,
        .linear_num_value_heads = 2,
        .linear_key_head_dim = 128,
        .linear_value_head_dim = 128,
        .linear_conv_kernel_dim = 4,
    }) catch unreachable;
}

test "HETERO-METAL-1: FP32 CPU vs Metal HierGen prefill + decode parity on L=2 [GDN,GDN,GDN,Full] with attn_output_gate and partial RoPE" {
    const allocator = testing.allocator;
    const cfg = heteroL2Config();

    var device = try metal.Device.initDefault();
    defer device.deinit();
    var kernels = try PhotonKernelLib.init(&device);
    defer kernels.deinit();

    var cpu_weights = try initDeterministicHeteroWeights(allocator, cfg, 0x51A0_1001, 0.15);
    defer cpu_weights.deinit();

    {
        var gpu_weights = try MetalPhotonWeights.uploadFromPhotonWeights(allocator, &device, &cpu_weights, .{});
        defer gpu_weights.deinit();

        const full_prompt = [_]u32{ 3, 17, 5, 29, 2, 11, 8, 24, 1, 14, 6, 19 };
        const prompt_lens = [_]usize{ 0, 1, 3, 4, 7, 11 };
        const gen_steps: usize = 10; // crosses multiple C1=2 and B=4 meta-context boundaries

        for (prompt_lens) |p_len| {
            const prompt = full_prompt[0..p_len];
            const sess_cfg = generation.SessionConfig{
                .mode = .hier_gen,
                .max_context_tokens = p_len + gen_steps + 8,
                .sampling = .{ .mode = .greedy },
            };

            var cpu_sess = try GenerationSession.init(allocator, &cpu_weights, sess_cfg);
            defer cpu_sess.deinit();
            var gpu_sess = try MetalSession.init(allocator, &device, &kernels, &gpu_weights, sess_cfg);
            defer gpu_sess.deinit();

            try generation.runPrefill(&cpu_sess, prompt);
            try gpu_sess.prefill(prompt);

            const prefill_err = maxAbsDiff(try cpu_sess.nextLogits(), try gpu_sess.nextLogits());
            try testing.expect(prefill_err < FP32_PARITY_TOL);

            var cpu_res = try generation.generate(allocator, &cpu_sess, .{
                .max_new_tokens = gen_steps,
                .capture_pre_sample_logits = true,
            });
            defer cpu_res.deinit();

            var gpu_res = try gpu_sess.generate(allocator, .{
                .max_new_tokens = gen_steps,
                .capture_pre_sample_logits = true,
            });
            defer gpu_res.deinit();

            try testing.expectEqual(cpu_res.stop_reason, gpu_res.stop_reason);
            try testing.expectEqualSlices(u32, cpu_res.tokens, gpu_res.tokens);
            const decode_err = maxAbsDiff(cpu_res.pre_sample_logits.?, gpu_res.pre_sample_logits.?);
            try testing.expect(decode_err < FP32_PARITY_TOL);
            try expectCountersEqual(cpu_sess.counters, gpu_sess.counters);
        }

        // Also verify Metal uncached `forwardTraceMetal` vs CPU `photon.forward` on heterogeneous L=2
        var cpu_fwd = try photon.forward.forward(allocator, &cpu_weights, &full_prompt, .{});
        defer cpu_fwd.deinit();
        var gpu_fwd = try metal.forwardTraceMetal(allocator, &device, &kernels, &gpu_weights, &full_prompt, null);
        defer gpu_fwd.deinit();
        const fwd_err = maxAbsDiff(try cpu_fwd.logits.asSliceConst(f32), gpu_fwd.logits);
        try testing.expect(fwd_err < FP32_PARITY_TOL);
    }

    try testing.expectEqual(@as(usize, 0), device.accounting.live_buffer_count);
}

test "HETERO-METAL-2: RecGen CPU vs Metal parity, zero lower-encoder dispatches, and real GPU release of enc[1] GDN weights + state" {
    const allocator = testing.allocator;
    const cfg = heteroL2Config();

    var device = try metal.Device.initDefault();
    defer device.deinit();
    var kernels = try PhotonKernelLib.init(&device);
    defer kernels.deinit();

    var cpu_weights = try initDeterministicHeteroWeights(allocator, cfg, 0x51A0_2002, 0.15);
    defer cpu_weights.deinit();

    {
        var gpu_weights = try MetalPhotonWeights.uploadFromPhotonWeights(allocator, &device, &cpu_weights, .{});
        defer gpu_weights.deinit();

        const prompt = [_]u32{ 4, 12, 7, 21, 9, 2, 15, 6, 18 };
        const gen_steps: usize = 12; // 3 full meta-contexts (B=4)

        const sess_cfg = generation.SessionConfig{
            .mode = .rec_gen,
            .max_context_tokens = prompt.len + gen_steps + 8,
            .sampling = .{ .mode = .greedy },
            .retain_encoder_for_multiturn = true,
        };

        var cpu_rec_w = try generation.RecGenWeights.fromPhotonWeightsClone(allocator, &cpu_weights);
        defer cpu_rec_w.deinit();
        var cpu_sess = try GenerationSession.initWithRecGenWeights(allocator, &cpu_rec_w, sess_cfg);
        defer cpu_sess.deinit();

        var gpu_sess = try MetalSession.init(allocator, &device, &kernels, &gpu_weights, sess_cfg);
        defer gpu_sess.deinit();

        // Pre-release: lower encoder weights, KV cache, and GDN state are all allocated on GPU.
        try testing.expect(gpu_weights.lowerEncoderAllocatedBytes() > 0);
        try testing.expect(gpu_sess.lowerEncoderAllocatedKvBytes() > 0);
        try testing.expect(gpu_sess.lowerEncoderAllocatedGdnStateBytes() > 0);

        try generation.runPrefill(&cpu_sess, &prompt);
        try gpu_sess.prefill(&prompt);

        const prefill_err = maxAbsDiff(try cpu_sess.nextLogits(), try gpu_sess.nextLogits());
        try testing.expect(prefill_err < FP32_PARITY_TOL);

        // Release lower encoder (enc[1]) weights, KV cache, and GDN state simultaneously.
        _ = cpu_sess.releaseLowerEncodersAndWeights();
        const rel = gpu_sess.releaseLowerEncodersAndWeights(&gpu_weights);

        try testing.expect(gpu_weights.lower_encoders_released);
        try testing.expect(gpu_sess.lower_encoders_released);
        try testing.expectEqual(@as(u64, 0), gpu_weights.lowerEncoderAllocatedBytes());
        try testing.expectEqual(@as(u64, 0), gpu_sess.lowerEncoderAllocatedKvBytes());
        try testing.expectEqual(@as(u64, 0), gpu_sess.lowerEncoderAllocatedGdnStateBytes());

        // Real GPU bytes released for BOTH enc[1] weights (including GDN layers) AND enc[1] GDN recurrent state!
        try testing.expect(rel.weights.allocated_bytes_released > 0);
        try testing.expect(rel.weights.logical_bytes_released > 0);
        try testing.expect(rel.session.kv_allocated_bytes_released > 0);
        try testing.expect(rel.session.gdn_state_allocated_bytes_released > 0);
        try testing.expect(rel.session.gdn_state_logical_bytes_released > 0);
        try testing.expect(rel.totalAllocatedBytesReleased() >= rel.weights.allocated_bytes_released + rel.session.gdn_state_allocated_bytes_released);

        var cpu_res = try generation.generate(allocator, &cpu_sess, .{
            .max_new_tokens = gen_steps,
            .capture_pre_sample_logits = true,
        });
        defer cpu_res.deinit();

        var gpu_res = try gpu_sess.generate(allocator, .{
            .max_new_tokens = gen_steps,
            .capture_pre_sample_logits = true,
        });
        defer gpu_res.deinit();

        try testing.expectEqual(cpu_res.stop_reason, gpu_res.stop_reason);
        try testing.expectEqualSlices(u32, cpu_res.tokens, gpu_res.tokens);
        const decode_err = maxAbsDiff(cpu_res.pre_sample_logits.?, gpu_res.pre_sample_logits.?);
        try testing.expect(decode_err < FP32_PARITY_TOL);
        try expectCountersEqual(cpu_sess.counters, gpu_sess.counters);

        // Strictly zero lower-encoder dispatches during RecGen decode
        try testing.expectEqual(@as(u64, 0), gpu_sess.gpu_stats.lower_encoder_decode_dispatches);
        try testing.expectEqual(@as(u64, 0), gpu_sess.counters.enc_decode_invocations[0]);
        try testing.expect(gpu_sess.counters.recgen_bottleneck_updates >= 2);
    }

    try testing.expectEqual(@as(usize, 0), device.accounting.live_buffer_count);
}

test "HETERO-METAL-3: Canonical HINT8-PC round-trip -> zero-repack GPU upload -> live Metal HierGen & RecGen > 0.99 cosine vs FP32" {
    const allocator = testing.allocator;
    const cfg = heteroHint8PcL2Config();

    var device = try metal.Device.initDefault();
    defer device.deinit();
    var kernels = try PhotonKernelLib.init(&device);
    defer kernels.deinit();
    var int8_lib = try Int8KernelLib.init(&device);
    defer int8_lib.deinit();

    var cpu_weights = try initDeterministicHeteroWeights(allocator, cfg, 0x51A0_3003, 0.08);
    defer cpu_weights.deinit();

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    const ckpt_name = "hetero_hint8_pc.rfrt";
    try generation.weights_io.saveWeightsToFile(
        allocator,
        &cpu_weights,
        tmp.dir,
        testing.io,
        ckpt_name,
        .{
            .provenance_seed = 3003,
            .quantize_hint8 = true,
            .hint8_format = .pc,
        },
    );

    var reader = try model.CheckpointReader.openFile(allocator, tmp.dir, testing.io, ckpt_name);
    defer reader.deinit();
    try testing.expect(reader.hasHeterogeneousLayers());
    try testing.expect(reader.hasHint8Weights());

    // Verify `cli.inspectReader` surfaces both `hint8_pc` tensor counts and heterogeneous metadata.
    {
        var out_buf: [8192]u8 = undefined;
        var out_writer = std.Io.Writer.fixed(&out_buf);
        try cli.inspectReader(allocator, &reader, ckpt_name, &out_writer);
        const inspected = out_writer.buffered();
        try testing.expect(std.mem.indexOf(u8, inspected, "hint8=true") != null);
        try testing.expect(std.mem.indexOf(u8, inspected, "hetero=true") != null);
        try testing.expect(std.mem.indexOf(u8, inspected, "hint8_pc") != null);
        try testing.expect(std.mem.indexOf(u8, inspected, "attn_output_gate=true") != null);
        try testing.expect(std.mem.indexOf(u8, inspected, "enc_gdn=0x7") != null);
    }

    const prompt = [_]u32{ 2, 19, 7, 41, 13, 5, 28, 11, 33, 4 };
    const gen_steps: usize = 8;

    {
        // FP32 Metal reference
        var fp32_gpu_w = try MetalPhotonWeights.uploadFromPhotonWeights(allocator, &device, &cpu_weights, .{});
        defer fp32_gpu_w.deinit();

        // Direct zero-repack HINT8-PC GPU upload from CheckpointReader
        var pc_gpu_w = try MetalPhotonWeights.uploadFromCheckpointReader(allocator, &device, &reader, .{});
        defer pc_gpu_w.deinit();
        try testing.expect(pc_gpu_w.has_hint8_weights);

        // Confirm on-disk `hint8_pc` tensors stayed `.hint8_pc` on GPU (zero repack!)
        const enc0_l0 = (try pc_gpu_w.encoder(0)).layerWeights(0);
        try testing.expectEqual(photon.weights.LayerKind.linear_attention, enc0_l0.layer_kind);
        try testing.expect(enc0_l0.gdn.?.in_proj_qkv == .hint8_pc);
        try testing.expect(enc0_l0.gdn.?.out_proj == .hint8_pc);
        const dec0_l3 = pc_gpu_w.decoder(0).layerWeights(3);
        try testing.expectEqual(photon.weights.LayerKind.full_attention, dec0_l3.layer_kind);
        try testing.expect(dec0_l3.w_q == .hint8_pc);
        try testing.expect(dec0_l3.w_down == .hint8_pc);

        // 1. Live Metal HierGen: FP32 vs HINT8-PC
        {
            const sess_cfg = generation.SessionConfig{
                .mode = .hier_gen,
                .max_context_tokens = prompt.len + gen_steps + 8,
                .sampling = .{ .mode = .greedy },
            };

            var fp32_sess = try MetalSession.init(allocator, &device, &kernels, &fp32_gpu_w, sess_cfg);
            defer fp32_sess.deinit();
            var pc_sess = try MetalSession.initWithInt8Kernels(allocator, &device, &kernels, &int8_lib, &pc_gpu_w, sess_cfg);
            defer pc_sess.deinit();

            try fp32_sess.prefill(&prompt);
            try pc_sess.prefill(&prompt);

            const prefill_cos = cosineSimilarityF32(try fp32_sess.nextLogits(), try pc_sess.nextLogits());
            try testing.expect(prefill_cos > 0.99);

            var fp32_res = try fp32_sess.generate(allocator, .{
                .max_new_tokens = gen_steps,
                .capture_pre_sample_logits = true,
            });
            defer fp32_res.deinit();

            var pc_res = try pc_sess.generate(allocator, .{
                .max_new_tokens = gen_steps,
                .capture_pre_sample_logits = true,
            });
            defer pc_res.deinit();

            try testing.expectEqual(@as(usize, gen_steps), pc_res.tokens.len);
            const first_step_cos = cosineSimilarityF32(
                fp32_res.pre_sample_logits.?[0..cfg.vocab_size],
                pc_res.pre_sample_logits.?[0..cfg.vocab_size],
            );
            try testing.expect(first_step_cos > 0.99);
            if (std.mem.eql(u32, fp32_res.tokens, pc_res.tokens)) {
                const full_cos = cosineSimilarityF32(fp32_res.pre_sample_logits.?, pc_res.pre_sample_logits.?);
                try testing.expect(full_cos > 0.99);
            }
        }

        // 2. Live Metal RecGen with real enc[1] HINT8-PC weight + GDN state release
        {
            const sess_cfg = generation.SessionConfig{
                .mode = .rec_gen,
                .max_context_tokens = prompt.len + gen_steps + 8,
                .sampling = .{ .mode = .greedy },
                .retain_encoder_for_multiturn = true,
            };

            var fp32_sess = try MetalSession.init(allocator, &device, &kernels, &fp32_gpu_w, sess_cfg);
            defer fp32_sess.deinit();
            var pc_sess = try MetalSession.initWithInt8Kernels(allocator, &device, &kernels, &int8_lib, &pc_gpu_w, sess_cfg);
            defer pc_sess.deinit();

            try fp32_sess.prefill(&prompt);
            try pc_sess.prefill(&prompt);

            const prefill_cos = cosineSimilarityF32(try fp32_sess.nextLogits(), try pc_sess.nextLogits());
            try testing.expect(prefill_cos > 0.99);

            _ = fp32_sess.releaseLowerEncodersAndWeights(&fp32_gpu_w);
            const rel = pc_sess.releaseLowerEncodersAndWeights(&pc_gpu_w);
            try testing.expect(rel.weights.allocated_bytes_released > 0);
            try testing.expect(rel.session.gdn_state_allocated_bytes_released > 0);

            var fp32_res = try fp32_sess.generate(allocator, .{
                .max_new_tokens = gen_steps,
                .capture_pre_sample_logits = true,
            });
            defer fp32_res.deinit();

            var pc_res = try pc_sess.generate(allocator, .{
                .max_new_tokens = gen_steps,
                .capture_pre_sample_logits = true,
            });
            defer pc_res.deinit();

            try testing.expectEqual(@as(u64, 0), pc_sess.gpu_stats.lower_encoder_decode_dispatches);
            try testing.expectEqual(@as(usize, gen_steps), pc_res.tokens.len);
            const first_step_cos = cosineSimilarityF32(
                fp32_res.pre_sample_logits.?[0..cfg.vocab_size],
                pc_res.pre_sample_logits.?[0..cfg.vocab_size],
            );
            try testing.expect(first_step_cos > 0.99);
            if (std.mem.eql(u32, fp32_res.tokens, pc_res.tokens)) {
                const full_cos = cosineSimilarityF32(fp32_res.pre_sample_logits.?, pc_res.pre_sample_logits.?);
                try testing.expect(full_cos > 0.99);
            }
        }
    }

    try testing.expectEqual(@as(usize, 0), device.accounting.live_buffer_count);
}

test "HETERO-METAL-4: head_dim=256, partial_rotary_factor=0.25, attn_output_gate=true, GDN(d_k=128, d_v=128) with kv_precision=.i8 and zero buffer leaks" {
    const allocator = testing.allocator;
    const cfg = heteroHead256L2Config();

    var device = try metal.Device.initDefault();
    defer device.deinit();
    var kernels = try PhotonKernelLib.init(&device);
    defer kernels.deinit();

    var cpu_weights = try initDeterministicHeteroWeights(allocator, cfg, 0x51A0_4004, 0.06);
    defer cpu_weights.deinit();

    // 36-token prompt exercises BOTH:
    //  - WY chunked GDN prefill (`seq_len >= 32, d_k=128, d_v=128`) in dec[1]
    //  - Pingpong `hd128` GDN prefill (`seq_len in 2..16`) in enc[1]/enc[2]
    //  - Multi-meta-context sparse recall (B = 8 -> 4 complete meta-contexts + 4 tail tokens)
    var prompt: [36]u32 = undefined;
    for (&prompt, 0..) |*tok, i| {
        tok.* = @intCast((i * 11 + 3) % cfg.vocab_size);
    }
    const gen_steps: usize = 10;

    {
        var gpu_weights = try MetalPhotonWeights.uploadFromPhotonWeights(allocator, &device, &cpu_weights, .{});
        defer gpu_weights.deinit();

        const sess_cfg = generation.SessionConfig{
            .mode = .rec_gen,
            .max_context_tokens = prompt.len + gen_steps + 8,
            .sampling = .{ .mode = .greedy },
        };

        // CPU FP32 reference
        var cpu_sess = try GenerationSession.init(allocator, &cpu_weights, sess_cfg);
        defer cpu_sess.deinit();
        try generation.runPrefill(&cpu_sess, &prompt);

        // Live Metal GPU with `kv_precision = .i8` and `head_dim = 256`
        var gpu_sess = try MetalSession.initWithKvPrecision(
            allocator,
            &device,
            &kernels,
            null,
            &gpu_weights,
            sess_cfg,
            .i8,
        );
        defer gpu_sess.deinit();
        try gpu_sess.prefill(&prompt);

        const prefill_cos = cosineSimilarityF32(try cpu_sess.nextLogits(), try gpu_sess.nextLogits());
        try testing.expect(prefill_cos > 0.99);

        var cpu_res = try generation.generate(allocator, &cpu_sess, .{
            .max_new_tokens = gen_steps,
            .capture_pre_sample_logits = true,
        });
        defer cpu_res.deinit();

        var gpu_res = try gpu_sess.generate(allocator, .{
            .max_new_tokens = gen_steps,
            .capture_pre_sample_logits = true,
        });
        defer gpu_res.deinit();

        try testing.expectEqual(@as(usize, gen_steps), gpu_res.tokens.len);
        for (gpu_res.pre_sample_logits.?) |v| try testing.expect(std.math.isFinite(v));
        const first_step_cos = cosineSimilarityF32(
            cpu_res.pre_sample_logits.?[0..cfg.vocab_size],
            gpu_res.pre_sample_logits.?[0..cfg.vocab_size],
        );
        try testing.expect(first_step_cos > 0.99);
        if (std.mem.eql(u32, cpu_res.tokens, gpu_res.tokens)) {
            const full_cos = cosineSimilarityF32(cpu_res.pre_sample_logits.?, gpu_res.pre_sample_logits.?);
            try testing.expect(full_cos > 0.99);
        }
        try testing.expectEqual(@as(u64, 0), gpu_sess.gpu_stats.lower_encoder_decode_dispatches);
    }

    try testing.expectEqual(@as(usize, 0), device.accounting.live_buffer_count);
}

fn sendRawHttpRequest(
    allocator: std.mem.Allocator,
    io: Io,
    port: u16,
    raw_req: []const u8,
) ![]u8 {
    const addr = try Io.net.IpAddress.parse("127.0.0.1", port);
    const stream = try addr.connect(io, .{ .mode = .stream, .protocol = .tcp });
    defer stream.close(io);

    var wbuf: [4096]u8 = undefined;
    var sw = stream.writer(io, &wbuf);
    try sw.interface.writeAll(raw_req);
    try sw.interface.flush();

    var rbuf: [4096]u8 = undefined;
    var sr = stream.reader(io, &rbuf);

    var resp: std.ArrayList(u8) = .empty;
    errdefer resp.deinit(allocator);
    var chunk: [4096]u8 = undefined;
    while (true) {
        const n = sr.interface.readSliceShort(&chunk) catch break;
        if (n == 0) break;
        try resp.appendSlice(allocator, chunk[0..n]);
    }
    return resp.toOwnedSlice(allocator);
}

test "HETERO-METAL-5: Chunked prefill parity + RefractServer live serving of heterogeneous HINT8-PC checkpoint with auto-init int8_lib" {
    const allocator = testing.allocator;
    const io = testing.io;

    var device = try metal.Device.initDefault();
    defer device.deinit();
    var kernels = try PhotonKernelLib.init(&device);
    defer kernels.deinit();

    // Part A: Chunked prefill (`beginChunkedPrefill` + `stepPrefillChunk`) exact parity vs single-shot `prefill`.
    {
        const cfg = heteroL2Config();
        var cpu_weights = try initDeterministicHeteroWeights(allocator, cfg, 0x51A0_5001, 0.15);
        defer cpu_weights.deinit();

        var gpu_weights = try MetalPhotonWeights.uploadFromPhotonWeights(allocator, &device, &cpu_weights, .{});
        defer gpu_weights.deinit();

        const prompt = [_]u32{ 5, 1, 14, 9, 22, 3, 18, 7, 11, 25, 4, 16, 8, 2 };
        const sess_cfg = generation.SessionConfig{
            .mode = .rec_gen,
            .max_context_tokens = 64,
            .sampling = .{ .mode = .greedy },
            .retain_encoder_for_multiturn = true,
        };

        var single_sess = try MetalSession.init(allocator, &device, &kernels, &gpu_weights, sess_cfg);
        defer single_sess.deinit();
        try single_sess.prefill(&prompt);

        var chunked_sess = try MetalSession.init(allocator, &device, &kernels, &gpu_weights, sess_cfg);
        defer chunked_sess.deinit();
        try chunked_sess.beginChunkedPrefill(&prompt, null, 0, null);
        while (!(try chunked_sess.stepPrefillChunk(4))) {}

        const err = maxAbsDiff(try single_sess.nextLogits(), try chunked_sess.nextLogits());
        try testing.expect(err < 1e-4);

        var r1 = try single_sess.generate(allocator, .{ .max_new_tokens = 6 });
        defer r1.deinit();
        var r2 = try chunked_sess.generate(allocator, .{ .max_new_tokens = 6 });
        defer r2.deinit();
        try testing.expectEqualSlices(u32, r1.tokens, r2.tokens);
    }

    // Part B: RefractServer live loopback HTTP serving of a heterogeneous HINT8-PC checkpoint
    // with `borrowed_int8_kernels = null` (verifies server auto-inits Int8KernelLib & uses batched_command_buffer).
    {
        const mask4 = PhotonConfig.periodicGdnMask(4, 4);
        const srv_cfg = PhotonConfig.initLevels(&.{ 4, 2 }, &.{ 2, 2 }, .{
            .vocab_size = model.ByteTokenizer.VOCAB_SIZE,
            .d_0_enc = 64,
            .d_model = 256,
            .d_ff = 256,
            .n_heads = 4,
            .n_kv_heads = 2,
            .head_dim = 64,
            .enc_layers = &.{ 4, 4 },
            .dec_layers = &.{ 4, 4 },
            .rope_theta = 10_000_000.0,
            .norm_eps = 1e-6,
            .local_swa_window = 8,
            .sparse_recall_top_k = 2,
            .lightning_indexer_dim = 16,
            .lightning_indexer_heads = 4,
            .has_qk_norm = true,
            .has_attn_output_gate = true,
            .partial_rotary_factor = 0.25,
            .has_gdn_layers = true,
            .enc_gdn_mask = &.{ mask4, mask4 },
            .dec_gdn_mask = &.{ mask4, mask4 },
            .linear_num_key_heads = 2,
            .linear_num_value_heads = 4,
            .linear_key_head_dim = 64,
            .linear_value_head_dim = 64,
            .linear_conv_kernel_dim = 4,
        }) catch unreachable;

        var host_w = try initDeterministicHeteroWeights(allocator, srv_cfg, 0x51A0_5002, 0.08);
        defer host_w.deinit();

        const ckpt_bytes = try generation.weights_io.saveWeightsToBytes(allocator, &host_w, .{
            .provenance_seed = 5002,
            .quantize_hint8 = true,
            .hint8_format = .pc,
        });
        defer allocator.free(ckpt_bytes);

        var reader = try model.CheckpointReader.openBorrowed(allocator, ckpt_bytes);
        defer reader.deinit();

        var gpu_w = try MetalPhotonWeights.uploadFromCheckpointReader(allocator, &device, &reader, .{});
        defer gpu_w.deinit();
        try testing.expect(gpu_w.has_hint8_weights);

        const tok = model.Tokenizer.byteTokenizer();
        var srv = try serve.RefractServer.init(allocator, io, &device, &kernels, &gpu_w, &tok, .{
            .host = "127.0.0.1",
            .port = 0,
            .model_id = "hetero-hint8-pc-test",
            .max_concurrency = 2,
            .max_context_tokens = 256,
            .prefill_chunk_tokens = 8,
            .kv_precision = .i8,
            .retain_encoder_for_multiturn = true,
            .prefix_cache = .{ .max_entries = 4 },
            .borrowed_int8_kernels = null,
        });
        defer srv.deinit();

        try srv.startBackground();
        const port = srv.boundPort();
        try testing.expect(port > 0);

        const req_body =
            "{\"model\":\"hetero-hint8-pc-test\",\"prompt\":\"Hello heterogeneous PHOTON!\",\"max_tokens\":6,\"temperature\":0.0}";
        const raw_req = try std.fmt.allocPrint(
            allocator,
            "POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}",
            .{ req_body.len, req_body },
        );
        defer allocator.free(raw_req);

        const resp = try sendRawHttpRequest(allocator, io, port, raw_req);
        defer allocator.free(resp);
        try testing.expect(std.mem.startsWith(u8, resp, "HTTP/1.1 200 OK"));
        const sep = std.mem.indexOf(u8, resp, "\r\n\r\n") orelse return error.InvalidHttpResponse;
        var parsed = try std.json.parseFromSlice(std.json.Value, allocator, resp[sep + 4 ..], .{});
        defer parsed.deinit();
        const choices = parsed.value.object.get("choices").?.array;
        try testing.expectEqual(@as(usize, 1), choices.items.len);
        const usage = parsed.value.object.get("usage").?.object;
        try testing.expect(usage.get("completion_tokens").?.integer > 0);
    }

    try testing.expectEqual(@as(usize, 0), device.accounting.live_buffer_count);
}
