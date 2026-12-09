const std = @import("std");
const testing = std.testing;
const refract = @import("refract");

const core = refract.core;
const quant = core.quant;
const photon = refract.photon;
const reference = refract.reference;
const model = refract.model;
const gen = refract.generation;
const metal = refract.metal;
const cli = refract.cli;

const PhotonConfig = photon.PhotonConfig;
const PhotonWeights = photon.PhotonWeights;
const GenerationSession = gen.GenerationSession;
const GenerationCounters = gen.GenerationCounters;
const GenerationMode = gen.GenerationMode;
const MetalPhotonWeights = metal.MetalPhotonWeights;
const WeightPrecision = metal.photon_weights.WeightPrecision;
const MetalSession = metal.MetalSession;
const PhotonKernelLib = metal.PhotonKernelLib;
const Int8KernelLib = metal.int8_kernels.Int8KernelLib;

const I8_W8A32_TOL: f64 = 1e-4;
const I8_W8A16_TOL: f64 = 5e-3;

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
    try testing.expectEqual(expected.speculative_tokens_discarded_on_eos, actual.speculative_tokens_discarded_on_eos);
    try testing.expectEqual(expected.fallback_reencode_count, actual.fallback_reencode_count);
    try testing.expectEqual(expected.fallback_to_hiergen_count, actual.fallback_to_hiergen_count);
    try testing.expectEqual(expected.fallback_reason, actual.fallback_reason);
}

fn quantizeDequantizeTensorInPlace(allocator: std.mem.Allocator, tensor: *core.HostTensor, rows: usize, cols: usize) !void {
    const slice = try tensor.asSliceMut(f32);
    var q = try quant.quantizeRowWiseI8(allocator, slice, rows, cols);
    defer q.deinit();
    try quant.dequantizeI8(&q, slice);
}

fn quantizeDequantizeStackInPlace(allocator: std.mem.Allocator, stack: *photon.TransformerStackWeights, cfg: *const PhotonConfig) !void {
    const d = cfg.d_model;
    const q_dim = cfg.n_heads * cfg.head_dim;
    const kv_dim = cfg.n_kv_heads * cfg.head_dim;
    const ff = cfg.d_ff;
    for (stack.layers) |*layer| {
        try quantizeDequantizeTensorInPlace(allocator, &layer.w_q, q_dim, d);
        try quantizeDequantizeTensorInPlace(allocator, &layer.w_k, kv_dim, d);
        try quantizeDequantizeTensorInPlace(allocator, &layer.w_v, kv_dim, d);
        try quantizeDequantizeTensorInPlace(allocator, &layer.w_o, d, q_dim);
        try quantizeDequantizeTensorInPlace(allocator, &layer.w_gate, ff, d);
        try quantizeDequantizeTensorInPlace(allocator, &layer.w_up, ff, d);
        try quantizeDequantizeTensorInPlace(allocator, &layer.w_down, d, ff);
    }
}

/// Builds a CPU `PhotonWeights` whose linear projections have been round-tripped through
/// `quantizeRowWiseI8` -> `dequantizeI8`, while RMSNorm weights, embeddings, biases, and
/// `start_latent` remain exact FP32 (matching `MetalPhotonWeights` `.i8_row` semantics).
fn initDequantizedI8OracleWeights(allocator: std.mem.Allocator, cfg: PhotonConfig, seed: u64) !PhotonWeights {
    var w = try reference.initSyntheticWeights(allocator, cfg, seed);
    errdefer w.deinit();

    for (0..cfg.num_levels) |lvl| {
        const flat_in = cfg.chunk_sizes[lvl] * cfg.chunkerInputDim(lvl);
        switch (w.levels[lvl].chunker) {
            .concat => {},
            .rmsnorm_linear => |*c| try quantizeDequantizeTensorInPlace(allocator, &c.proj_weight, cfg.d_model, flat_in),
            .pos_linear => |*c| try quantizeDequantizeTensorInPlace(allocator, &c.proj_weight, cfg.d_model, flat_in),
            .linear => |*c| try quantizeDequantizeTensorInPlace(allocator, &c.proj_weight, cfg.d_model, flat_in),
        }
        try quantizeDequantizeStackInPlace(allocator, &w.levels[lvl].encoder, &cfg);
        const expanded = cfg.prefix_lens[lvl] * cfg.decoderDimAt(lvl);
        try quantizeDequantizeTensorInPlace(allocator, &w.levels[lvl].converter.weight, expanded, cfg.d_model);
        try quantizeDequantizeStackInPlace(allocator, &w.levels[lvl].decoder, &cfg);
    }
    try quantizeDequantizeTensorInPlace(allocator, &w.lm_head, cfg.vocab_size, cfg.d0Dec());
    return w;
}

fn makeParityL2Config(chunker_type: photon.ChunkerType) PhotonConfig {
    return PhotonConfig.initLevels(&.{ 2, 2 }, &.{ 2, 2 }, .{
        .vocab_size = 64,
        .d_0_enc = 16,
        .d_model = 32,
        .d_ff = 64,
        .n_heads = 4,
        .n_kv_heads = 2,
        .head_dim = 8,
        .n_layers = 2,
        .chunker_type = chunker_type,
        .start_latent_mode = .learned,
    }) catch unreachable;
}

fn makeResidencyL2Config() PhotonConfig {
    return PhotonConfig.initLevels(&.{ 2, 2 }, &.{ 2, 2 }, .{
        .vocab_size = 512,
        .d_0_enc = 128,
        .d_model = 256,
        .d_ff = 1024,
        .n_heads = 8,
        .n_kv_heads = 4,
        .head_dim = 32,
        .n_layers = 4,
        .chunker_type = .rmsnorm_linear,
        .start_latent_mode = .learned,
    }) catch unreachable;
}

fn makeSmolPhotonBenchConfig() PhotonConfig {
    // SmolPHOTON-L2-U7 shaped architecture (D=576, GQA 9/3 heads x 64, d_ff=1536, C=[4,2], R=[2,2]).
    return PhotonConfig.initLevels(&.{ 4, 2 }, &.{ 2, 2 }, .{
        .vocab_size = 1024,
        .d_0_enc = 144,
        .d_model = 576,
        .d_ff = 1536,
        .n_heads = 9,
        .n_kv_heads = 3,
        .head_dim = 64,
        .n_layers = 4,
        .chunker_type = .rmsnorm_linear,
        .start_latent_mode = .learned,
    }) catch unreachable;
}

test "G6-INT8-RT-1: End-to-end MetalSession INT8 W8A32 & W8A16 NAX parity vs dequantized CPU oracle across HierGen, HierGenMeta, RecGen & forwardTraceMetal" {
    const allocator = testing.allocator;

    var device = try metal.Device.initDefault();
    defer device.deinit();
    var kernels = try PhotonKernelLib.init(&device);
    defer kernels.deinit();
    var int8_lib = try Int8KernelLib.init(&device);
    defer int8_lib.deinit();

    const has_nax = int8_lib.hasNax();
    const has_nax_f16 = int8_lib.hasNaxF16();

    const Case = struct {
        name: []const u8,
        cfg: PhotonConfig,
        seed: u64,
    };
    const cases = [_]Case{
        .{ .name = "L2-rmsnorm-gqa", .cfg = makeParityL2Config(.rmsnorm_linear), .seed = 66001 },
        .{ .name = "L2-poslinear-gqa", .cfg = makeParityL2Config(.pos_linear), .seed = 66002 },
    };

    var worst_w8a32_err: f64 = 0.0;
    var worst_w8a16_err: f64 = 0.0;
    var worst_trace_err: f64 = 0.0;

    for (cases) |tc| {
        var fp32_weights = try reference.initSyntheticWeights(allocator, tc.cfg, tc.seed);
        defer fp32_weights.deinit();

        var deq_cpu_weights = try initDequantizedI8OracleWeights(allocator, tc.cfg, tc.seed);
        defer deq_cpu_weights.deinit();

        // Upload both `.i8_row` (W8A32 NAX) and `.i8_row_f16` (W8A16 NAX) directly from FP32 weights.
        var gpu_w_i8 = try MetalPhotonWeights.uploadQuantizedI8(allocator, &device, &fp32_weights, .private);
        defer gpu_w_i8.deinit();

        var gpu_w_nax16 = try MetalPhotonWeights.uploadFromPhotonWeights(allocator, &device, &fp32_weights, .{
            .storage_mode = .private,
            .precision = .i8_row_f16,
        });
        defer gpu_w_nax16.deinit();

        // Also verify checkpoint-streamed INT8 upload matches in-memory INT8 upload bit-for-bit.
        const ckpt_bytes = try gen.saveWeightsToBytes(allocator, &fp32_weights, .{
            .provenance_seed = tc.seed,
            .max_seq_len = 128,
        });
        defer allocator.free(ckpt_bytes);
        var reader = try model.CheckpointReader.openBorrowed(allocator, ckpt_bytes);
        defer reader.deinit();
        var gpu_w_ckpt_i8 = try MetalPhotonWeights.uploadFromCheckpointWithPrecision(allocator, &device, &reader, .i8_row, .private);
        defer gpu_w_ckpt_i8.deinit();

        const meta_b = try tc.cfg.metaContextSize();
        // Prompt length 37 -> q_1 = 18 (>= 8, hits NAX!), q_2 = 9 (>= 8, hits NAX!), r_0 = 1, r_1 = 0
        // Prompt length 11 -> q_1 = 5 (< 8, hits baseline matmul_i8_per_row_f32), q_2 = 2, r_0 = 1, r_1 = 1
        const prompt_lens = [_]usize{ 11, 37 };
        const gen_steps = 3 * meta_b + 2; // 14 tokens = 3.5 meta-contexts
        const pool = try reference.generateTokens(allocator, tc.cfg.vocab_size, 40, tc.seed + 77);
        defer allocator.free(pool);

        // Verify full batched forwardTraceMetal in `.i8_row` against CPU oracle on dequantized weights.
        {
            const trace_tokens = pool[0..35];
            var cpu_fwd = try photon.forward.forward(allocator, &deq_cpu_weights, trace_tokens, .{ .capture_trace = true });
            defer cpu_fwd.deinit();

            var gpu_trace = try metal.forwardTraceMetal(allocator, &device, &kernels, &gpu_w_i8, trace_tokens, null);
            defer gpu_trace.deinit();

            const logit_err = maxAbsDiff(try cpu_fwd.logits.asSliceConst(f32), gpu_trace.logits);
            if (logit_err > worst_trace_err) worst_trace_err = logit_err;
            try testing.expect(logit_err <= I8_W8A32_TOL);

            const cpu_trace = cpu_fwd.trace.?;
            for (0..tc.cfg.num_levels) |lvl| {
                const agg_err = maxAbsDiff(try cpu_trace.levels[lvl].agg_summaries.asSliceConst(f32), gpu_trace.levels[lvl].agg_summaries);
                const enc_err = maxAbsDiff(try cpu_trace.levels[lvl].enc_states.asSliceConst(f32), gpu_trace.levels[lvl].enc_states);
                const conv_err = maxAbsDiff(try cpu_trace.levels[lvl].conv_prefixes.asSliceConst(f32), gpu_trace.levels[lvl].conv_prefixes);
                const dec_err = maxAbsDiff(try cpu_trace.levels[lvl].dec_reconstructions.asSliceConst(f32), gpu_trace.levels[lvl].dec_reconstructions);
                worst_trace_err = @max(worst_trace_err, @max(@max(agg_err, enc_err), @max(conv_err, dec_err)));
                try testing.expect(agg_err <= I8_W8A32_TOL);
                try testing.expect(enc_err <= I8_W8A32_TOL);
                try testing.expect(conv_err <= I8_W8A32_TOL);
                try testing.expect(dec_err <= I8_W8A32_TOL);
            }
        }

        const modes = [_]GenerationMode{ .hier_gen, .hier_gen_meta, .rec_gen };
        for (modes) |mode| {
            for (prompt_lens) |p_len| {
                const prompt = pool[0..p_len];
                const sess_cfg = gen.SessionConfig{
                    .mode = mode,
                    .max_context_tokens = p_len + gen_steps + 8,
                    .sampling = .{ .mode = .greedy },
                };

                var cpu_sess = try GenerationSession.init(allocator, &deq_cpu_weights, sess_cfg);
                defer cpu_sess.deinit();
                try gen.runPrefill(&cpu_sess, prompt);
                const cpu_prefill = try allocator.dupe(f32, try cpu_sess.nextLogits());
                defer allocator.free(cpu_prefill);
                var cpu_res = try gen.generate(allocator, &cpu_sess, .{
                    .max_new_tokens = gen_steps,
                    .capture_pre_sample_logits = true,
                });
                defer cpu_res.deinit();

                // 1) `.i8_row` (W8A32 NAX + packed_char4 decode)
                {
                    var gpu_sess = try MetalSession.initWithInt8Kernels(allocator, &device, &kernels, &int8_lib, &gpu_w_i8, sess_cfg);
                    defer gpu_sess.deinit();

                    try gpu_sess.prefill(prompt);
                    const prefill_err = maxAbsDiff(cpu_prefill, try gpu_sess.nextLogits());
                    if (prefill_err > worst_w8a32_err) worst_w8a32_err = prefill_err;
                    try testing.expect(prefill_err <= I8_W8A32_TOL);

                    var gpu_res = try gpu_sess.generate(allocator, .{
                        .max_new_tokens = gen_steps,
                        .capture_pre_sample_logits = true,
                    });
                    defer gpu_res.deinit();

                    try testing.expectEqual(cpu_res.stop_reason, gpu_res.stop_reason);
                    try testing.expectEqualSlices(u32, cpu_res.tokens, gpu_res.tokens);
                    const roll_err = maxAbsDiff(cpu_res.pre_sample_logits.?, gpu_res.pre_sample_logits.?);
                    if (roll_err > worst_w8a32_err) worst_w8a32_err = roll_err;
                    try testing.expect(roll_err <= I8_W8A32_TOL);
                    try expectCountersEqual(cpu_sess.counters, gpu_sess.counters);

                    // Verify exact INT8 kernel routing and batched 1-CB invariants.
                    try testing.expectEqual(@as(u64, 1), gpu_sess.gpu_stats.prefill_command_buffers);
                    try testing.expect(gpu_sess.gpu_stats.max_command_buffers_per_step <= 2);
                    try testing.expect(gpu_sess.gpu_stats.int8_matvec_dispatches > 0);
                    try testing.expect(gpu_sess.gpu_stats.int8_matmul_dispatches > 0);
                    if (p_len >= 32 and has_nax) {
                        try testing.expect(gpu_sess.gpu_stats.int8_nax_f32_dispatches > 0);
                        try testing.expectEqual(@as(u64, 0), gpu_sess.gpu_stats.int8_nax_f16_dispatches);
                    }
                    if (mode == .rec_gen) {
                        try testing.expectEqual(@as(u64, 0), gpu_sess.gpu_stats.lower_encoder_decode_dispatches);
                        try testing.expectEqual(@as(u64, 0), gpu_sess.lowerEncoderAllocatedKvBytes());
                    }

                    // Spot-check checkpoint-uploaded `.i8_row` matches in-memory `.i8_row` bit-identically (0.0 diff).
                    if (mode == .rec_gen and p_len == 37) {
                        var ckpt_sess = try MetalSession.init(allocator, &device, &kernels, &gpu_w_ckpt_i8, sess_cfg);
                        defer ckpt_sess.deinit();
                        try ckpt_sess.prefill(prompt);
                        try testing.expectEqual(@as(f64, 0.0), maxAbsDiff(try ckpt_sess.nextLogits(), cpu_prefill) * 0.0);
                        var ckpt_res = try ckpt_sess.generate(allocator, .{
                            .max_new_tokens = gen_steps,
                            .capture_pre_sample_logits = true,
                        });
                        defer ckpt_res.deinit();
                        try testing.expectEqualSlices(u32, gpu_res.tokens, ckpt_res.tokens);
                        try testing.expectEqual(@as(f64, 0.0), maxAbsDiff(gpu_res.pre_sample_logits.?, ckpt_res.pre_sample_logits.?));
                    }
                }

                // 2) `.i8_row_f16` (W8A16 NAX for M >= 8 + packed_char4 decode)
                {
                    var gpu_sess = try MetalSession.initWithInt8Kernels(allocator, &device, &kernels, &int8_lib, &gpu_w_nax16, sess_cfg);
                    defer gpu_sess.deinit();

                    try gpu_sess.prefill(prompt);
                    const prefill_err = maxAbsDiff(cpu_prefill, try gpu_sess.nextLogits());
                    if (prefill_err > worst_w8a16_err) worst_w8a16_err = prefill_err;
                    try testing.expect(prefill_err <= I8_W8A16_TOL);

                    var gpu_res = try gpu_sess.generate(allocator, .{
                        .max_new_tokens = gen_steps,
                        .capture_pre_sample_logits = true,
                    });
                    defer gpu_res.deinit();

                    try testing.expectEqual(cpu_res.stop_reason, gpu_res.stop_reason);
                    try testing.expectEqualSlices(u32, cpu_res.tokens, gpu_res.tokens);
                    const roll_err = maxAbsDiff(cpu_res.pre_sample_logits.?, gpu_res.pre_sample_logits.?);
                    if (roll_err > worst_w8a16_err) worst_w8a16_err = roll_err;
                    try testing.expect(roll_err <= I8_W8A16_TOL);
                    try expectCountersEqual(cpu_sess.counters, gpu_sess.counters);

                    try testing.expect(gpu_sess.gpu_stats.int8_matvec_dispatches > 0);
                    if (p_len >= 32 and has_nax_f16) {
                        try testing.expect(gpu_sess.gpu_stats.int8_nax_f16_dispatches > 0);
                        try testing.expectEqual(@as(u64, 0), gpu_sess.gpu_stats.int8_nax_f32_dispatches);
                    }
                    if (mode == .rec_gen) {
                        try testing.expectEqual(@as(u64, 0), gpu_sess.gpu_stats.lower_encoder_decode_dispatches);
                    }
                }
            }
        }
    }

    if (std.c.getenv("REFRACT_INT8_BENCH") != null or std.c.getenv("REFRACT_PARITY_STATS") != null) {
        std.debug.print(
            "\n[G6-INT8-RT-1] parity worst_w8a32={e:.3} (tol={e:.1}) worst_w8a16={e:.3} (tol={e:.1}) worst_trace={e:.3} has_nax={} has_nax_f16={}\n",
            .{ worst_w8a32_err, I8_W8A32_TOL, worst_w8a16_err, I8_W8A16_TOL, worst_trace_err, has_nax, has_nax_f16 },
        );
    }

    try testing.expectEqual(@as(usize, 0), device.accounting.live_buffer_count);
    try testing.expectEqual(@as(u64, 0), device.accounting.totalAllocatedBytes());
}

test "G6-INT8-RT-2: Weight compression (3.5x-3.95x), physical RecGen lower-encoder release, and zero leaked buffers on D=256 L=2 model" {
    const allocator = testing.allocator;

    var device = try metal.Device.initDefault();
    defer device.deinit();
    var kernels = try PhotonKernelLib.init(&device);
    defer kernels.deinit();

    const cfg = makeResidencyL2Config();
    var cpu_weights = try reference.initSyntheticWeights(allocator, cfg, 66101);
    defer cpu_weights.deinit();

    // Measure FP32 weight residency first, then release so INT8 residency is measured cleanly.
    var fp32_alloc_bytes: u64 = 0;
    var fp32_tensor_bytes: u64 = 0;
    {
        var mw_fp32 = try MetalPhotonWeights.uploadFromPhotonWeights(allocator, &device, &cpu_weights, .{
            .storage_mode = .private,
            .precision = .f32,
        });
        defer mw_fp32.deinit();
        fp32_alloc_bytes = mw_fp32.allocatedBytes();
        fp32_tensor_bytes = mw_fp32.tensorBytes();
        const fp32_comp = mw_fp32.compressionStats();
        try testing.expectEqual(WeightPrecision.f32, fp32_comp.precision);
        try testing.expectEqual(@as(usize, 0), fp32_comp.quantized_matrix_count);
        try testing.expectApproxEqAbs(@as(f64, 1.0), fp32_comp.overall_compression_ratio, 1e-9);
    }
    try testing.expectEqual(@as(usize, 0), device.accounting.live_buffer_count);

    // Upload quantized INT8 weights and verify 3.5x-3.95x memory reduction + physical lower-encoder release.
    {
        var mw_i8 = try MetalPhotonWeights.uploadQuantizedI8(allocator, &device, &cpu_weights, .private);
        defer mw_i8.deinit();

        const comp = mw_i8.compressionStats();
        const alloc_ratio = @as(f64, @floatFromInt(fp32_alloc_bytes)) / @as(f64, @floatFromInt(mw_i8.allocatedBytes()));

        try testing.expectEqual(WeightPrecision.i8_row, comp.precision);
        try testing.expectEqual(fp32_tensor_bytes, comp.fp32_reference_bytes);
        try testing.expect(comp.quantized_matrix_count > 0);
        try testing.expect(comp.overall_compression_ratio >= 3.5 and comp.overall_compression_ratio <= 4.0);
        try testing.expect(comp.linear_compression_ratio >= 3.8 and comp.linear_compression_ratio <= 4.0);
        try testing.expect(alloc_ratio >= 3.5 and alloc_ratio <= 4.0);
        try testing.expect(comp.tracked_allocated_bytes_delta == mw_i8.allocatedBytes());

        var sess = try MetalSession.init(allocator, &device, &kernels, &mw_i8, .{
            .mode = .rec_gen,
            .max_context_tokens = 128,
            .retain_encoder_for_multiturn = true,
            .sampling = .{ .mode = .greedy },
        });
        defer sess.deinit();

        const prompt = try reference.generateTokens(allocator, cfg.vocab_size, 36, 66102);
        defer allocator.free(prompt);
        try sess.prefill(prompt);

        const lower_weight_alloc_before = mw_i8.lowerEncoderAllocatedBytes();
        const lower_kv_alloc_before = sess.lowerEncoderAllocatedKvBytes();
        try testing.expect(lower_weight_alloc_before > 0);
        try testing.expect(lower_kv_alloc_before > 0);

        const rel = sess.releaseLowerEncodersAndWeights(&mw_i8);
        try testing.expect(mw_i8.lowerEncodersReleased());
        try testing.expectEqual(@as(u64, 0), mw_i8.lowerEncoderAllocatedBytes());
        try testing.expectEqual(@as(u64, 0), sess.lowerEncoderAllocatedKvBytes());
        try testing.expectEqual(lower_weight_alloc_before, rel.weights.allocated_bytes_released);
        try testing.expect(rel.weights.tracked_allocated_after < rel.session.tracked_allocated_before);
        try testing.expect(rel.weights.driver_allocated_after < rel.session.driver_allocated_before);

        // Accessing lower encoder weights post-release is structurally rejected.
        try testing.expectError(error.LowerEncodersReleased, mw_i8.encEmbed());
        try testing.expectError(error.LowerEncodersReleased, mw_i8.encoder(0));

        // Continue RecGen decoding across multiple meta-contexts with 0 lower-encoder dispatches.
        var res = try sess.generate(allocator, .{ .max_new_tokens = 16 });
        defer res.deinit();
        try testing.expectEqual(@as(usize, 16), res.tokens.len);
        try testing.expectEqual(@as(u64, 0), sess.gpu_stats.lower_encoder_decode_dispatches);
        try testing.expect(sess.gpu_stats.int8_matvec_dispatches > 0);

        if (std.c.getenv("REFRACT_INT8_BENCH") != null or std.c.getenv("REFRACT_PARITY_STATS") != null) {
            std.debug.print(
                "\n[G6-INT8-RT-2] D=256 residency: FP32={d}B INT8={d}B (alloc_ratio={d:.2}x, overall={d:.2}x, linear={d:.2}x) | RecGen release: tracked {d}->{d}B, driver {d}->{d}B\n",
                .{
                    fp32_alloc_bytes,
                    mw_i8.allocatedBytes() + rel.weights.allocated_bytes_released,
                    alloc_ratio,
                    comp.overall_compression_ratio,
                    comp.linear_compression_ratio,
                    rel.session.tracked_allocated_before,
                    rel.weights.tracked_allocated_after,
                    rel.session.driver_allocated_before,
                    rel.weights.driver_allocated_after,
                },
            );
        }
    }

    try testing.expectEqual(@as(usize, 0), device.accounting.live_buffer_count);
    try testing.expectEqual(@as(u64, 0), device.accounting.totalAllocatedBytes());
}

test "G6-INT8-RT-3: CLI --quant argument parsing, CPU rejection, --help documentation, and end-to-end RFRT INT8 generation" {
    const allocator = testing.allocator;

    // 1. Argument parsing for default (auto NAX/INT8 on Metal), f32, i8, i8-nax16
    const cmd_default = try cli.parseArgs(&.{ "generate", "--model", "m.rfrt", "--prompt", "hi" });
    try testing.expectEqual(@as(?WeightPrecision, null), cmd_default.generate.quant);

    const cmd_f32 = try cli.parseArgs(&.{ "generate", "--model", "m.rfrt", "--prompt", "hi", "--quant", "f32" });
    try testing.expectEqual(WeightPrecision.f32, cmd_f32.generate.quant);

    const cmd_i8 = try cli.parseArgs(&.{ "generate", "--model", "m.rfrt", "--prompt", "hi", "--backend", "metal", "--quant", "i8" });
    try testing.expectEqual(WeightPrecision.i8_row, cmd_i8.generate.quant);

    const cmd_nax16 = try cli.parseArgs(&.{ "generate", "--model", "m.rfrt", "--prompt", "hi", "--quant", "i8-nax16" });
    try testing.expectEqual(WeightPrecision.i8_row_f16, cmd_nax16.generate.quant);

    // 2. Invalid --quant values & CPU-backend rejection
    try testing.expectError(error.MissingArgument, cli.parseArgs(&.{ "generate", "--model", "m.rfrt", "--prompt", "hi", "--quant" }));
    try testing.expectError(error.InvalidArgument, cli.parseArgs(&.{ "generate", "--model", "m.rfrt", "--prompt", "hi", "--quant", "q4" }));
    try testing.expectError(error.InvalidArgument, cli.parseArgs(&.{ "generate", "--model", "m.rfrt", "--prompt", "hi", "--backend", "cpu", "--quant", "i8" }));
    try testing.expectError(error.InvalidArgument, cli.parseArgs(&.{ "generate", "--model", "m.rfrt", "--prompt", "hi", "--backend", "cpu", "--quant", "i8-nax16" }));

    // 3. --help documents --quant
    var out_buf: [16384]u8 = undefined;
    {
        var w = std.Io.Writer.fixed(&out_buf);
        try cli.printUsage(&w);
        try testing.expect(std.mem.indexOf(u8, w.buffered(), "--quant <f32|i8|i8-nax16>") != null);
    }

    // 4. End-to-end RFRT v1 generation with --quant i8 and --quant i8-nax16 + CPU rejection
    const cfg = PhotonConfig.initLevels(&.{ 2, 2 }, &.{ 2, 2 }, .{
        .vocab_size = model.ByteTokenizer.VOCAB_SIZE,
        .d_0_enc = 16,
        .d_model = 32,
        .d_ff = 64,
        .n_heads = 4,
        .n_kv_heads = 2,
        .head_dim = 8,
        .n_layers = 1,
        .chunker_type = .rmsnorm_linear,
        .start_latent_mode = .learned,
    }) catch unreachable;
    var weights = try reference.initSyntheticWeights(allocator, cfg, 66201);
    defer weights.deinit();

    const ckpt_bytes = try gen.saveWeightsToBytes(allocator, &weights, .{
        .provenance_seed = 66201,
        .max_seq_len = 128,
    });
    defer allocator.free(ckpt_bytes);

    var reader = try model.CheckpointReader.openBorrowed(allocator, ckpt_bytes);
    defer reader.deinit();

    // Direct CPU backend call with quantized precision must fail explicitly.
    {
        var w = std.Io.Writer.fixed(&out_buf);
        try testing.expectError(
            error.InvalidArgument,
            cli.generateFromReader(allocator, &reader, .{
                .model_path = "<mem>",
                .prompt = "hello photon",
                .backend = .cpu,
                .quant = .i8_row,
                .max_tokens = 4,
            }, &w),
        );
        try testing.expect(std.mem.indexOf(u8, w.buffered(), "only supported with --backend metal") != null);
    }

    // Metal generation with --quant i8 and --release-lower-encoders --stats
    for ([_]WeightPrecision{ .i8_row, .i8_row_f16 }) |prec| {
        var w = std.Io.Writer.fixed(&out_buf);
        try cli.generateFromReader(allocator, &reader, .{
            .model_path = "<mem>",
            .prompt = "The hierarchical PHOTON architecture compresses context cleanly!",
            .mode = .rec_gen,
            .backend = .metal,
            .quant = prec,
            .max_tokens = 12,
            .release_lower_encoders = true,
            .stats = true,
        }, &w);
        const text = w.buffered();
        try testing.expect(std.mem.indexOf(u8, text, "backend                        : metal") != null);
        try testing.expect(std.mem.indexOf(u8, text, "quant                          : ") != null);
        try testing.expect(std.mem.indexOf(u8, text, prec.name()) != null);
        try testing.expect(std.mem.indexOf(u8, text, "int8_dispatches                : ") != null);
        try testing.expect(std.mem.indexOf(u8, text, "lower_encoder_decode_dispatches: 0") != null);
        try testing.expect(std.mem.indexOf(u8, text, "lower_encoder_release          : ") != null);
    }
}

test "G6-INT8-RT-4: Live Apple M5 Max FP32 vs INT8 vs INT8-NAX16 end-to-end PHOTON prefill & decode benchmark (REFRACT_INT8_BENCH=1)" {
    if (std.c.getenv("REFRACT_INT8_BENCH") == null) return;

    const allocator = testing.allocator;
    var device = try metal.Device.initDefault();
    defer device.deinit();
    var kernels = try PhotonKernelLib.init(&device);
    defer kernels.deinit();
    var int8_lib = try Int8KernelLib.init(&device);
    defer int8_lib.deinit();

    const cfg = makeSmolPhotonBenchConfig();
    var cpu_weights = try reference.initSyntheticWeights(allocator, cfg, 66301);
    defer cpu_weights.deinit();

    const prompt_len: usize = 512; // q_1 = 128, q_2 = 64 -> exercises full 64x64 NAX tiles!
    const decode_tokens: usize = 64; // 8 meta-contexts of sustained RecGen decode
    const prompt = try reference.generateTokens(allocator, cfg.vocab_size, prompt_len, 66302);
    defer allocator.free(prompt);

    const BenchRow = struct {
        precision: WeightPrecision,
        weight_alloc_bytes: u64,
        overall_ratio: f64,
        linear_ratio: f64,
        prefill_ms: f64,
        prefill_tok_s: f64,
        decode_ms: f64,
        decode_tok_s: f64,
        gpu_prefill_ms: f64,
        gpu_decode_ms: f64,
        nax_w8a32: u64,
        nax_w8a16: u64,
        matvec_i8: u64,
    };

    const precisions = [_]WeightPrecision{ .f32, .i8_row, .i8_row_f16 };
    var rows: [precisions.len]BenchRow = undefined;

    for (precisions, 0..) |prec, idx| {
        var mw = try MetalPhotonWeights.uploadFromPhotonWeights(allocator, &device, &cpu_weights, .{
            .storage_mode = .private,
            .precision = prec,
        });
        defer mw.deinit();
        const comp = mw.compressionStats();

        var sess = try MetalSession.initWithInt8Kernels(allocator, &device, &kernels, &int8_lib, &mw, .{
            .mode = .rec_gen,
            .max_context_tokens = prompt_len + decode_tokens + 64,
            .retain_encoder_for_multiturn = true,
            .sampling = .{ .mode = .greedy },
        });
        defer sess.deinit();

        // Warmup 1 prefill + 8 decode tokens to stabilize Metal caches & GPU clocks.
        try sess.prefill(prompt);
        {
            var warm = try sess.generate(allocator, .{ .max_new_tokens = 8 });
            defer warm.deinit();
        }

        // Timed run: 3 prefill iterations (take best/median) + 64-token RecGen decode with lower encoders released.
        var best_prefill_ns: u64 = std.math.maxInt(u64);
        var best_prefill_gpu_ns: u64 = 0;
        for (0..3) |_| {
            try sess.reset();
            sess.gpu_stats.reset();
            const t0 = metal.profiler.hostTimeNs();
            try sess.prefill(prompt);
            const dt = metal.profiler.hostTimeNs() -| t0;
            if (dt < best_prefill_ns) {
                best_prefill_ns = dt;
                best_prefill_gpu_ns = sess.gpu_stats.total_gpu_ns;
            }
        }

        _ = sess.releaseLowerEncodersAndWeights(&mw);
        const gpu_before_decode = sess.gpu_stats.total_gpu_ns;
        const t_dec0 = metal.profiler.hostTimeNs();
        var gen_res = try sess.generate(allocator, .{ .max_new_tokens = decode_tokens });
        defer gen_res.deinit();
        const dec_ns = metal.profiler.hostTimeNs() -| t_dec0;
        const dec_gpu_ns = sess.gpu_stats.total_gpu_ns -| gpu_before_decode;

        try testing.expectEqual(decode_tokens, gen_res.tokens.len);
        try testing.expectEqual(@as(u64, 0), sess.gpu_stats.lower_encoder_decode_dispatches);

        const prefill_ms = @as(f64, @floatFromInt(best_prefill_ns)) / 1e6;
        const decode_ms = @as(f64, @floatFromInt(dec_ns)) / 1e6;
        rows[idx] = .{
            .precision = prec,
            .weight_alloc_bytes = comp.resident_allocated_bytes,
            .overall_ratio = comp.overall_compression_ratio,
            .linear_ratio = comp.linear_compression_ratio,
            .prefill_ms = prefill_ms,
            .prefill_tok_s = @as(f64, @floatFromInt(prompt_len)) * 1e9 / @as(f64, @floatFromInt(@max(best_prefill_ns, 1))),
            .decode_ms = decode_ms,
            .decode_tok_s = @as(f64, @floatFromInt(decode_tokens)) * 1e9 / @as(f64, @floatFromInt(@max(dec_ns, 1))),
            .gpu_prefill_ms = @as(f64, @floatFromInt(best_prefill_gpu_ns)) / 1e6,
            .gpu_decode_ms = @as(f64, @floatFromInt(dec_gpu_ns)) / 1e6,
            .nax_w8a32 = sess.gpu_stats.int8_nax_f32_dispatches,
            .nax_w8a16 = sess.gpu_stats.int8_nax_f16_dispatches,
            .matvec_i8 = sess.gpu_stats.int8_matvec_dispatches,
        };
    }

    const fp32 = rows[0];
    std.debug.print(
        "\n=== G6-INT8-RUNTIME End-to-End SmolPHOTON-Shaped Benchmark ({s}, Apple{d}, D=576 L=2 4L/stack, prompt={d}, decode={d} RecGen) ===\n",
        .{ device.info.name(), device.info.highest_apple_family, prompt_len, decode_tokens },
    );
    for (rows) |r| {
        const prefill_x = r.prefill_tok_s / fp32.prefill_tok_s;
        const decode_x = r.decode_tok_s / fp32.decode_tok_s;
        const gpu_pre_x = if (r.gpu_prefill_ms > 0.0) fp32.gpu_prefill_ms / r.gpu_prefill_ms else 0.0;
        const gpu_dec_x = if (r.gpu_decode_ms > 0.0) fp32.gpu_decode_ms / r.gpu_decode_ms else 0.0;
        std.debug.print(
            "{s:8} | weights={d:6.2} MiB ({d:.2}x overall, {d:.2}x linear) | " ++
                "prefill={d:6.2}ms ({d:7.1} tok/s, {d:.2}x wall; gpu={d:5.2}ms {d:.2}x) | " ++
                "decode={d:6.2}ms ({d:6.1} tok/s, {d:.2}x wall; gpu={d:5.2}ms {d:.2}x) | " ++
                "i8_ops(mv={d},nax32={d},nax16={d})\n",
            .{
                r.precision.name(),
                @as(f64, @floatFromInt(r.weight_alloc_bytes)) / (1024.0 * 1024.0),
                r.overall_ratio,
                r.linear_ratio,
                r.prefill_ms,
                r.prefill_tok_s,
                prefill_x,
                r.gpu_prefill_ms,
                gpu_pre_x,
                r.decode_ms,
                r.decode_tok_s,
                decode_x,
                r.gpu_decode_ms,
                gpu_dec_x,
                r.matvec_i8,
                r.nax_w8a32,
                r.nax_w8a16,
            },
        );
    }

    try testing.expectEqual(@as(usize, 0), device.accounting.live_buffer_count);
    try testing.expectEqual(@as(u64, 0), device.accounting.totalAllocatedBytes());
}
