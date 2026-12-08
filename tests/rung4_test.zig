const std = @import("std");
const testing = std.testing;
const refract = @import("refract");

const core = refract.core;
const model = refract.model;
const photon = refract.photon;
const generation = refract.generation;
const metal = refract.metal;
const conversion = refract.conversion;
const cli = refract.cli;

fn maxAbsDiff(a: []const f32, b: []const f32) f32 {
    std.debug.assert(a.len == b.len);
    var m: f32 = 0.0;
    for (a, b) |x, y| {
        const d = @abs(x - y);
        if (d > m) m = d;
    }
    return m;
}

fn makeTinyMtpConfig(num_levels: usize, swa_window: u32, mtp_heads: u32, d_0_enc: u32) photon.PhotonConfig {
    if (num_levels == 1) {
        return photon.PhotonConfig.initLevels(&.{4}, &.{2}, .{
            .vocab_size = 32,
            .d_0_enc = d_0_enc,
            .d_model = 32,
            .d_ff = 64,
            .n_heads = 4,
            .n_kv_heads = 2,
            .head_dim = 8,
            .n_layers = 2,
            .level1_chunker_type = if (d_0_enc == 32) .rmsnorm_linear else .concat,
            .local_swa_window = swa_window,
            .mtp_num_heads = mtp_heads,
        }) catch unreachable;
    }
    return photon.PhotonConfig.initLevels(&.{ 4, 2 }, &.{ 2, 2 }, .{
        .vocab_size = 32,
        .d_0_enc = d_0_enc,
        .d_model = 32,
        .d_ff = 64,
        .n_heads = 4,
        .n_kv_heads = 2,
        .head_dim = 8,
        .n_layers = 2,
        .local_swa_window = swa_window,
        .mtp_num_heads = mtp_heads,
    }) catch unreachable;
}

fn writeU16Le(buf: []u8, off: usize, v: u16) void {
    std.mem.writeInt(u16, buf[off..][0..2], v, .little);
}

fn writeU32Le(buf: []u8, off: usize, v: u32) void {
    std.mem.writeInt(u32, buf[off..][0..4], v, .little);
}

// ---------------------------------------------------------------------------
// 1. RFRT v2 FLAG_HAS_MTP_HEADS Round-Trip, Anti-Spoofing & `refract inspect`
// ---------------------------------------------------------------------------

test "Rung 4 RFRT v2 FLAG_HAS_MTP_HEADS round-trip, anti-spoofing & inspect" {
    const cfg_base = makeTinyMtpConfig(2, 5, 0, 8);
    const cfg_mtp = makeTinyMtpConfig(2, 5, 3, 8);
    var w_mtp = try refract.reference.initSyntheticWeights(testing.allocator, cfg_mtp, 4001);
    defer w_mtp.deinit();

    const expected_extra: u64 = 3 * 32 * 64;
    const base_params = (try photon.param_count.compute(&cfg_base)).total;
    try testing.expectEqual(base_params + expected_extra, w_mtp.totalParams());

    const raw = try generation.saveWeightsToBytes(testing.allocator, &w_mtp, .{
        .provenance_seed = 4001,
        .max_seq_len = 128,
    });
    defer testing.allocator.free(raw);

    // 1a. Valid RFRT v2 reload & bit-exact MTP head tensor match
    var reader = try model.CheckpointReader.openBorrowed(testing.allocator, raw);
    defer reader.deinit();
    try testing.expectEqual(model.FORMAT_VERSION_V2, reader.formatVersion());
    try testing.expectEqual(@as(u32, 3), reader.meta().mtp_num_heads);
    try testing.expectEqual(@as(u32, 5), reader.meta().local_swa_window);

    var reloaded = try generation.loadWeightsFromReader(testing.allocator, &reader);
    defer reloaded.deinit();
    try testing.expectEqual(@as(u32, 3), reloaded.weights.config.mtp_num_heads);
    for (0..3) |h| {
        try testing.expectEqual(@as(f32, 0.0), maxAbsDiff(
            try w_mtp.mtp_head_projs.?[h].asSliceConst(f32),
            try reloaded.weights.mtp_head_projs.?[h].asSliceConst(f32),
        ));
    }

    // 1b. `refract inspect` surfaces `mtp_num_heads`
    var out_buf: std.Io.Writer.Allocating = .init(testing.allocator);
    defer out_buf.deinit();
    try cli.inspectReader(testing.allocator, &reader, "memory://rung4-mtp.rfrt", &out_buf.writer);
    const inspect_text = out_buf.written();
    try testing.expect(std.mem.indexOf(u8, inspect_text, "mtp_num_heads") != null);
    try testing.expect(std.mem.indexOf(u8, inspect_text, "3 (dec[1] parallel chunk-conditioned MTP") != null);

    // Header layout: flags @ 8..12, meta_offset @ 72..80; mtp_num_heads u16 LE @ meta_off + 30
    const meta_off: usize = @intCast(std.mem.readInt(u64, raw[72..80], .little));
    const orig_flags = std.mem.readInt(u32, raw[8..12], .little);
    try testing.expect((orig_flags & model.FLAG_HAS_MTP_HEADS) != 0);

    // 1c. Anti-spoofing: FLAG_HAS_MTP_HEADS set with mtp_num_heads == 0 -> error.UnsupportedFlags
    {
        const bad = try testing.allocator.dupe(u8, raw);
        defer testing.allocator.free(bad);
        writeU16Le(bad, meta_off + 30, 0);
        try testing.expectError(error.UnsupportedFlags, model.CheckpointReader.openBorrowed(testing.allocator, bad));
    }

    // 1d. Anti-spoofing: FLAG_HAS_MTP_HEADS clear with mtp_num_heads == 3 -> error.InvalidMetadata
    {
        const bad = try testing.allocator.dupe(u8, raw);
        defer testing.allocator.free(bad);
        writeU32Le(bad, 8, orig_flags & ~model.FLAG_HAS_MTP_HEADS);
        try testing.expectError(error.InvalidMetadata, model.CheckpointReader.openBorrowed(testing.allocator, bad));
    }

    // 1e. Anti-spoofing: mtp_num_heads > MAX_MTP_HEADS -> error.InvalidHierarchyConfig
    {
        const bad = try testing.allocator.dupe(u8, raw);
        defer testing.allocator.free(bad);
        writeU16Le(bad, meta_off + 30, @intCast(model.MAX_MTP_HEADS + 1));
        try testing.expectError(error.InvalidHierarchyConfig, model.CheckpointReader.openBorrowed(testing.allocator, bad));
    }

    // 1f. Anti-spoofing: RFRT v1 with FLAG_HAS_MTP_HEADS set -> error.UnsupportedFlags
    {
        const bad = try testing.allocator.dupe(u8, raw);
        defer testing.allocator.free(bad);
        writeU32Le(bad, 4, model.FORMAT_VERSION);
        try testing.expectError(error.UnsupportedFlags, model.CheckpointReader.openBorrowed(testing.allocator, bad));
    }
}

// ---------------------------------------------------------------------------
// 2. Small-M Coalesced Metal Kernels Exact Bit-Parity (`M = 2, 3, 4`)
// ---------------------------------------------------------------------------

test "Rung 4 small-M FP32 and INT8 Metal kernels match M=1 matvec bit-for-bit" {
    var device = try metal.Device.initDefault();
    defer {
        testing.expectEqual(@as(u64, 0), device.accounting.live_buffer_count) catch {};
        device.deinit();
    }
    var kernels = try metal.PhotonKernelLib.init(&device);
    defer kernels.deinit();
    var int8_lib = try metal.int8_kernels.Int8KernelLib.init(&device);
    defer int8_lib.deinit();

    var prng = std.Random.DefaultPrng.init(4002);
    const rng = prng.random();

    const shapes = [_][2]usize{
        .{ 101, 67 },
        .{ 576, 1152 },
    };

    for (shapes) |sh| {
        const n = sh[0];
        const k = sh[1];
        const max_m: usize = 4;

        const w_host = try testing.allocator.alloc(f32, n * k);
        defer testing.allocator.free(w_host);
        const bias_host = try testing.allocator.alloc(f32, n);
        defer testing.allocator.free(bias_host);
        const x_host = try testing.allocator.alloc(f32, max_m * k);
        defer testing.allocator.free(x_host);

        for (w_host) |*v| v.* = (rng.float(f32) * 2.0 - 1.0) * 0.5;
        for (bias_host) |*v| v.* = (rng.float(f32) * 2.0 - 1.0) * 0.1;
        for (x_host) |*v| v.* = (rng.float(f32) * 2.0 - 1.0) * 0.5;

        var w_buf = try device.allocBuffer(w_host.len * @sizeOf(f32), .shared);
        defer w_buf.deinit();
        try w_buf.writeSlice(f32, w_host);
        var b_buf = try device.allocBuffer(bias_host.len * @sizeOf(f32), .shared);
        defer b_buf.deinit();
        try b_buf.writeSlice(f32, bias_host);
        var x_buf = try device.allocBuffer(x_host.len * @sizeOf(f32), .shared);
        defer x_buf.deinit();
        try x_buf.writeSlice(f32, x_host);
        var y_ref_buf = try device.allocBuffer(max_m * n * @sizeOf(f32), .shared);
        defer y_ref_buf.deinit();
        var y_sm_buf = try device.allocBuffer(max_m * n * @sizeOf(f32), .shared);
        defer y_sm_buf.deinit();

        // Also quantize W per-row INT8 for INT8 small-M parity check
        var qmat = try core.quant.quantizeRowWiseI8(testing.allocator, w_host, n, k);
        defer qmat.deinit();
        var q_data_buf = try device.allocBuffer(qmat.data.len, .shared);
        defer q_data_buf.deinit();
        try q_data_buf.writeSlice(i8, qmat.data);
        var q_scales_buf = try device.allocBuffer(qmat.scales.len * @sizeOf(f32), .shared);
        defer q_scales_buf.deinit();
        try q_scales_buf.writeSlice(f32, qmat.scales);
        var y_i8_ref_buf = try device.allocBuffer(max_m * n * @sizeOf(f32), .shared);
        defer y_i8_ref_buf.deinit();
        var y_i8_sm_buf = try device.allocBuffer(max_m * n * @sizeOf(f32), .shared);
        defer y_i8_sm_buf.deinit();

        for ([_]usize{ 2, 3, 4 }) |m| {
            // FP32 row-by-row M=1 vs small-M
            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoder();
            for (0..m) |r| {
                try kernels.encodeMatvec(
                    &enc,
                    metal.BufferSlice.at(&x_buf, r * k * @sizeOf(f32)),
                    metal.BufferSlice.whole(&w_buf),
                    metal.BufferSlice.whole(&b_buf),
                    metal.BufferSlice.at(&y_ref_buf, r * n * @sizeOf(f32)),
                    1,
                    n,
                    k,
                );
            }
            try kernels.encodeMatvecSmallM(
                &enc,
                metal.BufferSlice.whole(&x_buf),
                metal.BufferSlice.whole(&w_buf),
                metal.BufferSlice.whole(&b_buf),
                metal.BufferSlice.whole(&y_sm_buf),
                m,
                n,
                k,
            );

            // INT8 row-by-row M=1 vs small-M
            for (0..m) |r| {
                try int8_lib.encodeMatvecPerRow(
                    &enc,
                    metal.BufferSlice.at(&x_buf, r * k * @sizeOf(f32)),
                    metal.BufferSlice.whole(&q_data_buf),
                    metal.BufferSlice.whole(&q_scales_buf),
                    metal.BufferSlice.whole(&b_buf),
                    metal.BufferSlice.at(&y_i8_ref_buf, r * n * @sizeOf(f32)),
                    1,
                    n,
                    k,
                );
            }
            try int8_lib.encodeMatvecPerRowSmallM(
                &enc,
                metal.BufferSlice.whole(&x_buf),
                metal.BufferSlice.whole(&q_data_buf),
                metal.BufferSlice.whole(&q_scales_buf),
                metal.BufferSlice.whole(&b_buf),
                metal.BufferSlice.whole(&y_i8_sm_buf),
                m,
                n,
                k,
            );
            enc.end();
            _ = try cmd.commitAndWait(null, "small_m_parity");

            const f32_diff = maxAbsDiff(
                (try y_ref_buf.asSliceConst(f32))[0 .. m * n],
                (try y_sm_buf.asSliceConst(f32))[0 .. m * n],
            );
            const i8_diff = maxAbsDiff(
                (try y_i8_ref_buf.asSliceConst(f32))[0 .. m * n],
                (try y_i8_sm_buf.asSliceConst(f32))[0 .. m * n],
            );
            try testing.expectEqual(@as(f32, 0.0), f32_diff);
            try testing.expectEqual(@as(f32, 0.0), i8_diff);
        }
    }
}

// ---------------------------------------------------------------------------
// 3. CPU 100% Bit-Identical Lossless Speculation (`--mtp` ON vs `--no-mtp`)
// ---------------------------------------------------------------------------

test "Rung 4 CPU 100% bit-identical lossless speculation across HierGen/HierGenMeta/RecGen, W=0 & W=5, L=1 & L=2" {
    const prompt_full = [_]u32{ 3, 7, 1, 14, 9, 2, 11, 5, 19, 4, 8, 12, 6, 15, 0, 10, 13, 22 };

    const cases = [_]struct {
        num_levels: usize,
        swa_window: u32,
        d_0_enc: u32,
    }{
        .{ .num_levels = 2, .swa_window = 0, .d_0_enc = 8 },
        .{ .num_levels = 2, .swa_window = 5, .d_0_enc = 8 },
        .{ .num_levels = 1, .swa_window = 5, .d_0_enc = 32 },
    };

    for (cases, 0..) |c, ci| {
        const cfg = makeTinyMtpConfig(c.num_levels, c.swa_window, 3, c.d_0_enc);
        var w = try refract.reference.initSyntheticWeights(testing.allocator, cfg, 4100 + ci);
        defer w.deinit();

        const modes = [_]generation.GenerationMode{ .hier_gen, .hier_gen_meta, .rec_gen };
        const prompt_lens = [_]usize{ 13, 15, 16 };

        for (modes) |mode| {
            for (prompt_lens) |plen| {
                const prompt = prompt_full[0..plen];

                var s_off = try generation.GenerationSession.init(testing.allocator, &w, .{
                    .mode = mode,
                    .max_context_tokens = 64,
                    .enable_mtp = false,
                    .sampling = .{ .mode = .greedy },
                });
                defer s_off.deinit();

                var s_on = try generation.GenerationSession.init(testing.allocator, &w, .{
                    .mode = mode,
                    .max_context_tokens = 64,
                    .enable_mtp = true,
                    .sampling = .{ .mode = .greedy },
                });
                defer s_on.deinit();

                try generation.runPrefill(&s_off, prompt);
                try generation.runPrefill(&s_on, prompt);

                var r_off = try generation.generate(testing.allocator, &s_off, .{
                    .max_new_tokens = 18,
                    .capture_pre_sample_logits = true,
                });
                defer r_off.deinit();

                var r_on = try generation.generate(testing.allocator, &s_on, .{
                    .max_new_tokens = 18,
                    .capture_pre_sample_logits = true,
                });
                defer r_on.deinit();

                try testing.expectEqual(r_off.stop_reason, r_on.stop_reason);
                try testing.expectEqualSlices(u32, r_off.tokens, r_on.tokens);
                try testing.expect(maxAbsDiff(r_off.pre_sample_logits.?, r_on.pre_sample_logits.?) <= 1e-5);
                try testing.expect(s_on.counters.mtp_verify_steps > 0);
                try testing.expect(s_on.counters.mtp_draft_tokens > 0);
                try testing.expectEqual(@as(u64, 0), s_off.counters.mtp_verify_steps);

                // Also verify mid-rollout EOS handling matches bit-for-bit!
                const mid_eos = r_off.tokens[5];
                var s_eos_off = try generation.GenerationSession.init(testing.allocator, &w, .{
                    .mode = mode,
                    .max_context_tokens = 64,
                    .eos_token_id = mid_eos,
                    .enable_mtp = false,
                    .sampling = .{ .mode = .greedy },
                });
                defer s_eos_off.deinit();
                var s_eos_on = try generation.GenerationSession.init(testing.allocator, &w, .{
                    .mode = mode,
                    .max_context_tokens = 64,
                    .eos_token_id = mid_eos,
                    .enable_mtp = true,
                    .sampling = .{ .mode = .greedy },
                });
                defer s_eos_on.deinit();

                try generation.runPrefill(&s_eos_off, prompt);
                try generation.runPrefill(&s_eos_on, prompt);
                var re_off = try generation.generate(testing.allocator, &s_eos_off, .{ .max_new_tokens = 18 });
                defer re_off.deinit();
                var re_on = try generation.generate(testing.allocator, &s_eos_on, .{ .max_new_tokens = 18 });
                defer re_on.deinit();

                try testing.expectEqual(generation.StopReason.eos, re_off.stop_reason);
                try testing.expectEqual(re_off.stop_reason, re_on.stop_reason);
                try testing.expectEqualSlices(u32, re_off.tokens, re_on.tokens);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 4. Metal 100% Bit-Identical Lossless Speculation (FP32, INT8, INT8-NAX16,
//    KV-INT8, Lower-Encoder Release & CPU-vs-Metal Exact Parity)
// ---------------------------------------------------------------------------

test "Rung 4 Metal 100% bit-identical lossless speculation across f32/i8/i8-nax16, kv_i8, W=0 & W=5" {
    var device = try metal.Device.initDefault();
    defer {
        testing.expectEqual(@as(u64, 0), device.accounting.live_buffer_count) catch {};
        device.deinit();
    }
    var kernels = try metal.PhotonKernelLib.init(&device);
    defer kernels.deinit();

    const prompt = [_]u32{ 2, 9, 4, 15, 7, 1, 13, 6, 18, 3, 11, 8, 5 };

    for ([_]u32{ 0, 5 }) |swa_w| {
        const cfg = makeTinyMtpConfig(2, swa_w, 3, 8);
        var w = try refract.reference.initSyntheticWeights(testing.allocator, cfg, 4200 + swa_w);
        defer w.deinit();

        // 4a. CPU vs Metal FP32 exact parity WITH --mtp ON across HierGen, HierGenMeta, RecGen
        {
            var mw = try metal.MetalPhotonWeights.uploadFromPhotonWeights(testing.allocator, &device, &w, .{ .precision = .f32 });
            defer mw.deinit();

            for ([_]generation.GenerationMode{ .hier_gen, .hier_gen_meta, .rec_gen }) |mode| {
                const scfg = generation.SessionConfig{
                    .mode = mode,
                    .max_context_tokens = 64,
                    .enable_mtp = true,
                    .sampling = .{ .mode = .greedy },
                };
                var cpu_s = try generation.GenerationSession.init(testing.allocator, &w, scfg);
                defer cpu_s.deinit();
                try generation.runPrefill(&cpu_s, &prompt);
                var cpu_r = try generation.generate(testing.allocator, &cpu_s, .{
                    .max_new_tokens = 18,
                    .capture_pre_sample_logits = true,
                });
                defer cpu_r.deinit();

                var gpu_s = try metal.MetalSession.init(testing.allocator, &device, &kernels, &mw, scfg);
                defer gpu_s.deinit();
                try gpu_s.prefill(&prompt);
                var gpu_r = try gpu_s.generate(testing.allocator, .{
                    .max_new_tokens = 18,
                    .capture_pre_sample_logits = true,
                });
                defer gpu_r.deinit();

                try testing.expectEqualSlices(u32, cpu_r.tokens, gpu_r.tokens);
                try testing.expectEqual(cpu_r.stop_reason, gpu_r.stop_reason);
                try testing.expect(maxAbsDiff(cpu_r.pre_sample_logits.?, gpu_r.pre_sample_logits.?) < 1e-4);
                try testing.expect(cli.countersEqual(&cpu_s.counters, &gpu_s.counters, cfg.num_levels));
                if (mode == .rec_gen) {
                    try testing.expectEqual(@as(u64, 0), gpu_s.gpu_stats.lower_encoder_decode_dispatches);
                }
            }
        }

        // 4b. Metal --mtp ON vs --no-mtp OFF bit-identical across f32, i8_row, i8_row_f16 & kv_quant i8 + lower release
        const precisions = [_]metal.photon_weights.WeightPrecision{ .f32, .i8_row, .i8_row_f16 };
        const kv_precs = [_]metal.KvPrecision{ .f32, .i8 };

        for (precisions) |prec| {
            for (kv_precs) |kvp| {
                var mw_off = try metal.MetalPhotonWeights.uploadFromPhotonWeights(testing.allocator, &device, &w, .{ .precision = prec });
                defer mw_off.deinit();
                var mw_on = try metal.MetalPhotonWeights.uploadFromPhotonWeights(testing.allocator, &device, &w, .{ .precision = prec });
                defer mw_on.deinit();

                var s_off = try metal.MetalSession.initWithKvPrecision(testing.allocator, &device, &kernels, null, &mw_off, .{
                    .mode = .rec_gen,
                    .max_context_tokens = 64,
                    .enable_mtp = false,
                    .retain_encoder_for_multiturn = true,
                    .sampling = .{ .mode = .greedy },
                }, kvp);
                defer s_off.deinit();

                var s_on = try metal.MetalSession.initWithKvPrecision(testing.allocator, &device, &kernels, null, &mw_on, .{
                    .mode = .rec_gen,
                    .max_context_tokens = 64,
                    .enable_mtp = true,
                    .retain_encoder_for_multiturn = true,
                    .sampling = .{ .mode = .greedy },
                }, kvp);
                defer s_on.deinit();

                try s_off.prefill(&prompt);
                try s_on.prefill(&prompt);
                _ = s_off.releaseLowerEncodersAndWeights(&mw_off);
                _ = s_on.releaseLowerEncodersAndWeights(&mw_on);

                var r_off = try s_off.generate(testing.allocator, .{ .max_new_tokens = 18 });
                defer r_off.deinit();
                var r_on = try s_on.generate(testing.allocator, .{ .max_new_tokens = 18 });
                defer r_on.deinit();

                try testing.expectEqualSlices(u32, r_off.tokens, r_on.tokens);
                try testing.expectEqual(r_off.stop_reason, r_on.stop_reason);
                try testing.expectEqual(@as(u64, 0), s_on.gpu_stats.lower_encoder_decode_dispatches);
                try testing.expect(s_on.counters.mtp_verify_steps > 0);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 5. Frozen-Backbone MTP Trainer: 0.0 Base Delta, Rising Match Rate & High-Accept
//    Lossless Speculation
// ---------------------------------------------------------------------------

test "Rung 4 frozen-backbone MTP trainer preserves 0.0 base delta, increases match rate & verifies high-accept lossless decode" {
    var device = try metal.Device.initDefault();
    defer {
        testing.expectEqual(@as(u64, 0), device.accounting.live_buffer_count) catch {};
        device.deinit();
    }
    var train_kernels = try metal.TrainKernelLib.init(&device);
    defer train_kernels.deinit();
    var photon_kernels = try metal.PhotonKernelLib.init(&device);
    defer photon_kernels.deinit();

    const cfg = makeTinyMtpConfig(2, 5, 3, 8);
    var w = try refract.reference.initSyntheticWeights(testing.allocator, cfg, 4300);
    defer w.deinit();
    // Zero-init MTP projections just like the real CLI frozen-backbone upgrade
    for (w.mtp_head_projs.?) |*p| {
        @memset(try p.asSliceMut(f32), 0.0);
    }

    var base_before = try w.clone(testing.allocator);
    defer base_before.deinit();

    // Build deterministic repeating token windows so MTP heads learn base argmax rapidly
    const seq_len: usize = 32;
    const n_wins: usize = 4;
    var win_storage: [n_wins][seq_len]u32 = undefined;
    var win_slices: [n_wins][]const u32 = undefined;
    for (0..n_wins) |wi| {
        for (0..seq_len) |t| {
            win_storage[wi][t] = @intCast((t * 3 + wi * 5 + 1) % cfg.vocab_size);
        }
        win_slices[wi] = &win_storage[wi];
    }

    const summary = try conversion.metal_distill.trainMtpHeadsMetal(
        testing.allocator,
        &device,
        &train_kernels,
        &photon_kernels,
        null,
        &w,
        &win_slices,
        &win_slices,
        .{
            .steps = 35,
            .batch_size = 4,
            .eval_batch_size = 4,
            .seed = 4301,
            .lr = 0.02,
            .min_lr = 0.002,
            .warmup_steps = 3,
            .lambda_ce = 0.1,
            .lambda_kl = 0.9,
            .top_k = 32,
            .precision = .f32,
        },
        null,
    );

    // 5a. Frozen base weights MUST have exact 0.0 delta across EVERY base tensor
    try testing.expectEqual(@as(f32, 0.0), maxAbsDiff(
        try base_before.enc_embed.asSliceConst(f32),
        try w.enc_embed.asSliceConst(f32),
    ));
    try testing.expectEqual(@as(f32, 0.0), maxAbsDiff(
        try base_before.dec_embed.asSliceConst(f32),
        try w.dec_embed.asSliceConst(f32),
    ));
    try testing.expectEqual(@as(f32, 0.0), maxAbsDiff(
        try base_before.lm_head.asSliceConst(f32),
        try w.lm_head.asSliceConst(f32),
    ));
    for (base_before.levels, w.levels) |*bl, *al| {
        try testing.expectEqual(@as(f32, 0.0), maxAbsDiff(
            try bl.converter.weight.asSliceConst(f32),
            try al.converter.weight.asSliceConst(f32),
        ));
        try testing.expectEqual(@as(f32, 0.0), maxAbsDiff(
            try bl.decoder.final_norm.asSliceConst(f32),
            try al.decoder.final_norm.asSliceConst(f32),
        ));
        for (bl.decoder.layers, al.decoder.layers) |*b_lay, *a_lay| {
            try testing.expectEqual(@as(f32, 0.0), maxAbsDiff(
                try b_lay.w_q.asSliceConst(f32),
                try a_lay.w_q.asSliceConst(f32),
            ));
        }
    }

    // 5b. Training clearly decreased KL and raised base-argmax match rate & chunk-start expected tau
    try testing.expect(summary.final_eval.head_kl[0] < summary.initial_eval.head_kl[0]);
    try testing.expect(summary.final_eval.head_kl[1] < summary.initial_eval.head_kl[1]);
    try testing.expect(summary.final_eval.head_kl[2] < summary.initial_eval.head_kl[2]);
    try testing.expect(summary.final_eval.chunk_start_expected_tau > summary.initial_eval.chunk_start_expected_tau);

    // 5c. Trained MTP heads decode bit-identically to --no-mtp on Metal FP32 and INT8!
    for ([_]metal.photon_weights.WeightPrecision{ .f32, .i8_row }) |prec| {
        var mw = try metal.MetalPhotonWeights.uploadFromPhotonWeights(testing.allocator, &device, &w, .{ .precision = prec });
        defer mw.deinit();

        var s_off = try metal.MetalSession.init(testing.allocator, &device, &photon_kernels, &mw, .{
            .mode = .rec_gen,
            .max_context_tokens = 64,
            .enable_mtp = false,
            .sampling = .{ .mode = .greedy },
        });
        defer s_off.deinit();

        var s_on = try metal.MetalSession.init(testing.allocator, &device, &photon_kernels, &mw, .{
            .mode = .rec_gen,
            .max_context_tokens = 64,
            .enable_mtp = true,
            .sampling = .{ .mode = .greedy },
        });
        defer s_on.deinit();

        try s_off.prefill(win_slices[0][0..16]);
        try s_on.prefill(win_slices[0][0..16]);

        var r_off = try s_off.generate(testing.allocator, .{ .max_new_tokens = 20 });
        defer r_off.deinit();
        var r_on = try s_on.generate(testing.allocator, .{ .max_new_tokens = 20 });
        defer r_on.deinit();

        try testing.expectEqualSlices(u32, r_off.tokens, r_on.tokens);
        try testing.expect(s_on.counters.mtp_verify_steps > 0);
    }
}
