const std = @import("std");
const Io = std.Io;
const testing = std.testing;
const refract = @import("refract");

const core = refract.core;
const gen = refract.generation;
const metal = refract.metal;
const model = refract.model;
const photon = refract.photon;
const sched = refract.scheduler;
const serve = refract.serve;
const training = refract.training;

fn initArchFixture(
    allocator: std.mem.Allocator,
    device: *metal.Device,
    precision: metal.photon_weights.WeightPrecision,
    sparse_recall_k: u32,
    swa_window: u32,
) !metal.MetalPhotonWeights {
    var cfg = photon.PhotonConfig{
        .num_levels = 2,
        .vocab_size = model.ByteTokenizer.VOCAB_SIZE,
        .d_0_enc = 16,
        .d_model = 64,
        .d_ff = 128,
        .n_heads = 4,
        .n_kv_heads = 2,
        .head_dim = 16,
        .n_layers = 2,
        .chunker_type = .rmsnorm_linear,
        .start_latent_mode = .learned,
        .local_swa_window = swa_window,
        .sparse_recall_top_k = if (sparse_recall_k > 0) sparse_recall_k else 4,
        .lightning_indexer_dim = 16,
        .lightning_indexer_heads = 2,
    };
    cfg.chunk_sizes[0] = 4;
    cfg.chunk_sizes[1] = 4;
    cfg.prefix_lens[0] = 2;
    cfg.prefix_lens[1] = 2;
    try cfg.validate();

    var host_w = try training.trainer.initTrainablePhotonWeights(allocator, cfg, 20261215);
    defer host_w.deinit();

    return metal.MetalPhotonWeights.uploadFromPhotonWeights(allocator, device, &host_w, .{
        .precision = precision,
    });
}

fn fillDeterministicPrompt(buf: []u32, seed: u64, vocab_size: usize) void {
    var state = seed;
    const vocab_u32: u32 = @intCast(vocab_size);
    for (buf) |*slot| {
        state = state *% 6364136223846793005 +% 1442695040888963407;
        // Keep within printable ASCII byte range (32..126) for clean tokenizer roundtrips.
        const span: u32 = @min(@as(u32, 95), vocab_u32 -| 32);
        slot.* = 32 + @as(u32, @intCast((state >> 32) % span));
    }
}

fn maxAbsDiff(a: []const f32, b: []const f32) f64 {
    std.debug.assert(a.len == b.len);
    var m: f64 = 0.0;
    for (a, b) |x, y| {
        const d = @abs(@as(f64, @floatCast(x)) - @as(f64, @floatCast(y)));
        if (d > m) m = d;
    }
    return m;
}

fn sendHttpPost(
    allocator: std.mem.Allocator,
    io: Io,
    port: u16,
    path: []const u8,
    body: []const u8,
) ![]u8 {
    const addr = try Io.net.IpAddress.parse("127.0.0.1", port);
    const stream = try addr.connect(io, .{ .mode = .stream, .protocol = .tcp });
    defer stream.close(io);

    const raw_req = try std.fmt.allocPrint(
        allocator,
        "POST {s} HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}",
        .{ path, port, body.len, body },
    );
    defer allocator.free(raw_req);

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

fn httpBodySlice(raw_resp: []const u8) ![]const u8 {
    const sep = std.mem.indexOf(u8, raw_resp, "\r\n\r\n") orelse return error.InvalidHttpResponse;
    return raw_resp[sep + 4 ..];
}

test "RUNTIME-ARCH-1: Sampler min_p, repetition/presence/frequency penalties, exact f64 log_softmax logprobs, validation" {
    const allocator = testing.allocator;

    // 1. Validation error cases.
    try testing.expectError(error.InvalidMinP, (gen.SamplingConfig{ .min_p = -0.1 }).validate());
    try testing.expectError(error.InvalidMinP, (gen.SamplingConfig{ .min_p = 1.01 }).validate());
    try testing.expectError(error.InvalidMinP, (gen.SamplingConfig{ .min_p = std.math.nan(f32) }).validate());
    try testing.expectError(error.InvalidRepetitionPenalty, (gen.SamplingConfig{ .repetition_penalty = 0.0 }).validate());
    try testing.expectError(error.InvalidRepetitionPenalty, (gen.SamplingConfig{ .repetition_penalty = -1.0 }).validate());
    try testing.expectError(error.InvalidPresencePenalty, (gen.SamplingConfig{ .presence_penalty = 2.5 }).validate());
    try testing.expectError(error.InvalidPresencePenalty, (gen.SamplingConfig{ .presence_penalty = -2.1 }).validate());
    try testing.expectError(error.InvalidFrequencyPenalty, (gen.SamplingConfig{ .frequency_penalty = 2.1 }).validate());
    try testing.expectError(error.InvalidFrequencyPenalty, (gen.SamplingConfig{ .frequency_penalty = -2.5 }).validate());

    // 2. min_p filtering: preserves tokens with p >= min_p * p_max (and always keeps top-1).
    {
        // Logits: token 2 has max 4.0, token 1 has 3.5 (ratio exp(-0.5) ≈ 0.6065), token 0 has 0.0 (ratio exp(-4) ≈ 0.0183).
        const logits = [_]f32{ 0.0, 3.5, 4.0, -5.0 };
        var sampler = try gen.Sampler.init(.{
            .mode = .stochastic,
            .seed = 12345,
            .temperature = 1.0,
            .min_p = 0.5,
            .top_p = 1.0,
        });
        var saw_1 = false;
        var saw_2 = false;
        for (0..64) |_| {
            const tok = try sampler.sample(allocator, &logits);
            try testing.expect(tok == 1 or tok == 2);
            if (tok == 1) saw_1 = true;
            if (tok == 2) saw_2 = true;
        }
        try testing.expect(saw_1 and saw_2);

        // min_p = 1.0 preserves at least the top-1 token (never fails or drops to empty).
        var strict = try gen.Sampler.init(.{
            .mode = .stochastic,
            .seed = 99,
            .temperature = 1.0,
            .min_p = 1.0,
        });
        for (0..16) |_| {
            try testing.expectEqual(@as(u32, 2), try strict.sample(allocator, &logits));
        }
    }

    // 3. HuggingFace/Keskar repetition_penalty + OpenAI presence_penalty & frequency_penalty in greedy mode!
    {
        var pen = gen.TokenPenaltyState{};
        defer pen.deinit(allocator);
        try pen.recordPromptTokens(allocator, &.{ 0, 1 });
        try pen.recordGeneratedToken(allocator, 1); // Token 1 is in BOTH prompt and generated (rep penalty applied ONCE!).
        try pen.recordGeneratedToken(allocator, 2);
        try pen.recordGeneratedToken(allocator, 2); // Token 2 generated twice.

        // Raw logits: [4.0, -2.0, 5.0, 3.0]
        // With rp=2.0, pres=0.5, freq=1.0:
        // - tok 0 (prompt only): 4.0 / 2.0 = 2.0
        // - tok 1 (prompt + gen x1): -2.0 * 2.0 - 0.5 - 1.0 = -5.5 (rep penalty applied ONCE, not twice!)
        // - tok 2 (gen x2): 5.0 / 2.0 - 0.5 - 2.0 = 0.0
        // - tok 3 (unseen): 3.0 -> wins greedy!
        var work = [_]f32{ 4.0, -2.0, 5.0, 3.0 };
        const cfg = gen.SamplingConfig{
            .mode = .greedy,
            .repetition_penalty = 2.0,
            .presence_penalty = 0.5,
            .frequency_penalty = 1.0,
        };
        pen.applyInPlace(cfg, &work);
        try testing.expectApproxEqAbs(@as(f32, 2.0), work[0], 1e-6);
        try testing.expectApproxEqAbs(@as(f32, -5.5), work[1], 1e-6);
        try testing.expectApproxEqAbs(@as(f32, 0.0), work[2], 1e-6);
        try testing.expectApproxEqAbs(@as(f32, 3.0), work[3], 1e-6);

        var greedy_sampler = try gen.Sampler.init(cfg);
        const raw = [_]f32{ 4.0, -2.0, 5.0, 3.0 };
        try testing.expectEqual(@as(u32, 3), try greedy_sampler.sampleFull(allocator, &raw, &pen, null));
    }

    // 4. Exact f64 log_softmax computeTokenLogprobs with large offset stability & lowest-ID tie-breaking.
    {
        // Shifted by +1000.0 to verify numerical stability, with exact ties at indices 1 and 3!
        const raw = [_]f32{ 998.0, 1000.0, 999.0, 1000.0, 997.0 };
        const lp = try gen.computeTokenLogprobs(&raw, 2, 4);
        try testing.expectEqual(@as(u32, 2), lp.token);
        try testing.expectEqual(@as(u8, 4), lp.top_count);

        // Reference exact f64 log-sum-exp:
        const log_z: f64 = 1000.0 + @log(@exp(-2.0) + 1.0 + @exp(-1.0) + 1.0 + @exp(-3.0));
        const exp_chosen: f32 = @floatCast(999.0 - log_z);
        try testing.expectApproxEqAbs(exp_chosen, lp.logprob, 1e-6);

        // Top-4 order must be [1, 3, 2, 0] (deterministic lowest-ID tie-break: 1 before 3!).
        const tops = lp.topSlice();
        try testing.expectEqual(@as(u32, 1), tops[0].token);
        try testing.expectEqual(@as(u32, 3), tops[1].token);
        try testing.expectEqual(@as(u32, 2), tops[2].token);
        try testing.expectEqual(@as(u32, 0), tops[3].token);
        try testing.expectApproxEqAbs(@as(f32, @floatCast(1000.0 - log_z)), tops[0].logprob, 1e-6);
        try testing.expectEqual(tops[0].logprob, tops[1].logprob);

        // Error checks:
        try testing.expectError(error.EmptyLogits, gen.computeTokenLogprobs(&.{}, 0, 2));
        try testing.expectError(error.TokenOutOfRange, gen.computeTokenLogprobs(&raw, 5, 2));
        const bad = [_]f32{ 1.0, std.math.inf(f32) };
        try testing.expectError(error.NonFiniteLogits, gen.computeTokenLogprobs(&bad, 0, 1));
    }
}

test "RUNTIME-ARCH-2: Chunked vs monolithic prefill parity across lengths, kv-i8, K=4 recall, prefix-cache hit, and mid-prefill cancel/reset" {
    const allocator = testing.allocator;
    var device = try metal.Device.initDefault();
    defer device.deinit();
    var kernels = try metal.PhotonKernelLib.init(&device);
    defer kernels.deinit();

    var weights = try initArchFixture(allocator, &device, .i8_row_f16, 4, 32);
    defer weights.deinit();

    const weights_live_bufs = device.accounting.live_buffer_count;
    const B = try weights.config.cumStride(weights.config.num_levels); // 16
    const test_lengths = [_]usize{ B - 1, B, B + 5, 512 + 7, 1024 + 13 };

    const sess_cfg = gen.SessionConfig{
        .mode = .rec_gen,
        .max_context_tokens = 2048,
        .ignore_eos = true,
        .retain_encoder_for_multiturn = false,
        .sparse_recall_top_k_override = 4,
        .sampling = .{ .mode = .greedy },
    };

    for (test_lengths) |plen| {
        const prompt = try allocator.alloc(u32, plen);
        defer allocator.free(prompt);
        fillDeterministicPrompt(prompt, 0xCAFE0000 + @as(u64, @intCast(plen)), weights.config.vocab_size);

        // Monolithic baseline
        var mono = try metal.MetalSession.initWithKvPrecision(allocator, &device, &kernels, null, &weights, sess_cfg, .i8);
        defer mono.deinit();
        try mono.prefill(prompt);
        const mono_logits = try allocator.dupe(f32, try mono.nextLogits());
        defer allocator.free(mono_logits);
        var mono_gen = try mono.generate(allocator, .{ .max_new_tokens = 8, .capture_pre_sample_logits = false });
        defer mono_gen.deinit();

        // Incremental chunked prefill (`max_chunk_tokens = 256`)
        var chunked = try metal.MetalSession.initWithKvPrecision(allocator, &device, &kernels, null, &weights, sess_cfg, .i8);
        defer chunked.deinit();
        try chunked.beginChunkedPrefill(prompt, null, 0, null);
        var chunks_run: usize = 0;
        while (!(try chunked.stepPrefillChunk(256))) {
            chunks_run += 1;
            try testing.expect(chunked.isChunkedPrefillActive());
        }
        chunks_run += 1;
        try testing.expect(!chunked.isChunkedPrefillActive());
        if (plen > 256 + B) {
            try testing.expect(chunks_run >= 2);
        }

        const chunk_logits = try chunked.nextLogits();
        const err = maxAbsDiff(mono_logits, chunk_logits);
        try testing.expect(err <= 1e-4);

        var chunk_gen = try chunked.generate(allocator, .{ .max_new_tokens = 8, .capture_pre_sample_logits = false });
        defer chunk_gen.deinit();
        try testing.expectEqualSlices(u32, mono_gen.tokens, chunk_gen.tokens);
        try testing.expectEqual(mono.counters.tokens_prefilled, chunked.counters.tokens_prefilled);
        try testing.expectEqual(mono.counters.tokens_ingested, chunked.counters.tokens_ingested);
        try testing.expectEqual(mono.counters.encoder_invocations[0], chunked.counters.encoder_invocations[0]);
        try testing.expectEqual(mono.counters.encoder_invocations[1], chunked.counters.encoder_invocations[1]);
    }

    // Prefix-cache hit (512 tokens) + chunked suffix (1024 + 13 tokens) + snapshot capture!
    {
        const full_prompt = try allocator.alloc(u32, 1024 + 13);
        defer allocator.free(full_prompt);
        fillDeterministicPrompt(full_prompt, 0xBEEF1234, weights.config.vocab_size);

        var mono = try metal.MetalSession.initWithKvPrecision(allocator, &device, &kernels, null, &weights, sess_cfg, .i8);
        defer mono.deinit();
        try mono.prefill(full_prompt);
        const mono_logits = try allocator.dupe(f32, try mono.nextLogits());
        defer allocator.free(mono_logits);
        var mono_gen = try mono.generate(allocator, .{ .max_new_tokens = 8, .capture_pre_sample_logits = false });
        defer mono_gen.deinit();

        // Capture a 512-token coarse prefix snapshot first.
        var cap_512: ?metal.MetalPrefixSnapshot = null;
        defer if (cap_512) |*s| s.deinit();
        {
            var seed_sess = try metal.MetalSession.initWithKvPrecision(allocator, &device, &kernels, null, &weights, sess_cfg, .i8);
            defer seed_sess.deinit();
            try seed_sess.prefillWithPrefixCache(full_prompt[0..512], null, 0, &cap_512);
        }
        try testing.expect(cap_512 != null);
        try testing.expectEqual(@as(usize, 512), cap_512.?.prefix_tokens.len);

        // Run chunked prefill restoring the 512-token prefix and capturing the 1024-token prefix!
        var cap_1024: ?metal.MetalPrefixSnapshot = null;
        defer if (cap_1024) |*s| s.deinit();

        var chunked = try metal.MetalSession.initWithKvPrecision(allocator, &device, &kernels, null, &weights, sess_cfg, .i8);
        defer chunked.deinit();
        try chunked.beginChunkedPrefill(full_prompt, &cap_512.?, 512, &cap_1024);
        var chunks_run: usize = 0;
        while (!(try chunked.stepPrefillChunk(256))) {
            chunks_run += 1;
        }
        chunks_run += 1;
        try testing.expectEqual(@as(usize, 2), chunks_run); // 512..768, then 768..1037
        try testing.expectEqual(@as(usize, 512), chunked.last_prefill_cached_tokens);
        try testing.expect(cap_1024 != null);
        try testing.expectEqual(@as(usize, 1024), cap_1024.?.prefix_tokens.len);

        const err = maxAbsDiff(mono_logits, try chunked.nextLogits());
        try testing.expect(err <= 1e-4);

        var chunk_gen = try chunked.generate(allocator, .{ .max_new_tokens = 8, .capture_pre_sample_logits = false });
        defer chunk_gen.deinit();
        try testing.expectEqualSlices(u32, mono_gen.tokens, chunk_gen.tokens);
    }

    // Mid-prefill cancel() and reset() with zero GPU buffer leaks!
    {
        const long_prompt = try allocator.alloc(u32, 1024 + 13);
        defer allocator.free(long_prompt);
        fillDeterministicPrompt(long_prompt, 0xFACE9999, weights.config.vocab_size);

        {
            var s = try metal.MetalSession.initWithKvPrecision(allocator, &device, &kernels, null, &weights, sess_cfg, .i8);
            defer s.deinit();
            try s.beginChunkedPrefill(long_prompt, null, 0, null);
            try testing.expect(!(try s.stepPrefillChunk(256)));
            try testing.expect(s.isChunkedPrefillActive());
            s.cancel();
            try testing.expect(!s.isChunkedPrefillActive());
        }
        try testing.expectEqual(weights_live_bufs, device.accounting.live_buffer_count);

        {
            var s = try metal.MetalSession.initWithKvPrecision(allocator, &device, &kernels, null, &weights, sess_cfg, .i8);
            defer s.deinit();
            try s.beginChunkedPrefill(long_prompt, null, 0, null);
            try testing.expect(!(try s.stepPrefillChunk(256)));
            try s.reset();
            try testing.expect(!s.isChunkedPrefillActive());
            try s.prefill(long_prompt[0..32]);
            try testing.expect(s.is_prefilled);
        }
        try testing.expectEqual(weights_live_bufs, device.accounting.live_buffer_count);
    }
}

test "RUNTIME-ARCH-3: Prefill-decode interleaving in ConcurrentScheduler prevents head-of-line blocking with bit-exact outputs" {
    const allocator = testing.allocator;
    var device = try metal.Device.initDefault();
    defer device.deinit();
    var kernels = try metal.PhotonKernelLib.init(&device);
    defer kernels.deinit();

    var weights = try initArchFixture(allocator, &device, .i8_row_f16, 4, 32);
    defer weights.deinit();
    const weights_live_bufs = device.accounting.live_buffer_count;

    const short_prompt = try allocator.alloc(u32, 24);
    defer allocator.free(short_prompt);
    fillDeterministicPrompt(short_prompt, 101, weights.config.vocab_size);

    const long_prompt = try allocator.alloc(u32, 2048);
    defer allocator.free(long_prompt);
    fillDeterministicPrompt(long_prompt, 202, weights.config.vocab_size);

    const short_cfg = gen.SessionConfig{
        .mode = .rec_gen,
        .max_context_tokens = 256,
        .ignore_eos = true,
        .sampling = .{ .mode = .greedy },
    };
    const long_cfg = gen.SessionConfig{
        .mode = .rec_gen,
        .max_context_tokens = 2100,
        .ignore_eos = true,
        .sampling = .{ .mode = .greedy },
    };

    // Solo baselines
    var solo_short_res = blk: {
        var solo_short = try metal.MetalSession.initWithKvPrecision(allocator, &device, &kernels, null, &weights, short_cfg, .i8);
        defer solo_short.deinit();
        try solo_short.prefill(short_prompt);
        break :blk try solo_short.generate(allocator, .{ .max_new_tokens = 16 });
    };
    defer solo_short_res.deinit();

    var solo_long_res = blk: {
        var solo_long = try metal.MetalSession.initWithKvPrecision(allocator, &device, &kernels, null, &weights, long_cfg, .i8);
        defer solo_long.deinit();
        try solo_long.prefill(long_prompt);
        break :blk try solo_long.generate(allocator, .{ .max_new_tokens = 6 });
    };
    defer solo_long_res.deinit();

    // Interleaved scheduler run (`prefill_chunk_tokens = 256`, `.batched_nax`)
    {
        var scheduler = try sched.ConcurrentScheduler.init(allocator, &device, &kernels, &weights, .{
            .max_concurrency = 4,
            .execution_mode = .batched_nax,
            .kv_precision = .i8,
            .prefill_chunk_tokens = 256,
        });
        defer scheduler.deinit();

        const id_short = try scheduler.submit(.{
            .prompt = short_prompt,
            .max_new_tokens = 16,
            .session_config = short_cfg,
        });

        // Tick 1: short request prefills (24 <= 256) and emits token 0.
        _ = try scheduler.stepTick();
        try testing.expectEqual(sched.RequestStatus.decoding, try scheduler.requestStatus(id_short));
        try testing.expectEqual(@as(usize, 1), (try scheduler.requestTokens(id_short)).len);

        // Now long 2048-token prompt arrives while short stream is actively decoding!
        const id_long = try scheduler.submit(.{
            .prompt = long_prompt,
            .max_new_tokens = 6,
            .session_config = long_cfg,
        });
        try testing.expectEqual(sched.RequestStatus.prefilling, try scheduler.requestStatus(id_long));

        var tokens_emitted_while_long_prefilling: usize = 0;
        var prev_short_toks: usize = 1;
        while ((try scheduler.requestStatus(id_long)) == .prefilling) {
            _ = try scheduler.stepTick();
            const cur_short_toks = (try scheduler.requestTokens(id_short)).len;
            if ((try scheduler.requestStatus(id_long)) == .prefilling and cur_short_toks > prev_short_toks) {
                tokens_emitted_while_long_prefilling += (cur_short_toks - prev_short_toks);
            }
            prev_short_toks = cur_short_toks;
        }

        // 2048 tokens / 256 chunk = 8 chunks -> at least 7 intermediate ticks where short decoder emits tokens!
        try testing.expect(tokens_emitted_while_long_prefilling >= 7);

        _ = try scheduler.runAll();
        try testing.expectEqualSlices(u32, solo_short_res.tokens, try scheduler.requestTokens(id_short));
        try testing.expectEqualSlices(u32, solo_long_res.tokens, try scheduler.requestTokens(id_long));
    }

    try testing.expectEqual(weights_live_bufs, device.accounting.live_buffer_count);
}

test "RUNTIME-ARCH-4: Mixed batched_nax batch (greedy + min_p/penalties + logprobs + JSON Schema mask) stays weight-shared with zero contamination" {
    const allocator = testing.allocator;
    var device = try metal.Device.initDefault();
    defer device.deinit();
    var kernels = try metal.PhotonKernelLib.init(&device);
    defer kernels.deinit();

    var weights = try initArchFixture(allocator, &device, .i8_row_f16, 0, 32);
    defer weights.deinit();
    const weights_live_bufs = device.accounting.live_buffer_count;

    const tok = model.Tokenizer.byteTokenizer();
    var vocab_table = try serve.VocabByteTable.init(allocator, &tok);
    defer vocab_table.deinit();

    const p0 = [_]u32{ 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80 };
    const p1 = [_]u32{ 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 65, 66, 67, 68, 69, 70 };
    const p2 = [_]u32{ 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112 };
    const p3 = [_]u32{ 123, 34, 111, 107, 34, 58, 32, 65, 66, 67, 68, 69, 70, 71, 72, 73 };

    const cfg0 = gen.SessionConfig{
        .mode = .rec_gen,
        .max_context_tokens = 128,
        .ignore_eos = true,
        .sampling = .{ .mode = .greedy },
    };
    const cfg1 = gen.SessionConfig{
        .mode = .rec_gen,
        .max_context_tokens = 128,
        .ignore_eos = true,
        .sampling = .{
            .mode = .stochastic,
            .seed = 42,
            .temperature = 0.8,
            .min_p = 0.1,
            .repetition_penalty = 1.25,
            .presence_penalty = 0.5,
            .frequency_penalty = 0.3,
        },
    };
    const cfg2 = gen.SessionConfig{
        .mode = .rec_gen,
        .max_context_tokens = 128,
        .ignore_eos = true,
        .sampling = .{
            .mode = .greedy,
            .presence_penalty = 0.6,
            .frequency_penalty = 0.2,
        },
        .return_logprobs = true,
        .top_logprobs = 5,
    };
    const cfg3 = gen.SessionConfig{
        .mode = .rec_gen,
        .max_context_tokens = 128,
        .eos_token_id = tok.eosId(),
        .ignore_eos = false,
        .sampling = .{ .mode = .greedy },
        .return_logprobs = true,
        .top_logprobs = 3,
    };

    const schema_json =
        \\{"type":"object","properties":{"ok":{"type":"boolean"}},"required":["ok"],"additionalProperties":false}
    ;

    // Solo baselines for req 0 & req 1 & req 2
    var solo0_toks: []u32 = &.{};
    defer allocator.free(solo0_toks);
    {
        var s0 = try metal.MetalSession.initWithKvPrecision(allocator, &device, &kernels, null, &weights, cfg0, .i8);
        defer s0.deinit();
        try s0.prefill(&p0);
        var r0 = try s0.generate(allocator, .{ .max_new_tokens = 12 });
        solo0_toks = try allocator.dupe(u32, r0.tokens);
        r0.deinit();
    }

    var solo1_toks: []u32 = &.{};
    defer allocator.free(solo1_toks);
    {
        var s1 = try metal.MetalSession.initWithKvPrecision(allocator, &device, &kernels, null, &weights, cfg1, .i8);
        defer s1.deinit();
        try s1.prefill(&p1);
        var r1 = try s1.generate(allocator, .{ .max_new_tokens = 12 });
        solo1_toks = try allocator.dupe(u32, r1.tokens);
        r1.deinit();
    }

    var solo2_toks: []u32 = &.{};
    defer allocator.free(solo2_toks);
    {
        var s2 = try metal.MetalSession.initWithKvPrecision(allocator, &device, &kernels, null, &weights, cfg2, .i8);
        defer s2.deinit();
        try s2.prefill(&p2);
        var r2 = try s2.generate(allocator, .{ .max_new_tokens = 12 });
        solo2_toks = try allocator.dupe(u32, r2.tokens);
        r2.deinit();
    }

    {
        var mask3 = try serve.ConstrainedJsonMask.initWithOptions(allocator, &vocab_table, .json_schema, .{
            .root_schema_json = schema_json,
        }, 32);
        defer mask3.deinit();

        var scheduler = try sched.ConcurrentScheduler.init(allocator, &device, &kernels, &weights, .{
            .max_concurrency = 4,
            .execution_mode = .batched_nax,
            .kv_precision = .i8,
        });
        defer scheduler.deinit();

        const id0 = try scheduler.submit(.{ .prompt = &p0, .max_new_tokens = 12, .session_config = cfg0 });
        const id1 = try scheduler.submit(.{ .prompt = &p1, .max_new_tokens = 12, .session_config = cfg1 });
        const id2 = try scheduler.submit(.{ .prompt = &p2, .max_new_tokens = 12, .session_config = cfg2 });
        const id3 = try scheduler.submit(.{
            .prompt = &p3,
            .max_new_tokens = 32,
            .session_config = cfg3,
            .logit_processor = mask3.logitProcessor(),
        });

        _ = try scheduler.runAll();

        // Confirm NAX W8A16 weight-sharing executed!
        const bstats = scheduler.batchedGpuStats();
        try testing.expect(bstats.int8_nax_f16_dispatches > 0);

        // Zero contamination: greedy, stochastic+penalties, and penalized+logprobs match solo baselines!
        try testing.expectEqualSlices(u32, solo0_toks, try scheduler.requestTokens(id0));
        try testing.expectEqualSlices(u32, solo1_toks, try scheduler.requestTokens(id1));
        try testing.expectEqualSlices(u32, solo2_toks, try scheduler.requestTokens(id2));

        // Verify valid raw logprobs on id2
        const lps2 = try scheduler.requestLogprobs(id2);
        try testing.expectEqual(@as(usize, 12), lps2.len);
        for (lps2, try scheduler.requestTokens(id2)) |maybe_lp, tok_id| {
            try testing.expect(maybe_lp != null);
            const lp = maybe_lp.?;
            try testing.expectEqual(tok_id, lp.token);
            try testing.expect(std.math.isFinite(lp.logprob) and lp.logprob <= 0.0);
            try testing.expectEqual(@as(u8, 5), lp.top_count);
            for (1..lp.top_count) |k| {
                try testing.expect(lp.top_logprobs[k - 1].logprob >= lp.top_logprobs[k].logprob);
            }
        }

        // Verify JSON Schema constrained output + valid logprobs on id3!
        const toks3 = try scheduler.requestTokens(id3);
        const lps3 = try scheduler.requestLogprobs(id3);
        try testing.expectEqual(toks3.len, lps3.len);
        for (lps3) |maybe_lp| {
            try testing.expect(maybe_lp != null);
            try testing.expectEqual(@as(u8, 3), maybe_lp.?.top_count);
        }
        const decoded3 = try tok.decodeWithOptions(allocator, toks3, .{ .skip_special_tokens = true });
        defer allocator.free(decoded3);
        var parsed3 = try std.json.parseFromSlice(std.json.Value, allocator, decoded3, .{});
        defer parsed3.deinit();
        try testing.expect(parsed3.value == .object);
        try testing.expectEqual(@as(usize, 1), parsed3.value.object.count());
        const ok_v = parsed3.value.object.get("ok") orelse return error.MissingRequiredProp;
        try testing.expect(ok_v == .bool);
    }

    try testing.expectEqual(weights_live_bufs, device.accounting.live_buffer_count);
}

test "RUNTIME-ARCH-5: HTTP E2E logprobs (streaming & non-streaming), penalties, 400 validation, and dynamic LRU prefix-cache eviction" {
    const allocator = testing.allocator;
    const io = testing.io;

    var device = try metal.Device.initDefault();
    defer device.deinit();
    var kernels = try metal.PhotonKernelLib.init(&device);
    defer kernels.deinit();

    var weights = try initArchFixture(allocator, &device, .i8_row_f16, 0, 32);
    defer weights.deinit();
    const weights_live_bufs = device.accounting.live_buffer_count;
    const tok = model.Tokenizer.byteTokenizer();

    // 5a-5c: Loopback server for logprobs (non-streaming & SSE), penalties, and 400 validation
    {
        var srv = try serve.RefractServer.init(allocator, io, &device, &kernels, &weights, &tok, .{
            .host = "127.0.0.1",
            .port = 0,
            .model_id = "test-runtime-arch",
            .max_concurrency = 4,
            .max_context_tokens = 512,
            .prefill_chunk_tokens = 128,
            .kv_precision = .i8,
        });
        defer srv.deinit();
        try srv.startBackground();
        const port = srv.boundPort();

        // 5a. Non-streaming chat completion with logprobs, top_logprobs=4, min_p & penalties
        {
            const req_body =
                \\{"model":"test-runtime-arch","messages":[{"role":"user","content":"Hello world"}],"max_tokens":6,"temperature":0.7,"min_p":0.05,"repetition_penalty":1.15,"presence_penalty":0.2,"frequency_penalty":0.1,"seed":7,"logprobs":true,"top_logprobs":4}
            ;
            const raw = try sendHttpPost(allocator, io, port, "/v1/chat/completions", req_body);
            defer allocator.free(raw);
            try testing.expect(std.mem.startsWith(u8, raw, "HTTP/1.1 200"));
            const body = try httpBodySlice(raw);
            var parsed = try std.json.parseFromSlice(std.json.Value, allocator, body, .{});
            defer parsed.deinit();
            const choice = parsed.value.object.get("choices").?.array.items[0].object;
            const lp_obj = choice.get("logprobs").?.object;
            const content_arr = lp_obj.get("content").?.array.items;
            try testing.expect(content_arr.len > 0);
            for (content_arr) |item| {
                const eo = item.object;
                try testing.expect(eo.get("token").? == .string);
                const lp_val = eo.get("logprob").?;
                const lpf: f64 = switch (lp_val) {
                    .float => |f| f,
                    .integer => |n| @floatFromInt(n),
                    else => return error.InvalidLogprob,
                };
                try testing.expect(std.math.isFinite(lpf) and lpf <= 0.0);
                try testing.expect(eo.get("bytes").? == .array);
                const tops = eo.get("top_logprobs").?.array.items;
                try testing.expectEqual(@as(usize, 4), tops.len);
            }
        }

        // 5b. Streaming SSE chat completion with logprobs + top_logprobs=3 + include_usage
        {
            const req_body =
                \\{"model":"test-runtime-arch","messages":[{"role":"user","content":"Stream test"}],"max_tokens":5,"stream":true,"logprobs":true,"top_logprobs":3,"stream_options":{"include_usage":true}}
            ;
            const raw = try sendHttpPost(allocator, io, port, "/v1/chat/completions", req_body);
            defer allocator.free(raw);
            try testing.expect(std.mem.startsWith(u8, raw, "HTTP/1.1 200"));
            const body = try httpBodySlice(raw);
            try testing.expect(std.mem.indexOf(u8, body, "data: [DONE]") != null);

            var content_lp_chunks: usize = 0;
            var saw_usage_chunk = false;
            var lines = std.mem.splitScalar(u8, body, '\n');
            while (lines.next()) |line| {
                if (!std.mem.startsWith(u8, line, "data: ")) continue;
                const payload = line[6..];
                if (std.mem.eql(u8, payload, "[DONE]")) break;
                var parsed = try std.json.parseFromSlice(std.json.Value, allocator, payload, .{});
                defer parsed.deinit();
                const obj = parsed.value.object;
                const choices = obj.get("choices").?.array.items;
                if (choices.len == 0) {
                    // Usage-only chunk: must have usage and NO logprobs!
                    try testing.expect(obj.get("usage") != null);
                    saw_usage_chunk = true;
                    continue;
                }
                const c0 = choices[0].object;
                const delta = c0.get("delta").?.object;
                if (delta.get("content") != null and delta.get("role") == null) {
                    // Content delta chunk MUST have sibling `logprobs: { content: [...] }`!
                    const lp_v = c0.get("logprobs") orelse return error.MissingSseLogprobs;
                    const arr = lp_v.object.get("content").?.array.items;
                    try testing.expect(arr.len >= 1);
                    try testing.expectEqual(@as(usize, 3), arr[0].object.get("top_logprobs").?.array.items.len);
                    content_lp_chunks += 1;
                } else {
                    // Role / finish / reasoning chunks MUST NOT emit logprobs!
                    try testing.expect(c0.get("logprobs") == null);
                }
            }
            try testing.expect(content_lp_chunks >= 1);
            try testing.expect(saw_usage_chunk);
        }

        // 5c. 400 validation errors on invalid top_logprobs / min_p / penalties
        const bad_payloads = [_][]const u8{
            \\{"messages":[{"role":"user","content":"hi"}],"logprobs":true,"top_logprobs":21}
            ,
            \\{"messages":[{"role":"user","content":"hi"}],"top_logprobs":3}
            ,
            \\{"messages":[{"role":"user","content":"hi"}],"min_p":1.5}
            ,
            \\{"messages":[{"role":"user","content":"hi"}],"repetition_penalty":0.0}
            ,
            \\{"messages":[{"role":"user","content":"hi"}],"presence_penalty":2.5}
            ,
        };
        for (bad_payloads) |bad| {
            const raw = try sendHttpPost(allocator, io, port, "/v1/chat/completions", bad);
            defer allocator.free(raw);
            try testing.expect(std.mem.startsWith(u8, raw, "HTTP/1.1 400"));
        }

        srv.stop();
    }
    try testing.expectEqual(weights_live_bufs, device.accounting.live_buffer_count);

    // 5d. Unified-Memory Dynamic LRU Prefix-Cache Eviction (evicts oldest entry, NEVER evicts matched entry!)
    {
        const sample_est = try sched.SessionMemoryEstimate.estimate(&weights.config, .{
            .mode = .rec_gen,
            .max_context_tokens = 256,
            .retain_encoder_for_multiturn = true,
        }, .i8);
        // Measure exact GPU bytes of one 64-token prefix snapshot on this fixture so the budget
        // fits 1 active session + 1 snapshot, forcing LRU eviction when 2 snapshots are resident.
        const snap_bytes: u64 = blk: {
            var probe_sess = try metal.MetalSession.initWithKvPrecision(allocator, &device, &kernels, null, &weights, .{
                .mode = .rec_gen,
                .max_context_tokens = 256,
                .retain_encoder_for_multiturn = true,
            }, .i8);
            defer probe_sess.deinit();
            var probe_toks: [64]u32 = undefined;
            @memset(&probe_toks, 65);
            var probe_snap: ?metal.MetalPrefixSnapshot = null;
            defer if (probe_snap) |*s| s.deinit();
            try probe_sess.prefillWithPrefixCache(&probe_toks, null, 0, &probe_snap);
            break :blk probe_snap.?.total_gpu_bytes;
        };
        const tight_budget = sample_est.admission_peak_bytes + snap_bytes + (snap_bytes / 2);

        var srv = try serve.RefractServer.init(allocator, io, &device, &kernels, &weights, &tok, .{
            .host = "127.0.0.1",
            .port = 0,
            .model_id = "test-evict",
            .max_concurrency = 2,
            .max_context_tokens = 256,
            .max_gpu_budget_bytes = tight_budget,
            .prefill_chunk_tokens = 256,
            .kv_precision = .i8,
            .prefix_cache = .{ .max_entries = 8, .max_gpu_bytes = 64 * 1024 * 1024 },
        });
        defer srv.deinit();
        try srv.startBackground();
        const port = srv.boundPort();

        // Request A (cached as entry 1)
        const req_a =
            \\{"prompt":"AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA","max_tokens":2}
        ;
        {
            const raw = try sendHttpPost(allocator, io, port, "/v1/completions", req_a);
            defer allocator.free(raw);
            try testing.expect(std.mem.startsWith(u8, raw, "HTTP/1.1 200"));
        }

        // Request B (cached as entry 2; may already evict entry 1 if budget tight)
        const req_b =
            \\{"prompt":"BBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBB","max_tokens":2}
        ;
        {
            const raw = try sendHttpPost(allocator, io, port, "/v1/completions", req_b);
            defer allocator.free(raw);
            try testing.expect(std.mem.startsWith(u8, raw, "HTTP/1.1 200"));
        }

        // Request C extends B's exact prefix -> MUST hit B's cached snapshot (cached_tokens > 0),
        // evict any older LRU entry without ever evicting B, and succeed with 200 OK!
        const req_c =
            \\{"prompt":"BBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBCCCCCCCC","max_tokens":2}
        ;
        {
            const raw = try sendHttpPost(allocator, io, port, "/v1/completions", req_c);
            defer allocator.free(raw);
            try testing.expect(std.mem.startsWith(u8, raw, "HTTP/1.1 200"));
            const body = try httpBodySlice(raw);
            var parsed = try std.json.parseFromSlice(std.json.Value, allocator, body, .{});
            defer parsed.deinit();
            const cached_toks = parsed.value.object.get("usage").?.object.get("prompt_tokens_details").?.object.get("cached_tokens").?.integer;
            try testing.expect(cached_toks >= 64);
        }

        const health = srv.healthSnapshot();
        try testing.expect(health.prefix_cache_hits >= 1);
        try testing.expect(health.prefix_cache_evictions >= 1);

        srv.stop();
    }

    try testing.expectEqual(weights_live_bufs, device.accounting.live_buffer_count);
}
