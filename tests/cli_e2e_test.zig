const std = @import("std");
const testing = std.testing;
const refract = @import("refract");

const cli = refract.cli;
const model = refract.model;
const photon = refract.photon;
const generation = refract.generation;
const metal = refract.metal;
const training = refract.training;

fn trainTinyLearnedCheckpoint(allocator: std.mem.Allocator) ![]align(model.PAYLOAD_ALIGNMENT) u8 {
    var cfg = photon.PhotonConfig{
        .num_levels = 2,
        .vocab_size = model.ByteTokenizer.VOCAB_SIZE,
        .d_0_enc = 8,
        .d_model = 16,
        .d_ff = 32,
        .n_heads = 2,
        .n_kv_heads = 2,
        .head_dim = 8,
        .n_layers = 1,
        .chunker_type = .rmsnorm_linear,
        .start_latent_mode = .learned,
    };
    cfg.chunk_sizes[0] = 2;
    cfg.chunk_sizes[1] = 2;
    cfg.prefix_lens[0] = 2;
    cfg.prefix_lens[1] = 2;
    try cfg.validate();

    var weights = try training.trainer.initTrainablePhotonWeights(allocator, cfg, 202607);
    defer weights.deinit();
    try testing.expect(weights.is_synthetic_fixture);

    const tok = model.ByteTokenizer{};
    const tokens = try tok.encode(allocator, training.corpus.OVERFIT_PASSAGE);
    defer allocator.free(tokens);

    const eval_win = [_][]const u32{tokens[0..24]};
    const summary = try training.trainer.trainPhoton(
        allocator,
        &weights,
        tokens,
        &eval_win,
        &eval_win,
        .{
            .steps = 20,
            .batch_size = 2,
            .seq_len = 24,
            .seed = 202607,
            .adamw = .{
                .lr = 1.5e-2,
                .min_lr = 1.5e-3,
                .warmup_steps = 3,
                .weight_decay = 0.0,
            },
            .loss_cfg = .{
                .alpha = 0.25,
                .stop_grad_target = true,
            },
        },
    );

    try testing.expect(!weights.is_synthetic_fixture);
    try testing.expect(summary.final_step_nll < summary.initial_step_nll);

    return generation.saveWeightsToBytes(allocator, &weights, .{
        .provenance_seed = 202607,
        .max_seq_len = 128,
    });
}

test "G7-E2E-1: learned L=2 PHOTON RFRT v1 CPU-vs-Metal parity in HierGen and RecGen with lower-encoder release" {
    const allocator = testing.allocator;

    const ckpt_bytes = try trainTinyLearnedCheckpoint(allocator);
    defer allocator.free(ckpt_bytes);

    var reader = try model.CheckpointReader.openBorrowed(allocator, ckpt_bytes);
    defer reader.deinit();
    try testing.expect(!reader.provenance().is_synthetic_fixture);

    var out_buf: [16384]u8 = undefined;

    // HierGen CPU vs Apple Silicon Metal parity across >= 3 * B (14) tokens
    {
        var w = std.Io.Writer.fixed(&out_buf);
        const rep = try cli.parityFromReader(allocator, &reader, .{
            .model_path = "<in-memory>",
            .prompt = "The hier",
            .mode = .hier_gen,
            .max_tokens = 14,
            .release_lower_encoders = false,
        }, &w);
        try testing.expect(rep.passed);
        try testing.expect(rep.tokens_match);
        try testing.expect(rep.stop_reason_match);
        try testing.expect(rep.counters_match);
        try testing.expectEqual(@as(usize, 14), rep.tokens_generated);
        try testing.expect(rep.overall_max_abs_err <= 1e-4);
    }

    // RecGen CPU vs Apple Silicon Metal parity with physical lower-encoder release
    {
        var w = std.Io.Writer.fixed(&out_buf);
        const rep = try cli.parityFromReader(allocator, &reader, .{
            .model_path = "<in-memory>",
            .prompt = "The hier",
            .mode = .rec_gen,
            .max_tokens = 14,
            .release_lower_encoders = true,
        }, &w);
        try testing.expect(rep.passed);
        try testing.expect(rep.tokens_match);
        try testing.expect(rep.stop_reason_match);
        try testing.expect(rep.counters_match);
        try testing.expectEqual(@as(usize, 14), rep.tokens_generated);
        try testing.expect(rep.overall_max_abs_err <= 1e-4);
        try testing.expectEqual(@as(u64, 0), rep.lower_encoder_decode_dispatches);
        try testing.expect(rep.lower_encoder_bytes_released_metal > 0);
        try testing.expect(rep.lower_encoder_bytes_released_cpu > 0);
    }

    // Verify clean Metal buffer teardown (`live_buffer_count == 0`) on learned checkpoint reload + release
    {
        var device = try metal.Device.initDefault();
        defer device.deinit();
        var kernels = try metal.PhotonKernelLib.init(&device);
        defer kernels.deinit();
        {
            var mw = try metal.MetalPhotonWeights.uploadFromCheckpointReader(allocator, &device, &reader, .{});
            defer mw.deinit();
            var ms = try metal.MetalSession.init(allocator, &device, &kernels, &mw, .{
                .mode = .rec_gen,
                .max_context_tokens = 128,
                .retain_encoder_for_multiturn = true,
            });
            defer ms.deinit();

            const tok = model.ByteTokenizer{};
            const prompt_ids = try tok.encode(allocator, "The hier");
            defer allocator.free(prompt_ids);
            try ms.prefill(prompt_ids);

            const rel = ms.releaseLowerEncodersAndWeights(&mw);
            try testing.expect(rel.totalAllocatedBytesReleased() > 0);
            try testing.expect(mw.lowerEncodersReleased());
            try testing.expectEqual(@as(u64, 0), mw.lowerEncoderAllocatedBytes());
            try testing.expectEqual(@as(u64, 0), ms.lowerEncoderAllocatedKvBytes());

            var res = try ms.generate(allocator, .{ .max_new_tokens = 12 });
            defer res.deinit();
            try testing.expectEqual(@as(usize, 12), res.tokens.len);
            try testing.expectEqual(@as(u64, 0), ms.gpu_stats.lower_encoder_decode_dispatches);
        }
        try testing.expectEqual(@as(usize, 0), device.accounting.live_buffer_count);
        try testing.expectEqual(@as(u64, 0), device.accounting.totalAllocatedBytes());
    }
}

test "G7-E2E-2: CLI argument parser and invalid option rejection" {
    try testing.expectEqual(cli.Command.help, try cli.parseArgs(&.{}));
    try testing.expectEqual(cli.Command.help, try cli.parseArgs(&.{"--help"}));
    try testing.expectEqual(cli.Command.version, try cli.parseArgs(&.{"--version"}));
    try testing.expectEqual(cli.Command.probe, try cli.parseArgs(&.{"probe"}));

    const insp = try cli.parseArgs(&.{ "inspect", "--model", "foo.rfrt" });
    try testing.expectEqualStrings("foo.rfrt", insp.inspect.model_path);

    // Out-of-the-box `refract generate` defaults: recgen + release_lower_encoders ON + auto NAX/INT8 quant & KV-INT8
    const gen_def = try cli.parseArgs(&.{ "generate", "--model", "m.rfrt", "--prompt", "hello" });
    try testing.expectEqual(generation.GenerationMode.rec_gen, gen_def.generate.mode);
    try testing.expect(gen_def.generate.release_lower_encoders);
    try testing.expect(gen_def.generate.quant == null);
    try testing.expect(gen_def.generate.kv_quant == null);

    // Opt-outs: --keep-lower-encoders and --mode hiergen
    const gen_keep = try cli.parseArgs(&.{ "generate", "--model", "m.rfrt", "--prompt", "hello", "--keep-lower-encoders" });
    try testing.expectEqual(generation.GenerationMode.rec_gen, gen_keep.generate.mode);
    try testing.expect(!gen_keep.generate.release_lower_encoders);

    const gen_hier = try cli.parseArgs(&.{ "generate", "--model", "m.rfrt", "--prompt", "hello", "--mode", "hiergen" });
    try testing.expectEqual(generation.GenerationMode.hier_gen, gen_hier.generate.mode);
    try testing.expect(!gen_hier.generate.release_lower_encoders);

    const gen = try cli.parseArgs(&.{
        "generate",
        "--model",
        "m.rfrt",
        "--prompt",
        "hello",
        "--mode",
        "recgen",
        "--backend",
        "metal",
        "--max-tokens",
        "32",
        "--release-lower-encoders",
        "--seed",
        "7",
        "--temp",
        "0.8",
        "--top-k",
        "16",
        "--top-p",
        "0.9",
        "--stats",
    });
    try testing.expectEqual(generation.GenerationMode.rec_gen, gen.generate.mode);
    try testing.expectEqual(cli.Backend.metal, gen.generate.backend);
    try testing.expectEqual(@as(usize, 32), gen.generate.max_tokens);
    try testing.expect(gen.generate.release_lower_encoders);
    try testing.expectEqual(@as(u64, 7), gen.generate.seed);
    try testing.expectEqual(@as(?usize, 16), gen.generate.top_k);
    try testing.expect(gen.generate.stats);

    const par = try cli.parseArgs(&.{
        "parity",
        "--model",
        "m.rfrt",
        "--prompt",
        "abc",
        "--mode",
        "recgen",
        "--max-tokens",
        "12",
        "--release-lower-encoders",
    });
    try testing.expectEqual(generation.GenerationMode.rec_gen, par.parity.mode);
    try testing.expectEqual(@as(usize, 12), par.parity.max_tokens);
    try testing.expect(par.parity.release_lower_encoders);

    // Explicit rejection of invalid commands, missing required args, and invalid flag combinations
    try testing.expectError(error.UnknownCommand, cli.parseArgs(&.{"unknown-cmd"}));
    try testing.expectError(error.InvalidArgument, cli.parseArgs(&.{ "probe", "--extra" }));
    try testing.expectError(error.MissingArgument, cli.parseArgs(&.{"inspect"}));
    try testing.expectError(error.MissingArgument, cli.parseArgs(&.{ "inspect", "--model" }));
    try testing.expectError(error.MissingArgument, cli.parseArgs(&.{ "generate", "--model", "a.rfrt" }));
    try testing.expectError(error.MissingArgument, cli.parseArgs(&.{ "generate", "--prompt", "hi" }));
    try testing.expectError(error.InvalidArgument, cli.parseArgs(&.{ "generate", "--model", "a.rfrt", "--prompt", "hi", "--mode", "transformer" }));
    try testing.expectError(error.InvalidArgument, cli.parseArgs(&.{ "generate", "--model", "a.rfrt", "--prompt", "hi", "--backend", "cuda" }));
    try testing.expectError(error.InvalidArgument, cli.parseArgs(&.{ "generate", "--model", "a.rfrt", "--prompt", "hi", "--mode", "hiergen", "--release-lower-encoders" }));
    try testing.expectError(error.InvalidArgument, cli.parseArgs(&.{ "generate", "--model", "a.rfrt", "--prompt", "hi", "--temp", "-0.5" }));
    try testing.expectError(error.InvalidArgument, cli.parseArgs(&.{ "generate", "--model", "a.rfrt", "--prompt", "hi", "--top-k", "0" }));
    try testing.expectError(error.InvalidArgument, cli.parseArgs(&.{ "generate", "--model", "a.rfrt", "--prompt", "hi", "--top-p", "1.5" }));
    try testing.expectError(error.InvalidArgument, cli.parseArgs(&.{ "parity", "--model", "a.rfrt", "--prompt", "hi", "--mode", "hiergen", "--release-lower-encoders" }));
    try testing.expectError(error.InvalidArgument, cli.parseArgs(&.{ "parity", "--model", "a.rfrt", "--prompt", "hi", "--unknown" }));

    // Converter & eval-ppl CLI flags
    const conv38 = try cli.parseArgs(&.{
        "convert-qwen38",
        "--teacher-dir",
        "src_q38",
        "--out",
        "out_q38.rfrt",
        "--calib-file",
        "wiki.json",
    });
    try testing.expectEqualStrings("wiki.json", conv38.convert_qwen38.calib_file.?);

    const conv4 = try cli.parseArgs(&.{ "convert-qwen4", "--source", "src_q4", "--output", "out_q4.rfrt" });
    try testing.expectEqualStrings("src_q4", conv4.convert_qwen4.source_dir);
    try testing.expectEqualStrings("out_q4.rfrt", conv4.convert_qwen4.out_path);
    try testing.expectError(error.InvalidArgument, cli.parseArgs(&.{ "convert-qwen4", "--source", "a", "--output", "b", "--unknown" }));

    const ppl = try cli.parseArgs(&.{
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
    });
    try testing.expectEqualStrings("m.rfrt", ppl.eval_ppl.model_path);
    try testing.expectEqualStrings("tok.json", ppl.eval_ppl.tokenizer_path);
    try testing.expectEqualStrings("val.json", ppl.eval_ppl.text_file);
    try testing.expectEqual(@as(usize, 256), ppl.eval_ppl.max_tokens);
    try testing.expectEqual(metal.KvPrecision.f32, ppl.eval_ppl.kv_quant);
    try testing.expectError(error.InvalidArgument, cli.parseArgs(&.{ "eval-ppl", "--model", "m", "--tokenizer", "t", "--text-file", "x", "--max-tokens", "1" }));

    // HuggingFace dataset-server JSON extraction via `readCalibrationCorpusText`
    const allocator = testing.allocator;
    const io = testing.io;
    const tmp_path = "zig-out/test_calib_corpus_extract.json";
    std.Io.Dir.cwd().createDirPath(io, "zig-out") catch {};
    defer std.Io.Dir.cwd().deleteFile(io, tmp_path) catch {};
    {
        var f = try std.Io.Dir.cwd().createFile(io, tmp_path, .{ .truncate = true });
        defer f.close(io);
        try f.writeStreamingAll(io,
            \\{"rows":[{"row":{"text":"Hello Refract"}},{"row":{"text":""}},{"row":{"text":"Pure 8-bit HINT8-PC."}}]}
        );
    }
    const extracted = try refract.qwen38.convert.readCalibrationCorpusText(allocator, io, tmp_path);
    defer allocator.free(extracted);
    try testing.expectEqualStrings("Hello Refract\nPure 8-bit HINT8-PC.\n", extracted);
}

test "G7-E2E-3: CLI inspect, generate (Metal & CPU), and malformed checkpoint rejection" {
    const allocator = testing.allocator;

    const ckpt_bytes = try trainTinyLearnedCheckpoint(allocator);
    defer allocator.free(ckpt_bytes);

    var reader = try model.CheckpointReader.openBorrowed(allocator, ckpt_bytes);
    defer reader.deinit();

    var out_buf: [16384]u8 = undefined;

    // Inspect output reports validated non-synthetic checkpoint metadata
    {
        var w = std.Io.Writer.fixed(&out_buf);
        try cli.inspectReader(allocator, &reader, "tiny_learned.rfrt", &w);
        const text = w.buffered();
        try testing.expect(std.mem.indexOf(u8, text, "is_synthetic_fixture           : false") != null);
        try testing.expect(std.mem.indexOf(u8, text, "validation_status              : VALID") != null);
        try testing.expect(std.mem.indexOf(u8, text, "lower_encoder_group_bytes") != null);
        try testing.expect(std.mem.indexOf(u8, text, "core_decode_group_bytes") != null);
    }

    // Generate on Metal in RecGen mode with --release-lower-encoders and --stats
    {
        var w = std.Io.Writer.fixed(&out_buf);
        try cli.generateFromReader(allocator, &reader, .{
            .model_path = "tiny_learned.rfrt",
            .prompt = "The hier",
            .mode = .rec_gen,
            .backend = .metal,
            .max_tokens = 12,
            .release_lower_encoders = true,
            .stats = true,
        }, &w);
        const text = w.buffered();
        try testing.expect(std.mem.indexOf(u8, text, "backend                        : metal") != null);
        try testing.expect(std.mem.indexOf(u8, text, "lower_encoder_decode_dispatches: 0") != null);
        try testing.expect(std.mem.indexOf(u8, text, "lower_encoder_release") != null);
    }

    // Generate on CPU in HierGen mode with --stats
    {
        var w = std.Io.Writer.fixed(&out_buf);
        try cli.generateFromReader(allocator, &reader, .{
            .model_path = "tiny_learned.rfrt",
            .prompt = "The hier",
            .mode = .hier_gen,
            .backend = .cpu,
            .max_tokens = 8,
            .stats = true,
        }, &w);
        const text = w.buffered();
        try testing.expect(std.mem.indexOf(u8, text, "backend                        : cpu") != null);
    }

    // Malformed checkpoints (GGUF spoofing, truncation, SHA-256 bit flip) rejected explicitly
    var fake_gguf: [164]u8 = @splat(0);
    @memcpy(fake_gguf[0..4], "GGUF");
    try testing.expectError(error.UnsupportedFormatGguf, model.CheckpointReader.openBorrowed(allocator, &fake_gguf));
    try testing.expectError(error.TruncatedFile, model.CheckpointReader.openBorrowed(allocator, ckpt_bytes[0 .. ckpt_bytes.len - 16]));

    const corrupted = try allocator.dupe(u8, ckpt_bytes);
    defer allocator.free(corrupted);
    corrupted[corrupted.len - 1] ^= 0x01;
    try testing.expectError(error.ChecksumMismatch, model.CheckpointReader.openBorrowed(allocator, corrupted));

    // Missing file path rejected cleanly by runInspect
    {
        var w = std.Io.Writer.fixed(&out_buf);
        try testing.expectError(
            error.FileNotFound,
            cli.runInspect(allocator, testing.io, .{ .model_path = ".zig-cache/nonexistent_g7_model.rfrt" }, &w),
        );
    }
}
