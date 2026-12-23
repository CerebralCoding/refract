const std = @import("std");
const Io = std.Io;
const testing = std.testing;
const refract = @import("refract");

const core = refract.core;
const model = refract.model;
const metal = refract.metal;
const photon = refract.photon;
const generation = refract.generation;
const training = refract.training;
const conversion = refract.conversion;

fn maxWeightDiff(a: *const photon.PhotonWeights, b: *const photon.PhotonWeights) !f32 {
    var max_d: f32 = 0.0;
    const cmp = struct {
        fn sliceDiff(xs: []const f32, ys: []const f32) f32 {
            var m: f32 = 0.0;
            for (xs, ys) |x, y| {
                const d = @abs(x - y);
                if (d > m) m = d;
            }
            return m;
        }
        fn tensorDiff(ta: *const core.HostTensor, tb: *const core.HostTensor) !f32 {
            return sliceDiff(try ta.asSliceConst(f32), try tb.asSliceConst(f32));
        }
        fn stackDiff(sa: *const photon.TransformerStackWeights, sb: *const photon.TransformerStackWeights) !f32 {
            var m: f32 = try tensorDiff(&sa.final_norm, &sb.final_norm);
            for (sa.layers, sb.layers) |*la, *lb| {
                m = @max(m, try tensorDiff(&la.attn_norm, &lb.attn_norm));
                m = @max(m, try tensorDiff(&la.w_q, &lb.w_q));
                m = @max(m, try tensorDiff(&la.w_k, &lb.w_k));
                m = @max(m, try tensorDiff(&la.w_v, &lb.w_v));
                m = @max(m, try tensorDiff(&la.w_o, &lb.w_o));
                if (la.q_norm) |*qn| m = @max(m, try tensorDiff(qn, &lb.q_norm.?));
                if (la.k_norm) |*kn| m = @max(m, try tensorDiff(kn, &lb.k_norm.?));
                m = @max(m, try tensorDiff(&la.ffn_norm, &lb.ffn_norm));
                m = @max(m, try tensorDiff(&la.w_gate, &lb.w_gate));
                m = @max(m, try tensorDiff(&la.w_up, &lb.w_up));
                m = @max(m, try tensorDiff(&la.w_down, &lb.w_down));
            }
            return m;
        }
    };

    max_d = @max(max_d, try cmp.tensorDiff(&a.enc_embed, &b.enc_embed));
    max_d = @max(max_d, try cmp.tensorDiff(&a.dec_embed, &b.dec_embed));
    max_d = @max(max_d, try cmp.tensorDiff(&a.lm_head, &b.lm_head));
    if (a.start_latent) |*sla| {
        max_d = @max(max_d, try cmp.tensorDiff(sla, &b.start_latent.?));
    }
    max_d = @max(max_d, try cmp.tensorDiff(&a.indexer_w_q, &b.indexer_w_q));
    max_d = @max(max_d, try cmp.tensorDiff(&a.indexer_w_k, &b.indexer_w_k));
    max_d = @max(max_d, try cmp.tensorDiff(&a.indexer_w_head, &b.indexer_w_head));
    for (a.levels, b.levels) |*la, *lb| {
        switch (la.chunker) {
            .concat => {},
            .rmsnorm_linear => |*ca| {
                const cb = &lb.chunker.rmsnorm_linear;
                max_d = @max(max_d, try cmp.tensorDiff(&ca.norm_weight, &cb.norm_weight));
                max_d = @max(max_d, try cmp.tensorDiff(&ca.proj_weight, &cb.proj_weight));
                max_d = @max(max_d, try cmp.tensorDiff(&ca.proj_bias, &cb.proj_bias));
            },
            .pos_linear => |*ca| {
                const cb = &lb.chunker.pos_linear;
                max_d = @max(max_d, try cmp.tensorDiff(&ca.pos_emb, &cb.pos_emb));
                max_d = @max(max_d, try cmp.tensorDiff(&ca.proj_weight, &cb.proj_weight));
                max_d = @max(max_d, try cmp.tensorDiff(&ca.proj_bias, &cb.proj_bias));
            },
            .linear => |*ca| {
                const cb = &lb.chunker.linear;
                max_d = @max(max_d, try cmp.tensorDiff(&ca.proj_weight, &cb.proj_weight));
                max_d = @max(max_d, try cmp.tensorDiff(&ca.proj_bias, &cb.proj_bias));
            },
        }
        max_d = @max(max_d, try cmp.stackDiff(&la.encoder, &lb.encoder));
        max_d = @max(max_d, try cmp.tensorDiff(&la.converter.weight, &lb.converter.weight));
        max_d = @max(max_d, try cmp.tensorDiff(&la.converter.bias, &lb.converter.bias));
        max_d = @max(max_d, try cmp.stackDiff(&la.decoder, &lb.decoder));
    }
    return max_d;
}

fn smallScalePhotonConfig() !photon.PhotonConfig {
    return photon.PhotonConfig.initLevels(&.{ 4, 4 }, &.{ 2, 2 }, .{
        .vocab_size = 128,
        .d_0_enc = 16,
        .d_model = 64,
        .d_ff = 128,
        .n_heads = 4,
        .n_kv_heads = 2,
        .head_dim = 16,
        .n_layers = 1,
        .local_swa_window = 16,
        .sparse_recall_top_k = 2,
        .lightning_indexer_dim = 32,
        .lightning_indexer_heads = 2,
    });
}

test "TRAIN-SCALE-1: RFDS v1 mmap token shards, epoch bijection, and tamper rejection" {
    const allocator = testing.allocator;
    const io = testing.io;
    const tmp_dir = "zig-out/test-train-scale-1";
    defer Io.Dir.cwd().deleteTree(io, tmp_dir) catch {};
    try Io.Dir.cwd().createDirPath(io, tmp_dir);

    var s0: [128]u32 = undefined;
    var s1: [96]u32 = undefined;
    for (0..s0.len) |i| s0[i] = @intCast((i * 7 + 3) % 128);
    for (0..s1.len) |i| s1[i] = @intCast((i * 11 + 5) % 128);

    const p0 = tmp_dir ++ "/shard_00.rftd";
    const p1 = tmp_dir ++ "/shard_01.rftd";
    _ = try training.writeTokenShardFile(allocator, io, p0, &s0, 128, 2);
    _ = try training.writeTokenShardFile(allocator, io, p1, &s1, 128, 2);

    // Also add a raw headerless .bin shard (64 tokens)
    var s2: [64]u32 = undefined;
    for (0..s2.len) |i| s2[i] = @intCast((i * 13 + 1) % 128);
    const p2 = tmp_dir ++ "/shard_02.bin";
    {
        var f = try Io.Dir.cwd().createFile(io, p2, .{ .truncate = true });
        defer f.close(io);
        try f.writePositionalAll(io, std.mem.sliceAsBytes(&s2), 0);
    }

    var ds = try training.TokenShardDataset.openPath(allocator, io, tmp_dir, 128, true);
    defer ds.deinit();

    try testing.expectEqual(@as(u64, 128 + 96 + 64), ds.total_tokens);
    try testing.expectEqual(@as(u32, 128), ds.vocab_size);
    try testing.expectEqual(@as(u32, 2), ds.eos_token_id);
    // Windows of len 32, stride 32: 4 + 3 + 2 = 9 windows
    try testing.expectEqual(@as(u64, 9), ds.totalWindows(32, 32));

    const w0 = try ds.windowSlice(0, 32, 32);
    try testing.expectEqualSlices(u32, s0[0..32], w0);
    const w4 = try ds.windowSlice(4, 32, 32);
    try testing.expectEqualSlices(u32, s1[0..32], w4);
    const w7 = try ds.windowSlice(7, 32, 32);
    try testing.expectEqualSlices(u32, s2[0..32], w7);

    // Verify permutedWindowIndex is an exact bijection per epoch
    const n_win: u64 = 9;
    var seen_e0: [9]bool = @splat(false);
    var seen_e1: [9]bool = @splat(false);
    var order_e0: [9]u64 = undefined;
    var order_e1: [9]u64 = undefined;
    for (0..9) |c| {
        const idx0 = training.permutedWindowIndex(@intCast(c), n_win, 42);
        const idx1 = training.permutedWindowIndex(@intCast(c + 9), n_win, 42);
        try testing.expect(!seen_e0[@intCast(idx0)]);
        try testing.expect(!seen_e1[@intCast(idx1)]);
        seen_e0[@intCast(idx0)] = true;
        seen_e1[@intCast(idx1)] = true;
        order_e0[c] = idx0;
        order_e1[c] = idx1;
    }
    try testing.expect(!std.mem.eql(u64, &order_e0, &order_e1));

    // Tamper 1 payload byte in shard_00.rftd and confirm ChecksumMismatch
    {
        const raw = try Io.Dir.cwd().readFileAlloc(io, p0, allocator, .unlimited);
        defer allocator.free(raw);
        raw[raw.len - 1] ^= 0x01;
        var f = try Io.Dir.cwd().createFile(io, p0, .{ .truncate = true });
        defer f.close(io);
        try f.writePositionalAll(io, raw, 0);
    }
    try testing.expectError(
        error.ChecksumMismatch,
        training.TokenShardDataset.openPath(allocator, io, p0, 128, true),
    );
}

test "TRAIN-SCALE-2: Metal GPU gradient accumulation parity (B=2 x accum=2 == B=4 x accum=1)" {
    const allocator = testing.allocator;
    const io = testing.io;
    const tmp_dir = "zig-out/test-train-scale-2";
    defer Io.Dir.cwd().deleteTree(io, tmp_dir) catch {};
    try Io.Dir.cwd().createDirPath(io, tmp_dir);

    var device = try metal.Device.initDefault();
    defer device.deinit();
    var train_kernels = try metal.TrainKernelLib.init(&device);
    defer train_kernels.deinit();
    var photon_kernels = try metal.PhotonKernelLib.init(&device);
    defer photon_kernels.deinit();

    const cfg = try smallScalePhotonConfig();
    var w_ref = try training.initTrainablePhotonWeights(allocator, cfg, 777);
    defer w_ref.deinit();
    var w_acc = try training.initTrainablePhotonWeights(allocator, cfg, 777);
    defer w_acc.deinit();

    // Create deterministic shard with 16 windows of len 32 (512 tokens)
    var toks: [512]u32 = undefined;
    for (0..toks.len) |i| toks[i] = @intCast((i * 19 + 5) % 128);
    const shard_path = tmp_dir ++ "/train.rftd";
    _ = try training.writeTokenShardFile(allocator, io, shard_path, &toks, 128, 2);

    var ds = try training.TokenShardDataset.openPath(allocator, io, shard_path, 128, true);
    defer ds.deinit();
    const val_wins = try ds.collectWindowSlices(allocator, 32, 32, 4);
    defer allocator.free(val_wins);

    const mask = conversion.TrainableMask.phase2FullBackbone(&cfg, true);
    const distill_cfg = conversion.DistillLossConfig{
        .lambda_ce = 1.0,
        .lambda_kl = 0.0,
        .loss_cfg = .{ .alpha = 0.25, .stop_grad_target = true, .rec_loss_mode = .cosine },
    };

    const sum_ref = try conversion.metal_distill.calibratePhotonMetal(
        allocator,
        &device,
        &train_kernels,
        &photon_kernels,
        null,
        &w_ref,
        mask,
        &.{},
        null,
        null,
        val_wins,
        .{
            .steps = 2,
            .batch_size = 4,
            .grad_accum_steps = 1,
            .seed = 12345,
            .adapter_lr = 1e-3,
            .min_lr = 1e-4,
            .backbone_lr_scale = 0.5,
            .vocab_lr_scale = 0.5,
            .grad_clip_norm = 1.0,
            .warmup_steps = 1,
            .distill = distill_cfg,
            .log_every = 0,
            .eval_every = 0,
            .precision = .f32,
            .train_dataset = &ds,
            .dataset_seq_len = 32,
        },
        null,
    );

    const sum_acc = try conversion.metal_distill.calibratePhotonMetal(
        allocator,
        &device,
        &train_kernels,
        &photon_kernels,
        null,
        &w_acc,
        mask,
        &.{},
        null,
        null,
        val_wins,
        .{
            .steps = 2,
            .batch_size = 2,
            .grad_accum_steps = 2,
            .seed = 12345,
            .adapter_lr = 1e-3,
            .min_lr = 1e-4,
            .backbone_lr_scale = 0.5,
            .vocab_lr_scale = 0.5,
            .grad_clip_norm = 1.0,
            .warmup_steps = 1,
            .distill = distill_cfg,
            .log_every = 0,
            .eval_every = 0,
            .precision = .f32,
            .train_dataset = &ds,
            .dataset_seq_len = 32,
        },
        null,
    );

    try testing.expectEqual(sum_ref.tokens_processed, sum_acc.tokens_processed);
    try testing.expectEqual(@as(u64, 2 * 4 * 31), sum_acc.tokens_processed);
    const diff = try maxWeightDiff(&w_ref, &w_acc);
    try testing.expect(diff <= 1e-4);
    try testing.expect(@abs(sum_ref.val_eval.token_nll - sum_acc.val_eval.token_nll) <= 1e-4);
}

test "TRAIN-SCALE-3: Metal GPU full crash-resume parity via atomic RFRT + RFTS v1 state" {
    const allocator = testing.allocator;
    const io = testing.io;
    const tmp_dir = "zig-out/test-train-scale-3";
    defer Io.Dir.cwd().deleteTree(io, tmp_dir) catch {};
    try Io.Dir.cwd().createDirPath(io, tmp_dir);

    var device = try metal.Device.initDefault();
    defer device.deinit();
    var train_kernels = try metal.TrainKernelLib.init(&device);
    defer train_kernels.deinit();
    var photon_kernels = try metal.PhotonKernelLib.init(&device);
    defer photon_kernels.deinit();

    const cfg = try smallScalePhotonConfig();
    var w_uninterrupted = try training.initTrainablePhotonWeights(allocator, cfg, 888);
    defer w_uninterrupted.deinit();
    var w_part1 = try training.initTrainablePhotonWeights(allocator, cfg, 888);
    defer w_part1.deinit();

    var toks: [512]u32 = undefined;
    for (0..toks.len) |i| toks[i] = @intCast((i * 23 + 9) % 128);
    const shard_path = tmp_dir ++ "/train.rftd";
    _ = try training.writeTokenShardFile(allocator, io, shard_path, &toks, 128, 2);

    var ds = try training.TokenShardDataset.openPath(allocator, io, shard_path, 128, true);
    defer ds.deinit();
    const val_wins = try ds.collectWindowSlices(allocator, 32, 32, 4);
    defer allocator.free(val_wins);

    const mask = conversion.TrainableMask.phase2FullBackbone(&cfg, false);
    const distill_cfg = conversion.DistillLossConfig{
        .lambda_ce = 1.0,
        .lambda_kl = 0.0,
        .loss_cfg = .{
            .alpha = 0.25,
            .stop_grad_target = true,
            .rec_loss_mode = .jepa_smooth_l1,
            .rec_ema_decay = 0.99,
        },
    };

    // Uninterrupted 6-step run (grad_accum=2, JEPA EMA, scheduled RecGen)
    const sum_full = try conversion.metal_distill.calibratePhotonMetal(
        allocator,
        &device,
        &train_kernels,
        &photon_kernels,
        null,
        &w_uninterrupted,
        mask,
        &.{},
        null,
        null,
        val_wins,
        .{
            .steps = 6,
            .lr_total_steps = 6,
            .batch_size = 2,
            .grad_accum_steps = 2,
            .seed = 9001,
            .adapter_lr = 1e-3,
            .min_lr = 1e-4,
            .backbone_lr_scale = 0.25,
            .warmup_steps = 2,
            .distill = distill_cfg,
            .rec_scheduled_p = 0.5,
            .log_every = 0,
            .eval_every = 0,
            .precision = .f32,
            .train_dataset = &ds,
            .dataset_seq_len = 32,
        },
        null,
    );

    // Split run: steps 0..3 with atomic checkpoint + RFTS state sidecar
    const ckpt_path = tmp_dir ++ "/ckpt.rfrt";
    const state_path = tmp_dir ++ "/ckpt.rfrt.state";
    const best_path = tmp_dir ++ "/best.rfrt";

    const sum_p1 = try conversion.metal_distill.calibratePhotonMetal(
        allocator,
        &device,
        &train_kernels,
        &photon_kernels,
        null,
        &w_part1,
        mask,
        &.{},
        null,
        null,
        val_wins,
        .{
            .steps = 3,
            .lr_total_steps = 6,
            .batch_size = 2,
            .grad_accum_steps = 2,
            .seed = 9001,
            .adapter_lr = 1e-3,
            .min_lr = 1e-4,
            .backbone_lr_scale = 0.25,
            .warmup_steps = 2,
            .distill = distill_cfg,
            .rec_scheduled_p = 0.5,
            .log_every = 0,
            .eval_every = 2,
            .precision = .f32,
            .train_dataset = &ds,
            .dataset_seq_len = 32,
            .save_every = 2,
            .checkpoint_path = ckpt_path,
            .save_best_path = best_path,
            .io = io,
            .provenance_seed = 9001,
        },
        null,
    );
    try testing.expectEqual(@as(usize, 3), sum_p1.steps_run);

    // Cold reload weights from disk + resume full RFTS state for steps 3..6
    var loaded = try generation.loadWeightsFromFile(allocator, Io.Dir.cwd(), io, ckpt_path);
    defer loaded.deinit();

    // Negative check: mismatched trainable mask MUST fail with IncompatibleTrainingState
    const wrong_mask = conversion.TrainableMask.armBAdaptersOnly(&cfg);
    try testing.expectError(
        error.IncompatibleTrainingState,
        conversion.metal_distill.calibratePhotonMetal(
            allocator,
            &device,
            &train_kernels,
            &photon_kernels,
            null,
            &loaded.weights,
            wrong_mask,
            &.{},
            null,
            null,
            val_wins,
            .{
                .steps = 6,
                .batch_size = 2,
                .grad_accum_steps = 2,
                .seed = 9001,
                .adapter_lr = 1e-3,
                .min_lr = 1e-4,
                .backbone_lr_scale = 0.25,
                .warmup_steps = 2,
                .distill = distill_cfg,
                .rec_scheduled_p = 0.5,
                .log_every = 0,
                .eval_every = 0,
                .precision = .f32,
                .train_dataset = &ds,
                .dataset_seq_len = 32,
                .resume_state_path = state_path,
                .io = io,
            },
            null,
        ),
    );

    const sum_p2 = try conversion.metal_distill.calibratePhotonMetal(
        allocator,
        &device,
        &train_kernels,
        &photon_kernels,
        null,
        &loaded.weights,
        mask,
        &.{},
        null,
        null,
        val_wins,
        .{
            .steps = 6,
            .batch_size = 2,
            .grad_accum_steps = 2,
            .seed = 9001,
            .adapter_lr = 1e-3,
            .min_lr = 1e-4,
            .backbone_lr_scale = 0.25,
            .warmup_steps = 2,
            .distill = distill_cfg,
            .rec_scheduled_p = 0.5,
            .log_every = 0,
            .eval_every = 0,
            .precision = .f32,
            .train_dataset = &ds,
            .dataset_seq_len = 32,
            .resume_state_path = state_path,
            .io = io,
        },
        null,
    );
    try testing.expectEqual(@as(usize, 3), sum_p2.steps_run);
    try testing.expectEqual(sum_full.tokens_processed, sum_p2.tokens_processed);

    const diff = try maxWeightDiff(&w_uninterrupted, &loaded.weights);
    try testing.expect(diff <= 1e-5);
    try testing.expect(@abs(sum_full.val_eval.token_nll - sum_p2.val_eval.token_nll) <= 1e-5);

    // Best checkpoint written mid-run must also be a valid RFRT checkpoint
    var loaded_best = try generation.loadWeightsFromFile(allocator, Io.Dir.cwd(), io, best_path);
    defer loaded_best.deinit();
}

test "TRAIN-SCALE-4: photon-hierarchical on-disk HINT8 export and live Metal GPU forward" {
    const allocator = testing.allocator;

    const cfg = try photon.PhotonConfig.initLevels(&.{ 4, 4 }, &.{ 2, 2 }, .{
        .vocab_size = 256,
        .d_0_enc = 64,
        .d_model = 256,
        .d_ff = 512,
        .n_heads = 4,
        .n_kv_heads = 4,
        .head_dim = 64,
        .n_layers = 1,
        .local_swa_window = 32,
        .sparse_recall_top_k = 2,
        .lightning_indexer_dim = 64,
        .lightning_indexer_heads = 2,
    });
    var weights = try training.initTrainablePhotonWeights(allocator, cfg, 4242);
    defer weights.deinit();

    const f32_bytes = try generation.saveWeightsToBytes(allocator, &weights, .{
        .provenance_seed = 4242,
        .quantize_hint8 = false,
    });
    defer allocator.free(f32_bytes);

    const hint8_bytes = try generation.saveWeightsToBytes(allocator, &weights, .{
        .provenance_seed = 4242,
        .quantize_hint8 = true,
    });
    defer allocator.free(hint8_bytes);

    // HINT8 packing must dramatically shrink checkpoint size and set FLAG_HAS_HINT8_WEIGHTS
    try testing.expect(hint8_bytes.len * 2 < f32_bytes.len);

    var reader = try model.CheckpointReader.openBorrowed(allocator, hint8_bytes);
    defer reader.deinit();
    try testing.expect(reader.hasHint8Weights());

    // Upload directly into MetalPhotonWeights and execute a live Metal GPU prefill + decode pass
    var device = try metal.Device.initDefault();
    defer device.deinit();
    var photon_kernels = try metal.PhotonKernelLib.init(&device);
    defer photon_kernels.deinit();
    var int8_kernels = try metal.int8_kernels.Int8KernelLib.init(&device);
    defer int8_kernels.deinit();

    var gpu_weights = try metal.MetalPhotonWeights.uploadFromCheckpointReader(
        allocator,
        &device,
        &reader,
        .{ .precision = .i8_row_f16 },
    );
    defer gpu_weights.deinit();

    var sess = try metal.MetalSession.initWithKvPrecision(
        allocator,
        &device,
        &photon_kernels,
        &int8_kernels,
        &gpu_weights,
        .{
            .mode = .rec_gen,
            .max_context_tokens = 64,
        },
        .i8,
    );
    defer sess.deinit();

    const prompt = [_]u32{ 1, 7, 13, 21, 33, 45, 57, 69, 81, 93, 105, 117, 129, 141, 153, 165 };
    try sess.prefill(&prompt);
    _ = try sess.stepForcedToken(177);
    const logits = sess.last_logits;
    try testing.expectEqual(@as(usize, 256), logits.len);
    for (logits) |v| {
        try testing.expect(std.math.isFinite(v));
    }
}

test "TRAIN-SCALE-5: Metal grad_checkpoint exact gradient parity & detach_recall_kv forward parity + memory savings" {
    const allocator = testing.allocator;
    const cfg = try photon.PhotonConfig.initLevels(&.{ 4, 4 }, &.{ 2, 2 }, .{
        .vocab_size = 128,
        .d_0_enc = 16,
        .d_model = 64,
        .d_ff = 128,
        .n_heads = 4,
        .n_kv_heads = 2,
        .head_dim = 16,
        .n_layers = 3,
        .has_qk_norm = true,
        .local_swa_window = 16,
        .sparse_recall_top_k = 2,
        .lightning_indexer_dim = 32,
        .lightning_indexer_heads = 2,
    });

    var weights = try refract.reference.initSyntheticWeights(allocator, cfg, 5505);
    defer weights.deinit();

    // T = 48 > W=16 + B=16 so sparse recall + H=16 causal halo are both active!
    var seq0: [48]u32 = undefined;
    var seq1: [48]u32 = undefined;
    for (0..48) |i| {
        seq0[i] = @intCast((i * 13 + 7) % 128);
        seq1[i] = @intCast((i * 29 + 19) % 128);
    }
    const batch = [_][]const u32{ &seq0, &seq1 };
    const mask = conversion.calibrate.TrainableMask.phase2FullBackbone(&cfg, true);
    const loss_cfg = conversion.calibrate.DistillLossConfig{
        .lambda_ce = 1.0,
        .lambda_kl = 0.0,
        .temperature = 1.0,
        .loss_cfg = .{
            .alpha = 0.25,
            .stop_grad_target = true,
            .rec_loss_mode = .jepa_smooth_l1,
        },
    };

    var device = try metal.Device.initDefault();
    defer device.deinit();
    {
        var train_kernels = try metal.TrainKernelLib.init(&device);
        defer train_kernels.deinit();
        var photon_kernels = try metal.PhotonKernelLib.init(&device);
        defer photon_kernels.deinit();

        // 1. Reference uncheckpointed forward + backward
        var g_ref = try photon.PhotonWeights.allocZeroed(allocator, cfg);
        defer g_ref.deinit();
        var ref_act_cap: usize = 0;
        const ref_res = blk_ref: {
            var eng = try conversion.metal_distill.MetalDistillEngine.initWithPrecision(
                allocator,
                &device,
                &train_kernels,
                &photon_kernels,
                null,
                cfg,
                .f32,
            );
            defer eng.deinit();
            try eng.uploadWeights(&weights);
            eng.params.zeroAllGrads();
            const r = try eng.forwardBackwardBatchDistillEx(&batch, &mask, .none, loss_cfg, 0.5, true, .{
                .grad_checkpoint = false,
                .detach_recall_kv = false,
            });
            try eng.params.downloadAllGrads(&g_ref);
            ref_act_cap = eng.act_arena.capacity;
            break :blk_ref r;
        };

        // 2. Checkpointed forward + backward (exact gradient parity, smaller act_arena)
        var g_ckpt = try photon.PhotonWeights.allocZeroed(allocator, cfg);
        defer g_ckpt.deinit();
        var ckpt_act_cap: usize = 0;
        const ckpt_res = blk_ckpt: {
            var eng = try conversion.metal_distill.MetalDistillEngine.initWithPrecision(
                allocator,
                &device,
                &train_kernels,
                &photon_kernels,
                null,
                cfg,
                .f32,
            );
            defer eng.deinit();
            try eng.uploadWeights(&weights);
            eng.params.zeroAllGrads();
            const r = try eng.forwardBackwardBatchDistillEx(&batch, &mask, .none, loss_cfg, 0.5, true, .{
                .grad_checkpoint = true,
                .detach_recall_kv = false,
            });
            try eng.params.downloadAllGrads(&g_ckpt);
            ckpt_act_cap = eng.act_arena.capacity;
            break :blk_ckpt r;
        };

        try testing.expect(@abs(ref_res.token_nll - ckpt_res.token_nll) <= 1e-6);
        try testing.expect(@abs(ref_res.rec_loss - ckpt_res.rec_loss) <= 1e-6);
        const grad_diff = try maxWeightDiff(&g_ref, &g_ckpt);
        try testing.expect(grad_diff <= 1e-5);
        try testing.expect(ckpt_act_cap < ref_act_cap);

        // 3. Checkpointed + detach_recall_kv (exact forward loss parity, dramatically smaller act_arena)
        var g_det = try photon.PhotonWeights.allocZeroed(allocator, cfg);
        defer g_det.deinit();
        var det_act_cap: usize = 0;
        const det_res = blk_det: {
            var eng = try conversion.metal_distill.MetalDistillEngine.initWithPrecision(
                allocator,
                &device,
                &train_kernels,
                &photon_kernels,
                null,
                cfg,
                .f32,
            );
            defer eng.deinit();
            try eng.uploadWeights(&weights);
            eng.params.zeroAllGrads();
            const r = try eng.forwardBackwardBatchDistillEx(&batch, &mask, .none, loss_cfg, 0.5, true, .{
                .grad_checkpoint = true,
                .detach_recall_kv = true,
            });
            try eng.params.downloadAllGrads(&g_det);
            det_act_cap = eng.act_arena.capacity;
            break :blk_det r;
        };

        try testing.expect(@abs(ref_res.token_nll - det_res.token_nll) <= 1e-6);
        try testing.expect(@abs(ref_res.rec_loss - det_res.rec_loss) <= 1e-6);
        try testing.expect(det_act_cap * 2 < ref_act_cap);
        const q_grad_slice = try g_det.levels[0].decoder.layers[0].w_q.asSliceConst(f32);
        var q_grad_norm: f64 = 0.0;
        for (q_grad_slice) |gv| {
            try testing.expect(std.math.isFinite(gv));
            q_grad_norm += @as(f64, gv) * @as(f64, gv);
        }
        try testing.expect(q_grad_norm > 0.0);
    }
    try testing.expectEqual(@as(usize, 0), device.accounting.live_buffer_count);
}

test "TRAIN-SCALE-6: Structured code and ChatML row formatting for RFDS shard packing" {
    const allocator = testing.allocator;
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(allocator);

    // 1. Multi-turn messages with reasoning_content -> Qwen3 ChatML + <think>
    {
        const raw =
            \\{"messages":[{"role":"user","content":"Add 2+2"},{"role":"assistant","reasoning_content":"2+2=4","content":"4"}]}
        ;
        var parsed = try std.json.parseFromSlice(std.json.Value, allocator, raw, .{});
        defer parsed.deinit();
        try testing.expect(try training.dataset.formatStructuredRow(allocator, parsed.value.object, &out));
        try testing.expectEqualStrings(
            "<|im_start|>user\nAdd 2+2<|im_end|>\n<|im_start|>assistant\n<think>\n2+2=4\n</think>\n4<|im_end|>\n",
            out.items,
        );
    }

    // 2. CodeFeedback query + answer -> Qwen3 ChatML
    {
        const raw =
            \\{"query":"Write fib in Zig","answer":"fn fib(n: u64) u64 { return n; }"}
        ;
        var parsed = try std.json.parseFromSlice(std.json.Value, allocator, raw, .{});
        defer parsed.deinit();
        try testing.expect(try training.dataset.formatStructuredRow(allocator, parsed.value.object, &out));
        try testing.expectEqualStrings(
            "<|im_start|>user\nWrite fib in Zig<|im_end|>\n<|im_start|>assistant\nfn fib(n: u64) u64 { return n; }<|im_end|>\n",
            out.items,
        );
    }

    // 3. Raw code field fallback
    {
        const raw =
            \\{"code":"pub fn main() void {}"}
        ;
        var parsed = try std.json.parseFromSlice(std.json.Value, allocator, raw, .{});
        defer parsed.deinit();
        try testing.expect(try training.dataset.formatStructuredRow(allocator, parsed.value.object, &out));
        try testing.expectEqualStrings("pub fn main() void {}", out.items);
    }
}
