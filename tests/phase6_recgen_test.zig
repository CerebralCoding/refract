const std = @import("std");
const testing = std.testing;
const refract = @import("refract");

const photon = refract.photon;
const metal = refract.metal;
const generation = refract.generation;
const reference = refract.reference;
const p4c = refract.conversion.phase4_corpus;
const p5rec = refract.conversion.phase5_recgen;

fn buildSyntheticHybridPhotonRecGen(allocator: std.mem.Allocator, seed: u64) !photon.PhotonWeights {
    var rng = reference.DeterministicRng.init(seed);
    const mask_l0: u64 = photon.PhotonConfig.periodicGdnMask(4, 2);
    const pcfg = try photon.PhotonConfig.initLevels(&.{ 4, 4 }, &.{ 2, 1 }, .{
        .vocab_size = 64,
        .d_0_enc = 8,
        .d_model = 32,
        .d_ff = 64,
        .n_heads = 4,
        .n_kv_heads = 2,
        .head_dim = 8,
        .enc_layers = &.{ 1, 1 },
        .dec_layers = &.{ 4, 1 },
        .local_swa_window = 16,
        .sparse_recall_top_k = 2,
        .lightning_indexer_dim = 16,
        .lightning_indexer_heads = 2,
        .has_gdn_layers = true,
        .linear_num_key_heads = 2,
        .linear_num_value_heads = 2,
        .linear_key_head_dim = 8,
        .linear_value_head_dim = 8,
        .linear_conv_kernel_dim = 4,
        .enc_gdn_mask = &.{ 0, 0 },
        .dec_gdn_mask = &.{ mask_l0, 0 },
    });

    var pw = try photon.PhotonWeights.allocZeroed(allocator, pcfg);
    errdefer pw.deinit();
    pw.is_synthetic_fixture = true;

    for (try pw.dec_embed.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.18);
    for (try pw.enc_embed.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.18);
    for (try pw.lm_head.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.16);
    if (pw.start_latent) |*sl| {
        for (try sl.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.12);
    }
    for (try pw.indexer_w_q.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.10);
    for (try pw.indexer_w_k.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.10);
    for (try pw.indexer_w_head.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.10);

    for (pw.levels) |*lvl| {
        switch (lvl.chunker) {
            .rmsnorm_linear => |*cw| {
                @memset(try cw.norm_weight.asSliceMut(f32), 1.0);
                for (try cw.proj_weight.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.10);
            },
            else => {},
        }
        for (try lvl.converter.weight.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.10);
        for ([_]*photon.TransformerStackWeights{ &lvl.encoder, &lvl.decoder }) |st| {
            @memset(try st.final_norm.asSliceMut(f32), 1.0);
            for (st.layers) |*layer| {
                @memset(try layer.attn_norm.asSliceMut(f32), 1.0);
                @memset(try layer.ffn_norm.asSliceMut(f32), 1.0);
                for (try layer.w_gate.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.10);
                for (try layer.w_up.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.10);
                for (try layer.w_down.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.10);
                if (layer.layer_kind == .full_attention) {
                    for (try layer.w_q.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.14);
                    for (try layer.w_k.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.14);
                    for (try layer.w_v.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.14);
                    for (try layer.w_o.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.14);
                } else if (layer.gdn) |*gw| {
                    for (try gw.in_proj_qkv.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.12);
                    for (try gw.in_proj_z.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.12);
                    for (try gw.in_proj_a.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.12);
                    for (try gw.in_proj_b.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.12);
                    for (try gw.conv1d_weight.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.14);
                    for (try gw.a_log.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.25);
                    for (try gw.dt_bias.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.20);
                    for (try gw.out_proj.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.12);
                    @memset(try gw.norm_weight.asSliceMut(f32), 1.0);
                }
            }
        }
    }
    return pw;
}

test "P6-G5-RECGEN-outlier-attribution-and-json: true_1k H512 single-window outlier pinpointed with rollover telemetry" {
    const allocator = testing.allocator;
    const n_wins: usize = 36;
    const cont_len: usize = 512;
    const outlier_idx: usize = 25; // chat_c1

    const domains = p4c.DomainKind.ALL;
    var win_ids: [n_wins][]u8 = undefined;
    var targets: [n_wins][]u32 = undefined;
    var h_nlls: [n_wins][]f64 = undefined;
    var r_nlls: [n_wins][]f64 = undefined;
    var kls: [n_wins][]f64 = undefined;
    var t1s: [n_wins][]bool = undefined;
    var trajs: [n_wins]p5rec.WindowNestedTrajectory = undefined;

    for (0..n_wins) |wi| {
        const dom = domains[wi / 6];
        win_ids[wi] = try std.fmt.allocPrint(allocator, "conf_true_1k_{s}_c{d}", .{ @tagName(dom), wi % 6 });
        targets[wi] = try allocator.alloc(u32, cont_len);
        h_nlls[wi] = try allocator.alloc(f64, cont_len);
        r_nlls[wi] = try allocator.alloc(f64, cont_len);
        kls[wi] = try allocator.alloc(f64, cont_len);
        t1s[wi] = try allocator.alloc(bool, cont_len);

        for (0..cont_len) |s| {
            targets[wi][s] = @intCast((wi * 31 + s) % 500);
            h_nlls[wi][s] = 1.60;
            if (wi == outlier_idx) {
                // Monotonic drift matching Phase V true_1k signature: ~0.95% @ H64 -> ~2.19% @ H256 -> ~3.93% @ H512.
                const step_drift: f64 = 0.004 + (0.068 * @as(f64, @floatFromInt(s)) / @as(f64, @floatFromInt(cont_len - 1)));
                r_nlls[wi][s] = 1.60 + step_drift;
                kls[wi][s] = 0.002 + 0.004 * @as(f64, @floatFromInt(s)) / @as(f64, @floatFromInt(cont_len - 1));
                t1s[wi][s] = (s % 20 != 0);
            } else {
                r_nlls[wi][s] = 1.60;
                kls[wi][s] = 0.00001;
                t1s[wi][s] = true;
            }
        }
        trajs[wi] = .{
            .window_id = win_ids[wi],
            .group_id = win_ids[wi],
            .domain = dom,
            .prompt_len = 1024,
            .target_tokens = targets[wi],
            .hier_step_nlls = h_nlls[wi],
            .rec_step_nlls = r_nlls[wi],
            .step_kls = kls[wi],
            .step_top1_agree = t1s[wi],
            .first_target_kl = 0.0,
            .first_target_max_abs_logit_diff = 0.0,
            .first_target_top1_agree = true,
            .first_target_hier_nll = 1.60,
            .first_target_rec_nll = 1.60,
            .lower_enc_decode_dispatches = 0,
        };
    }
    defer for (0..n_wins) |wi| {
        allocator.free(win_ids[wi]);
        allocator.free(targets[wi]);
        allocator.free(h_nlls[wi]);
        allocator.free(r_nlls[wi]);
        allocator.free(kls[wi]);
        allocator.free(t1s[wi]);
    };

    const horizons = [_]usize{ 64, 256, 512 };
    var rep = try p5rec.evaluateNestedRecGenTrajectories(
        allocator,
        &trajs,
        &horizons,
        4096,
        .{},
        .{ .replicates = 200, .seed = 2026_6501 },
    );
    defer rep.deinit();

    // H=64 and H=256 pass; H=512 fails strictly on worst-window > 3.0% and attributes exact window & domain!
    try testing.expect(rep.horizons[0].horizon_passed);
    try testing.expect(rep.horizons[1].horizon_passed);
    try testing.expect(!rep.horizons[2].horizon_passed);
    try testing.expect(!rep.horizons[2].passes_worst_window_3pct);
    try testing.expectEqual(@as(?usize, 512), rep.first_failed_horizon);
    try testing.expect(!rep.gate.overall_passed);

    const h512 = rep.horizons[2];
    try testing.expectEqualStrings("conf_true_1k_chat_c1", h512.worst_window_id);
    try testing.expectEqual(p4c.DomainKind.chat, h512.worst_window_domain);
    try testing.expect(h512.worst_window_rel_ppl_pct > 3.5);
    try testing.expect(h512.rollover_profile.step_quartiles_mean_delta_nll[3] > h512.rollover_profile.step_quartiles_mean_delta_nll[0]);
    try testing.expect(h512.per_domain[p4c.DomainKind.chat.idx()] != null);
    try testing.expectEqualStrings("conf_true_1k_chat_c1", h512.per_domain[p4c.DomainKind.chat.idx()].?.worst_window_id);

    const zero_sha: [64]u8 = @splat('a');
    const json_line = try p5rec.formatRecGenLedgerRecord(
        allocator,
        "p6_g5_test_outlier",
        "2026-12-18T00:00:00Z",
        "test_model",
        .development,
        "true_1k",
        zero_sha,
        zero_sha,
        32,
        .mean_key_q,
        .hier_adaptive,
        .compressed_kv_int8,
        null,
        &rep,
        &.{},
    );
    defer allocator.free(json_line);

    var parsed = try std.json.parseFromSlice(std.json.Value, allocator, json_line, .{});
    defer parsed.deinit();
    try testing.expect(std.mem.indexOf(u8, json_line, "\"worst_win_id\":\"conf_true_1k_chat_c1\"") != null);
    try testing.expect(std.mem.indexOf(u8, json_line, "\"worst_win_domain\":\"chat\"") != null);
    try testing.expect(std.mem.indexOf(u8, json_line, "\"top_outliers\":[") != null);
    try testing.expect(std.mem.indexOf(u8, json_line, "\"rollover_profile\":{") != null);
    try testing.expect(std.mem.indexOf(u8, json_line, "\"per_domain\":{") != null);
}

test "P6-G5-RECGEN-router-isolation-decomposition: separates router flip vs bottleneck drift and blocks locked mode" {
    const allocator = testing.allocator;
    const io = testing.io;

    // 1. Exact Jaccard helper edge cases
    try testing.expectApproxEqAbs(@as(f64, 1.0), p5rec.computeRecallBlockJaccard(&.{}, &.{}), 1e-12);
    try testing.expectApproxEqAbs(@as(f64, 1.0), p5rec.computeRecallBlockJaccard(&.{ 0, 2, 5 }, &.{ 5, 0, 2 }), 1e-12);
    try testing.expectApproxEqAbs(@as(f64, 0.0), p5rec.computeRecallBlockJaccard(&.{ 0, 1 }, &.{ 2, 3 }), 1e-12);
    try testing.expectApproxEqAbs(@as(f64, 0.5), p5rec.computeRecallBlockJaccard(&.{ 0, 1, 2 }, &.{ 1, 2, 3 }), 1e-12);
    try testing.expectApproxEqAbs(@as(f64, 1.0), p5rec.computeRecallBlockJaccard(&.{ 0, 0, 1 }, &.{ 1, 0 }), 1e-12);

    // 2. Policy guard: diagnose_router_isolation MUST fail closed in confirmation, locked mode, or phase5_ledger.jsonl
    const base_diag = p5rec.G6RecGenCliConfig{
        .partition = .development,
        .ledger_out_path = "zig-out/p6_recgen_diag_test.jsonl",
        .diagnose_router_isolation = true,
    };
    _ = try p5rec.validateG6RunPolicy(allocator, io, base_diag, null);

    var bad_conf = base_diag;
    bad_conf.partition = .confirmation;
    try testing.expectError(error.DiagnosticModeForbiddenInConfirmation, p5rec.validateG6RunPolicy(allocator, io, bad_conf, null));

    var bad_lock = base_diag;
    bad_lock.promotion_lock_path = "docs/experiments/wsp/phase5_promotion_lock.json";
    try testing.expectError(error.DiagnosticModeForbiddenInConfirmation, p5rec.validateG6RunPolicy(allocator, io, bad_lock, null));

    var bad_p5_ledger = base_diag;
    bad_p5_ledger.ledger_out_path = p5rec.DEFAULT_PHASE5_LEDGER_PATH;
    try testing.expectError(error.DiagnosticModeForbiddenInConfirmation, p5rec.validateG6RunPolicy(allocator, io, bad_p5_ledger, null));

    // 3. Controlled decomposition: Case A (router flip) vs Case B (bottleneck drift)
    const H: usize = 64;
    const targets = try allocator.alloc(u32, H);
    defer allocator.free(targets);
    const h_nll = try allocator.alloc(f64, H);
    defer allocator.free(h_nll);
    const r_free_nll = try allocator.alloc(f64, H);
    defer allocator.free(r_free_nll);
    const r_fixed_flip = try allocator.alloc(f64, H);
    defer allocator.free(r_fixed_flip);
    const r_fixed_bot = try allocator.alloc(f64, H);
    defer allocator.free(r_fixed_bot);
    const jacc_flip = try allocator.alloc(f64, H);
    defer allocator.free(jacc_flip);
    const jacc_same = try allocator.alloc(f64, H);
    defer allocator.free(jacc_same);
    const kl_arr = try allocator.alloc(f64, H);
    defer allocator.free(kl_arr);
    const t1_arr = try allocator.alloc(bool, H);
    defer allocator.free(t1_arr);

    for (0..H) |s| {
        targets[s] = @intCast(s % 32);
        h_nll[s] = 1.50;
        r_free_nll[s] = 1.54; // ~+4.08% rel PPL
        r_fixed_flip[s] = 1.501; // ~+0.10% when router fixed -> router flip caused the spike!
        r_fixed_bot[s] = 1.54; // still ~+4.08% when router fixed -> bottleneck drift caused the spike!
        jacc_flip[s] = if (s >= 16) 0.75 else 1.0;
        jacc_same[s] = 1.0;
        kl_arr[s] = 0.001;
        t1_arr[s] = true;
    }

    const horizons = [_]usize{H};
    const traj_a = [_]p5rec.WindowNestedTrajectory{.{
        .window_id = "w_router_flip",
        .group_id = "g0",
        .domain = .chat,
        .prompt_len = 1024,
        .target_tokens = targets,
        .hier_step_nlls = h_nll,
        .rec_step_nlls = r_free_nll,
        .step_kls = kl_arr,
        .step_top1_agree = t1_arr,
        .first_target_kl = 0.0,
        .first_target_max_abs_logit_diff = 0.0,
        .first_target_top1_agree = true,
        .first_target_hier_nll = 1.50,
        .first_target_rec_nll = 1.50,
        .fixed_router_rec_step_nlls = r_fixed_flip,
        .step_recall_jaccard = jacc_flip,
    }};
    var rep_a = try p5rec.evaluateNestedRecGenTrajectories(allocator, &traj_a, &horizons, 4096, .{}, .{ .replicates = 50, .seed = 1 });
    defer rep_a.deinit();
    const iso_a = rep_a.horizons[0].router_isolation.?;
    try testing.expect(iso_a.free_router_worst_win_rel_ppl_pct > 3.5);
    try testing.expect(iso_a.fixed_router_worst_win_rel_ppl_pct < 0.2);
    try testing.expect(iso_a.mean_recall_jaccard < 0.9);
    try testing.expectEqual(@as(usize, 48), iso_a.flip_step_count);

    const traj_b = [_]p5rec.WindowNestedTrajectory{.{
        .window_id = "w_bottleneck_drift",
        .group_id = "g0",
        .domain = .multilingual,
        .prompt_len = 1024,
        .target_tokens = targets,
        .hier_step_nlls = h_nll,
        .rec_step_nlls = r_free_nll,
        .step_kls = kl_arr,
        .step_top1_agree = t1_arr,
        .first_target_kl = 0.0,
        .first_target_max_abs_logit_diff = 0.0,
        .first_target_top1_agree = true,
        .first_target_hier_nll = 1.50,
        .first_target_rec_nll = 1.50,
        .fixed_router_rec_step_nlls = r_fixed_bot,
        .step_recall_jaccard = jacc_same,
    }};
    var rep_b = try p5rec.evaluateNestedRecGenTrajectories(allocator, &traj_b, &horizons, 4096, .{}, .{ .replicates = 50, .seed = 2 });
    defer rep_b.deinit();
    const iso_b = rep_b.horizons[0].router_isolation.?;
    try testing.expect(iso_b.free_router_worst_win_rel_ppl_pct > 3.5);
    try testing.expect(iso_b.fixed_router_worst_win_rel_ppl_pct > 3.5);
    try testing.expectApproxEqAbs(@as(f64, 1.0), iso_b.mean_recall_jaccard, 1e-12);
    try testing.expectEqual(@as(usize, 0), iso_b.flip_step_count);

    const zero_sha: [64]u8 = @splat('b');
    const json_a = try p5rec.formatRecGenLedgerRecord(
        allocator,
        "p6_g5_iso_a",
        "2026-12-18T00:00:00Z",
        "test_model",
        .development,
        "true_1k",
        zero_sha,
        zero_sha,
        32,
        .mean_key_q,
        .hier_adaptive,
        .compressed_kv_int8,
        null,
        &rep_a,
        &.{},
    );
    defer allocator.free(json_a);
    var parsed_a = try std.json.parseFromSlice(std.json.Value, allocator, json_a, .{});
    defer parsed_a.deinit();
    try testing.expect(std.mem.indexOf(u8, json_a, "\"router_isolation\":{") != null);
}

test "P6-G5-RECGEN-nested-2048-and-stratified-free-greedy: H=64..2048 and multi-domain prompt selection" {
    const allocator = testing.allocator;

    // 1. Stratified domain selection on a 36-window 6-domain suite grouped sequentially (6 per domain).
    var doms: [36]p4c.DomainKind = undefined;
    for (0..36) |i| doms[i] = p4c.DomainKind.ALL[i / 6];

    const pick6 = try p5rec.selectStratifiedWindowIndices(allocator, &doms, 6);
    defer allocator.free(pick6);
    try testing.expectEqualSlices(usize, &.{ 0, 6, 12, 18, 24, 30 }, pick6);

    const pick4 = try p5rec.selectStratifiedWindowIndices(allocator, &doms, 4);
    defer allocator.free(pick4);
    try testing.expectEqualSlices(usize, &.{ 0, 6, 12, 18 }, pick4);

    const pick12 = try p5rec.selectStratifiedWindowIndices(allocator, &doms, 12);
    defer allocator.free(pick12);
    try testing.expectEqualSlices(usize, &.{ 0, 6, 12, 18, 24, 30, 1, 7, 13, 19, 25, 31 }, pick12);

    // 2. Full nested H=64,256,512,1024,2048 validation without silent truncation.
    const req = try p5rec.parseNestedHorizonsCsv(allocator, "64,256,512,1024,2048");
    defer allocator.free(req);
    try testing.expectEqualSlices(usize, &p5rec.DEFAULT_NESTED_HORIZONS, req);

    const resolved = try p5rec.resolveNestedHorizons(allocator, req, true, 1024, 2048, 4096);
    defer allocator.free(resolved);
    try testing.expectEqualSlices(usize, &p5rec.DEFAULT_NESTED_HORIZONS, resolved);

    // Fail-closed when explicit H=2048 exceeds cont_len or max_context_tokens!
    try testing.expectError(
        error.SilentTruncationForbidden,
        p5rec.resolveNestedHorizons(allocator, req, true, 1024, 512, 4096),
    );
    try testing.expectError(
        error.SilentTruncationForbidden,
        p5rec.resolveNestedHorizons(allocator, req, true, 3072, 2048, 4096),
    );

    const cont_len: usize = 2048;
    const targets = try allocator.alloc(u32, cont_len);
    defer allocator.free(targets);
    const hn = try allocator.alloc(f64, cont_len);
    defer allocator.free(hn);
    const rn = try allocator.alloc(f64, cont_len);
    defer allocator.free(rn);
    const kls = try allocator.alloc(f64, cont_len);
    defer allocator.free(kls);
    const t1 = try allocator.alloc(bool, cont_len);
    defer allocator.free(t1);
    for (0..cont_len) |s| {
        targets[s] = @intCast((s * 7 + 3) % 1024);
        hn[s] = 1.45;
        rn[s] = 1.451;
        kls[s] = 0.0002;
        t1[s] = true;
    }

    const trajs = [_]p5rec.WindowNestedTrajectory{
        .{
            .window_id = "w_2048_a",
            .group_id = "ga",
            .domain = .fineweb_edu,
            .prompt_len = 1024,
            .target_tokens = targets,
            .hier_step_nlls = hn,
            .rec_step_nlls = rn,
            .step_kls = kls,
            .step_top1_agree = t1,
            .first_target_kl = 0.0,
            .first_target_max_abs_logit_diff = 0.0,
            .first_target_top1_agree = true,
            .first_target_hier_nll = 1.45,
            .first_target_rec_nll = 1.45,
        },
        .{
            .window_id = "w_2048_b",
            .group_id = "gb",
            .domain = .code,
            .prompt_len = 1024,
            .target_tokens = targets,
            .hier_step_nlls = hn,
            .rec_step_nlls = rn,
            .step_kls = kls,
            .step_top1_agree = t1,
            .first_target_kl = 0.0,
            .first_target_max_abs_logit_diff = 0.0,
            .first_target_top1_agree = true,
            .first_target_hier_nll = 1.45,
            .first_target_rec_nll = 1.45,
        },
    };
    var rep = try p5rec.evaluateNestedRecGenTrajectories(
        allocator,
        &trajs,
        &p5rec.DEFAULT_NESTED_HORIZONS,
        4096,
        .{},
        .{ .replicates = 100, .seed = 2026_6502 },
    );
    defer rep.deinit();
    try testing.expect(rep.nested_prefix_verified);
    try testing.expect(rep.all_horizons_passed);
    try testing.expectEqual(@as(usize, 5), rep.horizons.len);
    try testing.expectEqual(@as(usize, 2048), rep.horizons[4].horizon);
}

test "P6-G5-RECGEN-live-metal-router-isolation: paired HierGen vs RecGen(free) vs RecGen(fixed_trace) on Metal" {
    const allocator = testing.allocator;
    var device = try metal.Device.initDefault();
    defer device.deinit();
    var kernels = try metal.PhotonKernelLib.init(&device);
    defer kernels.deinit();

    var pw = try buildSyntheticHybridPhotonRecGen(allocator, 2026_6503);
    defer pw.deinit();
    var gpu_w = try metal.MetalPhotonWeights.uploadFromPhotonWeights(allocator, &device, &pw, .{ .storage_mode = .shared });
    defer gpu_w.deinit();

    var prompt: [64]u32 = undefined;
    for (&prompt, 0..) |*t, i| t.* = @intCast((i * 11 + 5) % 64);
    var cont: [32]u32 = undefined;
    for (&cont, 0..) |*t, i| t.* = @intCast((i * 7 + 13) % 64);

    const base_cfg = generation.SessionConfig{
        .mode = .hier_gen,
        .max_context_tokens = 256,
        .sampling = .{ .mode = .greedy },
        .sparse_recall_top_k_override = 2,
        .one_softmax_bg_mode = .hier_adaptive,
        .sparse_router_mode = .mean_key_q,
        .router_refresh_interval = 4,
        .recall_repr_mode = .compressed_kv_int8,
        .phase5_prefill_mode = .causal_group_frontier,
        .prefill_group_q = 16,
    };
    var rec_cfg = base_cfg;
    rec_cfg.mode = .rec_gen;

    var sess_hier = try metal.MetalSession.init(allocator, &device, &kernels, &gpu_w, base_cfg);
    defer sess_hier.deinit();
    var sess_rec = try metal.MetalSession.init(allocator, &device, &kernels, &gpu_w, rec_cfg);
    defer sess_rec.deinit();

    try sess_hier.prefill(&prompt);
    try sess_rec.prefill(&prompt);
    _ = sess_rec.releaseLowerEncoders();
    const low_before = sess_rec.gpu_stats.lower_encoder_decode_dispatches;

    var h_nlls: [32]f64 = undefined;
    var r_nlls: [32]f64 = undefined;
    var f_nlls: [32]f64 = undefined;
    var kls: [32]f64 = undefined;
    var t1s: [32]bool = undefined;
    var jaccs: [32]f64 = undefined;
    var trace_rows: [32][]u32 = undefined;
    var trace_const: [32][]const u32 = undefined;
    var trace_n: usize = 0;
    defer for (trace_rows[0..trace_n]) |r| allocator.free(r);

    var ft_m: p5rec.StepDistributionMetrics = undefined;
    for (0..cont.len) |s| {
        const hl = try sess_hier.nextLogits();
        const rl = try sess_rec.nextLogits();
        const sm = try p5rec.computeExactStableKlAndNll(hl, rl, cont[s]);
        if (s == 0) ft_m = sm;
        h_nlls[s] = sm.hier_nll;
        r_nlls[s] = sm.rec_nll;
        kls[s] = sm.kl_hier_rec;
        t1s[s] = sm.top1_agree;
        const hb = sess_hier.activeRecallBlocks();
        const rb = sess_rec.activeRecallBlocks();
        jaccs[s] = p5rec.computeRecallBlockJaccard(hb, rb);
        trace_rows[s] = try allocator.dupe(u32, hb);
        trace_const[s] = trace_rows[s];
        trace_n += 1;
        if (s + 1 < cont.len) {
            _ = try sess_hier.stepForcedToken(cont[s]);
            _ = try sess_rec.stepForcedToken(cont[s]);
        }
    }
    const low_delta = sess_rec.gpu_stats.lower_encoder_decode_dispatches -| low_before;
    try testing.expectEqual(@as(u64, 0), low_delta);
    try testing.expect(ft_m.max_abs_logit_diff < 1e-4);

    var fixed_cfg = rec_cfg;
    fixed_cfg.sparse_router_mode = .fixed_trace;
    fixed_cfg.fixed_step_trace = &trace_const;
    fixed_cfg.router_refresh_interval = 1;
    var sess_fixed = try metal.MetalSession.init(allocator, &device, &kernels, &gpu_w, fixed_cfg);
    defer sess_fixed.deinit();
    try sess_fixed.prefill(&prompt);
    _ = sess_fixed.releaseLowerEncoders();
    for (0..cont.len) |s| {
        const fl = try sess_fixed.nextLogits();
        const sm_f = try p5rec.computeExactStableKlAndNll(fl, fl, cont[s]);
        f_nlls[s] = sm_f.rec_nll;
        if (s + 1 < cont.len) {
            _ = try sess_fixed.stepForcedToken(cont[s]);
        }
    }
    try testing.expectEqual(@as(u64, 0), sess_fixed.gpu_stats.lower_encoder_decode_dispatches);

    const trajs = [_]p5rec.WindowNestedTrajectory{.{
        .window_id = "synth_live_metal_0",
        .group_id = "g0",
        .domain = .chat,
        .prompt_len = prompt.len,
        .target_tokens = &cont,
        .hier_step_nlls = &h_nlls,
        .rec_step_nlls = &r_nlls,
        .step_kls = &kls,
        .step_top1_agree = &t1s,
        .first_target_kl = ft_m.kl_hier_rec,
        .first_target_max_abs_logit_diff = ft_m.max_abs_logit_diff,
        .first_target_top1_agree = ft_m.top1_agree,
        .first_target_hier_nll = ft_m.hier_nll,
        .first_target_rec_nll = ft_m.rec_nll,
        .fixed_router_rec_step_nlls = &f_nlls,
        .step_recall_jaccard = &jaccs,
        .lower_enc_decode_dispatches = low_delta,
    }};
    const horizons = [_]usize{ 8, 16, 32 };
    var rep = try p5rec.evaluateNestedRecGenTrajectories(
        allocator,
        &trajs,
        &horizons,
        256,
        .{},
        .{ .replicates = 50, .seed = 2026_6504 },
    );
    defer rep.deinit();
    try testing.expect(rep.nested_prefix_verified);
    try testing.expect(rep.lower_enc_passed);
    try testing.expect(rep.horizons[2].router_isolation != null);
    try testing.expect(rep.horizons[2].router_isolation.?.mean_recall_jaccard >= 0.0 and rep.horizons[2].router_isolation.?.mean_recall_jaccard <= 1.0);
}

test "P6-G5-RECGEN-schema-v4-repartition-and-snapshot-fixed-trace" {
    const allocator = testing.allocator;

    // 1. Contiguous repartitioning for explicit `H=64..2048` on Schema v4 manifests (cont_len=512).
    const r_4k = try p5rec.repartitionContiguousWindowForHorizon(4096, 512, 4608, true, 2048);
    try testing.expectEqual(@as(usize, 2560), r_4k.prompt_len);
    try testing.expectEqual(@as(usize, 2048), r_4k.cont_len);
    try testing.expect(r_4k.repartitioned);

    const r_16k = try p5rec.repartitionContiguousWindowForHorizon(16384, 512, 16896, true, 2048);
    try testing.expectEqual(@as(usize, 14848), r_16k.prompt_len);
    try testing.expectEqual(@as(usize, 2048), r_16k.cont_len);
    try testing.expect(r_16k.repartitioned);

    const r_same = try p5rec.repartitionContiguousWindowForHorizon(4096, 512, 4608, true, 512);
    try testing.expectEqual(@as(usize, 4096), r_same.prompt_len);
    try testing.expectEqual(@as(usize, 512), r_same.cont_len);
    try testing.expect(!r_same.repartitioned);

    // Fail-closed on packed multi-doc and insufficient token budget (`1k`: 1536 < 1024 + 2048).
    try testing.expectError(error.SilentTruncationForbidden, p5rec.repartitionContiguousWindowForHorizon(4096, 512, 4608, false, 2048));
    try testing.expectError(error.SilentTruncationForbidden, p5rec.repartitionContiguousWindowForHorizon(1024, 512, 1536, true, 2048));

    // 2. Post-prefill snapshot-restored `.fixed_trace` replay eliminates prefill distortion (`#219`).
    var pw = try buildSyntheticHybridPhotonRecGen(allocator, 2026_6511);
    defer pw.deinit();

    var device = try metal.Device.initDefault();
    defer device.deinit();
    var kernels = try metal.PhotonKernelLib.init(&device);
    defer kernels.deinit();
    var gpu_w = try metal.MetalPhotonWeights.uploadFromPhotonWeights(allocator, &device, &pw, .{ .storage_mode = .shared });
    defer gpu_w.deinit();

    const base_cfg = generation.SessionConfig{
        .mode = .hier_gen,
        .max_context_tokens = 256,
        .sampling = .{ .mode = .greedy },
        .sparse_recall_top_k_override = 2,
        .one_softmax_bg_mode = .hier_adaptive,
        .sparse_router_mode = .p6_g2b_ckv_i8,
        .recall_repr_mode = .compressed_kv_int8,
        .recall_kv_cache_cap_mib = 16,
        .phase5_prefill_mode = .causal_group_frontier,
        .prefill_group_q = 16,
        .p5_pin_sink_blocks = 1,
        .p5_cache_policy = .causal_salience_hybrid,
        .compressed_kv_miss_policy = .demote_to_bg_summary,
    };
    var rec_cfg = base_cfg;
    rec_cfg.mode = .rec_gen;

    var sess_hier = try metal.MetalSession.init(allocator, &device, &kernels, &gpu_w, base_cfg);
    defer sess_hier.deinit();
    var sess_rec = try metal.MetalSession.init(allocator, &device, &kernels, &gpu_w, rec_cfg);
    defer sess_rec.deinit();

    var prompt: [80]u32 = undefined;
    for (&prompt, 0..) |*t, i| t.* = @intCast((i * 13 + 7) % 64);
    var cont: [16]u32 = undefined;
    for (&cont, 0..) |*t, i| t.* = @intCast((i * 17 + 3) % 64);

    try sess_hier.prefill(&prompt);
    try sess_rec.prefill(&prompt);
    _ = sess_rec.releaseLowerEncoders();
    const low_before = sess_rec.gpu_stats.lower_encoder_decode_dispatches;

    var rec_snap = try sess_rec.captureCausalSnapshot(allocator);
    defer rec_snap.deinit();

    var r_nlls: [16]f64 = undefined;
    var f_nlls: [16]f64 = undefined;
    var trace_rows: [16][]u32 = undefined;
    var trace_const: [16][]const u32 = undefined;
    var trace_n: usize = 0;
    defer for (trace_rows[0..trace_n]) |r| allocator.free(r);

    for (0..cont.len) |s| {
        const hl = try sess_hier.nextLogits();
        const rl = try sess_rec.nextLogits();
        const sm = try p5rec.computeExactStableKlAndNll(hl, rl, cont[s]);
        r_nlls[s] = sm.rec_nll;
        trace_rows[s] = try allocator.dupe(u32, sess_hier.activeRecallBlocks());
        trace_const[s] = trace_rows[s];
        trace_n += 1;
        if (s + 1 < cont.len) {
            _ = try sess_hier.stepForcedToken(cont[s]);
            _ = try sess_rec.stepForcedToken(cont[s]);
        }
    }

    // Restore post-prefill/post-release snapshot and replay `trace_const` strictly on decode.
    try sess_rec.restoreCausalSnapshot(&rec_snap);
    const saved_rm = sess_rec.config.sparse_router_mode;
    const saved_p5rm = sess_rec.config.p5_router_mode;
    const saved_ft = sess_rec.config.fixed_step_trace;
    defer {
        sess_rec.config.sparse_router_mode = saved_rm;
        sess_rec.config.p5_router_mode = saved_p5rm;
        sess_rec.config.fixed_step_trace = saved_ft;
    }
    sess_rec.config.sparse_router_mode = .fixed_trace;
    sess_rec.config.p5_router_mode = .legacy;
    sess_rec.config.fixed_step_trace = &trace_const;
    sess_rec.fixed_step_trace_cursor = 1;

    for (0..cont.len) |s| {
        const fl = try sess_rec.nextLogits();
        const sm_f = try p5rec.computeExactStableKlAndNll(fl, fl, cont[s]);
        f_nlls[s] = sm_f.rec_nll;
        try testing.expect(std.math.isFinite(f_nlls[s]));
        if (s + 1 < cont.len) {
            _ = try sess_rec.stepForcedToken(cont[s]);
        }
    }
    // Step 0 post-prefill NLL MUST match bit-identically (zero prefill distortion!) and 0 lower-enc dispatches!
    try testing.expectEqual(r_nlls[0], f_nlls[0]);
    try testing.expectEqual(low_before, sess_rec.gpu_stats.lower_encoder_decode_dispatches);
}
