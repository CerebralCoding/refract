const std = @import("std");
const testing = std.testing;
const refract = @import("refract");

const photon = refract.photon;
const metal = refract.metal;
const reference = refract.reference;
const mt = metal.memory_telemetry;

fn sleepMs(ms: u32) void {
    const ns_total: i64 = @as(i64, ms) * 1_000_000;
    var ts = std.c.timespec{
        .sec = @divTrunc(ns_total, 1_000_000_000),
        .nsec = @rem(ns_total, 1_000_000_000),
    };
    _ = std.c.nanosleep(&ts, null);
}

fn buildTinyHeteroPhotonWeights(allocator: std.mem.Allocator, seed: u64) !photon.PhotonWeights {
    var rng = reference.DeterministicRng.init(seed);
    const dec0_layers: usize = 4;
    const mask_l0: u64 = photon.PhotonConfig.periodicGdnMask(dec0_layers, 2);
    const pcfg = try photon.PhotonConfig.initLevels(&.{ 4, 4 }, &.{ 2, 1 }, .{
        .vocab_size = 64,
        .d_0_enc = 8,
        .d_model = 32,
        .d_ff = 64,
        .n_heads = 4,
        .n_kv_heads = 2,
        .head_dim = 8,
        .enc_layers = &.{ 1, 1 },
        .dec_layers = &.{ dec0_layers, 1 },
        .local_swa_window = 32,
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

    for (try pw.dec_embed.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.15);
    for (try pw.enc_embed.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.15);
    for (try pw.lm_head.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.15);
    if (pw.start_latent) |*sl| {
        for (try sl.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.15);
    }
    for (pw.levels) |*lvl| {
        switch (lvl.chunker) {
            .rmsnorm_linear => |*cw| {
                @memset(try cw.norm_weight.asSliceMut(f32), 1.0);
                for (try cw.proj_weight.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.08);
            },
            else => {},
        }
        for (try lvl.converter.weight.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.08);
        for ([_]*photon.TransformerStackWeights{ &lvl.encoder, &lvl.decoder }) |st| {
            @memset(try st.final_norm.asSliceMut(f32), 1.0);
            for (st.layers) |*layer| {
                @memset(try layer.attn_norm.asSliceMut(f32), 1.0);
                @memset(try layer.ffn_norm.asSliceMut(f32), 1.0);
                for (try layer.w_gate.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.08);
                for (try layer.w_up.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.08);
                for (try layer.w_down.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.08);
                if (layer.layer_kind == .full_attention) {
                    for (try layer.w_q.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.10);
                    for (try layer.w_k.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.10);
                    for (try layer.w_v.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.10);
                    for (try layer.w_o.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.10);
                } else if (layer.gdn) |*gw| {
                    for (try gw.in_proj_qkv.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.08);
                    for (try gw.in_proj_z.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.08);
                    for (try gw.in_proj_a.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.08);
                    for (try gw.in_proj_b.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.08);
                    for (try gw.conv1d_weight.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.10);
                    for (try gw.out_proj.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.08);
                    @memset(try gw.norm_weight.asSliceMut(f32), 1.0);
                }
            }
        }
    }
    return pw;
}

test "P6-G0.2-darwin-api-snapshot: TASK_VM_INFO, rusage_v4, HOST_VM_INFO64 & thermal state" {
    const os = mt.OsMemorySample.capture();
    try testing.expect(os.task_vm_valid);
    try testing.expect(os.rusage_valid);
    try testing.expect(os.host_vm_valid);
    try testing.expect(os.proc_phys_footprint_bytes > 0);
    try testing.expect(os.proc_resident_bytes > 0);
    try testing.expect(os.proc_os_lifetime_peak_bytes != null);
    try testing.expect(os.proc_os_lifetime_peak_source != .unavailable);
    try testing.expect(os.proc_os_lifetime_peak_bytes.? >= os.proc_phys_footprint_bytes);
    try testing.expect(os.host_page_size_bytes >= 4096);
    try testing.expect(os.system_physical_memory_bytes > 0);
    try testing.expect(os.thermal_state != .unknown);
}

test "P6-G0.2-spike: synthetic allocate-touch-free peak vs final footprint validation" {
    const allocator = testing.allocator;
    const baseline = mt.OsMemorySample.capture();

    var rec = try mt.MemoryTelemetryRecorder.init(allocator, null, 10);
    defer rec.deinit();
    try rec.recordPhase(.baseline, 0, null);

    // Allocate 256 MiB anonymous dirty pages via page_allocator (mmap/munmap) so freeing
    // returns pages directly to the OS and drops `phys_footprint` back toward baseline.
    const spike_bytes: usize = 256 * 1024 * 1024;
    const spike_buf = try std.heap.page_allocator.alloc(u8, spike_bytes);
    var freed = false;
    defer if (!freed) std.heap.page_allocator.free(spike_buf);

    // Touch every 4 KiB page with distinct non-zero values to defeat zero-page compression/dedup.
    var off: usize = 0;
    while (off < spike_bytes) : (off += 4096) {
        const v: u8 = @truncate((off >> 12) ^ 0xA5);
        spike_buf[off] = if (v == 0) 1 else v;
    }
    std.mem.doNotOptimizeAway(spike_buf.ptr);

    // Hold across several 10 ms background sampler ticks, and sample explicitly BEFORE freeing.
    sleepMs(80);
    try rec.recordPhase(.prefill_high_water_tile, 0, null);

    std.heap.page_allocator.free(spike_buf);
    freed = true;
    sleepMs(40);
    try rec.recordPhase(.post_deinit, 0, null);

    const summary = try rec.finishAndSummarize();

    // Background poller must have collected multiple ticks and captured the >=200 MiB spike.
    try testing.expect(summary.background_sample_count >= 5);
    try testing.expect(summary.m_peak_cold_phys_bytes >= baseline.proc_phys_footprint_bytes + 200 * 1024 * 1024);
    try testing.expect(summary.m_prefill_phys_bytes >= baseline.proc_phys_footprint_bytes + 200 * 1024 * 1024);

    // Final footprint after munmap must drop substantially below the spike peak.
    try testing.expect(summary.m_peak_cold_phys_bytes >= summary.m_final_phys_bytes + 150 * 1024 * 1024);

    // OS lifetime high-water mark must be >= captured spike peak and bound kind must be honest.
    const end_lp = summary.proc_os_lifetime_peak_end_bytes orelse return error.MissingOsLifetimePeak;
    try testing.expect(end_lp >= summary.m_prefill_phys_bytes);
    const start_lp = summary.proc_os_lifetime_peak_start_bytes orelse 0;
    if (end_lp > start_lp) {
        try testing.expectEqual(mt.PeakBoundKind.os_lifetime_and_sampled, summary.cold_peak_bound_kind);
    } else {
        try testing.expectEqual(mt.PeakBoundKind.sampled_lower_bound, summary.cold_peak_bound_kind);
    }
}

test "P6-G0.2-metal-drain: Metal allocation spike, deferred in-flight release & autorelease drain" {
    const allocator = testing.allocator;
    var device = metal.Device.initDefault() catch |err| switch (err) {
        error.DeviceUnavailable => return error.SkipZigTest,
        else => return err,
    };
    defer device.deinit();

    // Strict lifetime ordering: `rec.deinit()` runs BEFORE `device.deinit()`.
    var rec = try mt.MemoryTelemetryRecorder.init(allocator, &device, 10);
    defer rec.deinit();

    device.drainDeferredReleases();
    const baseline_driver = device.driverCurrentAllocatedBytes();
    try testing.expectEqual(@as(usize, 0), device.accounting.live_buffer_count);
    try rec.recordPhase(.baseline, 0, null);

    const half_spike: usize = 64 * 1024 * 1024;
    {
        const pool = metal.c_abi.refract_metal_autorelease_pool_push();
        defer metal.c_abi.refract_metal_autorelease_pool_pop(pool);

        var src = try device.allocShared(half_spike);
        var src_freed = false;
        defer if (!src_freed) src.deinit();

        var dst = try device.allocPrivate(half_spike);
        var dst_freed = false;
        defer if (!dst_freed) dst.deinit();

        const src_bytes = try src.asBytesMut();
        var off: usize = 0;
        while (off < src_bytes.len) : (off += 16384) {
            src_bytes[off] = 0x5A;
        }

        // Sample BEFORE releasing while both 64 MiB buffers are live.
        try rec.recordPhase(.prefill_alloc, 0, null);

        var cmd = try device.beginCommandBuffer();
        defer cmd.deinit();
        try cmd.encodeBlitCopy(&src, 0, &dst, 0, @intCast(half_spike));
        try cmd.commit();

        // Release both buffers while the blit command buffer may still be in flight,
        // exercising `bridge.m`'s deferred release queue (`deferred_bufs`).
        src.deinit();
        src_freed = true;
        dst.deinit();
        dst_freed = true;

        _ = try cmd.wait(null, "p6_g02_drain_blit");
    }

    try rec.recordPhase(.post_drain, 0, null);
    const summary = try rec.finishAndSummarize();

    try testing.expect(summary.m_tracked_cold_peak_allocated_bytes >= 2 * half_spike);
    try testing.expect(summary.m_driver_cold_peak_bytes >= baseline_driver + 120 * 1024 * 1024);
    try testing.expectEqual(@as(usize, 0), summary.m_final_live_buffer_count);
    try testing.expectEqual(@as(u64, 0), summary.m_final_tracked_allocated_bytes);
    try testing.expectEqual(@as(u64, 0), summary.m_final_tracked_logical_bytes);
    // Metal driver allocation must reclaim back near baseline after completion + autorelease drain.
    try testing.expect(summary.m_final_driver_bytes <= baseline_driver + 8 * 1024 * 1024);
}

test "P6-G0.2-lifecycle-cycles: >=5 cycle load/prefill/decode/append/release/reset/cap-ownership leak test" {
    const allocator = testing.allocator;
    var device = metal.Device.initDefault() catch |err| switch (err) {
        error.DeviceUnavailable => return error.SkipZigTest,
        else => return err,
    };
    defer device.deinit();

    var kernels = try metal.PhotonKernelLib.init(&device);
    defer kernels.deinit();

    var host_w = try buildTinyHeteroPhotonWeights(allocator, 2026_0602);
    defer host_w.deinit();

    var prompt_96: [96]u32 = undefined;
    for (&prompt_96, 0..) |*tok, i| tok.* = @intCast((i * 7 + 3) % 64);
    var append_16: [16]u32 = undefined;
    for (&append_16, 0..) |*tok, i| tok.* = @intCast((i * 11 + 5) % 64);

    const num_cycles: usize = 6;
    var cycle_final_driver: [num_cycles]u64 = @splat(0);

    for (0..num_cycles) |cyc| {
        const cyc_pool = metal.c_abi.refract_metal_autorelease_pool_push();
        defer metal.c_abi.refract_metal_autorelease_pool_pop(cyc_pool);

        var rec = try mt.MemoryTelemetryRecorder.init(allocator, &device, 15);
        defer rec.deinit();
        try rec.recordPhase(.baseline, 0, null);

        var gpu_w = try metal.MetalPhotonWeights.uploadFromPhotonWeights(allocator, &device, &host_w, .{
            .precision = .f32,
            .storage_mode = .private,
        });
        var gpu_w_deinited = false;
        defer if (!gpu_w_deinited) gpu_w.deinit();

        const load_bd = mt.capturePhotonBreakdown(&device, &gpu_w, null, &.{}, &.{});
        try testing.expect(load_bd.isFullyReconciled());
        try testing.expect(load_bd.weights_core_decode.allocated > 0);
        try testing.expect(load_bd.weights_lower_encoder.allocated > 0);
        try rec.recordPhase(.post_load, 0, load_bd);

        rec.markRuntimeScopeStart();

        const use_recgen = (cyc == num_cycles - 1);
        var sess = try metal.MetalSession.init(allocator, &device, &kernels, &gpu_w, .{
            .mode = if (use_recgen) .rec_gen else .hier_gen,
            .max_context_tokens = 256,
            .retain_encoder_for_multiturn = use_recgen,
            .sampling = .{ .mode = .greedy },
            .sparse_recall_top_k_override = 2,
            .one_softmax_bg_mode = .hier_adaptive,
            .bg_adaptive_top_m = 4,
            .sparse_router_mode = .mean_key_q,
            .router_refresh_interval = 1,
            .recall_repr_mode = .compressed_kv_int8,
            .recall_kv_cache_cap_mib = 1,
            .phase5_prefill_mode = .causal_group_frontier,
            .prefill_group_q = 16,
            .p5_router_mode = .extrema,
            .p5_cache_policy = .stratified_coverage,
            .compressed_kv_miss_policy = .demote_to_bg_summary,
        });
        var sess_deinited = false;
        defer if (!sess_deinited) sess.deinit();

        const init_bd = mt.capturePhotonBreakdown(&device, &gpu_w, &sess, &.{}, &.{});
        try testing.expect(init_bd.isFullyReconciled());
        try testing.expect(init_bd.kv_cache.allocated > 0);
        try testing.expect(init_bd.gdn_state.allocated > 0);
        try testing.expect(init_bd.sketches_directory.allocated > 0);
        try testing.expect(init_bd.scratch.allocated > 0);
        try testing.expect(init_bd.host_staging.allocated > 0);
        try testing.expect(init_bd.lower_encoder_session.allocated > 0);
        try testing.expectEqual(@as(u64, 0), init_bd.oracle_diagnostic.allocated);

        // Enforce bounded compressed-KV cap ownership on every cycle.
        const mrep = sess.memoryReport();
        try testing.expect(mrep.compressed_kv_cap_bytes == 1024 * 1024);
        try testing.expect(mrep.compressed_kv_subsystem_allocated_bytes <= mrep.compressed_kv_cap_bytes);
        try rec.recordPhase(.session_init, 0, init_bd);

        // Prefill (with opt-in pre-free memory hook capturing transient prefill_arena/sub_arena peak)
        rec.bindPhotonObjects(&gpu_w, &sess);
        sess.attachMemoryHook(rec.asPhaseHook());
        defer if (!sess_deinited) sess.attachMemoryHook(null);

        try sess.prefill(&prompt_96);
        const post_pref_bd = mt.capturePhotonBreakdown(&device, &gpu_w, &sess, &.{}, &.{});
        try testing.expect(post_pref_bd.isFullyReconciled());

        // Verify pre-free hook emitted `.prefill_alloc`, `.prefill_high_water_tile`, and
        // `.post_prefill_pre_release` BEFORE temporary arenas were freed, and that every
        // recorded breakdown reconciled 100% of device-tracked GPU bytes.
        var saw_prefill_alloc = false;
        var saw_high_water_tile = false;
        var saw_post_prefill_pre_release = false;
        var max_prefill_tracked_alloc: u64 = 0;
        for (rec.phases.items) |pr| {
            if (pr.breakdown) |bd| {
                try testing.expect(bd.isFullyReconciled());
            }
            if (pr.phase == .prefill_alloc) saw_prefill_alloc = true;
            if (pr.phase == .prefill_high_water_tile) saw_high_water_tile = true;
            if (pr.phase == .post_prefill_pre_release) saw_post_prefill_pre_release = true;
            if (pr.phase.isPrefillPhase()) {
                if (pr.metal.tracked_allocated_bytes > max_prefill_tracked_alloc) {
                    max_prefill_tracked_alloc = pr.metal.tracked_allocated_bytes;
                }
            }
        }
        try testing.expect(saw_prefill_alloc);
        try testing.expect(saw_high_water_tile);
        try testing.expect(saw_post_prefill_pre_release);
        // Transient `prefill_arena` + `sub_arena` peak must strictly exceed post-init steady tracked bytes!
        try testing.expect(max_prefill_tracked_alloc > init_bd.totalClassifiedGpu().allocated);

        // Append tokens at group boundary (`pos = 96`, `Q = 16`), then decode 8 steps.
        try sess.appendTokens(&append_16);
        const post_app_bd = mt.capturePhotonBreakdown(&device, &gpu_w, &sess, &.{}, &.{});
        try testing.expect(post_app_bd.isFullyReconciled());
        try rec.recordPhase(.post_append, 0, post_app_bd);

        for (0..8) |step| {
            _ = try sess.stepToken();
            try rec.recordPhase(.decode_sample, @intCast(step), null);
        }

        try sess.reset();
        const post_rst_bd = mt.capturePhotonBreakdown(&device, &gpu_w, &sess, &.{}, &.{});
        try testing.expect(post_rst_bd.isFullyReconciled());
        try rec.recordPhase(.post_reset, 0, post_rst_bd);

        // Re-prefill then physically release both session lower encoders and weight lower encoders.
        try sess.prefill(&prompt_96);
        const tracked_before_rel = device.accounting.totalAllocatedBytes();
        const full_rel = sess.releaseLowerEncodersAndWeights(&gpu_w);
        try testing.expect(full_rel.session.totalAllocatedBytesReleased() > 0);
        try testing.expect(full_rel.weights.allocated_bytes_released > 0);
        try testing.expect(device.accounting.totalAllocatedBytes() < tracked_before_rel);

        const post_rel_bd = mt.capturePhotonBreakdown(&device, &gpu_w, &sess, &.{}, &.{});
        try testing.expect(post_rel_bd.isFullyReconciled());
        try testing.expectEqual(@as(u64, 0), post_rel_bd.weights_lower_encoder.allocated);
        try testing.expectEqual(@as(u64, 0), post_rel_bd.lower_encoder_session.allocated);
        try rec.recordPhase(.post_lower_encoder_release, 0, post_rel_bd);

        // Clean deinit of session and weights + Metal deferred drain.
        sess.attachMemoryHook(null);
        rec.bindPhotonObjects(&gpu_w, null);
        sess.deinit();
        sess_deinited = true;
        rec.bindPhotonObjects(null, null);
        gpu_w.deinit();
        gpu_w_deinited = true;

        try rec.recordPhase(.post_deinit, 0, mt.capturePhotonBreakdown(&device, null, null, &.{}, &.{}));
        const summary = try rec.finishAndSummarize();

        // Exact zero Metal buffer leak after EVERY cycle.
        try testing.expectEqual(@as(usize, 0), summary.m_final_live_buffer_count);
        try testing.expectEqual(@as(u64, 0), summary.m_final_tracked_allocated_bytes);
        try testing.expectEqual(@as(u64, 0), summary.m_final_tracked_logical_bytes);
        try testing.expect(summary.cold_load_observed);
        try testing.expect(summary.runtime_scope_active);
        try testing.expect(summary.m_tracked_runtime_peak_allocated_bytes > 0);
        try testing.expect(summary.decode_sample_count == 8);
        try testing.expect(summary.m_steady_phys_bytes > 0);

        cycle_final_driver[cyc] = summary.m_final_driver_bytes;
    }

    // After cycle 0 pipeline warmup, steady final Metal driver memory must not drift upward.
    try testing.expect(cycle_final_driver[num_cycles - 1] <= cycle_final_driver[1] + 4 * 1024 * 1024);
    try testing.expectEqual(@as(usize, 0), device.accounting.live_buffer_count);
}

test "P6-G0.2-summary-math: median, lifetime-vs-interval peak honesty, HandleDeduper & JSON export" {
    const allocator = testing.allocator;

    // 1. Median math (odd, even, overflow-safe near maxInt(u64))
    var odd = [_]u64{ 90, 10, 50, 30, 70 };
    try testing.expectEqual(@as(u64, 50), mt.medianU64InPlace(&odd));
    var even = [_]u64{ 40, 10, 30, 20 };
    try testing.expectEqual(@as(u64, 25), mt.medianU64InPlace(&even));
    var hi = [_]u64{ std.math.maxInt(u64) - 4, std.math.maxInt(u64) - 2 };
    try testing.expectEqual(std.math.maxInt(u64) - 3, mt.medianU64InPlace(&hi));

    // 2. Scope peak honesty: only `.os_lifetime_and_sampled` when lifetime peak strictly advances.
    const adv = mt.resolveScopePeak(500, 400, 650);
    try testing.expectEqual(mt.PeakBoundKind.os_lifetime_and_sampled, adv.kind);
    try testing.expectEqual(@as(u64, 650), adv.peak_bytes);

    const shadowed = mt.resolveScopePeak(300, 900, 900);
    try testing.expectEqual(mt.PeakBoundKind.sampled_lower_bound, shadowed.kind);
    try testing.expectEqual(@as(u64, 300), shadowed.peak_bytes);

    const unavail = mt.resolveScopePeak(300, null, null);
    try testing.expectEqual(mt.PeakBoundKind.sampled_lower_bound, unavail.kind);
    try testing.expectEqual(@as(u64, 300), unavail.peak_bytes);

    // Scoped monotonic counter guard (e.g., `proc_compressed_peak_bytes`):
    try testing.expectEqual(@as(u64, 128), mt.resolveScopedMonotonicPeak(128, 512, 512));
    try testing.expectEqual(@as(u64, 768), mt.resolveScopedMonotonicPeak(128, 512, 768));

    // 3. ThermalState severity ordering
    try testing.expectEqual(mt.ThermalState.nominal, mt.ThermalState.worst(.unknown, .nominal));
    try testing.expectEqual(mt.ThermalState.serious, mt.ThermalState.worst(.fair, .serious));
    try testing.expectEqual(mt.ThermalState.critical, mt.ThermalState.worst(.critical, .nominal));

    // 4. HandleDeduper prevents double-counting aliased Buffer handles
    var dummy_a: u8 = 0;
    var dummy_b: u8 = 0;
    var deduper = mt.HandleDeduper{};
    var pair = mt.GpuBytePair{};
    const fake_a = metal.Buffer{
        .device = undefined,
        .handle = @ptrCast(&dummy_a),
        .storage_mode = .private,
        .logical_bytes = 1000,
        .allocated_bytes = 4096,
        .gpu_address = 0,
    };
    const fake_a_alias = fake_a;
    const fake_b = metal.Buffer{
        .device = undefined,
        .handle = @ptrCast(&dummy_b),
        .storage_mode = .shared,
        .logical_bytes = 2000,
        .allocated_bytes = 16384,
        .gpu_address = 0,
    };
    deduper.addBuffer(&fake_a, &pair);
    deduper.addBuffer(&fake_a_alias, &pair);
    deduper.addBuffer(&fake_b, &pair);
    try testing.expectEqual(@as(usize, 2), deduper.unique_count);
    try testing.expectEqual(@as(usize, 1), deduper.duplicate_skips);
    try testing.expectEqual(@as(u64, 4096 + 16384), pair.allocated);
    try testing.expectEqual(@as(u64, 1000 + 2000), pair.logical);

    // 5. JSON export round-trip validity & proc_* vs host_* field separation
    const summary = mt.MemorySummary{
        .cold_load_observed = true,
        .m_peak_cold_phys_bytes = 1000,
        .cold_peak_bound_kind = .os_lifetime_and_sampled,
        .m_tracked_cold_peak_allocated_bytes = 800,
        .m_tracked_cold_peak_logical_bytes = 750,
        .m_driver_cold_peak_bytes = 900,
        .runtime_scope_active = true,
        .m_peak_runtime_phys_bytes = 700,
        .runtime_peak_bound_kind = .sampled_lower_bound,
        .proc_os_lifetime_peak_end_bytes = 1000,
        .proc_os_lifetime_peak_source = .ledger_and_rusage,
        .m_prefill_phys_bytes = 700,
        .m_steady_phys_bytes = 600,
        .m_final_phys_bytes = 200,
        .proc_compressed_peak_bytes = 64,
        .host_vm_valid = true,
        .host_page_size_bytes = 16384,
        .host_swapin_pages_delta = 2,
        .host_swapout_pages_delta = 1,
        .host_compressor_pages_current = 12,
        .host_compressor_pages_peak_sampled = 15,
        .worst_thermal_state = .fair,
    };
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(allocator);
    try summary.appendJson(&buf, allocator);

    var parsed = try std.json.parseFromSlice(std.json.Value, allocator, buf.items, .{});
    defer parsed.deinit();
    const obj = parsed.value.object;
    try testing.expectEqual(true, obj.get("cold_load_observed").?.bool);
    try testing.expectEqual(@as(i64, 1000), obj.get("m_peak_cold_phys_bytes").?.integer);
    try testing.expectEqualStrings("os_lifetime_and_sampled", obj.get("cold_peak_bound_kind").?.string);
    try testing.expectEqualStrings("sampled_lower_bound", obj.get("runtime_peak_bound_kind").?.string);
    try testing.expectEqual(@as(i64, 64), obj.get("proc_compressed_peak_bytes").?.integer);
    try testing.expectEqual(@as(i64, 2), obj.get("host_swapin_pages_delta").?.integer);
    try testing.expectEqual(@as(i64, 15), obj.get("host_compressor_pages_peak_sampled").?.integer);
    try testing.expectEqualStrings("fair", obj.get("worst_thermal_state").?.string);
}
