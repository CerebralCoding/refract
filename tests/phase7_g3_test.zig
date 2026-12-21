const std = @import("std");
const testing = std.testing;
const refract = @import("refract");

const metal = refract.metal;
const p6r = metal.photon_router_p6;
const cache_p6 = metal.photon_cache_p6;
const photon = refract.photon;
const generation = refract.generation;
const reference = refract.reference;

fn allocAndUpload(
    dev: *metal.Device,
    comptime T: type,
    data: []const T,
) !metal.Buffer {
    const byte_len = @max(data.len * @sizeOf(T), @sizeOf(u32));
    var buf = try dev.allocShared(byte_len);
    errdefer buf.deinit();
    if (data.len > 0) {
        try buf.writeSlice(T, data);
    } else {
        @memset(try buf.asBytesMut(), 0);
    }
    return buf;
}

const GpuRouteArmResult = struct {
    chosen_k: usize,
    resident_k: usize,
    shortlist_count: usize,
    bg_count: usize,
    selected_blocks: [32]u32,
    selected_slots: [32]u32,
    sticky_out: []f32,
    xlayer_out: []f32,
    bg_ids: []u32,
    bg_log_w: []f32,

    fn deinit(self: *GpuRouteArmResult, allocator: std.mem.Allocator) void {
        allocator.free(self.sticky_out);
        allocator.free(self.xlayer_out);
        allocator.free(self.bg_ids);
        allocator.free(self.bg_log_w);
    }
};

fn runGpuP6RouteArm(
    allocator: std.mem.Allocator,
    dev: *metal.Device,
    kernels: *const metal.PhotonKernelLib,
    q: []const f32,
    ext: *const p6r.CertifiedExtremaI8Store,
    ckv: *const p6r.CompressedKeyI8Store,
    block_to_slot: []const u32,
    sticky_init: []const f32,
    xlayer_init: []const f32,
    elig_blocks: usize,
    n_heads: usize,
    cfg: p6r.RouterP6Config,
) !GpuRouteArmResult {
    const l_cap = cfg.effectiveShortlistCap(elig_blocks);
    const sl_out_cap = if (cfg.shortlist_resident_backfill)
        @min(elig_blocks, @min(l_cap * 2, p6r.MAX_STAGE1_SHORTLIST))
    else
        l_cap;
    const bg_cap = @max(elig_blocks * 2, 64);

    var b_q = try allocAndUpload(dev, f32, q);
    defer b_q.deinit();
    var b_kmin = try allocAndUpload(dev, i8, ext.k_min_i8);
    defer b_kmin.deinit();
    var b_kmax = try allocAndUpload(dev, i8, ext.k_max_i8);
    defer b_kmax.deinit();
    var b_esc = try allocAndUpload(dev, f32, ext.scales);
    defer b_esc.deinit();
    var b_ckv_k = try allocAndUpload(dev, i8, ckv.k_i8);
    defer b_ckv_k.deinit();
    var b_ckv_s = try allocAndUpload(dev, f32, ckv.k_scales);
    defer b_ckv_s.deinit();
    var b_b2s = try allocAndUpload(dev, u32, block_to_slot);
    defer b_b2s.deinit();
    var b_dummy = try dev.allocShared(64 * @sizeOf(u32));
    defer b_dummy.deinit();
    @memset(try b_dummy.asSliceMut(u32), 0);

    var b_s1 = try dev.allocShared(n_heads * elig_blocks * @sizeOf(f32));
    defer b_s1.deinit();
    var b_prio = try dev.allocShared(elig_blocks * @sizeOf(f32));
    defer b_prio.deinit();
    var b_sl_blks = try dev.allocShared(p6r.MAX_STAGE1_SHORTLIST * @sizeOf(u32));
    defer b_sl_blks.deinit();
    var b_sl_slots = try dev.allocShared(p6r.MAX_STAGE1_SHORTLIST * @sizeOf(u32));
    defer b_sl_slots.deinit();
    var b_sl_cnt = try dev.allocShared(4 * @sizeOf(u32));
    defer b_sl_cnt.deinit();
    @memset(try b_sl_cnt.asSliceMut(u32), 0);
    var b_s2 = try dev.allocShared(n_heads * p6r.MAX_STAGE1_SHORTLIST * @sizeOf(f32));
    defer b_s2.deinit();

    var b_sel_blks = try dev.allocShared(32 * @sizeOf(u32));
    defer b_sel_blks.deinit();
    @memset(try b_sel_blks.asSliceMut(u32), 0);
    var b_sel_slots = try dev.allocShared(32 * @sizeOf(u32));
    defer b_sel_slots.deinit();
    @memset(try b_sel_slots.asSliceMut(u32), p6r.INVALID_CKV_SLOT);
    var b_meta = try dev.allocShared(32 * @sizeOf(u32));
    defer b_meta.deinit();
    @memset(try b_meta.asSliceMut(u32), 0);
    var b_bitset = try dev.allocShared(((elig_blocks + 31) / 32) * @sizeOf(u32));
    defer b_bitset.deinit();
    @memset(try b_bitset.asSliceMut(u32), 0);

    var b_sticky = try allocAndUpload(dev, f32, sticky_init);
    defer b_sticky.deinit();
    var b_xlayer = try allocAndUpload(dev, f32, xlayer_init);
    defer b_xlayer.deinit();
    var b_bg_ids = try dev.allocShared(bg_cap * @sizeOf(u32));
    defer b_bg_ids.deinit();
    @memset(try b_bg_ids.asSliceMut(u32), 0);
    var b_bg_lw = try dev.allocShared(bg_cap * @sizeOf(f32));
    defer b_bg_lw.deinit();
    @memset(try b_bg_lw.asSliceMut(f32), 0.0);

    const use_sticky = cfg.sticky_beta > 0.0;
    const use_xlayer = cfg.xlayer_alpha > 0.0;
    const l1_base = elig_blocks;

    var cmd = try dev.beginCommandBuffer();
    defer cmd.deinit();
    {
        var enc = try cmd.beginComputeEncoder();
        defer enc.end();

        try kernels.encodeP6Stage1ScoreExtremaI8(
            &enc,
            metal.BufferSlice.whole(&b_q),
            metal.BufferSlice.whole(&b_kmin),
            metal.BufferSlice.whole(&b_kmax),
            metal.BufferSlice.whole(&b_esc),
            metal.BufferSlice.whole(&b_s1),
            elig_blocks,
            ext.block_size,
            ext.subblock_count,
            n_heads,
            ext.n_kv_heads,
            ext.head_dim,
        );
        enc.memoryBarrier();
        try kernels.encodeP6Stage1SelectShortlistStickyXlayerOpts(
            &enc,
            metal.BufferSlice.whole(&b_s1),
            metal.BufferSlice.whole(&b_b2s),
            metal.BufferSlice.whole(&b_dummy),
            metal.BufferSlice.whole(&b_prio),
            metal.BufferSlice.whole(&b_sl_blks),
            metal.BufferSlice.whole(&b_sl_slots),
            metal.BufferSlice.whole(&b_sl_cnt),
            metal.BufferSlice.whole(&b_sticky),
            metal.BufferSlice.whole(&b_xlayer),
            elig_blocks,
            n_heads,
            l_cap,
            cfg.pin_sink_blocks,
            false,
            use_sticky,
            cfg.sticky_gamma,
            use_xlayer,
            false,
            cfg.xlayer_alpha,
            cfg.shortlist_resident_backfill,
            sl_out_cap,
        );
        enc.memoryBarrier();
        try kernels.encodeP6Stage2ScoreShortlistCkvI8(
            &enc,
            metal.BufferSlice.whole(&b_q),
            metal.BufferSlice.whole(&b_ckv_k),
            metal.BufferSlice.whole(&b_ckv_s),
            metal.BufferSlice.whole(&b_s1),
            metal.BufferSlice.whole(&b_sl_blks),
            metal.BufferSlice.whole(&b_sl_slots),
            metal.BufferSlice.whole(&b_sl_cnt),
            metal.BufferSlice.whole(&b_s2),
            elig_blocks,
            sl_out_cap,
            ext.block_size,
            n_heads,
            ext.n_kv_heads,
            ext.head_dim,
            cfg.evicted_slack_bias,
        );
        enc.memoryBarrier();
        try kernels.encodeP6SelectSubmodularTopKFullXlayerG3(
            &enc,
            metal.BufferSlice.whole(&b_s2),
            metal.BufferSlice.whole(&b_sl_blks),
            metal.BufferSlice.whole(&b_sl_slots),
            metal.BufferSlice.whole(&b_sl_cnt),
            metal.BufferSlice.whole(&b_dummy),
            metal.BufferSlice.whole(&b_sel_blks),
            metal.BufferSlice.whole(&b_sel_slots),
            metal.BufferSlice.whole(&b_meta),
            metal.BufferSlice.whole(&b_bitset),
            metal.BufferSlice.whole(&b_sticky),
            metal.BufferSlice.whole(&b_bg_ids),
            metal.BufferSlice.whole(&b_bg_lw),
            metal.BufferSlice.whole(&b_xlayer),
            elig_blocks,
            sl_out_cap,
            n_heads,
            cfg.k_min,
            cfg.k_max,
            cfg.pin_sink_blocks,
            false,
            cfg.require_resident_for_exact,
            true,
            use_sticky,
            use_xlayer,
            true,
            true,
            l1_base,
            0,
            0,
            @floatCast(@log(@as(f64, @floatFromInt(ext.block_size)))),
            bg_cap,
            cfg.stage2_inv_temp,
            cfg.submodular_tau,
            cfg.adaptive_coverage_threshold,
            cfg.sticky_gamma,
            cfg.sticky_beta,
            cfg.xlayer_alpha,
            0,
            cfg.norm_resident_only,
            cfg.sticky_resident_only,
        );
    }
    _ = try cmd.commitAndWait(null, "p7_g3_route_arm");

    const meta = try b_meta.asSliceConst(u32);
    const ck: usize = @min(@as(usize, meta[0]), 32);
    const res_k: usize = @min(@as(usize, meta[1]), 32);
    const bg_cnt: usize = @min(@as(usize, meta[4]), bg_cap);
    const sl_cnt: usize = (try b_sl_cnt.asSliceConst(u32))[0];

    var sel_b: [32]u32 = @splat(0);
    var sel_s: [32]u32 = @splat(p6r.INVALID_CKV_SLOT);
    const gpu_sb = try b_sel_blks.asSliceConst(u32);
    const gpu_ss = try b_sel_slots.asSliceConst(u32);
    @memcpy(sel_b[0..ck], gpu_sb[0..ck]);
    @memcpy(sel_s[0..ck], gpu_ss[0..ck]);

    const sticky_out = try allocator.dupe(f32, (try b_sticky.asSliceConst(f32))[0..elig_blocks]);
    errdefer allocator.free(sticky_out);
    const xlayer_out = try allocator.dupe(f32, (try b_xlayer.asSliceConst(f32))[0..elig_blocks]);
    errdefer allocator.free(xlayer_out);
    const bg_ids = try allocator.dupe(u32, (try b_bg_ids.asSliceConst(u32))[0..bg_cnt]);
    errdefer allocator.free(bg_ids);
    const bg_lw = try allocator.dupe(f32, (try b_bg_lw.asSliceConst(f32))[0..bg_cnt]);
    errdefer allocator.free(bg_lw);

    return .{
        .chosen_k = ck,
        .resident_k = res_k,
        .shortlist_count = sl_cnt,
        .bg_count = bg_cnt,
        .selected_blocks = sel_b,
        .selected_slots = sel_s,
        .sticky_out = sticky_out,
        .xlayer_out = xlayer_out,
        .bg_ids = bg_ids,
        .bg_log_w = bg_lw,
    };
}

test "P7-G3-ablation-all-resident-coincidence" {
    const allocator = testing.allocator;
    const elig_blocks: usize = 40;
    const block_size: usize = 16;
    const n_heads: usize = 12;
    const n_kv_heads: usize = 2;
    const head_dim: usize = 32;
    const kv_stride = n_kv_heads * head_dim;

    var rng = reference.DeterministicRng.init(0x7301_BEEF);
    const k_tokens = try allocator.alloc(f32, elig_blocks * block_size * kv_stride);
    defer allocator.free(k_tokens);
    const q = try allocator.alloc(f32, n_heads * head_dim);
    defer allocator.free(q);
    for (k_tokens) |*v| v.* = rng.nextNormal(0.8);
    for (q) |*v| v.* = rng.nextNormal(0.9);

    // Inject identical keys across blocks 10 and 11 to test deterministic tie-breaking across all arms.
    const blk_elems = block_size * kv_stride;
    @memcpy(k_tokens[11 * blk_elems .. 12 * blk_elems], k_tokens[10 * blk_elems .. 11 * blk_elems]);

    var ext = try p6r.buildCertifiedExtremaI8(allocator, k_tokens, elig_blocks, block_size, 2, n_kv_heads, head_dim);
    defer ext.deinit();

    var block_to_slot: [elig_blocks]u32 = undefined;
    for (0..elig_blocks) |b| block_to_slot[b] = @intCast(b); // All-resident control!

    var ckv = try p6r.quantizeKeysToCompressedI8(allocator, k_tokens, &block_to_slot, elig_blocks, block_size, n_kv_heads, head_dim);
    defer ckv.deinit();

    var sticky_init: [elig_blocks]f32 = @splat(0.0);
    var xlayer_init: [elig_blocks]f32 = @splat(0.0);
    for (0..elig_blocks) |b| {
        sticky_init[b] = @as(f32, @floatFromInt((b * 13) % 17)) / 32.0;
        xlayer_init[b] = @as(f32, @floatFromInt((b * 7) % 19)) / 32.0;
    }

    var dev = try metal.Device.initDefault();
    defer dev.deinit();
    var kernels = try metal.PhotonKernelLib.init(&dev);
    defer kernels.deinit();

    const base_cfg = p6r.RouterP6Config{
        .block_size = block_size,
        .subblock_count = 2,
        .shortlist_alpha = 2,
        .max_shortlist = 16,
        .k_max = 8,
        .k_min = 8,
        .pin_sink_blocks = 1,
        .sticky_gamma = 0.85,
        .sticky_beta = 0.15,
        .xlayer_alpha = 0.35,
    };

    const ArmCase = struct {
        backfill: bool,
        norm_res: bool,
        sticky_res: bool,
    };
    const cases = [_]ArmCase{
        .{ .backfill = false, .norm_res = false, .sticky_res = false }, // R00
        .{ .backfill = false, .norm_res = true, .sticky_res = false }, // R01
        .{ .backfill = true, .norm_res = false, .sticky_res = false }, // R10
        .{ .backfill = true, .norm_res = true, .sticky_res = false }, // R11
        .{ .backfill = true, .norm_res = true, .sticky_res = true }, // R11 + sticky_resident_only
    };

    var ref_gpu = try runGpuP6RouteArm(allocator, &dev, &kernels, q, &ext, &ckv, &block_to_slot, &sticky_init, &xlayer_init, elig_blocks, n_heads, base_cfg);
    defer ref_gpu.deinit(allocator);

    for (cases) |tc| {
        var cfg = base_cfg;
        cfg.shortlist_resident_backfill = tc.backfill;
        cfg.norm_resident_only = tc.norm_res;
        cfg.sticky_resident_only = tc.sticky_res;

        // CPU run
        var cpu_sticky: [elig_blocks]f32 = sticky_init;
        var cpu_xlayer: [elig_blocks]f32 = xlayer_init;
        var cpu_sel_b: [32]u32 = @splat(0);
        var cpu_sel_s: [32]u32 = @splat(p6r.INVALID_CKV_SLOT);
        const cpu_res = try p6r.cpuRouteOptionG2BStickyXlayer(
            allocator,
            q,
            &ext,
            &ckv,
            &block_to_slot,
            null,
            &cpu_sticky,
            &cpu_xlayer,
            true,
            elig_blocks,
            n_heads,
            null,
            cfg,
            &cpu_sel_b,
            &cpu_sel_s,
            null,
        );

        // GPU run
        var gpu_res = try runGpuP6RouteArm(allocator, &dev, &kernels, q, &ext, &ckv, &block_to_slot, &sticky_init, &xlayer_init, elig_blocks, n_heads, cfg);
        defer gpu_res.deinit(allocator);

        // All 4 arms + sticky_resident_only MUST coincide bit-for-bit with R00 on all-resident control!
        try testing.expectEqual(ref_gpu.chosen_k, gpu_res.chosen_k);
        try testing.expectEqual(ref_gpu.resident_k, gpu_res.resident_k);
        try testing.expectEqual(ref_gpu.shortlist_count, gpu_res.shortlist_count);
        try testing.expectEqual(ref_gpu.bg_count, gpu_res.bg_count);
        try testing.expectEqualSlices(u32, ref_gpu.selected_blocks[0..ref_gpu.chosen_k], gpu_res.selected_blocks[0..gpu_res.chosen_k]);
        try testing.expectEqualSlices(u32, ref_gpu.selected_slots[0..ref_gpu.chosen_k], gpu_res.selected_slots[0..gpu_res.chosen_k]);
        try testing.expectEqualSlices(u32, ref_gpu.bg_ids, gpu_res.bg_ids);

        // CPU <-> GPU exact parity!
        try testing.expectEqual(cpu_res.chosen_k, gpu_res.chosen_k);
        try testing.expectEqualSlices(u32, cpu_sel_b[0..cpu_res.chosen_k], gpu_res.selected_blocks[0..gpu_res.chosen_k]);
        try testing.expectEqualSlices(u32, cpu_sel_s[0..cpu_res.chosen_k], gpu_res.selected_slots[0..gpu_res.chosen_k]);
        for (0..elig_blocks) |b| {
            try testing.expectApproxEqAbs(ref_gpu.sticky_out[b], gpu_res.sticky_out[b], 1e-6);
            try testing.expectApproxEqAbs(ref_gpu.xlayer_out[b], gpu_res.xlayer_out[b], 1e-6);
            try testing.expectApproxEqAbs(cpu_sticky[b], gpu_res.sticky_out[b], 2e-5);
            try testing.expectApproxEqAbs(cpu_xlayer[b], gpu_res.xlayer_out[b], 2e-5);
        }
    }
}

test "P7-G3-ablation-eviction-2x2-cpu-metal-parity" {
    const allocator = testing.allocator;
    const elig_blocks: usize = 48;
    const block_size: usize = 16;
    const n_heads: usize = 12;
    const n_kv_heads: usize = 2;
    const head_dim: usize = 32;
    const kv_stride = n_kv_heads * head_dim;

    var rng = reference.DeterministicRng.init(0x7302_CAFE);
    const k_tokens = try allocator.alloc(f32, elig_blocks * block_size * kv_stride);
    defer allocator.free(k_tokens);
    const q = try allocator.alloc(f32, n_heads * head_dim);
    defer allocator.free(q);
    for (k_tokens) |*v| v.* = rng.nextNormal(0.6);
    for (q) |*v| v.* = rng.nextNormal(0.9);

    // Make blocks 1..10 strongly aligned with q (so they dominate Stage-1 shortlist),
    // then evict 9 of them so original shortlist (L=12) has only 3 residents (sink 0 + blocks 10, 11)
    // while K=6! That cleanly separates R00/R01 (<6 selected) from R10/R11 (backfilled to 6 selected)!
    for (1..11) |blk| {
        const boost: f32 = 3.2 - @as(f32, @floatFromInt(blk)) * 0.12;
        for (0..block_size) |s| {
            const base = (blk * block_size + s) * kv_stride;
            for (0..n_kv_heads) |kh| {
                const q_base = (kh * (n_heads / n_kv_heads)) * head_dim;
                for (0..head_dim) |d| {
                    k_tokens[base + kh * head_dim + d] = boost * q[q_base + d];
                }
            }
        }
    }

    var ext = try p6r.buildCertifiedExtremaI8(allocator, k_tokens, elig_blocks, block_size, 2, n_kv_heads, head_dim);
    defer ext.deinit();

    var block_to_slot: [elig_blocks]u32 = @splat(p6r.INVALID_CKV_SLOT);
    var next_slot: u32 = 0;
    for (0..elig_blocks) |b| {
        // Evict blocks 1..9 (9 high-scoring evicted blocks saturating S_orig!).
        if (b >= 1 and b <= 9) continue;
        block_to_slot[b] = next_slot;
        next_slot += 1;
    }

    var ckv = try p6r.quantizeKeysToCompressedI8(allocator, k_tokens, &block_to_slot, next_slot, block_size, n_kv_heads, head_dim);
    defer ckv.deinit();

    var sticky_init: [elig_blocks]f32 = @splat(0.0);
    var xlayer_init: [elig_blocks]f32 = @splat(0.0);
    for (0..elig_blocks) |b| {
        sticky_init[b] = if (b <= 12) 0.4 else 0.05;
        xlayer_init[b] = if (b <= 12) 0.3 else 0.02;
    }

    var dev = try metal.Device.initDefault();
    defer dev.deinit();
    var kernels = try metal.PhotonKernelLib.init(&dev);
    defer kernels.deinit();

    const base_cfg = p6r.RouterP6Config{
        .block_size = block_size,
        .subblock_count = 2,
        .shortlist_alpha = 2,
        .max_shortlist = 12,
        .k_max = 6,
        .k_min = 6,
        .pin_sink_blocks = 1,
        .sticky_gamma = 0.85,
        .sticky_beta = 0.2,
        .xlayer_alpha = 0.4,
    };

    const ArmCase = struct {
        backfill: bool,
        norm_res: bool,
        sticky_res: bool,
    };
    const cases = [_]ArmCase{
        .{ .backfill = false, .norm_res = false, .sticky_res = false }, // 0: R00
        .{ .backfill = false, .norm_res = true, .sticky_res = false }, // 1: R01
        .{ .backfill = true, .norm_res = false, .sticky_res = false }, // 2: R10
        .{ .backfill = true, .norm_res = true, .sticky_res = false }, // 3: R11
        .{ .backfill = false, .norm_res = true, .sticky_res = true }, // 4: R01 + sticky_resident_only
        .{ .backfill = true, .norm_res = true, .sticky_res = true }, // 5: R11 + sticky_resident_only
    };

    var gpu_results: [cases.len]GpuRouteArmResult = undefined;
    var init_n: usize = 0;
    defer {
        for (0..init_n) |i| gpu_results[i].deinit(allocator);
    }

    for (cases, 0..) |tc, ci| {
        var cfg = base_cfg;
        cfg.shortlist_resident_backfill = tc.backfill;
        cfg.norm_resident_only = tc.norm_res;
        cfg.sticky_resident_only = tc.sticky_res;

        var cpu_sticky: [elig_blocks]f32 = sticky_init;
        var cpu_xlayer: [elig_blocks]f32 = xlayer_init;
        var cpu_sel_b: [32]u32 = @splat(0);
        var cpu_sel_s: [32]u32 = @splat(p6r.INVALID_CKV_SLOT);
        const cpu_res = try p6r.cpuRouteOptionG2BStickyXlayer(
            allocator,
            q,
            &ext,
            &ckv,
            &block_to_slot,
            null,
            &cpu_sticky,
            &cpu_xlayer,
            true,
            elig_blocks,
            n_heads,
            null,
            cfg,
            &cpu_sel_b,
            &cpu_sel_s,
            null,
        );

        gpu_results[ci] = try runGpuP6RouteArm(allocator, &dev, &kernels, q, &ext, &ckv, &block_to_slot, &sticky_init, &xlayer_init, elig_blocks, n_heads, cfg);
        init_n += 1;
        const g = &gpu_results[ci];

        // Exact CPU <-> Metal parity on every arm!
        try testing.expectEqual(cpu_res.chosen_k, g.chosen_k);
        try testing.expectEqual(cpu_res.resident_k, g.resident_k);
        try testing.expectEqualSlices(u32, cpu_sel_b[0..cpu_res.chosen_k], g.selected_blocks[0..g.chosen_k]);
        try testing.expectEqualSlices(u32, cpu_sel_s[0..cpu_res.chosen_k], g.selected_slots[0..g.chosen_k]);
        for (0..elig_blocks) |b| {
            try testing.expectApproxEqAbs(cpu_sticky[b], g.sticky_out[b], 2e-5);
            try testing.expectApproxEqAbs(cpu_xlayer[b], g.xlayer_out[b], 2e-5);
        }

        // Verify strictly ascending unique selected resident blocks (0 duplicates, 0 evicted).
        for (0..g.chosen_k) |i| {
            try testing.expect(g.selected_slots[i] != p6r.INVALID_CKV_SLOT);
            if (i > 0) try testing.expect(g.selected_blocks[i] > g.selected_blocks[i - 1]);
        }
    }

    // Verify Axis A backfill actually expanded shortlist and rescued full K=6 residents vs R00/R01 (<6).
    try testing.expect(gpu_results[0].chosen_k < 6);
    try testing.expect(gpu_results[1].chosen_k < 6);
    try testing.expectEqual(@as(usize, 6), gpu_results[2].chosen_k);
    try testing.expectEqual(@as(usize, 6), gpu_results[3].chosen_k);
    try testing.expect(gpu_results[2].shortlist_count > 12);
    try testing.expectEqual(gpu_results[2].shortlist_count, gpu_results[3].shortlist_count);

    // Primary 2x2 invariant: R01 (sticky_resident_only=false) preserves R00's exact original-distribution sticky update!
    for (0..elig_blocks) |b| {
        try testing.expectApproxEqAbs(gpu_results[0].sticky_out[b], gpu_results[1].sticky_out[b], 1e-6);
        try testing.expectApproxEqAbs(gpu_results[0].xlayer_out[b], gpu_results[1].xlayer_out[b], 1e-6);
    }

    // Separate sticky_resident_only=true invariant: evicted blocks 1..9 decay strictly by gamma (no boost)!
    for (1..10) |b| {
        const expected_decayed_s = base_cfg.sticky_gamma * sticky_init[b];
        const expected_decayed_x = base_cfg.sticky_gamma * xlayer_init[b];
        try testing.expectApproxEqAbs(expected_decayed_s, gpu_results[4].sticky_out[b], 1e-6);
        try testing.expectApproxEqAbs(expected_decayed_x, gpu_results[4].xlayer_out[b], 1e-6);
        try testing.expectApproxEqAbs(expected_decayed_s, gpu_results[5].sticky_out[b], 1e-6);
    }

    // Zero-valid-resident edge case (norm_resident_only=true, 100% evicted):
    // MUST emit chosen_k=0, resident_k=0, zero NaNs, and COMPLETE background cover over [0..elig_blocks)!
    var all_evicted: [elig_blocks]u32 = @splat(p6r.INVALID_CKV_SLOT);
    var zero_cfg = base_cfg;
    zero_cfg.shortlist_resident_backfill = true;
    zero_cfg.norm_resident_only = true;
    zero_cfg.sticky_resident_only = false;

    var z_gpu = try runGpuP6RouteArm(allocator, &dev, &kernels, q, &ext, &ckv, &all_evicted, &sticky_init, &xlayer_init, elig_blocks, n_heads, zero_cfg);
    defer z_gpu.deinit(allocator);
    try testing.expectEqual(@as(usize, 0), z_gpu.chosen_k);
    try testing.expectEqual(@as(usize, 0), z_gpu.resident_k);
    try testing.expect(z_gpu.bg_count > 0);
    // Verify exact total token weight covered by background equals elig_blocks * block_size!
    var covered_blocks: usize = 0;
    for (0..z_gpu.bg_count) |i| {
        try testing.expect(std.math.isFinite(z_gpu.bg_log_w[i]));
        const nid = z_gpu.bg_ids[i];
        if (nid >= elig_blocks) {
            covered_blocks += 16; // L1 node covers 16 L0 blocks
        } else {
            covered_blocks += 1; // L0 leaf covers 1 block
        }
    }
    try testing.expectEqual(elig_blocks, covered_blocks);
    for (0..elig_blocks) |b| {
        try testing.expect(std.math.isFinite(z_gpu.sticky_out[b]));
        try testing.expect(std.math.isFinite(z_gpu.xlayer_out[b]));
    }
}

test "P7-G3-retention-policies-equal-bytes-and-all-layer-salience" {
    const allocator = testing.allocator;

    // 1. Unit verification: equal tracked bytes across all 4 policies, pinned sink + recent intact,
    //    all-layer normalized salience + peak importance + monotonic generation guard.
    const total_slots: usize = 12;
    const pin_slots: usize = 1;
    const all_policies = [_]cache_p6.RetentionPolicy{
        .recency_ring,
        .stratified_coverage,
        .causal_salience_hybrid,
        .normalized_all_layer_salience,
    };

    var ref_bytes: u64 = 0;
    for (all_policies, 0..) |pol, pi| {
        const budget = cache_p6.CacheBudget.autoPartition(pol, total_slots, pin_slots, 4, cache_p6.QWEN38_27B_INT8_BYTES_PER_BLOCK);
        const bytes = try budget.totalTrackedBytes();
        if (pi == 0) {
            ref_bytes = bytes;
        } else {
            try testing.expectEqual(ref_bytes, bytes);
        }
        var c = try cache_p6.BoundedHistoricalCache.init(allocator, .{ .policy = pol, .budget = budget });
        defer c.deinit();
        try testing.expectEqual(@as(u64, total_slots * 56), c.directoryBytes());

        for (0..40) |blk| {
            _ = try c.ingestBlock(blk, @intCast(blk + 1));
        }
        // Pinned sink block 0 MUST stay resident in slot 0 across every policy!
        const lk0 = c.lookup(0);
        try testing.expect(lk0.hit);
        try testing.expectEqual(@as(?u32, 0), lk0.slot);
        // Most recent block MUST be resident across every policy!
        try testing.expect(c.lookup(39).hit);
    }

    // 2. Verify all-layer normalized salience vs single-layer salience + monotonic generation guard.
    const bud = cache_p6.CacheBudget.autoPartition(.normalized_all_layer_salience, 12, 1, 4, cache_p6.QWEN38_27B_INT8_BYTES_PER_BLOCK);
    var c_all = try cache_p6.BoundedHistoricalCache.init(allocator, .{ .policy = .normalized_all_layer_salience, .budget = bud });
    defer c_all.deinit();

    for (0..12) |blk| {
        _ = try c_all.ingestBlock(blk, @intCast(blk + 1));
    }

    // Block 2 selected by 15 earlier layers (0..14), block 3 selected ONLY by last layer (15).
    const early_sel = [_]u32{ 0, 2 };
    const last_sel = [_]u32{ 0, 3 };
    var layer_slices: [16][]const u32 = undefined;
    for (0..15) |ord| layer_slices[ord] = &early_sel;
    layer_slices[15] = &last_sel;

    const updated = try c_all.recordAllLayerNormalizedSalience(13, 12, &layer_slices);
    try testing.expectEqual(@as(usize, 3), updated);
    const s2 = c_all.lookup(2).slot.?;
    const s3 = c_all.lookup(3).slot.?;
    try testing.expect(c_all.effectiveSalience(s2, 13) > c_all.effectiveSalience(s3, 13));
    try testing.expect(c_all.slots[s2].peak_salience_f16 > c_all.slots[s3].peak_salience_f16);

    // Feed 25 more cold blocks (with zero salience): block 2 (high all-layer salience + peak) MUST survive!
    for (12..37) |blk| {
        _ = try c_all.ingestBlock(blk, @intCast(blk + 20));
    }
    try testing.expect(c_all.lookup(0).hit);
    try testing.expect(c_all.lookup(2).hit);

    // Verify monotonic slot generation rejection in commitPending!
    const lk2 = c_all.lookup(2);
    const stale_gen_pw = cache_p6.PendingWrite{
        .blk_id = 99,
        .slot = lk2.slot.?,
        .epoch = c_all.epoch,
        .role = .recent,
        .expected_generation = lk2.generation - 1, // Stale generation!
    };
    const rej_before = c_all.stale_commit_rejections;
    try testing.expect(!(try c_all.commitPending(stale_gen_pw)));
    try testing.expectEqual(rej_before + 1, c_all.stale_commit_rejections);
    try testing.expect(c_all.lookup(2).hit);

    // 3. End-to-end MetalSession equal-byte verification across all 4 P6RetentionPolicy variants!
    var dev = try metal.Device.initDefault();
    defer dev.deinit();
    const leak_before = dev.accounting.live_buffer_count;

    {
        var kernels = try metal.PhotonKernelLib.init(&dev);
        defer kernels.deinit();

        const mask_l0: u64 = photon.PhotonConfig.periodicGdnMask(4, 2); // 2 GDN + 2 full-attention layers
        const model_cfg = try photon.PhotonConfig.initLevels(&.{ 4, 4 }, &.{ 2, 1 }, .{
            .vocab_size = 64,
            .d_0_enc = 8,
            .d_model = 32,
            .d_ff = 64,
            .n_heads = 4,
            .n_kv_heads = 2,
            .head_dim = 8,
            .enc_layers = &.{ 1, 1 },
            .dec_layers = &.{ 4, 1 },
            .local_swa_window = 32,
            .sparse_recall_top_k = 4,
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

        var host_w = try photon.PhotonWeights.allocZeroed(allocator, model_cfg);
        defer host_w.deinit();
        host_w.is_synthetic_fixture = true;
        var rng = reference.DeterministicRng.init(0x7303_5151);
        for (try host_w.dec_embed.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.15);
        for (try host_w.enc_embed.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.15);
        for (try host_w.lm_head.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.15);
        for (host_w.levels) |*lvl| {
            for ([_]*photon.TransformerStackWeights{ &lvl.encoder, &lvl.decoder }) |st| {
                @memset(try st.final_norm.asSliceMut(f32), 1.0);
                for (st.layers) |*ly| {
                    @memset(try ly.attn_norm.asSliceMut(f32), 1.0);
                    @memset(try ly.ffn_norm.asSliceMut(f32), 1.0);
                    for (try ly.w_gate.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.1);
                    for (try ly.w_up.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.1);
                    for (try ly.w_down.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.1);
                    if (ly.layer_kind == .full_attention) {
                        for (try ly.w_q.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.12);
                        for (try ly.w_k.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.12);
                        for (try ly.w_v.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.12);
                        for (try ly.w_o.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.12);
                    } else if (ly.gdn) |*gw| {
                        for (try gw.in_proj_qkv.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.1);
                        for (try gw.in_proj_z.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.1);
                        for (try gw.in_proj_a.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.1);
                        for (try gw.in_proj_b.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.1);
                        for (try gw.conv1d_weight.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.1);
                        for (try gw.out_proj.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.1);
                        @memset(try gw.norm_weight.asSliceMut(f32), 1.0);
                    }
                }
            }
        }

        var gpu_w = try metal.MetalPhotonWeights.uploadFromPhotonWeights(allocator, &dev, &host_w, .{ .storage_mode = .shared });
        defer gpu_w.deinit();

        const g3_policies = [_]generation.session.P6RetentionPolicy{
            .causal_salience_hybrid,
            .recency_only,
            .age_stratified,
            .normalized_all_layer_salience,
        };
        var prompt: [160]u32 = undefined;
        for (0..prompt.len) |i| prompt[i] = @intCast((i * 11 + 5) % 64);

        var ref_tracked: u64 = 0;
        var ref_recall_sub: u64 = 0;
        var ref_dir_bytes: u64 = 0;
        for (g3_policies, 0..) |pol, pi| {
            var sess = try metal.MetalSession.initWithCompressedKvByteCap(allocator, &dev, &kernels, &gpu_w, .{
                .mode = .hier_gen,
                .max_context_tokens = 256,
                .one_softmax_bg_mode = .hier_adaptive,
                .sparse_router_mode = .p6_g2b_ckv_i8,
                .recall_repr_mode = .compressed_kv_int8,
                .phase5_prefill_mode = .causal_group_frontier,
                .prefill_group_q = 16,
                .p5_pin_sink_blocks = 1,
                .p6_router_subblock_count = 2,
                .p6_router_shortlist_alpha = 2,
                .p6_router_sticky_beta = 0.1,
                .p6_router_xlayer_alpha = 0.2,
                .p6_retention_policy = pol,
            }, 256 * 1024);
            defer sess.deinit();

            const mb = sess.memoryReport();
            if (pi == 0) {
                ref_tracked = mb.device_tracked_allocated_bytes;
                ref_recall_sub = mb.recall_subsystem_total_allocated_bytes;
                ref_dir_bytes = mb.p6_cache_directory_bytes;
            } else {
                try testing.expectEqual(ref_tracked, mb.device_tracked_allocated_bytes);
                try testing.expectEqual(ref_recall_sub, mb.recall_subsystem_total_allocated_bytes);
                try testing.expectEqual(ref_dir_bytes, mb.p6_cache_directory_bytes);
            }
            try testing.expect(mb.p6_cache_directory_bytes > 0);

            try sess.prefill(&prompt);
            _ = try sess.stepForcedToken(7);
            const logits = try sess.nextLogits();
            for (logits) |lv| try testing.expect(std.math.isFinite(lv));

            if (pol == .normalized_all_layer_salience) {
                const dir = sess.p6CacheDirectory().?;
                try testing.expectEqual(cache_p6.RetentionPolicy.normalized_all_layer_salience, dir.config.policy);
                try testing.expect(dir.total_lookups > 0);
                // Verify runtime monotonic generation guard via stageP6PendingWrite / commitP6PendingWrite!
                if (dir.slots.len > 1) {
                    var stale_pw = sess.stageP6PendingWrite(999, 1, .recent).?;
                    try testing.expect(stale_pw.expected_generation != null);
                    stale_pw.expected_generation = stale_pw.expected_generation.? +% 1;
                    const rej0 = dir.stale_commit_rejections;
                    try testing.expect(!(try sess.commitP6PendingWrite(stale_pw)));
                    try testing.expectEqual(rej0 + 1, dir.stale_commit_rejections);
                }
            }
        }

        // Multi-tile Q_tile=64 (`prefill_group_q = 64, p6_prefill_route_q = 16`) + eviction + decode +
        // non-aligned appendTokens regression for `normalized_all_layer_salience` (must never throw NonCausalStep).
        {
            var long_prompt: [640]u32 = undefined;
            for (0..long_prompt.len) |i| long_prompt[i] = @intCast((i * 13 + 3) % 64);
            var sess_q64 = try metal.MetalSession.initWithCompressedKvByteCap(allocator, &dev, &kernels, &gpu_w, .{
                .mode = .hier_gen,
                .max_context_tokens = 1024,
                .one_softmax_bg_mode = .hier_adaptive,
                .sparse_router_mode = .p6_g2b_ckv_i8,
                .recall_repr_mode = .compressed_kv_int8,
                .phase5_prefill_mode = .causal_group_frontier,
                .local_swa_window_override = 64,
                .prefill_group_q = 64,
                .p6_prefill_route_q = 16,
                .p5_pin_sink_blocks = 1,
                .p6_router_subblock_count = 2,
                .p6_router_shortlist_alpha = 2,
                .p6_router_sticky_beta = 0.1,
                .p6_router_xlayer_alpha = 0.2,
                .p6_shortlist_resident_backfill = true,
                .p6_norm_resident_only = true,
                .p6_retention_policy = .normalized_all_layer_salience,
            }, 68 * 1024);
            defer sess_q64.deinit();

            try sess_q64.prefill(&long_prompt);
            try sess_q64.appendTokens(long_prompt[0..1]);
            try sess_q64.appendTokens(long_prompt[1..16]);
            try sess_q64.appendTokens(long_prompt[16..33]);
            _ = try sess_q64.stepForcedToken(9);
            _ = try sess_q64.stepForcedToken(11);
            const logits_q64 = try sess_q64.nextLogits();
            for (logits_q64) |lv| try testing.expect(std.math.isFinite(lv));

            const dir_q64 = sess_q64.p6CacheDirectory().?;
            try testing.expect(dir_q64.slots.len > 0 and dir_q64.slots.len < 40);
            try testing.expect(dir_q64.total_lookups > 0);
            try testing.expect(sess_q64.gpu_stats.compressed_kv_evictions > 0);
        }
    }

    try testing.expectEqual(leak_before, dev.accounting.live_buffer_count);
}
