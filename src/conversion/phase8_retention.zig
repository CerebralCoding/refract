const std = @import("std");
const metal = @import("../metal/mod.zig");
const retention = @import("../metal/photon_retention_p8.zig");
const directory = @import("../metal/photon_cache_p6.zig");
const model = @import("../model/mod.zig");
const evidence = @import("phase8_evidence.zig");
const now = @import("../metal/profiler.zig").hostTimeNs;
const Protection = retention.Protection;
pub const Policy = retention.Policy;
const B = retention.block_size;

pub const Config = struct {
    policy: Policy = .baseline,
    intervention: retention.Intervention = .none,
    percent: u8 = 0,
    cache_mib: u32 = 1024,
    required: ?evidence.Span = null,
    padding: usize = 64,

    pub fn validate(self: Config, n: usize) !void {
        if (self.cache_mib == 0 or self.cache_mib > 8192 or self.padding > 262144) return error.InvalidConfig;
        if (self.intervention != .none) {
            if (self.policy != .baseline) return error.InvalidConfig;
            if (n != 0 and self.required == null) return error.InvalidRequired;
        }
        switch (self.policy) {
            .baseline, .matched => if (self.percent != 0) return error.InvalidConfig,
            .rarity, .all => if (self.percent != 5 and self.percent != 10) return error.InvalidConfig,
        }
        if (self.required) |req| {
            if (req.start >= req.end or req.end > n or (req.end - 1) / B - req.start / B >= 64) return error.InvalidRequired;
            if (self.intervention != .none and (req.start < B or req.end > queryBoundary(n) -| 512)) return error.InvalidRequired;
        }
    }
};

fn queryBoundary(n: usize) usize {
    return std.mem.alignBackward(usize, n -| 256, 256);
}

const Step = struct {
    logits_wyhash: u64,
    top1: u32,
    directory_wyhash: u64,
    route_wyhash: ?u64,
};

const Divergence = struct {
    prefill_directory_position: ?usize = null,
    prefill_map_position: ?usize = null,
    route: ?usize = null,
    directory: ?usize = null,
    logits: ?usize = null,
    top1: ?usize = null,
    nll: ?usize = null,
};

const Point = struct {
    physical: u64,
    driver: u64,
    tracked: u64,
    live: usize,

    fn sample(device: *metal.Device) Point {
        const gpu = metal.memory_telemetry.MetalMemorySample.capture(device, true);
        return .{
            .physical = metal.memory_telemetry.OsMemorySample.capture().proc_phys_footprint_bytes,
            .driver = gpu.driver_current_allocated_bytes,
            .tracked = gpu.tracked_allocated_bytes,
            .live = gpu.live_buffer_count,
        };
    }
};

pub const Result = struct {
    config: Config,
    prompt_len: usize,
    target_count: usize,
    session_capacity: usize,
    reservation: usize = 512,
    layer_count: usize,
    cold_ns: u64,
    index_init_ns: u64,
    prefill_ns: u64,
    release_ns: u64,
    decode_ns: u64,
    mean_nll: f64,
    first_target_nll: f64,
    nll: []const f64,
    first_logits_sha256: [64]u8,
    trajectory: []const Step,
    boundaries: []const retention.Boundary,
    visibility: ?retention.Visibility,
    first_change_vs_first_cell: ?Divergence = null,
    first_wrong_target: ?usize,
    correct: usize,
    slots: usize,
    evictions: u64,
    metadata_bytes: u64,
    staging_bytes: u64,
    payload_bytes: u64,
    cache_bytes: u64,
    retention: retention.Stats,
    selected: u64,
    selected_resident: u64,
    forwarded: u64,
    background_nodes: u64,
    coverage: ?Coverage,
    before: Point,
    init: Point,
    post_prefill: Point,
    post_release: Point,
    post_decode: Point,
    lifetime_peak_bytes: ?u64,

    pub fn compare(self: *Result, ref: *const Result) void {
        var first: Divergence = .{};
        for (self.boundaries, ref.boundaries) |x, y| {
            if (first.prefill_directory_position == null and (x.position != y.position or x.directory_wyhash != y.directory_wyhash)) first.prefill_directory_position = x.position;
            if (first.prefill_map_position == null and (x.position != y.position or x.active_map_wyhash != y.active_map_wyhash)) first.prefill_map_position = x.position;
        }
        for (self.trajectory, ref.trajectory, 0..) |x, y, i| {
            if (first.route == null and x.route_wyhash != y.route_wyhash) first.route = i;
            if (first.directory == null and x.directory_wyhash != y.directory_wyhash) first.directory = i;
            if (first.logits == null and x.logits_wyhash != y.logits_wyhash) first.logits = i;
            if (first.top1 == null and x.top1 != y.top1) first.top1 = i;
            if (first.nll == null and self.nll[i] != ref.nll[i]) first.nll = i;
        }
        self.first_change_vs_first_cell = first;
    }
};

const Coverage = struct {
    required_blocks: usize,
    final_tile_start: usize = 0,
    resident_before_final_tile: usize = 0,
    samples: [16]?struct { step: usize, nll: f64, route_wyhash: u64 } = @splat(null),
    sample_count: usize = 0,
    first_all_ns: ?u64 = null,
    resident_at_prefill_end: usize = 0,
    physical_at_prefill_end: usize = 0,
    selected_at_prefill_end: usize = 0,
    consumed_at_prefill_end: usize = 0,
    min_consumed: usize = 0,
    union_consumed: usize = 0,
    first_all_consumed: ?usize = null,

    fn observe(self: *Coverage, session: *const metal.MetalSession, required: evidence.Span, step: usize, seen: *u64, nll: f64, elapsed: u64) !u64 {
        const scratch = &session.p6_router_scratch.?;
        const map = try scratch.block_to_ckv_slot.asSliceConst(u32);
        const meta = try scratch.router_meta.asSliceConst(u32);
        const ids = try scratch.layer_selected_blocks.?.asSliceConst(u32);
        const layers = session.numFullAttnLayers();
        var digest = std.hash.Wyhash.init(0);
        digest.update(std.mem.sliceAsBytes(meta[16..64]));
        for (0..layers) |layer| {
            if (meta[48 + layer] != session.history_tokens.items.len or meta[16 + layer] > 32 or
                meta[16 + layer] > scratch.max_k) return error.MissingLayerTrace;
            digest.update(std.mem.sliceAsBytes(ids[layer * scratch.max_k ..][0..meta[16 + layer]]));
        }
        const route_hash = digest.final();
        if (self.sample_count < self.samples.len and (step < 8 or step & (step + 1) == 0)) {
            self.samples[self.sample_count] = .{ .step = step, .nll = nll, .route_wyhash = route_hash };
            self.sample_count += 1;
        }
        var active: usize = 0;
        for (0..self.required_blocks) |i| {
            const block = required.start / B + i;
            if (step == 0 and session.p8_resident[block]) self.resident_before_final_tile += 1;
            var selected = false;
            const visible = session.p8_visibility.?.active(map, block);
            if (step == 0 and session.p6_cache_dir.?.lookup(block).hit) self.physical_at_prefill_end += 1;
            if (step == 0 and visible) self.resident_at_prefill_end += 1;
            if (session.p8_visibility.?.intervention == .removed and visible) return error.FailedRemoval;
            for (0..layers) |layer| {
                const route = ids[layer * scratch.max_k ..][0..meta[16 + layer]];
                if (std.mem.indexOfScalar(u32, route, @intCast(block))) |index| {
                    selected = true;
                    if ((meta[32 + layer] >> @intCast(index)) & 1 != 0) {
                        active += 1;
                        seen.* |= @as(u64, 1) << @intCast(i);
                        break;
                    }
                }
            }
            if (step == 0 and selected) self.selected_at_prefill_end += 1;
        }
        if (step == 0) {
            self.final_tile_start = session.p8_tile_start;
            self.consumed_at_prefill_end = active;
            self.min_consumed = active;
        }
        if (active == self.required_blocks and self.first_all_consumed == null) {
            self.first_all_consumed = step;
            self.first_all_ns = elapsed;
        }
        self.min_consumed = @min(self.min_consumed, active);
        self.union_consumed = @popCount(seen.*);
        if (session.p8_visibility.?.intervention == .removed and active != 0) return error.FailedRemoval;
        return route_hash;
    }
};

fn load(allocator: std.mem.Allocator, io: std.Io, device: *metal.Device, path: []const u8) !metal.MetalPhotonWeights {
    var file = try std.Io.Dir.cwd().openFile(io, path, .{ .mode = .read_only });
    defer file.close(io);
    const stat = try file.stat(io);
    const raw_map = try std.posix.mmap(null, @intCast(stat.size), .{ .READ = true }, .{ .TYPE = .SHARED }, file.handle, 0);
    defer std.posix.munmap(raw_map);
    var reader = try model.CheckpointReader.openBorrowed(allocator, raw_map);
    defer reader.deinit();
    return metal.MetalPhotonWeights.uploadFromCheckpointReader(allocator, device, &reader, .{ .storage_mode = .shared });
}

pub fn run(allocator: std.mem.Allocator, io: std.Io, path: []const u8, prompt: []const u32, targets: []const u32, tokenizer: anytype, config: Config) !Result {
    if (prompt.len == 0 or targets.len == 0 or prompt.len > 262144 or targets.len > 512) return error.InvalidLength;
    try config.validate(prompt.len);
    const cap = prompt.len + 512 + config.padding;
    if (cap > 262144) return error.ContextLengthExceeded;

    const pool = metal.c_abi.refract_metal_autorelease_pool_push();
    defer metal.c_abi.refract_metal_autorelease_pool_pop(pool);
    var device = try metal.Device.initDefault();
    defer device.deinit();
    const before = Point.sample(&device);
    const t0 = now();
    var kernels = try metal.PhotonKernelLib.init(&device);
    defer kernels.deinit();
    var weights = try load(allocator, io, &device, path);
    defer weights.deinit();
    const cfg = &weights.config;
    if (cfg.chunk_sizes[0] != 4 or weights.checkpoint_max_seq_len != 262144) return error.InvalidConfig;
    for (prompt) |id| if (id >= cfg.vocab_size) return error.InvalidToken;
    for (targets) |id| if (id >= cfg.vocab_size) return error.InvalidToken;
    const max_slots = cap / B + 2;
    const index_start = now();
    var protection: ?Protection = if (config.policy == .baseline) null else try Protection.init(
        allocator,
        config.policy,
        config.percent,
        prompt.len / B,
        max_slots,
        cfg.vocab_size,
        cfg.d0Dec(),
        tokenizer,
    );
    defer if (protection) |*p| p.deinit();
    const row_width = cfg.d0Dec() + cfg.n_kv_heads * cfg.head_dim;
    var staging: ?metal.Buffer = if (protection == null) null else try device.allocShared((256 / B + 1) * row_width * @sizeOf(f32));
    defer if (staging) |*buf| buf.deinit();
    const metadata_bytes = if (protection) |*p| p.bytes() else 0;
    const staging_bytes = if (staging) |*buf| buf.allocated_bytes else 0;
    const index_init_ns = now() -| index_start;
    const budget = @as(u64, config.cache_mib) * 1024 * 1024;
    // Include a conservative directory allowance before selecting the payload cap.
    const extra = metadata_bytes + staging_bytes + max_slots * (directory.DIRECTORY_BYTES_PER_SLOT + 64) + 16384;
    if (protection != null and extra >= budget) return error.InvalidBudgetPartition;
    var sess = try metal.MetalSession.initWithKvPrecisionAndCapBytes(allocator, &device, &kernels, null, &weights, .{
        .mode = .rec_gen,
        .max_context_tokens = cap,
        .sampling = .{ .mode = .greedy },
        .local_swa_window_override = 512,
        .sparse_recall_top_k_override = 32,
        .sparse_router_mode = .p6_g2b_ckv_i8,
        .router_seed = 2026_0301,
        .router_refresh_interval = 1,
        .router_inv_temp = 1,
        .router_min_layer_frac = 0.5,
        .use_fused_hint8_decode = true,
        .one_softmax_bg_mode = .hier_adaptive,
        .bg_adaptive_top_m = 64,
        .recall_repr_mode = .compressed_kv_int8,
        .recall_kv_cache_cap_mib = config.cache_mib,
        .compressed_kv_miss_policy = .demote_to_bg_summary,
        .phase5_prefill_mode = .causal_group_frontier,
        .prefill_group_q = 256,
        .p5_pin_sink_blocks = 1,
        .p5_cache_policy = .causal_salience_hybrid,
        .p6_router_subblock_count = 2,
        .p6_router_shortlist_alpha = 4,
        .p6_router_sticky_gamma = 0.85,
        .p6_router_sticky_beta = 0.25,
        .p6_router_xlayer_alpha = 0.5,
        .p6_prefill_route_q = 16,
        .p6_shortlist_resident_backfill = true,
        .p6_norm_resident_only = true,
        .p6_sticky_resident_only = false,
        .p6_retention_policy = .normalized_all_layer_salience,
        .p7_sdpa_opt_stage = 3,
        .p7_fast_prefill = true,
        .p6_bg_expand_budget = 120,
        .p6_decode_router_refresh = 1,
        .ignore_eos = true,
    }, .f32, if (protection == null) null else budget - extra);
    defer sess.deinit();
    if (sess.cum_strides[cfg.num_levels] != B or sess.p6_cache_dir == null or sess.effective_prefill_group_q != 256) return error.UnsupportedMode;
    const dir = &sess.p6_cache_dir.?;
    var boundaries: std.ArrayList(retention.Boundary) = .empty;
    errdefer boundaries.deinit(allocator);
    sess.p8_boundaries = &boundaries;
    var visibility: ?retention.Visibility = null;
    if (protection) |*p| {
        if (p.policy != .matched) {
            dir.p8 = p;
            sess.p8_staging = &staging.?;
        }
    }
    var coverage: ?Coverage = if (config.required) |req| .{ .required_blocks = (req.end - 1) / B + 1 - req.start / B } else null;
    const resident = try allocator.alloc(bool, if (coverage == null) 0 else max_slots);
    defer allocator.free(resident);
    if (coverage != null) {
        if (config.intervention != .none and dir.slots.len < cap / B) return error.InvalidBudgetPartition;
        visibility = .{
            .intervention = config.intervention,
            .boundary = queryBoundary(prompt.len),
            .first = config.required.?.start / B,
            .end = (config.required.?.end - 1) / B + 1,
        };
        sess.p8_visibility = &visibility.?;
        sess.p8_resident = resident;
        const scratch = &sess.p6_router_scratch.?;
        if (sess.numFullAttnLayers() > 16 or scratch.layer_selected_blocks == null or scratch.hasDecodeRouteCache()) return error.UnsupportedMode;
        // [16,32) is the P7 selection count. The SDPA probe adds consumed masks
        // and logical endpoints for the last query in each active layer.
        const probe_buffer = try device.allocShared(64 * @sizeOf(u32));
        scratch.router_meta.deinit();
        scratch.router_meta = probe_buffer;
        kernels.p8_probe = true;
    }
    const cold_ns = (now() -| t0) -| index_init_ns;
    const initialized = Point.sample(&device);
    const prefill_start = now();
    try sess.prefill(prompt);
    const prefill_ns = now() -| prefill_start;
    if (visibility) |probe| if (!probe.applied) return error.MissingIntervention;
    if (protection) |*p| {
        if (p.policy != .matched and p.stats.observed != prompt.len / B) return error.MissingSummaries;
    }
    const post_prefill = Point.sample(&device);
    const release_start = now();
    _ = sess.releaseLowerEncodersAndWeights(&weights);
    const release_ns = now() -| release_start;
    const post_release = Point.sample(&device);

    var decode_ns: u64 = 0;
    var first_target_nll: f64 = 0;
    var loss: f64 = 0;
    var correct: usize = 0;
    var first_wrong_target: ?usize = null;
    var seen: u64 = 0;
    const nlls = try allocator.alloc(f64, targets.len);
    errdefer allocator.free(nlls);
    const trajectory = try allocator.alloc(Step, targets.len);
    errdefer allocator.free(trajectory);
    var first_logits_sha256: [64]u8 = undefined;
    for (targets, 0..) |target, step| {
        const logits = try sess.nextLogits();
        if (target >= logits.len) return error.InvalidToken;
        var best: usize = 0;
        for (logits, 0..) |logit, id| {
            if (!std.math.isFinite(logit)) return error.NonFiniteLogits;
            if (logit > logits[best]) best = id;
        }
        if (best == target) correct += 1;
        if (best != target and first_wrong_target == null) first_wrong_target = step;
        const hi: f64 = logits[best];
        var sum: f64 = 0;
        for (logits) |logit| sum += @exp(@as(f64, logit) - hi);
        const nll = @log(sum) + hi - logits[target];
        if (step == 0) {
            first_target_nll = nll;
            first_logits_sha256 = @import("phase3_eval.zig").hashBytesHex(std.mem.sliceAsBytes(logits));
        }
        nlls[step] = nll;
        loss += nll;
        trajectory[step] = .{
            .logits_wyhash = std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(logits)),
            .top1 = @intCast(best),
            .directory_wyhash = retention.directoryDigest(dir),
            .route_wyhash = if (coverage) |*cov| try cov.observe(&sess, config.required.?, step, &seen, nll, index_init_ns + prefill_ns + decode_ns + (if (step == 0) @as(u64, 0) else release_ns)) else null,
        };
        if (step + 1 == targets.len) break;
        const t = now();
        _ = try sess.stepForcedToken(target);
        decode_ns += now() -| t;
    }
    if (sess.history_tokens.items.len != prompt.len + targets.len - 1) return error.InvalidCursor;
    const report = sess.memoryReport();
    const cache_bytes = report.compressed_kv_subsystem_allocated_bytes + report.p5_cache_directory_bytes +
        report.p6_cache_directory_bytes + staging_bytes + metadata_bytes + resident.len + dir.blk_to_slot.capacity() * (@sizeOf(usize) + @sizeOf(u32) + 1);
    if (protection != null and cache_bytes > budget) return error.InvalidBudgetPartition;
    return .{
        .config = config,
        .prompt_len = prompt.len,
        .target_count = targets.len,
        .session_capacity = sess.config.max_context_tokens,
        .layer_count = sess.numFullAttnLayers(),
        .cold_ns = cold_ns,
        .index_init_ns = index_init_ns,
        .prefill_ns = prefill_ns + index_init_ns,
        .release_ns = release_ns,
        .decode_ns = decode_ns,
        .mean_nll = loss / @as(f64, @floatFromInt(targets.len)),
        .first_target_nll = first_target_nll,
        .nll = nlls,
        .trajectory = trajectory,
        .boundaries = try boundaries.toOwnedSlice(allocator),
        .visibility = visibility,
        .first_logits_sha256 = first_logits_sha256,
        .first_wrong_target = first_wrong_target,
        .correct = correct,
        .slots = dir.slots.len,
        .evictions = dir.eviction_count,
        .metadata_bytes = metadata_bytes,
        .staging_bytes = staging_bytes,
        .payload_bytes = report.compressed_kv_allocated_bytes,
        .cache_bytes = cache_bytes,
        .retention = if (protection) |*p| p.stats else .{},
        .selected = sess.gpu_stats.p6_selected_total,
        .selected_resident = sess.gpu_stats.p6_selected_resident,
        .forwarded = sess.gpu_stats.p6_delivered_exact_blocks,
        .background_nodes = sess.gpu_stats.p6_delivered_bg_nodes,
        .coverage = coverage,
        .before = before,
        .init = initialized,
        .post_prefill = post_prefill,
        .post_release = post_release,
        .post_decode = Point.sample(&device),
        .lifetime_peak_bytes = metal.memory_telemetry.OsMemorySample.capture().proc_os_lifetime_peak_bytes,
    };
}

const Fixture = struct {
    pub fn isSpecialId(_: Fixture, id: u32) bool {
        return id == 0;
    }
};

test "P8-B1 invalid requests never initialize a device" {
    const t = std.testing;
    try t.expectError(error.InvalidConfig, run(t.allocator, t.io, "", &.{1}, &.{2}, Fixture{}, .{ .policy = .rarity }));
    try t.expectError(error.InvalidRequired, (Config{ .required = .{ .start = 10, .end = 12 } }).validate(11));
    try t.expectError(error.InvalidConfig, (Config{ .policy = .matched, .percent = 10 }).validate(2048));
    try t.expectError(error.InvalidRequired, (Config{ .intervention = .removed }).validate(2049));
    try t.expectError(error.InvalidRequired, (Config{ .intervention = .removed, .required = .{ .start = 1280, .end = 1281 } }).validate(2049));
    try t.expectError(error.InvalidConfig, (Config{ .intervention = .reinstated, .policy = .matched }).validate(0));
    try t.expectEqual(1792, queryBoundary(2049));
    try (Config{ .intervention = .removed, .required = .{ .start = 651, .end = 670 } }).validate(2049);
}

test "P8-B1 removal masks only requested slots across map rebuilds and reinstates the original routing" {
    const t = std.testing;
    const policy = directory.RetentionPolicy.normalized_all_layer_salience;
    var cache = try directory.BoundedHistoricalCache.init(t.allocator, .{
        .policy = policy,
        .budget = directory.CacheBudget.autoPartition(policy, 128, 1, 32, 500),
    });
    defer cache.deinit();
    var base: [128]u32 = @splat(std.math.maxInt(u32));
    for (0..112) |b| base[b] = (try cache.ingestBlock(b, b)).slot.?;
    const hash = retention.directoryDigest(&cache);
    for ([_]retention.Intervention{ .none, .removed, .reinstated }) |arm| {
        var probe = retention.Visibility{ .intervention = arm, .boundary = 1792, .first = 40, .end = 42 };
        var map = base;
        if (arm != .none) {
            try t.expectError(error.InvalidConfig, probe.apply(&cache, &map, 41));
            try t.expectEqualSlices(u32, &base, &map);
        }
        try probe.apply(&cache, &map, 80);
        try t.expectError(error.InvalidConfig, probe.apply(&cache, &map, 80));
        if (arm != .none) try t.expect(probe.hidden_wyhash.? != probe.before_wyhash);
        try t.expectEqual(hash, retention.directoryDigest(&cache));
        for (0..128) |b| {
            if (arm == .removed and b >= 40 and b < 42) {
                try t.expect(!probe.active(&map, b) and cache.lookup(b).hit);
            } else try t.expectEqual(base[b], map[b]);
        }
        var rebuilt = base;
        probe.maintain(&rebuilt);
        try t.expectEqualSlices(u32, &map, &rebuilt);
    }
}

test "P8-B1 first divergence records step zero and independent trajectory channels" {
    const t = std.testing;
    const step: Step = .{ .logits_wyhash = 16, .top1 = 1, .directory_wyhash = 54, .route_wyhash = 23 };
    const reference = [_]Step{ step, step };
    var changed = reference;
    var baseline: Result = undefined;
    baseline.nll = &.{ 1, 2 };
    baseline.trajectory = &reference;
    baseline.boundaries = &.{};
    var trial: Result = undefined;
    trial.boundaries = &.{};
    trial.nll = baseline.nll;
    trial.trajectory = &changed;
    trial.compare(&baseline);
    try t.expectEqualDeep(Divergence{}, trial.first_change_vs_first_cell.?);
    trial.nll = &.{ 1, 3 };
    changed[0].route_wyhash = 42;
    changed[1].logits_wyhash += 1;
    trial.compare(&baseline);
    try t.expectEqualDeep(Divergence{ .route = 0, .logits = 1, .nll = 1 }, trial.first_change_vs_first_cell.?);
}

test "P8-B1 causality, special IDs, snapshot rollback and rejected identities" {
    const t = std.testing;
    var protection = try Protection.init(t.allocator, .all, 10, 64, 40, 100, 2, Fixture{});
    defer protection.deinit();
    const policy = directory.RetentionPolicy.normalized_all_layer_salience;
    var cache = try directory.BoundedHistoricalCache.init(t.allocator, .{
        .policy = policy,
        .budget = directory.CacheBudget.autoPartition(policy, 40, 1, 32, 500),
    });
    defer cache.deinit();
    cache.p8 = &protection;
    var block: [B]u32 = @splat(1);
    block[0] = 0;
    for (0..40) |i| {
        try protection.observe(i, &block, &.{ 1, 0 }, &.{1});
        _ = try cache.ingestBlock(i, i);
    }
    try t.expectEqual(@as(u16, 40), protection.df[1]);
    try t.expectEqual(std.math.maxInt(u16), protection.df[0]);
    try t.expectEqual(40, protection.stats.unique_terms);
    try t.expectError(error.ShapeMismatch, protection.observe(41, &block, &.{ 1, 0 }, &.{1}));
    try t.expectError(error.NonFiniteValue, protection.observe(40, &block, &.{ 1, 0 }, &.{std.math.nan(f32)}));
    var snap = try cache.captureSnapshot(t.allocator);
    defer snap.deinit();
    block[1] = 2;
    try protection.observe(40, &block, &.{ 0, 1 }, &.{2});
    const score = protection.scores[40];
    try t.expect(score > 0);
    const first = try cache.ingestBlock(40, 40);
    protection.percent = 5;
    try t.expectError(error.SnapshotMismatch, cache.restoreSnapshot(&snap));
    protection.percent = 10;
    try cache.restoreSnapshot(&snap);
    try t.expectEqual(40, protection.stats.observed);
    try t.expectEqual(0, protection.df[2]);
    try protection.observe(40, &block, &.{ 0, 1 }, &.{2});
    const repeat = try cache.ingestBlock(40, 40);
    try t.expectEqual(score, protection.scores[40]);
    try t.expectEqualDeep(first, repeat);
    cache.reset();
    try t.expectEqual(0, protection.stats.observed);
    try t.expectEqual(0, protection.df[1]);
}

test "P8-B1 matched 0/5/10 percent directory replay and adjacent-block charge" {
    const t = std.testing;
    const capacity: usize = 80;
    const n = 160;
    const policy = directory.RetentionPolicy.normalized_all_layer_salience;
    const cfg = directory.CacheConfig{
        .policy = policy,
        .budget = directory.CacheBudget.autoPartition(policy, capacity, 1, 32, 500),
    };
    var bytes: ?usize = null;
    for ([_]Policy{ .matched, .rarity, .all }) |arm| {
        const pct: u8 = switch (arm) {
            .matched => 0,
            .rarity => 5,
            .all => 10,
            .baseline => unreachable,
        };
        var protection = try Protection.init(t.allocator, arm, pct, n, capacity, 100, 2, Fixture{});
        defer protection.deinit();
        if (bytes) |value| try t.expectEqual(value, protection.bytes());
        bytes = protection.bytes();
        var cache = try directory.BoundedHistoricalCache.init(t.allocator, cfg);
        defer cache.deinit();
        var base = try directory.BoundedHistoricalCache.init(t.allocator, cfg);
        defer base.deinit();
        cache.p8 = &protection;
        for (0..n) |i| {
            const id: u32 = if (i == 9) 2 else 1;
            const block: [B]u32 = @splat(id);
            try protection.observe(i, &block, &.{ 1, 0 }, &.{1});
            const b = try base.ingestBlock(i, i);
            const c = try cache.ingestBlock(i, i);
            if (arm == .matched) try t.expectEqualDeep(b, c);
            try t.expect(cache.lookup(0).hit and cache.lookup(i).hit);
            if (i > 9 and arm != .matched) try t.expect(cache.lookup(9).hit);
            if (i > 10 and arm == .all) try t.expect(cache.lookup(10).hit);
        }
        try t.expectEqual(capacity, cache.used_slots);
        try t.expectEqual(n - capacity, cache.eviction_count);
        try t.expect(protection.stats.high_water <= capacity * pct / 100);
        if (arm == .all) {
            try t.expect(protection.stats.adjacent > 0);
            try t.expect(protection.stats.vetoes > 0);
        }
    }
}
