const std = @import("std");

pub const CachePolicyError = error{
    InvalidConfig,
    InvalidBudgetPartition,
    NonCausalStep,
    NonCausalBlock,
    SnapshotMismatch,
    Overflow,
} || std.mem.Allocator.Error;

pub const RetentionPolicy = enum(u8) {
    /// Reproduces repaired Phase IV ring (`C=0` fail-closed, `C=1` pinned sink, `C>=2` sink + recency ring).
    recency_ring = 0,
    /// Pinned sink + recent ring + logarithmic coarse-stratified coverage across older time segments.
    stratified_coverage = 1,
    /// Pinned sink + recent ring + reserved coarse coverage + causal decayed salience admission.
    causal_salience_coverage = 2,

    pub fn parse(s: []const u8) ?RetentionPolicy {
        if (std.mem.eql(u8, s, "recency_ring")) return .recency_ring;
        if (std.mem.eql(u8, s, "stratified_coverage")) return .stratified_coverage;
        if (std.mem.eql(u8, s, "causal_salience_coverage")) return .causal_salience_coverage;
        return null;
    }
};

pub const SlotTier = enum(u8) {
    empty = 0,
    pinned = 1,
    recent = 2,
    coverage = 3,
    salience = 4,
};

pub const MissReason = enum(u8) {
    none = 0,
    cache_disabled = 1,
    evicted = 2,
    never_ingested = 3,
};

pub const AdmitReason = enum(u8) {
    admitted = 0,
    already_resident = 1,
    cache_disabled = 2,
    pinned_only_cap = 3,
    rejected_by_policy = 4,
};

/// Logarithmic block-distance histogram buckets:
/// `[0,1), [1,4), [4,16), [16,64), [64,256), [256,1024), [1024, +inf)`.
pub const NUM_DIST_BUCKETS: usize = 7;

pub fn distanceBucket(dist_blocks: usize) usize {
    if (dist_blocks == 0) return 0;
    if (dist_blocks < 4) return 1;
    if (dist_blocks < 16) return 2;
    if (dist_blocks < 64) return 3;
    if (dist_blocks < 256) return 4;
    if (dist_blocks < 1024) return 5;
    return 6;
}

pub const CacheBudget = struct {
    /// Total historical cache slots `C` (strictly separate from mandatory exact local SWA window).
    total_slots: usize,
    /// Mandatory exact local SWA window size in blocks (accounted separately; never consumes historical slots `C`).
    swa_window_blocks: usize = 8,
    /// Optional per-slot payload byte cost (e.g. `532_480` B on 27B INT8 KV) for matched-budget accounting.
    bytes_per_slot: u64 = 0,
    /// Explicit pinned sink slots `S_pin` (pins blocks `0 .. S_pin`).
    pinned_sink_slots: usize,
    /// Recent recency-ring budget `S_rec`.
    recent_slots: usize,
    /// Combined coarse coverage + causal salience budget `S_sal`.
    salience_coverage_slots: usize,
    /// Reserved coarse coverage slots inside `S_sal` for `.causal_salience_coverage`
    /// (salience admission can NEVER steal these slots).
    reserved_coverage_slots: usize = 0,

    /// Builds a matched-budget partition summing to `total_slots` (`S_pin + S_rec + S_sal == C`)
    /// so all three policies operate under identical slot and byte budgets.
    pub fn autoPartition(
        policy: RetentionPolicy,
        total_slots: usize,
        requested_pin: usize,
        swa_window_blocks: usize,
        bytes_per_slot: u64,
    ) CacheBudget {
        if (total_slots == 0) {
            return .{
                .total_slots = 0,
                .swa_window_blocks = swa_window_blocks,
                .bytes_per_slot = bytes_per_slot,
                .pinned_sink_slots = 0,
                .recent_slots = 0,
                .salience_coverage_slots = 0,
                .reserved_coverage_slots = 0,
            };
        }
        if (total_slots == 1) {
            return .{
                .total_slots = 1,
                .swa_window_blocks = swa_window_blocks,
                .bytes_per_slot = bytes_per_slot,
                .pinned_sink_slots = 1,
                .recent_slots = 0,
                .salience_coverage_slots = 0,
                .reserved_coverage_slots = 0,
            };
        }
        const s_pin = @min(requested_pin, total_slots);
        const rem = total_slots - s_pin;
        return switch (policy) {
            .recency_ring => .{
                .total_slots = total_slots,
                .swa_window_blocks = swa_window_blocks,
                .bytes_per_slot = bytes_per_slot,
                .pinned_sink_slots = s_pin,
                .recent_slots = rem,
                .salience_coverage_slots = 0,
                .reserved_coverage_slots = 0,
            },
            .stratified_coverage => blk: {
                if (rem <= 1) {
                    break :blk .{
                        .total_slots = total_slots,
                        .swa_window_blocks = swa_window_blocks,
                        .bytes_per_slot = bytes_per_slot,
                        .pinned_sink_slots = s_pin,
                        .recent_slots = rem,
                        .salience_coverage_slots = 0,
                        .reserved_coverage_slots = 0,
                    };
                }
                const s_rec = rem / 2;
                const s_sal = rem - s_rec;
                break :blk .{
                    .total_slots = total_slots,
                    .swa_window_blocks = swa_window_blocks,
                    .bytes_per_slot = bytes_per_slot,
                    .pinned_sink_slots = s_pin,
                    .recent_slots = s_rec,
                    .salience_coverage_slots = s_sal,
                    .reserved_coverage_slots = s_sal,
                };
            },
            .causal_salience_coverage => blk: {
                if (rem <= 1) {
                    break :blk .{
                        .total_slots = total_slots,
                        .swa_window_blocks = swa_window_blocks,
                        .bytes_per_slot = bytes_per_slot,
                        .pinned_sink_slots = s_pin,
                        .recent_slots = rem,
                        .salience_coverage_slots = 0,
                        .reserved_coverage_slots = 0,
                    };
                }
                if (rem == 2) {
                    break :blk .{
                        .total_slots = total_slots,
                        .swa_window_blocks = swa_window_blocks,
                        .bytes_per_slot = bytes_per_slot,
                        .pinned_sink_slots = s_pin,
                        .recent_slots = 1,
                        .salience_coverage_slots = 1,
                        .reserved_coverage_slots = 1,
                    };
                }
                const s_rec = rem / 3;
                const s_sal = rem - s_rec;
                const r_cov = @max(@as(usize, 1), s_sal / 2);
                break :blk .{
                    .total_slots = total_slots,
                    .swa_window_blocks = swa_window_blocks,
                    .bytes_per_slot = bytes_per_slot,
                    .pinned_sink_slots = s_pin,
                    .recent_slots = s_rec,
                    .salience_coverage_slots = s_sal,
                    .reserved_coverage_slots = r_cov,
                };
            },
        };
    }

    pub fn validate(self: CacheBudget, policy: RetentionPolicy) CachePolicyError!void {
        if (self.total_slots == 0) {
            if (self.pinned_sink_slots != 0 or self.recent_slots != 0 or
                self.salience_coverage_slots != 0 or self.reserved_coverage_slots != 0)
            {
                return error.InvalidBudgetPartition;
            }
            return;
        }
        const sum1 = std.math.add(usize, self.pinned_sink_slots, self.recent_slots) catch return error.Overflow;
        const sum2 = std.math.add(usize, sum1, self.salience_coverage_slots) catch return error.Overflow;
        if (sum2 > self.total_slots) return error.InvalidBudgetPartition;
        if (self.reserved_coverage_slots > self.salience_coverage_slots) return error.InvalidBudgetPartition;
        if (policy == .recency_ring and self.salience_coverage_slots > 0) return error.InvalidBudgetPartition;
    }

    pub fn historicalPayloadBytes(self: CacheBudget) CachePolicyError!u64 {
        return std.math.mul(u64, @intCast(self.total_slots), self.bytes_per_slot) catch return error.Overflow;
    }
};

pub const CachePolicyConfig = struct {
    policy: RetentionPolicy = .recency_ring,
    budget: CacheBudget,
    /// Per-step exponential salience decay factor in `(0, 1]` (strictly `< 1` prevents permanent squatting).
    salience_decay: f32 = 0.85,
    /// Minimum causal salience required to admit into the salience tier.
    salience_admit_threshold: f32 = 0.05,
    /// Hysteresis margin required for a new candidate to evict an existing salience slot.
    salience_evict_margin: f32 = 1.0e-5,
};

pub const SlotEntry = struct {
    blk_id: i64 = -1,
    generation: u64 = 0,
    tier: SlotTier = .empty,
    inserted_step: u64 = 0,
    last_access_step: u64 = 0,
    salience: f32 = 0.0,
    hit_count: u32 = 0,
    stratum: u8 = 0,
};

pub const PendingWrite = struct {
    blk_id: usize,
    slot: u32,
    epoch: u64,
    tier: SlotTier,
};

pub const IngestResult = struct {
    admitted: bool = false,
    slot: ?u32 = null,
    tier: SlotTier = .empty,
    evicted_blk_id: ?usize = null,
    reason: AdmitReason = .admitted,
};

pub const LookupResult = struct {
    hit: bool = false,
    slot: ?u32 = null,
    generation: u64 = 0,
    tier: SlotTier = .empty,
    miss_reason: MissReason = .none,
    fallback_required: bool = false,
};

pub const SalienceUpdateResult = struct {
    resident: bool = false,
    admitted_on_miss: bool = false,
    slot: ?u32 = null,
    evicted_blk_id: ?usize = null,
    decayed_salience: f32 = 0.0,
};

pub const CacheTelemetry = struct {
    total_slots: usize = 0,
    swa_window_blocks: usize = 0,
    used_slots: usize = 0,
    pinned_resident: usize = 0,
    recent_resident: usize = 0,
    coverage_resident: usize = 0,
    salience_resident: usize = 0,
    epoch: u64 = 1,
    generation: u64 = 0,
    eviction_count: u64 = 0,
    stale_commit_rejections: u64 = 0,
    total_lookups: u64 = 0,
    total_hits: u64 = 0,
    total_misses: u64 = 0,
    relevant_lookups: u64 = 0,
    relevant_hits: u64 = 0,
    relevant_misses: u64 = 0,
    hits_by_dist: [NUM_DIST_BUCKETS]u64 = @splat(0),
    misses_by_dist: [NUM_DIST_BUCKETS]u64 = @splat(0),
    relevant_hits_by_dist: [NUM_DIST_BUCKETS]u64 = @splat(0),
    relevant_misses_by_dist: [NUM_DIST_BUCKETS]u64 = @splat(0),

    pub fn hitRate(self: CacheTelemetry) f64 {
        if (self.total_lookups == 0) return 0.0;
        return @as(f64, @floatFromInt(self.total_hits)) / @as(f64, @floatFromInt(self.total_lookups));
    }

    pub fn relevantHitRate(self: CacheTelemetry) f64 {
        if (self.relevant_lookups == 0) return 0.0;
        return @as(f64, @floatFromInt(self.relevant_hits)) / @as(f64, @floatFromInt(self.relevant_lookups));
    }
};

/// Bounded historical KV block retention manager supporting matched-budget ablation across
/// `recency_ring`, `stratified_coverage`, and `causal_salience_coverage`.
pub const HistoricalCacheDirectory = struct {
    pub const DIRECTORY_BYTES_PER_SLOT: u64 = @sizeOf(SlotEntry);

    pub const Snapshot = struct {
        allocator: std.mem.Allocator,
        policy: RetentionPolicy,
        total_slots: usize,
        epoch: u64,
        generation: u64,
        current_step: u64,
        has_ingested: bool,
        max_ingested_blk: usize,
        recent_cursor: usize,
        used_slots: usize,
        eviction_count: u64,
        stale_commit_rejections: u64,
        total_lookups: u64,
        total_hits: u64,
        total_misses: u64,
        relevant_lookups: u64,
        relevant_hits: u64,
        relevant_misses: u64,
        hits_by_dist: [NUM_DIST_BUCKETS]u64,
        misses_by_dist: [NUM_DIST_BUCKETS]u64,
        relevant_hits_by_dist: [NUM_DIST_BUCKETS]u64,
        relevant_misses_by_dist: [NUM_DIST_BUCKETS]u64,
        slots: []SlotEntry,

        pub fn deinit(self: *Snapshot) void {
            if (self.slots.len > 0) self.allocator.free(self.slots);
            self.slots = &.{};
            self.total_slots = 0;
        }
    };

    allocator: std.mem.Allocator,
    config: CachePolicyConfig,
    slots: []SlotEntry,
    blk_to_slot: std.AutoHashMapUnmanaged(usize, u32) = .empty,

    // Disjoint slot-range boundaries inside `[0, total_slots)`:
    // - pinned:   [0 .. pin_end)
    // - recent:   [pin_end .. rec_end)
    // - coverage: [rec_end .. cov_end)
    // - salience: [cov_end .. sal_end)
    pin_end: usize,
    rec_end: usize,
    cov_end: usize,
    sal_end: usize,

    epoch: u64 = 1,
    generation: u64 = 0,
    current_step: u64 = 0,
    has_ingested: bool = false,
    max_ingested_blk: usize = 0,
    recent_cursor: usize = 0,
    used_slots: usize = 0,
    eviction_count: u64 = 0,
    stale_commit_rejections: u64 = 0,

    total_lookups: u64 = 0,
    total_hits: u64 = 0,
    total_misses: u64 = 0,
    relevant_lookups: u64 = 0,
    relevant_hits: u64 = 0,
    relevant_misses: u64 = 0,
    hits_by_dist: [NUM_DIST_BUCKETS]u64 = @splat(0),
    misses_by_dist: [NUM_DIST_BUCKETS]u64 = @splat(0),
    relevant_hits_by_dist: [NUM_DIST_BUCKETS]u64 = @splat(0),
    relevant_misses_by_dist: [NUM_DIST_BUCKETS]u64 = @splat(0),

    pub fn init(allocator: std.mem.Allocator, config: CachePolicyConfig) CachePolicyError!HistoricalCacheDirectory {
        try config.budget.validate(config.policy);
        if (std.math.isNan(config.salience_decay) or !(config.salience_decay > 0.0 and config.salience_decay <= 1.0)) {
            return error.InvalidConfig;
        }
        if (std.math.isNan(config.salience_admit_threshold) or config.salience_admit_threshold < 0.0) {
            return error.InvalidConfig;
        }
        if (std.math.isNan(config.salience_evict_margin) or config.salience_evict_margin < 0.0) {
            return error.InvalidConfig;
        }

        const c = config.budget.total_slots;
        const pin_end = config.budget.pinned_sink_slots;
        const rec_end = pin_end + config.budget.recent_slots;
        const cov_count: usize = switch (config.policy) {
            .recency_ring => 0,
            .stratified_coverage => config.budget.salience_coverage_slots,
            .causal_salience_coverage => config.budget.reserved_coverage_slots,
        };
        const cov_end = rec_end + cov_count;
        const sal_end = rec_end + config.budget.salience_coverage_slots;

        const slots: []SlotEntry = if (c == 0) &.{} else try allocator.alloc(SlotEntry, c);
        if (c > 0) @memset(slots, SlotEntry{});

        return .{
            .allocator = allocator,
            .config = config,
            .slots = slots,
            .pin_end = pin_end,
            .rec_end = rec_end,
            .cov_end = cov_end,
            .sal_end = sal_end,
        };
    }

    pub fn deinit(self: *HistoricalCacheDirectory) void {
        if (self.slots.len > 0) self.allocator.free(self.slots);
        self.slots = &.{};
        self.blk_to_slot.deinit(self.allocator);
        self.used_slots = 0;
    }

    pub fn directoryBytes(self: *const HistoricalCacheDirectory) u64 {
        return @as(u64, @intCast(self.slots.len)) * DIRECTORY_BYTES_PER_SLOT;
    }

    pub fn reset(self: *HistoricalCacheDirectory) void {
        if (self.slots.len > 0) @memset(self.slots, SlotEntry{});
        self.blk_to_slot.clearRetainingCapacity();
        self.epoch +%= 1;
        if (self.epoch == 0) self.epoch = 1;
        self.current_step = 0;
        self.has_ingested = false;
        self.max_ingested_blk = 0;
        self.recent_cursor = 0;
        self.used_slots = 0;
        self.eviction_count = 0;
        self.stale_commit_rejections = 0;
        self.total_lookups = 0;
        self.total_hits = 0;
        self.total_misses = 0;
        self.relevant_lookups = 0;
        self.relevant_hits = 0;
        self.relevant_misses = 0;
        self.hits_by_dist = @splat(0);
        self.misses_by_dist = @splat(0);
        self.relevant_hits_by_dist = @splat(0);
        self.relevant_misses_by_dist = @splat(0);
    }

    /// Advances causal step time and applies exponential decay to all resident salience scores.
    pub fn advanceStep(self: *HistoricalCacheDirectory, step_id: u64) CachePolicyError!void {
        if (step_id < self.current_step) return error.NonCausalStep;
        if (step_id == self.current_step) return;
        const delta = step_id - self.current_step;
        self.current_step = step_id;
        if (self.config.salience_decay < 1.0 and self.slots.len > 0) {
            const factor: f64 = std.math.pow(f64, @as(f64, self.config.salience_decay), @as(f64, @floatFromInt(delta)));
            for (self.slots) |*entry| {
                if (entry.blk_id >= 0 and entry.salience > 0.0) {
                    const decayed = @as(f64, entry.salience) * factor;
                    entry.salience = if (decayed < 1.0e-30) 0.0 else @floatCast(decayed);
                }
            }
        }
    }

    fn writeSlotInternal(
        self: *HistoricalCacheDirectory,
        slot: u32,
        blk_id: usize,
        tier: SlotTier,
        step_id: u64,
        salience: f32,
        hit_count: u32,
        stratum: u8,
    ) CachePolicyError!?usize {
        std.debug.assert(slot < self.slots.len);
        // Ensure the same blk_id never occupies two slots simultaneously.
        if (self.blk_to_slot.get(blk_id)) |existing_s| {
            if (existing_s != slot and existing_s < self.slots.len and self.slots[existing_s].blk_id == @as(i64, @intCast(blk_id))) {
                self.slots[existing_s] = .{};
                self.used_slots -= 1;
            }
        }
        const prev_blk = self.slots[slot].blk_id;
        var evicted: ?usize = null;
        if (prev_blk < 0) {
            self.used_slots += 1;
        } else {
            const prev_u: usize = @intCast(prev_blk);
            if (prev_u != blk_id) {
                _ = self.blk_to_slot.remove(prev_u);
                self.eviction_count += 1;
                evicted = prev_u;
            }
        }
        try self.blk_to_slot.put(self.allocator, blk_id, slot);
        self.generation += 1;
        self.slots[slot] = .{
            .blk_id = @intCast(blk_id),
            .generation = self.generation,
            .tier = tier,
            .inserted_step = step_id,
            .last_access_step = step_id,
            .salience = salience,
            .hit_count = hit_count,
            .stratum = stratum,
        };
        return evicted;
    }

    /// Commits an epoch-tagged pending write (e.g. post-GPU-submit). Rejects writes from stale/rolled-back epochs.
    pub fn commitPending(self: *HistoricalCacheDirectory, pw: PendingWrite) CachePolicyError!bool {
        if (pw.epoch != self.epoch or pw.slot >= self.slots.len) {
            self.stale_commit_rejections += 1;
            return false;
        }
        // Protect pinned sink slots from ever being overwritten by non-pinned blocks.
        if (pw.slot < self.pin_end and pw.blk_id != pw.slot) {
            self.stale_commit_rejections += 1;
            return false;
        }
        _ = try self.writeSlotInternal(pw.slot, pw.blk_id, pw.tier, self.current_step, 0.0, 0, 0);
        if (!self.has_ingested or pw.blk_id > self.max_ingested_blk) {
            self.max_ingested_blk = pw.blk_id;
            self.has_ingested = true;
        }
        return true;
    }

    /// Pure lookup with double-checked slot residency and explicit miss reason (NEVER returns stale/evicted slots).
    pub fn lookup(self: *const HistoricalCacheDirectory, blk_id: usize) LookupResult {
        if (self.config.budget.total_slots == 0) {
            return .{
                .hit = false,
                .slot = null,
                .generation = 0,
                .tier = .empty,
                .miss_reason = .cache_disabled,
                .fallback_required = true,
            };
        }
        if (self.blk_to_slot.get(blk_id)) |slot| {
            if (slot < self.slots.len and self.slots[slot].blk_id == @as(i64, @intCast(blk_id))) {
                return .{
                    .hit = true,
                    .slot = slot,
                    .generation = self.slots[slot].generation,
                    .tier = self.slots[slot].tier,
                    .miss_reason = .none,
                    .fallback_required = false,
                };
            }
        }
        const reason: MissReason = if (self.has_ingested and blk_id <= self.max_ingested_blk)
            .evicted
        else
            .never_ingested;
        return .{
            .hit = false,
            .slot = null,
            .generation = 0,
            .tier = .empty,
            .miss_reason = reason,
            .fallback_required = true,
        };
    }

    /// Lookup + instrumentation recording hit/miss conditioned on `is_relevant` and distance from `current_blk`.
    pub fn recordLookup(
        self: *HistoricalCacheDirectory,
        blk_id: usize,
        current_blk: usize,
        is_relevant: bool,
    ) LookupResult {
        const res = self.lookup(blk_id);
        const dist = if (current_blk >= blk_id) current_blk - blk_id else 0;
        const bkt = distanceBucket(dist);
        self.total_lookups += 1;
        if (is_relevant) self.relevant_lookups += 1;

        if (res.hit) {
            self.total_hits += 1;
            self.hits_by_dist[bkt] += 1;
            if (is_relevant) {
                self.relevant_hits += 1;
                self.relevant_hits_by_dist[bkt] += 1;
            }
            if (res.slot) |s| {
                self.slots[s].hit_count += 1;
                self.slots[s].last_access_step = self.current_step;
            }
        } else {
            self.total_misses += 1;
            self.misses_by_dist[bkt] += 1;
            if (is_relevant) {
                self.relevant_misses += 1;
                self.relevant_misses_by_dist[bkt] += 1;
            }
        }
        return res;
    }

    /// Ingests a newly completed historical block `blk_id` at causal step `step_id`.
    pub fn ingestBlock(
        self: *HistoricalCacheDirectory,
        blk_id: usize,
        step_id: u64,
    ) CachePolicyError!IngestResult {
        try self.advanceStep(step_id);

        if (!self.has_ingested or blk_id > self.max_ingested_blk) {
            self.max_ingested_blk = blk_id;
            self.has_ingested = true;
        }

        if (self.config.budget.total_slots == 0) {
            return .{
                .admitted = false,
                .slot = null,
                .tier = .empty,
                .evicted_blk_id = null,
                .reason = .cache_disabled,
            };
        }

        if (self.blk_to_slot.get(blk_id)) |existing_slot| {
            if (existing_slot < self.slots.len and self.slots[existing_slot].blk_id == @as(i64, @intCast(blk_id))) {
                self.generation += 1;
                self.slots[existing_slot].generation = self.generation;
                self.slots[existing_slot].last_access_step = step_id;
                return .{
                    .admitted = true,
                    .slot = existing_slot,
                    .tier = self.slots[existing_slot].tier,
                    .evicted_blk_id = null,
                    .reason = .already_resident,
                };
            }
        }

        // Pinned sink blocks [0 .. S_pin).
        if (blk_id < self.pin_end) {
            const s: u32 = @intCast(blk_id);
            const ev = try self.writeSlotInternal(s, blk_id, .pinned, step_id, 0.0, 0, 0);
            return .{
                .admitted = true,
                .slot = s,
                .tier = .pinned,
                .evicted_blk_id = ev,
                .reason = .admitted,
            };
        }

        // Fail-closed when only pinned slots exist (e.g. C == 1): NEVER overwrite slot 0!
        if (self.sal_end <= self.pin_end and self.rec_end <= self.pin_end) {
            return .{
                .admitted = false,
                .slot = null,
                .tier = .empty,
                .evicted_blk_id = null,
                .reason = .pinned_only_cap,
            };
        }

        switch (self.config.policy) {
            .recency_ring => {
                const ring_cap = self.rec_end - self.pin_end;
                if (ring_cap == 0) {
                    return .{
                        .admitted = false,
                        .slot = null,
                        .tier = .empty,
                        .evicted_blk_id = null,
                        .reason = .pinned_only_cap,
                    };
                }
                const s: u32 = @intCast(self.pin_end + ((blk_id - self.pin_end) % ring_cap));
                const ev = try self.writeSlotInternal(s, blk_id, .recent, step_id, 0.0, 0, 0);
                return .{
                    .admitted = true,
                    .slot = s,
                    .tier = .recent,
                    .evicted_blk_id = ev,
                    .reason = .admitted,
                };
            },
            .stratified_coverage => {
                const rec_cap = self.rec_end - self.pin_end;
                if (rec_cap > 0) {
                    const rec_slot: u32 = @intCast(self.pin_end + (self.recent_cursor % rec_cap));
                    self.recent_cursor += 1;
                    const displaced = self.slots[rec_slot];
                    const had_displaced = (displaced.blk_id >= 0);
                    const displaced_blk: usize = if (had_displaced) @intCast(displaced.blk_id) else 0;

                    _ = try self.writeSlotInternal(rec_slot, blk_id, .recent, step_id, 0.0, 0, 0);
                    var final_evicted: ?usize = if (had_displaced) displaced_blk else null;

                    if (had_displaced and self.cov_end > self.rec_end) {
                        const cov_res = try self.admitToStratifiedCoverage(
                            displaced_blk,
                            self.max_ingested_blk,
                            step_id,
                            displaced.salience,
                            displaced.hit_count,
                        );
                        if (cov_res.admitted) {
                            // `displaced_blk` moved from recent to coverage rather than leaving the cache.
                            self.eviction_count -= 1;
                            final_evicted = cov_res.evicted_blk_id;
                        }
                    }

                    return .{
                        .admitted = true,
                        .slot = rec_slot,
                        .tier = .recent,
                        .evicted_blk_id = final_evicted,
                        .reason = .admitted,
                    };
                } else {
                    return try self.admitToStratifiedCoverage(blk_id, self.max_ingested_blk, step_id, 0.0, 0);
                }
            },
            .causal_salience_coverage => {
                const rec_cap = self.rec_end - self.pin_end;
                if (rec_cap > 0) {
                    const rec_slot: u32 = @intCast(self.pin_end + (self.recent_cursor % rec_cap));
                    self.recent_cursor += 1;
                    const displaced = self.slots[rec_slot];
                    const had_displaced = (displaced.blk_id >= 0);
                    const displaced_blk: usize = if (had_displaced) @intCast(displaced.blk_id) else 0;

                    _ = try self.writeSlotInternal(rec_slot, blk_id, .recent, step_id, 0.0, 0, 0);
                    var final_evicted: ?usize = if (had_displaced) displaced_blk else null;

                    if (had_displaced) {
                        var promoted = false;
                        // 1. Try causal salience tier if displaced block accrued causal salience above threshold.
                        if (self.sal_end > self.cov_end and
                            displaced.salience >= self.config.salience_admit_threshold and
                            displaced.salience > 0.0)
                        {
                            const sal_res = try self.admitToSalienceTier(
                                displaced_blk,
                                step_id,
                                displaced.salience,
                                displaced.hit_count,
                            );
                            if (sal_res.admitted) {
                                self.eviction_count -= 1;
                                promoted = true;
                                final_evicted = sal_res.evicted_blk_id;
                            }
                        }
                        // 2. Otherwise offer to reserved coarse stratified coverage tier.
                        if (!promoted and self.cov_end > self.rec_end) {
                            const cov_res = try self.admitToStratifiedCoverage(
                                displaced_blk,
                                self.max_ingested_blk,
                                step_id,
                                displaced.salience,
                                displaced.hit_count,
                            );
                            if (cov_res.admitted) {
                                self.eviction_count -= 1;
                                final_evicted = cov_res.evicted_blk_id;
                            }
                        }
                    }

                    return .{
                        .admitted = true,
                        .slot = rec_slot,
                        .tier = .recent,
                        .evicted_blk_id = final_evicted,
                        .reason = .admitted,
                    };
                } else if (self.cov_end > self.rec_end) {
                    return try self.admitToStratifiedCoverage(blk_id, self.max_ingested_blk, step_id, 0.0, 0);
                } else {
                    return .{
                        .admitted = false,
                        .slot = null,
                        .tier = .empty,
                        .evicted_blk_id = null,
                        .reason = .rejected_by_policy,
                    };
                }
            },
        }
    }

    /// Records a strictly causal query salience signal for historical block `blk_id` at step `step_id`.
    /// Rejects non-causal step regressions or future blocks not yet ingested.
    pub fn recordCausalSalience(
        self: *HistoricalCacheDirectory,
        step_id: u64,
        blk_id: usize,
        signal: f32,
        admit_if_missing: bool,
    ) CachePolicyError!SalienceUpdateResult {
        if (std.math.isNan(signal) or signal < 0.0) return error.InvalidConfig;
        try self.advanceStep(step_id);
        if (!self.has_ingested or blk_id > self.max_ingested_blk) return error.NonCausalBlock;

        if (self.config.budget.total_slots == 0) {
            return .{};
        }

        if (self.blk_to_slot.get(blk_id)) |slot| {
            if (slot < self.slots.len and self.slots[slot].blk_id == @as(i64, @intCast(blk_id))) {
                self.slots[slot].salience += signal;
                self.slots[slot].hit_count += 1;
                self.slots[slot].last_access_step = step_id;
                return .{
                    .resident = true,
                    .admitted_on_miss = false,
                    .slot = slot,
                    .evicted_blk_id = null,
                    .decayed_salience = self.slots[slot].salience,
                };
            }
        }

        if (admit_if_missing and
            self.config.policy == .causal_salience_coverage and
            self.sal_end > self.cov_end and
            signal >= self.config.salience_admit_threshold and
            signal > 0.0)
        {
            const adm = try self.admitToSalienceTier(blk_id, step_id, signal, 1);
            return .{
                .resident = adm.admitted,
                .admitted_on_miss = adm.admitted,
                .slot = adm.slot,
                .evicted_blk_id = adm.evicted_blk_id,
                .decayed_salience = if (adm.admitted) signal else 0.0,
            };
        }

        return .{};
    }

    /// Exact logarithmic-age stratified coverage admission across `[rec_end .. cov_end)`.
    /// Drops the element whose removal creates the smallest gap in log-age space
    /// `u(x) = log(current_blk - x + scale)`, guaranteeing every older time stratum stays populated.
    fn admitToStratifiedCoverage(
        self: *HistoricalCacheDirectory,
        cand_blk: usize,
        current_blk: usize,
        step_id: u64,
        salience: f32,
        hit_count: u32,
    ) CachePolicyError!IngestResult {
        const cov_cap = self.cov_end - self.rec_end;
        if (cov_cap == 0) {
            return .{ .admitted = false, .reason = .rejected_by_policy };
        }

        // First fill any empty coverage slot.
        for (self.rec_end..self.cov_end) |s| {
            if (self.slots[s].blk_id < 0) {
                const stratum = self.computeStratum(cand_blk, current_blk);
                const ev = try self.writeSlotInternal(@intCast(s), cand_blk, .coverage, step_id, salience, hit_count, stratum);
                return .{
                    .admitted = true,
                    .slot = @intCast(s),
                    .tier = .coverage,
                    .evicted_blk_id = ev,
                    .reason = .admitted,
                };
            }
        }

        const Item = struct {
            blk_id: usize,
            slot: ?u32,
        };
        var items = try self.allocator.alloc(Item, cov_cap + 1);
        defer self.allocator.free(items);

        for (0..cov_cap) |i| {
            const s = self.rec_end + i;
            items[i] = .{
                .blk_id = @intCast(self.slots[s].blk_id),
                .slot = @intCast(s),
            };
        }
        items[cov_cap] = .{ .blk_id = cand_blk, .slot = null };

        std.mem.sort(Item, items, {}, struct {
            fn lessThan(_: void, a: Item, b: Item) bool {
                return a.blk_id < b.blk_id;
            }
        }.lessThan);

        const scale: f64 = @floatFromInt(@max(@as(usize, 1), self.rec_end - self.pin_end));
        const cur_f: f64 = @floatFromInt(@max(current_blk, items[cov_cap].blk_id));
        const left_anchor: f64 = if (self.pin_end > 0) @as(f64, @floatFromInt(self.pin_end - 1)) else -1.0;
        const right_anchor: f64 = cur_f + 1.0;

        var victim_idx: usize = 0;
        var min_cost: f64 = std.math.inf(f64);
        for (0..items.len) |i| {
            const left_x: f64 = if (i > 0) @floatFromInt(items[i - 1].blk_id) else left_anchor;
            const right_x: f64 = if (i + 1 < items.len) @floatFromInt(items[i + 1].blk_id) else right_anchor;
            const age_l = @max(1.0, cur_f - left_x) + scale;
            const age_r = @max(1.0, cur_f - right_x) + scale;
            const cost = @log(age_l / age_r);
            // Deterministic tie-breaking: on equal cost, drop the larger (younger) blk_id to preserve distant coverage.
            if (cost < min_cost or (cost == min_cost and items[i].blk_id > items[victim_idx].blk_id)) {
                min_cost = cost;
                victim_idx = i;
            }
        }

        const victim = items[victim_idx];
        if (victim.slot == null) {
            // Candidate itself had the smallest log-age gap -> reject candidate, keep existing coverage intact.
            return .{
                .admitted = false,
                .slot = null,
                .tier = .empty,
                .evicted_blk_id = cand_blk,
                .reason = .rejected_by_policy,
            };
        }

        const dst_slot = victim.slot.?;
        const stratum = self.computeStratum(cand_blk, current_blk);
        const ev = try self.writeSlotInternal(dst_slot, cand_blk, .coverage, step_id, salience, hit_count, stratum);
        return .{
            .admitted = true,
            .slot = dst_slot,
            .tier = .coverage,
            .evicted_blk_id = ev,
            .reason = .admitted,
        };
    }

    fn admitToSalienceTier(
        self: *HistoricalCacheDirectory,
        cand_blk: usize,
        step_id: u64,
        salience: f32,
        hit_count: u32,
    ) CachePolicyError!IngestResult {
        if (self.sal_end <= self.cov_end) {
            return .{ .admitted = false, .reason = .rejected_by_policy };
        }
        // First fill any empty salience slot.
        for (self.cov_end..self.sal_end) |s| {
            if (self.slots[s].blk_id < 0) {
                const ev = try self.writeSlotInternal(@intCast(s), cand_blk, .salience, step_id, salience, hit_count, 0);
                return .{
                    .admitted = true,
                    .slot = @intCast(s),
                    .tier = .salience,
                    .evicted_blk_id = ev,
                    .reason = .admitted,
                };
            }
        }

        // Find lowest-salience resident slot (ties broken by oldest last_access_step, then smallest blk_id).
        var victim_slot: usize = self.cov_end;
        for (self.cov_end + 1..self.sal_end) |s| {
            const cur = self.slots[s];
            const best = self.slots[victim_slot];
            const worse = (cur.salience < best.salience) or
                (cur.salience == best.salience and cur.last_access_step < best.last_access_step) or
                (cur.salience == best.salience and cur.last_access_step == best.last_access_step and cur.blk_id < best.blk_id);
            if (worse) victim_slot = s;
        }

        if (salience > self.slots[victim_slot].salience + self.config.salience_evict_margin) {
            const ev = try self.writeSlotInternal(@intCast(victim_slot), cand_blk, .salience, step_id, salience, hit_count, 0);
            return .{
                .admitted = true,
                .slot = @intCast(victim_slot),
                .tier = .salience,
                .evicted_blk_id = ev,
                .reason = .admitted,
            };
        }

        return .{
            .admitted = false,
            .slot = null,
            .tier = .empty,
            .evicted_blk_id = null,
            .reason = .rejected_by_policy,
        };
    }

    fn computeStratum(self: *const HistoricalCacheDirectory, blk_id: usize, current_blk: usize) u8 {
        const dist = if (current_blk >= blk_id) current_blk - blk_id else 0;
        const unit = @max(@as(usize, 1), self.rec_end - self.pin_end);
        const ratio = dist / unit;
        if (ratio == 0) return 0;
        var s: u8 = 0;
        var v = ratio;
        while (v > 0 and s < 31) : (v >>= 1) {
            s += 1;
        }
        return s;
    }

    /// Returns the age/distance histogram of all currently resident historical blocks relative to `current_blk`.
    pub fn residentDistanceHistogram(self: *const HistoricalCacheDirectory, current_blk: usize) [NUM_DIST_BUCKETS]usize {
        var hist: [NUM_DIST_BUCKETS]usize = @splat(0);
        for (self.slots) |entry| {
            if (entry.blk_id < 0) continue;
            const b: usize = @intCast(entry.blk_id);
            const dist = if (current_blk >= b) current_blk - b else 0;
            hist[distanceBucket(dist)] += 1;
        }
        return hist;
    }

    pub fn telemetry(self: *const HistoricalCacheDirectory) CacheTelemetry {
        var pinned_n: usize = 0;
        var recent_n: usize = 0;
        var cov_n: usize = 0;
        var sal_n: usize = 0;
        for (self.slots) |entry| {
            if (entry.blk_id < 0) continue;
            switch (entry.tier) {
                .pinned => pinned_n += 1,
                .recent => recent_n += 1,
                .coverage => cov_n += 1,
                .salience => sal_n += 1,
                .empty => {},
            }
        }
        return .{
            .total_slots = self.config.budget.total_slots,
            .swa_window_blocks = self.config.budget.swa_window_blocks,
            .used_slots = self.used_slots,
            .pinned_resident = pinned_n,
            .recent_resident = recent_n,
            .coverage_resident = cov_n,
            .salience_resident = sal_n,
            .epoch = self.epoch,
            .generation = self.generation,
            .eviction_count = self.eviction_count,
            .stale_commit_rejections = self.stale_commit_rejections,
            .total_lookups = self.total_lookups,
            .total_hits = self.total_hits,
            .total_misses = self.total_misses,
            .relevant_lookups = self.relevant_lookups,
            .relevant_hits = self.relevant_hits,
            .relevant_misses = self.relevant_misses,
            .hits_by_dist = self.hits_by_dist,
            .misses_by_dist = self.misses_by_dist,
            .relevant_hits_by_dist = self.relevant_hits_by_dist,
            .relevant_misses_by_dist = self.relevant_misses_by_dist,
        };
    }

    pub fn captureSnapshot(self: *const HistoricalCacheDirectory, allocator: std.mem.Allocator) CachePolicyError!Snapshot {
        const slots_copy: []SlotEntry = if (self.slots.len == 0) &.{} else try allocator.dupe(SlotEntry, self.slots);
        return .{
            .allocator = allocator,
            .policy = self.config.policy,
            .total_slots = self.config.budget.total_slots,
            .epoch = self.epoch,
            .generation = self.generation,
            .current_step = self.current_step,
            .has_ingested = self.has_ingested,
            .max_ingested_blk = self.max_ingested_blk,
            .recent_cursor = self.recent_cursor,
            .used_slots = self.used_slots,
            .eviction_count = self.eviction_count,
            .stale_commit_rejections = self.stale_commit_rejections,
            .total_lookups = self.total_lookups,
            .total_hits = self.total_hits,
            .total_misses = self.total_misses,
            .relevant_lookups = self.relevant_lookups,
            .relevant_hits = self.relevant_hits,
            .relevant_misses = self.relevant_misses,
            .hits_by_dist = self.hits_by_dist,
            .misses_by_dist = self.misses_by_dist,
            .relevant_hits_by_dist = self.relevant_hits_by_dist,
            .relevant_misses_by_dist = self.relevant_misses_by_dist,
            .slots = slots_copy,
        };
    }

    pub fn restoreSnapshot(self: *HistoricalCacheDirectory, snap: *const Snapshot) CachePolicyError!void {
        if (snap.total_slots != self.config.budget.total_slots or snap.policy != self.config.policy) {
            return error.SnapshotMismatch;
        }
        self.blk_to_slot.clearRetainingCapacity();
        if (self.slots.len > 0) {
            @memcpy(self.slots, snap.slots);
            for (self.slots, 0..) |entry, s| {
                if (entry.blk_id >= 0) {
                    try self.blk_to_slot.put(self.allocator, @intCast(entry.blk_id), @intCast(s));
                }
            }
        }
        // Increment epoch so any pending writes from the discarded timeline are strictly rejected.
        self.epoch +%= 1;
        if (self.epoch == 0) self.epoch = 1;
        self.generation = snap.generation;
        self.current_step = snap.current_step;
        self.has_ingested = snap.has_ingested;
        self.max_ingested_blk = snap.max_ingested_blk;
        self.recent_cursor = snap.recent_cursor;
        self.used_slots = snap.used_slots;
        self.eviction_count = snap.eviction_count;
        self.stale_commit_rejections = snap.stale_commit_rejections;
        self.total_lookups = snap.total_lookups;
        self.total_hits = snap.total_hits;
        self.total_misses = snap.total_misses;
        self.relevant_lookups = snap.relevant_lookups;
        self.relevant_hits = snap.relevant_hits;
        self.relevant_misses = snap.relevant_misses;
        self.hits_by_dist = snap.hits_by_dist;
        self.misses_by_dist = snap.misses_by_dist;
        self.relevant_hits_by_dist = snap.relevant_hits_by_dist;
        self.relevant_misses_by_dist = snap.relevant_misses_by_dist;
    }
};
