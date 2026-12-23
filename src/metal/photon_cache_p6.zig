const std = @import("std");
const Protection = @import("photon_retention_p8.zig").Protection;

pub const CacheP6Error = error{
    InvalidConfig,
    InvalidBudgetPartition,
    NonCausalStep,
    NonCausalBlock,
    SnapshotMismatch,
    Overflow,
    InvalidPartition,
    FutureTokenAdmitted,
    DuplicateCoverage,
    MissingCoverage,
    ResidentInBackground,
    DemotedInExact,
    DemotedMissingInBackground,
    ShapeMismatch,
    NonFiniteValue,
} || std.mem.Allocator.Error;

/// Exact per-block INT8 compressed KV payload cost for Qwen3.8 27B
/// (`L_a=16` full-attention layers, `K+V=2`, `H_kv=4`, `B=16`, `d=256` INT8 + `f32` scale).
pub const QWEN38_27B_INT8_BYTES_PER_BLOCK: u64 = 16 * 2 * 4 * 16 * (256 + 4);

/// Standard equal-capacity evaluation caps in MiB (`256 / 512 / 1024 MiB`).
pub const STANDARD_CAP_MIBS = [_]u64{ 256, 512, 1024 };

/// Hierarchical background tree fanout (`L1 = 16 * L0`, `L2 = 256 * L0`).
pub const BG_TREE_FANOUT: usize = 16;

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

pub const RetentionPolicy = enum(u8) {
    /// Pinned sink slots `[0..S_pin)` + modulo recency ring over `[S_pin..C)`.
    recency_ring = 0,
    /// Pinned sink + protected recent window + logarithmic-age stratified coverage backbone.
    stratified_coverage = 1,
    /// Two-tier hybrid: protected (pinned sinks + recent + stratified coverage backbone)
    /// plus flexible slots governed by online decayed causal salience `u_b(t)`.
    causal_salience_hybrid = 2,
    /// Phase VII (G3 §5.2): equal-byte two-tier hybrid driven by per-layer normalized salience
    /// across ALL full-attention layers + peak importance + logarithmic age diversity.
    normalized_all_layer_salience = 3,

    pub fn parse(s: []const u8) ?RetentionPolicy {
        if (std.mem.eql(u8, s, "recency_ring") or std.mem.eql(u8, s, "recency_only") or std.mem.eql(u8, s, "recency")) return .recency_ring;
        if (std.mem.eql(u8, s, "stratified_coverage") or std.mem.eql(u8, s, "age_stratified")) return .stratified_coverage;
        if (std.mem.eql(u8, s, "causal_salience_hybrid") or std.mem.eql(u8, s, "causal_salience_coverage") or std.mem.eql(u8, s, "hybrid")) {
            return .causal_salience_hybrid;
        }
        if (std.mem.eql(u8, s, "normalized_all_layer_salience") or std.mem.eql(u8, s, "normalized_all_layer")) {
            return .normalized_all_layer_salience;
        }
        return null;
    }

    pub fn name(self: RetentionPolicy) []const u8 {
        return switch (self) {
            .recency_ring => "recency_ring",
            .stratified_coverage => "stratified_coverage",
            .causal_salience_hybrid => "causal_salience_hybrid",
            .normalized_all_layer_salience => "normalized_all_layer_salience",
        };
    }

    pub fn usesSalienceTier(self: RetentionPolicy) bool {
        return self == .causal_salience_hybrid or self == .normalized_all_layer_salience;
    }
};

pub const SlotRole = enum(u8) {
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

pub const SlotMeta = struct {
    blk_id: i64 = -1,
    generation: u64 = 0,
    role: SlotRole = .empty,
    inserted_step: u64 = 0,
    last_access_step: u64 = 0,
    last_salience_step: u64 = 0,
    salience: f64 = 0.0,
    hit_count: u32 = 0,
    stratum: u8 = 0,
    /// Peak observed single-step salience (fits in tail padding; `@sizeOf(SlotMeta)` stays 56 B).
    peak_salience_f16: f16 = 0.0,
};

comptime {
    if (@sizeOf(SlotMeta) != 56) @compileError("SlotMeta must stay 56 bytes for equal-byte matched capacity");
}

pub const DIRECTORY_BYTES_PER_SLOT: u64 = @sizeOf(SlotMeta);

/// Computes strict monotonic slot capacity `C in [0, max_ctx_blocks]` fitting within `cap_bytes`
/// (including per-slot compressed KV payload and host directory metadata).
/// Fail-closed: returns `0` if even 1 slot exceeds `cap_bytes`.
pub fn slotsForCapacityBytes(cap_bytes: u64, bytes_per_slot: u64, max_ctx_blocks: usize) usize {
    if (cap_bytes == 0 or max_ctx_blocks == 0) return 0;
    const per_slot = std.math.add(u64, bytes_per_slot, DIRECTORY_BYTES_PER_SLOT) catch return 0;
    if (per_slot == 0) return 0;
    const raw_slots = cap_bytes / per_slot;
    const capped = @min(raw_slots, @as(u64, @intCast(max_ctx_blocks)));
    return @intCast(capped);
}

pub fn slotsForCapacityMib(cap_mib: u64, bytes_per_slot: u64, max_ctx_blocks: usize) usize {
    const cap_bytes = std.math.mul(u64, cap_mib, 1024 * 1024) catch std.math.maxInt(u64);
    return slotsForCapacityBytes(cap_bytes, bytes_per_slot, max_ctx_blocks);
}

pub const CacheBudget = struct {
    /// Total historical cache slots `C` (strictly separate from local exact SWA window).
    total_slots: usize,
    /// Local exact SWA window in blocks (accounted separately; never consumes historical `C`).
    swa_window_blocks: usize = 32,
    /// Per-slot payload byte cost for matched-budget accounting.
    bytes_per_slot: u64 = QWEN38_27B_INT8_BYTES_PER_BLOCK,
    /// Tier 1a: Pinned sink slots (`b < pinned_sink_slots`, never overwritten even on wrap).
    pinned_sink_slots: usize,
    /// Tier 1b: Protected recent window slots.
    protected_recent_slots: usize,
    /// Tier 1c: Stratified long-range coverage backbone slots across `[0, elig)`.
    coverage_backbone_slots: usize,
    /// Tier 2: Flexible slots governed by online decayed causal salience `u_b(t)`.
    flexible_salience_slots: usize,

    /// Builds a matched-budget partition where `pinned + recent + coverage + salience == total_slots`
    /// so all retention policies compete under identical slot and byte caps.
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
                .protected_recent_slots = 0,
                .coverage_backbone_slots = 0,
                .flexible_salience_slots = 0,
            };
        }
        const s_pin = @min(requested_pin, total_slots);
        const rem = total_slots - s_pin;
        if (rem == 0) {
            return .{
                .total_slots = total_slots,
                .swa_window_blocks = swa_window_blocks,
                .bytes_per_slot = bytes_per_slot,
                .pinned_sink_slots = s_pin,
                .protected_recent_slots = 0,
                .coverage_backbone_slots = 0,
                .flexible_salience_slots = 0,
            };
        }
        return switch (policy) {
            .recency_ring => .{
                .total_slots = total_slots,
                .swa_window_blocks = swa_window_blocks,
                .bytes_per_slot = bytes_per_slot,
                .pinned_sink_slots = s_pin,
                .protected_recent_slots = rem,
                .coverage_backbone_slots = 0,
                .flexible_salience_slots = 0,
            },
            .stratified_coverage => blk: {
                if (rem == 1) {
                    break :blk .{
                        .total_slots = total_slots,
                        .swa_window_blocks = swa_window_blocks,
                        .bytes_per_slot = bytes_per_slot,
                        .pinned_sink_slots = s_pin,
                        .protected_recent_slots = 1,
                        .coverage_backbone_slots = 0,
                        .flexible_salience_slots = 0,
                    };
                }
                const s_rec = @max(@as(usize, 1), rem / 2);
                const s_cov = rem - s_rec;
                break :blk .{
                    .total_slots = total_slots,
                    .swa_window_blocks = swa_window_blocks,
                    .bytes_per_slot = bytes_per_slot,
                    .pinned_sink_slots = s_pin,
                    .protected_recent_slots = s_rec,
                    .coverage_backbone_slots = s_cov,
                    .flexible_salience_slots = 0,
                };
            },
            .causal_salience_hybrid, .normalized_all_layer_salience => blk: {
                if (rem == 1) {
                    break :blk .{
                        .total_slots = total_slots,
                        .swa_window_blocks = swa_window_blocks,
                        .bytes_per_slot = bytes_per_slot,
                        .pinned_sink_slots = s_pin,
                        .protected_recent_slots = 1,
                        .coverage_backbone_slots = 0,
                        .flexible_salience_slots = 0,
                    };
                }
                if (rem == 2) {
                    break :blk .{
                        .total_slots = total_slots,
                        .swa_window_blocks = swa_window_blocks,
                        .bytes_per_slot = bytes_per_slot,
                        .pinned_sink_slots = s_pin,
                        .protected_recent_slots = 1,
                        .coverage_backbone_slots = 1,
                        .flexible_salience_slots = 0,
                    };
                }
                const s_rec = @max(@as(usize, 1), rem / 3);
                const rest = rem - s_rec;
                const s_cov = @max(@as(usize, 1), rest / 2);
                const s_flex = rest - s_cov;
                break :blk .{
                    .total_slots = total_slots,
                    .swa_window_blocks = swa_window_blocks,
                    .bytes_per_slot = bytes_per_slot,
                    .pinned_sink_slots = s_pin,
                    .protected_recent_slots = s_rec,
                    .coverage_backbone_slots = s_cov,
                    .flexible_salience_slots = s_flex,
                };
            },
        };
    }

    pub fn validate(self: CacheBudget, policy: RetentionPolicy) CacheP6Error!void {
        const s1 = std.math.add(usize, self.pinned_sink_slots, self.protected_recent_slots) catch return error.Overflow;
        const s2 = std.math.add(usize, s1, self.coverage_backbone_slots) catch return error.Overflow;
        const sum = std.math.add(usize, s2, self.flexible_salience_slots) catch return error.Overflow;
        if (sum != self.total_slots) return error.InvalidBudgetPartition;
        if (policy == .recency_ring and (self.coverage_backbone_slots > 0 or self.flexible_salience_slots > 0)) {
            return error.InvalidBudgetPartition;
        }
        if (policy == .stratified_coverage and self.flexible_salience_slots > 0) {
            return error.InvalidBudgetPartition;
        }
    }

    pub fn totalTrackedBytes(self: CacheBudget) CacheP6Error!u64 {
        const per_slot = std.math.add(u64, self.bytes_per_slot, DIRECTORY_BYTES_PER_SLOT) catch return error.Overflow;
        return std.math.mul(u64, @intCast(self.total_slots), per_slot) catch return error.Overflow;
    }
};

pub const CacheConfig = struct {
    policy: RetentionPolicy = .causal_salience_hybrid,
    budget: CacheBudget,
    /// Per-step exponential decay factor `gamma in [0, 1]` for `u_b(t) = gamma^{dt} u_b(t-dt) + eta * m_hat_b(t)`.
    salience_gamma: f64 = 0.95,
    /// Positive update gain `eta > 0`.
    salience_eta: f64 = 1.0,
    /// Upper clamp on single-step query salience signal `m_hat_b(t)` (bounded updates).
    salience_signal_max: f64 = 1.0,
    /// Upper clamp on accumulated salience `u_b(t)` (prevents overflow/runaway).
    salience_max: f64 = 1.0e6,
    /// Minimum decayed salience required for a block aging out of recent/coverage to win a flexible slot.
    salience_admit_threshold: f64 = 1.0e-3,
    /// Hysteresis margin preventing thrashing on near-equal flexible salience scores.
    salience_evict_margin: f64 = 1.0e-6,
    /// Weight on historical peak salience in `.normalized_all_layer_salience`.
    peak_importance_weight: f64 = 0.25,
    /// Weight on logarithmic age diversity bonus in `.normalized_all_layer_salience`.
    age_diversity_weight: f64 = 0.05,

    pub fn validate(self: CacheConfig) CacheP6Error!void {
        try self.budget.validate(self.policy);
        if (!std.math.isFinite(self.salience_gamma) or self.salience_gamma < 0.0 or self.salience_gamma > 1.0) {
            return error.InvalidConfig;
        }
        if (!std.math.isFinite(self.salience_eta) or self.salience_eta <= 0.0) {
            return error.InvalidConfig;
        }
        if (!std.math.isFinite(self.salience_signal_max) or self.salience_signal_max <= 0.0) {
            return error.InvalidConfig;
        }
        if (!std.math.isFinite(self.salience_max) or self.salience_max <= 0.0) {
            return error.InvalidConfig;
        }
        if (!std.math.isFinite(self.salience_admit_threshold) or self.salience_admit_threshold < 0.0) {
            return error.InvalidConfig;
        }
        if (!std.math.isFinite(self.salience_evict_margin) or self.salience_evict_margin < 0.0) {
            return error.InvalidConfig;
        }
        if (!std.math.isFinite(self.peak_importance_weight) or self.peak_importance_weight < 0.0) {
            return error.InvalidConfig;
        }
        if (!std.math.isFinite(self.age_diversity_weight) or self.age_diversity_weight < 0.0) {
            return error.InvalidConfig;
        }
    }
};

pub const PendingWrite = struct {
    blk_id: usize,
    slot: u32,
    epoch: u64,
    role: SlotRole,
    /// Optional monotonic slot generation guard: when non-null, `commitPending` rejects
    /// the write if `slots[slot].generation != expected_generation.?`.
    expected_generation: ?u64 = null,
};

pub const IngestResult = struct {
    admitted: bool = false,
    slot: ?u32 = null,
    generation: u64 = 0,
    role: SlotRole = .empty,
    evicted_blk_id: ?usize = null,
    reason: AdmitReason = .admitted,
};

pub const LookupResult = struct {
    hit: bool = false,
    slot: ?u32 = null,
    generation: u64 = 0,
    role: SlotRole = .empty,
    miss_reason: MissReason = .none,
    fallback_required: bool = false,
};

pub const SalienceUpdateResult = struct {
    resident: bool = false,
    slot: ?u32 = null,
    updated_salience: f64 = 0.0,
    miss_reason: MissReason = .none,
};

pub const CacheTelemetry = struct {
    total_slots: usize = 0,
    used_slots: usize = 0,
    pinned_resident: usize = 0,
    recent_resident: usize = 0,
    coverage_resident: usize = 0,
    salience_resident: usize = 0,
    epoch: u64 = 1,
    generation: u64 = 0,
    eviction_count: u64 = 0,
    stale_commit_rejections: u64 = 0,
    miss_salience_events: u64 = 0,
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

/// Phase VI (P6-G3) bounded historical KV cache manager.
/// Uses a unified zero-copy physical slot table `[pin_end .. C)` so role transitions
/// (`recent <-> coverage <-> salience`) mutate metadata only (0 KV copies) while
/// pinned sink slots `[0 .. pin_end)` are strictly immune to overwrite on wrap.
/// Never re-materializes or replays evicted blocks on miss.
pub const BoundedHistoricalCache = struct {
    pub const Snapshot = struct {
        allocator: std.mem.Allocator,
        policy: RetentionPolicy,
        total_slots: usize,
        epoch: u64,
        generation: u64,
        current_step: u64,
        has_ingested: bool,
        max_ingested_blk: usize,
        used_slots: usize,
        eviction_count: u64,
        stale_commit_rejections: u64,
        miss_salience_events: u64,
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
        slots: []SlotMeta,
        p8: ?Protection.Snapshot = null,

        pub fn deinit(self: *Snapshot) void {
            if (self.p8) |*p| p.deinit();
            if (self.slots.len > 0) self.allocator.free(self.slots);
            self.slots = &.{};
            self.total_slots = 0;
        }
    };

    allocator: std.mem.Allocator,
    config: CacheConfig,
    slots: []SlotMeta,
    p8: ?*Protection = null,
    blk_to_slot: std.AutoHashMapUnmanaged(usize, u32) = .empty,
    pin_end: usize,

    epoch: u64 = 1,
    generation: u64 = 0,
    current_step: u64 = 0,
    has_ingested: bool = false,
    max_ingested_blk: usize = 0,
    used_slots: usize = 0,
    eviction_count: u64 = 0,
    stale_commit_rejections: u64 = 0,
    miss_salience_events: u64 = 0,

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

    pub fn init(allocator: std.mem.Allocator, config: CacheConfig) CacheP6Error!BoundedHistoricalCache {
        try config.validate();
        const c = config.budget.total_slots;
        const slots: []SlotMeta = if (c == 0) &.{} else try allocator.alloc(SlotMeta, c);
        if (c > 0) @memset(slots, SlotMeta{});
        return .{
            .allocator = allocator,
            .config = config,
            .slots = slots,
            .pin_end = config.budget.pinned_sink_slots,
        };
    }

    pub fn deinit(self: *BoundedHistoricalCache) void {
        if (self.slots.len > 0) self.allocator.free(self.slots);
        self.slots = &.{};
        self.blk_to_slot.deinit(self.allocator);
        self.used_slots = 0;
    }

    pub fn reset(self: *BoundedHistoricalCache) void {
        if (self.p8) |p| p.reset();
        if (self.slots.len > 0) @memset(self.slots, SlotMeta{});
        self.blk_to_slot.clearRetainingCapacity();
        self.epoch +%= 1;
        if (self.epoch == 0) self.epoch = 1;
        self.current_step = 0;
        self.has_ingested = false;
        self.max_ingested_blk = 0;
        self.used_slots = 0;
        self.eviction_count = 0;
        self.stale_commit_rejections = 0;
        self.miss_salience_events = 0;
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

    pub fn directoryBytes(self: *const BoundedHistoricalCache) u64 {
        return @as(u64, @intCast(self.slots.len)) * DIRECTORY_BYTES_PER_SLOT;
    }

    /// Evaluates exact lazy decayed salience `u_b(at_step) = gamma^{dt} * u_b(t_last)` in O(1).
    pub fn decayedSalience(self: *const BoundedHistoricalCache, slot_idx: usize, at_step: u64) f64 {
        if (slot_idx >= self.slots.len) return 0.0;
        const e = self.slots[slot_idx];
        if (e.blk_id < 0 or e.salience <= 0.0) return 0.0;
        if (at_step <= e.last_salience_step) return e.salience;
        const dt = at_step - e.last_salience_step;
        if (self.config.salience_gamma == 1.0) return e.salience;
        if (self.config.salience_gamma == 0.0) return 0.0;
        const factor = std.math.pow(f64, self.config.salience_gamma, @as(f64, @floatFromInt(dt)));
        const v = e.salience * factor;
        return if (v < 1.0e-30) 0.0 else v;
    }

    /// Evaluates retention priority for the flexible salience tier.
    /// For `.causal_salience_hybrid` this equals `decayedSalience` bit-for-bit.
    /// For `.normalized_all_layer_salience` this combines decayed all-layer salience,
    /// peak importance (`peak_salience_f16`), and bounded logarithmic age diversity.
    pub fn effectiveSalience(self: *const BoundedHistoricalCache, slot_idx: usize, at_step: u64) f64 {
        const decayed = self.decayedSalience(slot_idx, at_step);
        if (self.config.policy != .normalized_all_layer_salience or slot_idx >= self.slots.len) {
            return decayed;
        }
        const e = self.slots[slot_idx];
        if (e.blk_id < 0) return 0.0;
        const peak: f64 = @floatCast(e.peak_salience_f16);
        const has_signal = (decayed > 0.0) or (peak > 0.0);
        if (!has_signal) return 0.0;
        const blk_u: usize = @intCast(e.blk_id);
        const age_blks: f64 = if (self.max_ingested_blk >= blk_u) @floatFromInt(self.max_ingested_blk - blk_u) else 0.0;
        const scale: f64 = @floatFromInt(@max(@as(usize, 1), self.config.budget.protected_recent_slots));
        const age_bonus = self.config.age_diversity_weight * @log(1.0 + age_blks / scale);
        return decayed + self.config.peak_importance_weight * peak + age_bonus;
    }

    pub fn isSlotGenerationValid(self: *const BoundedHistoricalCache, slot: u32, expected_blk_id: usize, expected_generation: u64) bool {
        if (slot >= self.slots.len) return false;
        const e = self.slots[slot];
        return e.blk_id == @as(i64, @intCast(expected_blk_id)) and e.generation == expected_generation and expected_generation != 0;
    }

    /// Pure lookup with double-checked residency and explicit miss reason.
    /// Unavailable/evicted blocks ALWAYS return `hit = false, slot = null, fallback_required = true`.
    pub fn lookup(self: *const BoundedHistoricalCache, blk_id: usize) LookupResult {
        if (self.config.budget.total_slots == 0) {
            return .{
                .hit = false,
                .slot = null,
                .generation = 0,
                .role = .empty,
                .miss_reason = .cache_disabled,
                .fallback_required = true,
            };
        }
        if (self.blk_to_slot.get(blk_id)) |slot| {
            if (slot < self.slots.len and self.slots[slot].blk_id == @as(i64, @intCast(blk_id))) {
                const e = self.slots[slot];
                return .{
                    .hit = true,
                    .slot = slot,
                    .generation = e.generation,
                    .role = e.role,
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
            .role = .empty,
            .miss_reason = reason,
            .fallback_required = true,
        };
    }

    /// Lookup + distance-bucketed telemetry recording.
    pub fn recordLookup(
        self: *BoundedHistoricalCache,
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

    /// Applies strictly causal salience update `u_b(t) = gamma^{dt} u_b(t-dt) + eta * clamp(m_hat_b(t))`.
    /// Rejects step regressions and future blocks. NEVER re-admits or replays evicted blocks!
    pub fn recordCausalSalience(
        self: *BoundedHistoricalCache,
        step_id: u64,
        blk_id: usize,
        m_hat: f64,
    ) CacheP6Error!SalienceUpdateResult {
        if (!std.math.isFinite(m_hat) or m_hat < 0.0) return error.InvalidConfig;
        if (step_id < self.current_step) return error.NonCausalStep;
        if (!self.has_ingested or blk_id > self.max_ingested_blk) return error.NonCausalBlock;
        self.current_step = step_id;

        if (self.config.budget.total_slots == 0) {
            self.miss_salience_events += 1;
            return .{ .resident = false, .slot = null, .updated_salience = 0.0, .miss_reason = .cache_disabled };
        }

        if (self.blk_to_slot.get(blk_id)) |slot| {
            if (slot < self.slots.len and self.slots[slot].blk_id == @as(i64, @intCast(blk_id))) {
                const decayed = self.decayedSalience(slot, step_id);
                const m_clamped = @min(m_hat, self.config.salience_signal_max);
                const next = @min(self.config.salience_max, decayed + self.config.salience_eta * m_clamped);
                self.slots[slot].salience = next;
                const prev_peak: f64 = @floatCast(self.slots[slot].peak_salience_f16);
                const next_peak: f64 = @min(@max(prev_peak, m_clamped), 65504.0);
                self.slots[slot].peak_salience_f16 = @floatCast(next_peak);
                self.slots[slot].last_salience_step = step_id;
                self.slots[slot].last_access_step = step_id;
                self.slots[slot].hit_count += 1;
                return .{
                    .resident = true,
                    .slot = slot,
                    .updated_salience = next,
                    .miss_reason = .none,
                };
            }
        }

        // Evicted or unresident block: strictly NO hidden replay / re-admission!
        self.miss_salience_events += 1;
        return .{
            .resident = false,
            .slot = null,
            .updated_salience = 0.0,
            .miss_reason = .evicted,
        };
    }

    /// Phase VII (G3 §5.2): Feeds per-layer normalized salience across ALL active full-attention
    /// layers into resident slots at causal step `step_id` (deduplicated per layer, equal per-layer
    /// mass budget, peak-importance tracking, and zero hidden replay on evicted blocks).
    pub fn recordAllLayerNormalizedSalience(
        self: *BoundedHistoricalCache,
        step_id: u64,
        cur_blk: usize,
        layer_selected: []const []const u32,
    ) CacheP6Error!usize {
        if (step_id < self.current_step) return error.NonCausalStep;
        self.current_step = step_id;
        if (layer_selected.len == 0 or !self.has_ingested) return 0;

        var n_active: usize = 0;
        var total_entries: usize = 0;
        for (layer_selected) |blks| {
            if (blks.len > 0) {
                n_active += 1;
                total_entries += blks.len;
            }
        }
        if (n_active == 0) return 0;

        const mean_k: f64 = @as(f64, @floatFromInt(total_entries)) / @as(f64, @floatFromInt(n_active));
        var accum = std.AutoHashMapUnmanaged(usize, f64).empty;
        defer accum.deinit(self.allocator);

        for (layer_selected) |blks| {
            if (blks.len == 0) continue;
            const layer_w: f64 = (mean_k / @as(f64, @floatFromInt(blks.len))) / @as(f64, @floatFromInt(n_active));
            for (blks, 0..) |b_u32, idx| {
                // Deduplicate within a single layer slice.
                var dup = false;
                for (blks[0..idx]) |prev| {
                    if (prev == b_u32) {
                        dup = true;
                        break;
                    }
                }
                if (dup) continue;
                const blk: usize = b_u32;
                if (blk > self.max_ingested_blk) continue;
                const gop = try accum.getOrPut(self.allocator, blk);
                if (gop.found_existing) {
                    gop.value_ptr.* += layer_w;
                } else {
                    gop.value_ptr.* = layer_w;
                }
            }
        }

        var resident_updated: usize = 0;
        var it = accum.iterator();
        while (it.next()) |entry| {
            const blk = entry.key_ptr.*;
            const raw_m = entry.value_ptr.*;
            const lk = self.recordLookup(blk, cur_blk, true);
            if (!lk.hit or lk.slot == null) {
                self.miss_salience_events += 1;
                continue;
            }
            const slot = lk.slot.?;
            const decayed = self.decayedSalience(slot, step_id);
            const m_clamped = @min(raw_m, self.config.salience_signal_max);
            const next = @min(self.config.salience_max, decayed + self.config.salience_eta * m_clamped);
            self.slots[slot].salience = next;
            const prev_peak: f64 = @floatCast(self.slots[slot].peak_salience_f16);
            const next_peak: f64 = @min(@max(prev_peak, m_clamped), 65504.0);
            self.slots[slot].peak_salience_f16 = @floatCast(next_peak);
            self.slots[slot].last_salience_step = step_id;
            self.slots[slot].last_access_step = step_id;
            resident_updated += 1;
        }
        return resident_updated;
    }

    fn writeSlotInternal(
        self: *BoundedHistoricalCache,
        slot: u32,
        blk_id: usize,
        role: SlotRole,
        step_id: u64,
        salience: f64,
        hit_count: u32,
        stratum: u8,
    ) CacheP6Error!?usize {
        std.debug.assert(slot < self.slots.len);
        // Never allow duplicate residency of the same block ID.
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
            .role = role,
            .inserted_step = step_id,
            .last_access_step = step_id,
            .last_salience_step = step_id,
            .salience = salience,
            .hit_count = hit_count,
            .stratum = stratum,
        };
        return evicted;
    }

    /// Commits an epoch-tagged pending write. Rejects stale/rolled-back epochs, stale slot generations,
    /// pinned overwrites, and invalid roles.
    pub fn commitPending(self: *BoundedHistoricalCache, pw: PendingWrite) CacheP6Error!bool {
        if (pw.epoch != self.epoch or pw.slot >= self.slots.len) {
            self.stale_commit_rejections += 1;
            return false;
        }
        if (pw.expected_generation) |exp_gen| {
            if (self.slots[pw.slot].generation != exp_gen) {
                self.stale_commit_rejections += 1;
                return false;
            }
        }
        if (pw.slot < self.pin_end and (pw.blk_id != pw.slot or pw.role != .pinned)) {
            self.stale_commit_rejections += 1;
            return false;
        }
        if (pw.slot >= self.pin_end and (pw.role == .pinned or pw.role == .empty)) {
            self.stale_commit_rejections += 1;
            return false;
        }
        _ = try self.writeSlotInternal(pw.slot, pw.blk_id, pw.role, self.current_step, 0.0, 0, 0);
        if (!self.has_ingested or pw.blk_id > self.max_ingested_blk) {
            self.max_ingested_blk = pw.blk_id;
            self.has_ingested = true;
        }
        return true;
    }

    fn countNonPinnedByRole(self: *const BoundedHistoricalCache) struct {
        recent: usize,
        coverage: usize,
        salience: usize,
        first_empty: ?u32,
    } {
        var r: usize = 0;
        var c: usize = 0;
        var s: usize = 0;
        var first_empty: ?u32 = null;
        for (self.pin_end..self.slots.len) |idx| {
            const e = self.slots[idx];
            if (e.blk_id < 0) {
                if (first_empty == null) first_empty = @intCast(idx);
                continue;
            }
            switch (e.role) {
                .recent => r += 1,
                .coverage => c += 1,
                .salience => s += 1,
                else => {},
            }
        }
        return .{ .recent = r, .coverage = c, .salience = s, .first_empty = first_empty };
    }

    fn findOldestRecentSlot(self: *const BoundedHistoricalCache) ?u32 {
        var best: ?u32 = null;
        for (self.pin_end..self.slots.len) |idx| {
            const e = self.slots[idx];
            if (e.blk_id < 0 or e.role != .recent) continue;
            if (best == null) {
                best = @intCast(idx);
            } else {
                const b = self.slots[best.?];
                if (e.inserted_step < b.inserted_step or (e.inserted_step == b.inserted_step and e.blk_id < b.blk_id)) {
                    best = @intCast(idx);
                }
            }
        }
        return best;
    }

    fn findLowestSalienceSlot(self: *const BoundedHistoricalCache, step_id: u64) ?u32 {
        var best: ?u32 = null;
        var best_sal: f64 = std.math.inf(f64);
        for (self.pin_end..self.slots.len) |idx| {
            const e = self.slots[idx];
            if (e.blk_id < 0 or e.role != .salience) continue;
            const sal = self.effectiveSalience(idx, step_id);
            if (best == null) {
                best = @intCast(idx);
                best_sal = sal;
            } else {
                const b = self.slots[best.?];
                const worse = (sal < best_sal) or
                    (sal == best_sal and e.last_access_step < b.last_access_step) or
                    (sal == best_sal and e.last_access_step == b.last_access_step and e.blk_id < b.blk_id);
                if (worse) {
                    best = @intCast(idx);
                    best_sal = sal;
                }
            }
        }
        return best;
    }

    /// Selects the single victim among `{existing .coverage slots} U {extra_slot_or_cand}`
    /// whose removal creates the smallest logarithmic-age gap across `[pin_end, current_blk]`.
    /// Returns `null` iff `extra_slot == null` and `cand_blk` itself is the victim (rejected).
    fn selectLogAgeCoverageVictim(
        self: *const BoundedHistoricalCache,
        extra_slot: ?u32,
        extra_blk_id: usize,
        current_blk: usize,
    ) CacheP6Error!?u32 {
        const Item = struct {
            blk_id: usize,
            slot: ?u32,
        };
        var items: std.ArrayList(Item) = .empty;
        defer items.deinit(self.allocator);

        for (self.pin_end..self.slots.len) |idx| {
            const e = self.slots[idx];
            if (e.blk_id >= 0 and e.role == .coverage) {
                try items.append(self.allocator, .{
                    .blk_id = @intCast(e.blk_id),
                    .slot = @intCast(idx),
                });
            }
        }
        try items.append(self.allocator, .{
            .blk_id = extra_blk_id,
            .slot = extra_slot,
        });

        std.mem.sort(Item, items.items, {}, struct {
            fn lessThan(_: void, a: Item, b: Item) bool {
                return a.blk_id < b.blk_id;
            }
        }.lessThan);

        const scale: f64 = @floatFromInt(@max(@as(usize, 1), self.config.budget.protected_recent_slots));
        const max_blk = @max(current_blk, items.items[items.items.len - 1].blk_id);
        const cur_f: f64 = @floatFromInt(max_blk);
        const left_anchor: f64 = if (self.pin_end > 0) @as(f64, @floatFromInt(self.pin_end - 1)) else -1.0;
        const right_anchor: f64 = cur_f + 1.0;

        var victim_idx: usize = 0;
        var min_cost: f64 = std.math.inf(f64);
        for (items.items, 0..) |it, i| {
            const left_x: f64 = if (i > 0) @floatFromInt(items.items[i - 1].blk_id) else left_anchor;
            const right_x: f64 = if (i + 1 < items.items.len) @floatFromInt(items.items[i + 1].blk_id) else right_anchor;
            const age_l = @max(1.0, cur_f - left_x) + scale;
            const age_r = @max(1.0, cur_f - right_x) + scale;
            const cost = @log(age_l / age_r);
            // Deterministic tie-breaking: drop larger (younger) blk_id to preserve older long-range coverage.
            if (cost < min_cost or (cost == min_cost and it.blk_id > items.items[victim_idx].blk_id)) {
                min_cost = cost;
                victim_idx = i;
            }
        }
        return items.items[victim_idx].slot;
    }

    fn computeStratum(self: *const BoundedHistoricalCache, blk_id: usize, current_blk: usize) u8 {
        const dist = if (current_blk >= blk_id) current_blk - blk_id else 0;
        const unit = @max(@as(usize, 1), self.config.budget.protected_recent_slots);
        const ratio = dist / unit;
        if (ratio == 0) return 0;
        var s: u8 = 0;
        var v = ratio;
        while (v > 0 and s < 31) : (v >>= 1) {
            s += 1;
        }
        return s;
    }

    /// Ingests newly completed historical block `blk_id` at causal step `step_id`.
    /// Requires at most ONE physical KV slot write (`blk_id -> dst_slot`) and ZERO inter-slot KV copies.
    pub fn ingestBlock(
        self: *BoundedHistoricalCache,
        blk_id: usize,
        step_id: u64,
    ) CacheP6Error!IngestResult {
        if (step_id < self.current_step) return error.NonCausalStep;
        self.current_step = step_id;

        if (!self.has_ingested or blk_id > self.max_ingested_blk) {
            self.max_ingested_blk = blk_id;
            self.has_ingested = true;
        }

        if (self.config.budget.total_slots == 0) {
            return .{ .admitted = false, .reason = .cache_disabled };
        }

        if (self.blk_to_slot.get(blk_id)) |existing_slot| {
            if (existing_slot < self.slots.len and self.slots[existing_slot].blk_id == @as(i64, @intCast(blk_id))) {
                self.generation += 1;
                self.slots[existing_slot].generation = self.generation;
                self.slots[existing_slot].last_access_step = step_id;
                return .{
                    .admitted = true,
                    .slot = existing_slot,
                    .generation = self.generation,
                    .role = self.slots[existing_slot].role,
                    .evicted_blk_id = null,
                    .reason = .already_resident,
                };
            }
        }

        // Tier 1a: Pinned sink blocks [0 .. pin_end) — fixed physical slots, NEVER overwritten on wrap.
        if (blk_id < self.pin_end) {
            const s: u32 = @intCast(blk_id);
            const ev = try self.writeSlotInternal(s, blk_id, .pinned, step_id, 0.0, 0, 0);
            return .{
                .admitted = true,
                .slot = s,
                .generation = self.generation,
                .role = .pinned,
                .evicted_blk_id = ev,
                .reason = .admitted,
            };
        }

        const rem = self.slots.len - self.pin_end;
        if (rem == 0) {
            // Fail-closed when only pinned sink slots exist: NEVER overwrite a pinned slot!
            return .{ .admitted = false, .reason = .pinned_only_cap };
        }

        if (self.config.policy == .recency_ring) {
            const s: u32 = @intCast(self.pin_end + ((blk_id - self.pin_end) % rem));
            const ev = try self.writeSlotInternal(s, blk_id, .recent, step_id, 0.0, 0, 0);
            return .{
                .admitted = true,
                .slot = s,
                .generation = self.generation,
                .role = .recent,
                .evicted_blk_id = ev,
                .reason = .admitted,
            };
        }

        // Stratified coverage & two-tier causal salience hybrid:
        const s_rec = self.config.budget.protected_recent_slots;
        const s_cov = self.config.budget.coverage_backbone_slots;
        const s_flex = self.config.budget.flexible_salience_slots;
        const counts = self.countNonPinnedByRole();

        // Case 1: Empty non-pinned slot available — zero eviction, zero copy.
        if (counts.first_empty) |empty_slot| {
            if (s_rec > 0) {
                if (counts.recent >= s_rec) {
                    if (self.findOldestRecentSlot()) |aged_slot| {
                        const aged_sal = self.effectiveSalience(aged_slot, step_id);
                        const aged_blk: usize = @intCast(self.slots[aged_slot].blk_id);
                        if (self.config.policy.usesSalienceTier() and
                            counts.salience < s_flex and
                            (aged_sal >= self.config.salience_admit_threshold or counts.coverage >= s_cov))
                        {
                            self.slots[aged_slot].role = .salience;
                        } else if (counts.coverage < s_cov) {
                            self.slots[aged_slot].role = .coverage;
                            self.slots[aged_slot].stratum = self.computeStratum(aged_blk, self.max_ingested_blk);
                        } else {
                            self.slots[aged_slot].role = .salience;
                        }
                    }
                }
                const ev = try self.writeSlotInternal(empty_slot, blk_id, .recent, step_id, 0.0, 0, 0);
                return .{
                    .admitted = true,
                    .slot = empty_slot,
                    .generation = self.generation,
                    .role = .recent,
                    .evicted_blk_id = ev,
                    .reason = .admitted,
                };
            } else {
                const role: SlotRole = if (counts.coverage < s_cov) .coverage else .salience;
                const stratum: u8 = if (role == .coverage) self.computeStratum(blk_id, self.max_ingested_blk) else 0;
                const ev = try self.writeSlotInternal(empty_slot, blk_id, role, step_id, 0.0, 0, stratum);
                return .{
                    .admitted = true,
                    .slot = empty_slot,
                    .generation = self.generation,
                    .role = role,
                    .evicted_blk_id = ev,
                    .reason = .admitted,
                };
            }
        }

        // Case 2: All non-pinned slots full — choose exactly one non-pinned victim slot.
        if (s_rec == 0) {
            // Without a recent buffer, incoming block competes directly for coverage backbone.
            if (s_cov > 0) {
                const victim_opt = try self.selectLogAgeCoverageVictim(null, blk_id, self.max_ingested_blk);
                if (victim_opt) |victim_slot| {
                    const stratum = self.computeStratum(blk_id, self.max_ingested_blk);
                    const ev = try self.writeSlotInternal(victim_slot, blk_id, .coverage, step_id, 0.0, 0, stratum);
                    return .{
                        .admitted = true,
                        .slot = victim_slot,
                        .generation = self.generation,
                        .role = .coverage,
                        .evicted_blk_id = ev,
                        .reason = .admitted,
                    };
                }
            }
            return .{ .admitted = false, .reason = .rejected_by_policy };
        }

        // Standard full-cache path (`s_rec > 0`): oldest `.recent` block ages out and competes
        // in-place (0 KV copies) for flexible salience and/or stratified coverage backbone.
        const aged_slot = self.findOldestRecentSlot() orelse return error.InvalidBudgetPartition;
        var comp_slot: u32 = aged_slot;

        // Step A: Flexible causal salience competition (if enabled).
        if (self.config.policy.usesSalienceTier() and s_flex > 0) {
            if (self.findLowestSalienceSlot(step_id)) |worst_sal_slot| {
                const comp_sal = self.effectiveSalience(comp_slot, step_id);
                const worst_sal = self.effectiveSalience(worst_sal_slot, step_id);
                if (comp_sal >= self.config.salience_admit_threshold and
                    comp_sal > worst_sal + self.config.salience_evict_margin)
                {
                    self.slots[comp_slot].role = .salience;
                    comp_slot = worst_sal_slot;
                }
            }
        }

        // Step B: Stratified long-range coverage backbone competition.
        if (s_cov > 0) {
            const comp_blk: usize = @intCast(self.slots[comp_slot].blk_id);
            const cov_victim = (try self.selectLogAgeCoverageVictim(comp_slot, comp_blk, self.max_ingested_blk)).?;
            if (cov_victim != comp_slot) {
                self.slots[comp_slot].role = .coverage;
                self.slots[comp_slot].stratum = self.computeStratum(comp_blk, self.max_ingested_blk);
                comp_slot = cov_victim;

                // Rescue check: if a displaced coverage block accrued high causal salience while
                // residing in coverage, allow it to claim a flexible salience slot over a cold entry.
                if (self.config.policy.usesSalienceTier() and s_flex > 0) {
                    if (self.findLowestSalienceSlot(step_id)) |worst_sal_slot| {
                        const resc_sal = self.effectiveSalience(comp_slot, step_id);
                        const worst_sal = self.effectiveSalience(worst_sal_slot, step_id);
                        if (resc_sal >= self.config.salience_admit_threshold and
                            resc_sal > worst_sal + self.config.salience_evict_margin)
                        {
                            self.slots[comp_slot].role = .salience;
                            comp_slot = worst_sal_slot;
                        }
                    }
                }
            }
        }

        // Step C: Evict `comp_slot` and write incoming `blk_id` directly into `comp_slot` as `.recent`.
        if (self.p8) |p| {
            const alternate = try p.chooseVictim(self, comp_slot, step_id);
            if (alternate != comp_slot) {
                const role = self.slots[alternate].role;
                self.slots[comp_slot].role = role;
                self.slots[comp_slot].stratum = if (role == .coverage)
                    self.computeStratum(@intCast(self.slots[comp_slot].blk_id), self.max_ingested_blk)
                else
                    0;
                comp_slot = alternate;
            }
        }
        std.debug.assert(comp_slot >= self.pin_end);
        const ev = try self.writeSlotInternal(comp_slot, blk_id, .recent, step_id, 0.0, 0, 0);
        return .{
            .admitted = true,
            .slot = comp_slot,
            .generation = self.generation,
            .role = .recent,
            .evicted_blk_id = ev,
            .reason = .admitted,
        };
    }

    pub fn telemetry(self: *const BoundedHistoricalCache) CacheTelemetry {
        var pinned_n: usize = 0;
        var recent_n: usize = 0;
        var cov_n: usize = 0;
        var sal_n: usize = 0;
        for (self.slots) |e| {
            if (e.blk_id < 0) continue;
            switch (e.role) {
                .pinned => pinned_n += 1,
                .recent => recent_n += 1,
                .coverage => cov_n += 1,
                .salience => sal_n += 1,
                .empty => {},
            }
        }
        return .{
            .total_slots = self.config.budget.total_slots,
            .used_slots = self.used_slots,
            .pinned_resident = pinned_n,
            .recent_resident = recent_n,
            .coverage_resident = cov_n,
            .salience_resident = sal_n,
            .epoch = self.epoch,
            .generation = self.generation,
            .eviction_count = self.eviction_count,
            .stale_commit_rejections = self.stale_commit_rejections,
            .miss_salience_events = self.miss_salience_events,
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

    pub fn captureSnapshot(self: *const BoundedHistoricalCache, allocator: std.mem.Allocator) CacheP6Error!Snapshot {
        const copy: []SlotMeta = if (self.slots.len == 0) &.{} else try allocator.dupe(SlotMeta, self.slots);
        errdefer if (copy.len > 0) allocator.free(copy);
        return .{
            .allocator = allocator,
            .p8 = if (self.p8) |p| try p.snapshot(allocator) else null,
            .policy = self.config.policy,
            .total_slots = self.config.budget.total_slots,
            .epoch = self.epoch,
            .generation = self.generation,
            .current_step = self.current_step,
            .has_ingested = self.has_ingested,
            .max_ingested_blk = self.max_ingested_blk,
            .used_slots = self.used_slots,
            .eviction_count = self.eviction_count,
            .stale_commit_rejections = self.stale_commit_rejections,
            .miss_salience_events = self.miss_salience_events,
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
            .slots = copy,
        };
    }

    pub fn restoreSnapshot(self: *BoundedHistoricalCache, snap: *const Snapshot) CacheP6Error!void {
        if ((self.p8 == null) != (snap.p8 == null)) return error.SnapshotMismatch;
        if (self.p8) |p| {
            if (!p.compatible(&snap.p8.?)) return error.SnapshotMismatch;
        }
        if (snap.total_slots != self.config.budget.total_slots or snap.policy != self.config.policy) {
            return error.SnapshotMismatch;
        }
        self.blk_to_slot.clearRetainingCapacity();
        if (self.slots.len > 0) {
            @memcpy(self.slots, snap.slots);
            for (self.slots, 0..) |e, s| {
                if (e.blk_id >= 0) {
                    try self.blk_to_slot.put(self.allocator, @intCast(e.blk_id), @intCast(s));
                }
            }
        }
        // Increment epoch so any pending writes from the rolled-back timeline are strictly rejected.
        self.epoch +%= 1;
        if (self.epoch == 0) self.epoch = 1;
        self.generation = snap.generation;
        self.current_step = snap.current_step;
        self.has_ingested = snap.has_ingested;
        self.max_ingested_blk = snap.max_ingested_blk;
        self.used_slots = snap.used_slots;
        self.eviction_count = snap.eviction_count;
        self.stale_commit_rejections = snap.stale_commit_rejections;
        self.miss_salience_events = snap.miss_salience_events;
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
        if (self.p8) |p| p.restore(&snap.p8.?);
    }
};

// ============================================================================
// Exact One-Softmax Partition & Numerical Error Auditor (`OneSoftmaxPartitionAudit`)
// ============================================================================

pub const BgNodeSpan = struct {
    node_id: u32,
    level: u8,
    blk_start: usize,
    blk_count: usize,
    log_weight: f64 = 0.0,
};

pub const PartitionSpec = struct {
    /// Query token position `t`; causal domain is `A_t = [0, t + 1)`.
    query_pos: usize,
    /// Block size `B` in tokens (e.g. `16`).
    block_size: usize,
    /// Completed eligible historical blocks `[0, elig_blocks)`.
    elig_blocks: usize,
    /// Explicit prefix sink span `P_t = [0, prefix_tokens)`.
    prefix_tokens: usize = 0,
    /// Local SWA + bridge exact span `L_t = [local_start, query_pos + 1)`.
    local_start: usize,
    /// Optional router-requested candidate blocks (for demotion consistency accounting).
    selected_candidate_blocks: []const u32 = &.{},
    /// Exact resident selected blocks `E` (must be excluded from `O`).
    resident_exact_blocks: []const u32 = &.{},
    /// Selected blocks that missed cache and were demoted to background `O`
    /// (must NEVER appear in `E` and MUST appear ONCE in `O`).
    demoted_miss_blocks: []const u32 = &.{},
    /// Background summary nodes `O` covering unrefined historical spans.
    bg_nodes: []const BgNodeSpan = &.{},
};

pub const PartitionAuditReport = struct {
    valid: bool = false,
    n_causal_tokens: usize = 0,
    prefix_tokens: usize = 0,
    local_tokens: usize = 0,
    exact_recall_tokens: usize = 0,
    bg_summary_tokens: usize = 0,
    future_token_violations: usize = 0,
    duplicate_tokens: usize = 0,
    missing_tokens: usize = 0,
    resident_in_bg_violations: usize = 0,
    demoted_in_exact_violations: usize = 0,
    demoted_missing_bg_violations: usize = 0,
    exact_duplicate_blocks: usize = 0,
    bg_overlap_nodes: usize = 0,
};

pub const BgNodeSummary = struct {
    span: BgNodeSpan,
    a_hat: f64,
    v_hat: []const f64,
};

pub const ExactNodeAggregate = struct {
    allocator: std.mem.Allocator,
    a_val: f64,
    v_val: []f64,

    pub fn deinit(self: *ExactNodeAggregate) void {
        if (self.v_val.len > 0) self.allocator.free(self.v_val);
        self.v_val = &.{};
    }
};

pub const OneSoftmaxNumericalReport = struct {
    allocator: std.mem.Allocator,
    partition: PartitionAuditReport,
    log_z_exact: f64,
    log_z_hat: f64,
    delta_log_z: f64,
    common_shift: f64,
    z_shifted: f64,
    z_hat_shifted: f64,
    delta_z_shifted: f64,
    delta_n_l2_shifted: f64,
    o_l2: f64,
    actual_output_l2_err: f64,
    output_error_bound: f64,
    bound_holds: bool,
    max_abs_output_err: f64,
    output_exact: []f64,
    output_hat: []f64,

    pub fn deinit(self: *OneSoftmaxNumericalReport) void {
        if (self.output_exact.len > 0) self.allocator.free(self.output_exact);
        if (self.output_hat.len > 0) self.allocator.free(self.output_hat);
        self.output_exact = &.{};
        self.output_hat = &.{};
    }
};

fn sliceContainsU32(haystack: []const u32, needle: u32) bool {
    for (haystack) |v| {
        if (v == needle) return true;
    }
    return false;
}

fn anyInRangeU32(items: []const u32, lo: usize, hi: usize) bool {
    for (items) |v| {
        if (v >= lo and v < hi) return true;
    }
    return false;
}

/// Builds a strictly disjoint hierarchical background node list `O` (`L0` / `L1` / `L2`, fanout `16`)
/// covering `[0, elig_blocks) \ (prefix_blocks U resident_exact_blocks)`.
/// Any demoted miss block NOT in `resident_exact_blocks` is automatically covered ONCE in `O`.
pub fn buildDisjointBgNodes(
    allocator: std.mem.Allocator,
    elig_blocks: usize,
    prefix_blocks: usize,
    resident_exact_blocks: []const u32,
    block_size: usize,
    use_l1: bool,
    use_l2: bool,
    l1_base: usize,
    l2_base: usize,
) CacheP6Error![]BgNodeSpan {
    if (block_size == 0) return error.InvalidConfig;
    var nodes: std.ArrayList(BgNodeSpan) = .empty;
    errdefer nodes.deinit(allocator);
    if (elig_blocks == 0 or prefix_blocks >= elig_blocks) return try nodes.toOwnedSlice(allocator);

    const log_l0 = @log(@as(f64, @floatFromInt(block_size)));
    const log_l1 = @log(@as(f64, @floatFromInt(block_size * BG_TREE_FANOUT)));
    const log_l2 = @log(@as(f64, @floatFromInt(block_size * BG_TREE_FANOUT * BG_TREE_FANOUT)));

    const l2_span: usize = BG_TREE_FANOUT * BG_TREE_FANOUT;
    const n_l2 = (elig_blocks + l2_span - 1) / l2_span;

    for (0..n_l2) |g| {
        const g_lo = g * l2_span;
        const g_hi = g_lo + l2_span;
        if (g_hi <= prefix_blocks) continue;
        const g_full = (g_hi <= elig_blocks) and (g_lo >= prefix_blocks);
        if (use_l2 and g_full and !anyInRangeU32(resident_exact_blocks, g_lo, g_hi)) {
            try nodes.append(allocator, .{
                .node_id = @intCast(l2_base + g),
                .level = 2,
                .blk_start = g_lo,
                .blk_count = l2_span,
                .log_weight = log_l2,
            });
            continue;
        }
        for (0..BG_TREE_FANOUT) |sub_p| {
            const p = g * BG_TREE_FANOUT + sub_p;
            const p_lo = p * BG_TREE_FANOUT;
            if (p_lo >= elig_blocks) break;
            const p_hi = p_lo + BG_TREE_FANOUT;
            if (p_hi <= prefix_blocks) continue;
            const p_full = (p_hi <= elig_blocks) and (p_lo >= prefix_blocks);
            if (use_l1 and p_full and !anyInRangeU32(resident_exact_blocks, p_lo, p_hi)) {
                try nodes.append(allocator, .{
                    .node_id = @intCast(l1_base + p),
                    .level = 1,
                    .blk_start = p_lo,
                    .blk_count = BG_TREE_FANOUT,
                    .log_weight = log_l1,
                });
                continue;
            }
            const b_lo = @max(p_lo, prefix_blocks);
            const b_hi = @min(p_hi, elig_blocks);
            for (b_lo..b_hi) |b| {
                if (sliceContainsU32(resident_exact_blocks, @intCast(b))) continue;
                try nodes.append(allocator, .{
                    .node_id = @intCast(b),
                    .level = 0,
                    .blk_start = b,
                    .blk_count = 1,
                    .log_weight = log_l0,
                });
            }
        }
    }
    return try nodes.toOwnedSlice(allocator);
}

pub const OneSoftmaxPartitionAudit = struct {
    const SRC_PREFIX: u8 = 1 << 0;
    const SRC_LOCAL: u8 = 1 << 1;
    const SRC_EXACT: u8 = 1 << 2;
    const SRC_BG: u8 = 1 << 3;

    /// Audits that `P_t`, `L_t`, exact resident selected `E`, and background summary nodes `O`
    /// form a strictly disjoint causal partition of `A_t = [0, query_pos + 1)`.
    pub fn auditPartition(allocator: std.mem.Allocator, spec: PartitionSpec) CacheP6Error!PartitionAuditReport {
        if (spec.block_size == 0) return error.InvalidConfig;
        const n_causal = spec.query_pos + 1;
        var report = PartitionAuditReport{
            .n_causal_tokens = n_causal,
        };

        const cov_count = try allocator.alloc(u32, n_causal);
        defer allocator.free(cov_count);
        @memset(cov_count, 0);

        const cov_src = try allocator.alloc(u8, n_causal);
        defer allocator.free(cov_src);
        @memset(cov_src, 0);

        const bg_cov = try allocator.alloc(u32, n_causal);
        defer allocator.free(bg_cov);
        @memset(bg_cov, 0);

        // 1. Prefix span P_t = [0, prefix_tokens).
        if (spec.prefix_tokens > n_causal) {
            report.future_token_violations += spec.prefix_tokens - n_causal;
        }
        const p_end = @min(spec.prefix_tokens, n_causal);
        report.prefix_tokens = p_end;
        for (0..p_end) |j| {
            cov_count[j] += 1;
            cov_src[j] |= SRC_PREFIX;
        }

        // 2. Local exact span L_t = [local_start, n_causal).
        if (spec.local_start > n_causal) {
            report.future_token_violations += spec.local_start - n_causal;
        } else {
            report.local_tokens = n_causal - spec.local_start;
            for (spec.local_start..n_causal) |j| {
                cov_count[j] += 1;
                cov_src[j] |= SRC_LOCAL;
            }
        }

        // Check elig_blocks causal bound.
        const elig_tok_end = std.math.mul(usize, spec.elig_blocks, spec.block_size) catch return error.Overflow;
        if (elig_tok_end > n_causal) {
            report.future_token_violations += elig_tok_end - n_causal;
        }

        // 3. Exact resident selected blocks E.
        var seen_exact: std.AutoHashMapUnmanaged(u32, void) = .empty;
        defer seen_exact.deinit(allocator);

        for (spec.resident_exact_blocks) |blk_u32| {
            const gop = try seen_exact.getOrPut(allocator, blk_u32);
            if (gop.found_existing) {
                report.exact_duplicate_blocks += 1;
            }
            const b: usize = blk_u32;
            const tok_start = std.math.mul(usize, b, spec.block_size) catch return error.Overflow;
            const tok_end = std.math.add(usize, tok_start, spec.block_size) catch return error.Overflow;
            if (b >= spec.elig_blocks or tok_end > n_causal) {
                report.future_token_violations += if (tok_end > n_causal) tok_end - @min(tok_start, n_causal) else spec.block_size;
            }
            const clamp_end = @min(tok_end, n_causal);
            if (tok_start < clamp_end) {
                report.exact_recall_tokens += clamp_end - tok_start;
                for (tok_start..clamp_end) |j| {
                    cov_count[j] += 1;
                    cov_src[j] |= SRC_EXACT;
                }
            }
        }

        // 4. Background summary nodes O.
        for (spec.bg_nodes) |node| {
            if (node.blk_count == 0) {
                report.bg_overlap_nodes += 1;
                continue;
            }
            const blk_end = std.math.add(usize, node.blk_start, node.blk_count) catch return error.Overflow;
            const tok_start = std.math.mul(usize, node.blk_start, spec.block_size) catch return error.Overflow;
            const tok_end = std.math.mul(usize, blk_end, spec.block_size) catch return error.Overflow;
            if (blk_end > spec.elig_blocks or tok_end > n_causal) {
                report.future_token_violations += if (tok_end > n_causal) tok_end - @min(tok_start, n_causal) else (blk_end - @min(node.blk_start, spec.elig_blocks)) * spec.block_size;
            }
            const clamp_end = @min(tok_end, n_causal);
            var node_overlapped = false;
            if (tok_start < clamp_end) {
                report.bg_summary_tokens += clamp_end - tok_start;
                for (tok_start..clamp_end) |j| {
                    if (bg_cov[j] > 0) node_overlapped = true;
                    bg_cov[j] += 1;
                    cov_count[j] += 1;
                    cov_src[j] |= SRC_BG;
                }
            }
            if (node_overlapped) report.bg_overlap_nodes += 1;
        }

        // 5. Verify resident selected blocks E are strictly excluded from O.
        for (spec.resident_exact_blocks) |blk_u32| {
            const tok_start = std.math.mul(usize, blk_u32, spec.block_size) catch continue;
            const tok_end_raw = std.math.add(usize, tok_start, spec.block_size) catch n_causal;
            const tok_end = @min(tok_end_raw, n_causal);
            if (tok_start < tok_end) {
                var in_bg = false;
                for (tok_start..tok_end) |j| {
                    if (bg_cov[j] > 0) {
                        in_bg = true;
                        break;
                    }
                }
                if (in_bg) report.resident_in_bg_violations += 1;
            }
        }

        // 6. Verify demoted miss blocks NEVER appear in E and appear ONCE in O (outside P_t U L_t).
        for (spec.demoted_miss_blocks) |blk_u32| {
            if (seen_exact.contains(blk_u32)) {
                report.demoted_in_exact_violations += 1;
            }
            const b: usize = blk_u32;
            const tok_start = std.math.mul(usize, b, spec.block_size) catch {
                report.future_token_violations += spec.block_size;
                continue;
            };
            const tok_end = std.math.add(usize, tok_start, spec.block_size) catch {
                report.future_token_violations += spec.block_size;
                continue;
            };
            if (b >= spec.elig_blocks or tok_end > n_causal) {
                report.future_token_violations += spec.block_size;
                continue;
            }
            var miss_or_dup_in_bg = false;
            for (tok_start..tok_end) |j| {
                const in_prefix_or_local = (cov_src[j] & (SRC_PREFIX | SRC_LOCAL)) != 0;
                if (in_prefix_or_local) continue;
                if (bg_cov[j] != 1) {
                    miss_or_dup_in_bg = true;
                    break;
                }
            }
            if (miss_or_dup_in_bg) report.demoted_missing_bg_violations += 1;
        }

        // 7. Verify selected_candidate_blocks (if supplied) map cleanly to E or demoted_miss_blocks.
        for (spec.selected_candidate_blocks) |cand| {
            const in_e = seen_exact.contains(cand);
            const in_d = sliceContainsU32(spec.demoted_miss_blocks, cand);
            if (in_e and in_d) {
                report.demoted_in_exact_violations += 1;
            } else if (!in_e and !in_d) {
                report.demoted_missing_bg_violations += 1;
            }
        }

        // 8. Token-level exactness across A_t = [0, n_causal).
        for (0..n_causal) |j| {
            if (cov_count[j] == 0) {
                report.missing_tokens += 1;
            } else if (cov_count[j] > 1) {
                report.duplicate_tokens += 1;
            }
        }

        report.valid = (report.future_token_violations == 0 and
            report.duplicate_tokens == 0 and
            report.missing_tokens == 0 and
            report.resident_in_bg_violations == 0 and
            report.demoted_in_exact_violations == 0 and
            report.demoted_missing_bg_violations == 0 and
            report.exact_duplicate_blocks == 0 and
            report.bg_overlap_nodes == 0);
        return report;
    }

    pub fn assertValidPartition(allocator: std.mem.Allocator, spec: PartitionSpec) CacheP6Error!PartitionAuditReport {
        const rep = try auditPartition(allocator, spec);
        if (rep.valid) return rep;
        if (rep.future_token_violations > 0) return error.FutureTokenAdmitted;
        if (rep.resident_in_bg_violations > 0) return error.ResidentInBackground;
        if (rep.demoted_in_exact_violations > 0) return error.DemotedInExact;
        if (rep.demoted_missing_bg_violations > 0) return error.DemotedMissingInBackground;
        if (rep.duplicate_tokens > 0 or rep.exact_duplicate_blocks > 0 or rep.bg_overlap_nodes > 0) return error.DuplicateCoverage;
        if (rep.missing_tokens > 0) return error.MissingCoverage;
        return error.InvalidPartition;
    }

    /// Computes dense exact node aggregate `(a_u*, v_u*)` for token span `[span_start, span_end)`:
    ///   `a_u* = logsumexp_{j in I_u}(s_j)`,
    ///   `v_u* = sum_{j in I_u} softmax_{I_u}(s_j) * v_j`.
    pub fn computeExactNodeAggregate(
        allocator: std.mem.Allocator,
        q: []const f64,
        keys: []const f64,
        values: []const f64,
        span_start: usize,
        span_end: usize,
        head_dim: usize,
        scale: f64,
    ) CacheP6Error!ExactNodeAggregate {
        if (head_dim == 0 or span_start >= span_end or q.len != head_dim) return error.ShapeMismatch;
        if (keys.len < span_end * head_dim or values.len < span_end * head_dim) return error.ShapeMismatch;
        if (!std.math.isFinite(scale)) return error.NonFiniteValue;

        var m_max: f64 = -std.math.inf(f64);
        for (span_start..span_end) |j| {
            var dot: f64 = 0.0;
            const row = keys[j * head_dim ..][0..head_dim];
            for (0..head_dim) |d| dot += q[d] * row[d];
            const s = dot * scale;
            if (!std.math.isFinite(s)) return error.NonFiniteValue;
            if (s > m_max) m_max = s;
        }

        const v_out = try allocator.alloc(f64, head_dim);
        errdefer allocator.free(v_out);
        @memset(v_out, 0.0);

        var z_sum: f64 = 0.0;
        for (span_start..span_end) |j| {
            var dot: f64 = 0.0;
            const k_row = keys[j * head_dim ..][0..head_dim];
            for (0..head_dim) |d| dot += q[d] * k_row[d];
            const w = @exp(dot * scale - m_max);
            z_sum += w;
            const v_row = values[j * head_dim ..][0..head_dim];
            for (0..head_dim) |d| v_out[d] += w * v_row[d];
        }
        if (!(z_sum > 0.0) or !std.math.isFinite(z_sum)) return error.NonFiniteValue;
        const inv_z = 1.0 / z_sum;
        for (0..head_dim) |d| v_out[d] *= inv_z;

        return .{
            .allocator = allocator,
            .a_val = m_max + @log(z_sum),
            .v_val = v_out,
        };
    }

    /// Computes standard mean-key / mean-value background summary `(log(|I_u|) + scale * (q . k_bar), v_bar)`.
    pub fn computeMeanKeyNodeSummary(
        allocator: std.mem.Allocator,
        q: []const f64,
        keys: []const f64,
        values: []const f64,
        span_start: usize,
        span_end: usize,
        head_dim: usize,
        scale: f64,
    ) CacheP6Error!ExactNodeAggregate {
        if (head_dim == 0 or span_start >= span_end or q.len != head_dim) return error.ShapeMismatch;
        if (keys.len < span_end * head_dim or values.len < span_end * head_dim) return error.ShapeMismatch;
        if (!std.math.isFinite(scale)) return error.NonFiniteValue;

        const n_span = span_end - span_start;
        const inv_n = 1.0 / @as(f64, @floatFromInt(n_span));

        const v_bar = try allocator.alloc(f64, head_dim);
        errdefer allocator.free(v_bar);
        @memset(v_bar, 0.0);

        var dot_sum: f64 = 0.0;
        for (span_start..span_end) |j| {
            const k_row = keys[j * head_dim ..][0..head_dim];
            const v_row = values[j * head_dim ..][0..head_dim];
            for (0..head_dim) |d| {
                dot_sum += q[d] * k_row[d];
                v_bar[d] += v_row[d];
            }
        }
        for (0..head_dim) |d| v_bar[d] *= inv_n;
        const a_hat = @log(@as(f64, @floatFromInt(n_span))) + (dot_sum * inv_n) * scale;
        if (!std.math.isFinite(a_hat)) return error.NonFiniteValue;

        return .{
            .allocator = allocator,
            .a_val = a_hat,
            .v_val = v_bar,
        };
    }

    /// Evaluates exact FP64 one-softmax attention vs dense reference, computing:
    /// - `delta_log_z = log Z_hat - log Z`,
    /// - numerator perturbation `||delta N||_2`,
    /// - exact output error bound `(||delta N||_2 + ||o||_2 * |delta Z|) / (Z + delta Z)`,
    /// with full shift stability across extreme logits.
    pub fn evaluateNumericalError(
        allocator: std.mem.Allocator,
        spec: PartitionSpec,
        q: []const f64,
        keys: []const f64,
        values: []const f64,
        head_dim: usize,
        scale: f64,
        bg_summaries: []const BgNodeSummary,
    ) CacheP6Error!OneSoftmaxNumericalReport {
        const part = try assertValidPartition(allocator, spec);
        const n_causal = spec.query_pos + 1;
        if (head_dim == 0 or q.len != head_dim) return error.ShapeMismatch;
        if (keys.len < n_causal * head_dim or values.len < n_causal * head_dim) return error.ShapeMismatch;
        if (bg_summaries.len != spec.bg_nodes.len) return error.ShapeMismatch;
        if (!std.math.isFinite(scale)) return error.NonFiniteValue;

        for (bg_summaries, 0..) |bs, i| {
            const sp = spec.bg_nodes[i];
            if (bs.span.blk_start != sp.blk_start or bs.span.blk_count != sp.blk_count or bs.v_hat.len != head_dim) {
                return error.ShapeMismatch;
            }
            if (!std.math.isFinite(bs.a_hat)) return error.NonFiniteValue;
            for (bs.v_hat) |vv| {
                if (!std.math.isFinite(vv)) return error.NonFiniteValue;
            }
        }

        // Compute exact token logits s_j = scale * (q . k_j) for j in [0, n_causal).
        const logits = try allocator.alloc(f64, n_causal);
        defer allocator.free(logits);
        var m_exact: f64 = -std.math.inf(f64);
        for (0..n_causal) |j| {
            var dot: f64 = 0.0;
            const k_row = keys[j * head_dim ..][0..head_dim];
            for (0..head_dim) |d| dot += q[d] * k_row[d];
            const s = dot * scale;
            if (!std.math.isFinite(s)) return error.NonFiniteValue;
            logits[j] = s;
            if (s > m_exact) m_exact = s;
        }

        // Exact dense reference (o_exact, log_z_exact) under m_exact.
        const out_exact = try allocator.alloc(f64, head_dim);
        errdefer allocator.free(out_exact);
        @memset(out_exact, 0.0);

        var z_exact_m: f64 = 0.0;
        for (0..n_causal) |j| {
            const w = @exp(logits[j] - m_exact);
            z_exact_m += w;
            const v_row = values[j * head_dim ..][0..head_dim];
            for (0..head_dim) |d| out_exact[d] += w * v_row[d];
        }
        if (!(z_exact_m > 0.0) or !std.math.isFinite(z_exact_m)) return error.NonFiniteValue;
        for (0..head_dim) |d| out_exact[d] /= z_exact_m;
        const log_z_exact = m_exact + @log(z_exact_m);

        // Identify exact-token membership S_exact = A_t \ (union of bg spans).
        const in_bg = try allocator.alloc(bool, n_causal);
        defer allocator.free(in_bg);
        @memset(in_bg, false);
        for (spec.bg_nodes) |node| {
            const s0 = node.blk_start * spec.block_size;
            const s1 = (node.blk_start + node.blk_count) * spec.block_size;
            for (s0..s1) |j| in_bg[j] = true;
        }

        // Determine m_approx across S_exact U O.
        var m_approx: f64 = -std.math.inf(f64);
        for (0..n_causal) |j| {
            if (!in_bg[j] and logits[j] > m_approx) m_approx = logits[j];
        }
        for (bg_summaries) |bs| {
            if (bs.a_hat > m_approx) m_approx = bs.a_hat;
        }
        if (!std.math.isFinite(m_approx)) return error.NonFiniteValue;

        // One-softmax output (out_hat, log_z_hat) under m_approx.
        const out_hat = try allocator.alloc(f64, head_dim);
        errdefer allocator.free(out_hat);
        @memset(out_hat, 0.0);

        var z_hat_m: f64 = 0.0;
        for (0..n_causal) |j| {
            if (in_bg[j]) continue;
            const w = @exp(logits[j] - m_approx);
            z_hat_m += w;
            const v_row = values[j * head_dim ..][0..head_dim];
            for (0..head_dim) |d| out_hat[d] += w * v_row[d];
        }
        for (bg_summaries) |bs| {
            const w = @exp(bs.a_hat - m_approx);
            z_hat_m += w;
            for (0..head_dim) |d| out_hat[d] += w * bs.v_hat[d];
        }
        if (!(z_hat_m > 0.0) or !std.math.isFinite(z_hat_m)) return error.NonFiniteValue;
        for (0..head_dim) |d| out_hat[d] /= z_hat_m;
        const log_z_hat = m_approx + @log(z_hat_m);
        const delta_log_z = log_z_hat - log_z_exact;

        // Compute ||o||_2 and actual ||o_hat - o||_2.
        var o_sq: f64 = 0.0;
        var err_sq: f64 = 0.0;
        var max_abs_err: f64 = 0.0;
        for (0..head_dim) |d| {
            o_sq += out_exact[d] * out_exact[d];
            const diff = out_hat[d] - out_exact[d];
            err_sq += diff * diff;
            const ad = @abs(diff);
            if (ad > max_abs_err) max_abs_err = ad;
        }
        const o_l2 = @sqrt(o_sq);
        const actual_err = @sqrt(err_sq);

        // Compute exact shift-stabilized perturbation (delta_Z, ||delta_N||_2) over background nodes O.
        // Using common_shift M = max(m_exact, m_approx): exact tokens in S_exact cancel identically to 0!
        const common_shift = @max(m_exact, m_approx);
        const shift_gap = @abs(m_approx - m_exact);

        var z_shifted: f64 = 0.0;
        var z_hat_shifted: f64 = 0.0;
        var delta_z_shifted: f64 = 0.0;
        var delta_n_l2_shifted: f64 = 0.0;
        var bound: f64 = 0.0;

        if (shift_gap <= 600.0) {
            // Direct node-level perturbation accumulation (zero cancellation on S_exact).
            z_shifted = z_exact_m * @exp(m_exact - common_shift);
            z_hat_shifted = z_hat_m * @exp(m_approx - common_shift);

            const dn_vec = try allocator.alloc(f64, head_dim);
            defer allocator.free(dn_vec);
            @memset(dn_vec, 0.0);

            for (bg_summaries) |bs| {
                const w_hat = @exp(bs.a_hat - common_shift);
                var w_exact_span: f64 = 0.0;
                const s0 = bs.span.blk_start * spec.block_size;
                const s1 = (bs.span.blk_start + bs.span.blk_count) * spec.block_size;
                for (s0..s1) |j| {
                    const wj = @exp(logits[j] - common_shift);
                    w_exact_span += wj;
                    const v_row = values[j * head_dim ..][0..head_dim];
                    for (0..head_dim) |d| dn_vec[d] -= wj * v_row[d];
                }
                delta_z_shifted += (w_hat - w_exact_span);
                for (0..head_dim) |d| dn_vec[d] += w_hat * bs.v_hat[d];
            }

            var dn_sq: f64 = 0.0;
            for (0..head_dim) |d| dn_sq += dn_vec[d] * dn_vec[d];
            delta_n_l2_shifted = @sqrt(dn_sq);
            bound = (delta_n_l2_shifted + o_l2 * @abs(delta_z_shifted)) / z_hat_shifted;
        } else if (delta_log_z >= 0.0) {
            // Extreme positive mismatch (Z_hat >> Z): normalize directly by Z_hat so exponent stays <= 0.
            // Exact identity: delta_N / Z_hat = o_hat - exp(-delta_log_z) * o,
            //                 delta_Z / Z_hat = 1 - exp(-delta_log_z).
            const ratio_z_over_zhat = if (delta_log_z > 700.0) 0.0 else @exp(-delta_log_z);
            z_hat_shifted = 1.0;
            z_shifted = ratio_z_over_zhat;
            delta_z_shifted = 1.0 - ratio_z_over_zhat;
            var dn_sq: f64 = 0.0;
            for (0..head_dim) |d| {
                const dn_d = out_hat[d] - ratio_z_over_zhat * out_exact[d];
                dn_sq += dn_d * dn_d;
            }
            delta_n_l2_shifted = @sqrt(dn_sq);
            bound = delta_n_l2_shifted + o_l2 * @abs(delta_z_shifted);
        } else {
            // Extreme negative mismatch (Z >> Z_hat): normalize by Z so exponent stays <= 0.
            // Exact identity: delta_N / Z = exp(delta_log_z) * o_hat - o,
            //                 delta_Z / Z = exp(delta_log_z) - 1.
            const ratio_zhat_over_z = if (delta_log_z < -700.0) 0.0 else @exp(delta_log_z);
            z_shifted = 1.0;
            z_hat_shifted = ratio_zhat_over_z;
            delta_z_shifted = ratio_zhat_over_z - 1.0;
            var dn_sq: f64 = 0.0;
            for (0..head_dim) |d| {
                const dn_d = ratio_zhat_over_z * out_hat[d] - out_exact[d];
                dn_sq += dn_d * dn_d;
            }
            delta_n_l2_shifted = @sqrt(dn_sq);
            bound = if (ratio_zhat_over_z > 0.0)
                (delta_n_l2_shifted + o_l2 * @abs(delta_z_shifted)) / ratio_zhat_over_z
            else
                std.math.inf(f64);
        }

        const tol = 1.0e-12 * @max(1.0, o_l2);
        return .{
            .allocator = allocator,
            .partition = part,
            .log_z_exact = log_z_exact,
            .log_z_hat = log_z_hat,
            .delta_log_z = delta_log_z,
            .common_shift = common_shift,
            .z_shifted = z_shifted,
            .z_hat_shifted = z_hat_shifted,
            .delta_z_shifted = delta_z_shifted,
            .delta_n_l2_shifted = delta_n_l2_shifted,
            .o_l2 = o_l2,
            .actual_output_l2_err = actual_err,
            .output_error_bound = bound,
            .bound_holds = actual_err <= bound + tol,
            .max_abs_output_err = max_abs_err,
            .output_exact = out_exact,
            .output_hat = out_hat,
        };
    }

    /// Verifies the fundamental one-softmax exactness identity: when every background node `u in O`
    /// uses dense exact aggregation `(a_u*, v_u*)`, one-softmax reproduces exact dense attention to `<= 1e-12`.
    pub fn verifyExactNodeAggregationIdentity(
        allocator: std.mem.Allocator,
        spec: PartitionSpec,
        q: []const f64,
        keys: []const f64,
        values: []const f64,
        head_dim: usize,
        scale: f64,
    ) CacheP6Error!OneSoftmaxNumericalReport {
        const aggs = try allocator.alloc(ExactNodeAggregate, spec.bg_nodes.len);
        var built: usize = 0;
        errdefer {
            for (0..built) |i| aggs[i].deinit();
            allocator.free(aggs);
        }
        defer {
            for (0..built) |i| aggs[i].deinit();
            allocator.free(aggs);
        }

        const summaries = try allocator.alloc(BgNodeSummary, spec.bg_nodes.len);
        defer allocator.free(summaries);

        for (spec.bg_nodes, 0..) |node, i| {
            const s0 = node.blk_start * spec.block_size;
            const s1 = (node.blk_start + node.blk_count) * spec.block_size;
            aggs[i] = try computeExactNodeAggregate(allocator, q, keys, values, s0, s1, head_dim, scale);
            built += 1;
            summaries[i] = .{
                .span = node,
                .a_hat = aggs[i].a_val,
                .v_hat = aggs[i].v_val,
            };
        }

        return try evaluateNumericalError(allocator, spec, q, keys, values, head_dim, scale, summaries);
    }
};

// ============================================================================
// Controlled Replay Comparator (Equal-Cap Evaluation by Realized Mass & Span Delivery)
// ============================================================================

pub const ReplayStep = struct {
    step_id: u64,
    newly_completed_blk_begin: usize,
    newly_completed_blk_end: usize,
    current_blk: usize,
    /// Fixed router top-K selected blocks at `step_id`.
    routed_blocks: []const u32,
    /// True attention mass carried by each corresponding routed block.
    routed_block_masses: []const f64,
    /// Optional strictly causal query salience signal fed AFTER lookup (resident blocks only).
    /// When null, uses `routed_block_masses` strictly for resident blocks after lookup.
    causal_salience_signals: ?[]const f64 = null,
    /// Optional required needle/evidence span blocks that must ALL be resident for span delivery.
    required_blocks: []const u32 = &.{},
};

pub const ReplayConfig = struct {
    bytes_per_slot: u64 = QWEN38_27B_INT8_BYTES_PER_BLOCK,
    max_ctx_blocks: usize = 8192,
    pinned_sink_slots: usize = 1,
    swa_window_blocks: usize = 32,
    salience_gamma: f64 = 0.95,
    salience_eta: f64 = 1.0,
    salience_signal_max: f64 = 1.0,
    salience_max: f64 = 1.0e6,
    salience_admit_threshold: f64 = 1.0e-3,
    salience_evict_margin: f64 = 1.0e-6,
};

pub const ReplayPolicyReport = struct {
    policy: RetentionPolicy,
    cap_mib: u64,
    slot_cap: usize,
    budget: CacheBudget,
    total_lookups: u64 = 0,
    total_hits: u64 = 0,
    total_misses: u64 = 0,
    hit_rate: f64 = 0.0,
    total_routed_mass: f64 = 0.0,
    realized_block_mass: f64 = 0.0,
    realized_mass_fraction: f64 = 0.0,
    missed_demoted_mass: f64 = 0.0,
    required_block_checks: u64 = 0,
    required_block_hits: u64 = 0,
    required_block_delivery_rate: f64 = 0.0,
    required_span_steps: u64 = 0,
    required_span_all_delivered: u64 = 0,
    required_span_delivery_rate: f64 = 0.0,
    eviction_count: u64 = 0,
    pinned_violations: u64 = 0,
};

pub const CapComparisonRow = struct {
    cap_mib: u64,
    slot_cap: usize,
    recency_ring: ReplayPolicyReport,
    stratified_coverage: ReplayPolicyReport,
    causal_salience_hybrid: ReplayPolicyReport,
};

pub const ControlledReplayComparator = struct {
    /// Replays a fixed causal route trace under one `(policy, cap_mib)` pair.
    /// Strict causality: at each step `t`, newly completed blocks are ingested,
    /// then lookups evaluate realized block mass & required-span delivery,
    /// and ONLY AFTER lookup are causal salience signals applied to resident blocks (zero hidden replay).
    pub fn replayTraceForPolicy(
        allocator: std.mem.Allocator,
        trace: []const ReplayStep,
        policy: RetentionPolicy,
        cap_mib: u64,
        cfg: ReplayConfig,
    ) CacheP6Error!ReplayPolicyReport {
        const slot_cap = slotsForCapacityMib(cap_mib, cfg.bytes_per_slot, cfg.max_ctx_blocks);
        const budget = CacheBudget.autoPartition(
            policy,
            slot_cap,
            cfg.pinned_sink_slots,
            cfg.swa_window_blocks,
            cfg.bytes_per_slot,
        );
        var cache = try BoundedHistoricalCache.init(allocator, .{
            .policy = policy,
            .budget = budget,
            .salience_gamma = cfg.salience_gamma,
            .salience_eta = cfg.salience_eta,
            .salience_signal_max = cfg.salience_signal_max,
            .salience_max = cfg.salience_max,
            .salience_admit_threshold = cfg.salience_admit_threshold,
            .salience_evict_margin = cfg.salience_evict_margin,
        });
        defer cache.deinit();

        var report = ReplayPolicyReport{
            .policy = policy,
            .cap_mib = cap_mib,
            .slot_cap = slot_cap,
            .budget = budget,
        };

        for (trace) |step| {
            if (step.routed_blocks.len != step.routed_block_masses.len) return error.ShapeMismatch;
            if (step.causal_salience_signals) |sigs| {
                if (sigs.len != step.routed_blocks.len) return error.ShapeMismatch;
            }

            // 1. Ingest newly completed historical blocks at step_id.
            if (step.newly_completed_blk_end < step.newly_completed_blk_begin) return error.InvalidConfig;
            for (step.newly_completed_blk_begin..step.newly_completed_blk_end) |b| {
                _ = try cache.ingestBlock(b, step.step_id);
            }

            // 2. Verify pinned sink invariance after ingest.
            for (0..cache.pin_end) |pin_b| {
                if (cache.has_ingested and pin_b <= cache.max_ingested_blk) {
                    const lk = cache.lookup(pin_b);
                    if (!lk.hit or lk.slot == null or lk.slot.? != @as(u32, @intCast(pin_b))) {
                        report.pinned_violations += 1;
                    }
                }
            }

            // 3. Evaluate routed blocks strictly BEFORE salience update (realized mass + hits).
            for (step.routed_blocks, 0..) |blk_u32, i| {
                const mass = step.routed_block_masses[i];
                if (!std.math.isFinite(mass) or mass < 0.0) return error.InvalidConfig;
                const is_req = sliceContainsU32(step.required_blocks, blk_u32);
                const lk = cache.recordLookup(blk_u32, step.current_blk, is_req);
                report.total_routed_mass += mass;
                if (lk.hit) {
                    report.realized_block_mass += mass;
                } else {
                    report.missed_demoted_mass += mass;
                }
            }

            // 4. Evaluate required-span delivery (every block of required span must be resident).
            if (step.required_blocks.len > 0) {
                report.required_span_steps += 1;
                var all_delivered = true;
                for (step.required_blocks) |req_blk| {
                    report.required_block_checks += 1;
                    if (cache.lookup(req_blk).hit) {
                        report.required_block_hits += 1;
                    } else {
                        all_delivered = false;
                    }
                }
                if (all_delivered) {
                    report.required_span_all_delivered += 1;
                }
            }

            // 5. Post-lookup strictly causal salience updates (resident blocks only; 0 hidden replay).
            const sig_slice = step.causal_salience_signals orelse step.routed_block_masses;
            for (step.routed_blocks, 0..) |blk_u32, i| {
                if (!cache.has_ingested or blk_u32 > cache.max_ingested_blk) continue;
                _ = try cache.recordCausalSalience(step.step_id, blk_u32, sig_slice[i]);
            }
        }

        const tel = cache.telemetry();
        report.total_lookups = tel.total_lookups;
        report.total_hits = tel.total_hits;
        report.total_misses = tel.total_misses;
        report.hit_rate = tel.hitRate();
        report.eviction_count = tel.eviction_count;
        report.realized_mass_fraction = if (report.total_routed_mass > 0.0)
            report.realized_block_mass / report.total_routed_mass
        else
            0.0;
        report.required_block_delivery_rate = if (report.required_block_checks > 0)
            @as(f64, @floatFromInt(report.required_block_hits)) / @as(f64, @floatFromInt(report.required_block_checks))
        else
            0.0;
        report.required_span_delivery_rate = if (report.required_span_steps > 0)
            @as(f64, @floatFromInt(report.required_span_all_delivered)) / @as(f64, @floatFromInt(report.required_span_steps))
        else
            0.0;
        return report;
    }

    /// Evaluates `recency_ring`, `stratified_coverage`, and `causal_salience_hybrid` on the
    /// identical fixed route trace across equal capacity caps (e.g. `256 / 512 / 1024 MiB`).
    pub fn comparePoliciesAcrossCaps(
        allocator: std.mem.Allocator,
        trace: []const ReplayStep,
        cap_mibs: []const u64,
        cfg: ReplayConfig,
    ) CacheP6Error![]CapComparisonRow {
        const rows = try allocator.alloc(CapComparisonRow, cap_mibs.len);
        errdefer allocator.free(rows);

        for (cap_mibs, 0..) |cap_mib, i| {
            const r_rec = try replayTraceForPolicy(allocator, trace, .recency_ring, cap_mib, cfg);
            const r_cov = try replayTraceForPolicy(allocator, trace, .stratified_coverage, cap_mib, cfg);
            const r_hyb = try replayTraceForPolicy(allocator, trace, .causal_salience_hybrid, cap_mib, cfg);
            std.debug.assert(r_rec.slot_cap == r_cov.slot_cap and r_cov.slot_cap == r_hyb.slot_cap);
            rows[i] = .{
                .cap_mib = cap_mib,
                .slot_cap = r_rec.slot_cap,
                .recency_ring = r_rec,
                .stratified_coverage = r_cov,
                .causal_salience_hybrid = r_hyb,
            };
        }
        return rows;
    }
};
