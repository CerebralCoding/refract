const std = @import("std");
const c_abi = @import("c_abi.zig");
const device_mod = @import("device.zig");
const buffer_mod = @import("buffer.zig");
const photon_weights_mod = @import("photon_weights.zig");
const photon_runtime_mod = @import("photon_runtime.zig");

const Device = device_mod.Device;
const Buffer = buffer_mod.Buffer;
const MetalPhotonWeights = photon_weights_mod.MetalPhotonWeights;
const MetalSession = photon_runtime_mod.MetalSession;

pub const DEFAULT_POLL_CADENCE_MS: u32 = 20;
pub const MIN_POLL_CADENCE_MS: u32 = 1;
pub const MAX_POLL_CADENCE_MS: u32 = 1000;

/// macOS `NSProcessInfoThermalState` mapped to an ordered severity enum.
pub const ThermalState = enum(u8) {
    nominal = 0,
    fair = 1,
    serious = 2,
    critical = 3,
    unknown = 255,

    pub fn fromRaw(raw: u8) ThermalState {
        return switch (raw) {
            0 => .nominal,
            1 => .fair,
            2 => .serious,
            3 => .critical,
            else => .unknown,
        };
    }

    pub fn name(self: ThermalState) []const u8 {
        return switch (self) {
            .nominal => "nominal",
            .fair => "fair",
            .serious => "serious",
            .critical => "critical",
            .unknown => "unknown",
        };
    }

    fn severityRank(self: ThermalState) u8 {
        return switch (self) {
            .unknown => 0,
            .nominal => 1,
            .fair => 2,
            .serious => 3,
            .critical => 4,
        };
    }

    pub fn worst(a: ThermalState, b: ThermalState) ThermalState {
        return if (b.severityRank() > a.severityRank()) b else a;
    }
};

pub const OsLifetimePeakSource = enum(u8) {
    unavailable = 0,
    ledger_only = 1,
    rusage_only = 2,
    ledger_and_rusage = 3,

    pub fn name(self: OsLifetimePeakSource) []const u8 {
        return switch (self) {
            .unavailable => "unavailable",
            .ledger_only => "ledger_only",
            .rusage_only => "rusage_only",
            .ledger_and_rusage => "ledger_and_rusage",
        };
    }
};

/// Distinguishes whether a scope's physical-footprint high-water mark is backed by a
/// strictly advancing kernel lifetime watermark inside the scope, or is a sampled lower bound
/// (e.g. when shadowed by an earlier higher spike in the same process or when OS peak is unavailable).
pub const PeakBoundKind = enum(u8) {
    sampled_lower_bound = 0,
    os_lifetime_and_sampled = 1,

    pub fn name(self: PeakBoundKind) []const u8 {
        return switch (self) {
            .sampled_lower_bound => "sampled_lower_bound",
            .os_lifetime_and_sampled => "os_lifetime_and_sampled",
        };
    }
};

/// Explicit execution phase boundaries sampled BEFORE temporary allocations are freed.
pub const PhasePoint = enum(u8) {
    baseline = 0,
    post_load = 1,
    session_init = 2,
    prefill_alloc = 3,
    prefill_high_water_tile = 4,
    post_prefill_pre_release = 5,
    post_lower_encoder_release = 6,
    decode_sample = 7,
    post_append = 8,
    post_reset = 9,
    post_drain = 10,
    post_deinit = 11,

    pub fn name(self: PhasePoint) []const u8 {
        return switch (self) {
            .baseline => "baseline",
            .post_load => "post_load",
            .session_init => "session_init",
            .prefill_alloc => "prefill_alloc",
            .prefill_high_water_tile => "prefill_high_water_tile",
            .post_prefill_pre_release => "post_prefill_pre_release",
            .post_lower_encoder_release => "post_lower_encoder_release",
            .decode_sample => "decode_sample",
            .post_append => "post_append",
            .post_reset => "post_reset",
            .post_drain => "post_drain",
            .post_deinit => "post_deinit",
        };
    }

    pub fn isPrefillPhase(self: PhasePoint) bool {
        return self == .prefill_alloc or
            self == .prefill_high_water_tile or
            self == .post_prefill_pre_release;
    }
};

/// Domain (a) & (c): Process-scoped OS footprint/compression/swap + host-wide VM stats + thermal state.
/// Never summed with `MetalMemorySample` or `SubsystemBreakdown` on Apple Silicon UMA.
pub const OsMemorySample = struct {
    timestamp_ns: u64 = 0,

    // Process-scoped (`TASK_VM_INFO` + `proc_pid_rusage(RUSAGE_INFO_V4)`)
    proc_phys_footprint_bytes: u64 = 0,
    proc_os_lifetime_peak_bytes: ?u64 = null,
    proc_os_lifetime_peak_source: OsLifetimePeakSource = .unavailable,
    proc_ledger_phys_footprint_peak_bytes: u64 = 0,
    proc_rusage_lifetime_max_phys_footprint_bytes: u64 = 0,
    proc_rusage_interval_max_phys_footprint_bytes: u64 = 0,
    proc_resident_bytes: u64 = 0,
    proc_resident_peak_bytes: u64 = 0,
    proc_internal_bytes: u64 = 0,
    proc_external_bytes: u64 = 0,
    proc_reusable_bytes: u64 = 0,
    proc_compressed_bytes: u64 = 0,
    proc_compressed_peak_bytes: u64 = 0,
    proc_compressed_lifetime_bytes: u64 = 0,
    proc_swapins_bytes: u64 = 0,
    proc_swapins_valid: bool = false,
    proc_decompressions: u64 = 0,
    /// Kernel graphics ledger subset of `proc_phys_footprint_bytes` (informational; never summed).
    proc_graphics_footprint_bytes: u64 = 0,
    proc_graphics_footprint_compressed_bytes: u64 = 0,
    task_vm_valid: bool = false,
    rusage_valid: bool = false,

    // System-wide (`HOST_VM_INFO64`) — cumulative lifetime counters vs current gauges kept distinct.
    host_vm_valid: bool = false,
    host_page_size_bytes: u64 = 0,
    host_swapin_pages_cumulative: u64 = 0,
    host_swapout_pages_cumulative: u64 = 0,
    host_compressions_pages_cumulative: u64 = 0,
    host_decompressions_pages_cumulative: u64 = 0,
    host_compressor_pages_current: u64 = 0,
    host_uncompressed_in_compressor_pages_current: u64 = 0,
    host_swapped_pages_current: u64 = 0,
    host_free_pages_current: u64 = 0,
    host_wired_pages_current: u64 = 0,

    // `NSProcessInfo`
    system_physical_memory_bytes: u64 = 0,
    thermal_state: ThermalState = .unknown,
    low_power_mode: bool = false,

    pub fn fromC(raw: c_abi.HostMemorySnapshot) OsMemorySample {
        const phys: u64 = if (raw.task_vm_valid)
            raw.proc_phys_footprint_bytes
        else if (raw.rusage_valid)
            raw.proc_rusage_phys_footprint_bytes
        else
            0;

        const has_ledger = raw.ledger_phys_footprint_peak_valid and raw.proc_ledger_phys_footprint_peak_bytes > 0;
        const has_rusage = raw.rusage_valid and raw.proc_rusage_lifetime_max_phys_footprint_bytes > 0;
        const src: OsLifetimePeakSource = if (has_ledger and has_rusage)
            .ledger_and_rusage
        else if (has_ledger)
            .ledger_only
        else if (has_rusage)
            .rusage_only
        else
            .unavailable;

        const peak_opt: ?u64 = switch (src) {
            .unavailable => null,
            .ledger_only => raw.proc_ledger_phys_footprint_peak_bytes,
            .rusage_only => raw.proc_rusage_lifetime_max_phys_footprint_bytes,
            .ledger_and_rusage => @max(
                raw.proc_ledger_phys_footprint_peak_bytes,
                raw.proc_rusage_lifetime_max_phys_footprint_bytes,
            ),
        };

        return .{
            .timestamp_ns = raw.timestamp_ns,
            .proc_phys_footprint_bytes = phys,
            .proc_os_lifetime_peak_bytes = peak_opt,
            .proc_os_lifetime_peak_source = src,
            .proc_ledger_phys_footprint_peak_bytes = raw.proc_ledger_phys_footprint_peak_bytes,
            .proc_rusage_lifetime_max_phys_footprint_bytes = raw.proc_rusage_lifetime_max_phys_footprint_bytes,
            .proc_rusage_interval_max_phys_footprint_bytes = raw.proc_rusage_interval_max_phys_footprint_bytes,
            .proc_resident_bytes = if (raw.task_vm_valid) raw.proc_resident_bytes else raw.proc_rusage_resident_bytes,
            .proc_resident_peak_bytes = raw.proc_resident_peak_bytes,
            .proc_internal_bytes = raw.proc_internal_bytes,
            .proc_external_bytes = raw.proc_external_bytes,
            .proc_reusable_bytes = raw.proc_reusable_bytes,
            .proc_compressed_bytes = raw.proc_compressed_bytes,
            .proc_compressed_peak_bytes = raw.proc_compressed_peak_bytes,
            .proc_compressed_lifetime_bytes = raw.proc_compressed_lifetime_bytes,
            .proc_swapins_bytes = raw.proc_swapins_bytes,
            .proc_swapins_valid = raw.ledger_swapins_valid,
            .proc_decompressions = raw.proc_decompressions,
            .proc_graphics_footprint_bytes = raw.proc_graphics_footprint_bytes,
            .proc_graphics_footprint_compressed_bytes = raw.proc_graphics_footprint_compressed_bytes,
            .task_vm_valid = raw.task_vm_valid,
            .rusage_valid = raw.rusage_valid,
            .host_vm_valid = raw.host_vm_valid,
            .host_page_size_bytes = raw.host_page_size_bytes,
            .host_swapin_pages_cumulative = raw.host_swapin_pages,
            .host_swapout_pages_cumulative = raw.host_swapout_pages,
            .host_compressions_pages_cumulative = raw.host_compressions_pages,
            .host_decompressions_pages_cumulative = raw.host_decompressions_pages,
            .host_compressor_pages_current = raw.host_compressor_pages_current,
            .host_uncompressed_in_compressor_pages_current = raw.host_uncompressed_in_compressor_pages_current,
            .host_swapped_pages_current = raw.host_swapped_pages_current,
            .host_free_pages_current = raw.host_free_pages_current,
            .host_wired_pages_current = raw.host_wired_pages_current,
            .system_physical_memory_bytes = raw.system_physical_memory_bytes,
            .thermal_state = ThermalState.fromRaw(raw.thermal_state),
            .low_power_mode = raw.low_power_mode,
        };
    }

    pub fn capture() OsMemorySample {
        return OsMemorySample.fromC(Device.hostMemorySnapshot());
    }
};

/// Domain (b-1): Metal driver residency and synchronous `Device.accounting` tracked bytes.
/// Kept strictly separate from `OsMemorySample` (overlaps on UMA; never summed).
pub const MetalMemorySample = struct {
    driver_current_allocated_bytes: u64 = 0,
    recommended_max_working_set_bytes: u64 = 0,
    tracked_logical_bytes: u64 = 0,
    tracked_allocated_bytes: u64 = 0,
    tracked_scope_peak_allocated_bytes: u64 = 0,
    tracked_scope_peak_logical_bytes: u64 = 0,
    tracked_lifetime_peak_allocated_bytes: u64 = 0,
    live_buffer_count: usize = 0,

    /// Main-thread capture (uses lock-free raw driver size unless `drain_first == true`).
    pub fn capture(device: *const Device, drain_first: bool) MetalMemorySample {
        const driver_bytes = if (drain_first)
            device.driverCurrentAllocatedBytes()
        else
            device.driverCurrentAllocatedBytesRaw();
        return .{
            .driver_current_allocated_bytes = driver_bytes,
            .recommended_max_working_set_bytes = device.info.recommended_max_working_set_size,
            .tracked_logical_bytes = device.accounting.atomicTotalLogicalBytes(),
            .tracked_allocated_bytes = device.accounting.atomicTotalAllocatedBytes(),
            .tracked_scope_peak_allocated_bytes = device.accounting.atomicScopePeakAllocatedBytes(),
            .tracked_scope_peak_logical_bytes = device.accounting.atomicScopePeakLogicalBytes(),
            .tracked_lifetime_peak_allocated_bytes = device.accounting.atomic_peak_allocated_bytes.load(.acquire),
            .live_buffer_count = device.accounting.atomicLiveBufferCount(),
        };
    }
};

/// Matched Metal buffer pair separating page-aligned `allocatedSize` from requested `length`.
pub const GpuBytePair = struct {
    allocated: u64 = 0,
    logical: u64 = 0,

    pub fn add(self: *GpuBytePair, other: GpuBytePair) void {
        self.allocated += other.allocated;
        self.logical += other.logical;
    }

    pub fn addBufferRaw(self: *GpuBytePair, buf: *const Buffer) void {
        if (buf.handle == null) return;
        self.allocated += buf.allocated_bytes;
        self.logical += buf.logical_bytes;
    }
};

/// Host-side `std.mem.Allocator` bytes tracked separately from Metal GPU buffers and OS `phys_footprint`.
pub const HostAllocatorBreakdown = struct {
    sketches_directory_bytes: u64 = 0,
    host_staging_bytes: u64 = 0,
    other_bytes: u64 = 0,

    pub fn totalHostTrackedBytes(self: HostAllocatorBreakdown) u64 {
        return self.sketches_directory_bytes + self.host_staging_bytes + self.other_bytes;
    }
};

/// Infallible, zero-allocation open-addressed set of Metal `BufferHandle` pointers
/// guaranteeing aliased/borrowed `Buffer` views are never double-counted.
pub const HandleDeduper = struct {
    const TABLE_CAP: usize = 4096;
    const MASK: usize = TABLE_CAP - 1;

    slots: [TABLE_CAP]usize = @splat(0),
    unique_count: usize = 0,
    duplicate_skips: usize = 0,
    overflow_count: usize = 0,

    fn hashPtr(key: usize) usize {
        var x: u64 = @intCast(key);
        x = (x ^ (x >> 30)) *% 0xbf58476d1ce4e5b9;
        x = (x ^ (x >> 27)) *% 0x94d049bb133111eb;
        return @intCast((x ^ (x >> 31)) & MASK);
    }

    /// Returns `true` iff `handle` is non-null and has not yet been seen.
    pub fn markIfNew(self: *HandleDeduper, handle: c_abi.BufferHandle) bool {
        const ptr = handle orelse return false;
        const key: usize = @intFromPtr(ptr);
        if (key == 0) return false;

        var idx = hashPtr(key);
        var probes: usize = 0;
        while (probes < TABLE_CAP) : (probes += 1) {
            const cur = self.slots[idx];
            if (cur == 0) {
                self.slots[idx] = key;
                self.unique_count += 1;
                return true;
            }
            if (cur == key) {
                self.duplicate_skips += 1;
                return false;
            }
            idx = (idx + 1) & MASK;
        }
        self.overflow_count += 1;
        return true;
    }

    pub fn addBuffer(self: *HandleDeduper, buf: *const Buffer, dst: *GpuBytePair) void {
        if (buf.handle == null) return;
        if (!self.markIfNew(buf.handle)) return;
        dst.allocated += buf.allocated_bytes;
        dst.logical += buf.logical_bytes;
    }

    pub fn addOptionalBuffer(self: *HandleDeduper, buf_opt: *const ?Buffer, dst: *GpuBytePair) void {
        if (buf_opt.*) |*b| {
            self.addBuffer(b, dst);
        }
    }
};

/// Domain (b-2): Exhaustive, disjoint per-subsystem GPU buffer breakdown (allocated & logical)
/// reconciled against `Device.accounting`, plus separate host-allocator bytes.
/// Intentionally provides NO combined-UMA sum helper.
pub const SubsystemBreakdown = struct {
    weights_core_decode: GpuBytePair = .{},
    weights_lower_encoder: GpuBytePair = .{},
    weights_vision: GpuBytePair = .{},
    kv_cache: GpuBytePair = .{},
    gdn_state: GpuBytePair = .{},
    sketches_directory: GpuBytePair = .{},
    scratch: GpuBytePair = .{},
    host_staging: GpuBytePair = .{},
    lower_encoder_session: GpuBytePair = .{},
    oracle_diagnostic: GpuBytePair = .{},

    /// Residual `device.accounting.total*Bytes() -| classifiedGpu*Bytes()` in matching units.
    unclassified_device_tracked: GpuBytePair = .{},
    /// Nonzero only if classified sum exceeded `device.accounting` (indicates accounting bug).
    overcounted_device_tracked: GpuBytePair = .{},

    /// Host-side `std.mem.Allocator` structures (never summed into GPU or OS `phys_footprint`).
    host_allocator: HostAllocatorBreakdown = .{},

    dedup_unique_buffers: usize = 0,
    dedup_duplicate_skips: usize = 0,
    dedup_overflow_count: usize = 0,

    pub fn totalWeightsGpu(self: SubsystemBreakdown) GpuBytePair {
        var out = self.weights_core_decode;
        out.add(self.weights_lower_encoder);
        out.add(self.weights_vision);
        return out;
    }

    pub fn totalClassifiedGpu(self: SubsystemBreakdown) GpuBytePair {
        var out: GpuBytePair = .{};
        out.add(self.weights_core_decode);
        out.add(self.weights_lower_encoder);
        out.add(self.weights_vision);
        out.add(self.kv_cache);
        out.add(self.gdn_state);
        out.add(self.sketches_directory);
        out.add(self.scratch);
        out.add(self.host_staging);
        out.add(self.lower_encoder_session);
        out.add(self.oracle_diagnostic);
        return out;
    }

    pub fn reconcileWithDevice(self: *SubsystemBreakdown, device: *const Device) void {
        const classified = self.totalClassifiedGpu();
        const dev_alloc = device.accounting.atomicTotalAllocatedBytes();
        const dev_logic = device.accounting.atomicTotalLogicalBytes();

        if (dev_alloc >= classified.allocated) {
            self.unclassified_device_tracked.allocated = dev_alloc - classified.allocated;
            self.overcounted_device_tracked.allocated = 0;
        } else {
            self.unclassified_device_tracked.allocated = 0;
            self.overcounted_device_tracked.allocated = classified.allocated - dev_alloc;
        }

        if (dev_logic >= classified.logical) {
            self.unclassified_device_tracked.logical = dev_logic - classified.logical;
            self.overcounted_device_tracked.logical = 0;
        } else {
            self.unclassified_device_tracked.logical = 0;
            self.overcounted_device_tracked.logical = classified.logical - dev_logic;
        }
    }

    pub fn isFullyReconciled(self: SubsystemBreakdown) bool {
        return self.unclassified_device_tracked.allocated == 0 and
            self.unclassified_device_tracked.logical == 0 and
            self.overcounted_device_tracked.allocated == 0 and
            self.overcounted_device_tracked.logical == 0 and
            self.dedup_overflow_count == 0;
    }
};

/// Captures an exhaustive, handle-deduplicated `SubsystemBreakdown` for a PHOTON Metal run.
/// Accepts optional `weights`, `session`, and transient prefill scratch/staging buffers.
pub fn capturePhotonBreakdown(
    device: *const Device,
    weights_opt: ?*const MetalPhotonWeights,
    session_opt: ?*const MetalSession,
    extra_scratch: []const *const Buffer,
    extra_staging: []const *const Buffer,
) SubsystemBreakdown {
    var bd = SubsystemBreakdown{};
    var deduper = HandleDeduper{};

    if (weights_opt) |w| {
        deduper.addBuffer(&w.core_decode_buf, &bd.weights_core_decode);
        deduper.addOptionalBuffer(&w.lower_encoder_buf, &bd.weights_lower_encoder);
        if (w.vision_tower_group) |*vg| {
            deduper.addOptionalBuffer(&vg.buf, &bd.weights_vision);
        }
    }

    if (session_opt) |s| {
        const num_levels = s.weights.config.num_levels;
        const top_lvl = if (num_levels > 0) num_levels - 1 else 0;

        // Also include session's weights if caller passed null `weights_opt` (deduper prevents double-count).
        deduper.addBuffer(&s.weights.core_decode_buf, &bd.weights_core_decode);
        deduper.addOptionalBuffer(&s.weights.lower_encoder_buf, &bd.weights_lower_encoder);
        if (s.weights.vision_tower_group) |*vg| {
            deduper.addOptionalBuffer(&vg.buf, &bd.weights_vision);
        }

        // Encoder KV & GDN: lower levels [0..L-2] vs always-resident top level [L-1]
        for (s.enc_kv, 0..) |*kv, lvl| {
            const dst = if (num_levels > 1 and lvl < top_lvl) &bd.lower_encoder_session else &bd.kv_cache;
            deduper.addOptionalBuffer(&kv.buf, dst);
        }
        for (s.enc_gdn, 0..) |*gdn, lvl| {
            const dst = if (num_levels > 1 and lvl < top_lvl) &bd.lower_encoder_session else &bd.gdn_state;
            deduper.addOptionalBuffer(&gdn.buf, dst);
        }
        for (s.open_enc_states) |*maybe_b| {
            deduper.addOptionalBuffer(maybe_b, &bd.lower_encoder_session);
        }

        // Decoder KV & GDN + SWA + Recall + Compressed KV
        for (s.dec_kv) |*kv| deduper.addOptionalBuffer(&kv.buf, &bd.kv_cache);
        deduper.addOptionalBuffer(&s.swa_kv.buf, &bd.kv_cache);
        if (s.recall_kv) |*rkv| deduper.addOptionalBuffer(&rkv.buf, &bd.kv_cache);
        if (s.compressed_kv_i8) |*ckv| deduper.addOptionalBuffer(&ckv.buf, &bd.kv_cache);

        for (s.dec_gdn) |*gdn| deduper.addOptionalBuffer(&gdn.buf, &bd.gdn_state);
        deduper.addOptionalBuffer(&s.swa_gdn.buf, &bd.gdn_state);

        // Diagnostic oracle / state probe buffers
        if (s.oracle_exact_k) |*ok| deduper.addOptionalBuffer(&ok.buf, &bd.oracle_diagnostic);
        if (s.state_probe) |sp| deduper.addOptionalBuffer(&sp.buf, &bd.oracle_diagnostic);
        if (@hasField(MetalSession, "g1_step_probe")) {
            if (s.g1_step_probe) |gp| {
                const ProbeT = @TypeOf(gp.*);
                if (@hasDecl(ProbeT, "accumulateBuffers")) {
                    gp.accumulateBuffers(&deduper, &bd.oracle_diagnostic);
                } else if (@hasField(ProbeT, "buf")) {
                    const BufFieldT = @TypeOf(gp.buf);
                    if (@typeInfo(BufFieldT) == .optional) {
                        deduper.addOptionalBuffer(&gp.buf, &bd.oracle_diagnostic);
                    } else {
                        deduper.addBuffer(&gp.buf, &bd.oracle_diagnostic);
                    }
                }
            }
        }

        // Sketches, directories, background summaries & routing metadata GPU buffers
        if (s.bg_summary_kv) |*bkv| deduper.addOptionalBuffer(&bkv.buf, &bd.sketches_directory);
        if (s.bg_k_minmax) |*mm| deduper.addOptionalBuffer(&mm.buf, &bd.sketches_directory);
        if (s.p6_extrema_i8) |*ext| deduper.addOptionalBuffer(&ext.buf, &bd.sketches_directory);
        if (s.p6_router_scratch) |*p6s| {
            deduper.addBuffer(&p6s.block_to_ckv_slot, &bd.sketches_directory);
            deduper.addBuffer(&p6s.shortlist_blocks, &bd.sketches_directory);
            deduper.addBuffer(&p6s.shortlist_slots, &bd.sketches_directory);
            deduper.addBuffer(&p6s.shortlist_count, &bd.sketches_directory);
            deduper.addBuffer(&p6s.stage2_scores, &bd.sketches_directory);
            deduper.addBuffer(&p6s.selected_blocks, &bd.sketches_directory);
            deduper.addBuffer(&p6s.selected_slots, &bd.sketches_directory);
            deduper.addBuffer(&p6s.router_meta, &bd.sketches_directory);
            deduper.addBuffer(&p6s.selected_bitset, &bd.sketches_directory);
            deduper.addBuffer(&p6s.dummy_mask_or_w, &bd.sketches_directory);
            deduper.addOptionalBuffer(&p6s.layer_selected_blocks, &bd.sketches_directory);
            deduper.addOptionalBuffer(&p6s.decode_cache_selected_slots, &bd.sketches_directory);
            deduper.addOptionalBuffer(&p6s.decode_cache_router_meta, &bd.sketches_directory);
            deduper.addOptionalBuffer(&p6s.decode_cache_selected_bitset, &bd.sketches_directory);
            deduper.addOptionalBuffer(&p6s.decode_cache_bg_ids, &bd.sketches_directory);
            deduper.addOptionalBuffer(&p6s.decode_cache_bg_log_w, &bd.sketches_directory);
        }
        deduper.addOptionalBuffer(&s.p6_sticky_scores, &bd.sketches_directory);
        deduper.addOptionalBuffer(&s.p6_xlayer_sticky, &bd.sketches_directory);
        deduper.addOptionalBuffer(&s.p6_xlayer_tile_base, &bd.sketches_directory);
        deduper.addOptionalBuffer(&s.p6_xlayer_sub, &bd.sketches_directory);
        deduper.addOptionalBuffer(&s.indexer_k_buf, &bd.sketches_directory);
        deduper.addOptionalBuffer(&s.bg_log_w_buf, &bd.sketches_directory);
        deduper.addOptionalBuffer(&s.bg_frontier_ids, &bd.sketches_directory);
        deduper.addOptionalBuffer(&s.p5_layer_bg_log_w, &bd.sketches_directory);
        deduper.addOptionalBuffer(&s.p5_layer_bg_node_ids, &bd.sketches_directory);
        deduper.addOptionalBuffer(&s.p5_layer_ckv_src_slots, &bd.sketches_directory);
        deduper.addOptionalBuffer(&s.p5_layer_ckv_dst_slots, &bd.sketches_directory);
        deduper.addOptionalBuffer(&s.p5_cache_single_slot_buf, &bd.sketches_directory);
        deduper.addOptionalBuffer(&s.compressed_kv_src_slots, &bd.sketches_directory);
        deduper.addOptionalBuffer(&s.compressed_kv_dst_slots, &bd.sketches_directory);
        deduper.addOptionalBuffer(&s.compressed_kv_write_slots, &bd.sketches_directory);
        deduper.addOptionalBuffer(&s.router_raw_scores, &bd.sketches_directory);
        deduper.addOptionalBuffer(&s.router_block_scores, &bd.sketches_directory);

        // Persistent scratch & active state GPU buffers
        deduper.addOptionalBuffer(&s.open_bottleneck, &bd.scratch);
        deduper.addBuffer(&s.state_buf, &bd.scratch);
        deduper.addBuffer(&s.decode_arena, &bd.scratch);
        if (s.chunked_prefill) |*cp| {
            deduper.addOptionalBuffer(&cp.prompt_tok_buf, &bd.host_staging);
            for (&cp.enc_out_bufs) |*eb| deduper.addOptionalBuffer(eb, &bd.scratch);
        }

        // Shared host/GPU staging & readback buffers
        deduper.addOptionalBuffer(&s.recall_scores_readback, &bd.host_staging);
        deduper.addOptionalBuffer(&s.recall_tok_buf, &bd.host_staging);
        deduper.addOptionalBuffer(&s.recall_rope_buf, &bd.host_staging);
        deduper.addOptionalBuffer(&s.recall_dst_slot_buf, &bd.host_staging);
        deduper.addOptionalBuffer(&s.p5_q_readback, &bd.host_staging);
        deduper.addOptionalBuffer(&s.p5_blk_readback_k, &bd.host_staging);
        deduper.addOptionalBuffer(&s.p5_blk_readback_v, &bd.host_staging);
        deduper.addBuffer(&s.token_staging, &bd.host_staging);
        deduper.addBuffer(&s.greedy_tok_buf, &bd.host_staging);
        deduper.addBuffer(&s.logits_readback, &bd.host_staging);

        // Host-allocator structures (separate domain; never summed into GPU or OS phys_footprint)
        if (s.compressed_kv_index) |*idx| {
            bd.host_allocator.sketches_directory_bytes += idx.directoryBytes();
        }
        for (s.p5_extrema_trees) |*t_opt| {
            if (t_opt.*) |*t| {
                bd.host_allocator.sketches_directory_bytes += photon_runtime_mod.p5ExtremaTreeMemoryBytes(t);
            }
        }
        for (s.p5_query_pools) |*p_opt| {
            if (p_opt.*) |*p| {
                bd.host_allocator.sketches_directory_bytes += photon_runtime_mod.p5QueryPoolMemoryBytes(p);
            }
        }
        if (s.p5_cache_dir) |*d| {
            bd.host_allocator.sketches_directory_bytes += d.directoryBytes();
        }
        if (s.p6_cache_dir) |*d| {
            bd.host_allocator.sketches_directory_bytes += d.directoryBytes();
        }
        bd.host_allocator.sketches_directory_bytes +=
            @as(u64, @intCast(s.causal_group_routes.len)) * @sizeOf(MetalSession.CausalGroupLayerRoute);

        bd.host_allocator.host_staging_bytes +=
            @as(u64, @intCast(s.history_tokens.capacity)) * @sizeOf(u32) +
            @as(u64, @intCast(s.retained_tokens.capacity)) * @sizeOf(u32) +
            @as(u64, @intCast(s.open_tokens.len)) * @sizeOf(u32) +
            @as(u64, @intCast(s.meta_pending_tokens.len)) * @sizeOf(u32);
    }

    for (extra_scratch) |b| deduper.addBuffer(b, &bd.scratch);
    for (extra_staging) |b| deduper.addBuffer(b, &bd.host_staging);

    bd.dedup_unique_buffers = deduper.unique_count;
    bd.dedup_duplicate_skips = deduper.duplicate_skips;
    bd.dedup_overflow_count = deduper.overflow_count;
    bd.reconcileWithDevice(device);
    return bd;
}

pub const PhaseRecord = struct {
    phase: PhasePoint,
    window_index: u32 = 0,
    step_index: u32 = 0,
    os: OsMemorySample,
    metal: MetalMemorySample,
    breakdown: ?SubsystemBreakdown = null,
};

/// Background polling monitor capturing OS physical footprint, compression, host VM gauges,
/// thermal state, and lock-free Metal driver `currentAllocatedSize` at 10-50 ms cadence.
///
/// Safety contract:
/// - The background thread NEVER reads non-atomic `Device.accounting` or mutates Metal residency.
/// - Caller MUST call `stop()` (or `deinit()`) strictly BEFORE `device.deinit()`.
pub const HighWaterMonitor = struct {
    cadence_ms: u32,
    device_handle: c_abi.DeviceHandle,
    stop_flag: std.atomic.Value(bool) = .init(false),
    runtime_active: std.atomic.Value(bool) = .init(false),
    thread: ?std.Thread = null,

    sample_count: std.atomic.Value(u64) = .init(0),
    runtime_sample_count: std.atomic.Value(u64) = .init(0),

    // Cold / full-monitor peaks
    cold_peak_proc_phys_bytes: std.atomic.Value(u64) = .init(0),
    cold_peak_proc_resident_bytes: std.atomic.Value(u64) = .init(0),
    cold_peak_proc_compressed_bytes: std.atomic.Value(u64) = .init(0),
    cold_peak_driver_allocated_bytes: std.atomic.Value(u64) = .init(0),

    // Runtime-only peaks (active after `beginRuntimeScope()`)
    runtime_peak_proc_phys_bytes: std.atomic.Value(u64) = .init(0),
    runtime_peak_proc_compressed_bytes: std.atomic.Value(u64) = .init(0),
    runtime_peak_driver_allocated_bytes: std.atomic.Value(u64) = .init(0),

    // Non-monotonic host gauges & worst thermal state across monitor lifetime
    peak_host_compressor_pages: std.atomic.Value(u64) = .init(0),
    peak_host_swapped_pages: std.atomic.Value(u64) = .init(0),
    worst_thermal_raw: std.atomic.Value(u8) = .init(@intFromEnum(ThermalState.unknown)),

    pub fn init(device_opt: ?*const Device, cadence_ms: u32) HighWaterMonitor {
        const clamped = std.math.clamp(cadence_ms, MIN_POLL_CADENCE_MS, MAX_POLL_CADENCE_MS);
        return .{
            .cadence_ms = clamped,
            .device_handle = if (device_opt) |d| d.handle else null,
        };
    }

    pub fn start(self: *HighWaterMonitor) !void {
        if (self.thread != null) return;
        self.stop_flag.store(false, .release);
        // Take one immediate synchronous sample before spawning so sample_count >= 1 immediately.
        self.pollOnce();
        self.thread = try std.Thread.spawn(.{}, workerMain, .{self});
    }

    pub fn stop(self: *HighWaterMonitor) void {
        if (self.thread) |t| {
            self.stop_flag.store(true, .release);
            t.join();
            self.thread = null;
        }
    }

    pub fn deinit(self: *HighWaterMonitor) void {
        self.stop();
    }

    /// Marks the boundary after cold weight loading so runtime-only peaks are tracked separately.
    pub fn beginRuntimeScope(self: *HighWaterMonitor) void {
        self.runtime_peak_proc_phys_bytes.store(0, .release);
        self.runtime_peak_proc_compressed_bytes.store(0, .release);
        self.runtime_peak_driver_allocated_bytes.store(0, .release);
        self.runtime_sample_count.store(0, .release);
        self.runtime_active.store(true, .release);
        self.pollOnce();
    }

    /// Folds an explicit synchronous phase-boundary sample into the monitor's high-water marks.
    pub fn observeExternal(self: *HighWaterMonitor, os: OsMemorySample, driver_bytes: u64) void {
        self.foldSample(os, driver_bytes);
    }

    fn updateAtomicMax(slot: *std.atomic.Value(u64), val: u64) void {
        var cur = slot.load(.monotonic);
        while (val > cur) {
            if (slot.cmpxchgWeak(cur, val, .acq_rel, .monotonic)) |actual| {
                cur = actual;
            } else {
                break;
            }
        }
    }

    fn updateWorstThermal(slot: *std.atomic.Value(u8), cand: ThermalState) void {
        var cur_raw = slot.load(.monotonic);
        while (true) {
            const cur = ThermalState.fromRaw(cur_raw);
            const best = ThermalState.worst(cur, cand);
            const best_raw = @intFromEnum(best);
            if (best_raw == cur_raw) break;
            if (slot.cmpxchgWeak(cur_raw, best_raw, .acq_rel, .monotonic)) |actual| {
                cur_raw = actual;
            } else {
                break;
            }
        }
    }

    fn foldSample(self: *HighWaterMonitor, os: OsMemorySample, driver_bytes: u64) void {
        updateAtomicMax(&self.cold_peak_proc_phys_bytes, os.proc_phys_footprint_bytes);
        updateAtomicMax(&self.cold_peak_proc_resident_bytes, os.proc_resident_bytes);
        updateAtomicMax(&self.cold_peak_proc_compressed_bytes, os.proc_compressed_bytes);
        updateAtomicMax(&self.cold_peak_driver_allocated_bytes, driver_bytes);

        if (os.host_vm_valid) {
            updateAtomicMax(&self.peak_host_compressor_pages, os.host_compressor_pages_current);
            updateAtomicMax(&self.peak_host_swapped_pages, os.host_swapped_pages_current);
        }
        updateWorstThermal(&self.worst_thermal_raw, os.thermal_state);

        if (self.runtime_active.load(.acquire)) {
            updateAtomicMax(&self.runtime_peak_proc_phys_bytes, os.proc_phys_footprint_bytes);
            updateAtomicMax(&self.runtime_peak_proc_compressed_bytes, os.proc_compressed_bytes);
            updateAtomicMax(&self.runtime_peak_driver_allocated_bytes, driver_bytes);
            _ = self.runtime_sample_count.fetchAdd(1, .monotonic);
        }
        _ = self.sample_count.fetchAdd(1, .monotonic);
    }

    fn pollOnce(self: *HighWaterMonitor) void {
        const os = OsMemorySample.capture();
        const driver_bytes: u64 = if (self.device_handle != null)
            c_abi.refract_metal_device_current_allocated_size_raw(self.device_handle)
        else
            0;
        self.foldSample(os, driver_bytes);
    }

    fn workerMain(self: *HighWaterMonitor) void {
        const ns_total: i64 = @as(i64, self.cadence_ms) * 1_000_000;
        const ts = std.c.timespec{
            .sec = @divTrunc(ns_total, 1_000_000_000),
            .nsec = @rem(ns_total, 1_000_000_000),
        };
        while (!self.stop_flag.load(.acquire)) {
            var sleep_req = ts;
            _ = std.c.nanosleep(&sleep_req, null);
            if (self.stop_flag.load(.acquire)) break;
            self.pollOnce();
        }
    }

    pub fn worstThermalState(self: *const HighWaterMonitor) ThermalState {
        return ThermalState.fromRaw(self.worst_thermal_raw.load(.acquire));
    }
};

/// Summarized, non-overlapping UMA memory metrics ready for Phase VI gates and JSON ledgers.
/// Explicitly separates cold/load-inclusive vs runtime-only peaks, OS physical footprint vs
/// Metal driver allocated vs tracked bytes, and process-scoped vs host-wide VM counters.
pub const MemorySummary = struct {
    // Cold / load-inclusive OS physical footprint high-water.
    // `cold_load_observed` is `true` ONLY when weight loading occurred inside this recorder's
    // observation window (`.baseline` captured before `.post_load`); `false` for post-load runs.
    cold_load_observed: bool = false,
    m_peak_cold_phys_bytes: u64 = 0,
    cold_peak_bound_kind: PeakBoundKind = .sampled_lower_bound,
    m_tracked_cold_peak_allocated_bytes: u64 = 0,
    m_tracked_cold_peak_logical_bytes: u64 = 0,
    m_driver_cold_peak_bytes: u64 = 0,

    // Runtime-only (post-load) OS physical footprint high-water
    runtime_scope_active: bool = false,
    m_peak_runtime_phys_bytes: u64 = 0,
    runtime_peak_bound_kind: PeakBoundKind = .sampled_lower_bound,
    m_tracked_runtime_peak_allocated_bytes: u64 = 0,
    m_tracked_runtime_peak_logical_bytes: u64 = 0,
    m_driver_runtime_peak_bytes: u64 = 0,

    // Process-lifetime OS watermark metadata (never conflated with smaller sub-interval peaks)
    proc_os_lifetime_peak_start_bytes: ?u64 = null,
    proc_os_lifetime_peak_runtime_start_bytes: ?u64 = null,
    proc_os_lifetime_peak_end_bytes: ?u64 = null,
    proc_os_lifetime_peak_source: OsLifetimePeakSource = .unavailable,

    // Phase-scoped headline metrics
    m_prefill_phys_bytes: u64 = 0,
    m_prefill_driver_bytes: u64 = 0,
    m_prefill_tracked_allocated_bytes: u64 = 0,
    m_steady_phys_bytes: u64 = 0,
    m_steady_driver_bytes: u64 = 0,
    m_final_phys_bytes: u64 = 0,
    m_final_driver_bytes: u64 = 0,
    m_final_tracked_allocated_bytes: u64 = 0,
    m_final_tracked_logical_bytes: u64 = 0,
    m_final_live_buffer_count: usize = 0,

    // Process-scoped VM compression / swap / graphics ledger subset
    proc_compressed_peak_bytes: u64 = 0,
    proc_swapins_delta_bytes: u64 = 0,
    proc_swapins_valid: bool = false,
    proc_graphics_footprint_final_bytes: u64 = 0,

    // Host-wide VM deltas & gauges (distinct from process counters)
    host_vm_valid: bool = false,
    host_page_size_bytes: u64 = 0,
    host_swapin_pages_delta: u64 = 0,
    host_swapout_pages_delta: u64 = 0,
    host_compressions_pages_delta: u64 = 0,
    host_decompressions_pages_delta: u64 = 0,
    host_compressor_pages_current: u64 = 0,
    host_compressor_pages_peak_sampled: u64 = 0,
    host_swapped_pages_current: u64 = 0,
    host_swapped_pages_peak_sampled: u64 = 0,

    // Hardware & thermal context
    worst_thermal_state: ThermalState = .unknown,
    low_power_mode_seen: bool = false,
    recommended_max_working_set_bytes: u64 = 0,
    system_physical_memory_bytes: u64 = 0,

    // Sampling metadata
    poll_cadence_ms: u32 = DEFAULT_POLL_CADENCE_MS,
    background_sample_count: u64 = 0,
    decode_sample_count: usize = 0,
    phase_record_count: usize = 0,

    // Representative subsystem breakdowns
    prefill_peak_breakdown: ?SubsystemBreakdown = null,
    steady_breakdown: ?SubsystemBreakdown = null,
    final_breakdown: ?SubsystemBreakdown = null,

    /// Appends a compact JSON object encoding all non-overlapping UMA metrics.
    pub fn appendJson(self: *const MemorySummary, out: *std.ArrayList(u8), allocator: std.mem.Allocator) !void {
        try out.appendSlice(allocator, "{");
        try out.print(allocator, "\"cold_load_observed\":{},", .{self.cold_load_observed});
        try out.print(allocator, "\"m_peak_cold_phys_bytes\":{d},", .{self.m_peak_cold_phys_bytes});
        try out.print(allocator, "\"cold_peak_bound_kind\":\"{s}\",", .{self.cold_peak_bound_kind.name()});
        try out.print(allocator, "\"m_tracked_cold_peak_allocated_bytes\":{d},", .{self.m_tracked_cold_peak_allocated_bytes});
        try out.print(allocator, "\"m_tracked_cold_peak_logical_bytes\":{d},", .{self.m_tracked_cold_peak_logical_bytes});
        try out.print(allocator, "\"m_driver_cold_peak_bytes\":{d},", .{self.m_driver_cold_peak_bytes});
        try out.print(allocator, "\"runtime_scope_active\":{},", .{self.runtime_scope_active});
        try out.print(allocator, "\"m_peak_runtime_phys_bytes\":{d},", .{self.m_peak_runtime_phys_bytes});
        try out.print(allocator, "\"runtime_peak_bound_kind\":\"{s}\",", .{self.runtime_peak_bound_kind.name()});
        try out.print(allocator, "\"m_tracked_runtime_peak_allocated_bytes\":{d},", .{self.m_tracked_runtime_peak_allocated_bytes});
        try out.print(allocator, "\"m_tracked_runtime_peak_logical_bytes\":{d},", .{self.m_tracked_runtime_peak_logical_bytes});
        try out.print(allocator, "\"m_driver_runtime_peak_bytes\":{d},", .{self.m_driver_runtime_peak_bytes});
        if (self.proc_os_lifetime_peak_end_bytes) |lp| {
            try out.print(allocator, "\"proc_os_lifetime_peak_end_bytes\":{d},", .{lp});
        } else {
            try out.appendSlice(allocator, "\"proc_os_lifetime_peak_end_bytes\":null,");
        }
        try out.print(allocator, "\"proc_os_lifetime_peak_source\":\"{s}\",", .{self.proc_os_lifetime_peak_source.name()});
        try out.print(allocator, "\"m_prefill_phys_bytes\":{d},", .{self.m_prefill_phys_bytes});
        try out.print(allocator, "\"m_prefill_driver_bytes\":{d},", .{self.m_prefill_driver_bytes});
        try out.print(allocator, "\"m_prefill_tracked_allocated_bytes\":{d},", .{self.m_prefill_tracked_allocated_bytes});
        try out.print(allocator, "\"m_steady_phys_bytes\":{d},", .{self.m_steady_phys_bytes});
        try out.print(allocator, "\"m_steady_driver_bytes\":{d},", .{self.m_steady_driver_bytes});
        try out.print(allocator, "\"m_final_phys_bytes\":{d},", .{self.m_final_phys_bytes});
        try out.print(allocator, "\"m_final_driver_bytes\":{d},", .{self.m_final_driver_bytes});
        try out.print(allocator, "\"m_final_tracked_allocated_bytes\":{d},", .{self.m_final_tracked_allocated_bytes});
        try out.print(allocator, "\"m_final_tracked_logical_bytes\":{d},", .{self.m_final_tracked_logical_bytes});
        try out.print(allocator, "\"m_final_live_buffer_count\":{d},", .{self.m_final_live_buffer_count});
        try out.print(allocator, "\"proc_compressed_peak_bytes\":{d},", .{self.proc_compressed_peak_bytes});
        try out.print(allocator, "\"proc_swapins_delta_bytes\":{d},", .{self.proc_swapins_delta_bytes});
        try out.print(allocator, "\"proc_swapins_valid\":{},", .{self.proc_swapins_valid});
        try out.print(allocator, "\"proc_graphics_footprint_final_bytes\":{d},", .{self.proc_graphics_footprint_final_bytes});
        try out.print(allocator, "\"host_vm_valid\":{},", .{self.host_vm_valid});
        try out.print(allocator, "\"host_page_size_bytes\":{d},", .{self.host_page_size_bytes});
        try out.print(allocator, "\"host_swapin_pages_delta\":{d},", .{self.host_swapin_pages_delta});
        try out.print(allocator, "\"host_swapout_pages_delta\":{d},", .{self.host_swapout_pages_delta});
        try out.print(allocator, "\"host_compressions_pages_delta\":{d},", .{self.host_compressions_pages_delta});
        try out.print(allocator, "\"host_decompressions_pages_delta\":{d},", .{self.host_decompressions_pages_delta});
        try out.print(allocator, "\"host_compressor_pages_current\":{d},", .{self.host_compressor_pages_current});
        try out.print(allocator, "\"host_compressor_pages_peak_sampled\":{d},", .{self.host_compressor_pages_peak_sampled});
        try out.print(allocator, "\"host_swapped_pages_current\":{d},", .{self.host_swapped_pages_current});
        try out.print(allocator, "\"host_swapped_pages_peak_sampled\":{d},", .{self.host_swapped_pages_peak_sampled});
        try out.print(allocator, "\"worst_thermal_state\":\"{s}\",", .{self.worst_thermal_state.name()});
        try out.print(allocator, "\"low_power_mode_seen\":{},", .{self.low_power_mode_seen});
        try out.print(allocator, "\"recommended_max_working_set_bytes\":{d},", .{self.recommended_max_working_set_bytes});
        try out.print(allocator, "\"system_physical_memory_bytes\":{d},", .{self.system_physical_memory_bytes});
        try out.print(allocator, "\"poll_cadence_ms\":{d},", .{self.poll_cadence_ms});
        try out.print(allocator, "\"background_sample_count\":{d},", .{self.background_sample_count});
        try out.print(allocator, "\"decode_sample_count\":{d},", .{self.decode_sample_count});
        try out.print(allocator, "\"phase_record_count\":{d}", .{self.phase_record_count});
        try out.appendSlice(allocator, "}");
    }
};

/// Exact median of `values` (`u64`), sorting a temporary copy when `allocator` is provided
/// or sorting `buf` in-place via `medianU64InPlace`.
pub fn medianU64InPlace(values: []u64) u64 {
    if (values.len == 0) return 0;
    std.mem.sort(u64, values, {}, std.sort.asc(u64));
    const mid = values.len / 2;
    if (values.len % 2 == 1) return values[mid];
    // Overflow-safe floor average of two middle values.
    const a = values[mid - 1];
    const b = values[mid];
    return a + (b - a) / 2;
}

pub const ResolvedScopePeak = struct {
    peak_bytes: u64 = 0,
    kind: PeakBoundKind = .sampled_lower_bound,
};

/// Determines whether a scope's OS peak can honestly be upgraded to `.os_lifetime_and_sampled`:
/// ONLY when OS lifetime peak is available AND strictly advanced during the scope
/// (`end_lifetime_peak > start_lifetime_peak`).
pub fn resolveScopePeak(
    sampled_peak: u64,
    start_lifetime_opt: ?u64,
    end_lifetime_opt: ?u64,
) ResolvedScopePeak {
    if (end_lifetime_opt) |end_lp| {
        const start_lp = start_lifetime_opt orelse 0;
        if (end_lp > start_lp and end_lp > 0) {
            return .{
                .peak_bytes = @max(sampled_peak, end_lp),
                .kind = .os_lifetime_and_sampled,
            };
        }
    }
    return .{
        .peak_bytes = sampled_peak,
        .kind = .sampled_lower_bound,
    };
}

/// Resolves a process-lifetime monotonic counter (such as `task_vm_info.compressed_peak`)
/// against a sub-interval: includes `end_lifetime_peak` ONLY when it strictly advanced during
/// the scope (`end_lifetime_peak > start_lifetime_peak`), avoiding stale earlier peaks.
pub fn resolveScopedMonotonicPeak(
    sampled_peak: u64,
    start_lifetime_peak: u64,
    end_lifetime_peak: u64,
) u64 {
    if (end_lifetime_peak > start_lifetime_peak) {
        return @max(sampled_peak, end_lifetime_peak);
    }
    return sampled_peak;
}

/// Optional zero-overhead callback interface for runtime internals (e.g. `MetalSession.prefillCore`
/// / `runCausalHierPrefillSubspan`) to emit `.prefill_alloc` / `.prefill_high_water_tile` samples
/// strictly BEFORE `defer` frees temporary arenas.
pub const MemoryPhaseHook = struct {
    ctx: *anyopaque,
    onPhaseFn: *const fn (
        ctx: *anyopaque,
        phase: PhasePoint,
        extra_scratch: []const *const Buffer,
        extra_staging: []const *const Buffer,
    ) void,

    pub fn emit(
        self: MemoryPhaseHook,
        phase: PhasePoint,
        extra_scratch: []const *const Buffer,
        extra_staging: []const *const Buffer,
    ) void {
        self.onPhaseFn(self.ctx, phase, extra_scratch, extra_staging);
    }
};

/// Main-thread telemetry recorder coordinating `HighWaterMonitor`, explicit phase-boundary
/// sampling, cold-vs-runtime scope separation, and `MemorySummary` aggregation.
///
/// Must be `deinit()`ed strictly BEFORE `device.deinit()`.
pub const MemoryTelemetryRecorder = struct {
    allocator: std.mem.Allocator,
    device: ?*Device,
    /// Heap-allocated so `std.Thread.spawn` holds a stable address across value returns/moves.
    monitor: *HighWaterMonitor,
    phases: std.ArrayList(PhaseRecord) = .empty,
    decode_phys_samples: std.ArrayList(u64) = .empty,
    decode_driver_samples: std.ArrayList(u64) = .empty,

    cold_start_os: OsMemorySample = .{},
    runtime_start_os: ?OsMemorySample = null,
    baseline_recorded: bool = false,
    cold_load_observed: bool = false,
    cold_tracked_peak_allocated_bytes: u64 = 0,
    cold_tracked_peak_logical_bytes: u64 = 0,
    runtime_tracked_peak_allocated_bytes: u64 = 0,
    runtime_tracked_peak_logical_bytes: u64 = 0,
    low_power_mode_seen: bool = false,

    // Optional bound Photon objects for `asPhaseHook()` callbacks.
    bound_weights: ?*const MetalPhotonWeights = null,
    bound_session: ?*const MetalSession = null,
    current_window_index: u32 = 0,

    pub fn init(
        allocator: std.mem.Allocator,
        device_opt: ?*Device,
        cadence_ms: u32,
    ) !MemoryTelemetryRecorder {
        const mon = try allocator.create(HighWaterMonitor);
        errdefer allocator.destroy(mon);
        mon.* = HighWaterMonitor.init(if (device_opt) |d| d else null, cadence_ms);

        if (device_opt) |d| {
            d.resetAccountingScopePeak();
        }
        const start_os = OsMemorySample.capture();
        try mon.start();
        errdefer mon.stop();

        return .{
            .allocator = allocator,
            .device = device_opt,
            .monitor = mon,
            .cold_start_os = start_os,
            .low_power_mode_seen = start_os.low_power_mode,
        };
    }

    pub fn deinit(self: *MemoryTelemetryRecorder) void {
        self.monitor.stop();
        self.allocator.destroy(self.monitor);
        self.phases.deinit(self.allocator);
        self.decode_phys_samples.deinit(self.allocator);
        self.decode_driver_samples.deinit(self.allocator);
    }

    pub fn bindPhotonObjects(
        self: *MemoryTelemetryRecorder,
        weights_opt: ?*const MetalPhotonWeights,
        session_opt: ?*const MetalSession,
    ) void {
        self.bound_weights = weights_opt;
        self.bound_session = session_opt;
    }

    pub fn setWindowIndex(self: *MemoryTelemetryRecorder, window_index: u32) void {
        self.current_window_index = window_index;
    }

    /// Marks the transition from cold weight load to runtime-only execution.
    pub fn markRuntimeScopeStart(self: *MemoryTelemetryRecorder) void {
        if (self.device) |d| {
            const cur_scope_alloc = d.accounting.atomicScopePeakAllocatedBytes();
            const cur_scope_logic = d.accounting.atomicScopePeakLogicalBytes();
            if (cur_scope_alloc > self.cold_tracked_peak_allocated_bytes) {
                self.cold_tracked_peak_allocated_bytes = cur_scope_alloc;
            }
            if (cur_scope_logic > self.cold_tracked_peak_logical_bytes) {
                self.cold_tracked_peak_logical_bytes = cur_scope_logic;
            }
            d.resetAccountingScopePeak();
            self.runtime_tracked_peak_allocated_bytes = d.accounting.atomicTotalAllocatedBytes();
            self.runtime_tracked_peak_logical_bytes = d.accounting.atomicTotalLogicalBytes();
        }
        const snap = OsMemorySample.capture();
        self.runtime_start_os = snap;
        if (snap.low_power_mode) self.low_power_mode_seen = true;
        self.monitor.beginRuntimeScope();
    }

    /// Records a synchronous sample at an explicit phase boundary (BEFORE freeing temporaries).
    pub fn recordPhase(
        self: *MemoryTelemetryRecorder,
        phase: PhasePoint,
        step_index: u32,
        breakdown_opt: ?SubsystemBreakdown,
    ) !void {
        const should_drain = (phase == .post_drain or phase == .post_deinit);
        if (should_drain) {
            if (self.device) |d| d.drainDeferredReleases();
        }
        const os = OsMemorySample.capture();
        if (os.low_power_mode) self.low_power_mode_seen = true;
        const metal_sample: MetalMemorySample = if (self.device) |d|
            MetalMemorySample.capture(d, should_drain)
        else
            .{};

        self.monitor.observeExternal(os, metal_sample.driver_current_allocated_bytes);
        self.updateTrackedPeaks(metal_sample);

        if (phase == .baseline) {
            self.baseline_recorded = true;
        } else if (phase == .post_load and self.baseline_recorded) {
            self.cold_load_observed = true;
        }

        if (phase == .decode_sample) {
            try self.decode_phys_samples.append(self.allocator, os.proc_phys_footprint_bytes);
            try self.decode_driver_samples.append(self.allocator, metal_sample.driver_current_allocated_bytes);
        }

        try self.phases.append(self.allocator, .{
            .phase = phase,
            .window_index = self.current_window_index,
            .step_index = step_index,
            .os = os,
            .metal = metal_sample,
            .breakdown = breakdown_opt,
        });
    }

    pub fn recordPhotonPhase(
        self: *MemoryTelemetryRecorder,
        phase: PhasePoint,
        step_index: u32,
        weights_opt: ?*const MetalPhotonWeights,
        session_opt: ?*const MetalSession,
        extra_scratch: []const *const Buffer,
        extra_staging: []const *const Buffer,
    ) !void {
        const bd: ?SubsystemBreakdown = if (self.device) |d|
            capturePhotonBreakdown(d, weights_opt, session_opt, extra_scratch, extra_staging)
        else
            null;
        try self.recordPhase(phase, step_index, bd);
    }

    /// Returns a `MemoryPhaseHook` suitable for opt-in pre-free prefill instrumentation.
    /// Caller must keep `self` pinned at a stable address while the hook is attached.
    pub fn asPhaseHook(self: *MemoryTelemetryRecorder) MemoryPhaseHook {
        return .{
            .ctx = @ptrCast(self),
            .onPhaseFn = onPhaseHookCallback,
        };
    }

    fn onPhaseHookCallback(
        ctx: *anyopaque,
        phase: PhasePoint,
        extra_scratch: []const *const Buffer,
        extra_staging: []const *const Buffer,
    ) void {
        const self: *MemoryTelemetryRecorder = @ptrCast(@alignCast(ctx));
        self.recordPhotonPhase(
            phase,
            0,
            self.bound_weights,
            self.bound_session,
            extra_scratch,
            extra_staging,
        ) catch {};
    }

    fn updateTrackedPeaks(self: *MemoryTelemetryRecorder, m: MetalMemorySample) void {
        const peak_alloc = @max(m.tracked_allocated_bytes, m.tracked_scope_peak_allocated_bytes);
        const peak_logic = @max(m.tracked_logical_bytes, m.tracked_scope_peak_logical_bytes);
        if (peak_alloc > self.cold_tracked_peak_allocated_bytes) {
            self.cold_tracked_peak_allocated_bytes = peak_alloc;
        }
        if (peak_logic > self.cold_tracked_peak_logical_bytes) {
            self.cold_tracked_peak_logical_bytes = peak_logic;
        }
        if (self.runtime_start_os != null) {
            if (peak_alloc > self.runtime_tracked_peak_allocated_bytes) {
                self.runtime_tracked_peak_allocated_bytes = peak_alloc;
            }
            if (peak_logic > self.runtime_tracked_peak_logical_bytes) {
                self.runtime_tracked_peak_logical_bytes = peak_logic;
            }
        }
    }

    /// Stops background polling (unless caller already stopped it) and computes the final `MemorySummary`.
    pub fn finishAndSummarize(self: *MemoryTelemetryRecorder) !MemorySummary {
        self.monitor.stop();
        const end_os = if (self.phases.items.len > 0)
            self.phases.items[self.phases.items.len - 1].os
        else
            OsMemorySample.capture();
        const end_metal: MetalMemorySample = if (self.phases.items.len > 0)
            self.phases.items[self.phases.items.len - 1].metal
        else if (self.device) |d|
            MetalMemorySample.capture(d, true)
        else
            .{};
        self.updateTrackedPeaks(end_metal);

        const cold_sampled_phys = @max(
            self.monitor.cold_peak_proc_phys_bytes.load(.acquire),
            end_os.proc_phys_footprint_bytes,
        );
        const cold_resolved = resolveScopePeak(
            cold_sampled_phys,
            self.cold_start_os.proc_os_lifetime_peak_bytes,
            end_os.proc_os_lifetime_peak_bytes,
        );

        const runtime_active = self.runtime_start_os != null;
        const rt_sampled_phys: u64 = if (runtime_active)
            @max(self.monitor.runtime_peak_proc_phys_bytes.load(.acquire), end_os.proc_phys_footprint_bytes)
        else
            0;
        const rt_resolved: ResolvedScopePeak = if (runtime_active)
            resolveScopePeak(
                rt_sampled_phys,
                self.runtime_start_os.?.proc_os_lifetime_peak_bytes,
                end_os.proc_os_lifetime_peak_bytes,
            )
        else
            .{ .peak_bytes = 0, .kind = .sampled_lower_bound };

        var m_prefill_phys: u64 = 0;
        var m_prefill_driver: u64 = 0;
        var m_prefill_tracked: u64 = 0;
        var prefill_peak_bd: ?SubsystemBreakdown = null;
        var steady_bd: ?SubsystemBreakdown = null;
        var final_bd: ?SubsystemBreakdown = null;

        for (self.phases.items) |rec| {
            if (rec.phase.isPrefillPhase()) {
                if (rec.os.proc_phys_footprint_bytes >= m_prefill_phys) {
                    m_prefill_phys = rec.os.proc_phys_footprint_bytes;
                    if (rec.breakdown) |bd| prefill_peak_bd = bd;
                }
                if (rec.metal.driver_current_allocated_bytes > m_prefill_driver) {
                    m_prefill_driver = rec.metal.driver_current_allocated_bytes;
                }
                if (rec.metal.tracked_allocated_bytes > m_prefill_tracked) {
                    m_prefill_tracked = rec.metal.tracked_allocated_bytes;
                }
            }
            if (rec.phase == .decode_sample or rec.phase == .post_lower_encoder_release) {
                if (rec.breakdown) |bd| steady_bd = bd;
            }
            if (rec.breakdown) |bd| final_bd = bd;
        }

        // Compute median steady-state OS phys_footprint and Metal driver allocated bytes.
        var m_steady_phys: u64 = 0;
        var m_steady_driver: u64 = 0;
        if (self.decode_phys_samples.items.len > 0) {
            const tmp_phys = try self.allocator.dupe(u64, self.decode_phys_samples.items);
            defer self.allocator.free(tmp_phys);
            m_steady_phys = medianU64InPlace(tmp_phys);

            const tmp_drv = try self.allocator.dupe(u64, self.decode_driver_samples.items);
            defer self.allocator.free(tmp_drv);
            m_steady_driver = medianU64InPlace(tmp_drv);
        } else {
            m_steady_phys = end_os.proc_phys_footprint_bytes;
            m_steady_driver = end_metal.driver_current_allocated_bytes;
        }

        const start_os = self.cold_start_os;
        const swapin_delta = if (end_os.host_vm_valid and start_os.host_vm_valid)
            end_os.host_swapin_pages_cumulative -| start_os.host_swapin_pages_cumulative
        else
            0;
        const swapout_delta = if (end_os.host_vm_valid and start_os.host_vm_valid)
            end_os.host_swapout_pages_cumulative -| start_os.host_swapout_pages_cumulative
        else
            0;
        const comp_delta = if (end_os.host_vm_valid and start_os.host_vm_valid)
            end_os.host_compressions_pages_cumulative -| start_os.host_compressions_pages_cumulative
        else
            0;
        const decomp_delta = if (end_os.host_vm_valid and start_os.host_vm_valid)
            end_os.host_decompressions_pages_cumulative -| start_os.host_decompressions_pages_cumulative
        else
            0;
        const proc_swapins_delta = if (end_os.proc_swapins_valid and start_os.proc_swapins_valid)
            end_os.proc_swapins_bytes -| start_os.proc_swapins_bytes
        else
            0;

        return .{
            .cold_load_observed = self.cold_load_observed,
            .m_peak_cold_phys_bytes = cold_resolved.peak_bytes,
            .cold_peak_bound_kind = cold_resolved.kind,
            .m_tracked_cold_peak_allocated_bytes = self.cold_tracked_peak_allocated_bytes,
            .m_tracked_cold_peak_logical_bytes = self.cold_tracked_peak_logical_bytes,
            .m_driver_cold_peak_bytes = @max(
                self.monitor.cold_peak_driver_allocated_bytes.load(.acquire),
                end_metal.driver_current_allocated_bytes,
            ),
            .runtime_scope_active = runtime_active,
            .m_peak_runtime_phys_bytes = rt_resolved.peak_bytes,
            .runtime_peak_bound_kind = rt_resolved.kind,
            .m_tracked_runtime_peak_allocated_bytes = self.runtime_tracked_peak_allocated_bytes,
            .m_tracked_runtime_peak_logical_bytes = self.runtime_tracked_peak_logical_bytes,
            .m_driver_runtime_peak_bytes = if (runtime_active)
                @max(self.monitor.runtime_peak_driver_allocated_bytes.load(.acquire), end_metal.driver_current_allocated_bytes)
            else
                0,
            .proc_os_lifetime_peak_start_bytes = start_os.proc_os_lifetime_peak_bytes,
            .proc_os_lifetime_peak_runtime_start_bytes = if (self.runtime_start_os) |rs| rs.proc_os_lifetime_peak_bytes else null,
            .proc_os_lifetime_peak_end_bytes = end_os.proc_os_lifetime_peak_bytes,
            .proc_os_lifetime_peak_source = end_os.proc_os_lifetime_peak_source,
            .m_prefill_phys_bytes = m_prefill_phys,
            .m_prefill_driver_bytes = m_prefill_driver,
            .m_prefill_tracked_allocated_bytes = m_prefill_tracked,
            .m_steady_phys_bytes = m_steady_phys,
            .m_steady_driver_bytes = m_steady_driver,
            .m_final_phys_bytes = end_os.proc_phys_footprint_bytes,
            .m_final_driver_bytes = end_metal.driver_current_allocated_bytes,
            .m_final_tracked_allocated_bytes = end_metal.tracked_allocated_bytes,
            .m_final_tracked_logical_bytes = end_metal.tracked_logical_bytes,
            .m_final_live_buffer_count = end_metal.live_buffer_count,
            .proc_compressed_peak_bytes = resolveScopedMonotonicPeak(
                @max(
                    self.monitor.cold_peak_proc_compressed_bytes.load(.acquire),
                    end_os.proc_compressed_bytes,
                ),
                start_os.proc_compressed_peak_bytes,
                end_os.proc_compressed_peak_bytes,
            ),
            .proc_swapins_delta_bytes = proc_swapins_delta,
            .proc_swapins_valid = end_os.proc_swapins_valid and start_os.proc_swapins_valid,
            .proc_graphics_footprint_final_bytes = end_os.proc_graphics_footprint_bytes,
            .host_vm_valid = end_os.host_vm_valid and start_os.host_vm_valid,
            .host_page_size_bytes = end_os.host_page_size_bytes,
            .host_swapin_pages_delta = swapin_delta,
            .host_swapout_pages_delta = swapout_delta,
            .host_compressions_pages_delta = comp_delta,
            .host_decompressions_pages_delta = decomp_delta,
            .host_compressor_pages_current = end_os.host_compressor_pages_current,
            .host_compressor_pages_peak_sampled = @max(
                self.monitor.peak_host_compressor_pages.load(.acquire),
                end_os.host_compressor_pages_current,
            ),
            .host_swapped_pages_current = end_os.host_swapped_pages_current,
            .host_swapped_pages_peak_sampled = @max(
                self.monitor.peak_host_swapped_pages.load(.acquire),
                end_os.host_swapped_pages_current,
            ),
            .worst_thermal_state = ThermalState.worst(self.monitor.worstThermalState(), end_os.thermal_state),
            .low_power_mode_seen = self.low_power_mode_seen,
            .recommended_max_working_set_bytes = end_metal.recommended_max_working_set_bytes,
            .system_physical_memory_bytes = end_os.system_physical_memory_bytes,
            .poll_cadence_ms = self.monitor.cadence_ms,
            .background_sample_count = self.monitor.sample_count.load(.acquire),
            .decode_sample_count = self.decode_phys_samples.items.len,
            .phase_record_count = self.phases.items.len,
            .prefill_peak_breakdown = prefill_peak_bd,
            .steady_breakdown = steady_bd,
            .final_breakdown = final_bd,
        };
    }
};
