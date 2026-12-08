const std = @import("std");
const core = @import("../core/mod.zig");
const photon = @import("../photon/mod.zig");
const generation = @import("../generation/mod.zig");
const metal = @import("../metal/mod.zig");

pub const MAX_LEVELS: usize = photon.MAX_LEVELS;
/// Apple Silicon macOS Metal allocation page granularity (`16 KiB`).
pub const METAL_PAGE_BYTES: u64 = 16384;
/// Default working-set safety factor (`80%` of `recommendedMaxWorkingSetSize`).
pub const DEFAULT_WORKING_SET_NUM: u64 = 4;
pub const DEFAULT_WORKING_SET_DEN: u64 = 5;

pub const SchedulerError = error{
    MemoryBudgetExceeded,
    RequestNotFound,
    InvalidSchedulerConfig,
};

fn alignPage(bytes: u64) u64 {
    if (bytes == 0) return 0;
    return (bytes + METAL_PAGE_BYTES - 1) & ~(METAL_PAGE_BYTES - 1);
}

fn align16(bytes: u64) u64 {
    return (bytes + 15) & ~@as(u64, 15);
}

pub const LevelMemoryEstimate = struct {
    enc_kv_capacity: usize = 0,
    enc_kv_logical_bytes: u64 = 0,
    /// Steady-state allocated estimate (`0` for `lvl < L - 1` in `.rec_gen` when lower encoders are released).
    enc_kv_allocated_est_bytes: u64 = 0,
    /// Peak allocated estimate during prefill before `.rec_gen` lower-encoder release.
    enc_kv_prefill_allocated_est_bytes: u64 = 0,
    dec_kv_capacity: usize = 0,
    dec_kv_logical_bytes: u64 = 0,
    dec_kv_allocated_est_bytes: u64 = 0,
};

/// Exact per-session GPU memory estimate derived strictly from `PhotonConfig`, `dtype`,
/// `max_context_tokens`, and `GenerationMode` (Mandate §11).
pub const SessionMemoryEstimate = struct {
    num_levels: usize,
    dtype: core.DType,
    mode: generation.GenerationMode,
    max_context_tokens: usize,
    levels: [MAX_LEVELS]LevelMemoryEstimate,

    /// Steady-state maximum active logical KV bytes (all levels).
    total_enc_kv_logical_bytes: u64,
    total_dec_kv_logical_bytes: u64,
    total_kv_logical_bytes: u64,

    /// Steady-state page-aligned Metal buffer allocation estimates.
    total_enc_kv_allocated_est_bytes: u64,
    peak_prefill_enc_kv_allocated_est_bytes: u64,
    total_dec_kv_allocated_est_bytes: u64,
    open_state_allocated_est_bytes: u64,
    peak_prefill_open_state_allocated_est_bytes: u64,
    scratch_and_staging_allocated_est_bytes: u64,

    /// Total estimated Metal allocated bytes in steady-state decode.
    steady_state_total_bytes: u64,
    /// Peak estimated Metal allocated bytes required to admit and prefill this session.
    admission_peak_bytes: u64,

    pub fn estimate(
        cfg: *const photon.PhotonConfig,
        session_cfg: generation.SessionConfig,
        dtype: core.DType,
    ) photon.PhotonError!SessionMemoryEstimate {
        try cfg.validate();

        const num_levels = cfg.num_levels;
        const top_lvl = num_levels - 1;
        const dt_bytes: u64 = @intCast(dtype.byteSize());
        const layers: u64 = @intCast(cfg.n_layers);
        const kv_dim: u64 = @intCast(cfg.n_kv_heads * cfg.head_dim);
        const release_lower = (session_cfg.mode == .rec_gen) and !session_cfg.retain_encoder_for_multiturn;

        var levels: [MAX_LEVELS]LevelMemoryEstimate = @splat(.{});
        var enc_log_total: u64 = 0;
        var dec_log_total: u64 = 0;
        var enc_alloc_steady: u64 = 0;
        var enc_alloc_peak: u64 = 0;
        var dec_alloc_total: u64 = 0;
        var open_steady: u64 = 0;
        var open_peak: u64 = 0;

        var max_local_win: usize = 1;
        var max_flat_in: usize = 1;

        for (0..num_levels) |lvl| {
            const stride = try cfg.cumStride(lvl + 1);
            const enc_cap = session_cfg.max_context_tokens / stride;
            const enc_layer_bytes = @as(u64, @intCast(enc_cap)) * kv_dim * dt_bytes;
            const enc_k_bytes = layers * enc_layer_bytes;
            const enc_logical = 2 * enc_k_bytes;
            const enc_buf_logical = if (enc_cap == 0) 0 else align16(enc_k_bytes) + enc_k_bytes;
            const enc_alloc = alignPage(enc_buf_logical);
            const is_lower = lvl < top_lvl;
            const enc_steady = if (release_lower and is_lower) 0 else enc_alloc;
            const enc_log_steady = if (release_lower and is_lower) 0 else enc_logical;

            const dec_cap = cfg.prefix_lens[lvl] + cfg.chunk_sizes[lvl] - 1;
            const dec_layer_bytes = @as(u64, @intCast(dec_cap)) * kv_dim * dt_bytes;
            const dec_k_bytes = layers * dec_layer_bytes;
            const dec_logical = 2 * dec_k_bytes;
            const dec_buf_logical = align16(dec_k_bytes) + dec_k_bytes;
            const dec_alloc = alignPage(dec_buf_logical);

            levels[lvl] = .{
                .enc_kv_capacity = enc_cap,
                .enc_kv_logical_bytes = enc_log_steady,
                .enc_kv_allocated_est_bytes = enc_steady,
                .enc_kv_prefill_allocated_est_bytes = enc_alloc,
                .dec_kv_capacity = dec_cap,
                .dec_kv_logical_bytes = dec_logical,
                .dec_kv_allocated_est_bytes = dec_alloc,
            };

            enc_log_total += enc_log_steady;
            dec_log_total += dec_logical;
            enc_alloc_steady += enc_steady;
            enc_alloc_peak += enc_alloc;
            dec_alloc_total += dec_alloc;

            if (lvl >= 1) {
                const open_bytes = alignPage(@as(u64, @intCast(cfg.chunk_sizes[lvl] * cfg.d_model)) * dt_bytes);
                open_peak += open_bytes;
                if (!release_lower) {
                    open_steady += open_bytes;
                }
            }

            if (dec_cap > max_local_win) max_local_win = dec_cap;
            const flat_in = cfg.chunk_sizes[lvl] * cfg.chunkerInputDim(lvl);
            if (flat_in > max_flat_in) max_flat_in = flat_in;
        }

        // RecGen open_bottleneck buffer
        if (session_cfg.mode == .rec_gen) {
            const b_dim: usize = if (num_levels == 1) cfg.d0Dec() else cfg.d_model;
            const b_bytes = alignPage(@as(u64, @intCast(cfg.chunk_sizes[top_lvl] * b_dim)) * dt_bytes);
            open_peak += b_bytes;
            open_steady += b_bytes;
        }

        // Persistent state_buf + decode_arena + token_staging + logits_readback
        const meta_size = try cfg.metaContextSize();
        const max_meta_chunks: usize = if (session_cfg.mode == .hier_gen_meta)
            @max(meta_size / cfg.chunk_sizes[0], 1)
        else
            1;
        const max_decode_seq = @max(max_local_win, max_meta_chunks);

        var state_logical: u64 = 0;
        for (0..num_levels) |lvl| {
            state_logical = align16(state_logical) + @as(u64, @intCast(cfg.d_model)) * dt_bytes;
            state_logical = align16(state_logical) + @as(u64, @intCast(cfg.prefix_lens[lvl] * cfg.decoderDimAt(lvl))) * dt_bytes;
        }
        state_logical = align16(state_logical) + @as(u64, @intCast(cfg.d0Dec())) * dt_bytes;

        const d: u64 = @intCast(cfg.d_model);
        const q_dim: u64 = @intCast(cfg.n_heads * cfg.head_dim);
        const ff: u64 = @intCast(cfg.d_ff);
        const seq_u: u64 = @intCast(max_decode_seq);
        const tf_elems = seq_u * (5 * d + 2 * q_dim + 2 * kv_dim + 2 * ff);
        const extra_elems = @as(u64, @intCast(max_meta_chunks)) * (2 * d + @as(u64, @intCast(max_flat_in))) +
            @as(u64, @intCast(if (session_cfg.mode == .hier_gen_meta) meta_size else cfg.chunk_sizes[0])) * @as(u64, @intCast(cfg.d_0_enc)) +
            2 * @as(u64, @intCast(max_local_win)) * d + d;
        const decode_arena_bytes = alignPage((tf_elems + extra_elems) * dt_bytes);

        const tok_cap = @max(if (session_cfg.mode == .hier_gen_meta) meta_size else cfg.chunk_sizes[0], 64);
        const tok_staging_bytes = alignPage(@as(u64, @intCast(tok_cap)) * @sizeOf(u32));
        const logits_bytes = alignPage(@as(u64, @intCast(cfg.vocab_size)) * @sizeOf(f32));
        const scratch_staging = alignPage(state_logical) + decode_arena_bytes + tok_staging_bytes + logits_bytes;

        const steady_total = enc_alloc_steady + dec_alloc_total + open_steady + scratch_staging;
        const peak_total = enc_alloc_peak + dec_alloc_total + open_peak + scratch_staging;

        return .{
            .num_levels = num_levels,
            .dtype = dtype,
            .mode = session_cfg.mode,
            .max_context_tokens = session_cfg.max_context_tokens,
            .levels = levels,
            .total_enc_kv_logical_bytes = enc_log_total,
            .total_dec_kv_logical_bytes = dec_log_total,
            .total_kv_logical_bytes = enc_log_total + dec_log_total,
            .total_enc_kv_allocated_est_bytes = enc_alloc_steady,
            .peak_prefill_enc_kv_allocated_est_bytes = enc_alloc_peak,
            .total_dec_kv_allocated_est_bytes = dec_alloc_total,
            .open_state_allocated_est_bytes = open_steady,
            .peak_prefill_open_state_allocated_est_bytes = open_peak,
            .scratch_and_staging_allocated_est_bytes = scratch_staging,
            .steady_state_total_bytes = steady_total,
            .admission_peak_bytes = peak_total,
        };
    }
};

pub const BudgetSnapshot = struct {
    max_budget_bytes: u64,
    weights_allocated_bytes: u64,
    reserved_session_bytes: u64,
    peak_reserved_session_bytes: u64,
    available_bytes: u64,
    active_sessions: usize,
    peak_active_sessions: usize,
    device_tracked_logical_bytes: u64,
    device_tracked_allocated_bytes: u64,
    device_live_buffers: usize,
    driver_current_allocated_bytes: u64,
    recommended_max_working_set_bytes: u64,
};

/// Tracks and enforces unified-memory admission budgets for concurrent Metal PHOTON sessions,
/// reporting logical, reserved, tracked Metal allocated, and driver-resident bytes separately.
pub const MemoryBudget = struct {
    max_budget_bytes: u64,
    weights_allocated_bytes: u64,
    reserved_bytes: u64 = 0,
    peak_reserved_bytes: u64 = 0,
    active_sessions: usize = 0,
    peak_active_sessions: usize = 0,
    admitted_total: u64 = 0,
    rejected_total: u64 = 0,

    pub fn initForDevice(
        device: *const metal.Device,
        weights: *const metal.MetalPhotonWeights,
        explicit_budget_bytes: ?u64,
    ) SchedulerError!MemoryBudget {
        const default_cap = (device.info.recommended_max_working_set_size * DEFAULT_WORKING_SET_NUM) / DEFAULT_WORKING_SET_DEN;
        const limit = explicit_budget_bytes orelse default_cap;
        if (limit == 0) return error.InvalidSchedulerConfig;
        return .{
            .max_budget_bytes = limit,
            .weights_allocated_bytes = weights.allocatedBytes(),
        };
    }

    pub fn refreshWeightsBytes(self: *MemoryBudget, weights: *const metal.MetalPhotonWeights) void {
        self.weights_allocated_bytes = weights.allocatedBytes();
    }

    /// Bytes available for new session reservations under `max_budget_bytes`.
    pub fn availableBytes(self: *const MemoryBudget) u64 {
        const used = self.reserved_bytes;
        return self.max_budget_bytes -| used;
    }

    /// Returns true if a single session of `bytes` can EVER fit inside the configured budget.
    pub fn canEverFit(self: *const MemoryBudget, bytes: u64) bool {
        return bytes <= self.max_budget_bytes;
    }

    /// Returns true if `bytes` fits within currently available budget headroom.
    pub fn canAdmit(self: *const MemoryBudget, bytes: u64) bool {
        return bytes <= self.availableBytes();
    }

    pub fn reserve(self: *MemoryBudget, bytes: u64) SchedulerError!void {
        if (!self.canAdmit(bytes)) {
            self.rejected_total += 1;
            return error.MemoryBudgetExceeded;
        }
        self.reserved_bytes += bytes;
        if (self.reserved_bytes > self.peak_reserved_bytes) {
            self.peak_reserved_bytes = self.reserved_bytes;
        }
        self.active_sessions += 1;
        if (self.active_sessions > self.peak_active_sessions) {
            self.peak_active_sessions = self.active_sessions;
        }
        self.admitted_total += 1;
    }

    /// Adjusts an active session's reservation down (e.g., immediately after `.rec_gen` releases
    /// lower-encoder GPU KV buffers post-prefill).
    pub fn shrinkReservation(self: *MemoryBudget, old_bytes: u64, new_bytes: u64) void {
        if (new_bytes < old_bytes) {
            self.reserved_bytes -|= (old_bytes - new_bytes);
        }
    }

    pub fn release(self: *MemoryBudget, bytes: u64) void {
        self.reserved_bytes -|= bytes;
        self.active_sessions -|= 1;
    }

    pub fn snapshot(
        self: *const MemoryBudget,
        device: *const metal.Device,
        weights: *const metal.MetalPhotonWeights,
    ) BudgetSnapshot {
        return .{
            .max_budget_bytes = self.max_budget_bytes,
            .weights_allocated_bytes = weights.allocatedBytes(),
            .reserved_session_bytes = self.reserved_bytes,
            .peak_reserved_session_bytes = self.peak_reserved_bytes,
            .available_bytes = self.availableBytes(),
            .active_sessions = self.active_sessions,
            .peak_active_sessions = self.peak_active_sessions,
            .device_tracked_logical_bytes = device.accounting.totalLogicalBytes(),
            .device_tracked_allocated_bytes = device.accounting.totalAllocatedBytes(),
            .device_live_buffers = device.accounting.live_buffer_count,
            .driver_current_allocated_bytes = device.driverCurrentAllocatedBytes(),
            .recommended_max_working_set_bytes = device.info.recommended_max_working_set_size,
        };
    }
};
