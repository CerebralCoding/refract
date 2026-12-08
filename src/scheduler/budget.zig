const std = @import("std");
const core = @import("../core/mod.zig");
const photon = @import("../photon/mod.zig");
const generation = @import("../generation/mod.zig");
const metal = @import("../metal/mod.zig");
const vision = @import("../vision/mod.zig");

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

// ---------------------------------------------------------------------------
// V5 Multimodal Memory Budget (Image / 1..64-Frame Video & Dual-Release RecGen)
// ---------------------------------------------------------------------------

pub const MultimodalWorkload = struct {
    num_frames: usize = 1,
    text_tokens: usize = 4096,
    kv_dtype: core.DType = .bf16,
    weight_precision: metal.photon_weights.WeightPrecision = .i8_row_f16,
    mode: generation.GenerationMode = .rec_gen,
    release_vision_after_prefill: bool = true,
    release_lower_encoders_after_prefill: bool = true,
};

pub const MultimodalWeightResidency = struct {
    precision: metal.photon_weights.WeightPrecision,
    vision_tower_bytes: u64,
    lower_encoder_bytes: u64,
    core_decode_bytes: u64,
    peak_prefill_weights_bytes: u64,
    steady_state_weights_bytes: u64,
    dual_released_weight_bytes: u64,
};

pub const MultimodalSessionEstimate = struct {
    num_frames: usize,
    text_tokens: usize,
    patches_per_frame: u64,
    total_patches: u64,
    visual_tokens_per_frame: u64,
    total_visual_tokens: u64,
    level_slots: [MAX_LEVELS]u64,
    top_visual_slots: u64,
    top_total_slots: u64,
    patch_to_top_kv_compression_ratio: f64,
    vit_peak_scratch_bytes_per_tile: u64,
    kv_lower_logical_bytes: u64,
    kv_top_logical_bytes: u64,
    kv_dec_local_logical_bytes: u64,
    peak_prefill_kv_logical_bytes: u64,
    steady_state_kv_logical_bytes: u64,
    peak_prefill_session_bytes: u64,
    steady_state_session_bytes: u64,
};

pub const MultimodalCapacityEstimate = struct {
    concurrency: usize,
    budget_bytes: u64,
    weights: MultimodalWeightResidency,
    session: MultimodalSessionEstimate,
    /// Peak unified-memory footprint assuming serialized/chunked ViT prefill across concurrent sessions
    /// (`weights_peak + concurrency * steady_session + 1 * single_session_prefill_transient`).
    peak_prefill_total_bytes: u64,
    /// Steady-state decode footprint after dual post-prefill release (`weights_steady + concurrency * steady_session`).
    steady_state_total_bytes: u64,
    fits_budget: bool,
    max_concurrent_sessions_in_budget: usize,
};

/// Exact multimodal unified-memory budget estimator for image and 1..64-frame video workloads
/// (ADR-0001 §2.5 & VISION_PLAN.md §4), accounting for per-tile ViT peak scratch, `KV^(1..L)`,
/// $O(1)$ local decoder caches, `64x` patch-to-KV compression, and dual post-prefill RecGen release.
pub const MultimodalBudget = struct {
    fn linearBytes(rows: u64, cols: u64, precision: metal.photon_weights.WeightPrecision) u64 {
        return switch (precision) {
            .f32 => rows * cols * @sizeOf(f32),
            .i8_row, .i8_row_f16 => rows * cols * @sizeOf(i8) + rows * @sizeOf(f32),
        };
    }

    fn stackBytes(cfg: *const photon.PhotonConfig, precision: metal.photon_weights.WeightPrecision) u64 {
        const d: u64 = @intCast(cfg.d_model);
        const ff: u64 = @intCast(cfg.d_ff);
        const q_dim: u64 = @intCast(cfg.n_heads * cfg.head_dim);
        const kv_dim: u64 = @intCast(cfg.n_kv_heads * cfg.head_dim);
        const layers: u64 = @intCast(cfg.n_layers);

        const per_layer: u64 = 2 * d * @sizeOf(f32) + // attn_norm + ffn_norm
            linearBytes(q_dim, d, precision) + // w_q
            linearBytes(kv_dim, d, precision) + // w_k
            linearBytes(kv_dim, d, precision) + // w_v
            linearBytes(d, q_dim, precision) + // w_o
            linearBytes(ff, d, precision) + // w_gate
            linearBytes(ff, d, precision) + // w_up
            linearBytes(d, ff, precision); // w_down
        return layers * per_layer + d * @sizeOf(f32); // + final_norm
    }

    fn chunkerBytes(cfg: *const photon.PhotonConfig, lvl: usize, precision: metal.photon_weights.WeightPrecision) u64 {
        const d: u64 = @intCast(cfg.d_model);
        const in_flat: u64 = @intCast(cfg.chunk_sizes[lvl] * cfg.chunkerInputDim(lvl));
        return switch (cfg.chunkerTypeAt(lvl)) {
            .concat => 0,
            .rmsnorm_linear => in_flat * @sizeOf(f32) + linearBytes(d, in_flat, precision) + d * @sizeOf(f32),
            .pos_linear => in_flat * @sizeOf(f32) + linearBytes(d, in_flat, precision) + d * @sizeOf(f32),
            .linear => linearBytes(d, in_flat, precision) + d * @sizeOf(f32),
        };
    }

    /// Computes exact 3-group weight residency (`vision_tower`, `lower_encoder`, `core_decode`)
    /// and dual post-prefill release savings.
    pub fn estimateWeights(
        lm_cfg: *const photon.PhotonConfig,
        vis_cfg: *const vision.VisionConfig,
        workload: MultimodalWorkload,
    ) (photon.PhotonError || vision.VisionConfigError)!MultimodalWeightResidency {
        try lm_cfg.validate();
        try vis_cfg.validate();

        const prec = workload.weight_precision;
        const d_v: u64 = vis_cfg.vision_hidden_dim;
        const d_ff_v: u64 = vis_cfg.vision_mlp_dim;
        const p: u64 = vis_cfg.patch_size;
        const n_p: u64 = try vis_cfg.numPatches();
        const proj_in: u64 = try vis_cfg.projectorInputDim();
        const proj_out: u64 = vis_cfg.lm_hidden_dim;

        // 1. vision_tower_group (matches MetalVisionWeights packing)
        var vis_bytes: u64 = 0;
        vis_bytes += (d_v * 3 * p * p + d_v + n_p * d_v) * @sizeOf(f32);
        const vis_per_layer: u64 = (4 * d_v + 4 * d_v + d_ff_v + d_v) * @sizeOf(f32) + // LN1/2 + QKVO/FC biases
            4 * linearBytes(d_v, d_v, prec) +
            linearBytes(d_ff_v, d_v, prec) +
            linearBytes(d_v, d_ff_v, prec);
        vis_bytes += @as(u64, vis_cfg.vision_layers) * vis_per_layer;
        vis_bytes += 2 * d_v * @sizeOf(f32); // post_ln
        vis_bytes += switch (vis_cfg.projector_type) {
            .linear_no_bias => linearBytes(proj_out, proj_in, prec),
            .linear_bias => linearBytes(proj_out, proj_in, prec) + proj_out * @sizeOf(f32),
            .mlp_gelu_2layer => blk: {
                const hid: u64 = vis_cfg.projector_hidden_dim;
                break :blk linearBytes(hid, proj_in, prec) + hid * @sizeOf(f32) +
                    linearBytes(proj_out, hid, prec) + proj_out * @sizeOf(f32);
            },
        };
        const vision_alloc = alignPage(vis_bytes);

        // 2. lower_encoder_group + core_decode_group (matches MetalPhotonWeights packing)
        const num_levels = lm_cfg.num_levels;
        const top_lvl = num_levels - 1;
        const vocab: u64 = @intCast(lm_cfg.vocab_size);
        const d_0_enc: u64 = @intCast(lm_cfg.d_0_enc);
        const d_0_dec: u64 = @intCast(lm_cfg.d0Dec());
        const d_model: u64 = @intCast(lm_cfg.d_model);

        var lower_bytes: u64 = 0;
        var core_bytes: u64 = 0;

        if (num_levels >= 2) {
            lower_bytes += vocab * d_0_enc * @sizeOf(f32); // enc_embed
            for (0..top_lvl) |lvl| {
                lower_bytes += chunkerBytes(lm_cfg, lvl, prec);
                lower_bytes += stackBytes(lm_cfg, prec);
            }
        } else {
            core_bytes += vocab * d_0_enc * @sizeOf(f32);
        }

        // Top encoder + chunker[top_lvl]
        core_bytes += chunkerBytes(lm_cfg, top_lvl, prec);
        core_bytes += stackBytes(lm_cfg, prec);

        // All converters + decoders + dec_embed + lm_head + start_latent
        for (0..num_levels) |lvl| {
            const conv_out: u64 = @intCast(lm_cfg.prefix_lens[lvl] * lm_cfg.decoderDimAt(lvl));
            core_bytes += linearBytes(conv_out, d_model, prec) + conv_out * @sizeOf(f32);
            core_bytes += stackBytes(lm_cfg, prec);
        }
        core_bytes += vocab * d_0_dec * @sizeOf(f32); // dec_embed (FP32)
        core_bytes += linearBytes(vocab, d_0_dec, prec); // lm_head
        if (lm_cfg.start_latent_mode == .learned) {
            core_bytes += d_model * @sizeOf(f32);
        }

        const lower_alloc = alignPage(lower_bytes);
        const core_alloc = alignPage(core_bytes);
        const peak_w = vision_alloc + lower_alloc + core_alloc;

        const rel_vis = workload.release_vision_after_prefill;
        const rel_lower = (workload.mode == .rec_gen) and workload.release_lower_encoders_after_prefill;
        const steady_w = core_alloc +
            (if (rel_vis) @as(u64, 0) else vision_alloc) +
            (if (rel_lower) @as(u64, 0) else lower_alloc);

        return .{
            .precision = prec,
            .vision_tower_bytes = vision_alloc,
            .lower_encoder_bytes = lower_alloc,
            .core_decode_bytes = core_alloc,
            .peak_prefill_weights_bytes = peak_w,
            .steady_state_weights_bytes = steady_w,
            .dual_released_weight_bytes = peak_w - steady_w,
        };
    }

    /// Computes exact per-session multimodal memory requirements for `1..64+` image/video frames,
    /// including per-tile ViT peak scratch, `KV^(1..L)`, $O(1)$ local decoder KV, and patch-to-KV compression.
    pub fn estimateSession(
        lm_cfg: *const photon.PhotonConfig,
        vis_cfg: *const vision.VisionConfig,
        workload: MultimodalWorkload,
    ) (photon.PhotonError || vision.VisionConfigError || SchedulerError)!MultimodalSessionEstimate {
        try lm_cfg.validate();
        try vis_cfg.validate();
        if (workload.num_frames == 0) return error.InvalidSchedulerConfig;

        const num_levels = lm_cfg.num_levels;
        const top_lvl = num_levels - 1;
        const patches_per_frame = try vis_cfg.numPatches();
        const total_patches = patches_per_frame * @as(u64, @intCast(workload.num_frames));
        const vtok_per_frame = try vis_cfg.numVisualTokens();
        const total_vtok = vtok_per_frame * @as(u64, @intCast(workload.num_frames));

        const inj = try vis_cfg.injection_level.resolve(@intCast(num_levels));
        var level_slots: [MAX_LEVELS]u64 = @splat(0);
        var top_visual_slots: u64 = 0;

        if (inj == 0) {
            const c1: u64 = @intCast(lm_cfg.chunk_sizes[0]);
            level_slots[0] = (total_vtok + @as(u64, @intCast(workload.text_tokens))) / c1;
            for (1..num_levels) |lvl| {
                level_slots[lvl] = level_slots[lvl - 1] / @as(u64, @intCast(lm_cfg.chunk_sizes[lvl]));
            }
            const total_stride: u64 = @intCast(try lm_cfg.cumStride(num_levels));
            top_visual_slots = total_vtok / total_stride;
        } else if (inj == 1) {
            const c1: u64 = @intCast(lm_cfg.chunk_sizes[0]);
            level_slots[0] = total_vtok + (@as(u64, @intCast(workload.text_tokens)) / c1);
            var higher_stride: u64 = 1;
            for (1..num_levels) |lvl| {
                const c_l: u64 = @intCast(lm_cfg.chunk_sizes[lvl]);
                level_slots[lvl] = level_slots[lvl - 1] / c_l;
                higher_stride *= c_l;
            }
            top_visual_slots = total_vtok / higher_stride;
        } else {
            for (0..top_lvl) |lvl| {
                const s: u64 = @intCast(try lm_cfg.cumStride(lvl + 1));
                level_slots[lvl] = @as(u64, @intCast(workload.text_tokens)) / s;
            }
            const top_s: u64 = @intCast(try lm_cfg.cumStride(num_levels));
            level_slots[top_lvl] = total_vtok + (@as(u64, @intCast(workload.text_tokens)) / top_s);
            top_visual_slots = total_vtok;
        }

        const top_total_slots = level_slots[top_lvl];
        const compression_ratio: f64 = if (top_visual_slots > 0)
            @as(f64, @floatFromInt(total_patches)) / @as(f64, @floatFromInt(top_visual_slots))
        else
            0.0;

        // Per-slot KV size: 2 (K+V) * n_layers * n_kv_heads * head_dim * kv_dtype_bytes
        const dt_bytes: u64 = @intCast(workload.kv_dtype.byteSize());
        const per_slot_kv: u64 = 2 * @as(u64, @intCast(lm_cfg.n_layers)) *
            @as(u64, @intCast(lm_cfg.n_kv_heads * lm_cfg.head_dim)) * dt_bytes;

        var kv_lower_logical: u64 = 0;
        var kv_lower_alloc: u64 = 0;
        var kv_dec_logical: u64 = 0;
        var kv_dec_alloc: u64 = 0;

        for (0..num_levels) |lvl| {
            const enc_log = level_slots[lvl] * per_slot_kv;
            const enc_k = enc_log / 2;
            const enc_al = if (level_slots[lvl] == 0) 0 else alignPage(align16(enc_k) + enc_k);
            if (lvl < top_lvl) {
                kv_lower_logical += enc_log;
                kv_lower_alloc += enc_al;
            }

            const dec_cap: u64 = @intCast(lm_cfg.prefix_lens[lvl] + lm_cfg.chunk_sizes[lvl] - 1);
            const dec_log = dec_cap * per_slot_kv;
            const dec_k = dec_log / 2;
            kv_dec_logical += dec_log;
            kv_dec_alloc += alignPage(align16(dec_k) + dec_k);
        }

        const kv_top_logical = top_total_slots * per_slot_kv;
        const kv_top_k = kv_top_logical / 2;
        const kv_top_alloc = if (top_total_slots == 0) 0 else alignPage(align16(kv_top_k) + kv_top_k);

        // Per-tile ViT peak scratch (exact ScratchLayout + input RGB planar tile + projected output)
        const vit_scratch_raw = metal.vision_weights.ScratchLayout.requiredBytesForTiles(
            vis_cfg,
            1,
            vis_cfg.image_size,
            vis_cfg.image_size,
            workload.weight_precision,
        ) catch return error.InvalidSchedulerConfig;
        const tile_in_bytes: u64 = 3 * @as(u64, vis_cfg.image_size) * @as(u64, vis_cfg.image_size) * @sizeOf(f32);
        const tile_out_bytes: u64 = vtok_per_frame * @as(u64, vis_cfg.lm_hidden_dim) * @sizeOf(f32);
        const vit_peak_per_tile = alignPage(@intCast(vit_scratch_raw)) + alignPage(tile_in_bytes) + alignPage(tile_out_bytes);

        // Reuse SessionMemoryEstimate for exact decode arena + state + logits overhead
        const base_sess_est = try SessionMemoryEstimate.estimate(lm_cfg, .{
            .mode = workload.mode,
            .max_context_tokens = @max(workload.text_tokens, 16),
            .retain_encoder_for_multiturn = !workload.release_lower_encoders_after_prefill,
        }, workload.kv_dtype);
        const arena_and_open_steady = base_sess_est.open_state_allocated_est_bytes +
            base_sess_est.scratch_and_staging_allocated_est_bytes;
        const arena_and_open_peak = base_sess_est.peak_prefill_open_state_allocated_est_bytes +
            base_sess_est.scratch_and_staging_allocated_est_bytes;

        const rel_lower = (workload.mode == .rec_gen) and workload.release_lower_encoders_after_prefill;
        const peak_kv_logical = kv_lower_logical + kv_top_logical + kv_dec_logical;
        const steady_kv_logical = (if (rel_lower) @as(u64, 0) else kv_lower_logical) + kv_top_logical + kv_dec_logical;

        const peak_session = vit_peak_per_tile + kv_lower_alloc + kv_top_alloc + kv_dec_alloc + arena_and_open_peak;
        const steady_session = (if (rel_lower) @as(u64, 0) else kv_lower_alloc) + kv_top_alloc + kv_dec_alloc + arena_and_open_steady;

        return .{
            .num_frames = workload.num_frames,
            .text_tokens = workload.text_tokens,
            .patches_per_frame = patches_per_frame,
            .total_patches = total_patches,
            .visual_tokens_per_frame = vtok_per_frame,
            .total_visual_tokens = total_vtok,
            .level_slots = level_slots,
            .top_visual_slots = top_visual_slots,
            .top_total_slots = top_total_slots,
            .patch_to_top_kv_compression_ratio = compression_ratio,
            .vit_peak_scratch_bytes_per_tile = vit_peak_per_tile,
            .kv_lower_logical_bytes = kv_lower_logical,
            .kv_top_logical_bytes = kv_top_logical,
            .kv_dec_local_logical_bytes = kv_dec_logical,
            .peak_prefill_kv_logical_bytes = peak_kv_logical,
            .steady_state_kv_logical_bytes = steady_kv_logical,
            .peak_prefill_session_bytes = peak_session,
            .steady_state_session_bytes = steady_session,
        };
    }

    /// Computes multi-session unified-memory capacity for `c` concurrent multimodal/video sessions
    /// under `budget_bytes` (e.g., 80% of Apple M5 Max working set = `86.02 GiB`).
    pub fn estimateMultiSession(
        lm_cfg: *const photon.PhotonConfig,
        vis_cfg: *const vision.VisionConfig,
        workload: MultimodalWorkload,
        concurrency: usize,
        budget_bytes: u64,
    ) (photon.PhotonError || vision.VisionConfigError || SchedulerError)!MultimodalCapacityEstimate {
        if (concurrency == 0 or budget_bytes == 0) return error.InvalidSchedulerConfig;
        const w = try estimateWeights(lm_cfg, vis_cfg, workload);
        const s = try estimateSession(lm_cfg, vis_cfg, workload);

        const c_u64: u64 = @intCast(concurrency);
        const steady_total = w.steady_state_weights_bytes + c_u64 * s.steady_state_session_bytes;
        const prefill_transient = s.peak_prefill_session_bytes -| s.steady_state_session_bytes;
        const peak_total = w.peak_prefill_weights_bytes + c_u64 * s.steady_state_session_bytes + prefill_transient;

        const fits = (peak_total <= budget_bytes) and (steady_total <= budget_bytes);
        const max_c: usize = blk: {
            const fixed_overhead = w.peak_prefill_weights_bytes + prefill_transient;
            if (budget_bytes <= fixed_overhead or s.steady_state_session_bytes == 0) break :blk 0;
            const headroom = budget_bytes - fixed_overhead;
            break :blk @intCast(headroom / s.steady_state_session_bytes);
        };

        return .{
            .concurrency = concurrency,
            .budget_bytes = budget_bytes,
            .weights = w,
            .session = s,
            .peak_prefill_total_bytes = peak_total,
            .steady_state_total_bytes = steady_total,
            .fits_budget = fits,
            .max_concurrent_sessions_in_budget = max_c,
        };
    }
};
