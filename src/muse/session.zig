const std = @import("std");
const core = @import("../core/mod.zig");
const metal = @import("../metal/mod.zig");
const qwen38 = @import("../qwen38/mod.zig");
const config_mod = @import("config.zig");
const metal_kernels = @import("metal_kernels.zig");
const metal_weights = @import("metal_weights.zig");
const vision_mod = @import("vision.zig");

const Device = metal.Device;
const Buffer = metal.Buffer;
const BufferSlice = metal.BufferSlice;
const ComputeEncoder = metal.ComputeEncoder;
const KvPrecision = metal.KvPrecision;
const Int8KernelLib = metal.int8_kernels.Int8KernelLib;
const MetalError = core.MetalError;
const MuseConfig = config_mod.MuseConfig;
const MuseKvPrecision = config_mod.MuseKvPrecision;
const MuseKernelLib = metal_kernels.MuseKernelLib;
const MuseMetalWeights = metal_weights.MuseMetalWeights;
const MusePreprocessedImage = vision_mod.MusePreprocessedImage;
const HINT8_SEED = config_mod.HINT8_SEED;
const HINT8_BLOCK_SIZE = config_mod.HINT8_BLOCK_SIZE;

pub const DEFAULT_PREFILL_CHUNK: usize = 2048;
pub const INITIAL_GLOBAL_KV_CAP: usize = 4096;
pub const MAX_VERIFY_TOKENS: usize = 16;
pub const MAX_BATCH_SLOTS: usize = MuseMetalSession.MAX_BATCH_SLOTS;
pub const MAX_BATCH_VERIFY_ROWS: usize = MuseMetalSession.MAX_BATCH_VERIFY_ROWS;
pub const MAX_TAP_LAYERS: usize = qwen38.dflash2.MAX_DFLASH2_TAPS;
pub const MAX_GPU_PENALTY_BASE: usize = 32_768;
pub const MAX_GPU_PENALTY_DRAFT: usize = 512;
pub const SNAP_SWA_ROLLBACK_SLACK: usize = 256;

pub inline fn applyMuseLogitPostF32(raw: f32, output_multiplier: f32, softcap: f32) f32 {
    var v: f64 = @as(f64, raw) * @as(f64, output_multiplier);
    if (softcap > 0.0) {
        const sc: f64 = @floatCast(softcap);
        v = sc * std.math.tanh(v / sc);
    }
    return @floatCast(v);
}
const SDPA_MAX_SPLITS: usize = 64;
const SDPA_SPLITK_MAX_M: usize = 256;
const SDPA_SPLITK_BUDGET: usize = 2048; // FP32 fallback partial budget (~32 MiB @ hd=128, H=32)
const SDPA_SPLITK_BUDGET_F16: usize = 4096; // Normalized FP16 partial budget (exact same 32 MiB VRAM!)
const ARGMAX_SPLITV_SPLITS: usize = 32;

fn kvCapMaskU32(is_sliding: bool, kv_cap: usize) u32 {
    if (is_sliding and kv_cap > 0 and (kv_cap & (kv_cap - 1)) == 0) {
        return @intCast(kv_cap - 1);
    }
    return 0;
}

fn snapBalancedSplits(total_tiles: usize, desired_splits: usize, max_splits_budget: usize, min_tiles_per_split: usize) usize {
    if (total_tiles <= 1 or max_splits_budget <= 1 or desired_splits <= 1) return 1;
    const max_useful = @max(@as(usize, 1), total_tiles / @max(@as(usize, 1), min_tiles_per_split));
    const clamped = @min(max_splits_budget, @min(desired_splits, max_useful));
    if (clamped <= 1) return 1;
    const tiles_per_split = (total_tiles + clamped - 1) / clamped;
    const snapped = (total_tiles + tiles_per_split - 1) / tiles_per_split;
    return @max(@as(usize, 1), @min(max_splits_budget, snapped));
}

pub const VerifyPenaltySpec = struct {
    base_entries: []const metal_kernels.PenEntry = &.{},
    draft_entries: []const metal_kernels.DraftPenEntry = &.{},
    rep_penalty: f32 = 1.0,
    pres_penalty: f32 = 0.0,
    freq_penalty: f32 = 0.0,
};

pub const VerifyTopKResult = struct {
    ids: []const u32,
    vals: []const f32,
    flags: []const u32,
    logits: []const f32,
    top_k: usize,
};

pub const VerifyTopKStatsResult = struct {
    ids: []const u32,
    vals: []const f32,
    flags: []const u32,
    sum_exp: []const f32,
    logits: []const f32,
    top_k: usize,
    raw_logits_unscaled: bool = false,
};

const VerifyTopKBuffers = struct {
    part_ids: Buffer,
    part_vals: Buffer,
    part_flags: Buffer,
    part_max: Buffer,
    part_sum_exp: Buffer,
    out_ids: Buffer,
    out_vals: Buffer,
    out_flags: Buffer,
    out_sum_exp: Buffer,
    pen_base: Buffer,
    pen_draft: Buffer,

    fn init(device: *Device, max_rows: usize) MetalError!VerifyTopKBuffers {
        const splits = metal_kernels.TOPK_SPLITV_SPLITS;
        const max_k = metal_kernels.TOPK_SPLITV_MAX_K;
        var part_ids = try device.allocPrivate(max_rows * splits * max_k * @sizeOf(u32));
        errdefer part_ids.deinit();
        var part_vals = try device.allocPrivate(max_rows * splits * max_k * @sizeOf(f32));
        errdefer part_vals.deinit();
        var part_flags = try device.allocPrivate(max_rows * splits * @sizeOf(u32));
        errdefer part_flags.deinit();
        var part_max = try device.allocPrivate(max_rows * splits * @sizeOf(f32));
        errdefer part_max.deinit();
        var part_sum_exp = try device.allocPrivate(max_rows * splits * @sizeOf(f32));
        errdefer part_sum_exp.deinit();
        var out_ids = try device.allocShared(max_rows * max_k * @sizeOf(u32));
        errdefer out_ids.deinit();
        var out_vals = try device.allocShared(max_rows * max_k * @sizeOf(f32));
        errdefer out_vals.deinit();
        var out_flags = try device.allocShared(max_rows * @sizeOf(u32));
        errdefer out_flags.deinit();
        var out_sum_exp = try device.allocShared(max_rows * @sizeOf(f32));
        errdefer out_sum_exp.deinit();
        var pen_base = try device.allocShared(MAX_GPU_PENALTY_BASE * @sizeOf(metal_kernels.PenEntry));
        errdefer pen_base.deinit();
        const pen_draft = try device.allocShared(MAX_GPU_PENALTY_DRAFT * @sizeOf(metal_kernels.DraftPenEntry));
        return .{
            .part_ids = part_ids,
            .part_vals = part_vals,
            .part_flags = part_flags,
            .part_max = part_max,
            .part_sum_exp = part_sum_exp,
            .out_ids = out_ids,
            .out_vals = out_vals,
            .out_flags = out_flags,
            .out_sum_exp = out_sum_exp,
            .pen_base = pen_base,
            .pen_draft = pen_draft,
        };
    }

    fn deinit(self: *VerifyTopKBuffers) void {
        self.pen_draft.deinit();
        self.pen_base.deinit();
        self.out_sum_exp.deinit();
        self.out_flags.deinit();
        self.out_vals.deinit();
        self.out_ids.deinit();
        self.part_sum_exp.deinit();
        self.part_max.deinit();
        self.part_flags.deinit();
        self.part_vals.deinit();
        self.part_ids.deinit();
    }
};

const PostVerifyOp = union(enum) {
    logits,
    argmax,
    argmax_keep_logits,
    argmax_pen: struct {
        apply_penalties: bool,
        num_base_pen: usize,
        num_draft_pen: usize,
        rep_penalty: f32,
        pres_penalty: f32,
        freq_penalty: f32,
    },
    topk: struct {
        top_k: usize,
        apply_penalties: bool,
        num_base_pen: usize,
        num_draft_pen: usize,
        rep_penalty: f32,
        pres_penalty: f32,
        freq_penalty: f32,
    },
    topk_stats: struct {
        top_k: usize,
        inv_temp: f32,
        apply_penalties: bool,
        num_base_pen: usize,
        num_draft_pen: usize,
        rep_penalty: f32,
        pres_penalty: f32,
        freq_penalty: f32,
    },
};

pub const MuseSessionConfig = struct {
    max_seq: usize = 32768,
    initial_global_kv_cap: ?usize = null,
    max_prefill_chunk: usize = DEFAULT_PREFILL_CHUNK,
    max_verify_tokens: usize = MAX_VERIFY_TOKENS,
    kv_precision: KvPrecision = .i8,
    kv_format: ?MuseKvPrecision = null,

    pub fn resolvedKvFormat(self: MuseSessionConfig) MuseKvPrecision {
        return self.kv_format orelse MuseKvPrecision.fromMetalKvPrecision(self.kv_precision);
    }
};

fn kvRowBytes(head_dim: usize, kv_fmt: MuseKvPrecision) usize {
    return switch (kv_fmt) {
        .f32 => head_dim * @sizeOf(f32),
        .i8 => head_dim,
        .q4 => head_dim / 2,
    };
}

fn kvScaleRowBytes(head_dim: usize, kv_fmt: MuseKvPrecision) usize {
    return switch (kv_fmt) {
        .f32 => 0,
        .i8 => ((head_dim + 63) / 64) * @sizeOf(f16),
        .q4 => ((head_dim + config_mod.KV_Q4_GROUP_SIZE - 1) / config_mod.KV_Q4_GROUP_SIZE) * (2 * @sizeOf(f16)),
    };
}

fn computeSwaCap(sliding_window: usize, raw_cap: usize) usize {
    const base = @max(sliding_window, raw_cap);
    // Round up to a power of two so the GPU ring-buffer indexing uses a 1-cycle bitmask instead of `%`.
    if (base <= 65536) {
        return std.math.ceilPowerOfTwo(usize, base) catch base;
    }
    return ((base + 31) / 32) * 32;
}

const LayerKvState = struct {
    is_sliding: bool,
    kv_fmt: MuseKvPrecision,
    cap: usize, // power-of-two ring capacity for SWA, padded_seq for global layers
    k_cache: Buffer,
    v_cache: Buffer,
    k_scales: ?Buffer = null,
    v_scales: ?Buffer = null,

    fn init(device: *Device, cfg: *const MuseConfig, is_sliding: bool, cap_raw: usize, kv_fmt: MuseKvPrecision) MetalError!LayerKvState {
        const cap = if (is_sliding) computeSwaCap(cfg.sliding_window, cap_raw) else ((cap_raw + 31) / 32) * 32;
        const row_bytes = kvRowBytes(cfg.head_dim, kv_fmt);
        const kv_bytes = cfg.num_key_value_heads * cap * row_bytes;

        var kc = try device.allocPrivate(kv_bytes);
        errdefer kc.deinit();
        var vc = try device.allocPrivate(kv_bytes);
        errdefer vc.deinit();

        var ks: ?Buffer = null;
        errdefer if (ks) |*b| b.deinit();
        var vs: ?Buffer = null;
        errdefer if (vs) |*b| b.deinit();
        const sc_row_bytes = kvScaleRowBytes(cfg.head_dim, kv_fmt);
        if (sc_row_bytes > 0) {
            const sc_bytes = cfg.num_key_value_heads * cap * sc_row_bytes;
            ks = try device.allocPrivate(sc_bytes);
            vs = try device.allocPrivate(sc_bytes);
        }

        return .{
            .is_sliding = is_sliding,
            .kv_fmt = kv_fmt,
            .cap = cap,
            .k_cache = kc,
            .v_cache = vc,
            .k_scales = ks,
            .v_scales = vs,
        };
    }

    fn deinit(self: *LayerKvState) void {
        if (self.v_scales) |*b| b.deinit();
        if (self.k_scales) |*b| b.deinit();
        self.v_cache.deinit();
        self.k_cache.deinit();
    }
};

fn ensureKvSliceGlobalCapacity(
    allocator: std.mem.Allocator,
    device: *Device,
    cfg: *const MuseConfig,
    kv_slice: []LayerKvState,
    valid_len: usize,
    max_seq: usize,
    needed: usize,
) !void {
    if (needed > max_seq) return error.ContextLengthExceeded;

    var any_grow = false;
    for (kv_slice) |*lk| {
        if (!lk.is_sliding and needed > lk.cap) {
            any_grow = true;
            break;
        }
    }
    if (!any_grow) return;

    const next_states = try allocator.alloc(?LayerKvState, kv_slice.len);
    defer allocator.free(next_states);
    @memset(next_states, null);
    errdefer {
        for (next_states) |*ms| {
            if (ms.*) |*st| st.deinit();
        }
    }

    for (kv_slice, 0..) |*lk, li| {
        if (!lk.is_sliding and needed > lk.cap) {
            var new_cap = lk.cap;
            while (new_cap < needed) {
                new_cap = @min(max_seq, new_cap * 2);
            }
            next_states[li] = try LayerKvState.init(device, cfg, false, new_cap, lk.kv_fmt);
        }
    }

    // Batch all global layer KV copies into ONE CommandBuffer + ONE commitAndWait!
    if (valid_len > 0) {
        var cb = try device.beginCommandBuffer();
        defer cb.deinit();
        var blit = try cb.beginBlitEncoder();
        for (kv_slice, 0..) |*lk, li| {
            if (next_states[li]) |*next| {
                const copy_len = @min(valid_len, lk.cap);
                const row_bytes = kvRowBytes(cfg.head_dim, lk.kv_fmt);
                const sc_row_bytes = kvScaleRowBytes(cfg.head_dim, lk.kv_fmt);
                for (0..cfg.num_key_value_heads) |kvi| {
                    const src_off = kvi * lk.cap * row_bytes;
                    const dst_off = kvi * next.cap * row_bytes;
                    try blit.copy(&lk.k_cache, src_off, &next.k_cache, dst_off, copy_len * row_bytes);
                    try blit.copy(&lk.v_cache, src_off, &next.v_cache, dst_off, copy_len * row_bytes);
                    if (sc_row_bytes > 0) {
                        const sc_src = kvi * lk.cap * sc_row_bytes;
                        const sc_dst = kvi * next.cap * sc_row_bytes;
                        try blit.copy(&lk.k_scales.?, sc_src, &next.k_scales.?, sc_dst, copy_len * sc_row_bytes);
                        try blit.copy(&lk.v_scales.?, sc_src, &next.v_scales.?, sc_dst, copy_len * sc_row_bytes);
                    }
                }
            }
        }
        blit.end();
        _ = try cb.commitAndWait(null, "muse_kv_grow");
    }

    for (kv_slice, 0..) |*lk, li| {
        if (next_states[li]) |next| {
            lk.deinit();
            lk.* = next;
        }
    }
}

/// Saved prefix KV cache snapshot for warm multi-turn / agentic prompt hits.
/// Zero-waste SWA storage: saves only active `min(pos, sliding_window)` entries per sliding layer!
pub const MusePrefixSnapshot = struct {
    allocator: std.mem.Allocator,
    pos: usize,
    swa_saved_len: usize,
    kv_precision: KvPrecision,
    kv_format: MuseKvPrecision,
    k_bufs: []Buffer,
    v_bufs: []Buffer,
    k_scale_bufs: []?Buffer,
    v_scale_bufs: []?Buffer,
    saved_lens: []usize,

    pub fn deinit(self: *MusePrefixSnapshot) void {
        for (self.k_bufs) |*b| b.deinit();
        for (self.v_bufs) |*b| b.deinit();
        for (self.k_scale_bufs) |*mb| if (mb.*) |*b| b.deinit();
        for (self.v_scale_bufs) |*mb| if (mb.*) |*b| b.deinit();
        self.allocator.free(self.k_bufs);
        self.allocator.free(self.v_bufs);
        self.allocator.free(self.k_scale_bufs);
        self.allocator.free(self.v_scale_bufs);
        self.allocator.free(self.saved_lens);
    }

    /// Maximum lossless rollback distance behind `self.pos`:
    /// `self.pos` when `self.pos <= self.swa_saved_len` (all entries present),
    /// otherwise `self.swa_saved_len -| sliding_window` (up to `SNAP_SWA_ROLLBACK_SLACK`).
    pub fn maxRollbackSlack(self: *const MusePrefixSnapshot, sliding_window: usize) usize {
        if (self.pos <= self.swa_saved_len) return self.pos;
        return self.swa_saved_len -| sliding_window;
    }

    pub fn gpuBytes(self: *const MusePrefixSnapshot) u64 {
        var total: u64 = 0;
        for (self.k_bufs) |*b| total += b.logical_bytes;
        for (self.v_bufs) |*b| total += b.logical_bytes;
        for (self.k_scale_bufs) |*mb| if (mb.*) |*b| {
            total += b.logical_bytes;
        };
        for (self.v_scale_bufs) |*mb| if (mb.*) |*b| {
            total += b.logical_bytes;
        };
        return total;
    }
};

const BatchSlotState = struct {
    kv: []LayerKvState,
    pos: usize = 0,
    active: bool = false,

    fn init(
        allocator: std.mem.Allocator,
        device: *Device,
        mc: *const MuseConfig,
        swa_cap: usize,
        init_global_cap: usize,
        kv_fmt: MuseKvPrecision,
    ) !BatchSlotState {
        const kv = try allocator.alloc(LayerKvState, mc.num_hidden_layers);
        var built: usize = 0;
        errdefer {
            for (kv[0..built]) |*lk| lk.deinit();
            allocator.free(kv);
        }
        for (0..mc.num_hidden_layers) |li| {
            const is_sliding = mc.layer_types[li] == .sliding_attention;
            kv[li] = try LayerKvState.init(device, mc, is_sliding, if (is_sliding) swa_cap else init_global_cap, kv_fmt);
            built += 1;
        }
        return .{ .kv = kv, .pos = 0, .active = false };
    }

    fn deinit(self: *BatchSlotState, allocator: std.mem.Allocator) void {
        for (self.kv) |*lk| lk.deinit();
        allocator.free(self.kv);
        self.kv = &.{};
        self.pos = 0;
        self.active = false;
    }
};

pub const MuseMetalSession = struct {
    pub const MAX_BATCH_SLOTS: usize = 8;
    pub const MAX_BATCH_VERIFY_ROWS: usize = 128;

    allocator: std.mem.Allocator,
    device: *Device,
    muse_k: *const MuseKernelLib,
    int8_k: *const Int8KernelLib,
    weights: *const MuseMetalWeights,
    session_cfg: MuseSessionConfig,
    kv_format: MuseKvPrecision,
    max_seq: usize,
    max_batch: usize,
    max_batch_verify_rows: usize,
    sdpa_splitk_rows: usize,
    sdpa_partial_budget: usize,
    init_global_cap: usize,
    swa_cap: usize,
    pos: usize = 0,

    kv: []LayerKvState,
    batch_slots: [MuseMetalSession.MAX_BATCH_SLOTS]?BatchSlotState = @splat(null),

    // Precomputed FP64-rounded per-layer RoPE inv_freq [num_layers, head_dim / 2] f32
    rope_inv_freq_buf: Buffer,
    // Shared per-chunk [max_batch, 2, 64] (cos, sin) table reused across all SWA layers
    rope_cs_buf: Buffer,
    shared_rope_layer: ?usize = null,
    shared_rope_theta: f32 = 0.0,
    sdpa_partial_f16_mode: bool = false,

    // Token IDs (double-buffered for 2-deep async prefill), multimodal scatter & batch prefill logit-gather staging
    tok_buf: Buffer, // [max_batch] u32
    tok_buf_alt: Buffer, // [max_batch] u32
    tok_buf_idx: u1 = 0,
    in_flight_prefill_cb: ?metal.CommandBuffer = null,
    img_slot_buf: Buffer, // [max_batch] u32
    gather_row_buf: Buffer, // [MAX_BATCH_SLOTS] u32
    vision_scratch: vision_mod.MuseVisionScratch = .{},

    // Layer activation buffers
    h_buf: Buffer, // [max_batch, hidden_size] f32
    q_buf: Buffer, // [max_batch, q_dim] f32
    q_half_gqa_buf: Buffer, // [max_batch, q_dim] f16 packed [n_kv, seq_len * gqa, 128] for prefill128
    k_buf: Buffer, // [max_batch, kv_dim] f32
    v_buf: Buffer, // [max_batch, kv_dim] f32
    gate_buf: Buffer, // [max_batch, q_dim] f32
    attn_out_buf: Buffer, // [max_batch, q_dim] f32
    proj_buf: Buffer, // [max_batch, hidden_size] f32
    mlp_gate_buf: Buffer, // [max_batch, intermediate_size] f32
    mlp_up_buf: Buffer, // [max_batch, intermediate_size] f32

    // HINT8-PC / W8A8 NAX rotation & quantization scratch
    x_rot_buf: Buffer, // [max_batch, max_k] f32
    x_i8_buf: Buffer, // [max_batch, max_k] i8
    x_sc_buf: Buffer, // [max_batch] f32
    part_amax_buf: Buffer, // [max_batch, max_part_amax] f32

    // Split-K SDPA partials (`sdpa_partial_budget` total M * num_splits rows)
    sdpa_partial_out: Buffer, // [sdpa_partial_budget, n_heads, head_dim] f16 (f16 mode) or f32 (fallback)
    sdpa_partial_ml: Buffer, // [sdpa_partial_budget, n_heads] float2(m_log2, l) (f16 mode)
    sdpa_partial_m: Buffer, // [sdpa_partial_budget, n_heads] f32 (fallback)
    sdpa_partial_l: Buffer, // [sdpa_partial_budget, n_heads] f32 (fallback)

    // Final logits & fast GPU greedy argmax / Split-V Top-K + penalties (shared for host readback)
    logits_buf: Buffer, // [max_batch_verify_rows, vocab_size] f32
    argmax_out_buf: Buffer, // [max_batch_verify_rows] u32
    argmax_part_v_buf: Buffer, // [max_batch_verify_rows, ARGMAX_SPLITV_SPLITS] f32
    argmax_part_i_buf: Buffer, // [max_batch_verify_rows, ARGMAX_SPLITV_SPLITS] u32
    verify_topk_bufs: ?VerifyTopKBuffers = null,
    last_topk_stats_raw_unscaled: bool = false,
    dummy_scale_buf: Buffer, // 64 bytes dummy binding when KV is f32

    // Optional DFlash-2 tap capture
    tap_layer_ids: [MAX_TAP_LAYERS]usize = @splat(0),
    num_tap_layers: usize = 0,
    tap_hidden_buf: ?Buffer = null, // [max_batch, num_tap_layers, hidden_size] f32
    tap_last_rows: usize = 0,

    pub fn init(
        allocator: std.mem.Allocator,
        device: *Device,
        muse_k: *const MuseKernelLib,
        int8_k: *const Int8KernelLib,
        weights: *const MuseMetalWeights,
        cfg: MuseSessionConfig,
    ) !MuseMetalSession {
        const mc = &weights.config;
        const kv_fmt = cfg.resolvedKvFormat();
        const max_seq = @max(cfg.max_seq, 64);
        const max_verify = @max(cfg.max_verify_tokens, 1);
        const max_batch_verify_rows = @max(max_verify, MuseMetalSession.MAX_BATCH_VERIFY_ROWS);
        const max_batch = @max(cfg.max_prefill_chunk, max_batch_verify_rows);
        const init_global_cap = @min(max_seq, cfg.initial_global_kv_cap orelse INITIAL_GLOBAL_KV_CAP);
        const swa_cap = computeSwaCap(mc.sliding_window, mc.sliding_window + max_batch);

        const kv = try allocator.alloc(LayerKvState, mc.num_hidden_layers);
        var built: usize = 0;
        errdefer {
            for (kv[0..built]) |*lk| lk.deinit();
            allocator.free(kv);
        }
        for (0..mc.num_hidden_layers) |li| {
            const is_sliding = mc.layer_types[li] == .sliding_attention;
            kv[li] = try LayerKvState.init(device, mc, is_sliding, if (is_sliding) swa_cap else init_global_cap, kv_fmt);
            built += 1;
        }

        // Precompute per-layer FP64-rounded RoPE inverse frequencies once at session init
        const half_hd = mc.head_dim / 2;
        var rope_inv_freq_buf = try device.allocShared(mc.num_hidden_layers * half_hd * @sizeOf(f32));
        errdefer rope_inv_freq_buf.deinit();
        {
            const dst = try rope_inv_freq_buf.asSliceMut(f32);
            const hd_f: f64 = @floatFromInt(mc.head_dim);
            for (0..mc.num_hidden_layers) |li| {
                const theta = mc.layer_rope_theta[li];
                const row = dst[li * half_hd .. (li + 1) * half_hd];
                if (theta > 0.0) {
                    const th_f: f64 = @floatCast(theta);
                    for (0..half_hd) |i| {
                        const exponent = @as(f64, @floatFromInt(2 * i)) / hd_f;
                        row[i] = @floatCast(1.0 / std.math.pow(f64, th_f, exponent));
                    }
                } else {
                    @memset(row, 0.0);
                }
            }
        }

        var shared_rope_layer: ?usize = null;
        var shared_rope_theta: f32 = 0.0;
        for (0..mc.num_hidden_layers) |li| {
            if (mc.layer_rope_theta[li] > 0.0) {
                shared_rope_layer = li;
                shared_rope_theta = mc.layer_rope_theta[li];
                break;
            }
        }
        var rope_cs_buf = try device.allocPrivate(if (mc.head_dim == 128 and shared_rope_layer != null)
            max_batch * 128 * @sizeOf(f32)
        else
            64);
        errdefer rope_cs_buf.deinit();

        const d = mc.hidden_size;
        const ff = mc.intermediate_size;
        const q_dim = mc.qDim();
        const kv_dim = mc.kvDim();
        const max_k = @max(d, @max(ff, q_dim));
        const max_part_amax = max_k / HINT8_BLOCK_SIZE;

        var tok_buf = try device.allocShared(max_batch * @sizeOf(u32));
        errdefer tok_buf.deinit();
        var tok_buf_alt = try device.allocShared(max_batch * @sizeOf(u32));
        errdefer tok_buf_alt.deinit();
        var img_slot_buf = try device.allocShared(max_batch * @sizeOf(u32));
        errdefer img_slot_buf.deinit();
        var gather_row_buf = try device.allocShared(MuseMetalSession.MAX_BATCH_SLOTS * @sizeOf(u32));
        errdefer gather_row_buf.deinit();
        var h_buf = try device.allocPrivate(max_batch * d * @sizeOf(f32));
        errdefer h_buf.deinit();
        var q_buf = try device.allocPrivate(max_batch * q_dim * @sizeOf(f32));
        errdefer q_buf.deinit();
        var q_half_gqa_buf = try device.allocPrivate(max_batch * q_dim * @sizeOf(f16));
        errdefer q_half_gqa_buf.deinit();
        var k_buf = try device.allocPrivate(max_batch * kv_dim * @sizeOf(f32));
        errdefer k_buf.deinit();
        var v_buf = try device.allocPrivate(max_batch * kv_dim * @sizeOf(f32));
        errdefer v_buf.deinit();
        var gate_buf = try device.allocPrivate(max_batch * q_dim * @sizeOf(f32));
        errdefer gate_buf.deinit();
        var attn_out_buf = try device.allocPrivate(max_batch * q_dim * @sizeOf(f32));
        errdefer attn_out_buf.deinit();
        var proj_buf = try device.allocPrivate(max_batch * d * @sizeOf(f32));
        errdefer proj_buf.deinit();
        const can_shrink_swiglu_bufs = (int8_k.hasW8A8PcNax() and
            muse_k.hasMatmulSwiglu64x128F16Out() and
            d >= 512 and
            (ff % 64) == 0 and
            (d % 256) == 0 and
            muse_k.canSinglePassFwhtI8PcF16(ff));
        const mlp_gate_bytes = if (can_shrink_swiglu_bufs)
            @max(max_batch * ff * @sizeOf(f16), @min(max_batch, @as(usize, 64)) * ff * @sizeOf(f32))
        else
            max_batch * ff * @sizeOf(f32);
        const mlp_up_bytes = if (can_shrink_swiglu_bufs)
            @min(max_batch, @as(usize, 64)) * ff * @sizeOf(f32)
        else
            max_batch * ff * @sizeOf(f32);
        const x_rot_rows = if (int8_k.hasW8A8PcNax())
            @max(@as(usize, 64), max_batch_verify_rows)
        else
            max_batch;
        var mlp_gate_buf = try device.allocPrivate(mlp_gate_bytes);
        errdefer mlp_gate_buf.deinit();
        var mlp_up_buf = try device.allocPrivate(mlp_up_bytes);
        errdefer mlp_up_buf.deinit();
        var x_rot_buf = try device.allocPrivate(x_rot_rows * max_k * @sizeOf(f32));
        errdefer x_rot_buf.deinit();
        var x_i8_buf = try device.allocPrivate(max_batch * max_k * @sizeOf(i8));
        errdefer x_i8_buf.deinit();
        var x_sc_buf = try device.allocPrivate(max_batch * @sizeOf(f32));
        errdefer x_sc_buf.deinit();
        var part_amax_buf = try device.allocPrivate(max_batch * max_part_amax * @sizeOf(f32));
        errdefer part_amax_buf.deinit();

        const has_nax_sdpa = (mc.head_dim == 128 and muse_k.hasSdpaNaxHd128());
        const sdpa_partial_f16_mode = (has_nax_sdpa and mc.gqaRatio() == 16 and muse_k.hasSdpaNaxHd128F16Partials());
        const sdpa_splitk_rows: usize = if (has_nax_sdpa)
            @min(max_batch, @max(SDPA_SPLITK_MAX_M, max_batch_verify_rows))
        else
            max_batch;
        const sdpa_partial_budget: usize = if (sdpa_partial_f16_mode)
            SDPA_SPLITK_BUDGET_F16
        else if (has_nax_sdpa)
            SDPA_SPLITK_BUDGET
        else
            @max(max_batch, SDPA_SPLITK_BUDGET);

        const po_elem_bytes: usize = if (sdpa_partial_f16_mode) @sizeOf(f16) else @sizeOf(f32);
        var sdpa_po = try device.allocPrivate(sdpa_partial_budget * mc.num_attention_heads * mc.head_dim * po_elem_bytes);
        errdefer sdpa_po.deinit();
        var sdpa_pml = try device.allocPrivate(if (sdpa_partial_f16_mode) sdpa_partial_budget * mc.num_attention_heads * 2 * @sizeOf(f32) else 64);
        errdefer sdpa_pml.deinit();
        var sdpa_pm = try device.allocPrivate(if (sdpa_partial_f16_mode) 64 else sdpa_partial_budget * mc.num_attention_heads * @sizeOf(f32));
        errdefer sdpa_pm.deinit();
        var sdpa_pl = try device.allocPrivate(if (sdpa_partial_f16_mode) 64 else sdpa_partial_budget * mc.num_attention_heads * @sizeOf(f32));
        errdefer sdpa_pl.deinit();

        var logits_buf = try device.allocShared(max_batch_verify_rows * mc.vocab_size * @sizeOf(f32));
        errdefer logits_buf.deinit();
        var argmax_out_buf = try device.allocShared(max_batch_verify_rows * @sizeOf(u32));
        errdefer argmax_out_buf.deinit();
        const argmax_part_cols = @max(ARGMAX_SPLITV_SPLITS, (mc.vocab_size + 31) / 32);
        var argmax_part_v_buf = try device.allocPrivate(max_batch_verify_rows * argmax_part_cols * @sizeOf(f32));
        errdefer argmax_part_v_buf.deinit();
        var argmax_part_i_buf = try device.allocPrivate(max_batch_verify_rows * argmax_part_cols * @sizeOf(u32));
        errdefer argmax_part_i_buf.deinit();
        const dummy_scale_buf = try device.allocPrivate(64);

        return .{
            .allocator = allocator,
            .device = device,
            .muse_k = muse_k,
            .int8_k = int8_k,
            .weights = weights,
            .session_cfg = cfg,
            .kv_format = kv_fmt,
            .max_seq = max_seq,
            .max_batch = max_batch,
            .max_batch_verify_rows = max_batch_verify_rows,
            .sdpa_splitk_rows = sdpa_splitk_rows,
            .sdpa_partial_budget = sdpa_partial_budget,
            .init_global_cap = init_global_cap,
            .swa_cap = swa_cap,
            .kv = kv,
            .rope_inv_freq_buf = rope_inv_freq_buf,
            .rope_cs_buf = rope_cs_buf,
            .shared_rope_layer = shared_rope_layer,
            .shared_rope_theta = shared_rope_theta,
            .sdpa_partial_f16_mode = sdpa_partial_f16_mode,
            .tok_buf = tok_buf,
            .tok_buf_alt = tok_buf_alt,
            .img_slot_buf = img_slot_buf,
            .gather_row_buf = gather_row_buf,
            .h_buf = h_buf,
            .q_buf = q_buf,
            .q_half_gqa_buf = q_half_gqa_buf,
            .k_buf = k_buf,
            .v_buf = v_buf,
            .gate_buf = gate_buf,
            .attn_out_buf = attn_out_buf,
            .proj_buf = proj_buf,
            .mlp_gate_buf = mlp_gate_buf,
            .mlp_up_buf = mlp_up_buf,
            .x_rot_buf = x_rot_buf,
            .x_i8_buf = x_i8_buf,
            .x_sc_buf = x_sc_buf,
            .part_amax_buf = part_amax_buf,
            .sdpa_partial_out = sdpa_po,
            .sdpa_partial_ml = sdpa_pml,
            .sdpa_partial_m = sdpa_pm,
            .sdpa_partial_l = sdpa_pl,
            .logits_buf = logits_buf,
            .argmax_out_buf = argmax_out_buf,
            .argmax_part_v_buf = argmax_part_v_buf,
            .argmax_part_i_buf = argmax_part_i_buf,
            .dummy_scale_buf = dummy_scale_buf,
        };
    }

    pub fn waitInFlightPrefill(self: *MuseMetalSession) MetalError!void {
        if (self.in_flight_prefill_cb) |*cb| {
            defer {
                cb.deinit();
                self.in_flight_prefill_cb = null;
            }
            _ = try cb.wait(null, "muse_prefill_async");
        }
    }

    pub fn deinit(self: *MuseMetalSession) void {
        self.waitInFlightPrefill() catch {};
        self.vision_scratch.deinit();
        for (&self.batch_slots) |*ms| {
            if (ms.*) |*st| {
                st.deinit(self.allocator);
                ms.* = null;
            }
        }
        if (self.tap_hidden_buf) |*b| b.deinit();
        if (self.verify_topk_bufs) |*tb| tb.deinit();
        self.dummy_scale_buf.deinit();
        self.argmax_part_i_buf.deinit();
        self.argmax_part_v_buf.deinit();
        self.argmax_out_buf.deinit();
        self.logits_buf.deinit();
        self.sdpa_partial_l.deinit();
        self.sdpa_partial_m.deinit();
        self.sdpa_partial_ml.deinit();
        self.sdpa_partial_out.deinit();
        self.part_amax_buf.deinit();
        self.x_sc_buf.deinit();
        self.x_i8_buf.deinit();
        self.x_rot_buf.deinit();
        self.mlp_up_buf.deinit();
        self.mlp_gate_buf.deinit();
        self.proj_buf.deinit();
        self.attn_out_buf.deinit();
        self.gate_buf.deinit();
        self.v_buf.deinit();
        self.k_buf.deinit();
        self.q_half_gqa_buf.deinit();
        self.q_buf.deinit();
        self.h_buf.deinit();
        self.gather_row_buf.deinit();
        self.img_slot_buf.deinit();
        self.tok_buf_alt.deinit();
        self.tok_buf.deinit();
        self.rope_cs_buf.deinit();
        self.rope_inv_freq_buf.deinit();
        for (self.kv) |*lk| lk.deinit();
        self.allocator.free(self.kv);
    }

    pub fn reset(self: *MuseMetalSession) void {
        self.waitInFlightPrefill() catch {};
        self.pos = 0;
        self.tap_last_rows = 0;
        self.shrinkGlobalKvToInitial();
    }

    fn shrinkGlobalKvToInitial(self: *MuseMetalSession) void {
        const target = self.init_global_cap;
        if (target == 0) return;
        const threshold = target *| 4;
        var any_oversized = false;
        for (self.kv) |*lk| {
            if (!lk.is_sliding and lk.cap > threshold) {
                any_oversized = true;
                break;
            }
        }
        if (!any_oversized) return;

        const next_states = self.allocator.alloc(?LayerKvState, self.kv.len) catch return;
        defer self.allocator.free(next_states);
        @memset(next_states, null);
        var failed = false;
        for (self.kv, 0..) |*lk, li| {
            if (!lk.is_sliding and lk.cap > threshold) {
                next_states[li] = LayerKvState.init(self.device, &self.weights.config, false, target, lk.kv_fmt) catch {
                    failed = true;
                    break;
                };
            }
        }
        if (failed) {
            for (next_states) |*ms| {
                if (ms.*) |*st| st.deinit();
            }
            return;
        }
        for (self.kv, 0..) |*lk, li| {
            if (next_states[li]) |next| {
                lk.deinit();
                lk.* = next;
            }
        }
    }

    pub fn rollbackTo(self: *MuseMetalSession, new_pos: usize) void {
        self.waitInFlightPrefill() catch {};
        if (new_pos <= self.pos) {
            self.pos = new_pos;
        }
    }

    pub fn ensureGlobalKvCapacity(self: *MuseMetalSession, needed: usize) !void {
        try self.waitInFlightPrefill();
        try ensureKvSliceGlobalCapacity(self.allocator, self.device, &self.weights.config, self.kv, self.pos, self.max_seq, needed);
    }

    fn layerRopeInvFreqSlice(self: *const MuseMetalSession, layer_idx: usize) BufferSlice {
        const half_hd = self.weights.config.head_dim / 2;
        return BufferSlice.at(&self.rope_inv_freq_buf, @as(u64, @intCast(layer_idx * half_hd * @sizeOf(f32))));
    }

    /// Enables capturing post-layer hidden states at `layer_ids` (e.g. `[1, 13, 25, 37, 49]`)
    /// into `tap_hidden_buf` for DFlash-2 speculative decoding.
    pub fn setTapLayers(self: *MuseMetalSession, layer_ids: []const usize) !void {
        if (layer_ids.len > MAX_TAP_LAYERS) return error.InvalidConfig;
        if (self.tap_hidden_buf) |*b| {
            b.deinit();
            self.tap_hidden_buf = null;
        }
        self.num_tap_layers = layer_ids.len;
        self.tap_last_rows = 0;
        if (layer_ids.len == 0) return;
        for (layer_ids, 0..) |lid, i| {
            if (lid >= self.weights.config.num_hidden_layers) return error.InvalidConfig;
            self.tap_layer_ids[i] = lid;
        }
        const bytes = self.max_batch * layer_ids.len * self.weights.config.hidden_size * @sizeOf(f32);
        self.tap_hidden_buf = try self.device.allocPrivate(bytes);
    }

    pub fn tappedHiddenBuffer(self: *const MuseMetalSession) ?BufferSlice {
        if (self.num_tap_layers == 0 or self.tap_last_rows == 0) return null;
        const b = &(self.tap_hidden_buf orelse return null);
        return BufferSlice.whole(b);
    }

    pub fn tappedHiddenRange(self: *const MuseMetalSession, count: usize) ?BufferSlice {
        if (self.num_tap_layers == 0 or count == 0 or count > self.tap_last_rows) return null;
        const b = &(self.tap_hidden_buf orelse return null);
        return BufferSlice.whole(b);
    }

    pub fn tappedHiddenTailRange(self: *const MuseMetalSession, tail_count: usize) ?BufferSlice {
        if (self.num_tap_layers == 0 or tail_count == 0 or tail_count > self.tap_last_rows) return null;
        const b = &(self.tap_hidden_buf orelse return null);
        const start_row = self.tap_last_rows - tail_count;
        const row_bytes: u64 = @intCast(self.num_tap_layers * self.weights.config.hidden_size * @sizeOf(f32));
        return BufferSlice.at(b, @as(u64, @intCast(start_row)) * row_bytes);
    }

    /// Zero-copy slice into `tap_hidden_buf` at packed row offset `row_offset` (for multi-slot DFlash-2 batching).
    pub fn batchSlotTappedSlice(self: *const MuseMetalSession, row_offset: usize, count: usize) ?BufferSlice {
        if (self.num_tap_layers == 0 or count == 0 or row_offset + count > self.tap_last_rows) return null;
        const b = &(self.tap_hidden_buf orelse return null);
        const row_bytes: u64 = @intCast(self.num_tap_layers * self.weights.config.hidden_size * @sizeOf(f32));
        return BufferSlice.at(b, @as(u64, @intCast(row_offset)) * row_bytes);
    }

    /// Zero-VRAM-duplication `TargetSharedRef` sharing Muse's Affine-U8-G64 `embed_tokens`
    /// and HINT8-PC `lm_head` with `DFlash2MetalSession`.
    pub fn sharedDFlash2Ref(
        self: *const MuseMetalSession,
        lm_head_view_storage: *qwen38.gdn_metal.MetalLinearWeight,
    ) qwen38.dflash2.TargetSharedRef {
        lm_head_view_storage.* = self.weights.lm_head.asLinearWeightView();
        return .{
            .embed_tokens = .{
                .affine_u8_g64 = .{
                    .weight = self.weights.embed_tokens.weightsSlice(),
                    .scales = self.weights.embed_tokens.scalesSlice(),
                    .biases = self.weights.embed_tokens.biasesSlice(),
                },
            },
            .lm_head = lm_head_view_storage,
        };
    }

    // ------------------------------------------------------------------------
    // Lazy Continuous-Batching Slot Pool (`0 .. MAX_BATCH_SLOTS - 1`)
    // ------------------------------------------------------------------------

    fn ensureBatchSlot(self: *MuseMetalSession, slot_idx: usize) !*BatchSlotState {
        if (slot_idx >= MuseMetalSession.MAX_BATCH_SLOTS) return error.InvalidConfig;
        if (self.batch_slots[slot_idx] == null) {
            self.batch_slots[slot_idx] = try BatchSlotState.init(
                self.allocator,
                self.device,
                &self.weights.config,
                self.swa_cap,
                self.init_global_cap,
                self.kv_format,
            );
        }
        return &self.batch_slots[slot_idx].?;
    }

    pub fn resetBatchSlot(self: *MuseMetalSession, slot_idx: usize) !void {
        const sl = try self.ensureBatchSlot(slot_idx);
        sl.pos = 0;
        sl.active = true;
    }

    pub fn releaseBatchSlot(self: *MuseMetalSession, slot_idx: usize) void {
        if (slot_idx >= MuseMetalSession.MAX_BATCH_SLOTS) return;
        if (self.batch_slots[slot_idx]) |*sl| {
            sl.pos = 0;
            sl.active = false;
            var grew = false;
            if (slot_idx == 0) {
                for (sl.kv) |*lk| {
                    if (!lk.is_sliding and lk.cap > self.init_global_cap) {
                        grew = true;
                        break;
                    }
                }
            }
            if (slot_idx != 0 or grew) {
                sl.deinit(self.allocator);
                self.batch_slots[slot_idx] = null;
            }
        }
    }

    pub fn batchSlotPos(self: *const MuseMetalSession, slot_idx: usize) usize {
        if (slot_idx >= MuseMetalSession.MAX_BATCH_SLOTS) return 0;
        if (self.batch_slots[slot_idx]) |*sl| return sl.pos;
        return 0;
    }

    pub fn rollbackBatchSlot(self: *MuseMetalSession, slot_idx: usize, new_pos: usize) void {
        if (slot_idx >= MuseMetalSession.MAX_BATCH_SLOTS) return;
        if (self.batch_slots[slot_idx]) |*sl| {
            if (new_pos <= sl.pos) sl.pos = new_pos;
        }
    }

    pub fn prepareCopyFromSessionToBatchSlot(self: *MuseMetalSession, slot_idx: usize) !void {
        try self.waitInFlightPrefill();
        const sl = try self.ensureBatchSlot(slot_idx);
        if (self.pos > 0) {
            try ensureKvSliceGlobalCapacity(self.allocator, self.device, &self.weights.config, sl.kv, 0, self.max_seq, self.pos);
        }
    }

    /// Encodes main-session KV copy blits into `slot_idx` on a caller-owned `BlitEncoder`
    /// so target + DFlash-2 handovers share ONE CommandBuffer + ONE wait.
    pub fn encodeCopyFromSessionToBatchSlot(self: *MuseMetalSession, slot_idx: usize, blit: *metal.BlitEncoder) !void {
        const sl = try self.ensureBatchSlot(slot_idx);
        const mc = &self.weights.config;
        if (self.pos > 0) {
            const row_bytes = kvRowBytes(mc.head_dim, self.kv_format);
            const sc_row_bytes = kvScaleRowBytes(mc.head_dim, self.kv_format);

            for (0..mc.num_hidden_layers) |li| {
                const src = &self.kv[li];
                const dst = &sl.kv[li];
                if (src.is_sliding) {
                    const active_len = @min(self.pos, mc.sliding_window);
                    const win_start = self.pos - active_len;
                    const start_slot = win_start % src.cap;
                    const first_part = @min(active_len, src.cap - start_slot);
                    const second_part = active_len - first_part;
                    for (0..mc.num_key_value_heads) |kvi| {
                        const s_base = kvi * src.cap * row_bytes;
                        const d_base = kvi * dst.cap * row_bytes;
                        try blit.copy(&src.k_cache, s_base + start_slot * row_bytes, &dst.k_cache, d_base + start_slot * row_bytes, first_part * row_bytes);
                        try blit.copy(&src.v_cache, s_base + start_slot * row_bytes, &dst.v_cache, d_base + start_slot * row_bytes, first_part * row_bytes);
                        if (second_part > 0) {
                            try blit.copy(&src.k_cache, s_base, &dst.k_cache, d_base, second_part * row_bytes);
                            try blit.copy(&src.v_cache, s_base, &dst.v_cache, d_base, second_part * row_bytes);
                        }
                        if (sc_row_bytes > 0) {
                            const ss_base = kvi * src.cap * sc_row_bytes;
                            const ds_base = kvi * dst.cap * sc_row_bytes;
                            try blit.copy(&src.k_scales.?, ss_base + start_slot * sc_row_bytes, &dst.k_scales.?, ds_base + start_slot * sc_row_bytes, first_part * sc_row_bytes);
                            try blit.copy(&src.v_scales.?, ss_base + start_slot * sc_row_bytes, &dst.v_scales.?, ds_base + start_slot * sc_row_bytes, first_part * sc_row_bytes);
                            if (second_part > 0) {
                                try blit.copy(&src.k_scales.?, ss_base, &dst.k_scales.?, ds_base, second_part * sc_row_bytes);
                                try blit.copy(&src.v_scales.?, ss_base, &dst.v_scales.?, ds_base, second_part * sc_row_bytes);
                            }
                        }
                    }
                } else {
                    for (0..mc.num_key_value_heads) |kvi| {
                        try blit.copy(&src.k_cache, kvi * src.cap * row_bytes, &dst.k_cache, kvi * dst.cap * row_bytes, self.pos * row_bytes);
                        try blit.copy(&src.v_cache, kvi * src.cap * row_bytes, &dst.v_cache, kvi * dst.cap * row_bytes, self.pos * row_bytes);
                        if (sc_row_bytes > 0) {
                            try blit.copy(&src.k_scales.?, kvi * src.cap * sc_row_bytes, &dst.k_scales.?, kvi * dst.cap * sc_row_bytes, self.pos * sc_row_bytes);
                            try blit.copy(&src.v_scales.?, kvi * src.cap * sc_row_bytes, &dst.v_scales.?, kvi * dst.cap * sc_row_bytes, self.pos * sc_row_bytes);
                        }
                    }
                }
            }
        }
    }

    pub fn finishCopyFromSessionToBatchSlot(self: *MuseMetalSession, slot_idx: usize) void {
        if (slot_idx >= MuseMetalSession.MAX_BATCH_SLOTS) return;
        if (self.batch_slots[slot_idx]) |*sl| {
            sl.pos = self.pos;
            sl.active = true;
        }
    }

    /// Copies the main session's active KV cache (SWA window + Global 0..pos) into `slot_idx` in ONE CommandBuffer.
    pub fn copyFromSessionToBatchSlot(self: *MuseMetalSession, slot_idx: usize) !void {
        if (self.pos > 0) {
            try self.waitInFlightPrefill();
            const sl = try self.ensureBatchSlot(slot_idx);
            try ensureKvSliceGlobalCapacity(self.allocator, self.device, &self.weights.config, sl.kv, 0, self.max_seq, self.pos);
            var cb = try self.device.beginCommandBuffer();
            defer cb.deinit();
            var blit = try cb.beginBlitEncoder();
            errdefer blit.end();
            try self.encodeCopyFromSessionToBatchSlot(slot_idx, &blit);
            blit.end();
            _ = try cb.commitAndWait(null, "muse_batch_copy");
        } else {
            _ = try self.ensureBatchSlot(slot_idx);
        }
        self.finishCopyFromSessionToBatchSlot(slot_idx);
    }

    // ------------------------------------------------------------------------
    // Zero-Waste Prefix Snapshots (active <= sliding_window entries on SWA!)
    // ------------------------------------------------------------------------

    /// Saves a GPU prefix snapshot at the current `self.pos`.
    /// For SWA layers, saves `min(pos, sliding_window + SNAP_SWA_ROLLBACK_SLACK)` valid entries
    /// (bounded by `min_swa_valid_from` and ring capacity) so cached snapshots support lossless
    /// partial rollback across multi-turn tool-call and sibling-branch boundaries.
    pub fn savePrefixSnapshot(self: *MuseMetalSession, allocator: std.mem.Allocator) !MusePrefixSnapshot {
        return self.savePrefixSnapshotWithValidFrom(allocator, 0);
    }

    pub fn savePrefixSnapshotWithValidFrom(
        self: *MuseMetalSession,
        allocator: std.mem.Allocator,
        min_swa_valid_from: usize,
    ) !MusePrefixSnapshot {
        try self.waitInFlightPrefill();
        return self.savePrefixSnapshotFromKv(self.kv, self.pos, allocator, min_swa_valid_from);
    }

    pub fn encodeSavePrefixSnapshotWithValidFrom(
        self: *MuseMetalSession,
        allocator: std.mem.Allocator,
        min_swa_valid_from: usize,
        blit: *metal.BlitEncoder,
    ) !MusePrefixSnapshot {
        try self.waitInFlightPrefill();
        return self.encodeSavePrefixSnapshotFromKv(self.kv, self.pos, allocator, min_swa_valid_from, blit);
    }

    pub fn savePrefixSnapshotFromBatchSlot(
        self: *MuseMetalSession,
        slot_idx: usize,
        allocator: std.mem.Allocator,
        min_swa_valid_from: usize,
    ) !MusePrefixSnapshot {
        try self.waitInFlightPrefill();
        if (slot_idx >= MuseMetalSession.MAX_BATCH_SLOTS) return error.InvalidConfig;
        const sl = &(self.batch_slots[slot_idx] orelse return error.InvalidConfig);
        if (!sl.active) return error.InvalidConfig;
        return self.savePrefixSnapshotFromKv(sl.kv, sl.pos, allocator, min_swa_valid_from);
    }

    pub fn encodeSavePrefixSnapshotFromBatchSlot(
        self: *MuseMetalSession,
        slot_idx: usize,
        allocator: std.mem.Allocator,
        min_swa_valid_from: usize,
        blit: *metal.BlitEncoder,
    ) !MusePrefixSnapshot {
        try self.waitInFlightPrefill();
        if (slot_idx >= MuseMetalSession.MAX_BATCH_SLOTS) return error.InvalidConfig;
        const sl = &(self.batch_slots[slot_idx] orelse return error.InvalidConfig);
        if (!sl.active) return error.InvalidConfig;
        return self.encodeSavePrefixSnapshotFromKv(sl.kv, sl.pos, allocator, min_swa_valid_from, blit);
    }

    fn encodeSavePrefixSnapshotFromKv(
        self: *const MuseMetalSession,
        kv_slice: []const LayerKvState,
        pos: usize,
        allocator: std.mem.Allocator,
        min_swa_valid_from: usize,
        blit: *metal.BlitEncoder,
    ) !MusePrefixSnapshot {
        const mc = &self.weights.config;
        const n_layers = mc.num_hidden_layers;
        const k_bufs = try allocator.alloc(Buffer, n_layers);
        errdefer allocator.free(k_bufs);
        const v_bufs = try allocator.alloc(Buffer, n_layers);
        errdefer allocator.free(v_bufs);
        const ks_bufs = try allocator.alloc(?Buffer, n_layers);
        errdefer allocator.free(ks_bufs);
        const vs_bufs = try allocator.alloc(?Buffer, n_layers);
        errdefer allocator.free(vs_bufs);
        const saved_lens = try allocator.alloc(usize, n_layers);
        errdefer allocator.free(saved_lens);

        const row_bytes = kvRowBytes(mc.head_dim, self.kv_format);
        const sc_row_bytes = kvScaleRowBytes(mc.head_dim, self.kv_format);
        const valid_swa_avail = pos -| min_swa_valid_from;
        const swa_target_len = @min(
            pos,
            @min(self.swa_cap, @min(valid_swa_avail, mc.sliding_window + SNAP_SWA_ROLLBACK_SLACK)),
        );
        const swa_saved_len = @max(@min(pos, mc.sliding_window), swa_target_len);

        var built: usize = 0;
        errdefer {
            for (0..built) |i| {
                k_bufs[i].deinit();
                v_bufs[i].deinit();
                if (ks_bufs[i]) |*b| b.deinit();
                if (vs_bufs[i]) |*b| b.deinit();
            }
        }

        for (0..n_layers) |li| {
            const lk = &kv_slice[li];
            const active_len = if (lk.is_sliding) swa_saved_len else pos;
            const alloc_len = @max(@as(usize, 1), active_len);
            saved_lens[li] = active_len;

            const bytes = mc.num_key_value_heads * alloc_len * row_bytes;
            k_bufs[li] = try self.device.allocPrivateTransient(bytes);
            v_bufs[li] = try self.device.allocPrivateTransient(bytes);
            ks_bufs[li] = null;
            vs_bufs[li] = null;
            if (sc_row_bytes > 0) {
                const sc_bytes = mc.num_key_value_heads * alloc_len * sc_row_bytes;
                ks_bufs[li] = try self.device.allocPrivateTransient(sc_bytes);
                vs_bufs[li] = try self.device.allocPrivateTransient(sc_bytes);
            }
            built += 1;

            if (active_len > 0) {
                if (lk.is_sliding) {
                    const win_start = pos - active_len;
                    const start_slot = win_start % lk.cap;
                    const first_part = @min(active_len, lk.cap - start_slot);
                    const second_part = active_len - first_part;
                    for (0..mc.num_key_value_heads) |kvi| {
                        const s_base = kvi * lk.cap * row_bytes;
                        const d_base = kvi * alloc_len * row_bytes;
                        try blit.copy(&lk.k_cache, s_base + start_slot * row_bytes, &k_bufs[li], d_base, first_part * row_bytes);
                        try blit.copy(&lk.v_cache, s_base + start_slot * row_bytes, &v_bufs[li], d_base, first_part * row_bytes);
                        if (second_part > 0) {
                            try blit.copy(&lk.k_cache, s_base, &k_bufs[li], d_base + first_part * row_bytes, second_part * row_bytes);
                            try blit.copy(&lk.v_cache, s_base, &v_bufs[li], d_base + first_part * row_bytes, second_part * row_bytes);
                        }
                        if (sc_row_bytes > 0) {
                            const ss_base = kvi * lk.cap * sc_row_bytes;
                            const ds_base = kvi * alloc_len * sc_row_bytes;
                            try blit.copy(&lk.k_scales.?, ss_base + start_slot * sc_row_bytes, &ks_bufs[li].?, ds_base, first_part * sc_row_bytes);
                            try blit.copy(&lk.v_scales.?, ss_base + start_slot * sc_row_bytes, &vs_bufs[li].?, ds_base, first_part * sc_row_bytes);
                            if (second_part > 0) {
                                try blit.copy(&lk.k_scales.?, ss_base, &ks_bufs[li].?, ds_base + first_part * sc_row_bytes, second_part * sc_row_bytes);
                                try blit.copy(&lk.v_scales.?, ss_base, &vs_bufs[li].?, ds_base + first_part * sc_row_bytes, second_part * sc_row_bytes);
                            }
                        }
                    }
                } else {
                    for (0..mc.num_key_value_heads) |kvi| {
                        try blit.copy(&lk.k_cache, kvi * lk.cap * row_bytes, &k_bufs[li], kvi * alloc_len * row_bytes, active_len * row_bytes);
                        try blit.copy(&lk.v_cache, kvi * lk.cap * row_bytes, &v_bufs[li], kvi * alloc_len * row_bytes, active_len * row_bytes);
                        if (sc_row_bytes > 0) {
                            try blit.copy(&lk.k_scales.?, kvi * lk.cap * sc_row_bytes, &ks_bufs[li].?, kvi * alloc_len * sc_row_bytes, active_len * sc_row_bytes);
                            try blit.copy(&lk.v_scales.?, kvi * lk.cap * sc_row_bytes, &vs_bufs[li].?, kvi * alloc_len * sc_row_bytes, active_len * sc_row_bytes);
                        }
                    }
                }
            }
        }

        return .{
            .allocator = allocator,
            .pos = pos,
            .swa_saved_len = swa_saved_len,
            .kv_precision = self.kv_format.toMetalKvPrecision(),
            .kv_format = self.kv_format,
            .k_bufs = k_bufs,
            .v_bufs = v_bufs,
            .k_scale_bufs = ks_bufs,
            .v_scale_bufs = vs_bufs,
            .saved_lens = saved_lens,
        };
    }

    fn savePrefixSnapshotFromKv(
        self: *const MuseMetalSession,
        kv_slice: []const LayerKvState,
        pos: usize,
        allocator: std.mem.Allocator,
        min_swa_valid_from: usize,
    ) !MusePrefixSnapshot {
        var cb = try self.device.beginCommandBuffer();
        defer cb.deinit();
        var blit = try cb.beginBlitEncoder();
        errdefer blit.end();
        const snap = try self.encodeSavePrefixSnapshotFromKv(kv_slice, pos, allocator, min_swa_valid_from, &blit);
        blit.end();
        _ = try cb.commitAndWait(null, "muse_snap_save");
        return snap;
    }

    fn encodeRestorePrefixSnapshotIntoKv(
        self: *MuseMetalSession,
        kv_slice: []LayerKvState,
        snap: *const MusePrefixSnapshot,
        blit: *metal.BlitEncoder,
    ) !void {
        if (snap.kv_format != self.kv_format) return error.InvalidConfig;
        const mc = &self.weights.config;
        if (snap.pos > 0) {
            const row_bytes = kvRowBytes(mc.head_dim, self.kv_format);
            const sc_row_bytes = kvScaleRowBytes(mc.head_dim, self.kv_format);
            for (0..mc.num_hidden_layers) |li| {
                const lk = &kv_slice[li];
                const active_len = snap.saved_lens[li];
                const alloc_len = @max(@as(usize, 1), active_len);
                if (active_len == 0) continue;

                if (lk.is_sliding) {
                    const win_start = snap.pos - active_len;
                    const start_slot = win_start % lk.cap;
                    const first_part = @min(active_len, lk.cap - start_slot);
                    const second_part = active_len - first_part;
                    for (0..mc.num_key_value_heads) |kvi| {
                        const s_base = kvi * alloc_len * row_bytes;
                        const d_base = kvi * lk.cap * row_bytes;
                        try blit.copy(&snap.k_bufs[li], s_base, &lk.k_cache, d_base + start_slot * row_bytes, first_part * row_bytes);
                        try blit.copy(&snap.v_bufs[li], s_base, &lk.v_cache, d_base + start_slot * row_bytes, first_part * row_bytes);
                        if (second_part > 0) {
                            try blit.copy(&snap.k_bufs[li], s_base + first_part * row_bytes, &lk.k_cache, d_base, second_part * row_bytes);
                            try blit.copy(&snap.v_bufs[li], s_base + first_part * row_bytes, &lk.v_cache, d_base, second_part * row_bytes);
                        }
                        if (sc_row_bytes > 0) {
                            const ss_base = kvi * alloc_len * sc_row_bytes;
                            const ds_base = kvi * lk.cap * sc_row_bytes;
                            try blit.copy(&snap.k_scale_bufs[li].?, ss_base, &lk.k_scales.?, ds_base + start_slot * sc_row_bytes, first_part * sc_row_bytes);
                            try blit.copy(&snap.v_scale_bufs[li].?, ss_base, &lk.v_scales.?, ds_base + start_slot * sc_row_bytes, first_part * sc_row_bytes);
                            if (second_part > 0) {
                                try blit.copy(&snap.k_scale_bufs[li].?, ss_base + first_part * sc_row_bytes, &lk.k_scales.?, ds_base, second_part * sc_row_bytes);
                                try blit.copy(&snap.v_scale_bufs[li].?, ss_base + first_part * sc_row_bytes, &lk.v_scales.?, ds_base, second_part * sc_row_bytes);
                            }
                        }
                    }
                } else {
                    for (0..mc.num_key_value_heads) |kvi| {
                        try blit.copy(&snap.k_bufs[li], kvi * alloc_len * row_bytes, &lk.k_cache, kvi * lk.cap * row_bytes, active_len * row_bytes);
                        try blit.copy(&snap.v_bufs[li], kvi * alloc_len * row_bytes, &lk.v_cache, kvi * lk.cap * row_bytes, active_len * row_bytes);
                        if (sc_row_bytes > 0) {
                            try blit.copy(&snap.k_scale_bufs[li].?, kvi * alloc_len * sc_row_bytes, &lk.k_scales.?, kvi * lk.cap * sc_row_bytes, active_len * sc_row_bytes);
                            try blit.copy(&snap.v_scale_bufs[li].?, kvi * alloc_len * sc_row_bytes, &lk.v_scales.?, kvi * lk.cap * sc_row_bytes, active_len * sc_row_bytes);
                        }
                    }
                }
            }
        }
    }

    pub fn prepareRestorePrefixSnapshot(self: *MuseMetalSession, snap: *const MusePrefixSnapshot) !void {
        try self.waitInFlightPrefill();
        if (snap.kv_format != self.kv_format) return error.InvalidConfig;
        if (snap.pos > 0) {
            try ensureKvSliceGlobalCapacity(self.allocator, self.device, &self.weights.config, self.kv, 0, self.max_seq, snap.pos);
        }
    }

    pub fn encodeRestorePrefixSnapshot(self: *MuseMetalSession, snap: *const MusePrefixSnapshot, blit: *metal.BlitEncoder) !void {
        try self.encodeRestorePrefixSnapshotIntoKv(self.kv, snap, blit);
    }

    pub fn finishRestorePrefixSnapshot(self: *MuseMetalSession, snap: *const MusePrefixSnapshot) void {
        self.pos = snap.pos;
        self.tap_last_rows = 0;
    }

    pub fn prepareRestorePrefixSnapshotToSlot(self: *MuseMetalSession, slot_idx: usize, snap: *const MusePrefixSnapshot) !void {
        try self.waitInFlightPrefill();
        if (snap.kv_format != self.kv_format) return error.InvalidConfig;
        const sl = try self.ensureBatchSlot(slot_idx);
        if (snap.pos > 0) {
            try ensureKvSliceGlobalCapacity(self.allocator, self.device, &self.weights.config, sl.kv, 0, self.max_seq, snap.pos);
        }
    }

    pub fn encodeRestorePrefixSnapshotToSlot(self: *MuseMetalSession, slot_idx: usize, snap: *const MusePrefixSnapshot, blit: *metal.BlitEncoder) !void {
        const sl = try self.ensureBatchSlot(slot_idx);
        try self.encodeRestorePrefixSnapshotIntoKv(sl.kv, snap, blit);
    }

    pub fn finishRestorePrefixSnapshotToSlot(self: *MuseMetalSession, slot_idx: usize, snap: *const MusePrefixSnapshot) void {
        if (slot_idx >= MuseMetalSession.MAX_BATCH_SLOTS) return;
        if (self.batch_slots[slot_idx]) |*sl| {
            sl.pos = snap.pos;
            sl.active = true;
        }
    }

    pub fn restorePrefixSnapshot(self: *MuseMetalSession, snap: *const MusePrefixSnapshot) !void {
        try self.prepareRestorePrefixSnapshot(snap);
        if (snap.pos > 0) {
            var cb = try self.device.beginCommandBuffer();
            defer cb.deinit();
            var blit = try cb.beginBlitEncoder();
            errdefer blit.end();
            try self.encodeRestorePrefixSnapshot(snap, &blit);
            blit.end();
            _ = try cb.commitAndWait(null, "muse_snap_restore");
        }
        self.finishRestorePrefixSnapshot(snap);
    }

    pub fn restorePrefixSnapshotToSlot(self: *MuseMetalSession, slot_idx: usize, snap: *const MusePrefixSnapshot) !void {
        try self.prepareRestorePrefixSnapshotToSlot(slot_idx, snap);
        if (snap.pos > 0) {
            var cb = try self.device.beginCommandBuffer();
            defer cb.deinit();
            var blit = try cb.beginBlitEncoder();
            errdefer blit.end();
            try self.encodeRestorePrefixSnapshotToSlot(slot_idx, snap, &blit);
            blit.end();
            _ = try cb.commitAndWait(null, "muse_snap_restore");
        }
        self.finishRestorePrefixSnapshotToSlot(slot_idx, snap);
    }

    // ------------------------------------------------------------------------
    // Balanced Linear & SDPA Dispatch Helpers
    // ------------------------------------------------------------------------

    fn encodeLinearW8A8Pc(
        self: *const MuseMetalSession,
        enc: *ComputeEncoder,
        x_i8: BufferSlice,
        x_scales: BufferSlice,
        w_i8: BufferSlice,
        w_scales: BufferSlice,
        out_f32: BufferSlice,
        m: usize,
        n: usize,
        k: usize,
    ) MetalError!void {
        const use_narrow_m64 = (m <= 64 and (m < 48 or n <= 16384) and self.muse_k.hasW8A8NarrowM64());
        if ((m <= 32 or use_narrow_m64) and (k % 512) == 0 and (self.muse_k.hasW8A8NarrowBk64Sg8() or self.muse_k.hasW8A8NarrowBk128Sg4())) {
            return self.muse_k.encodeMatmulI8W8A8PcNarrowFast(enc, x_i8, x_scales, w_i8, w_scales, null, out_f32, m, n, k);
        }
        return self.int8_k.encodeMatmulI8W8A8Pc(enc, x_i8, x_scales, w_i8, w_scales, null, out_f32, m, n, k);
    }

    fn encodeLinearW8A8PcStacked4(
        self: *const MuseMetalSession,
        enc: *ComputeEncoder,
        x_i8: BufferSlice,
        x_scales: BufferSlice,
        w_stacked: BufferSlice,
        s_stacked: BufferSlice,
        out0: BufferSlice,
        out1: ?BufferSlice,
        out2: ?BufferSlice,
        out3: ?BufferSlice,
        m: usize,
        k: usize,
        num_slices: usize,
        slice_rows: [4]usize,
        scale_elem_offsets: [4]usize,
    ) MetalError!void {
        var total_n: usize = 0;
        for (0..num_slices) |i| total_n += slice_rows[i];
        const use_narrow_m64 = (m <= 64 and (m < 48 or total_n <= 16384) and self.muse_k.hasW8A8NarrowM64());
        if ((m <= 32 or use_narrow_m64) and (k % 512) == 0 and (self.muse_k.hasW8A8NarrowBk64Sg8() or self.muse_k.hasW8A8NarrowBk128Sg4())) {
            return self.muse_k.encodeMatmulI8W8A8PcNarrowStacked4Fast(
                enc,
                x_i8,
                x_scales,
                w_stacked,
                s_stacked,
                out0,
                out1,
                out2,
                out3,
                m,
                k,
                num_slices,
                slice_rows,
                scale_elem_offsets,
                false,
            );
        }
        return self.int8_k.encodeMatmulI8W8A8PcStacked4(
            enc,
            x_i8,
            x_scales,
            w_stacked,
            s_stacked,
            out0,
            out1,
            out2,
            out3,
            m,
            k,
            num_slices,
            slice_rows,
            scale_elem_offsets,
            false,
        );
    }

    fn chooseNaxSdpaSplitsF16(
        self: *const MuseMetalSession,
        m_q: usize,
        total_budget_rows: usize,
        eff_kv_len: usize,
        target_tgs: usize,
        bn: usize,
    ) usize {
        const min_kv_for_split: usize = if (m_q == 1) 64 else 128;
        if (total_budget_rows == 0 or total_budget_rows > self.sdpa_splitk_rows or eff_kv_len < min_kv_for_split) return 1;
        const max_splits_budget = @min(SDPA_MAX_SPLITS, self.sdpa_partial_budget / total_budget_rows);
        if (max_splits_budget <= 1) return 1;

        const mc = &self.weights.config;
        const n_kv = mc.num_key_value_heads;
        const total_tiles = (eff_kv_len + bn - 1) / bn;
        if (m_q == 1) {
            const base_tgs = n_kv;
            const desired = @max(@as(usize, 1), (target_tgs + base_tgs - 1) / base_tgs);
            const min_tps: usize = if (eff_kv_len >= 2048) 2 else 1;
            return snapBalancedSplits(total_tiles, desired, max_splits_budget, min_tps);
        }
        const base_tgs = n_kv * ((m_q + 3) / 4);
        const eff_target = if (eff_kv_len <= 2048) @min(target_tgs, @as(usize, 128)) else target_tgs;
        const desired = @max(@as(usize, 1), (eff_target + base_tgs - 1) / base_tgs);
        const min_tps: usize = if (eff_kv_len >= 1024) 2 else 1;
        return snapBalancedSplits(total_tiles, desired, max_splits_budget, min_tps);
    }

    fn chooseNaxSdpaSplits(
        self: *const MuseMetalSession,
        m_q: usize,
        total_budget_rows: usize,
        eff_kv_len: usize,
        target_tgs: usize,
        use_64x64: bool,
    ) usize {
        const min_kv_for_split: usize = if (m_q == 1) 64 else 256;
        if (total_budget_rows == 0 or total_budget_rows > self.sdpa_splitk_rows or eff_kv_len < min_kv_for_split) return 1;
        const max_splits_budget = @min(SDPA_MAX_SPLITS, self.sdpa_partial_budget / total_budget_rows);
        if (max_splits_budget <= 1) return 1;

        const mc = &self.weights.config;
        const gqa = mc.num_attention_heads / mc.num_key_value_heads;
        if (use_64x64) {
            const base_tgs = (mc.num_attention_heads / 16) * ((m_q + 3) / 4);
            const eff_target = if (eff_kv_len <= 2048) @min(target_tgs, @as(usize, 128)) else target_tgs;
            const desired_splits = @max(@as(usize, 1), (eff_target + base_tgs - 1) / base_tgs);
            const max_useful_splits: usize = @max(@as(usize, 1), (eff_kv_len + 63) / 64);
            return @min(max_splits_budget, @min(desired_splits, max_useful_splits));
        }
        const can_m1 = (m_q == 1 and (mc.num_attention_heads % 16) == 0 and (gqa % 16) == 0);
        const heads_per_tg: usize = if (can_m1)
            16
        else if (gqa <= 32 and (32 % gqa) == 0)
            gqa
        else if (gqa % 16 == 0)
            16
        else if (gqa % 8 == 0)
            8
        else
            1;
        const toks_per_tg: usize = if (can_m1) 1 else (32 / heads_per_tg);
        const base_tgs = (mc.num_attention_heads / heads_per_tg) * ((m_q + toks_per_tg - 1) / toks_per_tg);
        const desired_splits = @max(@as(usize, 1), (target_tgs + base_tgs - 1) / base_tgs);
        const max_useful_splits: usize = if (can_m1)
            @max(@as(usize, 1), eff_kv_len / 32)
        else
            @max(@as(usize, 1), ((eff_kv_len + 31) / 32) / 2);
        return @min(max_splits_budget, @min(desired_splits, max_useful_splits));
    }

    fn ensureVerifyTopKBuffers(self: *MuseMetalSession) MetalError!void {
        if (self.verify_topk_bufs == null) {
            self.verify_topk_bufs = try VerifyTopKBuffers.init(self.device, self.max_batch_verify_rows);
        }
    }

    fn stageVerifyPenalties(
        tb: *VerifyTopKBuffers,
        penalty_opt: ?VerifyPenaltySpec,
    ) !struct {
        apply_penalties: bool,
        num_base_pen: usize,
        num_draft_pen: usize,
        rep_penalty: f32,
        pres_penalty: f32,
        freq_penalty: f32,
    } {
        if (penalty_opt) |pen| {
            if (pen.base_entries.len > MAX_GPU_PENALTY_BASE or pen.draft_entries.len > MAX_GPU_PENALTY_DRAFT) {
                return error.InvalidConfig;
            }
            if (pen.base_entries.len > 0) {
                const dst = try tb.pen_base.asSliceMut(metal_kernels.PenEntry);
                @memcpy(dst[0..pen.base_entries.len], pen.base_entries);
            }
            if (pen.draft_entries.len > 0) {
                const dst = try tb.pen_draft.asSliceMut(metal_kernels.DraftPenEntry);
                @memcpy(dst[0..pen.draft_entries.len], pen.draft_entries);
            }
            return .{
                .apply_penalties = (pen.base_entries.len > 0 or pen.draft_entries.len > 0),
                .num_base_pen = pen.base_entries.len,
                .num_draft_pen = pen.draft_entries.len,
                .rep_penalty = pen.rep_penalty,
                .pres_penalty = pen.pres_penalty,
                .freq_penalty = pen.freq_penalty,
            };
        }
        return .{
            .apply_penalties = false,
            .num_base_pen = 0,
            .num_draft_pen = 0,
            .rep_penalty = 1.0,
            .pres_penalty = 0.0,
            .freq_penalty = 0.0,
        };
    }

    // ------------------------------------------------------------------------
    // Core Single-Stream Forward (`runChunkForKv`)
    // ------------------------------------------------------------------------

    fn runChunkForKv(
        self: *MuseMetalSession,
        kv_slice: []LayerKvState,
        pos_ptr: *usize,
        tokens: []const u32,
        compute_logits_rows: usize, // 0 = no logits, 1 = last token only, tokens.len = all tokens (verify)
        post_op: PostVerifyOp,
        capture_taps: bool,
        img_slots_slice: ?[]const u32,
        img_embeds_buf: ?*const Buffer,
        img_embeds_row_offset: usize,
    ) !void {
        return self.runChunkForKvImpl(
            kv_slice,
            pos_ptr,
            tokens,
            compute_logits_rows,
            post_op,
            capture_taps,
            img_slots_slice,
            img_embeds_buf,
            img_embeds_row_offset,
            false,
        );
    }

    fn useF16Verify(self: *const MuseMetalSession, m: usize, logits_rows: usize) bool {
        return m == logits_rows and m > Int8KernelLib.dual_fp16_max_m and m <= 16 and
            self.int8_k.cast_f32_to_f16 != null and self.int8_k.hasFp16PcNax() and
            self.int8_k.silu_mul_rotate_hint8_dualfp16_f32 != null;
    }

    fn castRotatedF16(self: *const MuseMetalSession, enc: *ComputeEncoder, elems: usize) MetalError!BufferSlice {
        // Verification needs at most 16 half rows. The unused W8A8 scratch holds at least 128 byte rows.
        const x_f16 = BufferSlice.whole(&self.x_i8_buf);
        std.debug.assert(elems * @sizeOf(f16) <= self.x_i8_buf.logical_bytes);
        try self.int8_k.encodeCastF32ToF16(enc, BufferSlice.whole(&self.x_rot_buf), x_f16, elems);
        enc.memoryBarrier();
        return x_f16;
    }

    fn encodeVerifyQkvg(self: *const MuseMetalSession, enc: *ComputeEncoder, bank: *const metal_weights.StackedHint8Bank, m: usize) MetalError!void {
        const x = try self.castRotatedF16(enc, m * bank.cols);
        try self.int8_k.encodeMatmulI8Fp16PcStacked4(enc, x, bank.weightsSlice(), bank.scalesSlice(), BufferSlice.whole(&self.q_buf), BufferSlice.whole(&self.k_buf), BufferSlice.whole(&self.v_buf), BufferSlice.whole(&self.gate_buf), m, bank.cols, 4, bank.slice_rows, bank.scale_elem_offsets);
    }

    fn encodeVerifyLinear(self: *const MuseMetalSession, enc: *ComputeEncoder, w: *const metal_weights.MetalHint8Weight, out: *const Buffer, m: usize) MetalError!void {
        const x = try self.castRotatedF16(enc, m * w.cols);
        try self.int8_k.encodeMatmulI8Fp16Pc(enc, x, w.weightsSlice(), w.scalesSlice(), BufferSlice.whole(out), m, w.rows, w.cols);
    }

    fn encodeVerifyMlp(self: *const MuseMetalSession, enc: *ComputeEncoder, lw: *const metal_weights.MuseLayerMetalWeights, m: usize) MetalError!void {
        const bank = &lw.mlp_gate_up_bank;
        const ff = lw.mlp_down_proj.cols;
        const x = try self.castRotatedF16(enc, m * bank.cols);
        const gate = BufferSlice.whole(&self.mlp_gate_buf);
        const up = BufferSlice.whole(&self.mlp_up_buf);
        try self.int8_k.encodeMatmulI8Fp16PcStacked4(enc, x, bank.weightsSlice(), bank.scalesSlice(), gate, up, null, null, m, bank.cols, 2, bank.slice_rows, bank.scale_elem_offsets);
        enc.memoryBarrier();
        try self.int8_k.encodeSiluMulRotateHint8Half(enc, gate, up, x, m, ff, HINT8_SEED, .single);
        enc.memoryBarrier();
        const down = &lw.mlp_down_proj;
        try self.int8_k.encodeMatmulI8Fp16Pc(enc, x, down.weightsSlice(), down.scalesSlice(), BufferSlice.whole(&self.proj_buf), m, down.rows, ff);
    }

    fn runChunkForKvImpl(
        self: *MuseMetalSession,
        kv_slice: []LayerKvState,
        pos_ptr: *usize,
        tokens: []const u32,
        compute_logits_rows: usize,
        post_op: PostVerifyOp,
        capture_taps: bool,
        img_slots_slice: ?[]const u32,
        img_embeds_buf: ?*const Buffer,
        img_embeds_row_offset: usize,
        async_submit: bool,
    ) !void {
        const mc = &self.weights.config;
        const m = tokens.len;
        if (m == 0) return error.EmptyPrompt;
        if (m > self.max_batch) return error.ContextLengthExceeded;
        if (compute_logits_rows > self.max_batch_verify_rows) return error.InvalidConfig;
        for (tokens) |t| if (t >= mc.vocab_size) return error.InvalidTokenId;
        const cur_pos = pos_ptr.*;
        // If global KV needs reallocation, synchronize any in-flight async prefill first.
        var need_grow = false;
        for (kv_slice) |*lk| {
            if (!lk.is_sliding and cur_pos + m > lk.cap) {
                need_grow = true;
                break;
            }
        }
        if (need_grow) {
            try self.waitInFlightPrefill();
            try ensureKvSliceGlobalCapacity(self.allocator, self.device, mc, kv_slice, cur_pos, self.max_seq, cur_pos + m);
        } else if (cur_pos + m > self.max_seq) {
            return error.ContextLengthExceeded;
        }

        // Double-buffer token upload so async CB encoding overlaps GPU execution of the previous chunk!
        const active_tok_buf: *Buffer = if (self.tok_buf_idx == 0) &self.tok_buf else &self.tok_buf_alt;
        self.tok_buf_idx ^= 1;
        const tok_dst = try active_tok_buf.asSliceMut(u32);
        @memcpy(tok_dst[0..m], tokens);

        var num_img_slots: usize = 0;
        if (img_slots_slice) |sl| {
            num_img_slots = sl.len;
            if (num_img_slots > 0) {
                try self.waitInFlightPrefill();
                const slot_dst = try self.img_slot_buf.asSliceMut(u32);
                @memcpy(slot_dst[0..num_img_slots], sl);
            }
        }

        const d = mc.hidden_size;
        const ff = mc.intermediate_size;
        const q_dim = mc.qDim();
        const small_m_limit: usize = if (d >= 512 and self.muse_k.hasW8A8NarrowBk64Sg8())
            1
        else if (d >= 512)
            Int8KernelLib.hint8_small_m_route_max
        else
            Int8KernelLib.hint8_small_m_max;
        const use_dualfp16 = (m >= 2 and
            m <= Int8KernelLib.dual_fp16_max_m and
            (d % 64) == 0 and
            (ff % 64) == 0 and
            (q_dim % 64) == 0 and
            self.int8_k.hasDualFp16Nax() and
            self.int8_k.hasDualFp16NaxStacked4());
        const use_f16in = self.useF16Verify(m, compute_logits_rows);
        const use_nax = (!use_dualfp16 and !use_f16in and m > small_m_limit and self.int8_k.hasW8A8PcNax());
        const use_i8 = use_nax;
        const can_fuse_ppn = if (use_dualfp16)
            self.muse_k.canFusePostPreNormDualFp16(d)
        else
            self.muse_k.canFusePostPreNorm(d, use_i8);
        const can_nax_sdpa = (mc.head_dim == 128 and self.muse_k.hasSdpaNaxHd128() and (mc.num_attention_heads % mc.num_key_value_heads == 0));
        const can_prefill64 = (can_nax_sdpa and self.muse_k.hasSdpaNaxHd128Prefill64());
        const can_prefill64x64 = (can_nax_sdpa and mc.gqaRatio() == 16 and self.muse_k.hasSdpaNaxHd128Prefill64x64());
        const can_splitk64x64 = (can_prefill64x64 and self.muse_k.hasSdpaNaxHd128SplitK64x64());
        const can_fuse_rgf = self.muse_k.canFuseReduceGateFwht(mc.num_attention_heads, mc.head_dim, use_i8);
        const can_single_silu = (m >= 32 and self.muse_k.canSinglePassSiluFwhtI8Pc(ff));
        const can_fused_swiglu_f16 = (use_nax and
            m >= 64 and
            d >= 512 and
            (ff % 64) == 0 and
            (d % 256) == 0 and
            self.muse_k.hasMatmulSwiglu64x128F16Out() and
            self.muse_k.canSinglePassFwhtI8PcF16(ff));
        const max_fused_lm_rows: usize = if (self.muse_k.hasLmHeadArgmaxSplitKM64() and (d % 512) == 0) self.max_batch_verify_rows else 16;
        const max_fused_topk_rows: usize = if (self.muse_k.hasLmHeadTopKStatsW8A8M64() and (d % 512) == 0) self.max_batch_verify_rows else 16;
        const want_fused_lm_argmax = (post_op == .argmax and
            compute_logits_rows > 0 and
            compute_logits_rows <= max_fused_lm_rows and
            d >= 512 and
            (d % 64) == 0 and
            mc.output_multiplier > 0.0 and
            self.muse_k.hasLmHeadArgmaxSplitK() and
            self.int8_k.hasW8A8PcNax());
        const want_fused_lm_topk_stats = (post_op == .topk_stats and
            !post_op.topk_stats.apply_penalties and
            compute_logits_rows > 0 and
            compute_logits_rows <= max_fused_topk_rows and
            d >= 512 and
            (d % 64) == 0 and
            mc.output_multiplier > 0.0 and
            self.muse_k.hasLmHeadTopKStatsW8A8() and
            self.int8_k.hasW8A8PcNax());
        const logits_use_dualfp16 = (compute_logits_rows >= 1 and
            compute_logits_rows <= Int8KernelLib.dual_fp16_max_m and
            (d % 64) == 0 and
            self.int8_k.hasDualFp16Nax() and
            (if (want_fused_lm_argmax)
                self.muse_k.hasLmHeadArgmaxDualFp16()
            else if (want_fused_lm_topk_stats)
                self.muse_k.hasLmHeadTopKStatsDualFp16()
            else
                (compute_logits_rows >= 2)));
        const logits_use_nax = (!logits_use_dualfp16 and !use_f16in and
            ((compute_logits_rows > small_m_limit) or want_fused_lm_argmax or want_fused_lm_topk_stats) and
            self.int8_k.hasW8A8PcNax());
        const logits_use_i8 = logits_use_nax;

        var cb = try self.device.beginCommandBuffer();
        errdefer cb.deinit();
        var enc = try cb.beginComputeEncoderConcurrent();

        // 1. Token embed + scaleless `embed_norm` (and shared chunk RoPE table concurrently, 0 extra barriers!)
        try self.muse_k.encodeEmbedA8G64Norm(
            &enc,
            BufferSlice.whole(active_tok_buf),
            self.weights.embed_tokens.weightsSlice(),
            self.weights.embed_tokens.scalesSlice(),
            self.weights.embed_tokens.biasesSlice(),
            BufferSlice.whole(&self.h_buf),
            m,
            d,
            mc.rms_norm_eps,
        );
        if (self.sdpa_partial_f16_mode) {
            if (self.shared_rope_layer) |rli| {
                try self.muse_k.encodePrecomputeRopeCs(
                    &enc,
                    self.layerRopeInvFreqSlice(rli),
                    BufferSlice.whole(&self.rope_cs_buf),
                    m,
                    cur_pos,
                    mc.head_dim,
                );
            }
        }
        enc.memoryBarrier();

        // 1b. Optional multimodal vision embedding scatter
        if (num_img_slots > 0) {
            const eb = img_embeds_buf orelse return error.InvalidConfig;
            const eb_slice = BufferSlice.at(eb, @as(u64, @intCast(img_embeds_row_offset * d * @sizeOf(f32))));
            try self.muse_k.encodeScatterVisionEmbeds(
                &enc,
                BufferSlice.whole(&self.img_slot_buf),
                eb_slice,
                BufferSlice.whole(&self.h_buf),
                num_img_slots,
                d,
            );
            enc.memoryBarrier();
        }

        const dummy_sc = BufferSlice.whole(&self.dummy_scale_buf);
        var did_fused_final_norm = false;

        // 2. 52 Decoder layers
        for (0..mc.num_hidden_layers) |li| {
            const lw = &self.weights.layers[li];
            const lk = &kv_slice[li];
            const is_sliding = mc.layer_types[li] == .sliding_attention;
            const theta = mc.layer_rope_theta[li];

            // 2a. Pre-attention RMSNorm + FWHT-256 (fused into previous layer's post-FFN when `li > 0 and can_fuse_ppn`) -> 4-slice `[q, k, v, gate]`
            if (li == 0 or !can_fuse_ppn) {
                if (use_dualfp16) {
                    try self.int8_k.encodeRmsNormRotateHint8DualFp16(&enc, BufferSlice.whole(&self.h_buf), BufferSlice.whole(&lw.input_layernorm), BufferSlice.whole(&self.x_rot_buf), m, d, mc.rms_norm_eps, HINT8_SEED);
                } else if (use_i8) {
                    try self.int8_k.encodeRmsNormFwhtQuantizeI8Pc(&enc, BufferSlice.whole(&self.h_buf), BufferSlice.whole(&lw.input_layernorm), BufferSlice.whole(&self.x_i8_buf), BufferSlice.whole(&self.x_sc_buf), m, d, mc.rms_norm_eps, HINT8_SEED);
                } else {
                    try self.int8_k.encodeRmsNormRotateHint8B256(&enc, BufferSlice.whole(&self.h_buf), BufferSlice.whole(&lw.input_layernorm), BufferSlice.whole(&self.x_rot_buf), m, d, mc.rms_norm_eps, HINT8_SEED);
                }
                enc.memoryBarrier();
            }
            if (use_dualfp16) {
                try self.int8_k.encodeMatmulI8DualFp16PcStacked4(&enc, BufferSlice.whole(&self.x_rot_buf), lw.qkvg_bank.weightsSlice(), lw.qkvg_bank.scalesSlice(), BufferSlice.whole(&self.q_buf), BufferSlice.whole(&self.k_buf), BufferSlice.whole(&self.v_buf), BufferSlice.whole(&self.gate_buf), m, d, 4, lw.qkvg_bank.slice_rows, lw.qkvg_bank.scale_elem_offsets, false);
            } else if (use_f16in) {
                try self.encodeVerifyQkvg(&enc, &lw.qkvg_bank, m);
            } else if (use_nax) {
                try self.encodeLinearW8A8PcStacked4(&enc, BufferSlice.whole(&self.x_i8_buf), BufferSlice.whole(&self.x_sc_buf), lw.qkvg_bank.weightsSlice(), lw.qkvg_bank.scalesSlice(), BufferSlice.whole(&self.q_buf), BufferSlice.whole(&self.k_buf), BufferSlice.whole(&self.v_buf), BufferSlice.whole(&self.gate_buf), m, d, 4, lw.qkvg_bank.slice_rows, lw.qkvg_bank.scale_elem_offsets);
            } else {
                try self.int8_k.encodeGemvHint8PcPreRotatedStacked(&enc, BufferSlice.whole(&self.x_rot_buf), lw.qkvg_bank.weightsSlice(), lw.qkvg_bank.scalesSlice(), BufferSlice.whole(&self.q_buf), BufferSlice.whole(&self.k_buf), BufferSlice.whole(&self.v_buf), BufferSlice.whole(&self.gate_buf), m, d, 4, lw.qkvg_bank.slice_rows, lw.qkvg_bank.scale_elem_offsets, false);
            }
            enc.memoryBarrier();

            // 2b. Per-head scaleless QK-RMSNorm + qk_scale_factor + optional RoPE + KV cache write
            const ks_slice = if (lk.k_scales) |*b| BufferSlice.whole(b) else dummy_sc;
            const vs_slice = if (lk.v_scales) |*b| BufferSlice.whole(b) else dummy_sc;
            const eff_kv_len = if (is_sliding) @min(cur_pos + m, mc.sliding_window) else (cur_pos + m);
            var did_fused_gate = false;
            if (self.sdpa_partial_f16_mode) {
                const use_shared_cs = (self.shared_rope_layer != null and theta > 0.0 and theta == self.shared_rope_theta);
                try self.muse_k.encodeQkNormRopeKvWriteQ16Fast(
                    &enc,
                    BufferSlice.whole(&self.q_buf),
                    BufferSlice.whole(&self.k_buf),
                    BufferSlice.whole(&self.v_buf),
                    BufferSlice.whole(&self.q_half_gqa_buf),
                    BufferSlice.whole(&lk.k_cache),
                    BufferSlice.whole(&lk.v_cache),
                    ks_slice,
                    vs_slice,
                    self.layerRopeInvFreqSlice(li),
                    BufferSlice.whole(&self.rope_cs_buf),
                    m,
                    cur_pos,
                    mc.num_attention_heads,
                    mc.num_key_value_heads,
                    lk.cap,
                    is_sliding,
                    self.kv_format,
                    use_shared_cs,
                    mc.rms_norm_eps,
                    mc.qk_scale_factor,
                    theta,
                );
                enc.memoryBarrier();

                const can_fwht_f16 = (use_i8 and can_fuse_rgf and (q_dim % HINT8_BLOCK_SIZE) == 0 and (q_dim / HINT8_BLOCK_SIZE) <= 32);
                if (m == 1) {
                    const use_bn64 = (eff_kv_len >= 8192);
                    const num_splits = self.chooseNaxSdpaSplitsF16(1, 1, eff_kv_len, 128, if (use_bn64) 64 else 32);
                    try self.muse_k.encodeSdpaNaxHd128M1Q16F16(
                        &enc,
                        BufferSlice.whole(&self.q_half_gqa_buf),
                        BufferSlice.whole(&lk.k_cache),
                        BufferSlice.whole(&lk.v_cache),
                        ks_slice,
                        vs_slice,
                        BufferSlice.whole(&self.sdpa_partial_out),
                        BufferSlice.whole(&self.sdpa_partial_ml),
                        cur_pos,
                        mc.num_attention_heads,
                        mc.num_key_value_heads,
                        lk.cap,
                        if (is_sliding) mc.sliding_window else 0,
                        self.kv_format,
                        num_splits,
                        use_bn64,
                    );
                    enc.memoryBarrier();
                    if (can_fuse_rgf) {
                        if (use_i8) {
                            try self.muse_k.encodeSdpaReduceGateFwhtI8PcFromF16(
                                &enc,
                                BufferSlice.whole(&self.sdpa_partial_out),
                                BufferSlice.whole(&self.sdpa_partial_ml),
                                BufferSlice.whole(&self.gate_buf),
                                BufferSlice.whole(&self.x_i8_buf),
                                BufferSlice.whole(&self.x_sc_buf),
                                1,
                                mc.num_attention_heads,
                                mc.head_dim,
                                num_splits,
                                HINT8_SEED,
                            );
                        } else {
                            try self.muse_k.encodeSdpaReduceGateFwhtF32FromF16(
                                &enc,
                                BufferSlice.whole(&self.sdpa_partial_out),
                                BufferSlice.whole(&self.sdpa_partial_ml),
                                BufferSlice.whole(&self.gate_buf),
                                BufferSlice.whole(&self.x_rot_buf),
                                1,
                                mc.num_attention_heads,
                                mc.head_dim,
                                num_splits,
                                HINT8_SEED,
                            );
                        }
                        did_fused_gate = true;
                    } else {
                        try self.muse_k.encodeSdpaReduceF16(
                            &enc,
                            BufferSlice.whole(&self.sdpa_partial_out),
                            BufferSlice.whole(&self.sdpa_partial_ml),
                            BufferSlice.whole(&self.attn_out_buf),
                            1,
                            mc.num_attention_heads,
                            mc.head_dim,
                            num_splits,
                        );
                    }
                } else {
                    const num_splits = self.chooseNaxSdpaSplitsF16(m, m, eff_kv_len, 128, 64);
                    if (num_splits > 1) {
                        try self.muse_k.encodeSdpaNaxHd128SplitK64x64F16(
                            &enc,
                            BufferSlice.whole(&self.q_half_gqa_buf),
                            BufferSlice.whole(&lk.k_cache),
                            BufferSlice.whole(&lk.v_cache),
                            ks_slice,
                            vs_slice,
                            BufferSlice.whole(&self.sdpa_partial_out),
                            BufferSlice.whole(&self.sdpa_partial_ml),
                            m,
                            cur_pos,
                            mc.num_attention_heads,
                            mc.num_key_value_heads,
                            lk.cap,
                            if (is_sliding) mc.sliding_window else 0,
                            self.kv_format,
                            num_splits,
                        );
                        enc.memoryBarrier();
                        if (can_fuse_rgf) {
                            if (use_dualfp16) {
                                try self.muse_k.encodeSdpaReduceGateFwhtDualFp16FromF16(
                                    &enc,
                                    BufferSlice.whole(&self.sdpa_partial_out),
                                    BufferSlice.whole(&self.sdpa_partial_ml),
                                    BufferSlice.whole(&self.gate_buf),
                                    BufferSlice.whole(&self.x_rot_buf),
                                    m,
                                    mc.num_attention_heads,
                                    mc.head_dim,
                                    num_splits,
                                    HINT8_SEED,
                                );
                            } else if (use_i8) {
                                try self.muse_k.encodeSdpaReduceGateFwhtI8PcFromF16(
                                    &enc,
                                    BufferSlice.whole(&self.sdpa_partial_out),
                                    BufferSlice.whole(&self.sdpa_partial_ml),
                                    BufferSlice.whole(&self.gate_buf),
                                    BufferSlice.whole(&self.x_i8_buf),
                                    BufferSlice.whole(&self.x_sc_buf),
                                    m,
                                    mc.num_attention_heads,
                                    mc.head_dim,
                                    num_splits,
                                    HINT8_SEED,
                                );
                            } else {
                                try self.muse_k.encodeSdpaReduceGateFwhtF32FromF16(
                                    &enc,
                                    BufferSlice.whole(&self.sdpa_partial_out),
                                    BufferSlice.whole(&self.sdpa_partial_ml),
                                    BufferSlice.whole(&self.gate_buf),
                                    BufferSlice.whole(&self.x_rot_buf),
                                    m,
                                    mc.num_attention_heads,
                                    mc.head_dim,
                                    num_splits,
                                    HINT8_SEED,
                                );
                            }
                            did_fused_gate = true;
                        } else {
                            try self.muse_k.encodeSdpaReduceF16(
                                &enc,
                                BufferSlice.whole(&self.sdpa_partial_out),
                                BufferSlice.whole(&self.sdpa_partial_ml),
                                BufferSlice.whole(&self.attn_out_buf),
                                m,
                                mc.num_attention_heads,
                                mc.head_dim,
                                num_splits,
                            );
                        }
                    } else if (can_fwht_f16) {
                        try self.muse_k.encodeSdpaNaxHd128Prefill64x64GatedF16(
                            &enc,
                            BufferSlice.whole(&self.q_half_gqa_buf),
                            BufferSlice.whole(&lk.k_cache),
                            BufferSlice.whole(&lk.v_cache),
                            ks_slice,
                            vs_slice,
                            BufferSlice.whole(&self.gate_buf),
                            BufferSlice.whole(&self.attn_out_buf),
                            m,
                            cur_pos,
                            mc.num_attention_heads,
                            mc.num_key_value_heads,
                            lk.cap,
                            if (is_sliding) mc.sliding_window else 0,
                            self.kv_format,
                        );
                        enc.memoryBarrier();
                        try self.muse_k.encodeFwhtQuantizeI8PcF16(
                            &enc,
                            BufferSlice.whole(&self.attn_out_buf),
                            BufferSlice.whole(&self.x_i8_buf),
                            BufferSlice.whole(&self.x_sc_buf),
                            m,
                            q_dim,
                            HINT8_SEED,
                        );
                        did_fused_gate = true;
                    } else {
                        try self.muse_k.encodeSdpaNaxHd128Prefill64x64(
                            &enc,
                            BufferSlice.whole(&self.q_half_gqa_buf),
                            BufferSlice.whole(&lk.k_cache),
                            BufferSlice.whole(&lk.v_cache),
                            ks_slice,
                            vs_slice,
                            BufferSlice.whole(&self.attn_out_buf),
                            m,
                            cur_pos,
                            mc.num_attention_heads,
                            mc.num_key_value_heads,
                            lk.cap,
                            if (is_sliding) mc.sliding_window else 0,
                            self.kv_format,
                        );
                    }
                }
            } else {
                const use_sdpa64x64 = (can_splitk64x64 and m >= 2 and eff_kv_len >= 128);
                const nax_num_splits: usize = if (can_nax_sdpa) self.chooseNaxSdpaSplits(m, m, eff_kv_len, 160, use_sdpa64x64) else 1;
                const use_prefill64x64 = (use_sdpa64x64 or (can_prefill64x64 and m >= 64 and nax_num_splits == 1));
                if (use_prefill64x64) {
                    try self.muse_k.encodeQkNormRopeKvWriteQ16(
                        &enc,
                        BufferSlice.whole(&self.q_buf),
                        BufferSlice.whole(&self.k_buf),
                        BufferSlice.whole(&self.v_buf),
                        BufferSlice.whole(&self.q_half_gqa_buf),
                        BufferSlice.whole(&lk.k_cache),
                        BufferSlice.whole(&lk.v_cache),
                        ks_slice,
                        vs_slice,
                        self.layerRopeInvFreqSlice(li),
                        m,
                        cur_pos,
                        mc.num_attention_heads,
                        mc.num_key_value_heads,
                        lk.cap,
                        is_sliding,
                        self.kv_format,
                        mc.rms_norm_eps,
                        mc.qk_scale_factor,
                        theta,
                    );
                } else {
                    try self.muse_k.encodeQkNormRopeKvWrite(
                        &enc,
                        BufferSlice.whole(&self.q_buf),
                        BufferSlice.whole(&self.k_buf),
                        BufferSlice.whole(&self.v_buf),
                        BufferSlice.whole(&lk.k_cache),
                        BufferSlice.whole(&lk.v_cache),
                        ks_slice,
                        vs_slice,
                        self.layerRopeInvFreqSlice(li),
                        m,
                        cur_pos,
                        mc.num_attention_heads,
                        mc.num_key_value_heads,
                        mc.head_dim,
                        lk.cap,
                        is_sliding,
                        self.kv_format,
                        mc.rms_norm_eps,
                        mc.qk_scale_factor,
                        theta,
                    );
                }
                enc.memoryBarrier();

                // 2c. Causal GQA SDPA (Metal 4 NAX FlashAttention for head_dim==128; scalar fallback otherwise)
                if (can_nax_sdpa) {
                    const num_splits = nax_num_splits;
                    if (num_splits > 1) {
                        if (use_sdpa64x64) {
                            try self.muse_k.encodeSdpaNaxHd128SplitK64x64(
                                &enc,
                                BufferSlice.whole(&self.q_half_gqa_buf),
                                BufferSlice.whole(&lk.k_cache),
                                BufferSlice.whole(&lk.v_cache),
                                ks_slice,
                                vs_slice,
                                BufferSlice.whole(&self.sdpa_partial_out),
                                BufferSlice.whole(&self.sdpa_partial_m),
                                BufferSlice.whole(&self.sdpa_partial_l),
                                m,
                                cur_pos,
                                mc.num_attention_heads,
                                mc.num_key_value_heads,
                                lk.cap,
                                if (is_sliding) mc.sliding_window else 0,
                                self.kv_format,
                                num_splits,
                            );
                        } else {
                            try self.muse_k.encodeSdpaNaxHd128SplitK(
                                &enc,
                                BufferSlice.whole(&self.q_buf),
                                BufferSlice.whole(&lk.k_cache),
                                BufferSlice.whole(&lk.v_cache),
                                ks_slice,
                                vs_slice,
                                BufferSlice.whole(&self.sdpa_partial_out),
                                BufferSlice.whole(&self.sdpa_partial_m),
                                BufferSlice.whole(&self.sdpa_partial_l),
                                m,
                                cur_pos,
                                mc.num_attention_heads,
                                mc.num_key_value_heads,
                                lk.cap,
                                if (is_sliding) mc.sliding_window else 0,
                                self.kv_format,
                                num_splits,
                            );
                        }
                        enc.memoryBarrier();
                        if (can_fuse_rgf) {
                            if (use_dualfp16) {
                                try self.muse_k.encodeSdpaReduceGateFwhtDualFp16(
                                    &enc,
                                    BufferSlice.whole(&self.sdpa_partial_out),
                                    BufferSlice.whole(&self.sdpa_partial_m),
                                    BufferSlice.whole(&self.sdpa_partial_l),
                                    BufferSlice.whole(&self.gate_buf),
                                    BufferSlice.whole(&self.x_rot_buf),
                                    m,
                                    mc.num_attention_heads,
                                    mc.head_dim,
                                    num_splits,
                                    HINT8_SEED,
                                );
                            } else if (use_i8) {
                                if (m < 40 and num_splits >= 4) {
                                    try self.muse_k.encodeSdpaReduceGateFwhtI8PcParallel(
                                        &enc,
                                        BufferSlice.whole(&self.sdpa_partial_out),
                                        BufferSlice.whole(&self.sdpa_partial_m),
                                        BufferSlice.whole(&self.sdpa_partial_l),
                                        BufferSlice.whole(&self.gate_buf),
                                        BufferSlice.whole(&self.x_rot_buf),
                                        BufferSlice.whole(&self.part_amax_buf),
                                        BufferSlice.whole(&self.x_i8_buf),
                                        BufferSlice.whole(&self.x_sc_buf),
                                        m,
                                        mc.num_attention_heads,
                                        mc.head_dim,
                                        num_splits,
                                        HINT8_SEED,
                                    );
                                } else {
                                    try self.muse_k.encodeSdpaReduceGateFwhtI8Pc(
                                        &enc,
                                        BufferSlice.whole(&self.sdpa_partial_out),
                                        BufferSlice.whole(&self.sdpa_partial_m),
                                        BufferSlice.whole(&self.sdpa_partial_l),
                                        BufferSlice.whole(&self.gate_buf),
                                        BufferSlice.whole(&self.x_i8_buf),
                                        BufferSlice.whole(&self.x_sc_buf),
                                        m,
                                        mc.num_attention_heads,
                                        mc.head_dim,
                                        num_splits,
                                        HINT8_SEED,
                                    );
                                }
                            } else {
                                try self.muse_k.encodeSdpaReduceGateFwhtF32(
                                    &enc,
                                    BufferSlice.whole(&self.sdpa_partial_out),
                                    BufferSlice.whole(&self.sdpa_partial_m),
                                    BufferSlice.whole(&self.sdpa_partial_l),
                                    BufferSlice.whole(&self.gate_buf),
                                    BufferSlice.whole(&self.x_rot_buf),
                                    m,
                                    mc.num_attention_heads,
                                    mc.head_dim,
                                    num_splits,
                                    HINT8_SEED,
                                );
                            }
                            did_fused_gate = true;
                        } else {
                            try self.muse_k.encodeSdpaReduce(
                                &enc,
                                BufferSlice.whole(&self.sdpa_partial_out),
                                BufferSlice.whole(&self.sdpa_partial_m),
                                BufferSlice.whole(&self.sdpa_partial_l),
                                BufferSlice.whole(&self.attn_out_buf),
                                m,
                                mc.num_attention_heads,
                                mc.head_dim,
                                num_splits,
                            );
                        }
                    } else if (use_prefill64x64) {
                        try self.muse_k.encodeSdpaNaxHd128Prefill64x64(
                            &enc,
                            BufferSlice.whole(&self.q_half_gqa_buf),
                            BufferSlice.whole(&lk.k_cache),
                            BufferSlice.whole(&lk.v_cache),
                            ks_slice,
                            vs_slice,
                            BufferSlice.whole(&self.attn_out_buf),
                            m,
                            cur_pos,
                            mc.num_attention_heads,
                            mc.num_key_value_heads,
                            lk.cap,
                            if (is_sliding) mc.sliding_window else 0,
                            self.kv_format,
                        );
                    } else if (m >= 64 and can_prefill64) {
                        try self.muse_k.encodeSdpaNaxHd128Prefill64(
                            &enc,
                            BufferSlice.whole(&self.q_buf),
                            BufferSlice.whole(&lk.k_cache),
                            BufferSlice.whole(&lk.v_cache),
                            ks_slice,
                            vs_slice,
                            BufferSlice.whole(&self.attn_out_buf),
                            m,
                            cur_pos,
                            mc.num_attention_heads,
                            mc.num_key_value_heads,
                            lk.cap,
                            if (is_sliding) mc.sliding_window else 0,
                            self.kv_format,
                        );
                    } else {
                        try self.muse_k.encodeSdpaNaxHd128(
                            &enc,
                            BufferSlice.whole(&self.q_buf),
                            BufferSlice.whole(&lk.k_cache),
                            BufferSlice.whole(&lk.v_cache),
                            ks_slice,
                            vs_slice,
                            BufferSlice.whole(&self.attn_out_buf),
                            m,
                            cur_pos,
                            mc.num_attention_heads,
                            mc.num_key_value_heads,
                            lk.cap,
                            if (is_sliding) mc.sliding_window else 0,
                            self.kv_format,
                        );
                    }
                } else {
                    const max_sp = @min(SDPA_MAX_SPLITS, self.sdpa_partial_budget / m);
                    const num_splits: usize = if (m == 1 and eff_kv_len >= 256)
                        @min(max_sp, (eff_kv_len + 127) / 128)
                    else if (m <= 4 and eff_kv_len >= 512)
                        @min(max_sp, @as(usize, 4))
                    else
                        1;

                    try self.muse_k.encodeSdpa(
                        &enc,
                        BufferSlice.whole(&self.q_buf),
                        BufferSlice.whole(&lk.k_cache),
                        BufferSlice.whole(&lk.v_cache),
                        ks_slice,
                        vs_slice,
                        BufferSlice.whole(&self.sdpa_partial_out),
                        BufferSlice.whole(&self.sdpa_partial_m),
                        BufferSlice.whole(&self.sdpa_partial_l),
                        BufferSlice.whole(&self.attn_out_buf),
                        m,
                        cur_pos,
                        mc.num_attention_heads,
                        mc.num_key_value_heads,
                        mc.head_dim,
                        lk.cap,
                        if (is_sliding) mc.sliding_window else 0,
                        self.kv_format,
                        num_splits,
                    );
                }
            }
            enc.memoryBarrier();

            // 2d. Fused Sigmoid Gate + FWHT-256 (skipped when already fused into Split-K reduce) -> `o_proj`
            if (!did_fused_gate) {
                if (use_dualfp16) {
                    try self.int8_k.encodeSigmoidGateRotateHint8DualFp16(&enc, BufferSlice.whole(&self.attn_out_buf), BufferSlice.whole(&self.gate_buf), BufferSlice.whole(&self.x_rot_buf), m, q_dim, HINT8_SEED);
                } else if (use_i8) {
                    try self.int8_k.encodeSigmoidGateFwhtQuantizeI8Pc(&enc, BufferSlice.whole(&self.attn_out_buf), BufferSlice.whole(&self.gate_buf), BufferSlice.whole(&self.x_i8_buf), BufferSlice.whole(&self.x_sc_buf), m, q_dim, HINT8_SEED);
                } else {
                    try self.int8_k.encodeSigmoidGateRotateHint8B256(&enc, BufferSlice.whole(&self.attn_out_buf), BufferSlice.whole(&self.gate_buf), BufferSlice.whole(&self.x_rot_buf), m, q_dim, HINT8_SEED);
                }
                enc.memoryBarrier();
            }
            if (use_dualfp16) {
                try self.int8_k.encodeMatmulI8DualFp16Pc(&enc, BufferSlice.whole(&self.x_rot_buf), lw.o_proj.weightsSlice(), lw.o_proj.scalesSlice(), null, BufferSlice.whole(&self.proj_buf), m, d, q_dim);
            } else if (use_f16in) {
                try self.encodeVerifyLinear(&enc, &lw.o_proj, &self.proj_buf, m);
            } else if (use_nax) {
                try self.encodeLinearW8A8Pc(&enc, BufferSlice.whole(&self.x_i8_buf), BufferSlice.whole(&self.x_sc_buf), lw.o_proj.weightsSlice(), lw.o_proj.scalesSlice(), BufferSlice.whole(&self.proj_buf), m, d, q_dim);
            } else {
                try self.int8_k.encodeGemvHint8PcPreRotated(&enc, BufferSlice.whole(&self.x_rot_buf), lw.o_proj.weightsSlice(), lw.o_proj.scalesSlice(), null, BufferSlice.whole(&self.proj_buf), m, d, q_dim);
            }
            enc.memoryBarrier();

            // 2e+2f. Fused Post-Attention RMSNorm + Residual Add + Pre-FFN RMSNorm + FWHT-256 -> SwiGLU MLP
            if (can_fuse_ppn) {
                if (use_dualfp16) {
                    try self.muse_k.encodePostNormResPreNormDualFp16(&enc, BufferSlice.whole(&self.h_buf), BufferSlice.whole(&self.proj_buf), BufferSlice.whole(&lw.post_attention_layernorm), BufferSlice.whole(&lw.pre_feedforward_layernorm), BufferSlice.whole(&self.x_rot_buf), m, d, mc.post_norm_eps, mc.rms_norm_eps, HINT8_SEED);
                } else if (use_i8) {
                    try self.muse_k.encodePostNormResPreNormI8Pc(&enc, BufferSlice.whole(&self.h_buf), BufferSlice.whole(&self.proj_buf), BufferSlice.whole(&lw.post_attention_layernorm), BufferSlice.whole(&lw.pre_feedforward_layernorm), BufferSlice.whole(&self.x_i8_buf), BufferSlice.whole(&self.x_sc_buf), m, d, mc.post_norm_eps, mc.rms_norm_eps, HINT8_SEED);
                } else {
                    try self.muse_k.encodePostNormResPreNormRotF32(&enc, BufferSlice.whole(&self.h_buf), BufferSlice.whole(&self.proj_buf), BufferSlice.whole(&lw.post_attention_layernorm), BufferSlice.whole(&lw.pre_feedforward_layernorm), BufferSlice.whole(&self.x_rot_buf), m, d, mc.post_norm_eps, mc.rms_norm_eps, HINT8_SEED);
                }
                enc.memoryBarrier();
            } else {
                try self.muse_k.encodePostNormAddResidual(&enc, BufferSlice.whole(&self.h_buf), BufferSlice.whole(&self.proj_buf), BufferSlice.whole(&lw.post_attention_layernorm), m, d, mc.post_norm_eps);
                enc.memoryBarrier();
                if (use_dualfp16) {
                    try self.int8_k.encodeRmsNormRotateHint8DualFp16(&enc, BufferSlice.whole(&self.h_buf), BufferSlice.whole(&lw.pre_feedforward_layernorm), BufferSlice.whole(&self.x_rot_buf), m, d, mc.rms_norm_eps, HINT8_SEED);
                } else if (use_i8) {
                    try self.int8_k.encodeRmsNormFwhtQuantizeI8Pc(&enc, BufferSlice.whole(&self.h_buf), BufferSlice.whole(&lw.pre_feedforward_layernorm), BufferSlice.whole(&self.x_i8_buf), BufferSlice.whole(&self.x_sc_buf), m, d, mc.rms_norm_eps, HINT8_SEED);
                } else {
                    try self.int8_k.encodeRmsNormRotateHint8B256(&enc, BufferSlice.whole(&self.h_buf), BufferSlice.whole(&lw.pre_feedforward_layernorm), BufferSlice.whole(&self.x_rot_buf), m, d, mc.rms_norm_eps, HINT8_SEED);
                }
                enc.memoryBarrier();
            }

            if (use_dualfp16) {
                try self.int8_k.encodeMatmulI8DualFp16PcStacked4(&enc, BufferSlice.whole(&self.x_rot_buf), lw.mlp_gate_up_bank.weightsSlice(), lw.mlp_gate_up_bank.scalesSlice(), BufferSlice.whole(&self.mlp_gate_buf), BufferSlice.whole(&self.mlp_up_buf), null, null, m, d, 2, lw.mlp_gate_up_bank.slice_rows, lw.mlp_gate_up_bank.scale_elem_offsets, false);
                enc.memoryBarrier();
                try self.int8_k.encodeSiluMulRotateHint8DualFp16(&enc, BufferSlice.whole(&self.mlp_gate_buf), BufferSlice.whole(&self.mlp_up_buf), BufferSlice.whole(&self.x_rot_buf), m, ff, HINT8_SEED);
                enc.memoryBarrier();
                try self.int8_k.encodeMatmulI8DualFp16Pc(&enc, BufferSlice.whole(&self.x_rot_buf), lw.mlp_down_proj.weightsSlice(), lw.mlp_down_proj.scalesSlice(), null, BufferSlice.whole(&self.proj_buf), m, d, ff);
            } else if (use_f16in) {
                try self.encodeVerifyMlp(&enc, lw, m);
            } else if (use_nax) {
                if (can_fused_swiglu_f16) {
                    try self.muse_k.encodeMatmulI8W8A8PcSwiglu64x128F16Out(&enc, BufferSlice.whole(&self.x_i8_buf), BufferSlice.whole(&self.x_sc_buf), lw.mlp_gate_up_bank.weightsSlice(), lw.mlp_gate_up_bank.scalesSlice(), BufferSlice.whole(&self.mlp_gate_buf), m, ff, d, lw.mlp_gate_up_bank.scale_elem_offsets[0], lw.mlp_gate_up_bank.scale_elem_offsets[1]);
                    enc.memoryBarrier();
                    try self.muse_k.encodeFwhtI8PcF16(&enc, BufferSlice.whole(&self.mlp_gate_buf), BufferSlice.whole(&self.x_i8_buf), BufferSlice.whole(&self.x_sc_buf), m, ff, HINT8_SEED);
                } else {
                    try self.encodeLinearW8A8PcStacked4(&enc, BufferSlice.whole(&self.x_i8_buf), BufferSlice.whole(&self.x_sc_buf), lw.mlp_gate_up_bank.weightsSlice(), lw.mlp_gate_up_bank.scalesSlice(), BufferSlice.whole(&self.mlp_gate_buf), BufferSlice.whole(&self.mlp_up_buf), null, null, m, d, 2, lw.mlp_gate_up_bank.slice_rows, lw.mlp_gate_up_bank.scale_elem_offsets);
                    enc.memoryBarrier();
                    if (can_single_silu) {
                        try self.muse_k.encodeSiluMulFwhtI8Pc(&enc, BufferSlice.whole(&self.mlp_gate_buf), BufferSlice.whole(&self.mlp_up_buf), BufferSlice.whole(&self.x_i8_buf), BufferSlice.whole(&self.x_sc_buf), m, ff, HINT8_SEED);
                    } else {
                        try self.int8_k.encodeSiluMulFwhtI8PcSplit(&enc, BufferSlice.whole(&self.mlp_gate_buf), BufferSlice.whole(&self.mlp_up_buf), BufferSlice.whole(&self.mlp_gate_buf), BufferSlice.whole(&self.part_amax_buf), BufferSlice.whole(&self.x_i8_buf), BufferSlice.whole(&self.x_sc_buf), m, ff, HINT8_SEED);
                    }
                }
                enc.memoryBarrier();
                try self.encodeLinearW8A8Pc(&enc, BufferSlice.whole(&self.x_i8_buf), BufferSlice.whole(&self.x_sc_buf), lw.mlp_down_proj.weightsSlice(), lw.mlp_down_proj.scalesSlice(), BufferSlice.whole(&self.proj_buf), m, d, ff);
            } else {
                try self.int8_k.encodeGemvHint8PcPreRotatedSwiGlu(&enc, BufferSlice.whole(&self.x_rot_buf), lw.mlp_gate_up_bank.sliceWeightSlice(0), lw.mlp_gate_up_bank.sliceScaleSlice(0), lw.mlp_gate_up_bank.sliceWeightSlice(1), lw.mlp_gate_up_bank.sliceScaleSlice(1), BufferSlice.whole(&self.mlp_gate_buf), m, ff, d);
                enc.memoryBarrier();
                try self.int8_k.encodeRotateHint8B256(&enc, BufferSlice.whole(&self.mlp_gate_buf), BufferSlice.whole(&self.x_rot_buf), m, ff, HINT8_SEED);
                enc.memoryBarrier();
                try self.int8_k.encodeGemvHint8PcPreRotated(&enc, BufferSlice.whole(&self.x_rot_buf), lw.mlp_down_proj.weightsSlice(), lw.mlp_down_proj.scalesSlice(), null, BufferSlice.whole(&self.proj_buf), m, d, ff);
            }
            enc.memoryBarrier();

            // 2g. Post-FFN RMSNorm + Residual Add (fused with next layer's Pre-Attn OR Final Norm when all rows need logits!)
            const can_fuse_final_ppn = if (logits_use_dualfp16)
                self.muse_k.canFusePostPreNormDualFp16(d)
            else
                self.muse_k.canFusePostPreNorm(d, logits_use_i8);
            if (li + 1 < mc.num_hidden_layers and can_fuse_ppn) {
                const next_lw = &self.weights.layers[li + 1];
                if (use_dualfp16) {
                    try self.muse_k.encodePostNormResPreNormDualFp16(&enc, BufferSlice.whole(&self.h_buf), BufferSlice.whole(&self.proj_buf), BufferSlice.whole(&lw.post_feedforward_layernorm), BufferSlice.whole(&next_lw.input_layernorm), BufferSlice.whole(&self.x_rot_buf), m, d, mc.post_norm_eps, mc.rms_norm_eps, HINT8_SEED);
                } else if (use_i8) {
                    try self.muse_k.encodePostNormResPreNormI8Pc(&enc, BufferSlice.whole(&self.h_buf), BufferSlice.whole(&self.proj_buf), BufferSlice.whole(&lw.post_feedforward_layernorm), BufferSlice.whole(&next_lw.input_layernorm), BufferSlice.whole(&self.x_i8_buf), BufferSlice.whole(&self.x_sc_buf), m, d, mc.post_norm_eps, mc.rms_norm_eps, HINT8_SEED);
                } else {
                    try self.muse_k.encodePostNormResPreNormRotF32(&enc, BufferSlice.whole(&self.h_buf), BufferSlice.whole(&self.proj_buf), BufferSlice.whole(&lw.post_feedforward_layernorm), BufferSlice.whole(&next_lw.input_layernorm), BufferSlice.whole(&self.x_rot_buf), m, d, mc.post_norm_eps, mc.rms_norm_eps, HINT8_SEED);
                }
            } else if (li + 1 == mc.num_hidden_layers and compute_logits_rows == m and can_fuse_final_ppn) {
                if (logits_use_dualfp16) {
                    try self.muse_k.encodePostNormResPreNormDualFp16(&enc, BufferSlice.whole(&self.h_buf), BufferSlice.whole(&self.proj_buf), BufferSlice.whole(&lw.post_feedforward_layernorm), BufferSlice.whole(&self.weights.final_norm), BufferSlice.whole(&self.x_rot_buf), m, d, mc.post_norm_eps, mc.rms_norm_eps, HINT8_SEED);
                } else if (logits_use_i8) {
                    try self.muse_k.encodePostNormResPreNormI8Pc(&enc, BufferSlice.whole(&self.h_buf), BufferSlice.whole(&self.proj_buf), BufferSlice.whole(&lw.post_feedforward_layernorm), BufferSlice.whole(&self.weights.final_norm), BufferSlice.whole(&self.x_i8_buf), BufferSlice.whole(&self.x_sc_buf), m, d, mc.post_norm_eps, mc.rms_norm_eps, HINT8_SEED);
                } else {
                    try self.muse_k.encodePostNormResPreNormRotF32(&enc, BufferSlice.whole(&self.h_buf), BufferSlice.whole(&self.proj_buf), BufferSlice.whole(&lw.post_feedforward_layernorm), BufferSlice.whole(&self.weights.final_norm), BufferSlice.whole(&self.x_rot_buf), m, d, mc.post_norm_eps, mc.rms_norm_eps, HINT8_SEED);
                }
                did_fused_final_norm = true;
            } else {
                try self.muse_k.encodePostNormAddResidual(&enc, BufferSlice.whole(&self.h_buf), BufferSlice.whole(&self.proj_buf), BufferSlice.whole(&lw.post_feedforward_layernorm), m, d, mc.post_norm_eps);
            }
            enc.memoryBarrier();

            // 2h. Optional DFlash-2 tap capture (`h_buf` updated in-place above; runs concurrently with next layer's qkvg!)
            if (capture_taps and self.num_tap_layers > 0) {
                for (0..self.num_tap_layers) |ti| {
                    if (self.tap_layer_ids[ti] == li) {
                        try self.muse_k.encodeCopyTapHidden(
                            &enc,
                            BufferSlice.whole(&self.h_buf),
                            BufferSlice.whole(&self.tap_hidden_buf.?),
                            m,
                            d,
                            self.num_tap_layers,
                            ti,
                        );
                        break;
                    }
                }
            }
        }

        // 3. Final RMSNorm (`rms_norm_eps`) -> `lm_head` -> fused GPU argmax / fused tile-skipping Top-K / scale+softcap
        if (compute_logits_rows > 0) {
            if (!did_fused_final_norm) {
                const start_row = m - compute_logits_rows;
                const h_logits_slice = BufferSlice.at(&self.h_buf, @as(u64, @intCast(start_row * d * @sizeOf(f32))));
                if (logits_use_dualfp16) {
                    try self.int8_k.encodeRmsNormRotateHint8DualFp16(&enc, h_logits_slice, BufferSlice.whole(&self.weights.final_norm), BufferSlice.whole(&self.x_rot_buf), compute_logits_rows, d, mc.rms_norm_eps, HINT8_SEED);
                } else if (logits_use_i8) {
                    try self.int8_k.encodeRmsNormFwhtQuantizeI8Pc(&enc, h_logits_slice, BufferSlice.whole(&self.weights.final_norm), BufferSlice.whole(&self.x_i8_buf), BufferSlice.whole(&self.x_sc_buf), compute_logits_rows, d, mc.rms_norm_eps, HINT8_SEED);
                } else {
                    try self.int8_k.encodeRmsNormRotateHint8B256(&enc, h_logits_slice, BufferSlice.whole(&self.weights.final_norm), BufferSlice.whole(&self.x_rot_buf), compute_logits_rows, d, mc.rms_norm_eps, HINT8_SEED);
                }
                enc.memoryBarrier();
            }
            const use_fused_lm_argmax = (post_op == .argmax and
                (logits_use_dualfp16 or logits_use_nax) and
                compute_logits_rows <= max_fused_lm_rows and
                mc.output_multiplier > 0.0 and
                self.muse_k.hasLmHeadArgmaxSplitK() and
                (d % 64) == 0);
            const use_fused_lm_topk_stats = (want_fused_lm_topk_stats and (logits_use_dualfp16 or logits_use_nax));
            if (use_fused_lm_argmax) {
                if (logits_use_dualfp16) {
                    try self.muse_k.encodeLmHeadArgmaxDualFp16(
                        &enc,
                        BufferSlice.whole(&self.x_rot_buf),
                        self.weights.lm_head.weightsSlice(),
                        self.weights.lm_head.scalesSlice(),
                        BufferSlice.whole(&self.argmax_part_v_buf),
                        BufferSlice.whole(&self.argmax_part_i_buf),
                        BufferSlice.whole(&self.argmax_out_buf),
                        compute_logits_rows,
                        mc.vocab_size,
                        d,
                    );
                } else {
                    try self.muse_k.encodeLmHeadArgmaxSplitK(
                        &enc,
                        BufferSlice.whole(&self.x_i8_buf),
                        BufferSlice.whole(&self.x_sc_buf),
                        self.weights.lm_head.weightsSlice(),
                        self.weights.lm_head.scalesSlice(),
                        BufferSlice.whole(&self.argmax_part_v_buf),
                        BufferSlice.whole(&self.argmax_part_i_buf),
                        BufferSlice.whole(&self.argmax_out_buf),
                        compute_logits_rows,
                        mc.vocab_size,
                        d,
                    );
                }
            } else if (use_fused_lm_topk_stats) {
                const tb = &self.verify_topk_bufs.?;
                const tks = post_op.topk_stats;
                self.last_topk_stats_raw_unscaled = false;
                if (logits_use_dualfp16) {
                    try self.muse_k.encodeLmHeadTopKStatsDualFp16(
                        &enc,
                        BufferSlice.whole(&self.x_rot_buf),
                        self.weights.lm_head.weightsSlice(),
                        self.weights.lm_head.scalesSlice(),
                        BufferSlice.whole(&self.logits_buf),
                        BufferSlice.whole(&self.argmax_part_v_buf),
                        BufferSlice.whole(&self.argmax_part_i_buf),
                        BufferSlice.whole(&tb.out_ids),
                        BufferSlice.whole(&tb.out_vals),
                        BufferSlice.whole(&tb.out_flags),
                        BufferSlice.whole(&tb.out_sum_exp),
                        compute_logits_rows,
                        mc.vocab_size,
                        d,
                        tks.top_k,
                        tks.inv_temp,
                        mc.output_multiplier,
                        mc.final_logit_softcapping,
                    );
                } else {
                    try self.muse_k.encodeLmHeadTopKStatsW8A8(
                        &enc,
                        BufferSlice.whole(&self.x_i8_buf),
                        BufferSlice.whole(&self.x_sc_buf),
                        self.weights.lm_head.weightsSlice(),
                        self.weights.lm_head.scalesSlice(),
                        BufferSlice.whole(&self.logits_buf),
                        BufferSlice.whole(&self.argmax_part_v_buf),
                        BufferSlice.whole(&self.argmax_part_i_buf),
                        BufferSlice.whole(&tb.out_ids),
                        BufferSlice.whole(&tb.out_vals),
                        BufferSlice.whole(&tb.out_flags),
                        BufferSlice.whole(&tb.out_sum_exp),
                        compute_logits_rows,
                        mc.vocab_size,
                        d,
                        tks.top_k,
                        tks.inv_temp,
                        mc.output_multiplier,
                        mc.final_logit_softcapping,
                    );
                }
            } else {
                if (logits_use_dualfp16) {
                    try self.int8_k.encodeMatmulI8DualFp16Pc(&enc, BufferSlice.whole(&self.x_rot_buf), self.weights.lm_head.weightsSlice(), self.weights.lm_head.scalesSlice(), null, BufferSlice.whole(&self.logits_buf), compute_logits_rows, mc.vocab_size, d);
                } else if (use_f16in) {
                    try self.encodeVerifyLinear(&enc, &self.weights.lm_head, &self.logits_buf, compute_logits_rows);
                } else if (logits_use_nax) {
                    try self.encodeLinearW8A8Pc(&enc, BufferSlice.whole(&self.x_i8_buf), BufferSlice.whole(&self.x_sc_buf), self.weights.lm_head.weightsSlice(), self.weights.lm_head.scalesSlice(), BufferSlice.whole(&self.logits_buf), compute_logits_rows, mc.vocab_size, d);
                } else {
                    try self.int8_k.encodeGemvHint8PcPreRotated(&enc, BufferSlice.whole(&self.x_rot_buf), self.weights.lm_head.weightsSlice(), self.weights.lm_head.scalesSlice(), null, BufferSlice.whole(&self.logits_buf), compute_logits_rows, mc.vocab_size, d);
                }
                enc.memoryBarrier();
                switch (post_op) {
                    .argmax, .argmax_keep_logits => {
                        if (mc.output_multiplier <= 0.0) {
                            try self.muse_k.encodeLogitScaleSoftcap(
                                &enc,
                                BufferSlice.whole(&self.logits_buf),
                                compute_logits_rows * mc.vocab_size,
                                mc.output_multiplier,
                                mc.final_logit_softcapping,
                            );
                            enc.memoryBarrier();
                        }
                        try self.muse_k.encodeArgmaxRowsSplitVF32(
                            &enc,
                            BufferSlice.whole(&self.logits_buf),
                            BufferSlice.whole(&self.argmax_part_v_buf),
                            BufferSlice.whole(&self.argmax_part_i_buf),
                            BufferSlice.whole(&self.argmax_out_buf),
                            compute_logits_rows,
                            mc.vocab_size,
                            ARGMAX_SPLITV_SPLITS,
                        );
                    },
                    .argmax_pen => |ap| {
                        try self.muse_k.encodeLogitScaleSoftcap(
                            &enc,
                            BufferSlice.whole(&self.logits_buf),
                            compute_logits_rows * mc.vocab_size,
                            mc.output_multiplier,
                            mc.final_logit_softcapping,
                        );
                        if (ap.apply_penalties) {
                            enc.memoryBarrier();
                            const tb = &self.verify_topk_bufs.?;
                            try self.muse_k.encodeApplyPenaltiesVerifyF32(
                                &enc,
                                BufferSlice.whole(&self.logits_buf),
                                BufferSlice.whole(&tb.pen_base),
                                BufferSlice.whole(&tb.pen_draft),
                                compute_logits_rows,
                                mc.vocab_size,
                                ap.num_base_pen,
                                ap.num_draft_pen,
                                ap.rep_penalty,
                                ap.pres_penalty,
                                ap.freq_penalty,
                            );
                        }
                        enc.memoryBarrier();
                        try self.muse_k.encodeArgmaxRowsSplitVF32(
                            &enc,
                            BufferSlice.whole(&self.logits_buf),
                            BufferSlice.whole(&self.argmax_part_v_buf),
                            BufferSlice.whole(&self.argmax_part_i_buf),
                            BufferSlice.whole(&self.argmax_out_buf),
                            compute_logits_rows,
                            mc.vocab_size,
                            ARGMAX_SPLITV_SPLITS,
                        );
                    },
                    .topk => |tk| {
                        const tb = &self.verify_topk_bufs.?;
                        // When no penalties are applied and `output_multiplier > 0`, `softcap * tanh(scale * z / softcap)`
                        // is strictly monotonic, so Top-K indices are identical on raw logits; skip the full-vocab
                        // GPU scale+softcap pass (`M * 202K` floats) and post-process only the `M * K` Top-K values on CPU!
                        if (tk.apply_penalties or mc.output_multiplier <= 0.0) {
                            try self.muse_k.encodeLogitScaleSoftcap(
                                &enc,
                                BufferSlice.whole(&self.logits_buf),
                                compute_logits_rows * mc.vocab_size,
                                mc.output_multiplier,
                                mc.final_logit_softcapping,
                            );
                            if (tk.apply_penalties) {
                                enc.memoryBarrier();
                                try self.muse_k.encodeApplyPenaltiesVerifyF32(
                                    &enc,
                                    BufferSlice.whole(&self.logits_buf),
                                    BufferSlice.whole(&tb.pen_base),
                                    BufferSlice.whole(&tb.pen_draft),
                                    compute_logits_rows,
                                    mc.vocab_size,
                                    tk.num_base_pen,
                                    tk.num_draft_pen,
                                    tk.rep_penalty,
                                    tk.pres_penalty,
                                    tk.freq_penalty,
                                );
                            }
                            enc.memoryBarrier();
                        }
                        try self.muse_k.encodeTopkSplitVF32(
                            &enc,
                            BufferSlice.whole(&self.logits_buf),
                            BufferSlice.whole(&tb.part_ids),
                            BufferSlice.whole(&tb.part_vals),
                            BufferSlice.whole(&tb.part_flags),
                            BufferSlice.whole(&tb.out_ids),
                            BufferSlice.whole(&tb.out_vals),
                            BufferSlice.whole(&tb.out_flags),
                            compute_logits_rows,
                            mc.vocab_size,
                            tk.top_k,
                        );
                    },
                    .topk_stats => |tks| {
                        const tb = &self.verify_topk_bufs.?;
                        const fuse_post = (!tks.apply_penalties and mc.output_multiplier > 0.0);
                        self.last_topk_stats_raw_unscaled = fuse_post;
                        if (!fuse_post) {
                            try self.muse_k.encodeLogitScaleSoftcap(
                                &enc,
                                BufferSlice.whole(&self.logits_buf),
                                compute_logits_rows * mc.vocab_size,
                                mc.output_multiplier,
                                mc.final_logit_softcapping,
                            );
                            if (tks.apply_penalties) {
                                enc.memoryBarrier();
                                try self.muse_k.encodeApplyPenaltiesVerifyF32(
                                    &enc,
                                    BufferSlice.whole(&self.logits_buf),
                                    BufferSlice.whole(&tb.pen_base),
                                    BufferSlice.whole(&tb.pen_draft),
                                    compute_logits_rows,
                                    mc.vocab_size,
                                    tks.num_base_pen,
                                    tks.num_draft_pen,
                                    tks.rep_penalty,
                                    tks.pres_penalty,
                                    tks.freq_penalty,
                                );
                            }
                            enc.memoryBarrier();
                        }
                        try self.muse_k.encodeTopkSplitVStatsF32WithPost(
                            &enc,
                            BufferSlice.whole(&self.logits_buf),
                            BufferSlice.whole(&tb.part_ids),
                            BufferSlice.whole(&tb.part_vals),
                            BufferSlice.whole(&tb.part_flags),
                            BufferSlice.whole(&tb.part_max),
                            BufferSlice.whole(&tb.part_sum_exp),
                            BufferSlice.whole(&tb.out_ids),
                            BufferSlice.whole(&tb.out_vals),
                            BufferSlice.whole(&tb.out_flags),
                            BufferSlice.whole(&tb.out_sum_exp),
                            compute_logits_rows,
                            mc.vocab_size,
                            tks.top_k,
                            tks.inv_temp,
                            if (fuse_post) mc.output_multiplier else 1.0,
                            if (fuse_post) mc.final_logit_softcapping else 0.0,
                        );
                    },
                    .logits => {
                        try self.muse_k.encodeLogitScaleSoftcap(
                            &enc,
                            BufferSlice.whole(&self.logits_buf),
                            compute_logits_rows * mc.vocab_size,
                            mc.output_multiplier,
                            mc.final_logit_softcapping,
                        );
                    },
                }
            }
        }

        enc.end();
        if (async_submit) {
            // Submit next CB to the GPU queue BEFORE waiting on previous in-flight CB -> zero GPU bubble!
            try cb.commit();
            self.waitInFlightPrefill() catch |err| {
                _ = cb.wait(null, "muse_prefill_async_cleanup") catch {};
                cb.deinit();
                return err;
            };
            self.in_flight_prefill_cb = cb;
        } else {
            defer cb.deinit();
            try cb.commit();
            try self.waitInFlightPrefill();
            _ = try cb.wait(null, "muse_session");
        }

        pos_ptr.* = cur_pos + m;
        self.tap_last_rows = if (capture_taps and self.num_tap_layers > 0) m else 0;
    }

    // ------------------------------------------------------------------------
    // Core Packed Continuous-Batch Forward (`runBatchInternal`)
    // Reads ALL 30B weights ONCE across `B` active slots (`1..MAX_BATCH_SLOTS`)
    // while running per-slot QK/RoPE/KV-write & SDPA concurrently in ONE encoder!
    // ------------------------------------------------------------------------

    const BatchLogitMode = enum {
        all_rows,
        selected_last_per_slot,
    };

    fn runBatchInternal(
        self: *MuseMetalSession,
        slot_indices: []const usize,
        tokens_flat: []const u32,
        lens: []const usize,
        logit_mode: BatchLogitMode,
        compute_logits_mask: ?[]const bool,
        post_op: PostVerifyOp,
        capture_taps: bool,
    ) !usize {
        const b_len = slot_indices.len;
        if (b_len == 0) return error.EmptyPrompt;
        if (b_len > MuseMetalSession.MAX_BATCH_SLOTS or lens.len != b_len) return error.InvalidConfig;
        if (logit_mode == .selected_last_per_slot) {
            if (compute_logits_mask == null or compute_logits_mask.?.len != b_len) return error.InvalidConfig;
        }
        try self.waitInFlightPrefill();

        const mc = &self.weights.config;
        var slot_pos: [MuseMetalSession.MAX_BATCH_SLOTS]usize = undefined;
        var row_off: [MuseMetalSession.MAX_BATCH_SLOTS]usize = undefined;
        var gather_rows: [MuseMetalSession.MAX_BATCH_SLOTS]u32 = undefined;
        var total_m: usize = 0;
        var n_logits: usize = 0;

        for (slot_indices, 0..) |si, bi| {
            if (si >= MuseMetalSession.MAX_BATCH_SLOTS) return error.InvalidConfig;
            for (slot_indices[0..bi]) |prev| {
                if (prev == si) return error.InvalidConfig;
            }
            const sl = &(self.batch_slots[si] orelse return error.InvalidConfig);
            if (!sl.active) return error.InvalidConfig;
            const l = lens[bi];
            if (l == 0) return error.EmptyPrompt;
            try ensureKvSliceGlobalCapacity(self.allocator, self.device, mc, sl.kv, sl.pos, self.max_seq, sl.pos + l);
            slot_pos[bi] = sl.pos;
            row_off[bi] = total_m;
            total_m += l;
            if (logit_mode == .selected_last_per_slot) {
                if (compute_logits_mask.?[bi]) {
                    gather_rows[n_logits] = @intCast(total_m - 1);
                    n_logits += 1;
                }
            }
        }
        if (tokens_flat.len != total_m) return error.InvalidConfig;
        if (total_m > self.max_batch) return error.ContextLengthExceeded;
        for (tokens_flat) |t| if (t >= mc.vocab_size) return error.InvalidTokenId;

        const compute_logits_rows: usize = switch (logit_mode) {
            .all_rows => total_m,
            .selected_last_per_slot => n_logits,
        };
        if (compute_logits_rows > self.max_batch_verify_rows) return error.InvalidConfig;

        const tok_dst = try self.tok_buf.asSliceMut(u32);
        @memcpy(tok_dst[0..total_m], tokens_flat);
        if (logit_mode == .selected_last_per_slot and n_logits > 0) {
            const gd = try self.gather_row_buf.asSliceMut(u32);
            @memcpy(gd[0..n_logits], gather_rows[0..n_logits]);
        }

        const d = mc.hidden_size;
        const ff = mc.intermediate_size;
        const q_dim = mc.qDim();
        const kv_dim = mc.kvDim();
        const small_m_limit: usize = if (d >= 512 and self.muse_k.hasW8A8NarrowBk64Sg8())
            1
        else if (d >= 512)
            Int8KernelLib.hint8_small_m_route_max
        else
            Int8KernelLib.hint8_small_m_max;
        const use_dualfp16 = (total_m >= 2 and
            total_m <= Int8KernelLib.dual_fp16_max_m and
            (d % 64) == 0 and
            (ff % 64) == 0 and
            (q_dim % 64) == 0 and
            self.int8_k.hasDualFp16Nax() and
            self.int8_k.hasDualFp16NaxStacked4());
        const use_f16in = self.useF16Verify(total_m, compute_logits_rows);
        const use_nax = (!use_dualfp16 and !use_f16in and total_m > small_m_limit and self.int8_k.hasW8A8PcNax());
        const use_i8 = use_nax;
        const can_fuse_ppn = if (use_dualfp16)
            self.muse_k.canFusePostPreNormDualFp16(d)
        else
            self.muse_k.canFusePostPreNorm(d, use_i8);
        const can_nax_sdpa = (mc.head_dim == 128 and self.muse_k.hasSdpaNaxHd128() and (mc.num_attention_heads % mc.num_key_value_heads == 0));
        const can_prefill64 = (can_nax_sdpa and self.muse_k.hasSdpaNaxHd128Prefill64());
        const can_prefill64x64 = (can_nax_sdpa and mc.gqaRatio() == 16 and self.muse_k.hasSdpaNaxHd128Prefill64x64());
        const can_splitk64x64 = (can_prefill64x64 and self.muse_k.hasSdpaNaxHd128SplitK64x64());
        const can_fuse_rgf = self.muse_k.canFuseReduceGateFwht(mc.num_attention_heads, mc.head_dim, use_i8);
        const can_single_silu = (total_m >= 32 and self.muse_k.canSinglePassSiluFwhtI8Pc(ff));
        const can_fused_swiglu_f16 = (use_nax and
            total_m >= 64 and
            d >= 512 and
            (ff % 64) == 0 and
            (d % 256) == 0 and
            self.muse_k.hasMatmulSwiglu64x128F16Out() and
            self.muse_k.canSinglePassFwhtI8PcF16(ff));
        const max_fused_lm_rows: usize = if (self.muse_k.hasLmHeadArgmaxSplitKM64() and (d % 512) == 0) self.max_batch_verify_rows else 16;
        const max_fused_topk_rows: usize = if (self.muse_k.hasLmHeadTopKStatsW8A8M64() and (d % 512) == 0) self.max_batch_verify_rows else 16;
        const want_fused_lm_argmax = (post_op == .argmax and
            compute_logits_rows > 0 and
            compute_logits_rows <= max_fused_lm_rows and
            d >= 512 and
            (d % 64) == 0 and
            mc.output_multiplier > 0.0 and
            self.muse_k.hasLmHeadArgmaxSplitK() and
            self.int8_k.hasW8A8PcNax());
        const want_fused_lm_topk_stats = (post_op == .topk_stats and
            !post_op.topk_stats.apply_penalties and
            compute_logits_rows > 0 and
            compute_logits_rows <= max_fused_topk_rows and
            d >= 512 and
            (d % 64) == 0 and
            mc.output_multiplier > 0.0 and
            self.muse_k.hasLmHeadTopKStatsW8A8() and
            self.int8_k.hasW8A8PcNax());
        const logits_use_dualfp16 = (compute_logits_rows >= 1 and
            compute_logits_rows <= Int8KernelLib.dual_fp16_max_m and
            (d % 64) == 0 and
            self.int8_k.hasDualFp16Nax() and
            (if (want_fused_lm_argmax)
                self.muse_k.hasLmHeadArgmaxDualFp16()
            else if (want_fused_lm_topk_stats)
                self.muse_k.hasLmHeadTopKStatsDualFp16()
            else
                (compute_logits_rows >= 2)));
        const logits_use_nax = (!logits_use_dualfp16 and !use_f16in and
            ((compute_logits_rows > small_m_limit) or want_fused_lm_argmax or want_fused_lm_topk_stats) and
            self.int8_k.hasW8A8PcNax());
        const logits_use_i8 = logits_use_nax;
        const dummy_sc = BufferSlice.whole(&self.dummy_scale_buf);

        var cb = try self.device.beginCommandBuffer();
        defer cb.deinit();
        var enc = try cb.beginComputeEncoderConcurrent();

        // 1. Batched embed + scaleless `embed_norm` (and shared batch RoPE table concurrently, 0 extra barriers!)
        try self.muse_k.encodeEmbedA8G64Norm(
            &enc,
            BufferSlice.whole(&self.tok_buf),
            self.weights.embed_tokens.weightsSlice(),
            self.weights.embed_tokens.scalesSlice(),
            self.weights.embed_tokens.biasesSlice(),
            BufferSlice.whole(&self.h_buf),
            total_m,
            d,
            mc.rms_norm_eps,
        );
        const use_batch_desc_f16 = (self.sdpa_partial_f16_mode and self.muse_k.hasSdpaNaxHd128BatchF16());
        if (use_batch_desc_f16) {
            if (self.shared_rope_layer) |rli| {
                var rope_descs: [MuseMetalSession.MAX_BATCH_SLOTS]metal_kernels.MuseBatchSlotDesc = undefined;
                for (0..b_len) |bi| {
                    rope_descs[bi] = .{
                        .k_cache_addr = 0,
                        .v_cache_addr = 0,
                        .k_scales_addr = 0,
                        .v_scales_addr = 0,
                        .row_off = @intCast(row_off[bi]),
                        .q_len = @intCast(lens[bi]),
                        .start_pos = @intCast(slot_pos[bi]),
                        .kv_cap = 0,
                        .kv_cap_mask = 0,
                        .num_splits = 1,
                        .po_row_off = 0,
                        .q_tile_off = 0,
                    };
                }
                try self.muse_k.encodePrecomputeRopeCsBatch(
                    &enc,
                    self.layerRopeInvFreqSlice(rli),
                    BufferSlice.whole(&self.rope_cs_buf),
                    rope_descs[0..b_len],
                    total_m,
                    mc.head_dim,
                );
            }
        }
        enc.memoryBarrier();

        var did_fused_final_norm = false;

        // 2. 52 Decoder layers (all weights read ONCE across all B slots!)
        for (0..mc.num_hidden_layers) |li| {
            const lw = &self.weights.layers[li];
            const is_sliding = mc.layer_types[li] == .sliding_attention;
            const theta = mc.layer_rope_theta[li];
            const rope_slice = self.layerRopeInvFreqSlice(li);

            // 2a. Batched Pre-Attn Norm + QKVG projection
            if (li == 0 or !can_fuse_ppn) {
                if (use_dualfp16) {
                    try self.int8_k.encodeRmsNormRotateHint8DualFp16(&enc, BufferSlice.whole(&self.h_buf), BufferSlice.whole(&lw.input_layernorm), BufferSlice.whole(&self.x_rot_buf), total_m, d, mc.rms_norm_eps, HINT8_SEED);
                } else if (use_i8) {
                    try self.int8_k.encodeRmsNormFwhtQuantizeI8Pc(&enc, BufferSlice.whole(&self.h_buf), BufferSlice.whole(&lw.input_layernorm), BufferSlice.whole(&self.x_i8_buf), BufferSlice.whole(&self.x_sc_buf), total_m, d, mc.rms_norm_eps, HINT8_SEED);
                } else {
                    try self.int8_k.encodeRmsNormRotateHint8B256(&enc, BufferSlice.whole(&self.h_buf), BufferSlice.whole(&lw.input_layernorm), BufferSlice.whole(&self.x_rot_buf), total_m, d, mc.rms_norm_eps, HINT8_SEED);
                }
                enc.memoryBarrier();
            }
            if (use_dualfp16) {
                try self.int8_k.encodeMatmulI8DualFp16PcStacked4(&enc, BufferSlice.whole(&self.x_rot_buf), lw.qkvg_bank.weightsSlice(), lw.qkvg_bank.scalesSlice(), BufferSlice.whole(&self.q_buf), BufferSlice.whole(&self.k_buf), BufferSlice.whole(&self.v_buf), BufferSlice.whole(&self.gate_buf), total_m, d, 4, lw.qkvg_bank.slice_rows, lw.qkvg_bank.scale_elem_offsets, false);
            } else if (use_f16in) {
                try self.encodeVerifyQkvg(&enc, &lw.qkvg_bank, total_m);
            } else if (use_nax) {
                try self.encodeLinearW8A8PcStacked4(&enc, BufferSlice.whole(&self.x_i8_buf), BufferSlice.whole(&self.x_sc_buf), lw.qkvg_bank.weightsSlice(), lw.qkvg_bank.scalesSlice(), BufferSlice.whole(&self.q_buf), BufferSlice.whole(&self.k_buf), BufferSlice.whole(&self.v_buf), BufferSlice.whole(&self.gate_buf), total_m, d, 4, lw.qkvg_bank.slice_rows, lw.qkvg_bank.scale_elem_offsets);
            } else {
                try self.int8_k.encodeGemvHint8PcPreRotatedStacked(&enc, BufferSlice.whole(&self.x_rot_buf), lw.qkvg_bank.weightsSlice(), lw.qkvg_bank.scalesSlice(), BufferSlice.whole(&self.q_buf), BufferSlice.whole(&self.k_buf), BufferSlice.whole(&self.v_buf), BufferSlice.whole(&self.gate_buf), total_m, d, 4, lw.qkvg_bank.slice_rows, lw.qkvg_bank.scale_elem_offsets, false);
            }
            enc.memoryBarrier();

            var did_fused_gate = false;
            if (use_batch_desc_f16) {
                var max_q_len: usize = 0;
                var max_eff_kv: usize = 0;
                for (0..b_len) |bi| {
                    if (lens[bi] > max_q_len) max_q_len = lens[bi];
                    const ekv = if (is_sliding) @min(slot_pos[bi] + lens[bi], mc.sliding_window) else (slot_pos[bi] + lens[bi]);
                    if (ekv > max_eff_kv) max_eff_kv = ekv;
                }
                const all_m1 = (max_q_len == 1);
                const m1_use_bn64 = (max_eff_kv >= 8192);
                const bn_batch: usize = if (all_m1) (if (m1_use_bn64) 64 else 32) else 64;
                const target_per_slot = @max(@as(usize, 16), (128 + b_len - 1) / b_len);

                var slot_splits: [MuseMetalSession.MAX_BATCH_SLOTS]usize = @splat(1);
                var sum_partial_rows: usize = 0;
                if (total_m <= self.sdpa_partial_budget) {
                    for (0..b_len) |bi| {
                        const slot_eff_kv = if (is_sliding) @min(slot_pos[bi] + lens[bi], mc.sliding_window) else (slot_pos[bi] + lens[bi]);
                        const sp = self.chooseNaxSdpaSplitsF16(lens[bi], total_m, slot_eff_kv, target_per_slot, bn_batch);
                        slot_splits[bi] = sp;
                        sum_partial_rows += lens[bi] * sp;
                    }
                    while (sum_partial_rows > self.sdpa_partial_budget) {
                        var max_bi: usize = 0;
                        var max_sp: usize = 1;
                        for (0..b_len) |bi| {
                            if (slot_splits[bi] > max_sp) {
                                max_sp = slot_splits[bi];
                                max_bi = bi;
                            }
                        }
                        if (max_sp <= 1) break;
                        const new_sp = @max(@as(usize, 1), max_sp / 2);
                        sum_partial_rows -= lens[max_bi] * (max_sp - new_sp);
                        slot_splits[max_bi] = new_sp;
                    }
                } else {
                    sum_partial_rows = total_m;
                }

                var slot_descs: [MuseMetalSession.MAX_BATCH_SLOTS]metal_kernels.MuseBatchSlotDesc = undefined;
                var cur_po_row: usize = 0;
                var cur_q_tile: usize = 0;
                var max_splits: usize = 1;
                for (slot_indices, 0..) |si, bi| {
                    const lk = &self.batch_slots[si].?.kv[li];
                    const ks_addr: u64 = if (lk.k_scales) |*b| b.gpu_address else self.dummy_scale_buf.gpu_address;
                    const vs_addr: u64 = if (lk.v_scales) |*b| b.gpu_address else self.dummy_scale_buf.gpu_address;
                    slot_descs[bi] = .{
                        .k_cache_addr = lk.k_cache.gpu_address,
                        .v_cache_addr = lk.v_cache.gpu_address,
                        .k_scales_addr = ks_addr,
                        .v_scales_addr = vs_addr,
                        .row_off = @intCast(row_off[bi]),
                        .q_len = @intCast(lens[bi]),
                        .start_pos = @intCast(slot_pos[bi]),
                        .kv_cap = @intCast(lk.cap),
                        .kv_cap_mask = kvCapMaskU32(is_sliding, lk.cap),
                        .num_splits = @intCast(slot_splits[bi]),
                        .po_row_off = @intCast(cur_po_row),
                        .q_tile_off = @intCast(cur_q_tile),
                    };
                    if (slot_splits[bi] > max_splits) max_splits = slot_splits[bi];
                    cur_po_row += lens[bi] * slot_splits[bi];
                    cur_q_tile += (lens[bi] + 3) / 4;
                }

                const use_shared_cs = (self.shared_rope_layer != null and theta > 0.0 and theta == self.shared_rope_theta);
                try self.muse_k.encodeQkNormRopeKvWriteQ16Batch(
                    &enc,
                    BufferSlice.whole(&self.q_buf),
                    BufferSlice.whole(&self.k_buf),
                    BufferSlice.whole(&self.v_buf),
                    BufferSlice.whole(&self.q_half_gqa_buf),
                    rope_slice,
                    BufferSlice.whole(&self.rope_cs_buf),
                    slot_descs[0..b_len],
                    total_m,
                    mc.num_attention_heads,
                    mc.num_key_value_heads,
                    is_sliding,
                    self.kv_format,
                    use_shared_cs,
                    mc.rms_norm_eps,
                    mc.qk_scale_factor,
                    theta,
                );
                enc.memoryBarrier();

                const can_fwht_f16 = (use_i8 and can_fuse_rgf and (q_dim % HINT8_BLOCK_SIZE) == 0 and (q_dim / HINT8_BLOCK_SIZE) <= 32);
                if (max_splits == 1 and !all_m1 and can_fwht_f16) {
                    try self.muse_k.encodeSdpaNaxHd128Prefill64x64GatedF16Batch(
                        &enc,
                        BufferSlice.whole(&self.q_half_gqa_buf),
                        BufferSlice.whole(&self.gate_buf),
                        BufferSlice.whole(&self.attn_out_buf),
                        slot_descs[0..b_len],
                        cur_q_tile,
                        mc.num_attention_heads,
                        mc.num_key_value_heads,
                        if (is_sliding) mc.sliding_window else 0,
                        self.kv_format,
                    );
                    enc.memoryBarrier();
                    try self.muse_k.encodeFwhtQuantizeI8PcF16(
                        &enc,
                        BufferSlice.whole(&self.attn_out_buf),
                        BufferSlice.whole(&self.x_i8_buf),
                        BufferSlice.whole(&self.x_sc_buf),
                        total_m,
                        q_dim,
                        HINT8_SEED,
                    );
                    did_fused_gate = true;
                } else if (sum_partial_rows <= self.sdpa_partial_budget) {
                    if (all_m1) {
                        try self.muse_k.encodeSdpaNaxHd128M1Q16F16Batch(
                            &enc,
                            BufferSlice.whole(&self.q_half_gqa_buf),
                            BufferSlice.whole(&self.sdpa_partial_out),
                            BufferSlice.whole(&self.sdpa_partial_ml),
                            slot_descs[0..b_len],
                            max_splits,
                            mc.num_attention_heads,
                            mc.num_key_value_heads,
                            if (is_sliding) mc.sliding_window else 0,
                            self.kv_format,
                            m1_use_bn64,
                        );
                    } else {
                        try self.muse_k.encodeSdpaNaxHd128SplitK64x64F16Batch(
                            &enc,
                            BufferSlice.whole(&self.q_half_gqa_buf),
                            BufferSlice.whole(&self.sdpa_partial_out),
                            BufferSlice.whole(&self.sdpa_partial_ml),
                            slot_descs[0..b_len],
                            max_splits,
                            cur_q_tile,
                            mc.num_attention_heads,
                            mc.num_key_value_heads,
                            if (is_sliding) mc.sliding_window else 0,
                            self.kv_format,
                        );
                    }
                    enc.memoryBarrier();
                    if (can_fuse_rgf) {
                        if (use_dualfp16) {
                            try self.muse_k.encodeSdpaReduceGateFwhtDualFp16BatchF16(
                                &enc,
                                BufferSlice.whole(&self.sdpa_partial_out),
                                BufferSlice.whole(&self.sdpa_partial_ml),
                                BufferSlice.whole(&self.gate_buf),
                                BufferSlice.whole(&self.x_rot_buf),
                                slot_descs[0..b_len],
                                total_m,
                                mc.num_attention_heads,
                                mc.head_dim,
                                HINT8_SEED,
                            );
                        } else if (use_i8) {
                            try self.muse_k.encodeSdpaReduceGateFwhtI8BatchF16(
                                &enc,
                                BufferSlice.whole(&self.sdpa_partial_out),
                                BufferSlice.whole(&self.sdpa_partial_ml),
                                BufferSlice.whole(&self.gate_buf),
                                BufferSlice.whole(&self.x_i8_buf),
                                BufferSlice.whole(&self.x_sc_buf),
                                slot_descs[0..b_len],
                                total_m,
                                mc.num_attention_heads,
                                mc.head_dim,
                                HINT8_SEED,
                            );
                        } else {
                            try self.muse_k.encodeSdpaReduceGateFwhtF32BatchF16(
                                &enc,
                                BufferSlice.whole(&self.sdpa_partial_out),
                                BufferSlice.whole(&self.sdpa_partial_ml),
                                BufferSlice.whole(&self.gate_buf),
                                BufferSlice.whole(&self.x_rot_buf),
                                slot_descs[0..b_len],
                                total_m,
                                mc.num_attention_heads,
                                mc.head_dim,
                                HINT8_SEED,
                            );
                        }
                        did_fused_gate = true;
                    } else {
                        const head_po_bytes: u64 = @intCast(mc.num_attention_heads * mc.head_dim * @sizeOf(f16));
                        const head_ml_bytes: u64 = @intCast(mc.num_attention_heads * 2 * @sizeOf(f32));
                        for (0..b_len) |bi| {
                            const q_f32_off: u64 = @intCast(row_off[bi] * q_dim * @sizeOf(f32));
                            try self.muse_k.encodeSdpaReduceF16(
                                &enc,
                                BufferSlice.at(&self.sdpa_partial_out, @as(u64, slot_descs[bi].po_row_off) * head_po_bytes),
                                BufferSlice.at(&self.sdpa_partial_ml, @as(u64, slot_descs[bi].po_row_off) * head_ml_bytes),
                                BufferSlice.at(&self.attn_out_buf, q_f32_off),
                                lens[bi],
                                mc.num_attention_heads,
                                mc.head_dim,
                                slot_splits[bi],
                            );
                        }
                    }
                } else {
                    for (slot_indices, 0..) |si, bi| {
                        const lk = &self.batch_slots[si].?.kv[li];
                        const ks_slice = if (lk.k_scales) |*b| BufferSlice.whole(b) else dummy_sc;
                        const vs_slice = if (lk.v_scales) |*b| BufferSlice.whole(b) else dummy_sc;
                        const q_off: u64 = @intCast(row_off[bi] * q_dim * @sizeOf(f32));
                        const q16_off: u64 = @intCast(row_off[bi] * q_dim * @sizeOf(f16));
                        try self.muse_k.encodeSdpaNaxHd128Prefill64x64(
                            &enc,
                            BufferSlice.at(&self.q_half_gqa_buf, q16_off),
                            BufferSlice.whole(&lk.k_cache),
                            BufferSlice.whole(&lk.v_cache),
                            ks_slice,
                            vs_slice,
                            BufferSlice.at(&self.attn_out_buf, q_off),
                            lens[bi],
                            slot_pos[bi],
                            mc.num_attention_heads,
                            mc.num_key_value_heads,
                            lk.cap,
                            if (is_sliding) mc.sliding_window else 0,
                            self.kv_format,
                        );
                    }
                }
            } else {
                // Per-slot Split-K selection so 1 short slot never crushes `splitk64x64` for long slots!
                var slot_splits: [MuseMetalSession.MAX_BATCH_SLOTS]usize = @splat(1);
                var slot_use_split64x64: [MuseMetalSession.MAX_BATCH_SLOTS]bool = @splat(false);
                var slot_po_off: [MuseMetalSession.MAX_BATCH_SLOTS]u64 = @splat(0);
                var slot_ml_off: [MuseMetalSession.MAX_BATCH_SLOTS]u64 = @splat(0);
                var any_slot_splitk = false;
                var all_same_splits = true;
                var common_splits: usize = 1;
                if (can_nax_sdpa) {
                    const target_per_slot = @max(@as(usize, 20), (160 + b_len - 1) / b_len);
                    var sum_partial_rows: usize = 0;
                    for (0..b_len) |bi| {
                        const slot_eff_kv = if (is_sliding) @min(slot_pos[bi] + lens[bi], mc.sliding_window) else (slot_pos[bi] + lens[bi]);
                        const u64x64 = (can_splitk64x64 and lens[bi] >= 2 and slot_eff_kv >= 128);
                        slot_use_split64x64[bi] = u64x64;
                        const sp = self.chooseNaxSdpaSplits(lens[bi], lens[bi] * b_len, slot_eff_kv, target_per_slot, u64x64);
                        slot_splits[bi] = sp;
                        sum_partial_rows += lens[bi] * sp;
                    }
                    while (sum_partial_rows > self.sdpa_partial_budget) {
                        var max_bi: usize = 0;
                        var max_sp: usize = 1;
                        for (0..b_len) |bi| {
                            if (slot_splits[bi] > max_sp) {
                                max_sp = slot_splits[bi];
                                max_bi = bi;
                            }
                        }
                        if (max_sp <= 1) break;
                        const new_sp = @max(@as(usize, 1), max_sp / 2);
                        sum_partial_rows -= lens[max_bi] * (max_sp - new_sp);
                        slot_splits[max_bi] = new_sp;
                    }
                    var cur_partial_rows: u64 = 0;
                    const head_po_bytes: u64 = @intCast(mc.num_attention_heads * mc.head_dim * @sizeOf(f32));
                    const head_ml_bytes: u64 = @intCast(mc.num_attention_heads * @sizeOf(f32));
                    common_splits = slot_splits[0];
                    for (0..b_len) |bi| {
                        if (slot_splits[bi] > 1) any_slot_splitk = true;
                        if (slot_splits[bi] != common_splits) all_same_splits = false;
                        slot_po_off[bi] = cur_partial_rows * head_po_bytes;
                        slot_ml_off[bi] = cur_partial_rows * head_ml_bytes;
                        if (slot_splits[bi] > 1) {
                            cur_partial_rows += @intCast(lens[bi] * slot_splits[bi]);
                        }
                    }
                }

                // 2b. Per-slot QK-RMSNorm + RoPE + KV write (disjoint buffers -> execute concurrently!)
                for (slot_indices, 0..) |si, bi| {
                    const lk = &self.batch_slots[si].?.kv[li];
                    const ks_slice = if (lk.k_scales) |*b| BufferSlice.whole(b) else dummy_sc;
                    const vs_slice = if (lk.v_scales) |*b| BufferSlice.whole(b) else dummy_sc;
                    const q_off: u64 = @intCast(row_off[bi] * q_dim * @sizeOf(f32));
                    const kv_off: u64 = @intCast(row_off[bi] * kv_dim * @sizeOf(f32));
                    const slot_use_64x64 = slot_use_split64x64[bi] or (can_prefill64x64 and slot_splits[bi] == 1 and lens[bi] >= 64);
                    if (slot_use_64x64) {
                        const q16_off: u64 = @intCast(row_off[bi] * q_dim * @sizeOf(f16));
                        try self.muse_k.encodeQkNormRopeKvWriteQ16(
                            &enc,
                            BufferSlice.at(&self.q_buf, q_off),
                            BufferSlice.at(&self.k_buf, kv_off),
                            BufferSlice.at(&self.v_buf, kv_off),
                            BufferSlice.at(&self.q_half_gqa_buf, q16_off),
                            BufferSlice.whole(&lk.k_cache),
                            BufferSlice.whole(&lk.v_cache),
                            ks_slice,
                            vs_slice,
                            rope_slice,
                            lens[bi],
                            slot_pos[bi],
                            mc.num_attention_heads,
                            mc.num_key_value_heads,
                            lk.cap,
                            is_sliding,
                            self.kv_format,
                            mc.rms_norm_eps,
                            mc.qk_scale_factor,
                            theta,
                        );
                    } else {
                        try self.muse_k.encodeQkNormRopeKvWrite(
                            &enc,
                            BufferSlice.at(&self.q_buf, q_off),
                            BufferSlice.at(&self.k_buf, kv_off),
                            BufferSlice.at(&self.v_buf, kv_off),
                            BufferSlice.whole(&lk.k_cache),
                            BufferSlice.whole(&lk.v_cache),
                            ks_slice,
                            vs_slice,
                            rope_slice,
                            lens[bi],
                            slot_pos[bi],
                            mc.num_attention_heads,
                            mc.num_key_value_heads,
                            mc.head_dim,
                            lk.cap,
                            is_sliding,
                            self.kv_format,
                            mc.rms_norm_eps,
                            mc.qk_scale_factor,
                            theta,
                        );
                    }
                }
                enc.memoryBarrier();

                // 2c. Per-slot Causal GQA SDPA (all B slots execute concurrently with independent per-slot splits!)
                if (can_nax_sdpa) {
                    for (slot_indices, 0..) |si, bi| {
                        const lk = &self.batch_slots[si].?.kv[li];
                        const ks_slice = if (lk.k_scales) |*b| BufferSlice.whole(b) else dummy_sc;
                        const vs_slice = if (lk.v_scales) |*b| BufferSlice.whole(b) else dummy_sc;
                        const sp = slot_splits[bi];
                        if (sp > 1) {
                            if (slot_use_split64x64[bi]) {
                                const q16_off: u64 = @intCast(row_off[bi] * q_dim * @sizeOf(f16));
                                try self.muse_k.encodeSdpaNaxHd128SplitK64x64(
                                    &enc,
                                    BufferSlice.at(&self.q_half_gqa_buf, q16_off),
                                    BufferSlice.whole(&lk.k_cache),
                                    BufferSlice.whole(&lk.v_cache),
                                    ks_slice,
                                    vs_slice,
                                    BufferSlice.at(&self.sdpa_partial_out, slot_po_off[bi]),
                                    BufferSlice.at(&self.sdpa_partial_m, slot_ml_off[bi]),
                                    BufferSlice.at(&self.sdpa_partial_l, slot_ml_off[bi]),
                                    lens[bi],
                                    slot_pos[bi],
                                    mc.num_attention_heads,
                                    mc.num_key_value_heads,
                                    lk.cap,
                                    if (is_sliding) mc.sliding_window else 0,
                                    self.kv_format,
                                    sp,
                                );
                            } else {
                                const q_off: u64 = @intCast(row_off[bi] * q_dim * @sizeOf(f32));
                                try self.muse_k.encodeSdpaNaxHd128SplitK(
                                    &enc,
                                    BufferSlice.at(&self.q_buf, q_off),
                                    BufferSlice.whole(&lk.k_cache),
                                    BufferSlice.whole(&lk.v_cache),
                                    ks_slice,
                                    vs_slice,
                                    BufferSlice.at(&self.sdpa_partial_out, slot_po_off[bi]),
                                    BufferSlice.at(&self.sdpa_partial_m, slot_ml_off[bi]),
                                    BufferSlice.at(&self.sdpa_partial_l, slot_ml_off[bi]),
                                    lens[bi],
                                    slot_pos[bi],
                                    mc.num_attention_heads,
                                    mc.num_key_value_heads,
                                    lk.cap,
                                    if (is_sliding) mc.sliding_window else 0,
                                    self.kv_format,
                                    sp,
                                );
                            }
                        } else {
                            const q_off: u64 = @intCast(row_off[bi] * q_dim * @sizeOf(f32));
                            if (slot_use_split64x64[bi] or (lens[bi] >= 64 and can_prefill64x64)) {
                                const q16_off: u64 = @intCast(row_off[bi] * q_dim * @sizeOf(f16));
                                try self.muse_k.encodeSdpaNaxHd128Prefill64x64(
                                    &enc,
                                    BufferSlice.at(&self.q_half_gqa_buf, q16_off),
                                    BufferSlice.whole(&lk.k_cache),
                                    BufferSlice.whole(&lk.v_cache),
                                    ks_slice,
                                    vs_slice,
                                    BufferSlice.at(&self.attn_out_buf, q_off),
                                    lens[bi],
                                    slot_pos[bi],
                                    mc.num_attention_heads,
                                    mc.num_key_value_heads,
                                    lk.cap,
                                    if (is_sliding) mc.sliding_window else 0,
                                    self.kv_format,
                                );
                            } else if (lens[bi] >= 64 and can_prefill64) {
                                try self.muse_k.encodeSdpaNaxHd128Prefill64(
                                    &enc,
                                    BufferSlice.at(&self.q_buf, q_off),
                                    BufferSlice.whole(&lk.k_cache),
                                    BufferSlice.whole(&lk.v_cache),
                                    ks_slice,
                                    vs_slice,
                                    BufferSlice.at(&self.attn_out_buf, q_off),
                                    lens[bi],
                                    slot_pos[bi],
                                    mc.num_attention_heads,
                                    mc.num_key_value_heads,
                                    lk.cap,
                                    if (is_sliding) mc.sliding_window else 0,
                                    self.kv_format,
                                );
                            } else {
                                try self.muse_k.encodeSdpaNaxHd128(
                                    &enc,
                                    BufferSlice.at(&self.q_buf, q_off),
                                    BufferSlice.whole(&lk.k_cache),
                                    BufferSlice.whole(&lk.v_cache),
                                    ks_slice,
                                    vs_slice,
                                    BufferSlice.at(&self.attn_out_buf, q_off),
                                    lens[bi],
                                    slot_pos[bi],
                                    mc.num_attention_heads,
                                    mc.num_key_value_heads,
                                    lk.cap,
                                    if (is_sliding) mc.sliding_window else 0,
                                    self.kv_format,
                                );
                            }
                        }
                    }
                    if (any_slot_splitk) {
                        enc.memoryBarrier();
                        if (all_same_splits and common_splits > 1) {
                            if (can_fuse_rgf) {
                                if (use_dualfp16) {
                                    try self.muse_k.encodeSdpaReduceGateFwhtDualFp16(
                                        &enc,
                                        BufferSlice.whole(&self.sdpa_partial_out),
                                        BufferSlice.whole(&self.sdpa_partial_m),
                                        BufferSlice.whole(&self.sdpa_partial_l),
                                        BufferSlice.whole(&self.gate_buf),
                                        BufferSlice.whole(&self.x_rot_buf),
                                        total_m,
                                        mc.num_attention_heads,
                                        mc.head_dim,
                                        common_splits,
                                        HINT8_SEED,
                                    );
                                } else if (use_i8) {
                                    if (total_m < 40 and common_splits >= 4) {
                                        try self.muse_k.encodeSdpaReduceGateFwhtI8PcParallel(
                                            &enc,
                                            BufferSlice.whole(&self.sdpa_partial_out),
                                            BufferSlice.whole(&self.sdpa_partial_m),
                                            BufferSlice.whole(&self.sdpa_partial_l),
                                            BufferSlice.whole(&self.gate_buf),
                                            BufferSlice.whole(&self.x_rot_buf),
                                            BufferSlice.whole(&self.part_amax_buf),
                                            BufferSlice.whole(&self.x_i8_buf),
                                            BufferSlice.whole(&self.x_sc_buf),
                                            total_m,
                                            mc.num_attention_heads,
                                            mc.head_dim,
                                            common_splits,
                                            HINT8_SEED,
                                        );
                                    } else {
                                        try self.muse_k.encodeSdpaReduceGateFwhtI8Pc(
                                            &enc,
                                            BufferSlice.whole(&self.sdpa_partial_out),
                                            BufferSlice.whole(&self.sdpa_partial_m),
                                            BufferSlice.whole(&self.sdpa_partial_l),
                                            BufferSlice.whole(&self.gate_buf),
                                            BufferSlice.whole(&self.x_i8_buf),
                                            BufferSlice.whole(&self.x_sc_buf),
                                            total_m,
                                            mc.num_attention_heads,
                                            mc.head_dim,
                                            common_splits,
                                            HINT8_SEED,
                                        );
                                    }
                                } else {
                                    try self.muse_k.encodeSdpaReduceGateFwhtF32(
                                        &enc,
                                        BufferSlice.whole(&self.sdpa_partial_out),
                                        BufferSlice.whole(&self.sdpa_partial_m),
                                        BufferSlice.whole(&self.sdpa_partial_l),
                                        BufferSlice.whole(&self.gate_buf),
                                        BufferSlice.whole(&self.x_rot_buf),
                                        total_m,
                                        mc.num_attention_heads,
                                        mc.head_dim,
                                        common_splits,
                                        HINT8_SEED,
                                    );
                                }
                                did_fused_gate = true;
                            } else {
                                try self.muse_k.encodeSdpaReduce(
                                    &enc,
                                    BufferSlice.whole(&self.sdpa_partial_out),
                                    BufferSlice.whole(&self.sdpa_partial_m),
                                    BufferSlice.whole(&self.sdpa_partial_l),
                                    BufferSlice.whole(&self.attn_out_buf),
                                    total_m,
                                    mc.num_attention_heads,
                                    mc.head_dim,
                                    common_splits,
                                );
                            }
                        } else {
                            // Heterogeneous per-slot splits: run disjoint per-slot reduce+gate+FWHT concurrently!
                            // (For Dual-FP16 `[2*total_m, q_dim]` layout, reduce to `attn_out_buf` then run 1 batched Dual-FP16 gate+FWHT.)
                            if (can_fuse_rgf and !use_dualfp16) {
                                for (0..b_len) |bi| {
                                    const q_f32_off: u64 = @intCast(row_off[bi] * q_dim * @sizeOf(f32));
                                    const q_i8_off: u64 = @intCast(row_off[bi] * q_dim);
                                    const sc_off: u64 = @intCast(row_off[bi] * @sizeOf(f32));
                                    if (slot_splits[bi] > 1) {
                                        if (use_i8) {
                                            try self.muse_k.encodeSdpaReduceGateFwhtI8Pc(
                                                &enc,
                                                BufferSlice.at(&self.sdpa_partial_out, slot_po_off[bi]),
                                                BufferSlice.at(&self.sdpa_partial_m, slot_ml_off[bi]),
                                                BufferSlice.at(&self.sdpa_partial_l, slot_ml_off[bi]),
                                                BufferSlice.at(&self.gate_buf, q_f32_off),
                                                BufferSlice.at(&self.x_i8_buf, q_i8_off),
                                                BufferSlice.at(&self.x_sc_buf, sc_off),
                                                lens[bi],
                                                mc.num_attention_heads,
                                                mc.head_dim,
                                                slot_splits[bi],
                                                HINT8_SEED,
                                            );
                                        } else {
                                            try self.muse_k.encodeSdpaReduceGateFwhtF32(
                                                &enc,
                                                BufferSlice.at(&self.sdpa_partial_out, slot_po_off[bi]),
                                                BufferSlice.at(&self.sdpa_partial_m, slot_ml_off[bi]),
                                                BufferSlice.at(&self.sdpa_partial_l, slot_ml_off[bi]),
                                                BufferSlice.at(&self.gate_buf, q_f32_off),
                                                BufferSlice.at(&self.x_rot_buf, q_f32_off),
                                                lens[bi],
                                                mc.num_attention_heads,
                                                mc.head_dim,
                                                slot_splits[bi],
                                                HINT8_SEED,
                                            );
                                        }
                                    } else {
                                        if (use_i8) {
                                            try self.int8_k.encodeSigmoidGateFwhtQuantizeI8Pc(
                                                &enc,
                                                BufferSlice.at(&self.attn_out_buf, q_f32_off),
                                                BufferSlice.at(&self.gate_buf, q_f32_off),
                                                BufferSlice.at(&self.x_i8_buf, q_i8_off),
                                                BufferSlice.at(&self.x_sc_buf, sc_off),
                                                lens[bi],
                                                q_dim,
                                                HINT8_SEED,
                                            );
                                        } else {
                                            try self.int8_k.encodeSigmoidGateRotateHint8B256(
                                                &enc,
                                                BufferSlice.at(&self.attn_out_buf, q_f32_off),
                                                BufferSlice.at(&self.gate_buf, q_f32_off),
                                                BufferSlice.at(&self.x_rot_buf, q_f32_off),
                                                lens[bi],
                                                q_dim,
                                                HINT8_SEED,
                                            );
                                        }
                                    }
                                }
                                did_fused_gate = true;
                            } else {
                                for (0..b_len) |bi| {
                                    if (slot_splits[bi] > 1) {
                                        const q_f32_off: u64 = @intCast(row_off[bi] * q_dim * @sizeOf(f32));
                                        try self.muse_k.encodeSdpaReduce(
                                            &enc,
                                            BufferSlice.at(&self.sdpa_partial_out, slot_po_off[bi]),
                                            BufferSlice.at(&self.sdpa_partial_m, slot_ml_off[bi]),
                                            BufferSlice.at(&self.sdpa_partial_l, slot_ml_off[bi]),
                                            BufferSlice.at(&self.attn_out_buf, q_f32_off),
                                            lens[bi],
                                            mc.num_attention_heads,
                                            mc.head_dim,
                                            slot_splits[bi],
                                        );
                                    }
                                }
                            }
                        }
                    }
                } else {
                    // Non-NAX fallback (`head_dim != 128`): 1 split per slot -> disjoint partial slices
                    const po_row_bytes: u64 = @intCast(mc.num_attention_heads * mc.head_dim * @sizeOf(f32));
                    const ml_row_bytes: u64 = @intCast(mc.num_attention_heads * @sizeOf(f32));
                    for (slot_indices, 0..) |si, bi| {
                        const lk = &self.batch_slots[si].?.kv[li];
                        const ks_slice = if (lk.k_scales) |*b| BufferSlice.whole(b) else dummy_sc;
                        const vs_slice = if (lk.v_scales) |*b| BufferSlice.whole(b) else dummy_sc;
                        const q_off: u64 = @intCast(row_off[bi] * q_dim * @sizeOf(f32));
                        try self.muse_k.encodeSdpa(
                            &enc,
                            BufferSlice.at(&self.q_buf, q_off),
                            BufferSlice.whole(&lk.k_cache),
                            BufferSlice.whole(&lk.v_cache),
                            ks_slice,
                            vs_slice,
                            BufferSlice.at(&self.sdpa_partial_out, @as(u64, @intCast(row_off[bi])) * po_row_bytes),
                            BufferSlice.at(&self.sdpa_partial_m, @as(u64, @intCast(row_off[bi])) * ml_row_bytes),
                            BufferSlice.at(&self.sdpa_partial_l, @as(u64, @intCast(row_off[bi])) * ml_row_bytes),
                            BufferSlice.at(&self.attn_out_buf, q_off),
                            lens[bi],
                            slot_pos[bi],
                            mc.num_attention_heads,
                            mc.num_key_value_heads,
                            mc.head_dim,
                            lk.cap,
                            if (is_sliding) mc.sliding_window else 0,
                            self.kv_format,
                            1,
                        );
                    }
                }
            }
            enc.memoryBarrier();

            // 2d. Batched Sigmoid Gate + FWHT -> `o_proj`
            if (!did_fused_gate) {
                if (use_dualfp16) {
                    try self.int8_k.encodeSigmoidGateRotateHint8DualFp16(&enc, BufferSlice.whole(&self.attn_out_buf), BufferSlice.whole(&self.gate_buf), BufferSlice.whole(&self.x_rot_buf), total_m, q_dim, HINT8_SEED);
                } else if (use_i8) {
                    try self.int8_k.encodeSigmoidGateFwhtQuantizeI8Pc(&enc, BufferSlice.whole(&self.attn_out_buf), BufferSlice.whole(&self.gate_buf), BufferSlice.whole(&self.x_i8_buf), BufferSlice.whole(&self.x_sc_buf), total_m, q_dim, HINT8_SEED);
                } else {
                    try self.int8_k.encodeSigmoidGateRotateHint8B256(&enc, BufferSlice.whole(&self.attn_out_buf), BufferSlice.whole(&self.gate_buf), BufferSlice.whole(&self.x_rot_buf), total_m, q_dim, HINT8_SEED);
                }
                enc.memoryBarrier();
            }
            if (use_dualfp16) {
                try self.int8_k.encodeMatmulI8DualFp16Pc(&enc, BufferSlice.whole(&self.x_rot_buf), lw.o_proj.weightsSlice(), lw.o_proj.scalesSlice(), null, BufferSlice.whole(&self.proj_buf), total_m, d, q_dim);
            } else if (use_f16in) {
                try self.encodeVerifyLinear(&enc, &lw.o_proj, &self.proj_buf, total_m);
            } else if (use_nax) {
                try self.encodeLinearW8A8Pc(&enc, BufferSlice.whole(&self.x_i8_buf), BufferSlice.whole(&self.x_sc_buf), lw.o_proj.weightsSlice(), lw.o_proj.scalesSlice(), BufferSlice.whole(&self.proj_buf), total_m, d, q_dim);
            } else {
                try self.int8_k.encodeGemvHint8PcPreRotated(&enc, BufferSlice.whole(&self.x_rot_buf), lw.o_proj.weightsSlice(), lw.o_proj.scalesSlice(), null, BufferSlice.whole(&self.proj_buf), total_m, d, q_dim);
            }
            enc.memoryBarrier();

            // 2e+2f. Batched Post-Attn Norm + Pre-FFN Norm + SwiGLU MLP
            if (can_fuse_ppn) {
                if (use_dualfp16) {
                    try self.muse_k.encodePostNormResPreNormDualFp16(&enc, BufferSlice.whole(&self.h_buf), BufferSlice.whole(&self.proj_buf), BufferSlice.whole(&lw.post_attention_layernorm), BufferSlice.whole(&lw.pre_feedforward_layernorm), BufferSlice.whole(&self.x_rot_buf), total_m, d, mc.post_norm_eps, mc.rms_norm_eps, HINT8_SEED);
                } else if (use_i8) {
                    try self.muse_k.encodePostNormResPreNormI8Pc(&enc, BufferSlice.whole(&self.h_buf), BufferSlice.whole(&self.proj_buf), BufferSlice.whole(&lw.post_attention_layernorm), BufferSlice.whole(&lw.pre_feedforward_layernorm), BufferSlice.whole(&self.x_i8_buf), BufferSlice.whole(&self.x_sc_buf), total_m, d, mc.post_norm_eps, mc.rms_norm_eps, HINT8_SEED);
                } else {
                    try self.muse_k.encodePostNormResPreNormRotF32(&enc, BufferSlice.whole(&self.h_buf), BufferSlice.whole(&self.proj_buf), BufferSlice.whole(&lw.post_attention_layernorm), BufferSlice.whole(&lw.pre_feedforward_layernorm), BufferSlice.whole(&self.x_rot_buf), total_m, d, mc.post_norm_eps, mc.rms_norm_eps, HINT8_SEED);
                }
                enc.memoryBarrier();
            } else {
                try self.muse_k.encodePostNormAddResidual(&enc, BufferSlice.whole(&self.h_buf), BufferSlice.whole(&self.proj_buf), BufferSlice.whole(&lw.post_attention_layernorm), total_m, d, mc.post_norm_eps);
                enc.memoryBarrier();
                if (use_dualfp16) {
                    try self.int8_k.encodeRmsNormRotateHint8DualFp16(&enc, BufferSlice.whole(&self.h_buf), BufferSlice.whole(&lw.pre_feedforward_layernorm), BufferSlice.whole(&self.x_rot_buf), total_m, d, mc.rms_norm_eps, HINT8_SEED);
                } else if (use_i8) {
                    try self.int8_k.encodeRmsNormFwhtQuantizeI8Pc(&enc, BufferSlice.whole(&self.h_buf), BufferSlice.whole(&lw.pre_feedforward_layernorm), BufferSlice.whole(&self.x_i8_buf), BufferSlice.whole(&self.x_sc_buf), total_m, d, mc.rms_norm_eps, HINT8_SEED);
                } else {
                    try self.int8_k.encodeRmsNormRotateHint8B256(&enc, BufferSlice.whole(&self.h_buf), BufferSlice.whole(&lw.pre_feedforward_layernorm), BufferSlice.whole(&self.x_rot_buf), total_m, d, mc.rms_norm_eps, HINT8_SEED);
                }
                enc.memoryBarrier();
            }

            if (use_dualfp16) {
                try self.int8_k.encodeMatmulI8DualFp16PcStacked4(&enc, BufferSlice.whole(&self.x_rot_buf), lw.mlp_gate_up_bank.weightsSlice(), lw.mlp_gate_up_bank.scalesSlice(), BufferSlice.whole(&self.mlp_gate_buf), BufferSlice.whole(&self.mlp_up_buf), null, null, total_m, d, 2, lw.mlp_gate_up_bank.slice_rows, lw.mlp_gate_up_bank.scale_elem_offsets, false);
                enc.memoryBarrier();
                try self.int8_k.encodeSiluMulRotateHint8DualFp16(&enc, BufferSlice.whole(&self.mlp_gate_buf), BufferSlice.whole(&self.mlp_up_buf), BufferSlice.whole(&self.x_rot_buf), total_m, ff, HINT8_SEED);
                enc.memoryBarrier();
                try self.int8_k.encodeMatmulI8DualFp16Pc(&enc, BufferSlice.whole(&self.x_rot_buf), lw.mlp_down_proj.weightsSlice(), lw.mlp_down_proj.scalesSlice(), null, BufferSlice.whole(&self.proj_buf), total_m, d, ff);
            } else if (use_f16in) {
                try self.encodeVerifyMlp(&enc, lw, total_m);
            } else if (use_nax) {
                if (can_fused_swiglu_f16) {
                    try self.muse_k.encodeMatmulI8W8A8PcSwiglu64x128F16Out(&enc, BufferSlice.whole(&self.x_i8_buf), BufferSlice.whole(&self.x_sc_buf), lw.mlp_gate_up_bank.weightsSlice(), lw.mlp_gate_up_bank.scalesSlice(), BufferSlice.whole(&self.mlp_gate_buf), total_m, ff, d, lw.mlp_gate_up_bank.scale_elem_offsets[0], lw.mlp_gate_up_bank.scale_elem_offsets[1]);
                    enc.memoryBarrier();
                    try self.muse_k.encodeFwhtI8PcF16(&enc, BufferSlice.whole(&self.mlp_gate_buf), BufferSlice.whole(&self.x_i8_buf), BufferSlice.whole(&self.x_sc_buf), total_m, ff, HINT8_SEED);
                } else {
                    try self.encodeLinearW8A8PcStacked4(&enc, BufferSlice.whole(&self.x_i8_buf), BufferSlice.whole(&self.x_sc_buf), lw.mlp_gate_up_bank.weightsSlice(), lw.mlp_gate_up_bank.scalesSlice(), BufferSlice.whole(&self.mlp_gate_buf), BufferSlice.whole(&self.mlp_up_buf), null, null, total_m, d, 2, lw.mlp_gate_up_bank.slice_rows, lw.mlp_gate_up_bank.scale_elem_offsets);
                    enc.memoryBarrier();
                    if (can_single_silu) {
                        try self.muse_k.encodeSiluMulFwhtI8Pc(&enc, BufferSlice.whole(&self.mlp_gate_buf), BufferSlice.whole(&self.mlp_up_buf), BufferSlice.whole(&self.x_i8_buf), BufferSlice.whole(&self.x_sc_buf), total_m, ff, HINT8_SEED);
                    } else {
                        try self.int8_k.encodeSiluMulFwhtI8PcSplit(&enc, BufferSlice.whole(&self.mlp_gate_buf), BufferSlice.whole(&self.mlp_up_buf), BufferSlice.whole(&self.mlp_gate_buf), BufferSlice.whole(&self.part_amax_buf), BufferSlice.whole(&self.x_i8_buf), BufferSlice.whole(&self.x_sc_buf), total_m, ff, HINT8_SEED);
                    }
                }
                enc.memoryBarrier();
                try self.encodeLinearW8A8Pc(&enc, BufferSlice.whole(&self.x_i8_buf), BufferSlice.whole(&self.x_sc_buf), lw.mlp_down_proj.weightsSlice(), lw.mlp_down_proj.scalesSlice(), BufferSlice.whole(&self.proj_buf), total_m, d, ff);
            } else {
                try self.int8_k.encodeGemvHint8PcPreRotatedSwiGlu(&enc, BufferSlice.whole(&self.x_rot_buf), lw.mlp_gate_up_bank.sliceWeightSlice(0), lw.mlp_gate_up_bank.sliceScaleSlice(0), lw.mlp_gate_up_bank.sliceWeightSlice(1), lw.mlp_gate_up_bank.sliceScaleSlice(1), BufferSlice.whole(&self.mlp_gate_buf), total_m, ff, d);
                enc.memoryBarrier();
                try self.int8_k.encodeRotateHint8B256(&enc, BufferSlice.whole(&self.mlp_gate_buf), BufferSlice.whole(&self.x_rot_buf), total_m, ff, HINT8_SEED);
                enc.memoryBarrier();
                try self.int8_k.encodeGemvHint8PcPreRotated(&enc, BufferSlice.whole(&self.x_rot_buf), lw.mlp_down_proj.weightsSlice(), lw.mlp_down_proj.scalesSlice(), null, BufferSlice.whole(&self.proj_buf), total_m, d, ff);
            }
            enc.memoryBarrier();

            // 2g. Post-FFN RMSNorm + Residual Add (fused with next layer's Pre-Attn OR Final Norm when all rows need logits!)
            const can_fuse_final_ppn = if (logits_use_dualfp16)
                self.muse_k.canFusePostPreNormDualFp16(d)
            else
                self.muse_k.canFusePostPreNorm(d, logits_use_i8);
            if (li + 1 < mc.num_hidden_layers and can_fuse_ppn) {
                const next_lw = &self.weights.layers[li + 1];
                if (use_dualfp16) {
                    try self.muse_k.encodePostNormResPreNormDualFp16(&enc, BufferSlice.whole(&self.h_buf), BufferSlice.whole(&self.proj_buf), BufferSlice.whole(&lw.post_feedforward_layernorm), BufferSlice.whole(&next_lw.input_layernorm), BufferSlice.whole(&self.x_rot_buf), total_m, d, mc.post_norm_eps, mc.rms_norm_eps, HINT8_SEED);
                } else if (use_i8) {
                    try self.muse_k.encodePostNormResPreNormI8Pc(&enc, BufferSlice.whole(&self.h_buf), BufferSlice.whole(&self.proj_buf), BufferSlice.whole(&lw.post_feedforward_layernorm), BufferSlice.whole(&next_lw.input_layernorm), BufferSlice.whole(&self.x_i8_buf), BufferSlice.whole(&self.x_sc_buf), total_m, d, mc.post_norm_eps, mc.rms_norm_eps, HINT8_SEED);
                } else {
                    try self.muse_k.encodePostNormResPreNormRotF32(&enc, BufferSlice.whole(&self.h_buf), BufferSlice.whole(&self.proj_buf), BufferSlice.whole(&lw.post_feedforward_layernorm), BufferSlice.whole(&next_lw.input_layernorm), BufferSlice.whole(&self.x_rot_buf), total_m, d, mc.post_norm_eps, mc.rms_norm_eps, HINT8_SEED);
                }
            } else if (li + 1 == mc.num_hidden_layers and logit_mode == .all_rows and compute_logits_rows == total_m and can_fuse_final_ppn) {
                if (logits_use_dualfp16) {
                    try self.muse_k.encodePostNormResPreNormDualFp16(&enc, BufferSlice.whole(&self.h_buf), BufferSlice.whole(&self.proj_buf), BufferSlice.whole(&lw.post_feedforward_layernorm), BufferSlice.whole(&self.weights.final_norm), BufferSlice.whole(&self.x_rot_buf), total_m, d, mc.post_norm_eps, mc.rms_norm_eps, HINT8_SEED);
                } else if (logits_use_i8) {
                    try self.muse_k.encodePostNormResPreNormI8Pc(&enc, BufferSlice.whole(&self.h_buf), BufferSlice.whole(&self.proj_buf), BufferSlice.whole(&lw.post_feedforward_layernorm), BufferSlice.whole(&self.weights.final_norm), BufferSlice.whole(&self.x_i8_buf), BufferSlice.whole(&self.x_sc_buf), total_m, d, mc.post_norm_eps, mc.rms_norm_eps, HINT8_SEED);
                } else {
                    try self.muse_k.encodePostNormResPreNormRotF32(&enc, BufferSlice.whole(&self.h_buf), BufferSlice.whole(&self.proj_buf), BufferSlice.whole(&lw.post_feedforward_layernorm), BufferSlice.whole(&self.weights.final_norm), BufferSlice.whole(&self.x_rot_buf), total_m, d, mc.post_norm_eps, mc.rms_norm_eps, HINT8_SEED);
                }
                did_fused_final_norm = true;
            } else {
                try self.muse_k.encodePostNormAddResidual(&enc, BufferSlice.whole(&self.h_buf), BufferSlice.whole(&self.proj_buf), BufferSlice.whole(&lw.post_feedforward_layernorm), total_m, d, mc.post_norm_eps);
            }
            enc.memoryBarrier();

            // 2h. Optional DFlash-2 tap capture across all packed rows
            if (capture_taps and self.num_tap_layers > 0) {
                for (0..self.num_tap_layers) |ti| {
                    if (self.tap_layer_ids[ti] == li) {
                        try self.muse_k.encodeCopyTapHidden(
                            &enc,
                            BufferSlice.whole(&self.h_buf),
                            BufferSlice.whole(&self.tap_hidden_buf.?),
                            total_m,
                            d,
                            self.num_tap_layers,
                            ti,
                        );
                        break;
                    }
                }
            }
        }

        // 3. Final Norm -> `lm_head` -> argmax or softcap
        if (compute_logits_rows > 0) {
            if (!did_fused_final_norm) {
                var h_logits_slice = BufferSlice.whole(&self.h_buf);
                if (logit_mode == .selected_last_per_slot) {
                    try self.muse_k.encodeGatherRowsF32(
                        &enc,
                        BufferSlice.whole(&self.h_buf),
                        BufferSlice.whole(&self.gather_row_buf),
                        BufferSlice.whole(&self.proj_buf),
                        compute_logits_rows,
                        d,
                    );
                    enc.memoryBarrier();
                    h_logits_slice = BufferSlice.whole(&self.proj_buf);
                }
                if (logits_use_dualfp16) {
                    try self.int8_k.encodeRmsNormRotateHint8DualFp16(&enc, h_logits_slice, BufferSlice.whole(&self.weights.final_norm), BufferSlice.whole(&self.x_rot_buf), compute_logits_rows, d, mc.rms_norm_eps, HINT8_SEED);
                } else if (logits_use_i8) {
                    try self.int8_k.encodeRmsNormFwhtQuantizeI8Pc(&enc, h_logits_slice, BufferSlice.whole(&self.weights.final_norm), BufferSlice.whole(&self.x_i8_buf), BufferSlice.whole(&self.x_sc_buf), compute_logits_rows, d, mc.rms_norm_eps, HINT8_SEED);
                } else {
                    try self.int8_k.encodeRmsNormRotateHint8B256(&enc, h_logits_slice, BufferSlice.whole(&self.weights.final_norm), BufferSlice.whole(&self.x_rot_buf), compute_logits_rows, d, mc.rms_norm_eps, HINT8_SEED);
                }
                enc.memoryBarrier();
            }
            const use_fused_lm_argmax = (post_op == .argmax and
                (logits_use_dualfp16 or logits_use_nax) and
                compute_logits_rows <= max_fused_lm_rows and
                mc.output_multiplier > 0.0 and
                self.muse_k.hasLmHeadArgmaxSplitK() and
                (d % 64) == 0);
            const use_fused_lm_topk_stats = (want_fused_lm_topk_stats and (logits_use_dualfp16 or logits_use_nax));
            if (use_fused_lm_argmax) {
                if (logits_use_dualfp16) {
                    try self.muse_k.encodeLmHeadArgmaxDualFp16(
                        &enc,
                        BufferSlice.whole(&self.x_rot_buf),
                        self.weights.lm_head.weightsSlice(),
                        self.weights.lm_head.scalesSlice(),
                        BufferSlice.whole(&self.argmax_part_v_buf),
                        BufferSlice.whole(&self.argmax_part_i_buf),
                        BufferSlice.whole(&self.argmax_out_buf),
                        compute_logits_rows,
                        mc.vocab_size,
                        d,
                    );
                } else {
                    try self.muse_k.encodeLmHeadArgmaxSplitK(
                        &enc,
                        BufferSlice.whole(&self.x_i8_buf),
                        BufferSlice.whole(&self.x_sc_buf),
                        self.weights.lm_head.weightsSlice(),
                        self.weights.lm_head.scalesSlice(),
                        BufferSlice.whole(&self.argmax_part_v_buf),
                        BufferSlice.whole(&self.argmax_part_i_buf),
                        BufferSlice.whole(&self.argmax_out_buf),
                        compute_logits_rows,
                        mc.vocab_size,
                        d,
                    );
                }
            } else if (use_fused_lm_topk_stats) {
                const tb = &self.verify_topk_bufs.?;
                const tks = post_op.topk_stats;
                self.last_topk_stats_raw_unscaled = false;
                if (logits_use_dualfp16) {
                    try self.muse_k.encodeLmHeadTopKStatsDualFp16(
                        &enc,
                        BufferSlice.whole(&self.x_rot_buf),
                        self.weights.lm_head.weightsSlice(),
                        self.weights.lm_head.scalesSlice(),
                        BufferSlice.whole(&self.logits_buf),
                        BufferSlice.whole(&self.argmax_part_v_buf),
                        BufferSlice.whole(&self.argmax_part_i_buf),
                        BufferSlice.whole(&tb.out_ids),
                        BufferSlice.whole(&tb.out_vals),
                        BufferSlice.whole(&tb.out_flags),
                        BufferSlice.whole(&tb.out_sum_exp),
                        compute_logits_rows,
                        mc.vocab_size,
                        d,
                        tks.top_k,
                        tks.inv_temp,
                        mc.output_multiplier,
                        mc.final_logit_softcapping,
                    );
                } else {
                    try self.muse_k.encodeLmHeadTopKStatsW8A8(
                        &enc,
                        BufferSlice.whole(&self.x_i8_buf),
                        BufferSlice.whole(&self.x_sc_buf),
                        self.weights.lm_head.weightsSlice(),
                        self.weights.lm_head.scalesSlice(),
                        BufferSlice.whole(&self.logits_buf),
                        BufferSlice.whole(&self.argmax_part_v_buf),
                        BufferSlice.whole(&self.argmax_part_i_buf),
                        BufferSlice.whole(&tb.out_ids),
                        BufferSlice.whole(&tb.out_vals),
                        BufferSlice.whole(&tb.out_flags),
                        BufferSlice.whole(&tb.out_sum_exp),
                        compute_logits_rows,
                        mc.vocab_size,
                        d,
                        tks.top_k,
                        tks.inv_temp,
                        mc.output_multiplier,
                        mc.final_logit_softcapping,
                    );
                }
            } else {
                if (logits_use_dualfp16) {
                    try self.int8_k.encodeMatmulI8DualFp16Pc(&enc, BufferSlice.whole(&self.x_rot_buf), self.weights.lm_head.weightsSlice(), self.weights.lm_head.scalesSlice(), null, BufferSlice.whole(&self.logits_buf), compute_logits_rows, mc.vocab_size, d);
                } else if (use_f16in) {
                    try self.encodeVerifyLinear(&enc, &self.weights.lm_head, &self.logits_buf, compute_logits_rows);
                } else if (logits_use_nax) {
                    try self.encodeLinearW8A8Pc(&enc, BufferSlice.whole(&self.x_i8_buf), BufferSlice.whole(&self.x_sc_buf), self.weights.lm_head.weightsSlice(), self.weights.lm_head.scalesSlice(), BufferSlice.whole(&self.logits_buf), compute_logits_rows, mc.vocab_size, d);
                } else {
                    try self.int8_k.encodeGemvHint8PcPreRotated(&enc, BufferSlice.whole(&self.x_rot_buf), self.weights.lm_head.weightsSlice(), self.weights.lm_head.scalesSlice(), null, BufferSlice.whole(&self.logits_buf), compute_logits_rows, mc.vocab_size, d);
                }
                enc.memoryBarrier();
                switch (post_op) {
                    .argmax, .argmax_keep_logits => {
                        if (mc.output_multiplier <= 0.0) {
                            try self.muse_k.encodeLogitScaleSoftcap(
                                &enc,
                                BufferSlice.whole(&self.logits_buf),
                                compute_logits_rows * mc.vocab_size,
                                mc.output_multiplier,
                                mc.final_logit_softcapping,
                            );
                            enc.memoryBarrier();
                        }
                        try self.muse_k.encodeArgmaxRowsSplitVF32(
                            &enc,
                            BufferSlice.whole(&self.logits_buf),
                            BufferSlice.whole(&self.argmax_part_v_buf),
                            BufferSlice.whole(&self.argmax_part_i_buf),
                            BufferSlice.whole(&self.argmax_out_buf),
                            compute_logits_rows,
                            mc.vocab_size,
                            ARGMAX_SPLITV_SPLITS,
                        );
                    },
                    .argmax_pen => |ap| {
                        try self.muse_k.encodeLogitScaleSoftcap(
                            &enc,
                            BufferSlice.whole(&self.logits_buf),
                            compute_logits_rows * mc.vocab_size,
                            mc.output_multiplier,
                            mc.final_logit_softcapping,
                        );
                        if (ap.apply_penalties) {
                            enc.memoryBarrier();
                            const tb = &self.verify_topk_bufs.?;
                            try self.muse_k.encodeApplyPenaltiesVerifyF32(
                                &enc,
                                BufferSlice.whole(&self.logits_buf),
                                BufferSlice.whole(&tb.pen_base),
                                BufferSlice.whole(&tb.pen_draft),
                                compute_logits_rows,
                                mc.vocab_size,
                                ap.num_base_pen,
                                ap.num_draft_pen,
                                ap.rep_penalty,
                                ap.pres_penalty,
                                ap.freq_penalty,
                            );
                        }
                        enc.memoryBarrier();
                        try self.muse_k.encodeArgmaxRowsSplitVF32(
                            &enc,
                            BufferSlice.whole(&self.logits_buf),
                            BufferSlice.whole(&self.argmax_part_v_buf),
                            BufferSlice.whole(&self.argmax_part_i_buf),
                            BufferSlice.whole(&self.argmax_out_buf),
                            compute_logits_rows,
                            mc.vocab_size,
                            ARGMAX_SPLITV_SPLITS,
                        );
                    },
                    .topk => |tk| {
                        const tb = &self.verify_topk_bufs.?;
                        // When no penalties are applied and `output_multiplier > 0`, `softcap * tanh(scale * z / softcap)`
                        // is strictly monotonic, so Top-K indices are identical on raw logits; skip the full-vocab
                        // GPU scale+softcap pass (`M * 202K` floats) and post-process only the `M * K` Top-K values on CPU!
                        if (tk.apply_penalties or mc.output_multiplier <= 0.0) {
                            try self.muse_k.encodeLogitScaleSoftcap(
                                &enc,
                                BufferSlice.whole(&self.logits_buf),
                                compute_logits_rows * mc.vocab_size,
                                mc.output_multiplier,
                                mc.final_logit_softcapping,
                            );
                            if (tk.apply_penalties) {
                                enc.memoryBarrier();
                                try self.muse_k.encodeApplyPenaltiesVerifyF32(
                                    &enc,
                                    BufferSlice.whole(&self.logits_buf),
                                    BufferSlice.whole(&tb.pen_base),
                                    BufferSlice.whole(&tb.pen_draft),
                                    compute_logits_rows,
                                    mc.vocab_size,
                                    tk.num_base_pen,
                                    tk.num_draft_pen,
                                    tk.rep_penalty,
                                    tk.pres_penalty,
                                    tk.freq_penalty,
                                );
                            }
                            enc.memoryBarrier();
                        }
                        try self.muse_k.encodeTopkSplitVF32(
                            &enc,
                            BufferSlice.whole(&self.logits_buf),
                            BufferSlice.whole(&tb.part_ids),
                            BufferSlice.whole(&tb.part_vals),
                            BufferSlice.whole(&tb.part_flags),
                            BufferSlice.whole(&tb.out_ids),
                            BufferSlice.whole(&tb.out_vals),
                            BufferSlice.whole(&tb.out_flags),
                            compute_logits_rows,
                            mc.vocab_size,
                            tk.top_k,
                        );
                    },
                    .topk_stats => |tks| {
                        const tb = &self.verify_topk_bufs.?;
                        const fuse_post = (!tks.apply_penalties and mc.output_multiplier > 0.0);
                        self.last_topk_stats_raw_unscaled = fuse_post;
                        if (!fuse_post) {
                            try self.muse_k.encodeLogitScaleSoftcap(
                                &enc,
                                BufferSlice.whole(&self.logits_buf),
                                compute_logits_rows * mc.vocab_size,
                                mc.output_multiplier,
                                mc.final_logit_softcapping,
                            );
                            if (tks.apply_penalties) {
                                enc.memoryBarrier();
                                try self.muse_k.encodeApplyPenaltiesVerifyF32(
                                    &enc,
                                    BufferSlice.whole(&self.logits_buf),
                                    BufferSlice.whole(&tb.pen_base),
                                    BufferSlice.whole(&tb.pen_draft),
                                    compute_logits_rows,
                                    mc.vocab_size,
                                    tks.num_base_pen,
                                    tks.num_draft_pen,
                                    tks.rep_penalty,
                                    tks.pres_penalty,
                                    tks.freq_penalty,
                                );
                            }
                            enc.memoryBarrier();
                        }
                        try self.muse_k.encodeTopkSplitVStatsF32WithPost(
                            &enc,
                            BufferSlice.whole(&self.logits_buf),
                            BufferSlice.whole(&tb.part_ids),
                            BufferSlice.whole(&tb.part_vals),
                            BufferSlice.whole(&tb.part_flags),
                            BufferSlice.whole(&tb.part_max),
                            BufferSlice.whole(&tb.part_sum_exp),
                            BufferSlice.whole(&tb.out_ids),
                            BufferSlice.whole(&tb.out_vals),
                            BufferSlice.whole(&tb.out_flags),
                            BufferSlice.whole(&tb.out_sum_exp),
                            compute_logits_rows,
                            mc.vocab_size,
                            tks.top_k,
                            tks.inv_temp,
                            if (fuse_post) mc.output_multiplier else 1.0,
                            if (fuse_post) mc.final_logit_softcapping else 0.0,
                        );
                    },
                    .logits => {
                        try self.muse_k.encodeLogitScaleSoftcap(
                            &enc,
                            BufferSlice.whole(&self.logits_buf),
                            compute_logits_rows * mc.vocab_size,
                            mc.output_multiplier,
                            mc.final_logit_softcapping,
                        );
                    },
                }
            }
        }

        enc.end();
        _ = try cb.commitAndWait(null, "muse_batch");

        for (slot_indices, 0..) |si, bi| {
            self.batch_slots[si].?.pos = slot_pos[bi] + lens[bi];
        }
        self.tap_last_rows = if (capture_taps and self.num_tap_layers > 0) total_m else 0;
        return compute_logits_rows;
    }

    // ------------------------------------------------------------------------
    // Public Single-Stream & Continuous-Batching Entry Points
    // ------------------------------------------------------------------------

    pub fn prefillChunk(self: *MuseMetalSession, tokens: []const u32, compute_logits: bool) !?[]const f32 {
        try self.runChunkForKv(self.kv, &self.pos, tokens, if (compute_logits) 1 else 0, .logits, self.num_tap_layers > 0, null, null, 0);
        if (!compute_logits) return null;
        return (try self.logits_buf.asSliceConst(f32))[0..self.weights.config.vocab_size];
    }

    /// Submits a non-final, non-tapped prefill chunk asynchronously (2-deep double-buffered CB
    /// pipeline) so CPU encoding overlaps GPU execution with zero inter-chunk sync bubbles.
    pub fn prefillChunkAsync(self: *MuseMetalSession, tokens: []const u32) !void {
        const can_async = (self.num_tap_layers == 0);
        try self.runChunkForKvImpl(self.kv, &self.pos, tokens, 0, .logits, false, null, null, 0, can_async);
    }

    /// Fast greedy prefill chunk returning GPU argmax token ID directly (uses fused `lm_head_argmax`
    /// without writing 808 KB FP32 logits or scanning on CPU).
    pub fn prefillChunkGreedy(self: *MuseMetalSession, tokens: []const u32) !u32 {
        try self.runChunkForKv(self.kv, &self.pos, tokens, 1, .argmax, self.num_tap_layers > 0, null, null, 0);
        return (try self.argmax_out_buf.asSliceConst(u32))[0];
    }

    /// Prefills `tokens` and computes fused GPU argmax for the final `verify_rows` positions in ONE pass
    /// (for lossless greedy Speculative Channel-Header Prefill).
    pub fn prefillChunkVerifyGreedy(
        self: *MuseMetalSession,
        tokens: []const u32,
        verify_rows: usize,
    ) ![]const u32 {
        if (verify_rows == 0 or verify_rows > tokens.len or verify_rows > self.max_batch_verify_rows) {
            return error.InvalidConfig;
        }
        try self.runChunkForKv(self.kv, &self.pos, tokens, verify_rows, .argmax, self.num_tap_layers > 0, null, null, 0);
        return (try self.argmax_out_buf.asSliceConst(u32))[0..verify_rows];
    }

    /// Prefills `tokens` and computes GPU Split-V Top-K + full-vocab `sum_exp` for the final
    /// `verify_rows` positions in ONE pass (for lossless stochastic Speculative Channel-Header Prefill).
    pub fn prefillChunkVerifyTopKWithSumExp(
        self: *MuseMetalSession,
        tokens: []const u32,
        verify_rows: usize,
        top_k: usize,
        temperature: f32,
    ) !VerifyTopKStatsResult {
        if (verify_rows == 0 or verify_rows > tokens.len or verify_rows > self.max_batch_verify_rows) {
            return error.InvalidConfig;
        }
        if (top_k == 0 or top_k > metal_kernels.TOPK_SPLITV_MAX_K) return error.InvalidConfig;
        if (!std.math.isFinite(temperature) or temperature <= 0.0) return error.InvalidConfig;
        try self.ensureVerifyTopKBuffers();
        const tb = &self.verify_topk_bufs.?;
        try self.runChunkForKv(
            self.kv,
            &self.pos,
            tokens,
            verify_rows,
            .{ .topk_stats = .{
                .top_k = top_k,
                .inv_temp = 1.0 / temperature,
                .apply_penalties = false,
                .num_base_pen = 0,
                .num_draft_pen = 0,
                .rep_penalty = 1.0,
                .pres_penalty = 0.0,
                .freq_penalty = 0.0,
            } },
            self.num_tap_layers > 0,
            null,
            null,
            0,
        );
        return .{
            .ids = (try tb.out_ids.asSliceConst(u32))[0 .. verify_rows * top_k],
            .vals = (try tb.out_vals.asSliceConst(f32))[0 .. verify_rows * top_k],
            .flags = (try tb.out_flags.asSliceConst(u32))[0..verify_rows],
            .sum_exp = (try tb.out_sum_exp.asSliceConst(f32))[0..verify_rows],
            .logits = (try self.logits_buf.asSliceConst(f32))[0 .. verify_rows * self.weights.config.vocab_size],
            .top_k = top_k,
            .raw_logits_unscaled = self.last_topk_stats_raw_unscaled,
        };
    }

    pub fn prefillSlotChunk(self: *MuseMetalSession, slot_idx: usize, tokens: []const u32, compute_logits: bool) !?[]const f32 {
        const sl = try self.ensureBatchSlot(slot_idx);
        if (!sl.active) return error.InvalidConfig;
        try self.runChunkForKv(sl.kv, &sl.pos, tokens, if (compute_logits) 1 else 0, .logits, self.num_tap_layers > 0, null, null, 0);
        if (!compute_logits) return null;
        return (try self.logits_buf.asSliceConst(f32))[0..self.weights.config.vocab_size];
    }

    /// Packed multi-slot prefill (`B in 1..MAX_BATCH_SLOTS`, `sum(lens) <= max_batch`):
    /// Concatenates `B` prompt chunks into ONE forward pass, capturing taps when enabled, and
    /// returns `[n_logits * vocab_size]` FP32 logits in order of slots with `compute_logits[bi] == true`.
    pub fn prefillBatchSlots(
        self: *MuseMetalSession,
        slot_indices: []const usize,
        tokens_flat: []const u32,
        lens: []const usize,
        compute_logits: []const bool,
    ) ![]const f32 {
        const n_logits = try self.runBatchInternal(
            slot_indices,
            tokens_flat,
            lens,
            .selected_last_per_slot,
            compute_logits,
            .logits,
            self.num_tap_layers > 0,
        );
        if (n_logits == 0) return &.{};
        return (try self.logits_buf.asSliceConst(f32))[0 .. n_logits * self.weights.config.vocab_size];
    }

    /// Packed multi-slot greedy prefill (`B in 1..MAX_BATCH_SLOTS`, `sum(lens) <= max_batch`):
    /// Uses fused zero-DRAM-logits `lm_head_argmax` for completing slots, returning `[n_logits]`
    /// GPU argmax token IDs in order of slots with `compute_logits[bi] == true`.
    pub fn prefillBatchSlotsGreedy(
        self: *MuseMetalSession,
        slot_indices: []const usize,
        tokens_flat: []const u32,
        lens: []const usize,
        compute_logits: []const bool,
    ) ![]const u32 {
        const n_logits = try self.runBatchInternal(
            slot_indices,
            tokens_flat,
            lens,
            .selected_last_per_slot,
            compute_logits,
            .argmax,
            self.num_tap_layers > 0,
        );
        if (n_logits == 0) return &.{};
        return (try self.argmax_out_buf.asSliceConst(u32))[0..n_logits];
    }

    /// True continuous batched decode (`B in 1..MAX_BATCH_SLOTS`, 1 token/slot):
    /// Reads ALL 30B weights ONCE across all `B` streams and returns `[B * vocab_size]` FP32 logits.
    pub fn decodeBatchStep(
        self: *MuseMetalSession,
        slot_indices: []const usize,
        tokens: []const u32,
    ) ![]const f32 {
        if (slot_indices.len > MuseMetalSession.MAX_BATCH_SLOTS or tokens.len != slot_indices.len) return error.InvalidConfig;
        var ones: [MuseMetalSession.MAX_BATCH_SLOTS]usize = @splat(1);
        const n_logits = try self.runBatchInternal(
            slot_indices,
            tokens,
            ones[0..slot_indices.len],
            .all_rows,
            null,
            .logits,
            self.num_tap_layers > 0,
        );
        return (try self.logits_buf.asSliceConst(f32))[0 .. n_logits * self.weights.config.vocab_size];
    }

    /// Fast greedy continuous batched decode (`B in 1..MAX_BATCH_SLOTS`, 1 token/slot):
    /// Computes per-slot argmax directly on GPU (`B * 4 B` readback).
    pub fn decodeBatchStepGreedy(
        self: *MuseMetalSession,
        slot_indices: []const usize,
        tokens: []const u32,
    ) ![]const u32 {
        if (slot_indices.len > MuseMetalSession.MAX_BATCH_SLOTS or tokens.len != slot_indices.len) return error.InvalidConfig;
        var ones: [MuseMetalSession.MAX_BATCH_SLOTS]usize = @splat(1);
        const n_rows = try self.runBatchInternal(
            slot_indices,
            tokens,
            ones[0..slot_indices.len],
            .all_rows,
            null,
            .argmax,
            self.num_tap_layers > 0,
        );
        return (try self.argmax_out_buf.asSliceConst(u32))[0..n_rows];
    }

    /// Packed multi-slot speculative verification (`sum(lens) <= max_batch_verify_rows >= 64`):
    /// Returns `[sum(lens) * vocab_size]` FP32 logits in packed row order and captures DFlash-2 taps.
    pub fn verifyBatchSlots(
        self: *MuseMetalSession,
        slot_indices: []const usize,
        tokens_flat: []const u32,
        lens: []const usize,
    ) ![]const f32 {
        const n_rows = try self.runBatchInternal(
            slot_indices,
            tokens_flat,
            lens,
            .all_rows,
            null,
            .logits,
            self.num_tap_layers > 0,
        );
        return (try self.logits_buf.asSliceConst(f32))[0 .. n_rows * self.weights.config.vocab_size];
    }

    /// Packed multi-slot greedy speculative verification (`sum(lens) <= max_batch_verify_rows >= 64`):
    /// Packs `B` streams (e.g. `4 x 16 = 64` tokens) into ONE `BM=64` W8A8 NAX sweep and returns
    /// `[sum(lens)]` GPU argmax token IDs in packed row order (plus DFlash-2 taps when enabled).
    pub fn verifyBatchSlotsGreedy(
        self: *MuseMetalSession,
        slot_indices: []const usize,
        tokens_flat: []const u32,
        lens: []const usize,
    ) ![]const u32 {
        const n_rows = try self.runBatchInternal(
            slot_indices,
            tokens_flat,
            lens,
            .all_rows,
            null,
            .argmax,
            self.num_tap_layers > 0,
        );
        return (try self.argmax_out_buf.asSliceConst(u32))[0..n_rows];
    }

    /// Packed multi-slot GPU Split-V Top-K speculative verification (`top_k in 1..64`, zero penalties):
    /// eliminates up to `51.7 MB` of CPU FP32 logit scanning per batched stochastic step!
    pub fn verifyBatchSlotsTopK(
        self: *MuseMetalSession,
        slot_indices: []const usize,
        tokens_flat: []const u32,
        lens: []const usize,
        top_k: usize,
    ) !VerifyTopKResult {
        if (top_k == 0 or top_k > metal_kernels.TOPK_SPLITV_MAX_K) return error.InvalidConfig;
        try self.ensureVerifyTopKBuffers();
        const tb = &self.verify_topk_bufs.?;
        const n_rows = try self.runBatchInternal(
            slot_indices,
            tokens_flat,
            lens,
            .all_rows,
            null,
            .{ .topk = .{
                .top_k = top_k,
                .apply_penalties = false,
                .num_base_pen = 0,
                .num_draft_pen = 0,
                .rep_penalty = 1.0,
                .pres_penalty = 0.0,
                .freq_penalty = 0.0,
            } },
            self.num_tap_layers > 0,
        );
        const mc = &self.weights.config;
        const out_vals_mut = (try tb.out_vals.asSliceMut(f32))[0 .. n_rows * top_k];
        const out_flags = (try tb.out_flags.asSliceConst(u32))[0..n_rows];
        const logits_mut = (try self.logits_buf.asSliceMut(f32))[0 .. n_rows * mc.vocab_size];
        if (mc.output_multiplier > 0.0) {
            for (0..n_rows) |r| {
                const fl = out_flags[r];
                if ((fl & 1) != 0) continue;
                if ((fl & 2) != 0) {
                    const row = logits_mut[r * mc.vocab_size .. (r + 1) * mc.vocab_size];
                    for (row) |*lv| lv.* = applyMuseLogitPostF32(lv.*, mc.output_multiplier, mc.final_logit_softcapping);
                } else {
                    const vrow = out_vals_mut[r * top_k .. (r + 1) * top_k];
                    for (vrow) |*lv| lv.* = applyMuseLogitPostF32(lv.*, mc.output_multiplier, mc.final_logit_softcapping);
                }
            }
        }
        return .{
            .ids = (try tb.out_ids.asSliceConst(u32))[0 .. n_rows * top_k],
            .vals = out_vals_mut,
            .flags = out_flags,
            .logits = logits_mut,
            .top_k = top_k,
        };
    }

    /// Packed multi-slot GPU Split-V Top-K + full-vocab `sum_exp` speculative verification (`top_k in 1..64`):
    /// eliminates full-vocab CPU logit scans for batched `top_p < 1.0` / `min_p > 0.0` (e.g. `T=1.0, top_p=0.95`).
    pub fn verifyBatchSlotsTopKWithSumExp(
        self: *MuseMetalSession,
        slot_indices: []const usize,
        tokens_flat: []const u32,
        lens: []const usize,
        top_k: usize,
        temperature: f32,
    ) !VerifyTopKStatsResult {
        if (top_k == 0 or top_k > metal_kernels.TOPK_SPLITV_MAX_K) return error.InvalidConfig;
        if (!std.math.isFinite(temperature) or temperature <= 0.0) return error.InvalidConfig;
        try self.ensureVerifyTopKBuffers();
        const tb = &self.verify_topk_bufs.?;
        const n_rows = try self.runBatchInternal(
            slot_indices,
            tokens_flat,
            lens,
            .all_rows,
            null,
            .{ .topk_stats = .{
                .top_k = top_k,
                .inv_temp = 1.0 / temperature,
                .apply_penalties = false,
                .num_base_pen = 0,
                .num_draft_pen = 0,
                .rep_penalty = 1.0,
                .pres_penalty = 0.0,
                .freq_penalty = 0.0,
            } },
            self.num_tap_layers > 0,
        );
        return .{
            .ids = (try tb.out_ids.asSliceConst(u32))[0 .. n_rows * top_k],
            .vals = (try tb.out_vals.asSliceConst(f32))[0 .. n_rows * top_k],
            .flags = (try tb.out_flags.asSliceConst(u32))[0..n_rows],
            .sum_exp = (try tb.out_sum_exp.asSliceConst(f32))[0..n_rows],
            .logits = (try self.logits_buf.asSliceConst(f32))[0 .. n_rows * self.weights.config.vocab_size],
            .top_k = top_k,
            .raw_logits_unscaled = self.last_topk_stats_raw_unscaled,
        };
    }

    pub fn prefill(self: *MuseMetalSession, tokens: []const u32) ![]const f32 {
        if (tokens.len == 0) return error.EmptyPrompt;
        try self.ensureGlobalKvCapacity(self.pos + tokens.len);
        errdefer self.waitInFlightPrefill() catch {};
        var off: usize = 0;
        var last_logits: []const f32 = &.{};
        while (off < tokens.len) {
            const take = @min(tokens.len - off, self.max_batch);
            const is_last = (off + take == tokens.len);
            if (!is_last and self.num_tap_layers == 0) {
                try self.prefillChunkAsync(tokens[off .. off + take]);
            } else if (try self.prefillChunk(tokens[off .. off + take], is_last)) |l| {
                last_logits = l;
            }
            off += take;
        }
        return last_logits;
    }

    /// Prefills a multimodal prompt where each image's `num_tokens` consecutive `image_token_id`
    /// (`<|patch|>`) placeholders are replaced on GPU with the encoded Vision Tower embeddings.
    pub fn prefillMultimodal(
        self: *MuseMetalSession,
        prompt_tokens: []const u32,
        images: []const MusePreprocessedImage,
        df_opt: ?*qwen38.dflash2.DFlash2MetalSession,
    ) ![]const f32 {
        return self.prefillMultimodalWithEmbeddings(prompt_tokens, images, &.{}, null, df_opt);
    }

    /// Multimodal prefill supporting optional pre-encoded ViT embeddings (`preencoded[i] != null`
    /// skips Metal ViT encoding for image `i`) and optional readback of newly encoded embeddings
    /// into `out_newly_encoded` for caller-managed LRU caching.
    pub fn prefillMultimodalWithEmbeddings(
        self: *MuseMetalSession,
        prompt_tokens: []const u32,
        images: []const MusePreprocessedImage,
        preencoded: []const ?[]const f32,
        out_newly_encoded: ?[]?[]f32,
        df_opt: ?*qwen38.dflash2.DFlash2MetalSession,
    ) ![]const f32 {
        if (prompt_tokens.len == 0) return error.EmptyPrompt;
        if (images.len == 0) {
            return self.prefillWithDFlash2(prompt_tokens, df_opt);
        }
        const mc = &self.weights.config;
        var total_img_tokens: usize = 0;
        for (images) |*img| total_img_tokens += img.num_tokens;

        // Reuse persistent per-session ViT scratch buffers (zero per-image alloc/dealloc churn!).
        var multi_img_embeds: ?Buffer = null;
        defer if (multi_img_embeds) |*b| b.deinit();
        var img_buf_ptr: *const Buffer = undefined;

        if (images.len == 1) {
            const img = &images[0];
            const cached_opt: ?[]const f32 = if (preencoded.len > 0) preencoded[0] else null;
            if (cached_opt) |cached| {
                multi_img_embeds = try self.device.allocShared(cached.len * @sizeOf(f32));
                const dst = try multi_img_embeds.?.asSliceMut(f32);
                @memcpy(dst[0..cached.len], cached);
                img_buf_ptr = &multi_img_embeds.?;
            } else {
                try self.vision_scratch.ensureCapacity(self.device, mc, img.num_patches, img.num_tokens, img.patch_in);
                try vision_mod.encodeImageMetalInto(
                    self.device,
                    self.muse_k,
                    self.int8_k,
                    self.weights,
                    img,
                    &self.vision_scratch,
                    BufferSlice.whole(&self.vision_scratch.out_buf.?),
                );
                img_buf_ptr = &self.vision_scratch.out_buf.?;
                if (out_newly_encoded) |out_arr| {
                    if (out_arr.len > 0) {
                        const n_elems = img.num_tokens * mc.hidden_size;
                        const src = try self.vision_scratch.out_buf.?.asSliceConst(f32);
                        out_arr[0] = try self.allocator.dupe(f32, src[0..n_elems]);
                    }
                }
            }
        } else {
            multi_img_embeds = try self.device.allocShared(total_img_tokens * mc.hidden_size * @sizeOf(f32));
            const dst_all = try multi_img_embeds.?.asSliceMut(f32);
            var img_cursor: usize = 0;
            for (images, 0..) |*img, idx| {
                const n_elems = img.num_tokens * mc.hidden_size;
                const elem_off = img_cursor * mc.hidden_size;
                const cached_opt: ?[]const f32 = if (idx < preencoded.len) preencoded[idx] else null;
                if (cached_opt) |cached| {
                    @memcpy(dst_all[elem_off .. elem_off + cached.len], cached);
                } else {
                    const dst_slice = BufferSlice.at(
                        &multi_img_embeds.?,
                        @as(u64, @intCast(elem_off * @sizeOf(f32))),
                    );
                    try vision_mod.encodeImageMetalInto(
                        self.device,
                        self.muse_k,
                        self.int8_k,
                        self.weights,
                        img,
                        &self.vision_scratch,
                        dst_slice,
                    );
                    if (out_newly_encoded) |out_arr| {
                        if (idx < out_arr.len) {
                            out_arr[idx] = try self.allocator.dupe(f32, dst_all[elem_off .. elem_off + n_elems]);
                        }
                    }
                }
                img_cursor += img.num_tokens;
            }
            img_buf_ptr = &multi_img_embeds.?;
        }

        var slot_scratch = try self.allocator.alloc(u32, self.max_batch);
        defer self.allocator.free(slot_scratch);

        var off: usize = 0;
        var img_tok_consumed: usize = 0;
        var last_logits: []const f32 = &.{};
        while (off < prompt_tokens.len) {
            const take = @min(prompt_tokens.len - off, self.max_batch);
            const chunk = prompt_tokens[off .. off + take];
            const is_last = (off + take == prompt_tokens.len);

            var chunk_slots: usize = 0;
            for (chunk, 0..) |tok, ci| {
                if (tok == mc.image_token_id and img_tok_consumed + chunk_slots < total_img_tokens) {
                    slot_scratch[chunk_slots] = @intCast(ci);
                    chunk_slots += 1;
                }
            }

            const chunk_end = off + take;
            const want_taps = if (df_opt) |df| (chunk_end > (prompt_tokens.len -| df.ring_cap)) else false;

            try self.runChunkForKv(
                self.kv,
                &self.pos,
                chunk,
                if (is_last) 1 else 0,
                .logits,
                want_taps,
                if (chunk_slots > 0) slot_scratch[0..chunk_slots] else null,
                if (chunk_slots > 0) img_buf_ptr else null,
                img_tok_consumed,
            );
            img_tok_consumed += chunk_slots;

            if (df_opt) |df| {
                const keep_from = prompt_tokens.len -| df.ring_cap;
                if (chunk_end > keep_from) {
                    const skip_in_chunk = keep_from -| off;
                    if (skip_in_chunk > 0) df.advanceContextLen(skip_in_chunk);
                    const tail_cnt = chunk_end - @max(off, keep_from);
                    if (self.tappedHiddenTailRange(tail_cnt)) |tap_slice| {
                        try df.ingestTargetContextGpu(tap_slice, tail_cnt, false);
                    }
                } else {
                    df.advanceContextLen(take);
                }
            }

            if (is_last) {
                last_logits = (try self.logits_buf.asSliceConst(f32))[0..mc.vocab_size];
            }
            off += take;
        }
        return last_logits;
    }

    pub fn prefillWithDFlash2(
        self: *MuseMetalSession,
        prompt_tokens: []const u32,
        df_opt: ?*qwen38.dflash2.DFlash2MetalSession,
    ) ![]const f32 {
        if (prompt_tokens.len == 0) return error.EmptyPrompt;
        try self.ensureGlobalKvCapacity(self.pos + prompt_tokens.len);
        errdefer self.waitInFlightPrefill() catch {};
        const mc = &self.weights.config;
        var off: usize = 0;
        var last_logits: []const f32 = &.{};
        while (off < prompt_tokens.len) {
            const take = @min(prompt_tokens.len - off, self.max_batch);
            const chunk_end = off + take;
            const is_last = (chunk_end == prompt_tokens.len);
            const want_taps = if (df_opt) |df| (chunk_end > (prompt_tokens.len -| df.ring_cap)) else false;
            try self.runChunkForKvImpl(
                self.kv,
                &self.pos,
                prompt_tokens[off..chunk_end],
                if (is_last) 1 else 0,
                .logits,
                want_taps,
                null,
                null,
                0,
                !is_last and !want_taps,
            );
            if (is_last) {
                last_logits = (try self.logits_buf.asSliceConst(f32))[0..mc.vocab_size];
            }
            if (df_opt) |df| {
                const keep_from = prompt_tokens.len -| df.ring_cap;
                if (chunk_end > keep_from) {
                    const skip_in_chunk = keep_from -| off;
                    if (skip_in_chunk > 0) df.advanceContextLen(skip_in_chunk);
                    const tail_cnt = chunk_end - @max(off, keep_from);
                    if (self.tappedHiddenTailRange(tail_cnt)) |tap_slice| {
                        try df.ingestTargetContextGpu(tap_slice, tail_cnt, false);
                    }
                } else {
                    df.advanceContextLen(take);
                }
            }
            off += take;
        }
        return last_logits;
    }

    /// Single-token autoregressive decode step returning full FP32 logits.
    pub fn step(self: *MuseMetalSession, tok: u32) ![]const f32 {
        const arr = [1]u32{tok};
        try self.runChunkForKv(self.kv, &self.pos, &arr, 1, .logits, self.num_tap_layers > 0, null, null, 0);
        return (try self.logits_buf.asSliceConst(f32))[0..self.weights.config.vocab_size];
    }

    /// Single-token greedy decode step computing argmax directly on GPU (skips softcap & CPU logit scan).
    pub fn stepGreedy(self: *MuseMetalSession, tok: u32) !u32 {
        const arr = [1]u32{tok};
        try self.runChunkForKv(self.kv, &self.pos, &arr, 1, .argmax, self.num_tap_layers > 0, null, null, 0);
        return (try self.argmax_out_buf.asSliceConst(u32))[0];
    }

    /// Single-token greedy decode step applying exact HF/OpenAI penalties + GPU Split-V argmax.
    pub fn stepGreedyWithPenalties(self: *MuseMetalSession, tok: u32, penalty_opt: ?VerifyPenaltySpec) !u32 {
        try self.ensureVerifyTopKBuffers();
        const tb = &self.verify_topk_bufs.?;
        const ps = try stageVerifyPenalties(tb, penalty_opt);
        const arr = [1]u32{tok};
        try self.runChunkForKv(self.kv, &self.pos, &arr, 1, .{ .argmax_pen = .{
            .apply_penalties = ps.apply_penalties,
            .num_base_pen = ps.num_base_pen,
            .num_draft_pen = ps.num_draft_pen,
            .rep_penalty = ps.rep_penalty,
            .pres_penalty = ps.pres_penalty,
            .freq_penalty = ps.freq_penalty,
        } }, self.num_tap_layers > 0, null, null, 0);
        return (try self.argmax_out_buf.asSliceConst(u32))[0];
    }

    /// Single-token M=1 decode step computing GPU Split-V Top-K + full-vocab `sum_exp` (+ optional penalties).
    pub fn stepTopKWithSumExp(
        self: *MuseMetalSession,
        tok: u32,
        top_k: usize,
        temperature: f32,
        penalty_opt: ?VerifyPenaltySpec,
    ) !VerifyTopKStatsResult {
        if (top_k == 0 or top_k > metal_kernels.TOPK_SPLITV_MAX_K) return error.InvalidConfig;
        if (!std.math.isFinite(temperature) or temperature <= 0.0) return error.InvalidConfig;
        try self.ensureVerifyTopKBuffers();
        const tb = &self.verify_topk_bufs.?;
        const ps = try stageVerifyPenalties(tb, penalty_opt);
        const arr = [1]u32{tok};
        try self.runChunkForKv(self.kv, &self.pos, &arr, 1, .{ .topk_stats = .{
            .top_k = top_k,
            .inv_temp = 1.0 / temperature,
            .apply_penalties = ps.apply_penalties,
            .num_base_pen = ps.num_base_pen,
            .num_draft_pen = ps.num_draft_pen,
            .rep_penalty = ps.rep_penalty,
            .pres_penalty = ps.pres_penalty,
            .freq_penalty = ps.freq_penalty,
        } }, self.num_tap_layers > 0, null, null, 0);
        return .{
            .ids = (try tb.out_ids.asSliceConst(u32))[0..top_k],
            .vals = (try tb.out_vals.asSliceConst(f32))[0..top_k],
            .flags = (try tb.out_flags.asSliceConst(u32))[0..1],
            .sum_exp = (try tb.out_sum_exp.asSliceConst(f32))[0..1],
            .logits = (try self.logits_buf.asSliceConst(f32))[0..self.weights.config.vocab_size],
            .top_k = top_k,
            .raw_logits_unscaled = self.last_topk_stats_raw_unscaled,
        };
    }

    /// Parallel speculative verification for `tokens.len <= max_verify_tokens` (e.g. DFlash-2 block-16).
    /// Returns flat `[tokens.len * vocab_size]` logits; caller rolls back via `rollbackTo(saved_pos + accepted)`.
    pub fn verifyTokens(self: *MuseMetalSession, tokens: []const u32) ![]const f32 {
        if (tokens.len == 0 or tokens.len > self.max_batch_verify_rows) return error.InvalidConfig;
        try self.runChunkForKv(self.kv, &self.pos, tokens, tokens.len, .logits, self.num_tap_layers > 0, null, null, 0);
        return (try self.logits_buf.asSliceConst(f32))[0 .. tokens.len * self.weights.config.vocab_size];
    }

    /// Parallel greedy speculative verification computing per-row argmax directly on GPU (`tokens.len * 4 B` readback).
    pub fn verifyTokensGreedy(self: *MuseMetalSession, tokens: []const u32) ![]const u32 {
        if (tokens.len == 0 or tokens.len > self.max_batch_verify_rows) return error.InvalidConfig;
        try self.runChunkForKv(self.kv, &self.pos, tokens, tokens.len, .argmax, self.num_tap_layers > 0, null, null, 0);
        return (try self.argmax_out_buf.asSliceConst(u32))[0..tokens.len];
    }

    /// Parallel greedy speculative verification that also retains raw unscaled `logits_buf` on GPU
    /// (used on cold Step 1 to capture Muse channel-header continuation logits for <5 ms warm TTFT!).
    pub fn verifyTokensGreedyKeepLogits(self: *MuseMetalSession, tokens: []const u32) !struct {
        argmax: []const u32,
        raw_logits: []const f32,
        raw_logits_unscaled: bool,
    } {
        if (tokens.len == 0 or tokens.len > self.max_batch_verify_rows) return error.InvalidConfig;
        try self.runChunkForKv(self.kv, &self.pos, tokens, tokens.len, .argmax_keep_logits, self.num_tap_layers > 0, null, null, 0);
        return .{
            .argmax = (try self.argmax_out_buf.asSliceConst(u32))[0..tokens.len],
            .raw_logits = (try self.logits_buf.asSliceConst(f32))[0 .. tokens.len * self.weights.config.vocab_size],
            .raw_logits_unscaled = (self.weights.config.output_multiplier > 0.0),
        };
    }

    /// Parallel greedy speculative verification with exact GPU HF/OpenAI penalties + GPU Split-V argmax.
    pub fn verifyTokensGreedyWithPenalties(
        self: *MuseMetalSession,
        tokens: []const u32,
        penalty_opt: ?VerifyPenaltySpec,
    ) ![]const u32 {
        if (tokens.len == 0 or tokens.len > self.max_batch_verify_rows) return error.InvalidConfig;
        try self.ensureVerifyTopKBuffers();
        const tb = &self.verify_topk_bufs.?;
        const ps = try stageVerifyPenalties(tb, penalty_opt);
        try self.runChunkForKv(self.kv, &self.pos, tokens, tokens.len, .{ .argmax_pen = .{
            .apply_penalties = ps.apply_penalties,
            .num_base_pen = ps.num_base_pen,
            .num_draft_pen = ps.num_draft_pen,
            .rep_penalty = ps.rep_penalty,
            .pres_penalty = ps.pres_penalty,
            .freq_penalty = ps.freq_penalty,
        } }, self.num_tap_layers > 0, null, null, 0);
        return (try self.argmax_out_buf.asSliceConst(u32))[0..tokens.len];
    }

    /// Fast GPU-assisted stochastic multi-token verification (`top_k in 1..64`):
    /// optionally applies exact HF/OpenAI penalties in-place on GPU, then runs spill-free
    /// Split-V GPU Top-K so CPU reads `< 8 KB` instead of scanning up to `12.9 MB` of 202K logits!
    pub fn verifyTokensTopK(
        self: *MuseMetalSession,
        tokens: []const u32,
        top_k: usize,
        penalty_opt: ?VerifyPenaltySpec,
    ) !VerifyTopKResult {
        if (tokens.len == 0 or tokens.len > self.max_batch_verify_rows) return error.InvalidConfig;
        if (top_k == 0 or top_k > metal_kernels.TOPK_SPLITV_MAX_K) return error.InvalidConfig;
        try self.ensureVerifyTopKBuffers();
        const tb = &self.verify_topk_bufs.?;
        const ps = try stageVerifyPenalties(tb, penalty_opt);
        try self.runChunkForKv(self.kv, &self.pos, tokens, tokens.len, .{ .topk = .{
            .top_k = top_k,
            .apply_penalties = ps.apply_penalties,
            .num_base_pen = ps.num_base_pen,
            .num_draft_pen = ps.num_draft_pen,
            .rep_penalty = ps.rep_penalty,
            .pres_penalty = ps.pres_penalty,
            .freq_penalty = ps.freq_penalty,
        } }, self.num_tap_layers > 0, null, null, 0);
        const m = tokens.len;
        const mc = &self.weights.config;
        const out_vals_mut = (try tb.out_vals.asSliceMut(f32))[0 .. m * top_k];
        const out_flags = (try tb.out_flags.asSliceConst(u32))[0..m];
        const logits_mut = (try self.logits_buf.asSliceMut(f32))[0 .. m * mc.vocab_size];
        if (!ps.apply_penalties and mc.output_multiplier > 0.0) {
            for (0..m) |r| {
                const fl = out_flags[r];
                if ((fl & 1) != 0) continue;
                if ((fl & 2) != 0) {
                    const row = logits_mut[r * mc.vocab_size .. (r + 1) * mc.vocab_size];
                    for (row) |*lv| lv.* = applyMuseLogitPostF32(lv.*, mc.output_multiplier, mc.final_logit_softcapping);
                } else {
                    const vrow = out_vals_mut[r * top_k .. (r + 1) * top_k];
                    for (vrow) |*lv| lv.* = applyMuseLogitPostF32(lv.*, mc.output_multiplier, mc.final_logit_softcapping);
                }
            }
        }
        return .{
            .ids = (try tb.out_ids.asSliceConst(u32))[0 .. m * top_k],
            .vals = out_vals_mut,
            .flags = out_flags,
            .logits = logits_mut,
            .top_k = top_k,
        };
    }

    /// GPU Split-V Top-K + full-vocab `sum_exp(inv_temp * (z - max_z))` speculative verification.
    /// Eliminates full-vocab CPU scans for `top_p < 1.0` / `min_p > 0.0` (with or without penalties)!
    pub fn verifyTokensTopKWithSumExp(
        self: *MuseMetalSession,
        tokens: []const u32,
        top_k: usize,
        temperature: f32,
        penalty_opt: ?VerifyPenaltySpec,
    ) !VerifyTopKStatsResult {
        if (tokens.len == 0 or tokens.len > self.max_batch_verify_rows) return error.InvalidConfig;
        if (top_k == 0 or top_k > metal_kernels.TOPK_SPLITV_MAX_K) return error.InvalidConfig;
        if (!std.math.isFinite(temperature) or temperature <= 0.0) return error.InvalidConfig;
        try self.ensureVerifyTopKBuffers();
        const tb = &self.verify_topk_bufs.?;
        const ps = try stageVerifyPenalties(tb, penalty_opt);
        try self.runChunkForKv(self.kv, &self.pos, tokens, tokens.len, .{ .topk_stats = .{
            .top_k = top_k,
            .inv_temp = 1.0 / temperature,
            .apply_penalties = ps.apply_penalties,
            .num_base_pen = ps.num_base_pen,
            .num_draft_pen = ps.num_draft_pen,
            .rep_penalty = ps.rep_penalty,
            .pres_penalty = ps.pres_penalty,
            .freq_penalty = ps.freq_penalty,
        } }, self.num_tap_layers > 0, null, null, 0);
        const m = tokens.len;
        return .{
            .ids = (try tb.out_ids.asSliceConst(u32))[0 .. m * top_k],
            .vals = (try tb.out_vals.asSliceConst(f32))[0 .. m * top_k],
            .flags = (try tb.out_flags.asSliceConst(u32))[0..m],
            .sum_exp = (try tb.out_sum_exp.asSliceConst(f32))[0..m],
            .logits = (try self.logits_buf.asSliceConst(f32))[0 .. m * self.weights.config.vocab_size],
            .top_k = top_k,
            .raw_logits_unscaled = self.last_topk_stats_raw_unscaled,
        };
    }
};
