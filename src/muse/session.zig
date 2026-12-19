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
const MuseKernelLib = metal_kernels.MuseKernelLib;
const MuseMetalWeights = metal_weights.MuseMetalWeights;
const MusePreprocessedImage = vision_mod.MusePreprocessedImage;
const HINT8_SEED = config_mod.HINT8_SEED;
const HINT8_BLOCK_SIZE = config_mod.HINT8_BLOCK_SIZE;

pub const DEFAULT_PREFILL_CHUNK: usize = 2048;
pub const INITIAL_GLOBAL_KV_CAP: usize = 4096;
pub const MAX_VERIFY_TOKENS: usize = 16;
pub const MAX_TAP_LAYERS: usize = qwen38.dflash2.MAX_DFLASH2_TAPS;
const SDPA_MAX_SPLITS: usize = 8;

pub const MuseSessionConfig = struct {
    max_seq: usize = 32768,
    initial_global_kv_cap: ?usize = null,
    max_prefill_chunk: usize = DEFAULT_PREFILL_CHUNK,
    max_verify_tokens: usize = MAX_VERIFY_TOKENS,
    kv_precision: KvPrecision = .i8,
};

const LayerKvState = struct {
    is_sliding: bool,
    kv_precision: KvPrecision,
    cap: usize, // sliding_window for local layers, padded_seq for global layers
    k_cache: Buffer,
    v_cache: Buffer,
    k_scales: ?Buffer = null,
    v_scales: ?Buffer = null,

    fn init(device: *Device, cfg: *const MuseConfig, is_sliding: bool, cap_raw: usize, kv_precision: KvPrecision) MetalError!LayerKvState {
        const cap = if (is_sliding) @max(cfg.sliding_window, cap_raw) else ((cap_raw + 31) / 32) * 32;
        const elem_bytes: usize = if (kv_precision == .i8) 1 else @sizeOf(f32);
        const kv_bytes = cfg.num_key_value_heads * cap * cfg.head_dim * elem_bytes;

        var kc = try device.allocPrivate(kv_bytes);
        errdefer kc.deinit();
        var vc = try device.allocPrivate(kv_bytes);
        errdefer vc.deinit();

        var ks: ?Buffer = null;
        errdefer if (ks) |*b| b.deinit();
        var vs: ?Buffer = null;
        errdefer if (vs) |*b| b.deinit();
        if (kv_precision == .i8) {
            const n_groups: usize = (cfg.head_dim + 63) / 64;
            const sc_bytes = cfg.num_key_value_heads * cap * n_groups * @sizeOf(f16);
            ks = try device.allocPrivate(sc_bytes);
            vs = try device.allocPrivate(sc_bytes);
        }

        return .{
            .is_sliding = is_sliding,
            .kv_precision = kv_precision,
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

    fn growGlobal(self: *LayerKvState, device: *Device, cfg: *const MuseConfig, valid_len: usize, new_cap_raw: usize) MetalError!void {
        if (self.is_sliding or new_cap_raw <= self.cap) return;
        const new_cap = ((new_cap_raw + 31) / 32) * 32;
        var next = try LayerKvState.init(device, cfg, false, new_cap, self.kv_precision);
        errdefer next.deinit();

        if (valid_len > 0) {
            const copy_len = @min(valid_len, self.cap);
            const elem_bytes: usize = if (self.kv_precision == .i8) 1 else @sizeOf(f32);
            const row_bytes = cfg.head_dim * elem_bytes;
            const n_groups: usize = (cfg.head_dim + 63) / 64;
            const sc_row_bytes = n_groups * @sizeOf(f16);

            var cb = try device.beginCommandBuffer();
            defer cb.deinit();
            var blit = try cb.beginBlitEncoder();
            for (0..cfg.num_key_value_heads) |kvi| {
                const src_off = kvi * self.cap * row_bytes;
                const dst_off = kvi * next.cap * row_bytes;
                try blit.copy(&self.k_cache, src_off, &next.k_cache, dst_off, copy_len * row_bytes);
                try blit.copy(&self.v_cache, src_off, &next.v_cache, dst_off, copy_len * row_bytes);
                if (self.kv_precision == .i8) {
                    const sc_src = kvi * self.cap * sc_row_bytes;
                    const sc_dst = kvi * next.cap * sc_row_bytes;
                    try blit.copy(&self.k_scales.?, sc_src, &next.k_scales.?, sc_dst, copy_len * sc_row_bytes);
                    try blit.copy(&self.v_scales.?, sc_src, &next.v_scales.?, sc_dst, copy_len * sc_row_bytes);
                }
            }
            blit.end();
            _ = try cb.commitAndWait(null, "muse_session");
        }
        self.deinit();
        self.* = next;
    }
};

/// Saved prefix KV cache snapshot for warm multi-turn / agentic prompt hits.
pub const MusePrefixSnapshot = struct {
    allocator: std.mem.Allocator,
    pos: usize,
    kv_precision: KvPrecision,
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

pub const MuseMetalSession = struct {
    allocator: std.mem.Allocator,
    device: *Device,
    muse_k: *const MuseKernelLib,
    int8_k: *const Int8KernelLib,
    weights: *const MuseMetalWeights,
    session_cfg: MuseSessionConfig,
    max_seq: usize,
    max_batch: usize,
    pos: usize = 0,

    kv: []LayerKvState,

    // Token IDs & multimodal scatter staging
    tok_buf: Buffer, // [max_batch] u32
    img_slot_buf: Buffer, // [max_batch] u32

    // Layer activation buffers
    h_buf: Buffer, // [max_batch, hidden_size] f32
    q_buf: Buffer, // [max_batch, q_dim] f32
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

    // Split-K SDPA partials
    sdpa_partial_out: Buffer, // [max_batch, n_heads, SDPA_MAX_SPLITS, head_dim] f32
    sdpa_partial_m: Buffer, // [max_batch, n_heads, SDPA_MAX_SPLITS] f32
    sdpa_partial_l: Buffer, // [max_batch, n_heads, SDPA_MAX_SPLITS] f32

    // Final logits (shared for host readback)
    logits_buf: Buffer, // [max_verify_tokens, vocab_size] f32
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
        const max_seq = @max(cfg.max_seq, 64);
        const max_verify = @max(cfg.max_verify_tokens, 1);
        const max_batch = @max(cfg.max_prefill_chunk, max_verify);
        const init_global_cap = @min(max_seq, cfg.initial_global_kv_cap orelse INITIAL_GLOBAL_KV_CAP);

        const kv = try allocator.alloc(LayerKvState, mc.num_hidden_layers);
        var built: usize = 0;
        errdefer {
            for (kv[0..built]) |*lk| lk.deinit();
            allocator.free(kv);
        }
        const swa_cap = mc.sliding_window + max_batch;
        for (0..mc.num_hidden_layers) |li| {
            const is_sliding = mc.layer_types[li] == .sliding_attention;
            kv[li] = try LayerKvState.init(device, mc, is_sliding, if (is_sliding) swa_cap else init_global_cap, cfg.kv_precision);
            built += 1;
        }

        const d = mc.hidden_size;
        const ff = mc.intermediate_size;
        const q_dim = mc.qDim();
        const kv_dim = mc.kvDim();
        const max_k = @max(d, @max(ff, q_dim));
        const max_part_amax = ((max_k / HINT8_BLOCK_SIZE) + 3) / 4;

        var tok_buf = try device.allocShared(max_batch * @sizeOf(u32));
        errdefer tok_buf.deinit();
        var img_slot_buf = try device.allocShared(max_batch * @sizeOf(u32));
        errdefer img_slot_buf.deinit();
        var h_buf = try device.allocPrivate(max_batch * d * @sizeOf(f32));
        errdefer h_buf.deinit();
        var q_buf = try device.allocPrivate(max_batch * q_dim * @sizeOf(f32));
        errdefer q_buf.deinit();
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
        var mlp_gate_buf = try device.allocPrivate(max_batch * ff * @sizeOf(f32));
        errdefer mlp_gate_buf.deinit();
        var mlp_up_buf = try device.allocPrivate(max_batch * ff * @sizeOf(f32));
        errdefer mlp_up_buf.deinit();
        var x_rot_buf = try device.allocPrivate(max_batch * max_k * @sizeOf(f32));
        errdefer x_rot_buf.deinit();
        var x_i8_buf = try device.allocPrivate(max_batch * max_k * @sizeOf(i8));
        errdefer x_i8_buf.deinit();
        var x_sc_buf = try device.allocPrivate(max_batch * @sizeOf(f32));
        errdefer x_sc_buf.deinit();
        var part_amax_buf = try device.allocPrivate(max_batch * max_part_amax * @sizeOf(f32));
        errdefer part_amax_buf.deinit();

        var sdpa_po = try device.allocPrivate(max_batch * mc.num_attention_heads * SDPA_MAX_SPLITS * mc.head_dim * @sizeOf(f32));
        errdefer sdpa_po.deinit();
        var sdpa_pm = try device.allocPrivate(max_batch * mc.num_attention_heads * SDPA_MAX_SPLITS * @sizeOf(f32));
        errdefer sdpa_pm.deinit();
        var sdpa_pl = try device.allocPrivate(max_batch * mc.num_attention_heads * SDPA_MAX_SPLITS * @sizeOf(f32));
        errdefer sdpa_pl.deinit();

        var logits_buf = try device.allocShared(max_verify * mc.vocab_size * @sizeOf(f32));
        errdefer logits_buf.deinit();
        const dummy_scale_buf = try device.allocPrivate(64);

        return .{
            .allocator = allocator,
            .device = device,
            .muse_k = muse_k,
            .int8_k = int8_k,
            .weights = weights,
            .session_cfg = cfg,
            .max_seq = max_seq,
            .max_batch = max_batch,
            .kv = kv,
            .tok_buf = tok_buf,
            .img_slot_buf = img_slot_buf,
            .h_buf = h_buf,
            .q_buf = q_buf,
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
            .sdpa_partial_m = sdpa_pm,
            .sdpa_partial_l = sdpa_pl,
            .logits_buf = logits_buf,
            .dummy_scale_buf = dummy_scale_buf,
        };
    }

    pub fn deinit(self: *MuseMetalSession) void {
        if (self.tap_hidden_buf) |*b| b.deinit();
        self.dummy_scale_buf.deinit();
        self.logits_buf.deinit();
        self.sdpa_partial_l.deinit();
        self.sdpa_partial_m.deinit();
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
        self.q_buf.deinit();
        self.h_buf.deinit();
        self.img_slot_buf.deinit();
        self.tok_buf.deinit();
        for (self.kv) |*lk| lk.deinit();
        self.allocator.free(self.kv);
    }

    pub fn reset(self: *MuseMetalSession) void {
        self.pos = 0;
        self.tap_last_rows = 0;
    }

    pub fn rollbackTo(self: *MuseMetalSession, new_pos: usize) void {
        if (new_pos <= self.pos) {
            self.pos = new_pos;
        }
    }

    pub fn ensureGlobalKvCapacity(self: *MuseMetalSession, needed: usize) !void {
        if (needed > self.max_seq) return error.ContextLengthExceeded;
        const mc = &self.weights.config;
        for (self.kv) |*lk| {
            if (!lk.is_sliding and needed > lk.cap) {
                var new_cap = lk.cap;
                while (new_cap < needed) {
                    new_cap = @min(self.max_seq, new_cap * 2);
                }
                try lk.growGlobal(self.device, mc, self.pos, new_cap);
            }
        }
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
                    .weight = BufferSlice.whole(&self.weights.embed_tokens.weight),
                    .scales = BufferSlice.whole(&self.weights.embed_tokens.scales),
                    .biases = BufferSlice.whole(&self.weights.embed_tokens.biases),
                },
            },
            .lm_head = lm_head_view_storage,
        };
    }

    /// Saves a GPU prefix snapshot at the current `self.pos`.
    pub fn savePrefixSnapshot(self: *const MuseMetalSession, allocator: std.mem.Allocator) !MusePrefixSnapshot {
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

        const elem_bytes: usize = if (self.session_cfg.kv_precision == .i8) 1 else @sizeOf(f32);
        const row_bytes = mc.head_dim * elem_bytes;
        const n_groups: usize = (mc.head_dim + 63) / 64;
        const sc_row_bytes = n_groups * @sizeOf(f16);

        var built: usize = 0;
        errdefer {
            for (0..built) |i| {
                k_bufs[i].deinit();
                v_bufs[i].deinit();
                if (ks_bufs[i]) |*b| b.deinit();
                if (vs_bufs[i]) |*b| b.deinit();
            }
        }

        var cb = try self.device.beginCommandBuffer();
        defer cb.deinit();
        var blit = try cb.beginBlitEncoder();

        for (0..n_layers) |li| {
            const lk = &self.kv[li];
            const copy_len = if (lk.is_sliding) lk.cap else @max(@as(usize, 1), self.pos);
            saved_lens[li] = copy_len;
            const bytes = mc.num_key_value_heads * copy_len * row_bytes;
            k_bufs[li] = try self.device.allocPrivate(bytes);
            v_bufs[li] = try self.device.allocPrivate(bytes);
            ks_bufs[li] = null;
            vs_bufs[li] = null;
            if (self.session_cfg.kv_precision == .i8) {
                const sc_bytes = mc.num_key_value_heads * copy_len * sc_row_bytes;
                ks_bufs[li] = try self.device.allocPrivate(sc_bytes);
                vs_bufs[li] = try self.device.allocPrivate(sc_bytes);
            }
            built += 1;

            if (self.pos > 0) {
                for (0..mc.num_key_value_heads) |kvi| {
                    try blit.copy(&lk.k_cache, kvi * lk.cap * row_bytes, &k_bufs[li], kvi * copy_len * row_bytes, copy_len * row_bytes);
                    try blit.copy(&lk.v_cache, kvi * lk.cap * row_bytes, &v_bufs[li], kvi * copy_len * row_bytes, copy_len * row_bytes);
                    if (self.session_cfg.kv_precision == .i8) {
                        try blit.copy(&lk.k_scales.?, kvi * lk.cap * sc_row_bytes, &ks_bufs[li].?, kvi * copy_len * sc_row_bytes, copy_len * sc_row_bytes);
                        try blit.copy(&lk.v_scales.?, kvi * lk.cap * sc_row_bytes, &vs_bufs[li].?, kvi * copy_len * sc_row_bytes, copy_len * sc_row_bytes);
                    }
                }
            }
        }
        blit.end();
        _ = try cb.commitAndWait(null, "muse_session");

        return .{
            .allocator = allocator,
            .pos = self.pos,
            .kv_precision = self.session_cfg.kv_precision,
            .k_bufs = k_bufs,
            .v_bufs = v_bufs,
            .k_scale_bufs = ks_bufs,
            .v_scale_bufs = vs_bufs,
            .saved_lens = saved_lens,
        };
    }

    pub fn restorePrefixSnapshot(self: *MuseMetalSession, snap: *const MusePrefixSnapshot) !void {
        const mc = &self.weights.config;
        if (snap.pos > 0) try self.ensureGlobalKvCapacity(snap.pos);
        const elem_bytes: usize = if (self.session_cfg.kv_precision == .i8) 1 else @sizeOf(f32);
        const row_bytes = mc.head_dim * elem_bytes;
        const n_groups: usize = (mc.head_dim + 63) / 64;
        const sc_row_bytes = n_groups * @sizeOf(f16);

        if (snap.pos > 0) {
            var cb = try self.device.beginCommandBuffer();
            defer cb.deinit();
            var blit = try cb.beginBlitEncoder();
            for (0..mc.num_hidden_layers) |li| {
                const lk = &self.kv[li];
                const copy_len = snap.saved_lens[li];
                for (0..mc.num_key_value_heads) |kvi| {
                    try blit.copy(&snap.k_bufs[li], kvi * copy_len * row_bytes, &lk.k_cache, kvi * lk.cap * row_bytes, copy_len * row_bytes);
                    try blit.copy(&snap.v_bufs[li], kvi * copy_len * row_bytes, &lk.v_cache, kvi * lk.cap * row_bytes, copy_len * row_bytes);
                    if (self.session_cfg.kv_precision == .i8) {
                        try blit.copy(&snap.k_scale_bufs[li].?, kvi * copy_len * sc_row_bytes, &lk.k_scales.?, kvi * lk.cap * sc_row_bytes, copy_len * sc_row_bytes);
                        try blit.copy(&snap.v_scale_bufs[li].?, kvi * copy_len * sc_row_bytes, &lk.v_scales.?, kvi * lk.cap * sc_row_bytes, copy_len * sc_row_bytes);
                    }
                }
            }
            blit.end();
            _ = try cb.commitAndWait(null, "muse_session");
        }
        self.pos = snap.pos;
        self.tap_last_rows = 0;
    }

    fn runChunk(
        self: *MuseMetalSession,
        tokens: []const u32,
        compute_logits_rows: usize, // 0 = no logits, 1 = last token only, tokens.len = all tokens (verify)
        img_slots_slice: ?[]const u32,
        img_embeds_buf: ?*const Buffer,
        img_embeds_row_offset: usize,
    ) !void {
        const mc = &self.weights.config;
        const m = tokens.len;
        if (m == 0) return error.EmptyPrompt;
        if (m > self.max_batch) return error.ContextLengthExceeded;
        for (tokens) |t| if (t >= mc.vocab_size) return error.InvalidTokenId;
        try self.ensureGlobalKvCapacity(self.pos + m);

        const tok_dst = try self.tok_buf.asSliceMut(u32);
        @memcpy(tok_dst[0..m], tokens);

        var num_img_slots: usize = 0;
        if (img_slots_slice) |sl| {
            num_img_slots = sl.len;
            if (num_img_slots > 0) {
                const slot_dst = try self.img_slot_buf.asSliceMut(u32);
                @memcpy(slot_dst[0..num_img_slots], sl);
            }
        }

        const d = mc.hidden_size;
        const ff = mc.intermediate_size;
        const q_dim = mc.qDim();
        const use_nax = (m > 8 and self.int8_k.hasW8A8PcNax());

        var cb = try self.device.beginCommandBuffer();
        defer cb.deinit();
        var enc = try cb.beginComputeEncoder();

        // 1. Token embed + scaleless `embed_norm`
        try self.muse_k.encodeEmbedA8G64Norm(
            &enc,
            BufferSlice.whole(&self.tok_buf),
            BufferSlice.whole(&self.weights.embed_tokens.weight),
            BufferSlice.whole(&self.weights.embed_tokens.scales),
            BufferSlice.whole(&self.weights.embed_tokens.biases),
            BufferSlice.whole(&self.h_buf),
            m,
            d,
            mc.rms_norm_eps,
        );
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

        const kv_is_i8 = self.session_cfg.kv_precision == .i8;
        const dummy_sc = BufferSlice.whole(&self.dummy_scale_buf);

        // 2. 52 Decoder layers
        for (0..mc.num_hidden_layers) |li| {
            const lw = &self.weights.layers[li];
            const lk = &self.kv[li];
            const is_sliding = mc.layer_types[li] == .sliding_attention;
            const theta = mc.layer_rope_theta[li];

            // 2a. Pre-attention RMSNorm + FWHT-256 -> 4-slice `[q, k, v, gate]`
            if (use_nax) {
                try self.int8_k.encodeRmsNormFwhtQuantizeI8Pc(&enc, BufferSlice.whole(&self.h_buf), BufferSlice.whole(&lw.input_layernorm), BufferSlice.whole(&self.x_i8_buf), BufferSlice.whole(&self.x_sc_buf), m, d, mc.rms_norm_eps, HINT8_SEED);
                enc.memoryBarrier();
                try self.int8_k.encodeMatmulI8W8A8PcStacked4(&enc, BufferSlice.whole(&self.x_i8_buf), BufferSlice.whole(&self.x_sc_buf), lw.qkvg_bank.weightsSlice(), lw.qkvg_bank.scalesSlice(), BufferSlice.whole(&self.q_buf), BufferSlice.whole(&self.k_buf), BufferSlice.whole(&self.v_buf), BufferSlice.whole(&self.gate_buf), m, d, 4, lw.qkvg_bank.slice_rows, lw.qkvg_bank.scale_elem_offsets, false);
            } else {
                try self.int8_k.encodeRmsNormRotateHint8B256(&enc, BufferSlice.whole(&self.h_buf), BufferSlice.whole(&lw.input_layernorm), BufferSlice.whole(&self.x_rot_buf), m, d, mc.rms_norm_eps, HINT8_SEED);
                enc.memoryBarrier();
                try self.int8_k.encodeGemvHint8PcPreRotatedStacked(&enc, BufferSlice.whole(&self.x_rot_buf), lw.qkvg_bank.weightsSlice(), lw.qkvg_bank.scalesSlice(), BufferSlice.whole(&self.q_buf), BufferSlice.whole(&self.k_buf), BufferSlice.whole(&self.v_buf), BufferSlice.whole(&self.gate_buf), m, d, 4, lw.qkvg_bank.slice_rows, lw.qkvg_bank.scale_elem_offsets, false);
            }
            enc.memoryBarrier();

            // 2b. Per-head scaleless QK-RMSNorm + qk_scale_factor + optional RoPE + KV cache write
            const ks_slice = if (lk.k_scales) |*b| BufferSlice.whole(b) else dummy_sc;
            const vs_slice = if (lk.v_scales) |*b| BufferSlice.whole(b) else dummy_sc;
            try self.muse_k.encodeQkNormRopeKvWrite(
                &enc,
                BufferSlice.whole(&self.q_buf),
                BufferSlice.whole(&self.k_buf),
                BufferSlice.whole(&self.v_buf),
                BufferSlice.whole(&lk.k_cache),
                BufferSlice.whole(&lk.v_cache),
                ks_slice,
                vs_slice,
                m,
                self.pos,
                mc.num_attention_heads,
                mc.num_key_value_heads,
                mc.head_dim,
                lk.cap,
                is_sliding,
                kv_is_i8,
                mc.rms_norm_eps,
                mc.qk_scale_factor,
                theta,
            );
            enc.memoryBarrier();

            // 2c. Causal GQA SDPA (SWA-2048 circular ring or Global full)
            const eff_kv_len = if (is_sliding) @min(self.pos + m, mc.sliding_window) else (self.pos + m);
            const num_splits: usize = if (m == 1 and eff_kv_len >= 256)
                @min(SDPA_MAX_SPLITS, (eff_kv_len + 127) / 128)
            else if (m <= 4 and eff_kv_len >= 512)
                4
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
                self.pos,
                mc.num_attention_heads,
                mc.num_key_value_heads,
                mc.head_dim,
                lk.cap,
                if (is_sliding) mc.sliding_window else 0,
                kv_is_i8,
                num_splits,
            );
            enc.memoryBarrier();

            // 2d. Fused Sigmoid Gate + FWHT-256 -> `o_proj`
            if (use_nax) {
                try self.int8_k.encodeSigmoidGateFwhtQuantizeI8Pc(&enc, BufferSlice.whole(&self.attn_out_buf), BufferSlice.whole(&self.gate_buf), BufferSlice.whole(&self.x_i8_buf), BufferSlice.whole(&self.x_sc_buf), m, q_dim, HINT8_SEED);
                enc.memoryBarrier();
                try self.int8_k.encodeMatmulI8W8A8Pc(&enc, BufferSlice.whole(&self.x_i8_buf), BufferSlice.whole(&self.x_sc_buf), lw.o_proj.weightsSlice(), lw.o_proj.scalesSlice(), null, BufferSlice.whole(&self.proj_buf), m, d, q_dim);
            } else {
                try self.int8_k.encodeSigmoidGateRotateHint8B256(&enc, BufferSlice.whole(&self.attn_out_buf), BufferSlice.whole(&self.gate_buf), BufferSlice.whole(&self.x_rot_buf), m, q_dim, HINT8_SEED);
                enc.memoryBarrier();
                try self.int8_k.encodeGemvHint8PcPreRotated(&enc, BufferSlice.whole(&self.x_rot_buf), lw.o_proj.weightsSlice(), lw.o_proj.scalesSlice(), null, BufferSlice.whole(&self.proj_buf), m, d, q_dim);
            }
            enc.memoryBarrier();

            // 2e. Post-Attention RMSNorm (`post_norm_eps = 1e-8`) + Residual Add
            try self.muse_k.encodePostNormAddResidual(&enc, BufferSlice.whole(&self.h_buf), BufferSlice.whole(&self.proj_buf), BufferSlice.whole(&lw.post_attention_layernorm), m, d, mc.post_norm_eps);
            enc.memoryBarrier();

            // 2f. Pre-FFN RMSNorm (`rms_norm_eps = 1e-5`) + FWHT-256 -> SwiGLU MLP
            if (use_nax) {
                try self.int8_k.encodeRmsNormFwhtQuantizeI8Pc(&enc, BufferSlice.whole(&self.h_buf), BufferSlice.whole(&lw.pre_feedforward_layernorm), BufferSlice.whole(&self.x_i8_buf), BufferSlice.whole(&self.x_sc_buf), m, d, mc.rms_norm_eps, HINT8_SEED);
                enc.memoryBarrier();
                try self.int8_k.encodeMatmulI8W8A8PcStacked4(&enc, BufferSlice.whole(&self.x_i8_buf), BufferSlice.whole(&self.x_sc_buf), lw.mlp_gate_up_bank.weightsSlice(), lw.mlp_gate_up_bank.scalesSlice(), BufferSlice.whole(&self.mlp_gate_buf), BufferSlice.whole(&self.mlp_up_buf), null, null, m, d, 2, lw.mlp_gate_up_bank.slice_rows, lw.mlp_gate_up_bank.scale_elem_offsets, false);
                enc.memoryBarrier();
                try self.int8_k.encodeSiluMulFwhtI8PcSplit(&enc, BufferSlice.whole(&self.mlp_gate_buf), BufferSlice.whole(&self.mlp_up_buf), BufferSlice.whole(&self.x_rot_buf), BufferSlice.whole(&self.part_amax_buf), BufferSlice.whole(&self.x_i8_buf), BufferSlice.whole(&self.x_sc_buf), m, ff, HINT8_SEED);
                enc.memoryBarrier();
                try self.int8_k.encodeMatmulI8W8A8Pc(&enc, BufferSlice.whole(&self.x_i8_buf), BufferSlice.whole(&self.x_sc_buf), lw.mlp_down_proj.weightsSlice(), lw.mlp_down_proj.scalesSlice(), null, BufferSlice.whole(&self.proj_buf), m, d, ff);
            } else {
                try self.int8_k.encodeRmsNormRotateHint8B256(&enc, BufferSlice.whole(&self.h_buf), BufferSlice.whole(&lw.pre_feedforward_layernorm), BufferSlice.whole(&self.x_rot_buf), m, d, mc.rms_norm_eps, HINT8_SEED);
                enc.memoryBarrier();
                try self.int8_k.encodeGemvHint8PcPreRotatedSwiGlu(&enc, BufferSlice.whole(&self.x_rot_buf), lw.mlp_gate_up_bank.sliceWeightSlice(0), lw.mlp_gate_up_bank.sliceScaleSlice(0), lw.mlp_gate_up_bank.sliceWeightSlice(1), lw.mlp_gate_up_bank.sliceScaleSlice(1), BufferSlice.whole(&self.mlp_gate_buf), m, ff, d);
                enc.memoryBarrier();
                try self.int8_k.encodeRotateHint8B256(&enc, BufferSlice.whole(&self.mlp_gate_buf), BufferSlice.whole(&self.x_rot_buf), m, ff, HINT8_SEED);
                enc.memoryBarrier();
                try self.int8_k.encodeGemvHint8PcPreRotated(&enc, BufferSlice.whole(&self.x_rot_buf), lw.mlp_down_proj.weightsSlice(), lw.mlp_down_proj.scalesSlice(), null, BufferSlice.whole(&self.proj_buf), m, d, ff);
            }
            enc.memoryBarrier();

            // 2g. Post-FFN RMSNorm (`post_norm_eps = 1e-8`) + Residual Add
            try self.muse_k.encodePostNormAddResidual(&enc, BufferSlice.whole(&self.h_buf), BufferSlice.whole(&self.proj_buf), BufferSlice.whole(&lw.post_feedforward_layernorm), m, d, mc.post_norm_eps);
            enc.memoryBarrier();

            // 2h. Optional DFlash-2 tap capture
            if (self.num_tap_layers > 0) {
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
                        enc.memoryBarrier();
                        break;
                    }
                }
            }
        }

        // 3. Final RMSNorm (`rms_norm_eps`) -> `lm_head` -> `output_multiplier` + `final_logit_softcapping`
        if (compute_logits_rows > 0) {
            const start_row = m - compute_logits_rows;
            const h_logits_slice = BufferSlice.at(&self.h_buf, @as(u64, @intCast(start_row * d * @sizeOf(f32))));
            if (compute_logits_rows > 8 and self.int8_k.hasW8A8PcNax()) {
                try self.int8_k.encodeRmsNormFwhtQuantizeI8Pc(&enc, h_logits_slice, BufferSlice.whole(&self.weights.final_norm), BufferSlice.whole(&self.x_i8_buf), BufferSlice.whole(&self.x_sc_buf), compute_logits_rows, d, mc.rms_norm_eps, HINT8_SEED);
                enc.memoryBarrier();
                try self.int8_k.encodeMatmulI8W8A8Pc(&enc, BufferSlice.whole(&self.x_i8_buf), BufferSlice.whole(&self.x_sc_buf), self.weights.lm_head.weightsSlice(), self.weights.lm_head.scalesSlice(), null, BufferSlice.whole(&self.logits_buf), compute_logits_rows, mc.vocab_size, d);
            } else {
                try self.int8_k.encodeRmsNormRotateHint8B256(&enc, h_logits_slice, BufferSlice.whole(&self.weights.final_norm), BufferSlice.whole(&self.x_rot_buf), compute_logits_rows, d, mc.rms_norm_eps, HINT8_SEED);
                enc.memoryBarrier();
                try self.int8_k.encodeGemvHint8PcPreRotated(&enc, BufferSlice.whole(&self.x_rot_buf), self.weights.lm_head.weightsSlice(), self.weights.lm_head.scalesSlice(), null, BufferSlice.whole(&self.logits_buf), compute_logits_rows, mc.vocab_size, d);
            }
            enc.memoryBarrier();
            try self.muse_k.encodeLogitScaleSoftcap(
                &enc,
                BufferSlice.whole(&self.logits_buf),
                compute_logits_rows * mc.vocab_size,
                mc.output_multiplier,
                mc.final_logit_softcapping,
            );
        }

        enc.end();
        _ = try cb.commitAndWait(null, "muse_session");

        self.pos += m;
        self.tap_last_rows = if (self.num_tap_layers > 0) m else 0;
    }

    pub fn prefillChunk(self: *MuseMetalSession, tokens: []const u32, compute_logits: bool) !?[]const f32 {
        try self.runChunk(tokens, if (compute_logits) 1 else 0, null, null, 0);
        if (!compute_logits) return null;
        return (try self.logits_buf.asSliceConst(f32))[0..self.weights.config.vocab_size];
    }

    pub fn prefill(self: *MuseMetalSession, tokens: []const u32) ![]const f32 {
        if (tokens.len == 0) return error.EmptyPrompt;
        var off: usize = 0;
        var last_logits: []const f32 = &.{};
        while (off < tokens.len) {
            const take = @min(tokens.len - off, self.max_batch);
            const is_last = (off + take == tokens.len);
            if (try self.prefillChunk(tokens[off .. off + take], is_last)) |l| {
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
        if (prompt_tokens.len == 0) return error.EmptyPrompt;
        if (images.len == 0) {
            return self.prefillWithDFlash2(prompt_tokens, df_opt);
        }
        const mc = &self.weights.config;
        var total_img_tokens: usize = 0;
        for (images) |*img| total_img_tokens += img.num_tokens;

        // Encode all images on GPU into a single contiguous `[total_img_tokens, hidden_size]` buffer.
        var all_img_embeds = try self.device.allocShared(total_img_tokens * mc.hidden_size * @sizeOf(f32));
        defer all_img_embeds.deinit();
        const dst_f32 = try all_img_embeds.asSliceMut(f32);
        var img_cursor: usize = 0;
        for (images) |*img| {
            var enc_buf = try vision_mod.encodeImageMetal(self.device, self.muse_k, self.int8_k, self.weights, img);
            defer enc_buf.deinit();
            const src_f32 = try enc_buf.asSliceConst(f32);
            const elems = img.num_tokens * mc.hidden_size;
            @memcpy(dst_f32[img_cursor * mc.hidden_size ..][0..elems], src_f32[0..elems]);
            img_cursor += img.num_tokens;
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

            try self.runChunk(
                chunk,
                if (is_last) 1 else 0,
                if (chunk_slots > 0) slot_scratch[0..chunk_slots] else null,
                if (chunk_slots > 0) &all_img_embeds else null,
                img_tok_consumed,
            );
            img_tok_consumed += chunk_slots;

            if (df_opt) |df| {
                const keep_from = prompt_tokens.len -| df.ring_cap;
                const chunk_end = off + take;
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
        const mc = &self.weights.config;
        var off: usize = 0;
        var last_logits: []const f32 = &.{};
        while (off < prompt_tokens.len) {
            const take = @min(prompt_tokens.len - off, self.max_batch);
            const is_last = (off + take == prompt_tokens.len);
            if (try self.prefillChunk(prompt_tokens[off .. off + take], is_last)) |l| {
                last_logits = l;
            }
            if (df_opt) |df| {
                const keep_from = prompt_tokens.len -| df.ring_cap;
                const chunk_end = off + take;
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
        _ = mc;
        return last_logits;
    }

    /// Single-token autoregressive decode step.
    pub fn step(self: *MuseMetalSession, tok: u32) ![]const f32 {
        const arr = [1]u32{tok};
        try self.runChunk(&arr, 1, null, null, 0);
        return (try self.logits_buf.asSliceConst(f32))[0..self.weights.config.vocab_size];
    }

    /// Parallel speculative verification for `tokens.len <= max_verify_tokens` (e.g. DFlash-2 block-16).
    /// Returns flat `[tokens.len * vocab_size]` logits; caller rolls back via `rollbackTo(saved_pos + accepted)`.
    pub fn verifyTokens(self: *MuseMetalSession, tokens: []const u32) ![]const f32 {
        if (tokens.len == 0 or tokens.len > self.session_cfg.max_verify_tokens) return error.InvalidConfig;
        try self.runChunk(tokens, tokens.len, null, null, 0);
        return (try self.logits_buf.asSliceConst(f32))[0 .. tokens.len * self.weights.config.vocab_size];
    }
};
