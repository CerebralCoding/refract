const std = @import("std");
const core = @import("../core/mod.zig");
const generation = @import("../generation/mod.zig");
const metal = @import("../metal/mod.zig");
const qwen38 = @import("../qwen38/mod.zig");
const config_mod = @import("config.zig");
const turbonax_kgdag = @import("turbonax_kgdag.zig");
const metal_kernels = @import("metal_kernels.zig");
const metal_weights = @import("metal_weights.zig");

const Device = metal.Device;
const Buffer = metal.Buffer;
const BufferSlice = metal.BufferSlice;
const ComputeEncoder = metal.ComputeEncoder;
const KvPrecision = metal.KvPrecision;
const Int8KernelLib = metal.int8_kernels.Int8KernelLib;
const MetalError = core.MetalError;
const Qwen4Config = config_mod.Qwen4Config;
const Qwen4KernelLib = metal_kernels.Qwen4KernelLib;
const MropeSpec = metal_kernels.MropeSpec;
const Qwen4MetalWeights = metal_weights.Qwen4MetalWeights;
const MetalLayerWeights = metal_weights.MetalLayerWeights;
const MetalGdnWeights = metal_weights.MetalGdnWeights;
const MetalHcWeights = metal_weights.MetalHcWeights;
const MetalHcQ4Weights = metal_weights.MetalHcQ4Weights;
const MetalHint8Weight = metal_weights.MetalHint8Weight;
const StackedHint8Bank = metal_weights.StackedHint8Bank;
const MetalQ4G64Weight = metal_weights.MetalQ4G64Weight;
const StackedQ4G64Bank = metal_weights.StackedQ4G64Bank;
const MetalMtpWeights = metal_weights.MetalMtpWeights;
const MetalMtpQ4Body = metal_weights.MetalMtpQ4Body;
const Qwen38KernelLib = qwen38.Qwen38KernelLib;
const Qwen38FastKernelLib = qwen38.Qwen38FastKernelLib;

pub const DEFAULT_PREFILL_CHUNK: usize = 4096;
pub const INITIAL_QSA_KV_CAP: usize = 32768;
pub const BATCH_INITIAL_QSA_KV_CAP: usize = 4096;
pub const MAX_BATCH_SLOTS: usize = 32;
pub const MAX_VERIFY_TOKENS: usize = 16;
pub const MAX_BATCH_VERIFY_ROWS: usize = 64;
pub const MAX_PREFIX_CHECKPOINTS: usize = 8;
pub const MAX_TAP_LAYERS: usize = qwen38.dflash2.MAX_DFLASH2_TAPS;
const QSA_DECODE_SPLITS: usize = 8;
const QSA_BATCH_MAX_SPLITS: usize = 16;
const QSA_TOPK_MULTI_MAX_M: usize = MAX_BATCH_VERIFY_ROWS;
const QSA_SCORE_TILE: usize = 256;
const QSA_SCORE_BUF_BUDGET_BYTES: usize = 64 * 1024 * 1024;
pub const MOE_SPARSE_PAIR_MAX_M: usize = 32;
const HINT8_SEED: u32 = config_mod.HINT8_SEED;
const HINT8_BLOCK_SIZE: usize = config_mod.HINT8_BLOCK_SIZE;

fn computeQsaScoreTileRows(max_batch: usize, max_blocks: usize) usize {
    if (max_batch < 1024) {
        return @max(MAX_BATCH_SLOTS, @min(max_batch, QSA_SCORE_TILE));
    }
    const row_bytes = @max(@as(usize, 1), max_blocks) * @sizeOf(f32);
    const budget_rows = QSA_SCORE_BUF_BUDGET_BYTES / row_bytes;
    return @max(MAX_BATCH_SLOTS, @min(max_batch, @max(QSA_SCORE_TILE, budget_rows)));
}

fn nextQsaScoreTileLen(remaining: usize, tile_cap: usize) usize {
    if (remaining <= tile_cap) return remaining;
    if (remaining < tile_cap + 8 and tile_cap > 32) return tile_cap - 32;
    return tile_cap;
}

const VerifyMode = enum {
    none,
    ping_pong_m2,
    ping_pong_multi,
};

pub const Qwen4SessionConfig = struct {
    max_seq: usize = 32768,
    initial_kv_cap: ?usize = null,
    max_prefill_chunk: usize = DEFAULT_PREFILL_CHUNK,
    max_verify_tokens: usize = MAX_VERIFY_TOKENS,
    kv_precision: KvPrecision = .i8,
    use_wy64_prefill: bool = true,
    /// Optional GPU memory budget for self-contained QSA KV prefix checkpoints (`null` auto-caps
    /// at `clamp(15% of recommended_max_working_set_size, 256 MiB, 4 GiB)`).
    max_prefix_cache_gpu_bytes: ?u64 = null,
    /// Optional pre-compiled kernel libraries borrowed from the caller (`Qwen4ServeEngine`) so
    /// session creation skips redundant Metal pipeline compilation.
    borrowed_fast_kernels: ?*const Qwen38FastKernelLib = null,
    borrowed_int8_kernels: ?*const Int8KernelLib = null,
    /// Opt-in fast 2-stage 2-bit coarse-2 `lm_head` screening -> exact `HINT8-PC` top-64 rescore
    /// for greedy decode/verify (`M = 1..8`). Default `false` preserves 100% exact lossless `lm_head`.
    fast_coarse2_lm_head_argmax: bool = false,
};

const MultimodalChunkSpec = struct {
    img_slots: BufferSlice,
    img_embeds: BufferSlice,
    pos_thw: BufferSlice,
    mtp_img_slots: ?BufferSlice = null,
    mtp_pos_thw: ?BufferSlice = null,
};

const GdnLayerState = struct {
    conv_state: [3]Buffer, // triple-buffered [(K-1), conv_dim] f32 for race-free fused conv+step on M=1 & M=2 ping-pong
    ssm_state: [2]Buffer, // double-buffered [n_v, dk, dv] f32
    conv_active: u8 = 0,
    ssm_active: u1 = 0,

    fn init(device: *Device, cfg: *const Qwen4Config) MetalError!GdnLayerState {
        const conv_bytes = cfg.linear_conv_kernel_dim * cfg.gdnConvDim() * @sizeOf(f32);
        const ssm_bytes = cfg.linear_num_value_heads * cfg.linear_key_head_dim * cfg.linear_value_head_dim * @sizeOf(f32);
        var cs0 = try device.allocShared(conv_bytes);
        errdefer cs0.deinit();
        var cs1 = try device.allocShared(conv_bytes);
        errdefer cs1.deinit();
        var cs2 = try device.allocShared(conv_bytes);
        errdefer cs2.deinit();
        var ss0 = try device.allocShared(ssm_bytes);
        errdefer ss0.deinit();
        const ss1 = try device.allocShared(ssm_bytes);
        return .{ .conv_state = .{ cs0, cs1, cs2 }, .ssm_state = .{ ss0, ss1 }, .conv_active = 0, .ssm_active = 0 };
    }

    inline fn curConv(self: *GdnLayerState) *Buffer {
        return &self.conv_state[self.conv_active];
    }

    inline fn nextConv1(self: *GdnLayerState) *Buffer {
        return &self.conv_state[(self.conv_active + 1) % 3];
    }

    inline fn nextConv2(self: *GdnLayerState) *Buffer {
        return &self.conv_state[(self.conv_active + 2) % 3];
    }

    inline fn curSsm(self: *GdnLayerState) *Buffer {
        return &self.ssm_state[self.ssm_active];
    }

    inline fn altSsm(self: *GdnLayerState) *Buffer {
        return &self.ssm_state[1 - self.ssm_active];
    }

    fn deinit(self: *GdnLayerState) void {
        self.ssm_state[1].deinit();
        self.ssm_state[0].deinit();
        self.conv_state[2].deinit();
        self.conv_state[1].deinit();
        self.conv_state[0].deinit();
    }
};

const QsaLayerState = struct {
    kv_precision: KvPrecision,
    padded_seq: usize,
    max_blocks: usize,
    k_cache: Buffer, // [n_kv, padded_seq, hd] f32 or i8
    v_cache: Buffer,
    k_scales: ?Buffer = null, // [n_kv, padded_seq, n_groups] f16 (i8 only, Group-64)
    v_scales: ?Buffer = null,
    idx_raw_k_tail: [2]Buffer, // double-buffered [max(1, compress_ratio - 1), idx_hd] f16
    tail_active: u1 = 0,
    idx_block_k: Buffer, // [max_blocks, idx_hd] f16

    fn init(device: *Device, cfg: *const Qwen4Config, max_seq: usize, kv_precision: KvPrecision) MetalError!QsaLayerState {
        const padded_seq = ((max_seq + 31) / 32) * 32;
        const max_blocks = @max(@as(usize, 1), (padded_seq + cfg.indexer_compress_ratio - 1) / cfg.indexer_compress_ratio);
        const elem_bytes: usize = if (kv_precision == .i8) 1 else @sizeOf(f32);
        const kv_bytes = cfg.num_key_value_heads * padded_seq * cfg.head_dim * elem_bytes;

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
            const scale_bytes = cfg.num_key_value_heads * padded_seq * n_groups * @sizeOf(f16);
            ks = try device.allocPrivate(scale_bytes);
            vs = try device.allocPrivate(scale_bytes);
        }

        const tail_rows = @max(@as(usize, 1), cfg.indexer_compress_ratio -| 1);
        const tail_bytes = tail_rows * cfg.indexer_head_dim * @sizeOf(f16);
        var rk_tail0 = try device.allocPrivate(tail_bytes);
        errdefer rk_tail0.deinit();
        var rk_tail1 = try device.allocPrivate(tail_bytes);
        errdefer rk_tail1.deinit();
        const bk = try device.allocPrivate(max_blocks * cfg.indexer_head_dim * @sizeOf(f16));

        return .{
            .kv_precision = kv_precision,
            .padded_seq = padded_seq,
            .max_blocks = max_blocks,
            .k_cache = kc,
            .v_cache = vc,
            .k_scales = ks,
            .v_scales = vs,
            .idx_raw_k_tail = .{ rk_tail0, rk_tail1 },
            .tail_active = 0,
            .idx_block_k = bk,
        };
    }

    inline fn curTail(self: *QsaLayerState) *Buffer {
        return &self.idx_raw_k_tail[self.tail_active];
    }

    inline fn curTailConst(self: *const QsaLayerState) *const Buffer {
        return &self.idx_raw_k_tail[self.tail_active];
    }

    inline fn altTail(self: *QsaLayerState) *Buffer {
        return &self.idx_raw_k_tail[1 - self.tail_active];
    }

    fn deinit(self: *QsaLayerState) void {
        self.idx_block_k.deinit();
        self.idx_raw_k_tail[1].deinit();
        self.idx_raw_k_tail[0].deinit();
        if (self.v_scales) |*b| b.deinit();
        if (self.k_scales) |*b| b.deinit();
        self.v_cache.deinit();
        self.k_cache.deinit();
    }
};

const LayerState = union(config_mod.LayerType) {
    linear_attention: GdnLayerState,
    full_attention: QsaLayerState,

    fn deinit(self: *LayerState) void {
        switch (self.*) {
            .linear_attention => |*g| g.deinit(),
            .full_attention => |*q| q.deinit(),
        }
    }
};

const BatchGdnLayerState = struct {
    conv_state: [2]Buffer, // double-buffered [(K-1), conv_dim] f32 for race-free M=1 & verify ping-pong
    ssm_state: [2]?Buffer, // slot 0 always allocated; slot 1 lazily allocated for batched speculative verify!
    conv_active: u1 = 0,
    ssm_active: u1 = 0,

    fn init(device: *Device, cfg: *const Qwen4Config) MetalError!BatchGdnLayerState {
        const conv_bytes = cfg.linear_conv_kernel_dim * cfg.gdnConvDim() * @sizeOf(f32);
        const ssm_bytes = cfg.linear_num_value_heads * cfg.linear_key_head_dim * cfg.linear_value_head_dim * @sizeOf(f32);
        var cs0 = try device.allocShared(conv_bytes);
        errdefer cs0.deinit();
        var cs1 = try device.allocShared(conv_bytes);
        errdefer cs1.deinit();
        const ss0 = try device.allocShared(ssm_bytes);
        return .{ .conv_state = .{ cs0, cs1 }, .ssm_state = .{ ss0, null }, .conv_active = 0, .ssm_active = 0 };
    }

    fn ensureAltSsm(self: *BatchGdnLayerState, device: *Device, cfg: *const Qwen4Config) MetalError!void {
        if (self.ssm_state[1] != null) return;
        const ssm_bytes = cfg.linear_num_value_heads * cfg.linear_key_head_dim * cfg.linear_value_head_dim * @sizeOf(f32);
        var ss1 = try device.allocShared(ssm_bytes);
        errdefer ss1.deinit();
        @memset(try ss1.asBytesMut(), 0);
        self.ssm_state[1] = ss1;
    }

    inline fn curConv(self: *BatchGdnLayerState) *Buffer {
        return &self.conv_state[self.conv_active];
    }

    inline fn nextConv1(self: *BatchGdnLayerState) *Buffer {
        return &self.conv_state[1 - self.conv_active];
    }

    inline fn curSsm(self: *BatchGdnLayerState) *Buffer {
        return &self.ssm_state[self.ssm_active].?;
    }

    inline fn altSsm(self: *BatchGdnLayerState) *Buffer {
        return &self.ssm_state[1 - self.ssm_active].?;
    }

    fn reset(self: *BatchGdnLayerState) MetalError!void {
        self.conv_active = 0;
        self.ssm_active = 0;
        @memset(try self.conv_state[0].asBytesMut(), 0);
        @memset(try self.conv_state[1].asBytesMut(), 0);
        if (self.ssm_state[0]) |*s| @memset(try s.asBytesMut(), 0);
        if (self.ssm_state[1]) |*s| @memset(try s.asBytesMut(), 0);
    }

    fn deinit(self: *BatchGdnLayerState) void {
        if (self.ssm_state[1]) |*s| s.deinit();
        if (self.ssm_state[0]) |*s| s.deinit();
        self.conv_state[1].deinit();
        self.conv_state[0].deinit();
    }
};

const BatchLayerState = union(config_mod.LayerType) {
    linear_attention: BatchGdnLayerState,
    full_attention: QsaLayerState,

    fn deinit(self: *BatchLayerState) void {
        switch (self.*) {
            .linear_attention => |*g| g.deinit(),
            .full_attention => |*q| q.deinit(),
        }
    }
};

const BatchSlotState = struct {
    layer_states: []BatchLayerState,
    ple_conv_state: [2]?Buffer = .{ null, null }, // slot 0 if has_ple; slot 1 lazily allocated on verify
    ple_active: u1 = 0,
    ple_prev: [config_mod.MAX_NGRAM_SIZE]u32 = @splat(0),
    pos: usize = 0,
    kv_cap: usize = 0,
    active: bool = false,
    verify_snap: ?VerifySnapshot = null,
    pending_commit_replay: ?PendingCommitReplay = null,
    last_verify_m: usize = 0,
    last_verify_ping_pong: bool = false,
    // Lazy per-slot MTP state (allocated ONLY when `weights.mtp != null` and `mtp_enabled`)
    mtp_qsa_state: ?QsaLayerState = null,
    mtp_pos: usize = 0,
    last_pre_mixer_hyper: ?Buffer = null, // [hc_dim] f32
    verify_pre_mixer_hyper: ?Buffer = null, // [MAX_VERIFY_TOKENS, hc_dim] f32
    verify_hyper_rows: usize = 0,
    last_hyper_override_row: ?usize = null,

    fn init(
        allocator: std.mem.Allocator,
        device: *Device,
        cfg: *const Qwen4Config,
        init_kv_cap: usize,
        kv_precision: KvPrecision,
    ) !BatchSlotState {
        const layer_states = try allocator.alloc(BatchLayerState, cfg.num_hidden_layers);
        var built: usize = 0;
        errdefer {
            for (0..built) |i| layer_states[i].deinit();
            allocator.free(layer_states);
        }
        for (0..cfg.num_hidden_layers) |li| {
            layer_states[li] = switch (cfg.layer_types[li]) {
                .linear_attention => .{ .linear_attention = try BatchGdnLayerState.init(device, cfg) },
                .full_attention => .{ .full_attention = try QsaLayerState.init(device, cfg, init_kv_cap, kv_precision) },
            };
            built += 1;
        }
        var ple_conv: [2]?Buffer = .{ null, null };
        if (cfg.has_ple) {
            const pbytes = cfg.pleConvStateLen() * cfg.hcDim() * @sizeOf(f32);
            ple_conv[0] = try device.allocShared(pbytes);
        }
        var slot = BatchSlotState{
            .layer_states = layer_states,
            .ple_conv_state = ple_conv,
            .kv_cap = init_kv_cap,
            .active = false,
        };
        @memset(&slot.ple_prev, cfg.eos_token_id);
        return slot;
    }

    fn ensureMtpState(
        self: *BatchSlotState,
        device: *Device,
        cfg: *const Qwen4Config,
        kv_precision: KvPrecision,
    ) MetalError!void {
        if (self.mtp_qsa_state == null) {
            self.mtp_qsa_state = try QsaLayerState.init(device, cfg, self.kv_cap, kv_precision);
        }
        if (self.last_pre_mixer_hyper == null) {
            self.last_pre_mixer_hyper = try device.allocPrivate(cfg.hcDim() * @sizeOf(f32));
        }
        if (self.verify_pre_mixer_hyper == null) {
            self.verify_pre_mixer_hyper = try device.allocPrivate(MAX_VERIFY_TOKENS * cfg.hcDim() * @sizeOf(f32));
        }
    }

    inline fn activeLastHyperSlice(self: *const BatchSlotState, cfg: *const Qwen4Config) BufferSlice {
        if (self.last_hyper_override_row) |r| {
            const row_bytes: u64 = @as(u64, cfg.hcDim()) * @sizeOf(f32);
            return BufferSlice.at(&self.verify_pre_mixer_hyper.?, @as(u64, r) * row_bytes);
        }
        return BufferSlice.whole(&self.last_pre_mixer_hyper.?);
    }

    inline fn curPleConv(self: *BatchSlotState) ?*Buffer {
        if (self.ple_conv_state[self.ple_active]) |*p| return p;
        return null;
    }

    inline fn altPleConv(self: *BatchSlotState) ?*Buffer {
        if (self.ple_conv_state[1 - self.ple_active]) |*p| return p;
        return null;
    }

    fn ensureVerifyState(
        self: *BatchSlotState,
        allocator: std.mem.Allocator,
        device: *Device,
        cfg: *const Qwen4Config,
    ) !void {
        for (self.layer_states) |*st| {
            if (st.* == .linear_attention) {
                try st.linear_attention.ensureAltSsm(device, cfg);
            }
        }
        if (cfg.has_ple and self.ple_conv_state[1] == null) {
            const pbytes = cfg.pleConvStateLen() * cfg.hcDim() * @sizeOf(f32);
            var p1 = try device.allocShared(pbytes);
            errdefer p1.deinit();
            @memset(try p1.asBytesMut(), 0);
            self.ple_conv_state[1] = p1;
        }
        if (self.verify_snap == null) {
            self.verify_snap = try VerifySnapshot.init(allocator, device, cfg, MAX_VERIFY_TOKENS);
        }
    }

    fn reset(self: *BatchSlotState, cfg: *const Qwen4Config) MetalError!void {
        const had_state = (self.pos > 0 or self.mtp_pos > 0 or self.pending_commit_replay != null or self.last_verify_m > 0);
        self.pos = 0;
        self.mtp_pos = 0;
        self.verify_hyper_rows = 0;
        self.last_hyper_override_row = null;
        self.ple_active = 0;
        self.pending_commit_replay = null;
        self.last_verify_m = 0;
        self.last_verify_ping_pong = false;
        if (self.mtp_qsa_state) |*mq| mq.tail_active = 0;
        if (self.verify_snap) |*vs| {
            vs.valid = false;
            vs.ping_pong_m2 = false;
            vs.ping_pong_multi = false;
            vs.cap_active = 0;
        }
        @memset(&self.ple_prev, cfg.eos_token_id);
        if (!had_state) return;
        for (self.layer_states) |*st| {
            switch (st.*) {
                .linear_attention => |*g| try g.reset(),
                .full_attention => |*q| q.tail_active = 0,
            }
        }
        if (self.ple_conv_state[0]) |*p| @memset(try p.asBytesMut(), 0);
        if (self.ple_conv_state[1]) |*p| @memset(try p.asBytesMut(), 0);
    }

    fn deinit(self: *BatchSlotState, allocator: std.mem.Allocator) void {
        if (self.verify_pre_mixer_hyper) |*b| b.deinit();
        if (self.last_pre_mixer_hyper) |*b| b.deinit();
        if (self.mtp_qsa_state) |*mq| mq.deinit();
        if (self.verify_snap) |*vs| vs.deinit();
        if (self.ple_conv_state[1]) |*p| p.deinit();
        if (self.ple_conv_state[0]) |*p| p.deinit();
        for (self.layer_states) |*st| st.deinit();
        allocator.free(self.layer_states);
    }
};

const MtpBatchBuffers = struct {
    prev_hyper: Buffer, // [MAX_BATCH_SLOTS, hc_dim] f32
    cand_part_ids: Buffer, // [MAX_BATCH_SLOTS * COARSE2_STAGE1_CANDS] u32
    cand_part_vals: Buffer, // [MAX_BATCH_SLOTS * COARSE2_STAGE1_CANDS] f32
    cand_ids: Buffer, // [MAX_BATCH_SLOTS * 128] u32
    rescore_vals: Buffer, // [MAX_BATCH_SLOTS * 128] f32
    out_tokens: Buffer, // [MAX_BATCH_SLOTS * 8] u32 shared
    out_probs: Buffer, // [MAX_BATCH_SLOTS * 8] f32 shared
    out_topk_ids: Buffer, // [MAX_BATCH_SLOTS * 8 * MAX_MTP_SPARSE_TOP_K] u32 shared
    out_topk_probs: Buffer, // [MAX_BATCH_SLOTS * 8 * MAX_MTP_SPARSE_TOP_K] f32 shared
    out_topk_lens: Buffer, // [MAX_BATCH_SLOTS * 8] u32 shared

    fn init(device: *Device, hc_dim: usize) MetalError!MtpBatchBuffers {
        var prev_hyper = try device.allocPrivate(MAX_BATCH_SLOTS * hc_dim * @sizeOf(f32));
        errdefer prev_hyper.deinit();
        var cand_part_ids = try device.allocPrivate(MAX_BATCH_SLOTS * metal_kernels.Qwen4KernelLib.COARSE2_STAGE1_CANDS * @sizeOf(u32));
        errdefer cand_part_ids.deinit();
        var cand_part_vals = try device.allocPrivate(MAX_BATCH_SLOTS * metal_kernels.Qwen4KernelLib.COARSE2_STAGE1_CANDS * @sizeOf(f32));
        errdefer cand_part_vals.deinit();
        var cand_ids = try device.allocPrivate(MAX_BATCH_SLOTS * 128 * @sizeOf(u32));
        errdefer cand_ids.deinit();
        var rescore_vals = try device.allocPrivate(MAX_BATCH_SLOTS * 128 * @sizeOf(f32));
        errdefer rescore_vals.deinit();
        var out_tokens = try device.allocShared(MAX_BATCH_SLOTS * 8 * @sizeOf(u32));
        errdefer out_tokens.deinit();
        var out_probs = try device.allocShared(MAX_BATCH_SLOTS * 8 * @sizeOf(f32));
        errdefer out_probs.deinit();
        var out_topk_ids = try device.allocShared(MAX_BATCH_SLOTS * 8 * Qwen4MetalSession.MAX_MTP_SPARSE_TOP_K * @sizeOf(u32));
        errdefer out_topk_ids.deinit();
        var out_topk_probs = try device.allocShared(MAX_BATCH_SLOTS * 8 * Qwen4MetalSession.MAX_MTP_SPARSE_TOP_K * @sizeOf(f32));
        errdefer out_topk_probs.deinit();
        const out_topk_lens = try device.allocShared(MAX_BATCH_SLOTS * 8 * @sizeOf(u32));
        return .{
            .prev_hyper = prev_hyper,
            .cand_part_ids = cand_part_ids,
            .cand_part_vals = cand_part_vals,
            .cand_ids = cand_ids,
            .rescore_vals = rescore_vals,
            .out_tokens = out_tokens,
            .out_probs = out_probs,
            .out_topk_ids = out_topk_ids,
            .out_topk_probs = out_topk_probs,
            .out_topk_lens = out_topk_lens,
        };
    }

    fn deinit(self: *MtpBatchBuffers) void {
        self.out_topk_lens.deinit();
        self.out_topk_probs.deinit();
        self.out_topk_ids.deinit();
        self.out_probs.deinit();
        self.out_tokens.deinit();
        self.rescore_vals.deinit();
        self.cand_ids.deinit();
        self.cand_part_vals.deinit();
        self.cand_part_ids.deinit();
        self.prev_hyper.deinit();
    }
};

const LayerStateView = union(config_mod.LayerType) {
    linear_attention: struct {
        cur_conv: *Buffer,
        next_conv1: *Buffer,
        next_conv2: ?*Buffer,
        cur_ssm: *Buffer,
        alt_ssm: ?*Buffer,
        main_gdn: ?*GdnLayerState = null,
        batch_gdn: ?*BatchGdnLayerState = null,

        inline fn advanceConv(self: *@This()) void {
            if (self.main_gdn) |g| {
                g.conv_active = (g.conv_active + 1) % 3;
            } else if (self.batch_gdn) |bg| {
                bg.conv_active ^= 1;
            }
        }
    },
    full_attention: *QsaLayerState,

    fn fromMain(st: *LayerState) LayerStateView {
        return switch (st.*) {
            .linear_attention => |*g| .{ .linear_attention = .{
                .cur_conv = g.curConv(),
                .next_conv1 = g.nextConv1(),
                .next_conv2 = g.nextConv2(),
                .cur_ssm = g.curSsm(),
                .alt_ssm = g.altSsm(),
                .main_gdn = g,
            } },
            .full_attention => |*q| .{ .full_attention = q },
        };
    }

    fn fromBatch(st: *BatchLayerState) LayerStateView {
        return switch (st.*) {
            .linear_attention => |*g| .{ .linear_attention = .{
                .cur_conv = g.curConv(),
                .next_conv1 = g.nextConv1(),
                .next_conv2 = null,
                .cur_ssm = g.curSsm(),
                .alt_ssm = null,
                .batch_gdn = g,
            } },
            .full_attention => |*q| .{ .full_attention = q },
        };
    }
};

const VerifySnapshot = struct {
    allocator: std.mem.Allocator,
    num_gdn: usize,
    num_qsa: usize,
    layer_to_gdn: []?usize,
    layer_to_qsa: []?usize,
    capture_qkv_in: []Buffer, // [max_verify, conv_dim] f32
    // Double-buffered (sk, delta, decay) so fused in-register pending SSM replay on step N+1
    // can read slot `1 - cap_active` while step N+1 writes its own captures to `cap_active`!
    capture_sk: [2][]Buffer, // 2 x [max_verify, n_k, dk] f32
    capture_delta: [2][]Buffer, // 2 x [max_verify, n_v, dv] f32
    capture_decay: [2][]Buffer, // 2 x [max_verify, n_v] f32
    capture_idx_raw_k: []Buffer, // [max_verify, idx_hd] f16 per QSA layer
    cap_active: u1 = 0,
    capture_ple_conv_in: ?Buffer = null,
    saved_ple_prev: [config_mod.MAX_NGRAM_SIZE]u32 = @splat(0),
    verify_tokens: [MAX_VERIFY_TOKENS]u32 = @splat(0),
    saved_pos: usize = 0,
    last_verify_m: usize = 0,
    valid: bool = false,
    ping_pong_m2: bool = false,
    ping_pong_multi: bool = false,

    fn init(allocator: std.mem.Allocator, device: *Device, cfg: *const Qwen4Config, max_verify: usize) !VerifySnapshot {
        const map = try allocator.alloc(?usize, cfg.num_hidden_layers);
        errdefer allocator.free(map);
        const qsa_map = try allocator.alloc(?usize, cfg.num_hidden_layers);
        errdefer allocator.free(qsa_map);
        var num_gdn: usize = 0;
        var num_qsa: usize = 0;
        for (cfg.layer_types, 0..) |lt, li| {
            if (lt == .linear_attention) {
                map[li] = num_gdn;
                qsa_map[li] = null;
                num_gdn += 1;
            } else {
                map[li] = null;
                qsa_map[li] = num_qsa;
                num_qsa += 1;
            }
        }

        const cap_qkv_in = try allocator.alloc(Buffer, num_gdn);
        errdefer allocator.free(cap_qkv_in);
        const cap_sk0 = try allocator.alloc(Buffer, num_gdn);
        errdefer allocator.free(cap_sk0);
        const cap_sk1 = try allocator.alloc(Buffer, num_gdn);
        errdefer allocator.free(cap_sk1);
        const cap_delta0 = try allocator.alloc(Buffer, num_gdn);
        errdefer allocator.free(cap_delta0);
        const cap_delta1 = try allocator.alloc(Buffer, num_gdn);
        errdefer allocator.free(cap_delta1);
        const cap_decay0 = try allocator.alloc(Buffer, num_gdn);
        errdefer allocator.free(cap_decay0);
        const cap_decay1 = try allocator.alloc(Buffer, num_gdn);
        errdefer allocator.free(cap_decay1);
        const cap_idx_rk = try allocator.alloc(Buffer, num_qsa);
        errdefer allocator.free(cap_idx_rk);

        var built: usize = 0;
        var built_qsa: usize = 0;
        errdefer {
            for (0..built_qsa) |i| cap_idx_rk[i].deinit();
            for (0..built) |i| {
                cap_decay1[i].deinit();
                cap_decay0[i].deinit();
                cap_delta1[i].deinit();
                cap_delta0[i].deinit();
                cap_sk1[i].deinit();
                cap_sk0[i].deinit();
                cap_qkv_in[i].deinit();
            }
        }

        const qkv_bytes = max_verify * cfg.gdnConvDim() * @sizeOf(f32);
        const sk_bytes = max_verify * cfg.gdnKeyDim() * @sizeOf(f32);
        const delta_bytes = max_verify * cfg.gdnValueDim() * @sizeOf(f32);
        const decay_bytes = max_verify * cfg.linear_num_value_heads * @sizeOf(f32);
        const idx_rk_bytes = max_verify * cfg.indexer_head_dim * @sizeOf(f16);

        for (0..num_gdn) |i| {
            cap_qkv_in[i] = try device.allocPrivate(qkv_bytes);
            errdefer cap_qkv_in[i].deinit();
            cap_sk0[i] = try device.allocPrivate(sk_bytes);
            errdefer cap_sk0[i].deinit();
            cap_sk1[i] = try device.allocPrivate(sk_bytes);
            errdefer cap_sk1[i].deinit();
            cap_delta0[i] = try device.allocPrivate(delta_bytes);
            errdefer cap_delta0[i].deinit();
            cap_delta1[i] = try device.allocPrivate(delta_bytes);
            errdefer cap_delta1[i].deinit();
            cap_decay0[i] = try device.allocPrivate(decay_bytes);
            errdefer cap_decay0[i].deinit();
            cap_decay1[i] = try device.allocPrivate(decay_bytes);
            built += 1;
        }
        for (0..num_qsa) |i| {
            cap_idx_rk[i] = try device.allocPrivate(idx_rk_bytes);
            built_qsa += 1;
        }

        var cap_ple_in: ?Buffer = null;
        if (cfg.has_ple) {
            cap_ple_in = try device.allocPrivate(max_verify * cfg.hcDim() * @sizeOf(f32));
        }

        return .{
            .allocator = allocator,
            .num_gdn = num_gdn,
            .num_qsa = num_qsa,
            .layer_to_gdn = map,
            .layer_to_qsa = qsa_map,
            .capture_qkv_in = cap_qkv_in,
            .capture_sk = .{ cap_sk0, cap_sk1 },
            .capture_delta = .{ cap_delta0, cap_delta1 },
            .capture_decay = .{ cap_decay0, cap_decay1 },
            .capture_idx_raw_k = cap_idx_rk,
            .cap_active = 0,
            .capture_ple_conv_in = cap_ple_in,
        };
    }

    fn deinit(self: *VerifySnapshot) void {
        if (self.capture_ple_conv_in) |*b| b.deinit();
        for (0..self.num_qsa) |i| self.capture_idx_raw_k[i].deinit();
        for (0..self.num_gdn) |i| {
            self.capture_decay[1][i].deinit();
            self.capture_decay[0][i].deinit();
            self.capture_delta[1][i].deinit();
            self.capture_delta[0][i].deinit();
            self.capture_sk[1][i].deinit();
            self.capture_sk[0][i].deinit();
            self.capture_qkv_in[i].deinit();
        }
        self.allocator.free(self.capture_idx_raw_k);
        self.allocator.free(self.capture_decay[1]);
        self.allocator.free(self.capture_decay[0]);
        self.allocator.free(self.capture_delta[1]);
        self.allocator.free(self.capture_delta[0]);
        self.allocator.free(self.capture_sk[1]);
        self.allocator.free(self.capture_sk[0]);
        self.allocator.free(self.capture_qkv_in);
        self.allocator.free(self.layer_to_qsa);
        self.allocator.free(self.layer_to_gdn);
    }
};

const QsaKvSnapshot = struct {
    kv_precision: KvPrecision,
    saved_len: usize,
    used_blks: usize,
    k_cache: Buffer, // compact [n_kv, saved_len, hd] f32 or i8
    v_cache: Buffer,
    k_scales: ?Buffer = null, // compact [n_kv, saved_len, n_groups] f16
    v_scales: ?Buffer = null,
    idx_block_k: ?Buffer = null, // [used_blks, idx_hd] f16
    total_bytes: u64,

    fn byteCost(cfg: *const Qwen4Config, saved_len: usize, kv_precision: KvPrecision) u64 {
        if (saved_len == 0) return 0;
        const elem_bytes: u64 = if (kv_precision == .i8) 1 else @sizeOf(f32);
        var bytes: u64 = 2 * @as(u64, cfg.num_key_value_heads) * @as(u64, saved_len) * @as(u64, cfg.head_dim) * elem_bytes;
        if (kv_precision == .i8) {
            const n_groups: u64 = @intCast((cfg.head_dim + 63) / 64);
            bytes += 2 * @as(u64, cfg.num_key_value_heads) * @as(u64, saved_len) * n_groups * @sizeOf(f16);
        }
        const used_blks: u64 = @intCast(saved_len / cfg.indexer_compress_ratio);
        if (used_blks > 0) {
            bytes += used_blks * @as(u64, cfg.indexer_head_dim) * @sizeOf(f16);
        }
        return bytes;
    }

    fn init(device: *Device, cfg: *const Qwen4Config, saved_len: usize, kv_precision: KvPrecision) MetalError!QsaKvSnapshot {
        const elem_bytes: usize = if (kv_precision == .i8) 1 else @sizeOf(f32);
        const kv_bytes = cfg.num_key_value_heads * saved_len * cfg.head_dim * elem_bytes;
        var kc = try device.allocPrivateTransient(kv_bytes);
        errdefer kc.deinit();
        var vc = try device.allocPrivateTransient(kv_bytes);
        errdefer vc.deinit();

        var ks: ?Buffer = null;
        errdefer if (ks) |*b| b.deinit();
        var vs: ?Buffer = null;
        errdefer if (vs) |*b| b.deinit();
        if (kv_precision == .i8) {
            const n_groups: usize = (cfg.head_dim + 63) / 64;
            const sc_bytes = cfg.num_key_value_heads * saved_len * n_groups * @sizeOf(f16);
            ks = try device.allocPrivateTransient(sc_bytes);
            vs = try device.allocPrivateTransient(sc_bytes);
        }

        const used_blks = saved_len / cfg.indexer_compress_ratio;
        var bk: ?Buffer = null;
        if (used_blks > 0) {
            bk = try device.allocPrivateTransient(used_blks * cfg.indexer_head_dim * @sizeOf(f16));
        }

        return .{
            .kv_precision = kv_precision,
            .saved_len = saved_len,
            .used_blks = used_blks,
            .k_cache = kc,
            .v_cache = vc,
            .k_scales = ks,
            .v_scales = vs,
            .idx_block_k = bk,
            .total_bytes = byteCost(cfg, saved_len, kv_precision),
        };
    }

    fn copyFromQsaState(
        self: *const QsaKvSnapshot,
        blit: *metal.BlitEncoder,
        cfg: *const Qwen4Config,
        src: *const QsaLayerState,
    ) MetalError!void {
        if (self.saved_len == 0) return;
        const elem_bytes: u64 = if (self.kv_precision == .i8) 1 else @sizeOf(f32);
        const row_bytes: u64 = @as(u64, self.saved_len) * @as(u64, cfg.head_dim) * elem_bytes;
        const src_head_stride: u64 = @as(u64, src.padded_seq) * @as(u64, cfg.head_dim) * elem_bytes;
        const dst_head_stride: u64 = row_bytes;
        const n_groups: u64 = @intCast((cfg.head_dim + 63) / 64);

        for (0..cfg.num_key_value_heads) |h| {
            const src_off = @as(u64, h) * src_head_stride;
            const dst_off = @as(u64, h) * dst_head_stride;
            try blit.copy(&src.k_cache, src_off, &self.k_cache, dst_off, row_bytes);
            try blit.copy(&src.v_cache, src_off, &self.v_cache, dst_off, row_bytes);
            if (self.kv_precision == .i8) {
                const sc_bytes: u64 = @as(u64, self.saved_len) * n_groups * @sizeOf(f16);
                const src_sc_off: u64 = @as(u64, h) * @as(u64, src.padded_seq) * n_groups * @sizeOf(f16);
                const dst_sc_off: u64 = @as(u64, h) * sc_bytes;
                try blit.copy(&src.k_scales.?, src_sc_off, &self.k_scales.?, dst_sc_off, sc_bytes);
                try blit.copy(&src.v_scales.?, src_sc_off, &self.v_scales.?, dst_sc_off, sc_bytes);
            }
        }
        if (self.idx_block_k) |*dst_bk| {
            const bk_bytes: u64 = @as(u64, self.used_blks) * @as(u64, cfg.indexer_head_dim) * @sizeOf(f16);
            try blit.copy(&src.idx_block_k, 0, dst_bk, 0, bk_bytes);
        }
    }

    fn copyToQsaState(
        self: *const QsaKvSnapshot,
        blit: *metal.BlitEncoder,
        cfg: *const Qwen4Config,
        dst: *const QsaLayerState,
    ) MetalError!void {
        if (self.saved_len == 0) return;
        const elem_bytes: u64 = if (self.kv_precision == .i8) 1 else @sizeOf(f32);
        const row_bytes: u64 = @as(u64, self.saved_len) * @as(u64, cfg.head_dim) * elem_bytes;
        const src_head_stride: u64 = row_bytes;
        const dst_head_stride: u64 = @as(u64, dst.padded_seq) * @as(u64, cfg.head_dim) * elem_bytes;
        const n_groups: u64 = @intCast((cfg.head_dim + 63) / 64);

        for (0..cfg.num_key_value_heads) |h| {
            const src_off = @as(u64, h) * src_head_stride;
            const dst_off = @as(u64, h) * dst_head_stride;
            try blit.copy(&self.k_cache, src_off, &dst.k_cache, dst_off, row_bytes);
            try blit.copy(&self.v_cache, src_off, &dst.v_cache, dst_off, row_bytes);
            if (self.kv_precision == .i8) {
                const sc_bytes: u64 = @as(u64, self.saved_len) * n_groups * @sizeOf(f16);
                const src_sc_off: u64 = @as(u64, h) * sc_bytes;
                const dst_sc_off: u64 = @as(u64, h) * @as(u64, dst.padded_seq) * n_groups * @sizeOf(f16);
                try blit.copy(&self.k_scales.?, src_sc_off, &dst.k_scales.?, dst_sc_off, sc_bytes);
                try blit.copy(&self.v_scales.?, src_sc_off, &dst.v_scales.?, dst_sc_off, sc_bytes);
            }
        }
        if (self.idx_block_k) |*src_bk| {
            const bk_bytes: u64 = @as(u64, self.used_blks) * @as(u64, cfg.indexer_head_dim) * @sizeOf(f16);
            try blit.copy(src_bk, 0, &dst.idx_block_k, 0, bk_bytes);
        }
    }

    fn deinit(self: *QsaKvSnapshot) void {
        if (self.idx_block_k) |*b| b.deinit();
        if (self.v_scales) |*b| b.deinit();
        if (self.k_scales) |*b| b.deinit();
        self.v_cache.deinit();
        self.k_cache.deinit();
    }
};

const PrefixCheckpoint = struct {
    saved_conv: []Buffer,
    saved_ssm: []Buffer,
    saved_idx_raw_k_tail: []Buffer,
    saved_qsa_kv: ?[]QsaKvSnapshot = null,
    saved_mtp_qsa_kv: ?QsaKvSnapshot = null,
    saved_mtp_idx_raw_k_tail: ?Buffer = null,
    saved_last_hyper: ?Buffer = null,
    saved_ple_conv: ?Buffer = null,
    saved_ple_prev: [config_mod.MAX_NGRAM_SIZE]u32 = @splat(0),
    saved_pos: usize = 0,
    saved_mtp_pos: usize = 0,
    saved_mrope_pos_offset: i64 = 0,
    qsa_kv_bytes: u64 = 0,
    has_qsa_kv: bool = false,
    valid: bool = false,

    fn freeQsaKv(self: *PrefixCheckpoint, allocator: std.mem.Allocator) void {
        if (self.saved_mtp_qsa_kv) |*mq| {
            mq.deinit();
            self.saved_mtp_qsa_kv = null;
        }
        if (self.saved_qsa_kv) |snaps| {
            for (snaps) |*s| s.deinit();
            allocator.free(snaps);
            self.saved_qsa_kv = null;
        }
        self.qsa_kv_bytes = 0;
        self.has_qsa_kv = false;
    }

    fn init(allocator: std.mem.Allocator, device: *Device, cfg: *const Qwen4Config, num_gdn: usize, has_mtp: bool) !PrefixCheckpoint {
        const num_qsa = cfg.numFullAttnLayers();
        const sc = try allocator.alloc(Buffer, num_gdn);
        errdefer allocator.free(sc);
        const ss = try allocator.alloc(Buffer, num_gdn);
        errdefer allocator.free(ss);
        const stail = try allocator.alloc(Buffer, num_qsa);
        errdefer allocator.free(stail);
        var built: usize = 0;
        var built_qsa: usize = 0;
        errdefer {
            for (0..built_qsa) |i| stail[i].deinit();
            for (0..built) |i| {
                ss[i].deinit();
                sc[i].deinit();
            }
        }
        const conv_bytes = cfg.linear_conv_kernel_dim * cfg.gdnConvDim() * @sizeOf(f32);
        const ssm_bytes = cfg.linear_num_value_heads * cfg.linear_key_head_dim * cfg.linear_value_head_dim * @sizeOf(f32);
        const tail_bytes = @max(@as(usize, 1), cfg.indexer_compress_ratio -| 1) * cfg.indexer_head_dim * @sizeOf(f16);
        for (0..num_gdn) |i| {
            sc[i] = try device.allocPrivateTransient(conv_bytes);
            errdefer sc[i].deinit();
            ss[i] = try device.allocPrivateTransient(ssm_bytes);
            built += 1;
        }
        for (0..num_qsa) |i| {
            stail[i] = try device.allocPrivateTransient(tail_bytes);
            built_qsa += 1;
        }
        var smtp_tail: ?Buffer = null;
        errdefer if (smtp_tail) |*b| b.deinit();
        if (has_mtp) {
            smtp_tail = try device.allocPrivateTransient(tail_bytes);
        }
        var slh: ?Buffer = null;
        errdefer if (slh) |*b| b.deinit();
        if (has_mtp) {
            slh = try device.allocPrivateTransient(cfg.hcDim() * @sizeOf(f32));
        }
        var sp: ?Buffer = null;
        if (cfg.has_ple) {
            sp = try device.allocPrivateTransient(cfg.pleConvStateLen() * cfg.hcDim() * @sizeOf(f32));
        }
        return .{
            .saved_conv = sc,
            .saved_ssm = ss,
            .saved_idx_raw_k_tail = stail,
            .saved_mtp_idx_raw_k_tail = smtp_tail,
            .saved_last_hyper = slh,
            .saved_ple_conv = sp,
        };
    }

    fn deinit(self: *PrefixCheckpoint, allocator: std.mem.Allocator) void {
        self.freeQsaKv(allocator);
        if (self.saved_ple_conv) |*b| b.deinit();
        if (self.saved_last_hyper) |*b| b.deinit();
        if (self.saved_mtp_idx_raw_k_tail) |*b| b.deinit();
        for (self.saved_idx_raw_k_tail) |*b| b.deinit();
        for (self.saved_ssm) |*b| b.deinit();
        for (self.saved_conv) |*b| b.deinit();
        allocator.free(self.saved_idx_raw_k_tail);
        allocator.free(self.saved_ssm);
        allocator.free(self.saved_conv);
    }
};

const PendingCommitReplay = struct {
    accepted_count: usize,
    cap_slot: u1 = 0,
    saved_pos: usize = 0,
};

pub const MAX_GPU_PENALTY_BASE: usize = 8192;
pub const MAX_GPU_PENALTY_DRAFT: usize = 256;

pub const VerifyPenaltySpec = struct {
    base_entries: []const metal_kernels.PenEntry,
    draft_entries: []const metal_kernels.DraftPenEntry,
    rep_penalty: f32,
    pres_penalty: f32,
    freq_penalty: f32,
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
};

pub const MtpDraftStepGreedyResult = struct {
    token_id: u32,
    prob: f32,
};

pub const MtpDraftStepTopKResult = struct {
    ids: []const u32,
    vals: []const f32,
    flags: []const u32,
    top_k: usize,
};

const PostVerifyOp = union(enum) {
    none,
    argmax,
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

const VerifyTopKBuffers = struct {
    m_cap: usize,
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

    fn init(device: *Device, m_cap: usize) MetalError!VerifyTopKBuffers {
        const splits = metal_kernels.TOPK_SPLITV_SPLITS;
        const max_k = metal_kernels.TOPK_SPLITV_MAX_K;
        var part_ids = try device.allocPrivate(m_cap * splits * max_k * @sizeOf(u32));
        errdefer part_ids.deinit();
        var part_vals = try device.allocPrivate(m_cap * splits * max_k * @sizeOf(f32));
        errdefer part_vals.deinit();
        var part_flags = try device.allocPrivate(m_cap * splits * @sizeOf(u32));
        errdefer part_flags.deinit();
        var part_max = try device.allocPrivate(m_cap * splits * @sizeOf(f32));
        errdefer part_max.deinit();
        var part_sum_exp = try device.allocPrivate(m_cap * splits * @sizeOf(f32));
        errdefer part_sum_exp.deinit();
        var out_ids = try device.allocShared(m_cap * max_k * @sizeOf(u32));
        errdefer out_ids.deinit();
        var out_vals = try device.allocShared(m_cap * max_k * @sizeOf(f32));
        errdefer out_vals.deinit();
        var out_flags = try device.allocShared(m_cap * @sizeOf(u32));
        errdefer out_flags.deinit();
        var out_sum_exp = try device.allocShared(m_cap * @sizeOf(f32));
        errdefer out_sum_exp.deinit();
        var pen_base = try device.allocShared(MAX_GPU_PENALTY_BASE * @sizeOf(metal_kernels.PenEntry));
        errdefer pen_base.deinit();
        const pen_draft = try device.allocShared(MAX_GPU_PENALTY_DRAFT * @sizeOf(metal_kernels.DraftPenEntry));
        return .{
            .m_cap = m_cap,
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

pub const Qwen4MetalSession = struct {
    allocator: std.mem.Allocator,
    device: *Device,
    qwen4_kernels: *const Qwen4KernelLib,
    qwen38_kernels: *const Qwen38KernelLib,
    fast_kernels: Qwen38FastKernelLib,
    int8_kernels: Int8KernelLib,
    turbonax_kgdag_rt: ?turbonax_kgdag.TurboNaxKgdagRuntime = null,
    owns_fast_kernels: bool = true,
    owns_int8_kernels: bool = true,
    weights: *const Qwen4MetalWeights,
    scfg: Qwen4SessionConfig,

    pos: usize = 0,
    mtp_pos: usize = 0,
    mtp_enabled: bool = false,
    kv_cap: usize = 0,
    initial_kv_cap: usize = 0,
    idx_scores_max_blocks: usize = 0,
    idx_scores_tile_rows: usize = 0,
    mrope_pos_offset: i64 = 0,
    ple_prev: [config_mod.MAX_NGRAM_SIZE]u32 = @splat(0),

    layer_states: []LayerState,
    batch_slots: [MAX_BATCH_SLOTS]?BatchSlotState = @splat(null),
    ple_conv_state: ?[2]Buffer = null, // double-buffered [state_len, hc_dim] f32 for zero-blit M=2 ping-pong
    ple_active: u1 = 0,
    mtp_qsa_state: ?QsaLayerState = null,
    last_pre_mixer_hyper: ?Buffer = null, // [hc_dim] f32 (allocated only when weights.mtp != null)
    verify_pre_mixer_hyper: ?Buffer = null, // [max_verify, hc_dim] f32 (allocated only when weights.mtp != null)
    last_hyper_override_row0: bool = false, // true after O(1) ping-pong restoreStateTo(1)
    verify_hyper_rows: usize = 0, // contiguous committed rows valid in `verify_pre_mixer_hyper` (zero-blit MTP handoff)
    final_hyper_f32: Buffer, // [hc_dim] f32 scratch for final FP16->FP32 hc_mixer row

    // Scratch buffers sized for `max_batch = @max(max_prefill_chunk, max_verify_tokens)`
    max_batch: usize,
    tok_bufs: [2]Buffer, // double-buffered [max_batch] u32 shared for async pipelined prefill
    tok_buf_idx: u1 = 0,
    in_flight_prefill_cmd: ?metal.CommandBuffer = null,
    in_flight_is_mtp_ingest: bool = false,
    hyper_buf: Buffer, // [max_batch, hc_dim] f32
    hc_normed: Buffer, // [max_batch, hc_dim] f32
    hc_down: Buffer, // [max_batch, hc_lowrank + hc_count] f32
    hc_low: Buffer, // [max_batch, hc_lowrank] f32
    hc_inject: Buffer, // [max_batch, hc_count] f32
    hc_up: Buffer, // [max_batch, hc_dim] f32
    mixed_buf: Buffer, // [max_batch, D] f32
    sub_out: Buffer, // [max_batch, D] f32

    // Shared HINT8-PC activation rotation / W8A8 NAX quantization scratch
    x_rot_buf: Buffer, // [rot_rows, max_k_lin] f32
    x_i8_buf: Buffer, // [padded_rows, max_k_lin] i8
    x_scales_buf: Buffer, // [max_rows] f32 (per-row HINT8-PC)

    // Lazy multimodal upload buffers (only allocated if `prefillMultimodal` is invoked)
    mm_pos_thw_buf: ?Buffer = null, // [3 * expanded_len] u32 shared
    mm_img_slots_buf: ?Buffer = null, // [expanded_len] i32 shared
    mm_img_embeds_buf: ?Buffer = null, // [total_img_tokens, D] f32 shared

    // PLE scratch (double-buffered `ple_emb_buf` for async CPU/GPU prefill overlap!)
    ple_emb_buf: ?[2]Buffer = null, // 2 x [max_batch, ple_embed_dim] f32 shared
    ple_row_ids_bufs: ?[2]Buffer = null, // 2 x [max_batch * ngram_heads] u32 shared for zero-copy GPU PLE gather
    ple_emb_idx: u1 = 0,
    ple_key_raw: ?Buffer = null, // [max_batch, hc_dim] f32
    ple_key_norm: ?Buffer = null,
    ple_query_norm: ?Buffer = null,
    ple_value: ?Buffer = null, // [max_batch, D] f32
    ple_gated: ?Buffer = null, // [max_batch, hc_dim] f32
    ple_conv_in: ?Buffer = null, // [max_batch, hc_dim] f32

    // GDN scratch
    gdn_qkv: Buffer, // [max_batch, conv_dim] f32
    gdn_qkv_conv: Buffer, // [max_batch, conv_dim] f32
    gdn_z: Buffer, // [max_batch, val_dim] f32
    gdn_a: Buffer, // [max_batch, n_v] f32
    gdn_b: Buffer, // [max_batch, n_v] f32
    gdn_out: Buffer, // [max_batch, val_dim] f32

    // QSA scratch
    q_gate_buf: Buffer, // [max_batch, 2 * q_dim] f32
    q_buf: Buffer, // [max_batch, q_dim] f32
    gate_buf: Buffer, // [max_batch, q_dim] f32
    k_buf: Buffer, // [max_batch, kv_dim] f32
    v_buf: Buffer, // [max_batch, kv_dim] f32
    attn_out: Buffer, // [max_batch, q_dim] f32
    idx_qk_buf: Buffer, // [max_batch, (idx_nh+1)*idx_hd] f32
    idx_q_buf: Buffer, // [max_batch, idx_nh*idx_hd] f32
    idx_raw_k_scratch: Buffer, // [MAX_BATCH_SLOTS * compress_ratio + max_batch, idx_hd] f16
    idx_scores_buf: Buffer, // [idx_scores_tile_rows, max_blocks] f32
    idx_sel_buf: Buffer, // [max_batch, block_topk + 1] u32
    idx_num_sel_buf: Buffer, // [max_batch] u32
    qsa_union_blks: Buffer, // [ceil(max_batch / bq) + MAX_BATCH_SLOTS, bq * max_sel] u32 packed (qmask << 28) | blk
    qsa_union_counts: Buffer, // [ceil(max_batch / bq) + MAX_BATCH_SLOTS] u32
    qsa_topk_part_blks: Buffer, // [QSA_TOPK_MULTI_MAX_M, QSA_TOPK_MULTI_SPLITS, block_topk] u32
    qsa_topk_part_scores: Buffer, // [QSA_TOPK_MULTI_MAX_M, QSA_TOPK_MULTI_SPLITS, block_topk] f32
    qsa_topk_part_counts: Buffer, // [QSA_TOPK_MULTI_MAX_M, QSA_TOPK_MULTI_SPLITS] u32
    sdpa_partial_out: Buffer, // [max_batch_or_splits, n_heads, hd] f32
    sdpa_partial_ml: Buffer,

    // MoE scratch (decode pre-rotated + W8A8 NAX grouped prefill)
    moe_router_logits: Buffer, // [max_batch, num_experts] f32
    moe_topk_idx: Buffer, // [max_batch, top_k] u32
    moe_topk_w: Buffer, // [max_batch, top_k] f32
    moe_sh_gate: Buffer, // [max_batch] f32
    moe_act: Buffer, // [max_batch * top_k, moe_ff] f32
    moe_act_rot: Buffer, // [moe_rot_rows, moe_ff] f32
    moe_sh_act: Buffer, // [max_batch, shared_ff] f32
    moe_sh_up_tmp: Buffer, // [max_batch, shared_ff] f32
    moe_sh_act_rot: Buffer, // [min(max_batch, 8), shared_ff] f32
    moe_sh_act_i8: Buffer, // [align16(max_batch), shared_ff] i8
    moe_sh_act_scales: Buffer, // [max_batch] f32 (per-row HINT8-PC)
    moe_exp_offsets: Buffer, // [max(num_experts + 2, 1 + 8 * top_k)] u32
    moe_bucket_part_counts: Buffer, // [MOE_BUCKET_MULTI_GROUPS * num_experts] u32 for multi-TG bucket sort
    moe_worklist: Buffer, // [(max_batch * top_k)/32 + num_experts + 1] uint2
    moe_sorted_slots: Buffer, // max(max_batch * top_k * u32, 8 * top_k * u64) for sorted slots / dedup masks
    moe_slot_to_sorted: Buffer, // [max_batch * top_k] u32
    moe_sorted_x_i8: Buffer, // [max_batch * top_k + 32, D] i8
    moe_sorted_x_scales: Buffer, // [max_batch * top_k + 32] f32 (per-row HINT8-PC)
    moe_sorted_act_i8: Buffer, // [max_batch * top_k + 32, moe_ff] i8
    moe_sorted_act_scales: Buffer, // [max_batch * top_k + 32] f32 (per-row HINT8-PC)
    moe_sorted_down: Buffer, // [max_batch * top_k, D] f16!
    moe_sh_down: Buffer, // [max_batch, D] f32

    // Output logits & GPU argmax / top-K readback
    logits_buf: Buffer, // [1, V] f32 shared
    verify_logits_buf: ?Buffer = null, // [max_verify, V] f32 shared
    argmax_buf: Buffer, // [MAX_VERIFY_TOKENS] u32 shared (up to 16 verify rows)
    argmax_prob_buf: Buffer, // [MAX_VERIFY_TOKENS] f32 shared (Split-V argmax+prob for MTP)
    argmax_part_vals: Buffer, // [MAX_VERIFY_TOKENS * ARGMAX_SPLITV_SPLITS] f32 private
    argmax_part_ids: Buffer, // [MAX_VERIFY_TOKENS * ARGMAX_SPLITV_SPLITS] u32 private
    argmax_part_sums: Buffer, // [MAX_VERIFY_TOKENS * ARGMAX_SPLITV_SPLITS] f32 private
    verify_topk_bufs: ?VerifyTopKBuffers = null,

    // Opt-in 2-stage coarse-2 target lm_head argmax cache & scratch (allocated ONLY when `fast_coarse2_lm_head_argmax == true`)
    coarse2_target_w: ?Buffer = null,
    coarse2_target_sb: ?Buffer = null,
    coarse2_part_ids: ?Buffer = null,
    coarse2_part_vals: ?Buffer = null,
    coarse2_cand_ids: ?Buffer = null,
    coarse2_rescore_vals: ?Buffer = null,
    coarse2_x_c2_f16: ?Buffer = null,

    // Optional MTP scratch (allocated ONLY when `weights.mtp != null`)
    mtp_emb_buf: ?Buffer = null, // [max_batch, D] f32
    mtp_norm_emb: ?Buffer = null, // [max_batch, D] f32
    mtp_fc_emb: ?Buffer = null, // [max_batch, D] f32
    mtp_fc_hid: ?Buffer = null, // [max_batch, hc_dim] f32
    mtp_prev_hyper: ?Buffer = null, // [hc_dim] f32
    mtp_in_hyper: ?Buffer = null, // [max_batch, hc_dim] f32
    mtp_cand_ids: ?Buffer = null, // [TOPK_SPLITV_MAX_K] u32 for coarse2 -> exact HINT8 rescore
    mtp_rescore_vals: ?Buffer = null, // [TOPK_SPLITV_MAX_K] f32 for coarse2 -> exact HINT8 rescore
    mtp_cand_part_ids: ?Buffer = null, // [COARSE2_STAGE1_CANDS] u32 for fused coarse2 stage1
    mtp_cand_part_vals: ?Buffer = null, // [COARSE2_STAGE1_CANDS] f32 for fused coarse2 stage1
    mtp_multi_out_tokens: ?Buffer = null, // [8] u32 shared
    mtp_multi_out_probs: ?Buffer = null, // [8] f32 shared
    mtp_multi_topk_ids: ?Buffer = null, // [8 * 32] u32 shared
    mtp_multi_topk_probs: ?Buffer = null, // [8 * 32] f32 shared
    mtp_multi_topk_lens: ?Buffer = null, // [8] u32 shared
    mtp_ctrl_buf: ?Buffer = null, // [8] u32 shared (stop_flag, executed_steps, cum_prob_bits, max_k, cum_acc_bits, chain_decay_bits, ...)
    mtp_indirect_args: ?Buffer = null, // [7 * MTP_INDIRECT_SLOTS_PER_STEP * 4] u32 shared
    mtp_batch_bufs: ?MtpBatchBuffers = null, // Lazy batched MTP-N scratch (allocated only on continuous batch MTP)
    mtp_draft_vocab_window: qwen38.dflash2.DFlash2DraftVocabWindow = .full,
    mtp_emp_step_acc: f32 = 0.0,

    // Speculative & prefix state
    verify_snap: ?VerifySnapshot = null,
    pending_commit_replay: ?PendingCommitReplay = null,
    prefix_ckpts: [MAX_PREFIX_CHECKPOINTS]?PrefixCheckpoint = @splat(null),
    prefix_kv_budget_bytes: u64 = 0,
    argmax_cap: usize = 0,

    // DFlash-2 hidden-state tap capture (lazily allocated via `setHiddenTapLayers`)
    // Captures `self.mixed_buf` right after `next_layer.attn_hc` (`tap_next_layer_hc == true`)
    // — NEVER `hyper_buf.mean()`!
    tap_hidden_buf: ?Buffer = null, // private [max_batch, num_taps * D] f32
    tap_buf_num_taps: usize = 0,
    tap_layers: [MAX_TAP_LAYERS]u16 = @splat(0),
    num_tap_layers: usize = 0,
    tap_last_rows: usize = 0,
    tap_next_layer_hc: bool = true,

    pub fn init(
        allocator: std.mem.Allocator,
        device: *Device,
        qwen4_kernels: *const Qwen4KernelLib,
        qwen38_kernels: *const Qwen38KernelLib,
        weights: *const Qwen4MetalWeights,
        scfg: Qwen4SessionConfig,
    ) !Qwen4MetalSession {
        const cfg = &weights.config;
        const max_batch = @max(@as(usize, 1), @max(scfg.max_prefill_chunk, scfg.max_verify_tokens));
        const d = cfg.hidden_size;
        const hc = cfg.hc_count;
        const hc_dim = cfg.hcDim();

        const owns_fast_kernels = scfg.borrowed_fast_kernels == null;
        var fast_kernels = if (scfg.borrowed_fast_kernels) |fk| fk.* else try Qwen38FastKernelLib.init(device);
        errdefer if (owns_fast_kernels) fast_kernels.deinit();

        const owns_int8_kernels = scfg.borrowed_int8_kernels == null;
        var int8_kernels = if (scfg.borrowed_int8_kernels) |ik| ik.* else try Int8KernelLib.init(device);
        errdefer if (owns_int8_kernels) int8_kernels.deinit();

        const init_raw = @min(scfg.max_seq, scfg.initial_kv_cap orelse INITIAL_QSA_KV_CAP);
        const init_kv_cap = @max(@as(usize, 32), ((init_raw + 31) / 32) * 32);

        const layer_states = try allocator.alloc(LayerState, cfg.num_hidden_layers);
        var built: usize = 0;
        errdefer {
            for (0..built) |i| layer_states[i].deinit();
            allocator.free(layer_states);
        }
        for (0..cfg.num_hidden_layers) |li| {
            layer_states[li] = switch (cfg.layer_types[li]) {
                .linear_attention => .{ .linear_attention = try GdnLayerState.init(device, cfg) },
                .full_attention => .{ .full_attention = try QsaLayerState.init(device, cfg, init_kv_cap, scfg.kv_precision) },
            };
            built += 1;
        }

        var ple_conv_state: ?[2]Buffer = null;
        errdefer if (ple_conv_state) |*arr| {
            arr[1].deinit();
            arr[0].deinit();
        };
        if (cfg.has_ple) {
            const pbytes = cfg.pleConvStateLen() * hc_dim * @sizeOf(f32);
            var p0 = try device.allocShared(pbytes);
            errdefer p0.deinit();
            const p1 = try device.allocShared(pbytes);
            ple_conv_state = .{ p0, p1 };
        }

        var mtp_qsa_state: ?QsaLayerState = null;
        errdefer if (mtp_qsa_state) |*q| q.deinit();
        var last_pre_mixer_hyper: ?Buffer = null;
        errdefer if (last_pre_mixer_hyper) |*b| b.deinit();
        if (weights.mtp != null) {
            mtp_qsa_state = try QsaLayerState.init(device, cfg, init_kv_cap, scfg.kv_precision);
            last_pre_mixer_hyper = try device.allocPrivate(hc_dim * @sizeOf(f32));
        }

        var final_hyper_f32 = try device.allocPrivate(hc_dim * @sizeOf(f32));
        errdefer final_hyper_f32.deinit();

        var tok_buf0 = try device.allocShared(max_batch * @sizeOf(u32));
        errdefer tok_buf0.deinit();
        var tok_buf1 = try device.allocShared(max_batch * @sizeOf(u32));
        errdefer tok_buf1.deinit();
        const tok_bufs: [2]Buffer = .{ tok_buf0, tok_buf1 };
        var hyper_buf = try device.allocPrivate(max_batch * hc_dim * @sizeOf(f32));
        errdefer hyper_buf.deinit();
        var hc_normed = try device.allocPrivate(max_batch * hc_dim * @sizeOf(f32));
        errdefer hc_normed.deinit();
        const padded_hc_down_dim = std.mem.alignForward(usize, cfg.hcDownDim(), 64);
        var hc_down = try device.allocPrivate(max_batch * padded_hc_down_dim * @sizeOf(f32));
        errdefer hc_down.deinit();
        const hc_low_bytes: usize = @max(
            max_batch * cfg.hc_lowrank * @sizeOf(f32),
            std.mem.alignForward(usize, max_batch, 64) * cfg.hc_lowrank,
        );
        var hc_low = try device.allocPrivate(hc_low_bytes);
        errdefer hc_low.deinit();
        var hc_inject = try device.allocPrivate(max_batch * hc * @sizeOf(f32));
        errdefer hc_inject.deinit();
        var hc_up = try device.allocPrivate(max_batch * hc_dim * @sizeOf(f32));
        errdefer hc_up.deinit();
        var mixed_buf = try device.allocPrivate(max_batch * d * @sizeOf(f32));
        errdefer mixed_buf.deinit();
        var sub_out = try device.allocPrivate(max_batch * d * @sizeOf(f32));
        errdefer sub_out.deinit();

        // HINT8 shared scratch buffers
        const max_k_lin = @max(
            hc_dim,
            @max(
                d,
                @max(
                    cfg.gdnValueDim(),
                    @max(
                        cfg.qDim(),
                        @max(
                            cfg.moe_intermediate_size,
                            @max(cfg.shared_expert_intermediate_size, cfg.ple_embed_dim),
                        ),
                    ),
                ),
            ),
        );
        const has_w8a8 = int8_kernels.hasW8A8PcStacked();
        const mtp_q4_strip: usize = if (weights.mtp != null) @min(max_batch, @as(usize, 128)) else 0;
        const rot_rows: usize = if (has_w8a8) @min(max_batch, @max(@as(usize, 16), MAX_BATCH_SLOTS)) else max_batch;
        const rot_elems: usize = @max(
            @max(rot_rows * max_k_lin, @min(max_batch, @as(usize, 16)) * hc * d),
            @max(mtp_q4_strip * d, 8 * d),
        );
        var x_rot_buf = try device.allocPrivate(rot_elems * @sizeOf(f32));
        errdefer x_rot_buf.deinit();

        const x_i8_bytes: usize = @max(
            std.mem.alignForward(usize, max_batch, 32) * max_k_lin,
            std.mem.alignForward(usize, max_batch * hc, 32) * d,
        );
        var x_i8_buf = try device.allocPrivate(x_i8_bytes);
        errdefer x_i8_buf.deinit();

        const x_scales_elems: usize = @max(max_batch, max_batch * hc);
        var x_scales_buf = try device.allocPrivate(x_scales_elems * @sizeOf(f32));
        errdefer x_scales_buf.deinit();

        var ple_emb_buf: ?[2]Buffer = null;
        errdefer if (ple_emb_buf) |*arr| {
            arr[1].deinit();
            arr[0].deinit();
        };
        var ple_row_ids_bufs: ?[2]Buffer = null;
        errdefer if (ple_row_ids_bufs) |*arr| {
            arr[1].deinit();
            arr[0].deinit();
        };
        var ple_key_raw: ?Buffer = null;
        errdefer if (ple_key_raw) |*b| b.deinit();
        var ple_key_norm: ?Buffer = null;
        errdefer if (ple_key_norm) |*b| b.deinit();
        var ple_query_norm: ?Buffer = null;
        errdefer if (ple_query_norm) |*b| b.deinit();
        var ple_value: ?Buffer = null;
        errdefer if (ple_value) |*b| b.deinit();
        var ple_gated: ?Buffer = null;
        errdefer if (ple_gated) |*b| b.deinit();
        var ple_conv_in: ?Buffer = null;
        errdefer if (ple_conv_in) |*b| b.deinit();
        if (cfg.has_ple) {
            const emb_bytes = max_batch * cfg.ple_embed_dim * @sizeOf(f32);
            var pe0 = try device.allocShared(emb_bytes);
            errdefer pe0.deinit();
            const pe1 = try device.allocShared(emb_bytes);
            ple_emb_buf = .{ pe0, pe1 };
            if (weights.hasGpuEngram()) {
                const rid_bytes = max_batch * cfg.ngramHeads() * @sizeOf(u32);
                var r0 = try device.allocShared(rid_bytes);
                errdefer r0.deinit();
                const r1 = try device.allocShared(rid_bytes);
                ple_row_ids_bufs = .{ r0, r1 };
            }
            ple_key_raw = try device.allocPrivate(max_batch * hc_dim * @sizeOf(f32));
            ple_key_norm = try device.allocPrivate(max_batch * hc_dim * @sizeOf(f32));
            ple_query_norm = try device.allocPrivate(max_batch * hc_dim * @sizeOf(f32));
            ple_value = try device.allocPrivate(max_batch * d * @sizeOf(f32));
            ple_gated = try device.allocPrivate(max_batch * hc_dim * @sizeOf(f32));
            ple_conv_in = try device.allocPrivate(max_batch * hc_dim * @sizeOf(f32));
        }

        var gdn_qkv = try device.allocPrivate(max_batch * cfg.gdnConvDim() * @sizeOf(f32));
        errdefer gdn_qkv.deinit();
        var gdn_qkv_conv = try device.allocPrivate(max_batch * cfg.gdnConvDim() * @sizeOf(f32));
        errdefer gdn_qkv_conv.deinit();
        var gdn_z = try device.allocPrivate(max_batch * cfg.gdnValueDim() * @sizeOf(f32));
        errdefer gdn_z.deinit();
        var gdn_a = try device.allocPrivate(max_batch * cfg.linear_num_value_heads * @sizeOf(f32));
        errdefer gdn_a.deinit();
        var gdn_b = try device.allocPrivate(max_batch * cfg.linear_num_value_heads * @sizeOf(f32));
        errdefer gdn_b.deinit();
        var gdn_out = try device.allocPrivate(max_batch * cfg.gdnValueDim() * @sizeOf(f32));
        errdefer gdn_out.deinit();

        const padded_seq = init_kv_cap;
        const max_blocks = @max(@as(usize, 1), (padded_seq + cfg.indexer_compress_ratio - 1) / cfg.indexer_compress_ratio);
        const max_sel = cfg.indexerBlockTopK() + 1;

        var q_gate_buf = try device.allocPrivate(max_batch * cfg.qProjOutDim() * @sizeOf(f32));
        errdefer q_gate_buf.deinit();
        var q_buf = try device.allocPrivate(max_batch * cfg.qDim() * @sizeOf(f32));
        errdefer q_buf.deinit();
        var gate_buf = try device.allocPrivate(max_batch * cfg.qDim() * @sizeOf(f32));
        errdefer gate_buf.deinit();
        var k_buf = try device.allocPrivate(max_batch * cfg.kvDim() * @sizeOf(f32));
        errdefer k_buf.deinit();
        var v_buf = try device.allocPrivate(max_batch * cfg.kvDim() * @sizeOf(f32));
        errdefer v_buf.deinit();
        var attn_out = try device.allocPrivate(max_batch * cfg.qDim() * @sizeOf(f32));
        errdefer attn_out.deinit();
        var idx_qk_buf = try device.allocPrivate(max_batch * cfg.indexerProjOutDim() * @sizeOf(f32));
        errdefer idx_qk_buf.deinit();
        var idx_q_buf = try device.allocPrivate(max_batch * cfg.indexer_n_heads * cfg.indexer_head_dim * @sizeOf(f32));
        errdefer idx_q_buf.deinit();
        const idx_raw_k_scratch_rows = MAX_BATCH_SLOTS * @max(@as(usize, 1), cfg.indexer_compress_ratio) + max_batch;
        var idx_raw_k_scratch = try device.allocPrivate(idx_raw_k_scratch_rows * cfg.indexer_head_dim * @sizeOf(f16));
        errdefer idx_raw_k_scratch.deinit();
        const idx_scores_tile_rows = computeQsaScoreTileRows(max_batch, max_blocks);
        var idx_scores_buf = try device.allocPrivate(idx_scores_tile_rows * max_blocks * @sizeOf(f32));
        errdefer idx_scores_buf.deinit();
        var idx_sel_buf = try device.allocPrivate(max_batch * max_sel * @sizeOf(u32));
        errdefer idx_sel_buf.deinit();
        var idx_num_sel_buf = try device.allocPrivate(max_batch * @sizeOf(u32));
        errdefer idx_num_sel_buf.deinit();

        const qsa_bq = Qwen4KernelLib.qsaBatchedQFactor(cfg.num_attention_heads, cfg.num_key_value_heads);
        const max_union_groups: usize = (if (qsa_bq >= 2) (max_batch + qsa_bq - 1) / qsa_bq else 1) + MAX_BATCH_SLOTS;
        const max_union_per_group: usize = if (qsa_bq >= 2) qsa_bq * max_sel else 1;
        var qsa_union_blks = try device.allocPrivate(@max(@as(usize, 16), max_union_groups * max_union_per_group) * @sizeOf(u32));
        errdefer qsa_union_blks.deinit();
        var qsa_union_counts = try device.allocPrivate(@max(@as(usize, 16), max_union_groups) * @sizeOf(u32));
        errdefer qsa_union_counts.deinit();

        const topk_multi_elems = QSA_TOPK_MULTI_MAX_M * metal_kernels.QSA_TOPK_MULTI_SPLITS * @max(@as(usize, 1), cfg.indexerBlockTopK());
        var qsa_topk_part_blks = try device.allocPrivate(topk_multi_elems * @sizeOf(u32));
        errdefer qsa_topk_part_blks.deinit();
        var qsa_topk_part_scores = try device.allocPrivate(topk_multi_elems * @sizeOf(f32));
        errdefer qsa_topk_part_scores.deinit();
        var qsa_topk_part_counts = try device.allocPrivate(QSA_TOPK_MULTI_MAX_M * metal_kernels.QSA_TOPK_MULTI_SPLITS * @sizeOf(u32));
        errdefer qsa_topk_part_counts.deinit();

        const sdpa_slots: usize = @max(
            max_batch,
            @max(@max(scfg.max_verify_tokens, @as(usize, 16)) * 16, @max(MAX_BATCH_SLOTS, MAX_BATCH_VERIFY_ROWS) * QSA_DECODE_SPLITS),
        );
        var sdpa_partial_out = try device.allocPrivate(sdpa_slots * cfg.num_attention_heads * cfg.head_dim * @sizeOf(f32));
        errdefer sdpa_partial_out.deinit();
        var sdpa_partial_ml = try device.allocPrivate(sdpa_slots * cfg.num_attention_heads * 2 * @sizeOf(f32));
        errdefer sdpa_partial_ml.deinit();

        const max_pairs = max_batch * cfg.num_experts_per_tok;
        const sparse_rot_m: usize = @max(@as(usize, 8), MOE_SPARSE_PAIR_MAX_M);
        const moe_rot_rows: usize = (if (qwen4_kernels.has_nax and has_w8a8) @min(max_batch, sparse_rot_m) else max_batch) * cfg.num_experts_per_tok;
        const moe_act_rot_bytes: usize = @max(
            moe_rot_rows * cfg.moe_intermediate_size * @sizeOf(f32),
            mtp_q4_strip * cfg.num_experts_per_tok * cfg.moe_intermediate_size * @sizeOf(f16),
        );
        const sh_rot_rows: usize = @max(
            @max(if (qwen4_kernels.has_nax and has_w8a8) @min(max_batch, sparse_rot_m) else max_batch, mtp_q4_strip),
            8,
        );

        var moe_router_logits = try device.allocPrivate(max_batch * cfg.num_experts * @sizeOf(f32));
        errdefer moe_router_logits.deinit();
        var moe_topk_idx = try device.allocPrivate(max_pairs * @sizeOf(u32));
        errdefer moe_topk_idx.deinit();
        var moe_topk_w = try device.allocPrivate(max_pairs * @sizeOf(f32));
        errdefer moe_topk_w.deinit();
        var moe_sh_gate = try device.allocPrivate(max_batch * @sizeOf(f32));
        errdefer moe_sh_gate.deinit();
        var moe_act = try device.allocPrivate(max_pairs * cfg.moe_intermediate_size * @sizeOf(f32));
        errdefer moe_act.deinit();
        var moe_act_rot = try device.allocPrivate(moe_act_rot_bytes);
        errdefer moe_act_rot.deinit();
        var moe_sh_act = try device.allocPrivate(max_batch * cfg.shared_expert_intermediate_size * @sizeOf(f32));
        errdefer moe_sh_act.deinit();
        var moe_sh_up_tmp = try device.allocPrivate(max_batch * cfg.shared_expert_intermediate_size * @sizeOf(f32));
        errdefer moe_sh_up_tmp.deinit();
        var moe_sh_act_rot = try device.allocPrivate(sh_rot_rows * cfg.shared_expert_intermediate_size * @sizeOf(f32));
        errdefer moe_sh_act_rot.deinit();
        var moe_sh_act_i8 = try device.allocPrivate(std.mem.alignForward(usize, max_batch, 16) * cfg.shared_expert_intermediate_size);
        errdefer moe_sh_act_i8.deinit();
        var moe_sh_act_scales = try device.allocPrivate(max_batch * @sizeOf(f32));
        errdefer moe_sh_act_scales.deinit();
        const exp_off_len = @max(metal_kernels.Qwen4KernelLib.moeExpOffsetsMinU32s(cfg.num_experts), @max(@as(usize, 192), 1 + 8 * cfg.num_experts_per_tok));
        var moe_exp_offsets = try device.allocPrivate(exp_off_len * @sizeOf(u32));
        errdefer moe_exp_offsets.deinit();
        const bucket_part_elems = metal_kernels.Qwen4KernelLib.MOE_BUCKET_MULTI_GROUPS * @max(@as(usize, 1), cfg.num_experts);
        var moe_bucket_part_counts = try device.allocPrivate(bucket_part_elems * @sizeOf(u32));
        errdefer moe_bucket_part_counts.deinit();
        const max_moe_tiles = (max_pairs / 32) + cfg.num_experts + 1;
        var moe_worklist = try device.allocPrivate(max_moe_tiles * 2 * @sizeOf(u32));
        errdefer moe_worklist.deinit();
        const sorted_slots_bytes = @max(max_pairs * @sizeOf(u32), 8 * cfg.num_experts_per_tok * @sizeOf(u64));
        var moe_sorted_slots = try device.allocPrivate(sorted_slots_bytes);
        errdefer moe_sorted_slots.deinit();
        var moe_slot_to_sorted = try device.allocPrivate(max_pairs * @sizeOf(u32));
        errdefer moe_slot_to_sorted.deinit();
        var moe_sorted_x_i8 = try device.allocPrivate((max_pairs + 32) * d);
        errdefer moe_sorted_x_i8.deinit();
        var moe_sorted_x_scales = try device.allocPrivate((max_pairs + 32) * @sizeOf(f32));
        errdefer moe_sorted_x_scales.deinit();
        var moe_sorted_act_i8 = try device.allocPrivate((max_pairs + 32) * cfg.moe_intermediate_size);
        errdefer moe_sorted_act_i8.deinit();
        var moe_sorted_act_scales = try device.allocPrivate((max_pairs + 32) * @sizeOf(f32));
        errdefer moe_sorted_act_scales.deinit();
        var moe_sorted_down = try device.allocPrivate(max_pairs * d * @sizeOf(f16));
        errdefer moe_sorted_down.deinit();
        var moe_sh_down = try device.allocPrivate(max_batch * d * @sizeOf(f32));
        errdefer moe_sh_down.deinit();

        var logits_buf = try device.allocShared(cfg.vocab_size * @sizeOf(f32));
        errdefer logits_buf.deinit();
        const argmax_rows: usize = @max(MAX_BATCH_SLOTS, @max(MAX_VERIFY_TOKENS, scfg.max_verify_tokens));
        var argmax_buf = try device.allocShared(argmax_rows * @sizeOf(u32));
        errdefer argmax_buf.deinit();
        var argmax_prob_buf = try device.allocShared(argmax_rows * @sizeOf(f32));
        errdefer argmax_prob_buf.deinit();
        const argmax_part_elems = argmax_rows * metal_kernels.ARGMAX_SPLITV_SPLITS;
        var argmax_part_vals = try device.allocPrivate(argmax_part_elems * @sizeOf(f32));
        errdefer argmax_part_vals.deinit();
        var argmax_part_ids = try device.allocPrivate(argmax_part_elems * @sizeOf(u32));
        errdefer argmax_part_ids.deinit();
        var argmax_part_sums = try device.allocPrivate(argmax_part_elems * @sizeOf(f32));
        errdefer argmax_part_sums.deinit();

        var mtp_emb_buf: ?Buffer = null;
        errdefer if (mtp_emb_buf) |*b| b.deinit();
        var mtp_norm_emb: ?Buffer = null;
        errdefer if (mtp_norm_emb) |*b| b.deinit();
        var mtp_fc_emb: ?Buffer = null;
        errdefer if (mtp_fc_emb) |*b| b.deinit();
        var mtp_fc_hid: ?Buffer = null;
        errdefer if (mtp_fc_hid) |*b| b.deinit();
        var mtp_prev_hyper: ?Buffer = null;
        errdefer if (mtp_prev_hyper) |*b| b.deinit();
        var mtp_in_hyper: ?Buffer = null;
        errdefer if (mtp_in_hyper) |*b| b.deinit();
        var mtp_cand_ids: ?Buffer = null;
        errdefer if (mtp_cand_ids) |*b| b.deinit();
        var mtp_rescore_vals: ?Buffer = null;
        errdefer if (mtp_rescore_vals) |*b| b.deinit();
        var mtp_cand_part_ids: ?Buffer = null;
        errdefer if (mtp_cand_part_ids) |*b| b.deinit();
        var mtp_cand_part_vals: ?Buffer = null;
        errdefer if (mtp_cand_part_vals) |*b| b.deinit();
        var mtp_multi_out_tokens: ?Buffer = null;
        errdefer if (mtp_multi_out_tokens) |*b| b.deinit();
        var mtp_multi_out_probs: ?Buffer = null;
        errdefer if (mtp_multi_out_probs) |*b| b.deinit();
        var mtp_multi_topk_ids: ?Buffer = null;
        errdefer if (mtp_multi_topk_ids) |*b| b.deinit();
        var mtp_multi_topk_probs: ?Buffer = null;
        errdefer if (mtp_multi_topk_probs) |*b| b.deinit();
        var mtp_multi_topk_lens: ?Buffer = null;
        errdefer if (mtp_multi_topk_lens) |*b| b.deinit();
        var mtp_ctrl_buf: ?Buffer = null;
        errdefer if (mtp_ctrl_buf) |*b| b.deinit();
        var mtp_indirect_args: ?Buffer = null;
        errdefer if (mtp_indirect_args) |*b| b.deinit();
        if (weights.mtp != null) {
            mtp_emb_buf = try device.allocPrivate(max_batch * d * @sizeOf(f32));
            mtp_norm_emb = try device.allocPrivate(max_batch * d * @sizeOf(f32));
            mtp_fc_emb = try device.allocPrivate(max_batch * d * @sizeOf(f32));
            mtp_fc_hid = try device.allocPrivate(max_batch * hc_dim * @sizeOf(f32));
            mtp_prev_hyper = try device.allocPrivate(hc_dim * @sizeOf(f32));
            mtp_in_hyper = try device.allocPrivate(max_batch * hc_dim * @sizeOf(f32));
            const mtp_cand_cap: usize = @max(metal_kernels.TOPK_SPLITV_MAX_K, @as(usize, 128));
            mtp_cand_ids = try device.allocPrivate(mtp_cand_cap * @sizeOf(u32));
            mtp_rescore_vals = try device.allocPrivate(mtp_cand_cap * @sizeOf(f32));
            mtp_cand_part_ids = try device.allocPrivate(metal_kernels.Qwen4KernelLib.COARSE2_STAGE1_CANDS * @sizeOf(u32));
            mtp_cand_part_vals = try device.allocPrivate(metal_kernels.Qwen4KernelLib.COARSE2_STAGE1_CANDS * @sizeOf(f32));
            mtp_multi_out_tokens = try device.allocShared(8 * @sizeOf(u32));
            mtp_multi_out_probs = try device.allocShared(8 * @sizeOf(f32));
            mtp_multi_topk_ids = try device.allocShared(8 * MAX_MTP_SPARSE_TOP_K * @sizeOf(u32));
            mtp_multi_topk_probs = try device.allocShared(8 * MAX_MTP_SPARSE_TOP_K * @sizeOf(f32));
            mtp_multi_topk_lens = try device.allocShared(8 * @sizeOf(u32));
            mtp_ctrl_buf = try device.allocShared(8 * @sizeOf(u32));
            mtp_indirect_args = try device.allocShared(
                metal_kernels.Qwen4KernelLib.MTP_MAX_GATED_STEPS *
                    metal_kernels.Qwen4KernelLib.MTP_INDIRECT_SLOTS_PER_STEP *
                    4 * @sizeOf(u32),
            );
        }

        const ws_bytes = device.info.recommended_max_working_set_size;
        const auto_kv_budget: u64 = std.math.clamp(
            (ws_bytes * 15) / 100,
            @as(u64, 256) * 1024 * 1024,
            @as(u64, 4) * 1024 * 1024 * 1024,
        );
        const prefix_kv_budget = scfg.max_prefix_cache_gpu_bytes orelse auto_kv_budget;

        var sess = Qwen4MetalSession{
            .allocator = allocator,
            .device = device,
            .qwen4_kernels = qwen4_kernels,
            .qwen38_kernels = qwen38_kernels,
            .fast_kernels = fast_kernels,
            .int8_kernels = int8_kernels,
            .owns_fast_kernels = owns_fast_kernels,
            .owns_int8_kernels = owns_int8_kernels,
            .weights = weights,
            .scfg = scfg,
            .mtp_enabled = (weights.mtp != null),
            .kv_cap = init_kv_cap,
            .initial_kv_cap = init_kv_cap,
            .idx_scores_max_blocks = max_blocks,
            .idx_scores_tile_rows = idx_scores_tile_rows,
            .layer_states = layer_states,
            .ple_conv_state = ple_conv_state,
            .mtp_qsa_state = mtp_qsa_state,
            .last_pre_mixer_hyper = last_pre_mixer_hyper,
            .final_hyper_f32 = final_hyper_f32,
            .max_batch = max_batch,
            .tok_bufs = tok_bufs,
            .hyper_buf = hyper_buf,
            .hc_normed = hc_normed,
            .hc_down = hc_down,
            .hc_low = hc_low,
            .hc_inject = hc_inject,
            .hc_up = hc_up,
            .mixed_buf = mixed_buf,
            .sub_out = sub_out,
            .x_rot_buf = x_rot_buf,
            .x_i8_buf = x_i8_buf,
            .x_scales_buf = x_scales_buf,
            .ple_emb_buf = ple_emb_buf,
            .ple_row_ids_bufs = ple_row_ids_bufs,
            .ple_key_raw = ple_key_raw,
            .ple_key_norm = ple_key_norm,
            .ple_query_norm = ple_query_norm,
            .ple_value = ple_value,
            .ple_gated = ple_gated,
            .ple_conv_in = ple_conv_in,
            .gdn_qkv = gdn_qkv,
            .gdn_qkv_conv = gdn_qkv_conv,
            .gdn_z = gdn_z,
            .gdn_a = gdn_a,
            .gdn_b = gdn_b,
            .gdn_out = gdn_out,
            .q_gate_buf = q_gate_buf,
            .q_buf = q_buf,
            .gate_buf = gate_buf,
            .k_buf = k_buf,
            .v_buf = v_buf,
            .attn_out = attn_out,
            .idx_qk_buf = idx_qk_buf,
            .idx_q_buf = idx_q_buf,
            .idx_raw_k_scratch = idx_raw_k_scratch,
            .idx_scores_buf = idx_scores_buf,
            .idx_sel_buf = idx_sel_buf,
            .idx_num_sel_buf = idx_num_sel_buf,
            .qsa_union_blks = qsa_union_blks,
            .qsa_union_counts = qsa_union_counts,
            .qsa_topk_part_blks = qsa_topk_part_blks,
            .qsa_topk_part_scores = qsa_topk_part_scores,
            .qsa_topk_part_counts = qsa_topk_part_counts,
            .sdpa_partial_out = sdpa_partial_out,
            .sdpa_partial_ml = sdpa_partial_ml,
            .moe_router_logits = moe_router_logits,
            .moe_topk_idx = moe_topk_idx,
            .moe_topk_w = moe_topk_w,
            .moe_sh_gate = moe_sh_gate,
            .moe_act = moe_act,
            .moe_act_rot = moe_act_rot,
            .moe_sh_act = moe_sh_act,
            .moe_sh_up_tmp = moe_sh_up_tmp,
            .moe_sh_act_rot = moe_sh_act_rot,
            .moe_sh_act_i8 = moe_sh_act_i8,
            .moe_sh_act_scales = moe_sh_act_scales,
            .moe_exp_offsets = moe_exp_offsets,
            .moe_bucket_part_counts = moe_bucket_part_counts,
            .moe_worklist = moe_worklist,
            .moe_sorted_slots = moe_sorted_slots,
            .moe_slot_to_sorted = moe_slot_to_sorted,
            .moe_sorted_x_i8 = moe_sorted_x_i8,
            .moe_sorted_x_scales = moe_sorted_x_scales,
            .moe_sorted_act_i8 = moe_sorted_act_i8,
            .moe_sorted_act_scales = moe_sorted_act_scales,
            .moe_sorted_down = moe_sorted_down,
            .moe_sh_down = moe_sh_down,
            .logits_buf = logits_buf,
            .argmax_buf = argmax_buf,
            .argmax_prob_buf = argmax_prob_buf,
            .argmax_part_vals = argmax_part_vals,
            .argmax_part_ids = argmax_part_ids,
            .argmax_part_sums = argmax_part_sums,
            .argmax_cap = argmax_rows,
            .prefix_kv_budget_bytes = prefix_kv_budget,
            .mtp_emb_buf = mtp_emb_buf,
            .mtp_norm_emb = mtp_norm_emb,
            .mtp_fc_emb = mtp_fc_emb,
            .mtp_fc_hid = mtp_fc_hid,
            .mtp_prev_hyper = mtp_prev_hyper,
            .mtp_in_hyper = mtp_in_hyper,
            .mtp_cand_ids = mtp_cand_ids,
            .mtp_rescore_vals = mtp_rescore_vals,
            .mtp_cand_part_ids = mtp_cand_part_ids,
            .mtp_cand_part_vals = mtp_cand_part_vals,
            .mtp_multi_out_tokens = mtp_multi_out_tokens,
            .mtp_multi_out_probs = mtp_multi_out_probs,
            .mtp_multi_topk_ids = mtp_multi_topk_ids,
            .mtp_multi_topk_probs = mtp_multi_topk_probs,
            .mtp_multi_topk_lens = mtp_multi_topk_lens,
            .mtp_ctrl_buf = mtp_ctrl_buf,
            .mtp_indirect_args = mtp_indirect_args,
        };
        if (scfg.fast_coarse2_lm_head_argmax) {
            if (weights.lm_head) |*lm| {
                if ((lm.cols % HINT8_BLOCK_SIZE) == 0 and lm.rows_per_expert >= 64) {
                    var own_c2_w: ?Buffer = null;
                    var own_c2_sb: ?Buffer = null;
                    errdefer if (own_c2_w) |*b| b.deinit();
                    errdefer if (own_c2_sb) |*b| b.deinit();
                    if (weights.mtp_coarse_lm_head == null) {
                        own_c2_w = try device.allocPrivate(lm.rows_per_expert * (lm.cols / 4));
                        own_c2_sb = try device.allocPrivate(lm.rows_per_expert * (lm.cols / 64) * 4);
                        var c2_cmd = try device.beginCommandBuffer();
                        defer c2_cmd.deinit();
                        {
                            var c2_enc = try c2_cmd.beginComputeEncoder();
                            defer c2_enc.end();
                            try qwen4_kernels.encodeHint8ToCoarse2G64(
                                &c2_enc,
                                lm.weightsSlice(),
                                lm.scalesSlice(),
                                BufferSlice.whole(&own_c2_w.?),
                                BufferSlice.whole(&own_c2_sb.?),
                                lm.rows_per_expert,
                                lm.cols,
                            );
                        }
                        _ = try c2_cmd.commitAndWait(null, "qwen4_build_target_coarse2");
                    }
                    var c2_pi = try device.allocPrivate(8 * metal_kernels.Qwen4KernelLib.COARSE2_STAGE1_CANDS * @sizeOf(u32));
                    errdefer c2_pi.deinit();
                    var c2_pv = try device.allocPrivate(8 * metal_kernels.Qwen4KernelLib.COARSE2_STAGE1_CANDS * @sizeOf(f32));
                    errdefer c2_pv.deinit();
                    var c2_ci = try device.allocPrivate(8 * 64 * @sizeOf(u32));
                    errdefer c2_ci.deinit();
                    var c2_rv = try device.allocPrivate(8 * 64 * @sizeOf(f32));
                    errdefer c2_rv.deinit();
                    var c2_xf = try device.allocPrivate(16 * lm.cols * @sizeOf(f16));
                    errdefer c2_xf.deinit();
                    sess.coarse2_target_w = own_c2_w;
                    sess.coarse2_target_sb = own_c2_sb;
                    sess.coarse2_part_ids = c2_pi;
                    sess.coarse2_part_vals = c2_pv;
                    sess.coarse2_cand_ids = c2_ci;
                    sess.coarse2_rescore_vals = c2_rv;
                    sess.coarse2_x_c2_f16 = c2_xf;
                }
            }
        }
        try sess.reset();
        return sess;
    }

    pub fn deinit(self: *Qwen4MetalSession) void {
        self.waitInFlightPrefill() catch {};
        if (self.turbonax_kgdag_rt) |*rt| rt.deinit();
        if (self.tap_hidden_buf) |*b| b.deinit();
        for (&self.prefix_ckpts) |*slot| {
            if (slot.*) |*ck| ck.deinit(self.allocator);
        }
        if (self.mtp_batch_bufs) |*mb| mb.deinit();
        if (self.mtp_indirect_args) |*b| b.deinit();
        if (self.mtp_ctrl_buf) |*b| b.deinit();
        if (self.mtp_multi_topk_lens) |*b| b.deinit();
        if (self.mtp_multi_topk_probs) |*b| b.deinit();
        if (self.mtp_multi_topk_ids) |*b| b.deinit();
        if (self.mtp_multi_out_probs) |*b| b.deinit();
        if (self.mtp_multi_out_tokens) |*b| b.deinit();
        if (self.mtp_cand_part_vals) |*b| b.deinit();
        if (self.mtp_cand_part_ids) |*b| b.deinit();
        if (self.mtp_rescore_vals) |*b| b.deinit();
        if (self.mtp_cand_ids) |*b| b.deinit();
        if (self.mtp_in_hyper) |*b| b.deinit();
        if (self.mtp_prev_hyper) |*b| b.deinit();
        if (self.mtp_fc_hid) |*b| b.deinit();
        if (self.mtp_fc_emb) |*b| b.deinit();
        if (self.mtp_norm_emb) |*b| b.deinit();
        if (self.mtp_emb_buf) |*b| b.deinit();
        if (self.verify_topk_bufs) |*tb| tb.deinit();
        if (self.coarse2_x_c2_f16) |*b| b.deinit();
        if (self.coarse2_rescore_vals) |*b| b.deinit();
        if (self.coarse2_cand_ids) |*b| b.deinit();
        if (self.coarse2_part_vals) |*b| b.deinit();
        if (self.coarse2_part_ids) |*b| b.deinit();
        if (self.coarse2_target_sb) |*b| b.deinit();
        if (self.coarse2_target_w) |*b| b.deinit();
        if (self.verify_snap) |*vs| vs.deinit();
        if (self.verify_pre_mixer_hyper) |*b| b.deinit();
        if (self.verify_logits_buf) |*b| b.deinit();
        self.argmax_part_sums.deinit();
        self.argmax_part_ids.deinit();
        self.argmax_part_vals.deinit();
        self.argmax_prob_buf.deinit();
        self.argmax_buf.deinit();
        self.logits_buf.deinit();
        self.moe_sh_down.deinit();
        self.moe_sorted_down.deinit();
        self.moe_sorted_act_scales.deinit();
        self.moe_sorted_act_i8.deinit();
        self.moe_sorted_x_scales.deinit();
        self.moe_sorted_x_i8.deinit();
        self.moe_slot_to_sorted.deinit();
        self.moe_sorted_slots.deinit();
        self.moe_worklist.deinit();
        self.moe_bucket_part_counts.deinit();
        self.moe_exp_offsets.deinit();
        self.moe_sh_act_scales.deinit();
        self.moe_sh_act_i8.deinit();
        self.moe_sh_act_rot.deinit();
        self.moe_sh_up_tmp.deinit();
        self.moe_sh_act.deinit();
        self.moe_act_rot.deinit();
        self.moe_act.deinit();
        self.moe_sh_gate.deinit();
        self.moe_topk_w.deinit();
        self.moe_topk_idx.deinit();
        self.moe_router_logits.deinit();
        self.sdpa_partial_ml.deinit();
        self.sdpa_partial_out.deinit();
        self.qsa_topk_part_counts.deinit();
        self.qsa_topk_part_scores.deinit();
        self.qsa_topk_part_blks.deinit();
        self.qsa_union_counts.deinit();
        self.qsa_union_blks.deinit();
        self.idx_num_sel_buf.deinit();
        self.idx_sel_buf.deinit();
        self.idx_scores_buf.deinit();
        self.idx_raw_k_scratch.deinit();
        self.idx_q_buf.deinit();
        self.idx_qk_buf.deinit();
        self.attn_out.deinit();
        self.v_buf.deinit();
        self.k_buf.deinit();
        self.gate_buf.deinit();
        self.q_buf.deinit();
        self.q_gate_buf.deinit();
        self.gdn_out.deinit();
        self.gdn_b.deinit();
        self.gdn_a.deinit();
        self.gdn_z.deinit();
        self.gdn_qkv_conv.deinit();
        self.gdn_qkv.deinit();
        if (self.ple_conv_in) |*b| b.deinit();
        if (self.ple_gated) |*b| b.deinit();
        if (self.ple_value) |*b| b.deinit();
        if (self.ple_query_norm) |*b| b.deinit();
        if (self.ple_key_norm) |*b| b.deinit();
        if (self.ple_key_raw) |*b| b.deinit();
        if (self.ple_row_ids_bufs) |*arr| {
            arr[1].deinit();
            arr[0].deinit();
        }
        if (self.ple_emb_buf) |*arr| {
            arr[1].deinit();
            arr[0].deinit();
        }
        if (self.mm_img_embeds_buf) |*b| b.deinit();
        if (self.mm_img_slots_buf) |*b| b.deinit();
        if (self.mm_pos_thw_buf) |*b| b.deinit();
        self.x_scales_buf.deinit();
        self.x_i8_buf.deinit();
        self.x_rot_buf.deinit();
        self.sub_out.deinit();
        self.mixed_buf.deinit();
        self.hc_up.deinit();
        self.hc_inject.deinit();
        self.hc_low.deinit();
        self.hc_down.deinit();
        self.hc_normed.deinit();
        self.hyper_buf.deinit();
        self.tok_bufs[1].deinit();
        self.tok_bufs[0].deinit();
        self.final_hyper_f32.deinit();
        if (self.last_pre_mixer_hyper) |*b| b.deinit();
        if (self.mtp_qsa_state) |*q| q.deinit();
        if (self.ple_conv_state) |*arr| {
            arr[1].deinit();
            arr[0].deinit();
        }
        for (&self.batch_slots) |*bs| {
            if (bs.*) |*slot| slot.deinit(self.allocator);
        }
        for (self.layer_states) |*st| st.deinit();
        self.allocator.free(self.layer_states);
        if (self.owns_int8_kernels) self.int8_kernels.deinit();
        if (self.owns_fast_kernels) self.fast_kernels.deinit();
    }

    inline fn curPleConv(self: *Qwen4MetalSession) ?*Buffer {
        if (self.ple_conv_state) |*arr| return &arr[self.ple_active];
        return null;
    }

    inline fn altPleConv(self: *Qwen4MetalSession) ?*Buffer {
        if (self.ple_conv_state) |*arr| return &arr[1 - self.ple_active];
        return null;
    }

    inline fn curPleEmb(self: *Qwen4MetalSession) ?*Buffer {
        if (self.ple_emb_buf) |*arr| return &arr[self.ple_emb_idx];
        return null;
    }

    inline fn altPleEmb(self: *Qwen4MetalSession) ?*Buffer {
        if (self.ple_emb_buf) |*arr| return &arr[1 - self.ple_emb_idx];
        return null;
    }

    inline fn curPleRowIds(self: *Qwen4MetalSession) ?*Buffer {
        if (self.ple_row_ids_bufs) |*arr| return &arr[self.ple_emb_idx];
        return null;
    }

    inline fn altPleRowIds(self: *Qwen4MetalSession) ?*Buffer {
        if (self.ple_row_ids_bufs) |*arr| return &arr[1 - self.ple_emb_idx];
        return null;
    }

    fn preparePleInputSingle(self: *Qwen4MetalSession, tokens: []const u32, ple_prev: []u32, use_alt: bool) !void {
        const cfg = &self.weights.config;
        if (self.weights.hasGpuEngram()) {
            const n_heads = cfg.ngramHeads();
            const rbuf = if (use_alt) self.altPleRowIds().? else self.curPleRowIds().?;
            const dst = (try rbuf.asSliceMut(u32))[0 .. tokens.len * n_heads];
            self.weights.hashEngramBatchToRowIds(tokens, ple_prev, dst);
        } else {
            const ebuf = if (use_alt) self.altPleEmb().? else self.curPleEmb().?;
            const dst = (try ebuf.asSliceMut(f32))[0 .. tokens.len * cfg.ple_embed_dim];
            self.weights.lookupEngramBatch(tokens, ple_prev, dst);
        }
    }

    fn preparePleInputBatch(
        self: *Qwen4MetalSession,
        slot_indices: []const usize,
        tokens_list: []const []const u32,
        row_off: []const usize,
        total_m: usize,
    ) !void {
        const cfg = &self.weights.config;
        const hist_len = cfg.ngram_size - 1;
        if (self.weights.hasGpuEngram()) {
            const n_heads = cfg.ngramHeads();
            const all_ids = (try self.curPleRowIds().?.asSliceMut(u32))[0 .. total_m * n_heads];
            for (slot_indices, 0..) |si, bi| {
                const sl = &self.batch_slots[si].?;
                const toks = tokens_list[bi];
                const dst = all_ids[row_off[bi] * n_heads ..][0 .. toks.len * n_heads];
                self.weights.hashEngramBatchToRowIds(toks, sl.ple_prev[0..hist_len], dst);
            }
        } else {
            const all_emb = (try self.curPleEmb().?.asSliceMut(f32))[0 .. total_m * cfg.ple_embed_dim];
            for (slot_indices, 0..) |si, bi| {
                const sl = &self.batch_slots[si].?;
                const toks = tokens_list[bi];
                const dst = all_emb[row_off[bi] * cfg.ple_embed_dim ..][0 .. toks.len * cfg.ple_embed_dim];
                self.weights.lookupEngramBatch(toks, sl.ple_prev[0..hist_len], dst);
            }
        }
    }

    fn encodePleEngramIfGpu(self: *Qwen4MetalSession, enc: *ComputeEncoder, seq_len: usize) MetalError!void {
        if (!self.weights.hasGpuEngram()) return;
        const mm = &self.weights.engram_mmap.?;
        const gpu_buf = &self.weights.engram_gpu_buf.?;
        const n_heads = mm.hash_spec.ngram_heads;
        if (mm.format == .ngram_hint4) {
            if (self.turbonax_kgdag_rt == null) {
                self.turbonax_kgdag_rt = turbonax_kgdag.TurboNaxKgdagRuntime.init(self.allocator) catch
                    return error.LibraryLoadFailed;
            }
            var w_offs_u64: [16]u64 = @splat(0);
            for (0..n_heads) |h| w_offs_u64[h] = @intCast(mm.weight_offs[h]);
            _ = self.turbonax_kgdag_rt.?.encodePleGatherHint4F32IntoRefract(
                enc,
                BufferSlice.whole(gpu_buf),
                BufferSlice.whole(self.curPleRowIds().?),
                BufferSlice.whole(self.curPleEmb().?),
                w_offs_u64[0..n_heads],
                @intCast(seq_len),
                @intCast(n_heads),
                @intCast(mm.head_dim),
            ) catch return error.CommandExecutionFailed;
        } else {
            try self.qwen4_kernels.encodePleEngramGatherA8G64(
                enc,
                BufferSlice.whole(gpu_buf),
                BufferSlice.whole(self.curPleRowIds().?),
                BufferSlice.whole(self.curPleEmb().?),
                mm.weight_offs[0..n_heads],
                mm.scales_offs[0..n_heads],
                mm.biases_offs[0..n_heads],
                seq_len,
                n_heads,
                mm.head_dim,
                mm.groups_per_row,
            );
        }
        enc.memoryBarrier();
    }

    inline fn curTokBuf(self: *Qwen4MetalSession) *Buffer {
        return &self.tok_bufs[self.tok_buf_idx];
    }

    inline fn activeLastHyper(self: *const Qwen4MetalSession) *const Buffer {
        if (self.last_hyper_override_row0) {
            if (self.verify_pre_mixer_hyper) |*vh| return vh;
        }
        return &self.last_pre_mixer_hyper.?;
    }

    pub fn hasMtp(self: *const Qwen4MetalSession) bool {
        return self.weights.mtp != null and self.mtp_qsa_state != null;
    }

    pub fn setMtpEnabled(self: *Qwen4MetalSession, enabled: bool) void {
        self.mtp_enabled = enabled and (self.weights.mtp != null);
    }

    pub fn setMtpPos(self: *Qwen4MetalSession, new_pos: usize) void {
        self.mtp_pos = new_pos;
    }

    /// Waits for any in-flight asynchronously submitted prefill or MTP ingest command buffer to complete.
    pub fn waitInFlightPrefill(self: *Qwen4MetalSession) MetalError!void {
        if (self.in_flight_prefill_cmd) |*prev| {
            defer {
                prev.deinit();
                self.in_flight_prefill_cmd = null;
                self.in_flight_is_mtp_ingest = false;
            }
            _ = try prev.wait(null, "qwen4_prefill_async");
        }
    }

    fn encodeCopyF32HyperRows(
        self: *const Qwen4MetalSession,
        enc: *ComputeEncoder,
        src: BufferSlice,
        dst: BufferSlice,
        num_rows: usize,
    ) MetalError!void {
        if (num_rows == 0) return;
        const halfs_per_row = self.weights.config.hcDim() * 2;
        const sub: usize = if (num_rows <= 64 and (halfs_per_row % 32 == 0)) 32 else 1;
        try self.qwen4_kernels.encodeCopyF16Rows(
            enc,
            src,
            dst,
            0,
            0,
            num_rows * sub,
            halfs_per_row / sub,
        );
    }

    pub fn reset(self: *Qwen4MetalSession) MetalError!void {
        try self.waitInFlightPrefill();
        self.pos = 0;
        self.mtp_pos = 0;
        self.mrope_pos_offset = 0;
        self.ple_active = 0;
        self.ple_emb_idx = 0;
        self.tok_buf_idx = 0;
        self.tap_last_rows = 0;
        self.last_hyper_override_row0 = false;
        self.verify_hyper_rows = 0;
        self.pending_commit_replay = null;
        @memset(&self.ple_prev, self.weights.config.eos_token_id);
        if (self.verify_snap) |*vs| {
            vs.valid = false;
            vs.ping_pong_m2 = false;
            vs.ping_pong_multi = false;
            vs.cap_active = 0;
        }

        for (self.layer_states) |*st| {
            switch (st.*) {
                .linear_attention => |*g| {
                    g.conv_active = 0;
                    g.ssm_active = 0;
                    @memset(try g.conv_state[0].asBytesMut(), 0);
                    @memset(try g.conv_state[1].asBytesMut(), 0);
                    @memset(try g.conv_state[2].asBytesMut(), 0);
                    @memset(try g.ssm_state[0].asBytesMut(), 0);
                    @memset(try g.ssm_state[1].asBytesMut(), 0);
                },
                .full_attention => |*q| {
                    q.tail_active = 0;
                },
            }
        }
        if (self.mtp_qsa_state) |*mq| mq.tail_active = 0;
        if (self.ple_conv_state) |*arr| {
            @memset(try arr[0].asBytesMut(), 0);
            @memset(try arr[1].asBytesMut(), 0);
        }
        if (self.kv_cap > self.initial_kv_cap *| 4) {
            try self.shrinkQsaToInitialCapacity();
        }
    }

    fn shrinkQsaToInitialCapacity(self: *Qwen4MetalSession) MetalError!void {
        const target = self.initial_kv_cap;
        if (target == 0 or self.kv_cap <= target) return;

        const cfg = &self.weights.config;
        const num_qsa = cfg.numFullAttnLayers();
        const new_qsa = self.allocator.alloc(QsaLayerState, num_qsa) catch return MetalError.BufferAllocationFailed;
        defer self.allocator.free(new_qsa);
        var built: usize = 0;
        errdefer {
            for (0..built) |i| new_qsa[i].deinit();
        }
        for (0..num_qsa) |i| {
            new_qsa[i] = try QsaLayerState.init(self.device, cfg, target, self.scfg.kv_precision);
            built += 1;
        }

        var new_mtp_qsa: ?QsaLayerState = null;
        errdefer if (new_mtp_qsa) |*q| q.deinit();
        if (self.mtp_qsa_state != null) {
            new_mtp_qsa = try QsaLayerState.init(self.device, cfg, target, self.scfg.kv_precision);
        }

        var needed_blocks_cap = target;
        for (self.batch_slots) |bs_opt| {
            if (bs_opt) |bs| needed_blocks_cap = @max(needed_blocks_cap, bs.kv_cap);
        }
        const target_blocks = @max(@as(usize, 1), (needed_blocks_cap + cfg.indexer_compress_ratio - 1) / cfg.indexer_compress_ratio);
        const target_tile_rows = computeQsaScoreTileRows(self.max_batch, target_blocks);
        var new_scores: ?Buffer = null;
        errdefer if (new_scores) |*b| b.deinit();
        if (target_blocks < self.idx_scores_max_blocks or target_tile_rows != self.idx_scores_tile_rows) {
            new_scores = try self.device.allocPrivate(target_tile_rows * target_blocks * @sizeOf(f32));
        }

        var qi: usize = 0;
        for (self.layer_states) |*st| {
            if (st.* == .full_attention) {
                st.full_attention.deinit();
                st.full_attention = new_qsa[qi];
                qi += 1;
            }
        }
        if (new_mtp_qsa) |nm| {
            self.mtp_qsa_state.?.deinit();
            self.mtp_qsa_state = nm;
        }
        if (new_scores) |ns| {
            self.idx_scores_buf.deinit();
            self.idx_scores_buf = ns;
            self.idx_scores_max_blocks = target_blocks;
            self.idx_scores_tile_rows = target_tile_rows;
        }
        for (&self.prefix_ckpts) |*ck_opt| {
            if (ck_opt.*) |*ck| {
                if (!ck.has_qsa_kv) ck.valid = false;
            }
        }
        self.kv_cap = target;
    }

    /// Configures Qwen4 hidden-state tapping for DFlash-2 (e.g. `[19, 23, 27, 31, 35]`).
    /// Taps `self.mixed_buf` right after `layer[L + 1].attn_hc` (the learned collapsed HC mix —
    /// NEVER `hyper_buf.mean()`!). Lazily allocates `[max_batch, num_taps * D] f32`.
    pub fn setHiddenTapLayers(self: *Qwen4MetalSession, layer_indices: []const u16) !void {
        if (layer_indices.len > MAX_TAP_LAYERS) return error.InvalidConfig;
        const num_layers = self.weights.config.num_hidden_layers;
        for (layer_indices) |li| {
            if (li >= num_layers) return error.InvalidConfig;
        }
        const needed = layer_indices.len;
        if (needed > 0 and (self.tap_hidden_buf == null or self.tap_buf_num_taps < needed)) {
            const bytes = self.max_batch * needed * self.weights.config.hidden_size * @sizeOf(f32);
            const new_buf = try self.device.allocPrivate(bytes);
            if (self.tap_hidden_buf) |*old| old.deinit();
            self.tap_hidden_buf = new_buf;
            self.tap_buf_num_taps = needed;
        }
        if (needed > 0) {
            @memcpy(self.tap_layers[0..needed], layer_indices);
        }
        self.num_tap_layers = needed;
        self.tap_last_rows = 0;
    }

    /// Returns a GPU `BufferSlice` covering `[count, num_taps * D]` FP32 tapped hidden states
    /// from the most recent chunk/decode/verify pass, or `null` if disabled/out of range.
    pub fn tappedHiddenRange(self: *const Qwen4MetalSession, count: usize) ?BufferSlice {
        if (self.num_tap_layers == 0 or count == 0 or count > self.tap_last_rows) return null;
        const buf = &(self.tap_hidden_buf orelse return null);
        return BufferSlice.whole(buf);
    }

    /// Returns a GPU `BufferSlice` covering the last `tail_count` rows of the most recent pass.
    pub fn tappedHiddenTailRange(self: *const Qwen4MetalSession, tail_count: usize) ?BufferSlice {
        if (self.num_tap_layers == 0 or tail_count == 0 or tail_count > self.tap_last_rows) return null;
        const buf = &(self.tap_hidden_buf orelse return null);
        const start_row = self.tap_last_rows - tail_count;
        const row_bytes: u64 = @intCast(self.num_tap_layers * self.weights.config.hidden_size * @sizeOf(f32));
        return BufferSlice.at(buf, @as(u64, @intCast(start_row)) * row_bytes);
    }

    /// Returns a zero-VRAM-duplication `TargetSharedRef` sharing Qwen4's Affine-U8-G64 `embed_tokens`
    /// and HINT8-B256 `lm_head` with `DFlash2MetalSession`.
    pub fn sharedDFlash2Ref(
        self: *const Qwen4MetalSession,
        lm_head_view_storage: *qwen38.gdn_metal.MetalLinearWeight,
    ) !qwen38.dflash2.TargetSharedRef {
        const lm = &(self.weights.lm_head orelse return error.InvalidConfig);
        lm_head_view_storage.* = lm.asLinearWeightView();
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

    /// Runs a single prefill chunk (size `<= max_prefill_chunk`) so callers can stream
    /// hidden-state taps into `DFlash2MetalSession` chunk-by-chunk (skipping tokens outside
    /// DFlash-2's sliding window!).
    pub fn prefillChunk(
        self: *Qwen4MetalSession,
        tokens: []const u32,
        compute_logits: bool,
    ) !?[]const f32 {
        return self.prefillChunkOverlapped(tokens, compute_logits, false, null);
    }

    /// Runs a single prefill chunk with double-buffered async PLE Engram prefetch overlap
    /// for the next chunk (`next_ple_tokens`).
    pub fn prefillChunkOverlapped(
        self: *Qwen4MetalSession,
        tokens: []const u32,
        compute_logits: bool,
        ple_preloaded: bool,
        next_ple_tokens: ?[]const u32,
    ) !?[]const f32 {
        if (tokens.len == 0) return error.EmptyPrompt;
        if (tokens.len > self.max_batch) return error.ContextLengthExceeded;
        try self.ensureQsaCapacity(self.pos + tokens.len);
        try self.runChunkInternal(
            tokens,
            compute_logits,
            false,
            null,
            self.mtp_enabled and self.weights.mtp != null,
            null,
            ple_preloaded,
            next_ple_tokens,
            .none,
            false,
        );
        if (!compute_logits) return null;
        return (try self.logits_buf.asSliceConst(f32))[0..self.weights.config.vocab_size];
    }

    /// Greedy prefill chunk fast path: computes GPU Split-V argmax inside the same CB as the final
    /// prefill chunk and returns the winning token ID directly (zero 1 MB logits memcpy / CPU scan!).
    /// Also leaves `logits_buf` populated so callers can copy `lastLogitsSlice()` after Token 0.
    pub fn prefillChunkOverlappedGreedy(
        self: *Qwen4MetalSession,
        tokens: []const u32,
        ple_preloaded: bool,
        next_ple_tokens: ?[]const u32,
    ) !u32 {
        if (tokens.len == 0) return error.EmptyPrompt;
        if (tokens.len > self.max_batch) return error.ContextLengthExceeded;
        try self.ensureQsaCapacity(self.pos + tokens.len);
        try self.runChunkInternal(
            tokens,
            true,
            false,
            null,
            self.mtp_enabled and self.weights.mtp != null,
            null,
            ple_preloaded,
            next_ple_tokens,
            .argmax,
            false,
        );
        return (try self.argmax_buf.asSliceConst(u32))[0];
    }

    /// Returns the most recently computed single-row FP32 logits (`[vocab_size]`).
    pub fn lastLogitsSlice(self: *const Qwen4MetalSession) ![]const f32 {
        return (try self.logits_buf.asSliceConst(f32))[0..self.weights.config.vocab_size];
    }

    /// Submits a non-final, non-tapped prefill chunk asynchronously (2-deep double-buffered
    /// pipeline) so the next chunk's PLE lookup & CB encoding overlap with GPU execution and
    /// consecutive chunks execute back-to-back with zero CPU-GPU sync bubbles.
    pub fn prefillChunkAsync(
        self: *Qwen4MetalSession,
        tokens: []const u32,
        ple_preloaded: bool,
        next_ple_tokens: ?[]const u32,
    ) !void {
        if (tokens.len == 0) return error.EmptyPrompt;
        if (tokens.len > self.max_batch) return error.ContextLengthExceeded;
        try self.ensureQsaCapacity(self.pos + tokens.len);
        const use_mtp_sync = self.mtp_enabled and self.weights.mtp != null;
        try self.runChunkInternal(
            tokens,
            false,
            false,
            null,
            use_mtp_sync,
            null,
            ple_preloaded,
            next_ple_tokens,
            .none,
            true,
        );
    }

    pub fn prefill(self: *Qwen4MetalSession, tokens: []const u32) ![]const f32 {
        if (tokens.len == 0) return error.EmptyPrompt;
        try self.ensureQsaCapacity(self.pos + tokens.len);
        errdefer self.waitInFlightPrefill() catch {};

        const use_mtp_sync = self.mtp_enabled and self.weights.mtp != null;
        var off: usize = 0;
        var ple_preloaded = false;
        while (off < tokens.len) {
            const chunk_len = @min(self.scfg.max_prefill_chunk, tokens.len - off);
            const next_off = off + chunk_len;
            const is_last = (next_off == tokens.len);
            const next_tokens: ?[]const u32 = if (!is_last)
                tokens[next_off .. next_off + @min(self.scfg.max_prefill_chunk, tokens.len - next_off)]
            else
                null;
            try self.runChunkInternal(tokens[off..next_off], is_last, false, null, use_mtp_sync, null, ple_preloaded, next_tokens, .none, !is_last);
            ple_preloaded = (next_tokens != null);
            off = next_off;
        }
        return (try self.logits_buf.asSliceConst(f32))[0..self.weights.config.vocab_size];
    }

    pub fn prefillGreedy(self: *Qwen4MetalSession, tokens: []const u32) !u32 {
        if (tokens.len == 0) return error.EmptyPrompt;
        try self.ensureQsaCapacity(self.pos + tokens.len);
        errdefer self.waitInFlightPrefill() catch {};

        const use_mtp_sync = self.mtp_enabled and self.weights.mtp != null;
        var off: usize = 0;
        var ple_preloaded = false;
        while (off < tokens.len) {
            const chunk_len = @min(self.scfg.max_prefill_chunk, tokens.len - off);
            const next_off = off + chunk_len;
            const is_last = (next_off == tokens.len);
            const next_tokens: ?[]const u32 = if (!is_last)
                tokens[next_off .. next_off + @min(self.scfg.max_prefill_chunk, tokens.len - next_off)]
            else
                null;
            try self.runChunkInternal(
                tokens[off..next_off],
                is_last,
                false,
                null,
                use_mtp_sync,
                null,
                ple_preloaded,
                next_tokens,
                if (is_last) .argmax else .none,
                !is_last,
            );
            ple_preloaded = (next_tokens != null);
            off = next_off;
        }
        return (try self.argmax_buf.asSliceConst(u32))[0];
    }

    fn copyQsaStatePrefix(
        blit: *metal.BlitEncoder,
        cfg: *const Qwen4Config,
        old: *const QsaLayerState,
        new: *const QsaLayerState,
        used_pos: usize,
    ) MetalError!void {
        const copy_len = @min(used_pos, old.padded_seq);
        if (copy_len == 0) return;

        const elem_bytes: usize = if (old.kv_precision == .i8) 1 else @sizeOf(f32);
        const row_bytes: u64 = @as(u64, copy_len) * @as(u64, cfg.head_dim) * @as(u64, elem_bytes);
        const old_head_stride: u64 = @as(u64, old.padded_seq) * @as(u64, cfg.head_dim) * @as(u64, elem_bytes);
        const new_head_stride: u64 = @as(u64, new.padded_seq) * @as(u64, cfg.head_dim) * @as(u64, elem_bytes);
        const n_kv_groups: u64 = @intCast((cfg.head_dim + 63) / 64);

        for (0..cfg.num_key_value_heads) |h| {
            const old_off = @as(u64, h) * old_head_stride;
            const new_off = @as(u64, h) * new_head_stride;
            try blit.copy(&old.k_cache, old_off, &new.k_cache, new_off, row_bytes);
            try blit.copy(&old.v_cache, old_off, &new.v_cache, new_off, row_bytes);
            if (old.kv_precision == .i8) {
                const sc_bytes: u64 = @as(u64, copy_len) * n_kv_groups * @sizeOf(f16);
                const old_sc_off: u64 = @as(u64, h) * @as(u64, old.padded_seq) * n_kv_groups * @sizeOf(f16);
                const new_sc_off: u64 = @as(u64, h) * @as(u64, new.padded_seq) * n_kv_groups * @sizeOf(f16);
                try blit.copy(&old.k_scales.?, old_sc_off, &new.k_scales.?, new_sc_off, sc_bytes);
                try blit.copy(&old.v_scales.?, old_sc_off, &new.v_scales.?, new_sc_off, sc_bytes);
            }
        }

        const old_tail = old.curTailConst();
        try blit.copy(old_tail, 0, new.curTailConst(), 0, old_tail.logical_bytes);

        const used_blks = copy_len / cfg.indexer_compress_ratio;
        if (used_blks > 0) {
            const blk_k_bytes: u64 = @as(u64, used_blks) * @as(u64, cfg.indexer_head_dim) * @sizeOf(f16);
            try blit.copy(&old.idx_block_k, 0, &new.idx_block_k, 0, blk_k_bytes);
        }
    }

    /// Grows all QSA KV caches, indexer caches, and `idx_scores_buf` on demand up to `scfg.max_seq`
    /// (up to 1M tokens) while preserving all active tokens and saved prefix checkpoints bit-for-bit.
    pub fn ensureQsaCapacity(self: *Qwen4MetalSession, needed_seq: usize) !void {
        if (needed_seq > self.scfg.max_seq) return error.ContextLengthExceeded;
        if (needed_seq <= self.kv_cap) return;
        try self.waitInFlightPrefill();

        const cfg = &self.weights.config;
        const max_padded = ((self.scfg.max_seq + 31) / 32) * 32;
        var target = @max(self.kv_cap * 2, needed_seq);
        target = ((target + 31) / 32) * 32;
        if (target > max_padded) target = max_padded;

        // Preserve both current live positions and all saved prefix checkpoints.
        var live_main_pos = self.pos;
        var live_mtp_pos = self.mtp_pos;
        for (self.prefix_ckpts) |slot| {
            if (slot) |ck| {
                if (ck.valid) {
                    if (ck.saved_pos > live_main_pos) live_main_pos = ck.saved_pos;
                    if (ck.saved_mtp_pos > live_mtp_pos) live_mtp_pos = ck.saved_mtp_pos;
                }
            }
        }

        const num_qsa = cfg.numFullAttnLayers();
        const new_qsa = try self.allocator.alloc(QsaLayerState, num_qsa);
        defer self.allocator.free(new_qsa);
        var built: usize = 0;
        errdefer {
            for (0..built) |i| new_qsa[i].deinit();
        }
        for (0..num_qsa) |i| {
            new_qsa[i] = try QsaLayerState.init(self.device, cfg, target, self.scfg.kv_precision);
            built += 1;
        }

        var new_mtp_qsa: ?QsaLayerState = null;
        errdefer if (new_mtp_qsa) |*q| q.deinit();
        if (self.mtp_qsa_state != null) {
            new_mtp_qsa = try QsaLayerState.init(self.device, cfg, target, self.scfg.kv_precision);
        }

        const new_max_blocks = @max(@as(usize, 1), (target + cfg.indexer_compress_ratio - 1) / cfg.indexer_compress_ratio);
        const new_tile_rows = computeQsaScoreTileRows(self.max_batch, new_max_blocks);
        var new_scores: ?Buffer = null;
        errdefer if (new_scores) |*b| b.deinit();
        if (new_max_blocks > self.idx_scores_max_blocks) {
            new_scores = try self.device.allocPrivate(new_tile_rows * new_max_blocks * @sizeOf(f32));
        }

        if (live_main_pos > 0 or (new_mtp_qsa != null and live_mtp_pos > 0)) {
            var cmd = try self.device.beginCommandBuffer();
            defer cmd.deinit();
            {
                var blit = try cmd.beginBlitEncoder();
                errdefer blit.end();
                if (live_main_pos > 0) {
                    var qi: usize = 0;
                    for (self.layer_states) |*st| {
                        if (st.* == .full_attention) {
                            try copyQsaStatePrefix(&blit, cfg, &st.full_attention, &new_qsa[qi], live_main_pos);
                            qi += 1;
                        }
                    }
                }
                if (new_mtp_qsa) |*nm| {
                    if (live_mtp_pos > 0) {
                        try copyQsaStatePrefix(&blit, cfg, &self.mtp_qsa_state.?, nm, live_mtp_pos);
                    }
                }
                blit.end();
            }
            _ = try cmd.commitAndWait(null, "qwen4_grow_qsa_kv");
        }

        // Commit swap (infallible past this point)
        var qi: usize = 0;
        for (self.layer_states) |*st| {
            if (st.* == .full_attention) {
                st.full_attention.deinit();
                st.full_attention = new_qsa[qi];
                qi += 1;
            }
        }
        if (new_mtp_qsa) |nm| {
            self.mtp_qsa_state.?.deinit();
            self.mtp_qsa_state = nm;
        }
        if (new_scores) |ns| {
            self.idx_scores_buf.deinit();
            self.idx_scores_buf = ns;
            self.idx_scores_max_blocks = new_max_blocks;
            self.idx_scores_tile_rows = new_tile_rows;
        }
        self.kv_cap = target;
    }

    /// Lazily allocates a continuous-batch slot (`0..MAX_BATCH_SLOTS-1`) on first multi-stream use,
    /// keeping single-stream memory footprint completely untouched.
    pub fn ensureBatchSlot(self: *Qwen4MetalSession, slot_idx: usize) !void {
        if (slot_idx >= MAX_BATCH_SLOTS) return error.InvalidConfig;
        if (self.batch_slots[slot_idx] != null) return;
        const cfg = &self.weights.config;
        const init_raw: usize = @min(self.scfg.max_seq, @min(self.scfg.initial_kv_cap orelse BATCH_INITIAL_QSA_KV_CAP, BATCH_INITIAL_QSA_KV_CAP));
        const init_kv_cap: usize = @max(@as(usize, 32), ((init_raw + 31) / 32) * 32);
        self.batch_slots[slot_idx] = try BatchSlotState.init(
            self.allocator,
            self.device,
            cfg,
            init_kv_cap,
            self.scfg.kv_precision,
        );
    }

    pub fn resetBatchSlot(self: *Qwen4MetalSession, slot_idx: usize) !void {
        try self.waitInFlightPrefill();
        try self.ensureBatchSlot(slot_idx);
        const slot = &self.batch_slots[slot_idx].?;
        try slot.reset(&self.weights.config);
        slot.active = true;
    }

    pub fn releaseBatchSlot(self: *Qwen4MetalSession, slot_idx: usize) void {
        if (slot_idx >= MAX_BATCH_SLOTS) return;
        if (self.batch_slots[slot_idx]) |*slot| {
            slot.active = false;
            if (slot_idx != 0 or slot.kv_cap > BATCH_INITIAL_QSA_KV_CAP) {
                slot.deinit(self.allocator);
                self.batch_slots[slot_idx] = null;
            }
        }
    }

    pub fn batchSlotPos(self: *const Qwen4MetalSession, slot_idx: usize) usize {
        if (slot_idx >= MAX_BATCH_SLOTS) return 0;
        if (self.batch_slots[slot_idx]) |slot| return slot.pos;
        return 0;
    }

    pub fn batchSlotHasMtpState(self: *const Qwen4MetalSession, slot_idx: usize) bool {
        if (slot_idx >= MAX_BATCH_SLOTS) return false;
        if (self.batch_slots[slot_idx]) |slot| {
            return slot.active and slot.mtp_qsa_state != null and slot.last_pre_mixer_hyper != null and
                slot.pos > 0 and slot.mtp_pos + 1 == slot.pos;
        }
        return false;
    }

    fn ensureMtpBatchBuffers(self: *Qwen4MetalSession) MetalError!*MtpBatchBuffers {
        if (self.mtp_batch_bufs == null) {
            self.mtp_batch_bufs = try MtpBatchBuffers.init(self.device, self.weights.config.hcDim());
        }
        return &self.mtp_batch_bufs.?;
    }

    pub fn ensureSlotQsaCapacity(self: *Qwen4MetalSession, slot_idx: usize, needed_seq: usize) !void {
        if (slot_idx >= MAX_BATCH_SLOTS) return error.InvalidConfig;
        if (needed_seq > self.scfg.max_seq) return error.ContextLengthExceeded;
        try self.ensureBatchSlot(slot_idx);
        const slot = &self.batch_slots[slot_idx].?;
        if (needed_seq <= slot.kv_cap) return;
        try self.waitInFlightPrefill();

        const cfg = &self.weights.config;
        const max_padded = ((self.scfg.max_seq + 31) / 32) * 32;
        var target = @max(slot.kv_cap * 2, needed_seq);
        target = ((target + 31) / 32) * 32;
        if (target > max_padded) target = max_padded;

        const num_qsa = cfg.numFullAttnLayers();
        const new_qsa = try self.allocator.alloc(QsaLayerState, num_qsa);
        defer self.allocator.free(new_qsa);
        var built: usize = 0;
        errdefer {
            for (0..built) |i| new_qsa[i].deinit();
        }
        for (0..num_qsa) |i| {
            new_qsa[i] = try QsaLayerState.init(self.device, cfg, target, self.scfg.kv_precision);
            built += 1;
        }
        var new_mtp_qsa: ?QsaLayerState = null;
        errdefer if (new_mtp_qsa) |*mq| mq.deinit();
        if (slot.mtp_qsa_state != null) {
            new_mtp_qsa = try QsaLayerState.init(self.device, cfg, target, self.scfg.kv_precision);
        }

        const new_max_blocks = @max(@as(usize, 1), (target + cfg.indexer_compress_ratio - 1) / cfg.indexer_compress_ratio);
        const new_tile_rows = computeQsaScoreTileRows(self.max_batch, new_max_blocks);
        var new_scores: ?Buffer = null;
        errdefer if (new_scores) |*b| b.deinit();
        if (new_max_blocks > self.idx_scores_max_blocks) {
            new_scores = try self.device.allocPrivate(new_tile_rows * new_max_blocks * @sizeOf(f32));
        }

        if (slot.pos > 0 or slot.mtp_pos > 0) {
            var cmd = try self.device.beginCommandBuffer();
            defer cmd.deinit();
            {
                var blit = try cmd.beginBlitEncoder();
                errdefer blit.end();
                if (slot.pos > 0) {
                    var qi: usize = 0;
                    for (slot.layer_states) |*st| {
                        if (st.* == .full_attention) {
                            try copyQsaStatePrefix(&blit, cfg, &st.full_attention, &new_qsa[qi], slot.pos);
                            qi += 1;
                        }
                    }
                }
                if (slot.mtp_qsa_state) |*old_mq| {
                    if (new_mtp_qsa) |*nm| {
                        if (slot.mtp_pos > 0) {
                            try copyQsaStatePrefix(&blit, cfg, old_mq, nm, slot.mtp_pos);
                        }
                    }
                }
                blit.end();
            }
            _ = try cmd.commitAndWait(null, "qwen4_grow_slot_qsa_kv");
        }

        var qi: usize = 0;
        for (slot.layer_states) |*st| {
            if (st.* == .full_attention) {
                st.full_attention.deinit();
                st.full_attention = new_qsa[qi];
                qi += 1;
            }
        }
        if (new_mtp_qsa) |nm| {
            slot.mtp_qsa_state.?.deinit();
            slot.mtp_qsa_state = nm;
        }
        if (new_scores) |ns| {
            self.idx_scores_buf.deinit();
            self.idx_scores_buf = ns;
            self.idx_scores_max_blocks = new_max_blocks;
            self.idx_scores_tile_rows = new_tile_rows;
        }
        slot.kv_cap = target;
    }

    /// Copies a live single-stream session (`src` — either `self` or `guest_session`) into batch
    /// slot `slot_idx` via a single GPU BlitEncoder, leaving `src` and all prefix checkpoints intact.
    pub fn copyFromSessionToBatchSlot(self: *Qwen4MetalSession, slot_idx: usize, src: *Qwen4MetalSession) !void {
        try src.waitInFlightPrefill();
        try src.flushPendingReplay();
        try self.waitInFlightPrefill();
        try self.ensureBatchSlot(slot_idx);
        try self.ensureSlotQsaCapacity(slot_idx, @max(@as(usize, 1), src.pos + 1));

        const cfg = &self.weights.config;
        const slot = &self.batch_slots[slot_idx].?;
        const copy_mtp = (src.mtp_enabled or self.mtp_enabled) and self.weights.mtp != null and
            src.mtp_qsa_state != null and src.last_pre_mixer_hyper != null and
            src.pos > 0 and src.mtp_pos + 1 == src.pos;
        if (copy_mtp) {
            try slot.ensureMtpState(self.device, cfg, self.scfg.kv_precision);
        }
        var cmd = try self.device.beginCommandBuffer();
        defer cmd.deinit();
        {
            var blit = try cmd.beginBlitEncoder();
            errdefer blit.end();
            for (src.layer_states, slot.layer_states) |*src_st, *dst_st| {
                switch (src_st.*) {
                    .linear_attention => |*sg| {
                        const dg = &dst_st.linear_attention;
                        dg.conv_active = 0;
                        dg.ssm_active = 0;
                        const sc = sg.curConv();
                        const ss = sg.curSsm();
                        try blit.copy(sc, 0, &dg.conv_state[0], 0, sc.logical_bytes);
                        try blit.copy(ss, 0, &dg.ssm_state[0].?, 0, ss.logical_bytes);
                    },
                    .full_attention => |*sq| {
                        dst_st.full_attention.tail_active = 0;
                        try copyQsaStatePrefix(&blit, cfg, sq, &dst_st.full_attention, src.pos);
                    },
                }
            }
            if (src.curPleConv()) |sp| {
                slot.ple_active = 0;
                if (slot.ple_conv_state[0]) |*dp| {
                    try blit.copy(sp, 0, dp, 0, sp.logical_bytes);
                }
            }
            if (copy_mtp) {
                const smq = &src.mtp_qsa_state.?;
                const dmq = &slot.mtp_qsa_state.?;
                dmq.tail_active = 0;
                if (src.mtp_pos > 0) {
                    try copyQsaStatePrefix(&blit, cfg, smq, dmq, src.mtp_pos);
                }
                const last_sl = src.activeLastHyperSlice();
                try blit.copy(last_sl.buffer, last_sl.offset, &slot.last_pre_mixer_hyper.?, 0, @as(u64, cfg.hcDim()) * @sizeOf(f32));
            }
            blit.end();
        }
        _ = try cmd.commitAndWait(null, "qwen4_handover_to_batch_slot");
        slot.pos = src.pos;
        slot.mtp_pos = if (copy_mtp) src.mtp_pos else 0;
        slot.verify_hyper_rows = 0;
        slot.last_hyper_override_row = null;
        slot.ple_prev = src.ple_prev;
        slot.pending_commit_replay = null;
        slot.last_verify_m = 0;
        slot.last_verify_ping_pong = false;
        if (slot.verify_snap) |*vs| {
            vs.valid = false;
            vs.ping_pong_m2 = false;
            vs.ping_pong_multi = false;
        }
        slot.active = true;
    }

    /// Restores a self-contained prefix checkpoint (`ck.valid and ck.has_qsa_kv`) directly into
    /// batch slot `slot_idx` via a single GPU BlitEncoder, leaving main session state untouched!
    pub fn restorePrefixCheckpointToBatchSlot(self: *Qwen4MetalSession, slot_idx: usize, ckpt_slot: usize) !void {
        try self.waitInFlightPrefill();
        if (ckpt_slot >= MAX_PREFIX_CHECKPOINTS) return error.InvalidConfig;
        const ck = &(self.prefix_ckpts[ckpt_slot] orelse return error.InvalidConfig);
        if (!ck.valid or !ck.has_qsa_kv) return error.InvalidConfig;
        const qsa_snaps = ck.saved_qsa_kv orelse return error.InvalidConfig;

        try self.ensureBatchSlot(slot_idx);
        try self.ensureSlotQsaCapacity(slot_idx, @max(@as(usize, 1), ck.saved_pos + 1));

        const cfg = &self.weights.config;
        const slot = &self.batch_slots[slot_idx].?;
        const restore_mtp = self.mtp_enabled and self.weights.mtp != null and
            ck.saved_mtp_qsa_kv != null and ck.saved_mtp_idx_raw_k_tail != null and
            ck.saved_last_hyper != null and ck.saved_pos > 0 and ck.saved_mtp_pos + 1 == ck.saved_pos;
        if (restore_mtp) {
            try slot.ensureMtpState(self.device, cfg, self.scfg.kv_precision);
        }
        var cmd = try self.device.beginCommandBuffer();
        defer cmd.deinit();
        {
            var blit = try cmd.beginBlitEncoder();
            errdefer blit.end();
            var gi: usize = 0;
            var qi: usize = 0;
            for (slot.layer_states) |*dst_st| {
                switch (dst_st.*) {
                    .linear_attention => |*dg| {
                        dg.conv_active = 0;
                        dg.ssm_active = 0;
                        try blit.copy(&ck.saved_conv[gi], 0, &dg.conv_state[0], 0, ck.saved_conv[gi].logical_bytes);
                        try blit.copy(&ck.saved_ssm[gi], 0, &dg.ssm_state[0].?, 0, ck.saved_ssm[gi].logical_bytes);
                        gi += 1;
                    },
                    .full_attention => |*dq| {
                        dq.tail_active = 0;
                        try qsa_snaps[qi].copyToQsaState(&blit, cfg, dq);
                        try blit.copy(&ck.saved_idx_raw_k_tail[qi], 0, &dq.idx_raw_k_tail[0], 0, ck.saved_idx_raw_k_tail[qi].logical_bytes);
                        qi += 1;
                    },
                }
            }
            if (ck.saved_ple_conv) |*sp| {
                slot.ple_active = 0;
                if (slot.ple_conv_state[0]) |*dp| {
                    try blit.copy(sp, 0, dp, 0, sp.logical_bytes);
                }
            }
            if (restore_mtp) {
                const dmq = &slot.mtp_qsa_state.?;
                dmq.tail_active = 0;
                try ck.saved_mtp_qsa_kv.?.copyToQsaState(&blit, cfg, dmq);
                try blit.copy(&ck.saved_mtp_idx_raw_k_tail.?, 0, &dmq.idx_raw_k_tail[0], 0, ck.saved_mtp_idx_raw_k_tail.?.logical_bytes);
                try blit.copy(&ck.saved_last_hyper.?, 0, &slot.last_pre_mixer_hyper.?, 0, ck.saved_last_hyper.?.logical_bytes);
            }
            blit.end();
        }
        _ = try cmd.commitAndWait(null, "qwen4_restore_prefix_to_batch_slot");
        slot.pos = ck.saved_pos;
        slot.mtp_pos = if (restore_mtp) ck.saved_mtp_pos else 0;
        slot.verify_hyper_rows = 0;
        slot.last_hyper_override_row = null;
        slot.ple_prev = ck.saved_ple_prev;
        slot.pending_commit_replay = null;
        slot.last_verify_m = 0;
        slot.last_verify_ping_pong = false;
        if (slot.verify_snap) |*vs| {
            vs.valid = false;
            vs.ping_pong_m2 = false;
            vs.ping_pong_multi = false;
        }
        slot.active = true;
    }

    fn ensureBatchArgmaxBuffers(self: *Qwen4MetalSession, min_rows: usize) MetalError!void {
        if (min_rows <= self.argmax_cap) return;
        const rows = @max(min_rows, MAX_BATCH_VERIFY_ROWS);
        var ab = try self.device.allocShared(rows * @sizeOf(u32));
        errdefer ab.deinit();
        var apb = try self.device.allocShared(rows * @sizeOf(f32));
        errdefer apb.deinit();
        const part_elems = rows * metal_kernels.ARGMAX_SPLITV_SPLITS;
        var pv = try self.device.allocPrivate(part_elems * @sizeOf(f32));
        errdefer pv.deinit();
        var pi = try self.device.allocPrivate(part_elems * @sizeOf(u32));
        errdefer pi.deinit();
        const ps = try self.device.allocPrivate(part_elems * @sizeOf(f32));

        self.argmax_part_sums.deinit();
        self.argmax_part_ids.deinit();
        self.argmax_part_vals.deinit();
        self.argmax_prob_buf.deinit();
        self.argmax_buf.deinit();
        self.argmax_buf = ab;
        self.argmax_prob_buf = apb;
        self.argmax_part_vals = pv;
        self.argmax_part_ids = pi;
        self.argmax_part_sums = ps;
        self.argmax_cap = rows;
    }

    fn ensureBatchLogitsBuffer(self: *Qwen4MetalSession, min_rows: usize) !void {
        const cfg = &self.weights.config;
        const m_cap: usize = @max(min_rows, @max(self.scfg.max_verify_tokens, @as(usize, 8)));
        const want_bytes = m_cap * cfg.vocab_size * @sizeOf(f32);
        if (self.verify_logits_buf) |*b| {
            if (b.logical_bytes >= want_bytes) return;
            b.deinit();
            self.verify_logits_buf = null;
        }
        self.verify_logits_buf = try self.device.allocShared(want_bytes);
    }

    /// Prefills one chunk into batch slot `slot_idx` using the full W8A8 NAX / WY-64 / BQ4 pipeline,
    /// leaving main session state, prefix checkpoints, and hidden taps completely untouched.
    pub fn prefillSlotChunk(
        self: *Qwen4MetalSession,
        slot_idx: usize,
        tokens: []const u32,
        compute_logits: bool,
    ) !?[]const f32 {
        if (slot_idx >= MAX_BATCH_SLOTS) return error.InvalidConfig;
        if (tokens.len == 0) return error.EmptyPrompt;
        if (tokens.len > self.max_batch) return error.ContextLengthExceeded;
        try self.waitInFlightPrefill();
        const slot = &(self.batch_slots[slot_idx] orelse return error.InvalidConfig);
        if (!slot.active) return error.InvalidConfig;
        try self.ensureSlotQsaCapacity(slot_idx, slot.pos + tokens.len);

        const cfg = &self.weights.config;
        const seq_len = tokens.len;
        const d = cfg.hidden_size;
        const hc = cfg.hc_count;
        const hc_dim = cfg.hcDim();
        const row_bytes: u64 = @as(u64, hc_dim) * @sizeOf(f32);
        const row_bytes_f16: u64 = @as(u64, hc_dim) * @sizeOf(f16);

        const use_f16_hyper = (seq_len >= 64) and
            self.useW8A8Nax(seq_len) and
            (cfg.hidden_size % 64 == 0) and
            (cfg.hc_lowrank == HINT8_BLOCK_SIZE) and
            self.qwen4_kernels.hasF16HyperKernels();

        const tok_buf = self.curTokBuf();
        const tok_dst = try tok_buf.asSliceMut(u32);
        @memcpy(tok_dst[0..seq_len], tokens);

        const save_slot_mtp = self.mtp_enabled and self.weights.mtp != null;
        const do_slot_mtp_sync = save_slot_mtp and (slot.pos > 0 or seq_len >= 2);
        if (save_slot_mtp) {
            try slot.ensureMtpState(self.device, cfg, self.scfg.kv_precision);
        }

        if (cfg.has_ple) {
            const hist_len = cfg.ngram_size - 1;
            try self.preparePleInputSingle(tokens, slot.ple_prev[0..hist_len], false);
        }

        var cmd = try self.device.beginCommandBuffer();
        defer cmd.deinit();
        {
            var enc = try cmd.beginComputeEncoderConcurrent();
            errdefer enc.end();

            if (slot.pending_commit_replay != null) {
                try self.encodeSlotPendingReplayCompute(&enc, slot);
                enc.memoryBarrier();
                self.finishSlotPendingReplayStateSwap(slot);
            }

            if (do_slot_mtp_sync and slot.pos > 0) {
                try self.encodeCopyF32HyperRows(&enc, slot.activeLastHyperSlice(cfg), BufferSlice.whole(&self.mtp_in_hyper.?), 1);
            }

            if (use_f16_hyper) {
                try self.qwen4_kernels.encodeEmbedTileF16(
                    &enc,
                    BufferSlice.whole(tok_buf),
                    self.weights.embed_tokens.weightsSlice(),
                    self.weights.embed_tokens.scalesSlice(),
                    self.weights.embed_tokens.biasesSlice(),
                    BufferSlice.whole(&self.hyper_buf),
                    seq_len,
                    d,
                    hc,
                );
            } else {
                try self.qwen4_kernels.encodeEmbedTile(
                    &enc,
                    BufferSlice.whole(tok_buf),
                    self.weights.embed_tokens.weightsSlice(),
                    self.weights.embed_tokens.scalesSlice(),
                    self.weights.embed_tokens.biasesSlice(),
                    BufferSlice.whole(&self.hyper_buf),
                    seq_len,
                    d,
                    hc,
                );
            }
            enc.memoryBarrier();

            const slot_ple_cur: ?*Buffer = slot.curPleConv();
            const slot_ple_alt: ?*Buffer = slot.altPleConv();
            for (0..cfg.num_hidden_layers) |li| {
                if (cfg.has_ple and li == cfg.ple_layer_idx) {
                    try self.encodePleLayerWithState(&enc, seq_len, .none, null, use_f16_hyper, slot_ple_cur, slot_ple_alt, &slot.ple_active);
                }
                var view = LayerStateView.fromBatch(&slot.layer_states[li]);
                try self.encodeDecoderLayerView(
                    &enc,
                    &self.weights.layers[li],
                    null,
                    &view,
                    li,
                    seq_len,
                    slot.pos,
                    slot.pos,
                    .{},
                    null,
                    .none,
                    use_f16_hyper,
                    0,
                    0,
                );
            }

            if (self.needsFinalLayerTap()) {
                try self.encodeHcForward(&enc, &self.weights.hc_mixer, seq_len, use_f16_hyper);
                try self.encodeFinalLayerTapIfNeeded(&enc, seq_len);
            }
            if (save_slot_mtp) {
                if (use_f16_hyper) {
                    const last_f16 = BufferSlice.at(&self.hyper_buf, @as(u64, seq_len - 1) * row_bytes_f16);
                    try self.qwen4_kernels.encodeF16ToF32(&enc, last_f16, BufferSlice.whole(&slot.last_pre_mixer_hyper.?), hc_dim);
                    if (do_slot_mtp_sync) {
                        if (slot.pos == 0) {
                            try self.qwen4_kernels.encodeF16ToF32(&enc, BufferSlice.whole(&self.hyper_buf), BufferSlice.whole(&self.mtp_in_hyper.?), (seq_len - 1) * hc_dim);
                        } else if (seq_len > 1) {
                            try self.qwen4_kernels.encodeF16ToF32(&enc, BufferSlice.whole(&self.hyper_buf), BufferSlice.at(&self.mtp_in_hyper.?, row_bytes), (seq_len - 1) * hc_dim);
                        }
                    }
                    enc.memoryBarrier();
                } else {
                    try self.encodeCopyF32HyperRows(&enc, BufferSlice.at(&self.hyper_buf, @as(u64, seq_len - 1) * row_bytes), BufferSlice.whole(&slot.last_pre_mixer_hyper.?), 1);
                    if (do_slot_mtp_sync) {
                        if (slot.pos == 0) {
                            try self.encodeCopyF32HyperRows(&enc, BufferSlice.whole(&self.hyper_buf), BufferSlice.whole(&self.mtp_in_hyper.?), seq_len - 1);
                        } else if (seq_len > 1) {
                            try self.encodeCopyF32HyperRows(&enc, BufferSlice.whole(&self.hyper_buf), BufferSlice.at(&self.mtp_in_hyper.?, row_bytes), seq_len - 1);
                        }
                    }
                }
            }
            if (compute_logits) {
                const lm = &(self.weights.lm_head orelse return error.InvalidConfig);
                if (use_f16_hyper) {
                    if (save_slot_mtp) {
                        try self.encodeHcForwardAt(&enc, &self.weights.hc_mixer, BufferSlice.whole(&slot.last_pre_mixer_hyper.?), 1, false);
                    } else {
                        const last_f16 = BufferSlice.at(&self.hyper_buf, @as(u64, seq_len - 1) * row_bytes_f16);
                        try self.qwen4_kernels.encodeF16ToF32(&enc, last_f16, BufferSlice.whole(&self.final_hyper_f32), hc_dim);
                        enc.memoryBarrier();
                        try self.encodeHcForwardAt(&enc, &self.weights.hc_mixer, BufferSlice.whole(&self.final_hyper_f32), 1, false);
                    }
                } else {
                    const last_hyper = BufferSlice.at(&self.hyper_buf, @as(u64, seq_len - 1) * row_bytes);
                    try self.encodeHcForwardAt(&enc, &self.weights.hc_mixer, last_hyper, 1, false);
                }
                try self.encodeHint8Linear(&enc, lm, BufferSlice.whole(&self.mixed_buf), BufferSlice.whole(&self.logits_buf), 1);
            }
            if (do_slot_mtp_sync) {
                if (compute_logits or self.needsFinalLayerTap() or !use_f16_hyper) {
                    enc.memoryBarrier();
                }
                const mtp = &self.weights.mtp.?;
                const qsa_st = &slot.mtp_qsa_state.?;
                const m_mtp: usize = if (slot.pos == 0) seq_len - 1 else seq_len;
                const tok_slice = if (slot.pos == 0) BufferSlice.at(tok_buf, @sizeOf(u32)) else BufferSlice.whole(tok_buf);
                const mtp_pos_start: usize = if (slot.pos == 0) 0 else slot.pos - 1;
                try self.encodeMtpPrefixAndKvOnly(&enc, mtp, qsa_st, tok_slice, BufferSlice.whole(&self.mtp_in_hyper.?), m_mtp, mtp_pos_start, mtp_pos_start, .{});
                slot.mtp_pos = mtp_pos_start + m_mtp;
            }

            enc.end();
        }

        _ = try cmd.commitAndWait(null, "qwen4_prefill_slot");
        self.tap_last_rows = if (self.num_tap_layers > 0) seq_len else 0;
        slot.pos += seq_len;
        slot.last_hyper_override_row = null;
        slot.verify_hyper_rows = 0;
        if (!compute_logits) return null;
        return (try self.logits_buf.asSliceConst(f32))[0..cfg.vocab_size];
    }

    pub fn prefillSlot(self: *Qwen4MetalSession, slot_idx: usize, tokens: []const u32) ![]const f32 {
        if (tokens.len == 0) return error.EmptyPrompt;
        try self.ensureSlotQsaCapacity(slot_idx, self.batchSlotPos(slot_idx) + tokens.len);
        var off: usize = 0;
        while (off < tokens.len) {
            const take = @min(self.scfg.max_prefill_chunk, tokens.len - off);
            const next_off = off + take;
            const is_last = (next_off == tokens.len);
            const lg_opt = try self.prefillSlotChunk(slot_idx, tokens[off..next_off], is_last);
            if (is_last) return lg_opt.?;
            off = next_off;
        }
        unreachable;
    }

    /// Packed multi-slot prefill (`B in 1..MAX_BATCH_SLOTS`, `sum(tokens_list[b].len) <= max_batch`):
    /// Concatenates `B` independent prompt chunks into ONE forward pass so ALL dense/HC/MoE weights
    /// and `lm_head` are read ONCE across all `B` streams while per-slot PLE/GDN/QSA states run
    /// concurrently in ONE encoder! Returns `[num_logits_rows * vocab_size]` FP32 logits in order
    /// of slots where `compute_logits[b] == true`.
    pub fn prefillBatchSlots(
        self: *Qwen4MetalSession,
        slot_indices: []const usize,
        tokens_list: []const []const u32,
        compute_logits: []const bool,
    ) ![]const f32 {
        const b_len = slot_indices.len;
        if (b_len == 0) return error.EmptyPrompt;
        if (b_len > MAX_BATCH_SLOTS or tokens_list.len != b_len or compute_logits.len != b_len) {
            return error.InvalidConfig;
        }
        try self.waitInFlightPrefill();

        var slot_pos: [MAX_BATCH_SLOTS]usize = undefined;
        var row_off: [MAX_BATCH_SLOTS]usize = undefined;
        var lens: [MAX_BATCH_SLOTS]usize = undefined;
        var total_m: usize = 0;
        var n_logits: usize = 0;

        for (slot_indices, 0..) |si, bi| {
            if (si >= MAX_BATCH_SLOTS) return error.InvalidConfig;
            for (slot_indices[0..bi]) |prev_si| {
                if (prev_si == si) return error.InvalidConfig;
            }
            const sl = &(self.batch_slots[si] orelse return error.InvalidConfig);
            if (!sl.active) return error.InvalidConfig;
            const toks = tokens_list[bi];
            if (toks.len == 0) return error.EmptyPrompt;
            if (sl.pos + toks.len > self.scfg.max_seq) return error.ContextLengthExceeded;
            try self.ensureSlotQsaCapacity(si, sl.pos + toks.len);
            slot_pos[bi] = sl.pos;
            row_off[bi] = total_m;
            lens[bi] = toks.len;
            total_m += toks.len;
            if (compute_logits[bi]) n_logits += 1;
        }
        if (total_m > self.max_batch) return error.ContextLengthExceeded;
        if (n_logits > 0) try self.ensureBatchLogitsBuffer(n_logits);

        const cfg = &self.weights.config;
        const d = cfg.hidden_size;
        const hc = cfg.hc_count;
        const hc_dim = cfg.hcDim();
        const use_f16_hyper = (total_m >= 64) and
            self.useW8A8Nax(total_m) and
            (cfg.hidden_size % 64 == 0) and
            (cfg.hc_lowrank == HINT8_BLOCK_SIZE) and
            self.qwen4_kernels.hasF16HyperKernels();

        const tok_buf = self.curTokBuf();
        const tok_dst = try tok_buf.asSliceMut(u32);
        for (tokens_list, 0..) |toks, bi| {
            @memcpy(tok_dst[row_off[bi] .. row_off[bi] + toks.len], toks);
        }

        const save_batch_mtp = self.mtp_enabled and self.weights.mtp != null;
        var mtp_slot_ids: [MAX_BATCH_SLOTS]usize = undefined;
        var mtp_slot_pos: [MAX_BATCH_SLOTS]usize = undefined;
        var mtp_row_off: [MAX_BATCH_SLOTS]usize = undefined;
        var mtp_lens: [MAX_BATCH_SLOTS]usize = undefined;
        var mtp_src_bi: [MAX_BATCH_SLOTS]usize = undefined;
        var n_mtp_sync: usize = 0;
        var total_m_mtp: usize = 0;
        if (save_batch_mtp) {
            for (slot_indices, 0..) |si, bi| {
                const sl = &self.batch_slots[si].?;
                try sl.ensureMtpState(self.device, cfg, self.scfg.kv_precision);
                const m_b: usize = if (slot_pos[bi] == 0) lens[bi] - 1 else lens[bi];
                if (m_b > 0) {
                    mtp_slot_ids[n_mtp_sync] = si;
                    mtp_slot_pos[n_mtp_sync] = if (slot_pos[bi] == 0) 0 else slot_pos[bi] - 1;
                    mtp_row_off[n_mtp_sync] = total_m_mtp;
                    mtp_lens[n_mtp_sync] = m_b;
                    mtp_src_bi[n_mtp_sync] = bi;
                    total_m_mtp += m_b;
                    n_mtp_sync += 1;
                }
            }
            if (n_mtp_sync > 0) {
                const alt_tok_buf = &self.tok_bufs[self.tok_buf_idx ^ 1];
                const mtp_tok_dst = try alt_tok_buf.asSliceMut(u32);
                for (0..n_mtp_sync) |mi| {
                    const bi = mtp_src_bi[mi];
                    const toks = tokens_list[bi];
                    const src_t = if (slot_pos[bi] == 0) toks[1..] else toks;
                    @memcpy(mtp_tok_dst[mtp_row_off[mi] .. mtp_row_off[mi] + mtp_lens[mi]], src_t);
                }
            }
        }

        if (cfg.has_ple) {
            try self.preparePleInputBatch(slot_indices, tokens_list, row_off[0..b_len], total_m);
        }

        var cmd = try self.device.beginCommandBuffer();
        defer cmd.deinit();
        {
            var enc = try cmd.beginComputeEncoderConcurrent();
            errdefer enc.end();

            var any_slot_replay = false;
            for (slot_indices) |si| {
                if (self.batch_slots[si].?.pending_commit_replay != null) {
                    try self.encodeSlotPendingReplayCompute(&enc, &self.batch_slots[si].?);
                    any_slot_replay = true;
                }
            }
            if (any_slot_replay) {
                enc.memoryBarrier();
                for (slot_indices) |si| {
                    self.finishSlotPendingReplayStateSwap(&self.batch_slots[si].?);
                }
            }

            if (save_batch_mtp and n_mtp_sync > 0) {
                const row_bytes_f32: u64 = @as(u64, hc_dim) * @sizeOf(f32);
                for (0..n_mtp_sync) |mi| {
                    const bi = mtp_src_bi[mi];
                    if (slot_pos[bi] > 0) {
                        const sl = &self.batch_slots[mtp_slot_ids[mi]].?;
                        try self.encodeCopyF32HyperRows(
                            &enc,
                            sl.activeLastHyperSlice(cfg),
                            BufferSlice.at(&self.mtp_in_hyper.?, @as(u64, mtp_row_off[mi]) * row_bytes_f32),
                            1,
                        );
                    }
                }
            }

            if (use_f16_hyper) {
                try self.qwen4_kernels.encodeEmbedTileF16(
                    &enc,
                    BufferSlice.whole(tok_buf),
                    self.weights.embed_tokens.weightsSlice(),
                    self.weights.embed_tokens.scalesSlice(),
                    self.weights.embed_tokens.biasesSlice(),
                    BufferSlice.whole(&self.hyper_buf),
                    total_m,
                    d,
                    hc,
                );
            } else {
                try self.qwen4_kernels.encodeEmbedTile(
                    &enc,
                    BufferSlice.whole(tok_buf),
                    self.weights.embed_tokens.weightsSlice(),
                    self.weights.embed_tokens.scalesSlice(),
                    self.weights.embed_tokens.biasesSlice(),
                    BufferSlice.whole(&self.hyper_buf),
                    total_m,
                    d,
                    hc,
                );
            }
            enc.memoryBarrier();

            for (0..cfg.num_hidden_layers) |li| {
                if (cfg.has_ple and li == cfg.ple_layer_idx) {
                    try self.encodePleLayerPacked(&enc, slot_indices, row_off[0..b_len], lens[0..b_len], total_m, use_f16_hyper);
                }
                try self.encodeDecoderLayerPacked(
                    &enc,
                    &self.weights.layers[li],
                    li,
                    slot_indices,
                    slot_pos[0..b_len],
                    row_off[0..b_len],
                    lens[0..b_len],
                    total_m,
                    use_f16_hyper,
                );
            }
            if (self.needsFinalLayerTap()) {
                try self.encodeHcForward(&enc, &self.weights.hc_mixer, total_m, use_f16_hyper);
                try self.encodeFinalLayerTapIfNeeded(&enc, total_m);
            }
            if (save_batch_mtp) {
                const row_bytes_f32: u64 = @as(u64, hc_dim) * @sizeOf(f32);
                const row_bytes_f16: u64 = @as(u64, hc_dim) * @sizeOf(f16);
                for (slot_indices, 0..) |si, bi| {
                    const sl = &self.batch_slots[si].?;
                    const last_r = row_off[bi] + lens[bi] - 1;
                    if (use_f16_hyper) {
                        try self.qwen4_kernels.encodeF16ToF32(
                            &enc,
                            BufferSlice.at(&self.hyper_buf, @as(u64, last_r) * row_bytes_f16),
                            BufferSlice.whole(&sl.last_pre_mixer_hyper.?),
                            hc_dim,
                        );
                    } else {
                        try self.encodeCopyF32HyperRows(
                            &enc,
                            BufferSlice.at(&self.hyper_buf, @as(u64, last_r) * row_bytes_f32),
                            BufferSlice.whole(&sl.last_pre_mixer_hyper.?),
                            1,
                        );
                    }
                }
                for (0..n_mtp_sync) |mi| {
                    const bi = mtp_src_bi[mi];
                    const n_copy = lens[bi] - 1;
                    if (n_copy == 0) continue;
                    const dst_row = mtp_row_off[mi] + (if (slot_pos[bi] > 0) @as(usize, 1) else 0);
                    if (use_f16_hyper) {
                        try self.qwen4_kernels.encodeF16ToF32(
                            &enc,
                            BufferSlice.at(&self.hyper_buf, @as(u64, row_off[bi]) * row_bytes_f16),
                            BufferSlice.at(&self.mtp_in_hyper.?, @as(u64, dst_row) * row_bytes_f32),
                            n_copy * hc_dim,
                        );
                    } else {
                        try self.encodeCopyF32HyperRows(
                            &enc,
                            BufferSlice.at(&self.hyper_buf, @as(u64, row_off[bi]) * row_bytes_f32),
                            BufferSlice.at(&self.mtp_in_hyper.?, @as(u64, dst_row) * row_bytes_f32),
                            n_copy,
                        );
                    }
                }
            }
            if (n_logits > 0) {
                const lm = &(self.weights.lm_head orelse return error.InvalidConfig);
                var last_rows: [MAX_BATCH_SLOTS]u32 = undefined;
                var out_i: usize = 0;
                for (0..b_len) |bi| {
                    if (!compute_logits[bi]) continue;
                    last_rows[out_i] = @intCast(row_off[bi] + lens[bi] - 1);
                    out_i += 1;
                }
                // Gather last hyper rows directly in-encoder (zero mid-stream BlitEncoder break!).
                try self.qwen4_kernels.encodeGatherLastRowsF32(
                    &enc,
                    BufferSlice.whole(&self.hyper_buf),
                    BufferSlice.whole(&self.hc_up),
                    last_rows[0..out_i],
                    hc_dim,
                    use_f16_hyper,
                );
                enc.memoryBarrier();
                try self.encodeHcForwardAt(&enc, &self.weights.hc_mixer, BufferSlice.whole(&self.hc_up), n_logits, false);
                try self.encodeLmHeadHint8(&enc, lm, BufferSlice.whole(&self.mixed_buf), BufferSlice.whole(&self.verify_logits_buf.?), n_logits);
            }
            if (save_batch_mtp and n_mtp_sync > 0) {
                enc.memoryBarrier();
                const alt_tok_buf = &self.tok_bufs[self.tok_buf_idx ^ 1];
                try self.encodeMtpBatchKvOnlySync(
                    &enc,
                    BufferSlice.whole(alt_tok_buf),
                    BufferSlice.whole(&self.mtp_in_hyper.?),
                    mtp_slot_ids[0..n_mtp_sync],
                    mtp_slot_pos[0..n_mtp_sync],
                    mtp_row_off[0..n_mtp_sync],
                    mtp_lens[0..n_mtp_sync],
                    total_m_mtp,
                );
                for (0..n_mtp_sync) |mi| {
                    self.batch_slots[mtp_slot_ids[mi]].?.mtp_pos = mtp_slot_pos[mi] + mtp_lens[mi];
                }
            }
            enc.end();
        }

        _ = try cmd.commitAndWait(null, "qwen4_prefill_batch_slots");
        self.tap_last_rows = if (self.num_tap_layers > 0) total_m else 0;
        for (slot_indices, 0..) |si, bi| {
            const sl = &self.batch_slots[si].?;
            sl.pos += lens[bi];
            sl.last_hyper_override_row = null;
            sl.verify_hyper_rows = 0;
        }
        if (n_logits == 0) return &.{};
        return (try self.verify_logits_buf.?.asSliceConst(f32))[0 .. n_logits * cfg.vocab_size];
    }

    /// Commits `accepted_count` verified tokens for batch slot `slot_idx` after `verifyBatchSlots*`:
    /// - Full acceptance (`accepted_count == last_verify_m`): O(1) zero-blit ping-pong swap!
    /// - Zero acceptance (`accepted_count == 0`): O(1) rollback!
    /// - Partial acceptance (`0 < acc < last_verify_m`): defers in-place GDN/PLE/QSA tail replay
    ///   to the start of the next batch forward (zero extra sync!).
    pub fn commitBatchSlotVerify(self: *Qwen4MetalSession, slot_idx: usize, accepted_count: usize) !void {
        if (slot_idx >= MAX_BATCH_SLOTS) return error.InvalidConfig;
        const sl = &(self.batch_slots[slot_idx] orelse return error.InvalidConfig);
        if (!sl.active) return error.InvalidConfig;
        if (accepted_count > sl.last_verify_m) return error.ContextLengthExceeded;

        const cfg = &self.weights.config;
        if (sl.verify_pre_mixer_hyper != null and accepted_count > 0) {
            sl.verify_hyper_rows = accepted_count;
            sl.last_hyper_override_row = accepted_count - 1;
        } else if (sl.verify_pre_mixer_hyper != null) {
            sl.verify_hyper_rows = 0;
            sl.last_hyper_override_row = null;
        }
        if (sl.last_verify_ping_pong) {
            const snap = &(sl.verify_snap orelse return error.InvalidConfig);
            if (accepted_count == sl.last_verify_m and sl.last_verify_m > 0) {
                for (sl.layer_states) |*st| {
                    switch (st.*) {
                        .linear_attention => |*g| {
                            g.ssm_active ^= 1;
                            g.conv_active ^= 1;
                        },
                        .full_attention => |*q| {
                            q.tail_active ^= 1;
                        },
                    }
                }
                if (cfg.has_ple) sl.ple_active ^= 1;
                snap.valid = false;
                snap.ping_pong_multi = false;
                sl.last_verify_m = 0;
                sl.last_verify_ping_pong = false;
                return;
            }
            if (accepted_count == 0) {
                sl.ple_prev = snap.saved_ple_prev;
                sl.pos = snap.saved_pos;
                snap.valid = false;
                snap.ping_pong_multi = false;
                sl.last_verify_m = 0;
                sl.last_verify_ping_pong = false;
                return;
            }
            sl.pending_commit_replay = .{
                .accepted_count = accepted_count,
                .cap_slot = snap.cap_active,
                .saved_pos = snap.saved_pos,
            };
            sl.ple_prev = snap.saved_ple_prev;
            if (cfg.has_ple) {
                const hist_len = cfg.ngram_size - 1;
                for (0..accepted_count) |i| {
                    for (0..hist_len - 1) |j| sl.ple_prev[j] = sl.ple_prev[j + 1];
                    sl.ple_prev[hist_len - 1] = snap.verify_tokens[i];
                }
            }
            sl.pos = snap.saved_pos + accepted_count;
            snap.valid = false;
            snap.ping_pong_multi = false;
            sl.last_verify_m = 0;
            sl.last_verify_ping_pong = false;
            return;
        }

        if (accepted_count < sl.last_verify_m) {
            const saved_pos = sl.pos - sl.last_verify_m;
            sl.pos = saved_pos + accepted_count;
        }
        sl.last_verify_m = 0;
        sl.last_verify_ping_pong = false;
    }

    /// Batched continuous speculative verification (greedy, GPU Split-V argmax):
    /// Packs `B` slots (`lens[b] = 1 + k_b` in `1..MAX_VERIFY_TOKENS`, `sum(lens) <= MAX_BATCH_VERIFY_ROWS`)
    /// into ONE 40-layer Qwen4 MoE forward pass!
    pub fn verifyBatchSlotsGreedy(
        self: *Qwen4MetalSession,
        slot_indices: []const usize,
        tokens_list: []const []const u32,
    ) ![]const u32 {
        const total_m = try self.runVerifyBatchSlotsInternal(slot_indices, tokens_list, .argmax);
        return (try self.argmax_buf.asSliceConst(u32))[0..total_m];
    }

    /// Batched continuous speculative verification (full FP32 logits for penalties / logprobs / mask).
    pub fn verifyBatchSlots(
        self: *Qwen4MetalSession,
        slot_indices: []const usize,
        tokens_list: []const []const u32,
    ) ![]const f32 {
        const total_m = try self.runVerifyBatchSlotsInternal(slot_indices, tokens_list, .none);
        return (try self.verify_logits_buf.?.asSliceConst(f32))[0 .. total_m * self.weights.config.vocab_size];
    }

    /// Batched continuous speculative verification with GPU Split-V Top-K (`top_k in 2..64`, no penalties).
    pub fn verifyBatchSlotsTopK(
        self: *Qwen4MetalSession,
        slot_indices: []const usize,
        tokens_list: []const []const u32,
        top_k: usize,
    ) !VerifyTopKResult {
        if (top_k == 0 or top_k > metal_kernels.TOPK_SPLITV_MAX_K) return error.InvalidConfig;
        const total_m = try self.runVerifyBatchSlotsInternal(slot_indices, tokens_list, .{ .topk = .{
            .top_k = top_k,
            .apply_penalties = false,
            .num_base_pen = 0,
            .num_draft_pen = 0,
            .rep_penalty = 1.0,
            .pres_penalty = 0.0,
            .freq_penalty = 0.0,
        } });
        const tb = &self.verify_topk_bufs.?;
        return .{
            .ids = (try tb.out_ids.asSliceConst(u32))[0 .. total_m * top_k],
            .vals = (try tb.out_vals.asSliceConst(f32))[0 .. total_m * top_k],
            .flags = (try tb.out_flags.asSliceConst(u32))[0..total_m],
            .logits = (try self.verify_logits_buf.?.asSliceConst(f32))[0 .. total_m * self.weights.config.vocab_size],
            .top_k = top_k,
        };
    }

    /// Batched continuous speculative verification with GPU Split-V Top-K + exact full-vocab `sum_exp`
    /// (`top_k in 2..64`, uniform `temperature > 0`, no penalties — ideal for `top_p`/`min_p` batches!).
    pub fn verifyBatchSlotsTopKWithSumExp(
        self: *Qwen4MetalSession,
        slot_indices: []const usize,
        tokens_list: []const []const u32,
        top_k: usize,
        temperature: f32,
    ) !VerifyTopKStatsResult {
        if (top_k == 0 or top_k > metal_kernels.TOPK_SPLITV_MAX_K) return error.InvalidConfig;
        if (!std.math.isFinite(temperature) or temperature <= 0.0) return error.InvalidConfig;
        const total_m = try self.runVerifyBatchSlotsInternal(slot_indices, tokens_list, .{ .topk_stats = .{
            .top_k = top_k,
            .inv_temp = 1.0 / temperature,
            .apply_penalties = false,
            .num_base_pen = 0,
            .num_draft_pen = 0,
            .rep_penalty = 1.0,
            .pres_penalty = 0.0,
            .freq_penalty = 0.0,
        } });
        const tb = &self.verify_topk_bufs.?;
        return .{
            .ids = (try tb.out_ids.asSliceConst(u32))[0 .. total_m * top_k],
            .vals = (try tb.out_vals.asSliceConst(f32))[0 .. total_m * top_k],
            .flags = (try tb.out_flags.asSliceConst(u32))[0..total_m],
            .sum_exp = (try tb.out_sum_exp.asSliceConst(f32))[0..total_m],
            .logits = (try self.verify_logits_buf.?.asSliceConst(f32))[0 .. total_m * self.weights.config.vocab_size],
            .top_k = top_k,
        };
    }

    fn runVerifyBatchSlotsInternal(
        self: *Qwen4MetalSession,
        slot_indices: []const usize,
        tokens_list: []const []const u32,
        post_op: PostVerifyOp,
    ) !usize {
        const b_len = slot_indices.len;
        if (b_len == 0) return error.EmptyPrompt;
        if (b_len > MAX_BATCH_SLOTS or tokens_list.len != b_len) return error.InvalidConfig;
        try self.waitInFlightPrefill();

        const cfg = &self.weights.config;
        const lm = &(self.weights.lm_head orelse return error.InvalidConfig);
        const d = cfg.hidden_size;
        const hc = cfg.hc_count;

        var slot_pos: [MAX_BATCH_SLOTS]usize = undefined;
        var row_off: [MAX_BATCH_SLOTS]usize = undefined;
        var lens: [MAX_BATCH_SLOTS]usize = undefined;
        var slot_ping_pong: [MAX_BATCH_SLOTS]bool = @splat(false);
        var total_m: usize = 0;

        for (slot_indices, 0..) |si, bi| {
            if (si >= MAX_BATCH_SLOTS) return error.InvalidConfig;
            for (slot_indices[0..bi]) |prev_si| {
                if (prev_si == si) return error.InvalidConfig;
            }
            const sl = &(self.batch_slots[si] orelse return error.InvalidConfig);
            if (!sl.active) return error.InvalidConfig;
            const toks = tokens_list[bi];
            if (toks.len == 0) return error.EmptyPrompt;
            if (toks.len > MAX_VERIFY_TOKENS) return error.ContextLengthExceeded;
            if (sl.pos + toks.len > self.scfg.max_seq) return error.ContextLengthExceeded;
            try self.ensureSlotQsaCapacity(si, sl.pos + toks.len);

            const use_pp = (toks.len >= 2);
            if (use_pp) {
                try sl.ensureVerifyState(self.allocator, self.device, cfg);
                const snap = &sl.verify_snap.?;
                snap.saved_pos = sl.pos;
                snap.saved_ple_prev = sl.ple_prev;
                @memcpy(snap.verify_tokens[0..toks.len], toks);
                snap.last_verify_m = toks.len;
                snap.valid = true;
                snap.ping_pong_m2 = false;
                snap.ping_pong_multi = true;
                snap.cap_active = 0;
            }

            slot_pos[bi] = sl.pos;
            row_off[bi] = total_m;
            lens[bi] = toks.len;
            slot_ping_pong[bi] = use_pp;
            total_m += toks.len;
        }
        if (total_m > self.max_batch or total_m > MAX_BATCH_VERIFY_ROWS) return error.ContextLengthExceeded;

        try self.ensureBatchLogitsBuffer(total_m);
        switch (post_op) {
            .none => {},
            .argmax => try self.ensureBatchArgmaxBuffers(total_m),
            .topk, .topk_stats => try self.ensureVerifyTopKBuffersFor(total_m),
        }

        const tok_buf = self.curTokBuf();
        const tok_dst = try tok_buf.asSliceMut(u32);
        for (tokens_list, 0..) |toks, bi| {
            @memcpy(tok_dst[row_off[bi] .. row_off[bi] + toks.len], toks);
        }

        const save_batch_mtp = self.mtp_enabled and self.weights.mtp != null;
        if (save_batch_mtp) {
            for (slot_indices) |si| {
                try self.batch_slots[si].?.ensureMtpState(self.device, cfg, self.scfg.kv_precision);
            }
        }

        const split_layer: usize = if (cfg.num_hidden_layers > 6) 6 else 0;
        const overlap_ple_cb1: bool = cfg.has_ple and !self.weights.hasGpuEngram() and cfg.ple_layer_idx > 0;
        const cb1_end: usize = if (overlap_ple_cb1) cfg.ple_layer_idx else split_layer;
        const cb2_end: usize = if (overlap_ple_cb1 and split_layer > cfg.ple_layer_idx) split_layer else cb1_end;

        if (cfg.has_ple and !overlap_ple_cb1) {
            try self.preparePleInputBatch(slot_indices, tokens_list, row_off[0..b_len], total_m);
        }

        var cmd1: ?metal.CommandBuffer = null;
        defer if (cmd1) |*c| c.deinit();
        if (cb1_end > 0) {
            var c1 = try self.device.beginCommandBuffer();
            errdefer c1.deinit();
            var enc = try c1.beginComputeEncoderConcurrent();
            errdefer enc.end();

            var any_replay = false;
            for (slot_indices) |si| {
                if (self.batch_slots[si].?.pending_commit_replay != null) {
                    try self.encodeSlotPendingReplayCompute(&enc, &self.batch_slots[si].?);
                    any_replay = true;
                }
            }
            if (any_replay) {
                enc.memoryBarrier();
                for (slot_indices) |si| {
                    self.finishSlotPendingReplayStateSwap(&self.batch_slots[si].?);
                }
            }

            try self.qwen4_kernels.encodeEmbedTile(
                &enc,
                BufferSlice.whole(tok_buf),
                self.weights.embed_tokens.weightsSlice(),
                self.weights.embed_tokens.scalesSlice(),
                self.weights.embed_tokens.biasesSlice(),
                BufferSlice.whole(&self.hyper_buf),
                total_m,
                d,
                hc,
            );
            enc.memoryBarrier();

            for (0..cb1_end) |li| {
                if (cfg.has_ple and li == cfg.ple_layer_idx) {
                    try self.encodePleLayerPackedVerify(
                        &enc,
                        slot_indices,
                        row_off[0..b_len],
                        lens[0..b_len],
                        slot_ping_pong[0..b_len],
                        total_m,
                    );
                }
                try self.encodeDecoderLayerPackedVerify(
                    &enc,
                    &self.weights.layers[li],
                    li,
                    slot_indices,
                    slot_pos[0..b_len],
                    row_off[0..b_len],
                    lens[0..b_len],
                    slot_ping_pong[0..b_len],
                    total_m,
                );
            }
            enc.end();
            try c1.commit();
            cmd1 = c1;
        }

        // Overlap 21.76 GB host-mmap PLE engram lookups for all B slots with GPU CB1 (`embed + Layer 0`)!
        if (overlap_ple_cb1) {
            const hist_len = cfg.ngram_size - 1;
            const emb_all = (try self.curPleEmb().?.asSliceMut(f32))[0 .. total_m * cfg.ple_embed_dim];
            for (slot_indices, 0..) |si, bi| {
                const sl = &self.batch_slots[si].?;
                const toks = tokens_list[bi];
                const dst = emb_all[row_off[bi] * cfg.ple_embed_dim ..][0 .. toks.len * cfg.ple_embed_dim];
                self.weights.lookupEngramBatch(toks, sl.ple_prev[0..hist_len], dst);
            }
        }

        var cmd2: ?metal.CommandBuffer = null;
        defer if (cmd2) |*c| c.deinit();
        if (cb2_end > cb1_end) {
            var c2 = try self.device.beginCommandBuffer();
            errdefer c2.deinit();
            var enc = try c2.beginComputeEncoderConcurrent();
            errdefer enc.end();
            for (cb1_end..cb2_end) |li| {
                if (cfg.has_ple and li == cfg.ple_layer_idx) {
                    try self.encodePleLayerPackedVerify(
                        &enc,
                        slot_indices,
                        row_off[0..b_len],
                        lens[0..b_len],
                        slot_ping_pong[0..b_len],
                        total_m,
                    );
                }
                try self.encodeDecoderLayerPackedVerify(
                    &enc,
                    &self.weights.layers[li],
                    li,
                    slot_indices,
                    slot_pos[0..b_len],
                    row_off[0..b_len],
                    lens[0..b_len],
                    slot_ping_pong[0..b_len],
                    total_m,
                );
            }
            enc.end();
            try c2.commit();
            cmd2 = c2;
        }

        var cmd = try self.device.beginCommandBuffer();
        defer cmd.deinit();
        {
            var enc = try cmd.beginComputeEncoderConcurrent();
            errdefer enc.end();

            if (cb1_end == 0) {
                var any_replay = false;
                for (slot_indices) |si| {
                    if (self.batch_slots[si].?.pending_commit_replay != null) {
                        try self.encodeSlotPendingReplayCompute(&enc, &self.batch_slots[si].?);
                        any_replay = true;
                    }
                }
                if (any_replay) {
                    enc.memoryBarrier();
                    for (slot_indices) |si| {
                        self.finishSlotPendingReplayStateSwap(&self.batch_slots[si].?);
                    }
                }

                try self.qwen4_kernels.encodeEmbedTile(
                    &enc,
                    BufferSlice.whole(tok_buf),
                    self.weights.embed_tokens.weightsSlice(),
                    self.weights.embed_tokens.scalesSlice(),
                    self.weights.embed_tokens.biasesSlice(),
                    BufferSlice.whole(&self.hyper_buf),
                    total_m,
                    d,
                    hc,
                );
                enc.memoryBarrier();
            }

            // Remaining layers + final HC mixer + LM head + optional GPU Split-V Argmax/Top-K
            for (cb2_end..cfg.num_hidden_layers) |li| {
                if (cfg.has_ple and li == cfg.ple_layer_idx) {
                    try self.encodePleLayerPackedVerify(
                        &enc,
                        slot_indices,
                        row_off[0..b_len],
                        lens[0..b_len],
                        slot_ping_pong[0..b_len],
                        total_m,
                    );
                }
                try self.encodeDecoderLayerPackedVerify(
                    &enc,
                    &self.weights.layers[li],
                    li,
                    slot_indices,
                    slot_pos[0..b_len],
                    row_off[0..b_len],
                    lens[0..b_len],
                    slot_ping_pong[0..b_len],
                    total_m,
                );
            }

            // 3. Optional pre-mixer hyper capture for batched MTP-N (concurrent with `hc_mixer` + `lm_head`, zero barrier!)
            if (save_batch_mtp) {
                const row_bytes: u64 = @as(u64, cfg.hcDim()) * @sizeOf(f32);
                for (slot_indices, 0..) |si, bi| {
                    const sl = &self.batch_slots[si].?;
                    try self.encodeCopyF32HyperRows(
                        &enc,
                        BufferSlice.at(&self.hyper_buf, @as(u64, row_off[bi]) * row_bytes),
                        BufferSlice.whole(&sl.verify_pre_mixer_hyper.?),
                        lens[bi],
                    );
                    try self.encodeCopyF32HyperRows(
                        &enc,
                        BufferSlice.at(&self.hyper_buf, @as(u64, row_off[bi] + lens[bi] - 1) * row_bytes),
                        BufferSlice.whole(&sl.last_pre_mixer_hyper.?),
                        1,
                    );
                }
            }

            // 4. Final HC mixer + optional final tap + LM head + optional GPU Split-V Argmax/Top-K
            try self.encodeHcForward(&enc, &self.weights.hc_mixer, total_m, false);
            if (self.needsFinalLayerTap()) try self.encodeFinalLayerTapIfNeeded(&enc, total_m);
            switch (post_op) {
                .none => {
                    try self.encodeLmHeadHint8(&enc, lm, BufferSlice.whole(&self.mixed_buf), BufferSlice.whole(&self.verify_logits_buf.?), total_m);
                },
                .argmax => {
                    try self.encodeLmHeadArgmaxHint8(&enc, lm, BufferSlice.whole(&self.mixed_buf), total_m);
                },
                .topk => |tk| {
                    try self.encodeLmHeadHint8(&enc, lm, BufferSlice.whole(&self.mixed_buf), BufferSlice.whole(&self.verify_logits_buf.?), total_m);
                    const tb = &self.verify_topk_bufs.?;
                    enc.memoryBarrier();
                    try self.qwen4_kernels.encodeTopkSplitVF32(
                        &enc,
                        BufferSlice.whole(&self.verify_logits_buf.?),
                        BufferSlice.whole(&tb.part_ids),
                        BufferSlice.whole(&tb.part_vals),
                        BufferSlice.whole(&tb.part_flags),
                        BufferSlice.whole(&tb.out_ids),
                        BufferSlice.whole(&tb.out_vals),
                        BufferSlice.whole(&tb.out_flags),
                        total_m,
                        cfg.vocab_size,
                        tk.top_k,
                    );
                },
                .topk_stats => |tk| {
                    try self.encodeLmHeadHint8(&enc, lm, BufferSlice.whole(&self.mixed_buf), BufferSlice.whole(&self.verify_logits_buf.?), total_m);
                    const tb = &self.verify_topk_bufs.?;
                    enc.memoryBarrier();
                    try self.qwen4_kernels.encodeTopkSplitVStatsF32(
                        &enc,
                        BufferSlice.whole(&self.verify_logits_buf.?),
                        BufferSlice.whole(&tb.part_ids),
                        BufferSlice.whole(&tb.part_vals),
                        BufferSlice.whole(&tb.part_flags),
                        BufferSlice.whole(&tb.part_max),
                        BufferSlice.whole(&tb.part_sum_exp),
                        BufferSlice.whole(&tb.out_ids),
                        BufferSlice.whole(&tb.out_vals),
                        BufferSlice.whole(&tb.out_flags),
                        BufferSlice.whole(&tb.out_sum_exp),
                        total_m,
                        cfg.vocab_size,
                        tk.top_k,
                        tk.inv_temp,
                    );
                },
            }
            enc.end();
        }

        _ = try cmd.commitAndWait(null, "qwen4_verify_batch_slots");
        self.tap_last_rows = if (self.num_tap_layers > 0) total_m else 0;
        for (slot_indices, 0..) |si, bi| {
            const sl = &self.batch_slots[si].?;
            sl.pos += lens[bi];
            sl.last_verify_m = lens[bi];
            sl.last_verify_ping_pong = slot_ping_pong[bi];
            sl.verify_hyper_rows = if (save_batch_mtp) lens[bi] else 0;
            sl.last_hyper_override_row = null;
        }
        return total_m;
    }

    fn encodeSlotPendingReplayCompute(self: *Qwen4MetalSession, enc: *ComputeEncoder, sl: *BatchSlotState) MetalError!void {
        const pend = sl.pending_commit_replay orelse return;
        const snap = &(sl.verify_snap orelse return);
        const cfg = &self.weights.config;
        const hc_dim = cfg.hcDim();
        const acc = pend.accepted_count;
        const slot = pend.cap_slot;

        if (cfg.has_ple) {
            if (sl.curPleConv()) |p_base| {
                if (sl.altPleConv()) |p_alt| {
                    try self.qwen4_kernels.encodePleConvCommitReplay(
                        enc,
                        BufferSlice.whole(&snap.capture_ple_conv_in.?),
                        BufferSlice.whole(p_base),
                        BufferSlice.whole(p_alt),
                        acc,
                        hc_dim,
                        cfg.ple_conv_kernel_size,
                        cfg.ngram_size,
                    );
                }
            }
        }

        const r_comp = cfg.indexer_compress_ratio;
        const old_tail_len = pend.saved_pos % r_comp;
        const acc_blks = (old_tail_len + acc) / r_comp;
        const new_tail_len = (old_tail_len + acc) % r_comp;

        for (sl.layer_states, 0..) |*st, li| {
            if (snap.layer_to_gdn[li]) |gi| {
                const g = &st.linear_attention;
                try self.qwen4_kernels.encodeGdnConvCommitReplay(
                    enc,
                    BufferSlice.whole(&snap.capture_qkv_in[gi]),
                    BufferSlice.whole(g.curConv()),
                    BufferSlice.whole(g.nextConv1()),
                    acc,
                    cfg.gdnConvDim(),
                    cfg.linear_conv_kernel_dim,
                );
                try self.qwen4_kernels.encodeGdnCommitReplay(
                    enc,
                    BufferSlice.whole(g.curSsm()),
                    BufferSlice.whole(g.curSsm()),
                    BufferSlice.whole(&snap.capture_sk[slot][gi]),
                    BufferSlice.whole(&snap.capture_delta[slot][gi]),
                    BufferSlice.whole(&snap.capture_decay[slot][gi]),
                    acc,
                    cfg.linear_num_key_heads,
                    cfg.linear_num_value_heads,
                    cfg.linear_key_head_dim,
                    cfg.linear_value_head_dim,
                );
            } else if (snap.layer_to_qsa[li]) |qi| {
                const qs = &st.full_attention;
                if (acc_blks == 0) {
                    try self.qwen4_kernels.encodeCopyF16Rows(
                        enc,
                        BufferSlice.whole(&snap.capture_idx_raw_k[qi]),
                        BufferSlice.whole(qs.curTail()),
                        0,
                        old_tail_len,
                        acc,
                        cfg.indexer_head_dim,
                    );
                } else if (new_tail_len > 0) {
                    try self.qwen4_kernels.encodeCopyF16Rows(
                        enc,
                        BufferSlice.whole(&snap.capture_idx_raw_k[qi]),
                        BufferSlice.whole(qs.curTail()),
                        acc_blks * r_comp - old_tail_len,
                        0,
                        new_tail_len,
                        cfg.indexer_head_dim,
                    );
                }
            }
        }
    }

    fn finishSlotPendingReplayStateSwap(self: *Qwen4MetalSession, sl: *BatchSlotState) void {
        if (sl.pending_commit_replay == null) return;
        for (sl.layer_states) |*st| {
            if (st.* == .linear_attention) {
                st.linear_attention.conv_active ^= 1;
            }
        }
        if (self.weights.config.has_ple) sl.ple_active ^= 1;
        sl.pending_commit_replay = null;
    }

    /// True continuous batched MoE decode (`B in 1..MAX_BATCH_SLOTS`):
    /// Packs `B` independent streams (with heterogeneous context lengths `pos[s]`) into `M = B` rows,
    /// reading ALL dense weights, HC, shared expert, deduplicated routed experts, and `lm_head` ONCE
    /// across all `B` streams while running per-slot GDN/QSA/PLE states concurrently in ONE encoder!
    /// Returns `[B * vocab_size]` FP32 logits.
    pub fn decodeBatchStep(
        self: *Qwen4MetalSession,
        slot_indices: []const usize,
        tokens: []const u32,
    ) ![]const f32 {
        try self.runDecodeBatchInternal(slot_indices, tokens, false);
        const total = slot_indices.len * self.weights.config.vocab_size;
        return (try self.verify_logits_buf.?.asSliceConst(f32))[0..total];
    }

    /// Fast greedy continuous batched MoE decode (`B in 1..MAX_BATCH_SLOTS`):
    /// Fuses GPU argmax across all `B` rows so CPU reads only `B * 4 <= 32` bytes!
    pub fn decodeBatchStepGreedy(
        self: *Qwen4MetalSession,
        slot_indices: []const usize,
        tokens: []const u32,
    ) ![]const u32 {
        try self.runDecodeBatchInternal(slot_indices, tokens, true);
        return (try self.argmax_buf.asSliceConst(u32))[0..slot_indices.len];
    }

    fn runDecodeBatchInternal(
        self: *Qwen4MetalSession,
        slot_indices: []const usize,
        tokens: []const u32,
        greedy: bool,
    ) !void {
        const b_len = slot_indices.len;
        if (b_len == 0) return error.EmptyPrompt;
        if (b_len > MAX_BATCH_SLOTS or b_len > self.max_batch or tokens.len != b_len) {
            return error.InvalidConfig;
        }
        try self.waitInFlightPrefill();

        var slot_pos: [MAX_BATCH_SLOTS]usize = undefined;
        for (slot_indices, 0..) |si, bi| {
            if (si >= MAX_BATCH_SLOTS) return error.InvalidConfig;
            for (slot_indices[0..bi]) |prev_si| {
                if (prev_si == si) return error.InvalidConfig;
            }
            const sl = &(self.batch_slots[si] orelse return error.InvalidConfig);
            if (!sl.active) return error.InvalidConfig;
            if (sl.pos + 1 > self.scfg.max_seq) return error.ContextLengthExceeded;
            try self.ensureSlotQsaCapacity(si, sl.pos + 1);
            slot_pos[bi] = sl.pos;
        }

        const cfg = &self.weights.config;
        const lm = &(self.weights.lm_head orelse return error.InvalidConfig);
        try self.ensureBatchLogitsBuffer(b_len);

        const d = cfg.hidden_size;
        const hc = cfg.hc_count;
        const tok_buf = self.curTokBuf();
        const tok_dst = try tok_buf.asSliceMut(u32);
        @memcpy(tok_dst[0..b_len], tokens);

        const split_layer: usize = if (cfg.num_hidden_layers > 6) 6 else 0;
        const overlap_ple_cb1: bool = cfg.has_ple and !self.weights.hasGpuEngram() and cfg.ple_layer_idx > 0;
        if (cfg.has_ple and !overlap_ple_cb1) {
            const hist_len = cfg.ngram_size - 1;
            if (self.weights.hasGpuEngram()) {
                const n_heads = cfg.ngramHeads();
                const all_ids = (try self.curPleRowIds().?.asSliceMut(u32))[0 .. b_len * n_heads];
                for (slot_indices, 0..) |si, bi| {
                    const sl = &self.batch_slots[si].?;
                    self.weights.hashEngramBatchToRowIds(tokens[bi .. bi + 1], sl.ple_prev[0..hist_len], all_ids[bi * n_heads ..][0..n_heads]);
                }
            } else {
                const emb_all = (try self.curPleEmb().?.asSliceMut(f32))[0 .. b_len * cfg.ple_embed_dim];
                for (slot_indices, 0..) |si, bi| {
                    const sl = &self.batch_slots[si].?;
                    const emb_row = emb_all[bi * cfg.ple_embed_dim ..][0..cfg.ple_embed_dim];
                    self.weights.lookupEngramBatch(tokens[bi .. bi + 1], sl.ple_prev[0..hist_len], emb_row);
                }
            }
        }

        const cb1_end: usize = if (overlap_ple_cb1) cfg.ple_layer_idx else split_layer;
        const cb2_end: usize = if (overlap_ple_cb1 and split_layer > cfg.ple_layer_idx) split_layer else cb1_end;

        var cmd1: ?metal.CommandBuffer = null;
        defer if (cmd1) |*c| c.deinit();
        if (cb1_end > 0) {
            var c1 = try self.device.beginCommandBuffer();
            errdefer c1.deinit();
            var enc = try c1.beginComputeEncoderConcurrent();
            errdefer enc.end();
            try self.qwen4_kernels.encodeEmbedTile(
                &enc,
                BufferSlice.whole(tok_buf),
                self.weights.embed_tokens.weightsSlice(),
                self.weights.embed_tokens.scalesSlice(),
                self.weights.embed_tokens.biasesSlice(),
                BufferSlice.whole(&self.hyper_buf),
                b_len,
                d,
                hc,
            );
            enc.memoryBarrier();
            for (0..cb1_end) |li| {
                if (cfg.has_ple and li == cfg.ple_layer_idx) {
                    try self.encodePleLayerBatch(&enc, slot_indices);
                }
                try self.encodeDecoderLayerBatch(&enc, &self.weights.layers[li], li, slot_indices, slot_pos[0..b_len]);
            }
            enc.end();
            try c1.commit();
            cmd1 = c1;
        }

        if (overlap_ple_cb1) {
            const hist_len = cfg.ngram_size - 1;
            const emb_all = (try self.curPleEmb().?.asSliceMut(f32))[0 .. b_len * cfg.ple_embed_dim];
            for (slot_indices, 0..) |si, bi| {
                const sl = &self.batch_slots[si].?;
                const emb_row = emb_all[bi * cfg.ple_embed_dim ..][0..cfg.ple_embed_dim];
                self.weights.lookupEngramBatch(tokens[bi .. bi + 1], sl.ple_prev[0..hist_len], emb_row);
            }
        }

        var cmd2: ?metal.CommandBuffer = null;
        defer if (cmd2) |*c| c.deinit();
        if (cb2_end > cb1_end) {
            var c2 = try self.device.beginCommandBuffer();
            errdefer c2.deinit();
            var enc = try c2.beginComputeEncoderConcurrent();
            errdefer enc.end();
            for (cb1_end..cb2_end) |li| {
                if (cfg.has_ple and li == cfg.ple_layer_idx) {
                    try self.encodePleLayerBatch(&enc, slot_indices);
                }
                try self.encodeDecoderLayerBatch(&enc, &self.weights.layers[li], li, slot_indices, slot_pos[0..b_len]);
            }
            enc.end();
            try c2.commit();
            cmd2 = c2;
        }

        var cmd = try self.device.beginCommandBuffer();
        defer cmd.deinit();
        {
            var enc = try cmd.beginComputeEncoderConcurrent();
            errdefer enc.end();

            if (cb1_end == 0) {
                try self.qwen4_kernels.encodeEmbedTile(
                    &enc,
                    BufferSlice.whole(tok_buf),
                    self.weights.embed_tokens.weightsSlice(),
                    self.weights.embed_tokens.scalesSlice(),
                    self.weights.embed_tokens.biasesSlice(),
                    BufferSlice.whole(&self.hyper_buf),
                    b_len,
                    d,
                    hc,
                );
                enc.memoryBarrier();
            }

            for (cb2_end..cfg.num_hidden_layers) |li| {
                if (cfg.has_ple and li == cfg.ple_layer_idx) {
                    try self.encodePleLayerBatch(&enc, slot_indices);
                }
                try self.encodeDecoderLayerBatch(&enc, &self.weights.layers[li], li, slot_indices, slot_pos[0..b_len]);
            }

            try self.encodeHcForward(&enc, &self.weights.hc_mixer, b_len, false);
            if (greedy) {
                try self.encodeLmHeadArgmaxHint8(&enc, lm, BufferSlice.whole(&self.mixed_buf), b_len);
            } else {
                try self.encodeLmHeadHint8(&enc, lm, BufferSlice.whole(&self.mixed_buf), BufferSlice.whole(&self.verify_logits_buf.?), b_len);
            }
            enc.end();
        }

        _ = try cmd.commitAndWait(null, if (greedy) "qwen4_decode_batch_greedy" else "qwen4_decode_batch");
        for (slot_indices) |si| {
            self.batch_slots[si].?.pos += 1;
        }
    }

    fn ensureSharedBuf(device: *Device, slot: *?Buffer, min_bytes: usize) MetalError!*Buffer {
        const want = @max(min_bytes, @as(usize, 64));
        if (slot.*) |*buf| {
            if (buf.logical_bytes >= want) return buf;
            buf.deinit();
            slot.* = null;
        }
        slot.* = try device.allocShared(want);
        return &slot.*.?;
    }

    /// Multimodal prefill with 3D interleaved M-RoPE (`mrope_section = [11, 11, 10]`)
    /// and GPU visual embedding injection tiled across `hc_count = 4` streams.
    pub fn prefillMultimodal(
        self: *Qwen4MetalSession,
        prompt_tokens: []const u32,
        images: []const qwen38.gdn_cpu.MultimodalImageSpan,
    ) ![]const f32 {
        return self.prefillMultimodalWithDFlash2(prompt_tokens, images, null);
    }

    /// Multimodal prefill that optionally streams the final `<= ring_cap` hidden-state taps
    /// into a `DFlash2MetalSession` chunk-by-chunk.
    pub fn prefillMultimodalWithDFlash2(
        self: *Qwen4MetalSession,
        prompt_tokens: []const u32,
        images: []const qwen38.gdn_cpu.MultimodalImageSpan,
        df_opt: ?*qwen38.dflash2.DFlash2MetalSession,
    ) ![]const f32 {
        if (prompt_tokens.len == 0) return error.EmptyPrompt;
        if (self.pos != 0) return error.InvalidConfig;
        const cfg = &self.weights.config;

        var expanded = try qwen38.gdn_cpu.expandMultimodalTokens(self.allocator, prompt_tokens, cfg.image_token_id, images);
        defer expanded.deinit();
        try qwen38.gdn_cpu.validateMultimodalPrompt(&expanded, images, cfg.hidden_size, cfg.vocab_size);
        try self.ensureQsaCapacity(expanded.tokens.len);

        var total_img_tokens: usize = 0;
        for (expanded.image_spans) |sp| total_img_tokens += sp.num_tokens;

        const pos_buf = try ensureSharedBuf(self.device, &self.mm_pos_thw_buf, expanded.pos_thw.len * @sizeOf(u32));
        const slots_buf = try ensureSharedBuf(self.device, &self.mm_img_slots_buf, expanded.tokens.len * @sizeOf(i32));
        const embeds_buf = try ensureSharedBuf(self.device, &self.mm_img_embeds_buf, @max(total_img_tokens, @as(usize, 1)) * cfg.hidden_size * @sizeOf(f32));

        const pos_dst = (try pos_buf.asSliceMut(u32))[0..expanded.pos_thw.len];
        for (expanded.pos_thw, 0..) |p, i| pos_dst[i] = @intCast(p);

        const slots_dst = (try slots_buf.asSliceMut(i32))[0..expanded.tokens.len];
        @memset(slots_dst, -1);
        const embeds_dst = try embeds_buf.asSliceMut(f32);
        var packed_idx: usize = 0;
        for (expanded.image_spans) |sp| {
            const img = images[sp.image_index];
            const elems = sp.num_tokens * cfg.hidden_size;
            @memcpy(embeds_dst[packed_idx * cfg.hidden_size ..][0..elems], img.embeddings[0..elems]);
            for (0..sp.num_tokens) |k| {
                slots_dst[sp.start_token + k] = @intCast(packed_idx + k);
            }
            packed_idx += sp.num_tokens;
        }

        const df_win_start: usize = if (df_opt) |df|
            (if (expanded.tokens.len > df.ring_cap) expanded.tokens.len - df.ring_cap else 0)
        else
            0;
        var off: usize = 0;
        var ple_preloaded = false;
        errdefer self.waitInFlightPrefill() catch {};
        while (off < expanded.tokens.len) {
            const chunk_len = @min(self.scfg.max_prefill_chunk, expanded.tokens.len - off);
            const next_off = off + chunk_len;
            const is_last = (next_off == expanded.tokens.len);
            const next_tokens: ?[]const u32 = if (!is_last)
                expanded.tokens[next_off .. next_off + @min(self.scfg.max_prefill_chunk, expanded.tokens.len - next_off)]
            else
                null;
            const use_mtp_sync = self.mtp_enabled and self.weights.mtp != null;
            const mtp_off = if (off == 0) off + 1 else off;
            const mm_spec = MultimodalChunkSpec{
                .img_slots = BufferSlice.at(slots_buf, @as(u64, off) * @sizeOf(i32)),
                .img_embeds = BufferSlice.whole(embeds_buf),
                .pos_thw = BufferSlice.at(pos_buf, @as(u64, off) * 3 * @sizeOf(u32)),
                .mtp_img_slots = if (mtp_off < expanded.tokens.len) BufferSlice.at(slots_buf, @as(u64, mtp_off) * @sizeOf(i32)) else null,
                .mtp_pos_thw = if (mtp_off < expanded.tokens.len) BufferSlice.at(pos_buf, @as(u64, mtp_off) * 3 * @sizeOf(u32)) else null,
            };
            const async_mm = !is_last and (df_opt == null or next_off <= df_win_start);
            try self.runChunkInternal(expanded.tokens[off..next_off], is_last, false, null, use_mtp_sync, mm_spec, ple_preloaded, next_tokens, .none, async_mm);
            if (df_opt) |df| {
                if (next_off <= df_win_start) {
                    df.advanceContextLen(chunk_len);
                } else if (off < df_win_start) {
                    const skip_in_chunk = df_win_start - off;
                    df.advanceContextLen(skip_in_chunk);
                    const keep_tail = chunk_len - skip_in_chunk;
                    const tap_tail = self.tappedHiddenTailRange(keep_tail) orelse return error.InvalidConfig;
                    try df.ingestTargetContextGpu(tap_tail, keep_tail, false);
                } else {
                    const tap_range = self.tappedHiddenRange(chunk_len) orelse return error.InvalidConfig;
                    try df.ingestTargetContextGpu(tap_range, chunk_len, false);
                }
            }
            ple_preloaded = (next_tokens != null);
            off = next_off;
        }

        self.mrope_pos_offset = expanded.mropePositionDelta();
        return (try self.logits_buf.asSliceConst(f32))[0..cfg.vocab_size];
    }

    pub fn decodeStep(self: *Qwen4MetalSession, token_id: u32) ![]const f32 {
        if (self.pos + 1 > self.scfg.max_seq) return error.ContextLengthExceeded;
        const tok = [_]u32{token_id};
        try self.runChunkInternal(&tok, true, false, null, false, null, false, null, .none, false);
        return (try self.logits_buf.asSliceConst(f32))[0..self.weights.config.vocab_size];
    }

    /// Fast greedy decode step: fuses 64-TG Split-V GPU argmax at the end of the decode CommandBuffer
    /// so the CPU reads 4 bytes instead of scanning a 1 MB logit vector!
    pub fn decodeStepGreedy(self: *Qwen4MetalSession, token_id: u32) !u32 {
        if (self.pos + 1 > self.scfg.max_seq) return error.ContextLengthExceeded;
        if (!self.in_flight_is_mtp_ingest) {
            try self.waitInFlightPrefill();
        }
        const cfg = &self.weights.config;
        const lm = &(self.weights.lm_head orelse return error.InvalidConfig);
        try self.ensureQsaCapacity(self.pos + 1);
        const d = cfg.hidden_size;
        const hc = cfg.hc_count;

        const tok_buf = self.curTokBuf();
        const tok_dst = try tok_buf.asSliceMut(u32);
        tok_dst[0] = token_id;

        const main_rope_pos = qwen38.gdn_cpu.effectiveRopePos(self.pos, self.mrope_pos_offset);
        const split_layer: usize = if (cfg.num_hidden_layers > 6) 6 else 0;
        const overlap_ple_cb1: bool = cfg.has_ple and !self.weights.hasGpuEngram() and cfg.ple_layer_idx > 0;
        if (cfg.has_ple and !overlap_ple_cb1) {
            const hist_len = cfg.ngram_size - 1;
            try self.preparePleInputSingle(&.{token_id}, self.ple_prev[0..hist_len], false);
        }

        const can_fuse_gdn_hd128 = (cfg.linear_key_head_dim == 128 and cfg.linear_value_head_dim == 128 and cfg.linear_conv_kernel_dim == 4);
        const can_fuse_pending_gdn_replay = (self.pending_commit_replay != null) and can_fuse_gdn_hd128 and Qwen4KernelLib.canUseGdnNormGateFwhtI8Pc(cfg.gdnValueDim());
        const fused_replay_acc: usize = if (can_fuse_pending_gdn_replay) self.pending_commit_replay.?.accepted_count else 0;
        const fused_replay_slot: u1 = if (can_fuse_pending_gdn_replay) self.pending_commit_replay.?.cap_slot else 0;

        const cb1_end: usize = if (overlap_ple_cb1) cfg.ple_layer_idx else split_layer;
        const cb2_end: usize = if (overlap_ple_cb1 and split_layer > cfg.ple_layer_idx) split_layer else cb1_end;

        // Multi-CB CPU-GPU overlap:
        // - CB1 commits deferred replay + embed + Layers 0..cb1_end-1 immediately so GPU starts running.
        // - When `ple_layer_idx > 0`, CPU runs 20 GB mmap `lookupEngramBatch` while GPU executes CB1!
        // - CB2 (if `cb2_end > cb1_end`) commits PLE + Layers ple_layer_idx..split_layer-1 so GPU keeps
        //   running while CPU encodes Layers split_layer..N-1 + hc_mixer + LM head + GPU Split-V argmax!
        var cmd1: ?metal.CommandBuffer = null;
        defer if (cmd1) |*c| c.deinit();
        if (cb1_end > 0) {
            var c1 = try self.device.beginCommandBuffer();
            errdefer c1.deinit();
            if (!self.mtp_enabled) {
                try self.encodePendingReplayBlit(&c1);
            }
            var enc = try c1.beginComputeEncoderConcurrent();
            errdefer enc.end();
            try self.encodePendingReplayCompute(&enc, can_fuse_pending_gdn_replay);
            try self.qwen4_kernels.encodeEmbedTile(
                &enc,
                BufferSlice.whole(tok_buf),
                self.weights.embed_tokens.weightsSlice(),
                self.weights.embed_tokens.scalesSlice(),
                self.weights.embed_tokens.biasesSlice(),
                BufferSlice.whole(&self.hyper_buf),
                1,
                d,
                hc,
            );
            enc.memoryBarrier();
            self.finishPendingReplayStateSwap();
            for (0..cb1_end) |li| {
                if (cfg.has_ple and li == cfg.ple_layer_idx) {
                    try self.encodePleLayer(&enc, 1, .none, null, false);
                }
                try self.encodeDecoderLayer(
                    &enc,
                    &self.weights.layers[li],
                    &self.layer_states[li],
                    li,
                    1,
                    self.pos,
                    main_rope_pos,
                    .{},
                    null,
                    .none,
                    false,
                    fused_replay_acc,
                    fused_replay_slot,
                );
            }
            enc.end();
            try c1.commit();
            cmd1 = c1;
        }

        if (overlap_ple_cb1) {
            const hist_len = cfg.ngram_size - 1;
            const emb_dst = (try self.curPleEmb().?.asSliceMut(f32))[0..cfg.ple_embed_dim];
            self.weights.lookupEngramBatch(&.{token_id}, self.ple_prev[0..hist_len], emb_dst);
        }

        var cmd2: ?metal.CommandBuffer = null;
        defer if (cmd2) |*c| c.deinit();
        if (cb2_end > cb1_end) {
            var c2 = try self.device.beginCommandBuffer();
            errdefer c2.deinit();
            var enc = try c2.beginComputeEncoderConcurrent();
            errdefer enc.end();
            for (cb1_end..cb2_end) |li| {
                if (cfg.has_ple and li == cfg.ple_layer_idx) {
                    try self.encodePleLayer(&enc, 1, .none, null, false);
                }
                try self.encodeDecoderLayer(
                    &enc,
                    &self.weights.layers[li],
                    &self.layer_states[li],
                    li,
                    1,
                    self.pos,
                    main_rope_pos,
                    .{},
                    null,
                    .none,
                    false,
                    fused_replay_acc,
                    fused_replay_slot,
                );
            }
            enc.end();
            try c2.commit();
            cmd2 = c2;
        }

        var cmd = try self.device.beginCommandBuffer();
        defer cmd.deinit();
        if (cb1_end == 0 and !self.mtp_enabled) {
            try self.encodePendingReplayBlit(&cmd);
        }

        {
            var enc = try cmd.beginComputeEncoderConcurrent();
            errdefer enc.end();

            if (cb1_end == 0) {
                try self.encodePendingReplayCompute(&enc, can_fuse_pending_gdn_replay);
                try self.qwen4_kernels.encodeEmbedTile(
                    &enc,
                    BufferSlice.whole(tok_buf),
                    self.weights.embed_tokens.weightsSlice(),
                    self.weights.embed_tokens.scalesSlice(),
                    self.weights.embed_tokens.biasesSlice(),
                    BufferSlice.whole(&self.hyper_buf),
                    1,
                    d,
                    hc,
                );
                enc.memoryBarrier();
                self.finishPendingReplayStateSwap();
            }

            for (cb2_end..cfg.num_hidden_layers) |li| {
                if (cfg.has_ple and li == cfg.ple_layer_idx) {
                    try self.encodePleLayer(&enc, 1, .none, null, false);
                }
                try self.encodeDecoderLayer(
                    &enc,
                    &self.weights.layers[li],
                    &self.layer_states[li],
                    li,
                    1,
                    self.pos,
                    main_rope_pos,
                    .{},
                    null,
                    .none,
                    false,
                    fused_replay_acc,
                    fused_replay_slot,
                );
            }

            try self.encodeHcForward(&enc, &self.weights.hc_mixer, 1, false);
            try self.encodeFinalLayerTapIfNeeded(&enc, 1);
            if (self.mtp_enabled) {
                if (self.last_pre_mixer_hyper) |*lmh| {
                    try self.encodeCopyF32HyperRows(&enc, BufferSlice.whole(&self.hyper_buf), BufferSlice.whole(lmh), 1);
                }
            }
            if (self.canUseFastCoarse2Argmax(lm, 1)) {
                try self.encodeFastCoarse2LmHeadArgmax(&enc, lm, BufferSlice.whole(&self.mixed_buf), 1);
            } else {
                try self.encodeHint8Linear(&enc, lm, BufferSlice.whole(&self.mixed_buf), BufferSlice.whole(&self.logits_buf), 1);
                enc.memoryBarrier();
                try self.qwen4_kernels.encodeArgmaxSplitVF32(
                    &enc,
                    BufferSlice.whole(&self.logits_buf),
                    BufferSlice.whole(&self.argmax_part_vals),
                    BufferSlice.whole(&self.argmax_part_ids),
                    BufferSlice.whole(&self.argmax_buf),
                    cfg.vocab_size,
                    1,
                );
            }
            enc.end();
        }

        try cmd.commit();
        try self.waitInFlightPrefill();
        _ = try cmd.wait(null, "qwen4_decode_greedy");
        self.last_hyper_override_row0 = false;
        self.verify_hyper_rows = 0;
        self.tap_last_rows = if (self.num_tap_layers > 0) 1 else 0;
        self.pos += 1;
        return (try self.argmax_buf.asSliceConst(u32))[0];
    }

    fn ensureSpeculativeBuffers(self: *Qwen4MetalSession) !void {
        const cfg = &self.weights.config;
        const m_cap = @max(@as(usize, 1), self.scfg.max_verify_tokens);
        if (self.verify_snap == null) {
            self.verify_snap = try VerifySnapshot.init(self.allocator, self.device, cfg, m_cap);
        }
        if (self.verify_logits_buf == null) {
            self.verify_logits_buf = try self.device.allocShared(m_cap * cfg.vocab_size * @sizeOf(f32));
        }
        if (self.weights.mtp != null and self.verify_pre_mixer_hyper == null) {
            self.verify_pre_mixer_hyper = try self.device.allocPrivate(m_cap * cfg.hcDim() * @sizeOf(f32));
        }
    }

    /// Marks the session state for zero-sync ping-pong speculative verify (`M = 1..16`).
    pub fn snapshotState(self: *Qwen4MetalSession) !void {
        try self.ensureSpeculativeBuffers();
        const snap = &self.verify_snap.?;
        snap.saved_pos = self.pos;
        snap.saved_ple_prev = self.ple_prev;
        snap.last_verify_m = 0;
        snap.valid = true;
        snap.ping_pong_m2 = false;
        snap.ping_pong_multi = false;
    }

    fn ensureVerifyTopKBuffersFor(self: *Qwen4MetalSession, min_rows: usize) !void {
        const want = @max(min_rows, @max(MAX_VERIFY_TOKENS, self.scfg.max_verify_tokens));
        if (self.verify_topk_bufs) |*tb| {
            if (tb.m_cap >= want) return;
            tb.deinit();
            self.verify_topk_bufs = null;
        }
        self.verify_topk_bufs = try VerifyTopKBuffers.init(self.device, want);
    }

    fn ensureVerifyTopKBuffers(self: *Qwen4MetalSession) !void {
        return self.ensureVerifyTopKBuffersFor(MAX_VERIFY_TOKENS);
    }

    fn prepareVerifyPingPong(self: *Qwen4MetalSession, tokens: []const u32) !*VerifySnapshot {
        if (tokens.len == 0) return error.EmptyPrompt;
        if (tokens.len > self.scfg.max_verify_tokens or tokens.len > MAX_VERIFY_TOKENS) return error.ContextLengthExceeded;
        if (self.pos + tokens.len > self.scfg.max_seq) return error.ContextLengthExceeded;
        try self.ensureSpeculativeBuffers();
        const snap = &self.verify_snap.?;
        if (!snap.valid or snap.saved_pos != self.pos) {
            try self.snapshotState();
        }
        @memcpy(snap.verify_tokens[0..tokens.len], tokens);
        // Zero-blit Ping-Pong fast paths:
        // - M == 2: step t=0 writes `cur` (acc=1) and t=1 writes `alt` (acc=2), O(1) restore for both!
        // - M in {1, 3..16}: 1-pass register-resident multi-token kernel reads `cur` (S_base) ONCE and writes
        //   `alt` (S_cur) ONCE, caching tiny `(sk, delta, decay)`. Full accept swaps in O(1); partial accept
        //   fuses in-register SSM replay directly into the NEXT step's GDN kernel (zero extra DRAM pass!).
        if (tokens.len == 2) {
            snap.ping_pong_m2 = true;
            snap.ping_pong_multi = false;
        } else {
            snap.ping_pong_m2 = false;
            snap.ping_pong_multi = true;
        }
        return snap;
    }

    pub fn verifyDraftTokens(self: *Qwen4MetalSession, tokens: []const u32) ![]const f32 {
        const snap = try self.prepareVerifyPingPong(tokens);
        try self.runChunkInternal(tokens, true, true, snap, false, null, false, null, .none, false);
        snap.last_verify_m = tokens.len;
        const total = tokens.len * self.weights.config.vocab_size;
        return (try self.verify_logits_buf.?.asSliceConst(f32))[0..total];
    }

    /// Fast greedy multi-token verification (`M = 1..16`): fuses 64-TG Split-V GPU argmax at the end of CB
    /// so CPU reads `M * 4 <= 64` bytes instead of scanning up to 16 MB of FP32 logits!
    pub fn verifyDraftTokensGreedy(self: *Qwen4MetalSession, tokens: []const u32) ![]const u32 {
        const snap = try self.prepareVerifyPingPong(tokens);
        try self.runChunkInternal(tokens, true, true, snap, false, null, false, null, .argmax, false);
        snap.last_verify_m = tokens.len;
        return (try self.argmax_buf.asSliceConst(u32))[0..tokens.len];
    }

    /// Fast GPU-assisted stochastic multi-token verification (`M = 1..16`, `top_k in 1..64`):
    /// optionally applies exact HF/OpenAI penalties in-place on GPU, then runs spill-free
    /// Split-V GPU Top-K so CPU reads `< 8 KB` instead of scanning up to 16 MB!
    pub fn verifyDraftTokensTopK(
        self: *Qwen4MetalSession,
        tokens: []const u32,
        top_k: usize,
        penalty_opt: ?VerifyPenaltySpec,
    ) !VerifyTopKResult {
        if (top_k == 0 or top_k > metal_kernels.TOPK_SPLITV_MAX_K) return error.InvalidConfig;
        const snap = try self.prepareVerifyPingPong(tokens);
        try self.ensureVerifyTopKBuffers();
        const tb = &self.verify_topk_bufs.?;

        var post_op: PostVerifyOp = .{ .topk = .{
            .top_k = top_k,
            .apply_penalties = false,
            .num_base_pen = 0,
            .num_draft_pen = 0,
            .rep_penalty = 1.0,
            .pres_penalty = 0.0,
            .freq_penalty = 0.0,
        } };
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
            post_op.topk.apply_penalties = (pen.base_entries.len > 0 or pen.draft_entries.len > 0);
            post_op.topk.num_base_pen = pen.base_entries.len;
            post_op.topk.num_draft_pen = pen.draft_entries.len;
            post_op.topk.rep_penalty = pen.rep_penalty;
            post_op.topk.pres_penalty = pen.pres_penalty;
            post_op.topk.freq_penalty = pen.freq_penalty;
        }

        try self.runChunkInternal(tokens, true, true, snap, false, null, false, null, post_op, false);
        snap.last_verify_m = tokens.len;
        const m = tokens.len;
        const total = m * self.weights.config.vocab_size;
        return .{
            .ids = (try tb.out_ids.asSliceConst(u32))[0 .. m * top_k],
            .vals = (try tb.out_vals.asSliceConst(f32))[0 .. m * top_k],
            .flags = (try tb.out_flags.asSliceConst(u32))[0..m],
            .logits = (try self.verify_logits_buf.?.asSliceConst(f32))[0..total],
            .top_k = top_k,
        };
    }

    /// GPU Split-V Top-K + full-vocab `sum_exp(inv_temp * (z - max_z))` verification (`M = 1..16`).
    /// Enables exact Top-P / Min-P sampling & speculative rejection without CPU full-vocab scan
    /// whenever the Top-K mass covers `top_p` (or `min_p` threshold sits inside Top-K)!
    pub fn verifyDraftTokensTopKWithSumExp(
        self: *Qwen4MetalSession,
        tokens: []const u32,
        top_k: usize,
        temperature: f32,
        penalty_opt: ?VerifyPenaltySpec,
    ) !VerifyTopKStatsResult {
        if (top_k == 0 or top_k > metal_kernels.TOPK_SPLITV_MAX_K) return error.InvalidConfig;
        if (!std.math.isFinite(temperature) or temperature <= 0.0) return error.InvalidConfig;
        const snap = try self.prepareVerifyPingPong(tokens);
        try self.ensureVerifyTopKBuffers();
        const tb = &self.verify_topk_bufs.?;

        var post_op: PostVerifyOp = .{ .topk_stats = .{
            .top_k = top_k,
            .inv_temp = 1.0 / temperature,
            .apply_penalties = false,
            .num_base_pen = 0,
            .num_draft_pen = 0,
            .rep_penalty = 1.0,
            .pres_penalty = 0.0,
            .freq_penalty = 0.0,
        } };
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
            post_op.topk_stats.apply_penalties = (pen.base_entries.len > 0 or pen.draft_entries.len > 0);
            post_op.topk_stats.num_base_pen = pen.base_entries.len;
            post_op.topk_stats.num_draft_pen = pen.draft_entries.len;
            post_op.topk_stats.rep_penalty = pen.rep_penalty;
            post_op.topk_stats.pres_penalty = pen.pres_penalty;
            post_op.topk_stats.freq_penalty = pen.freq_penalty;
        }

        try self.runChunkInternal(tokens, true, true, snap, false, null, false, null, post_op, false);
        snap.last_verify_m = tokens.len;
        const m = tokens.len;
        const total = m * self.weights.config.vocab_size;
        return .{
            .ids = (try tb.out_ids.asSliceConst(u32))[0 .. m * top_k],
            .vals = (try tb.out_vals.asSliceConst(f32))[0 .. m * top_k],
            .flags = (try tb.out_flags.asSliceConst(u32))[0..m],
            .sum_exp = (try tb.out_sum_exp.asSliceConst(f32))[0..m],
            .logits = (try self.verify_logits_buf.?.asSliceConst(f32))[0..total],
            .top_k = top_k,
        };
    }

    /// M=1 non-speculative GPU Split-V Top-K + full-vocab `sum_exp` decode step.
    pub fn decodeStepTopKWithSumExp(
        self: *Qwen4MetalSession,
        token_id: u32,
        top_k: usize,
        temperature: f32,
        penalty_opt: ?VerifyPenaltySpec,
    ) !VerifyTopKStatsResult {
        if (top_k == 0 or top_k > metal_kernels.TOPK_SPLITV_MAX_K) return error.InvalidConfig;
        if (!std.math.isFinite(temperature) or temperature <= 0.0) return error.InvalidConfig;
        if (self.pos + 1 > self.scfg.max_seq) return error.ContextLengthExceeded;
        try self.ensureBatchLogitsBuffer(1);
        try self.ensureVerifyTopKBuffers();
        const tb = &self.verify_topk_bufs.?;

        var post_op: PostVerifyOp = .{ .topk_stats = .{
            .top_k = top_k,
            .inv_temp = 1.0 / temperature,
            .apply_penalties = false,
            .num_base_pen = 0,
            .num_draft_pen = 0,
            .rep_penalty = 1.0,
            .pres_penalty = 0.0,
            .freq_penalty = 0.0,
        } };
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
            post_op.topk_stats.apply_penalties = (pen.base_entries.len > 0 or pen.draft_entries.len > 0);
            post_op.topk_stats.num_base_pen = pen.base_entries.len;
            post_op.topk_stats.num_draft_pen = pen.draft_entries.len;
            post_op.topk_stats.rep_penalty = pen.rep_penalty;
            post_op.topk_stats.pres_penalty = pen.pres_penalty;
            post_op.topk_stats.freq_penalty = pen.freq_penalty;
        }

        const tok = [_]u32{token_id};
        try self.runChunkInternal(&tok, true, true, null, false, null, false, null, post_op, false);
        const total = self.weights.config.vocab_size;
        return .{
            .ids = (try tb.out_ids.asSliceConst(u32))[0..top_k],
            .vals = (try tb.out_vals.asSliceConst(f32))[0..top_k],
            .flags = (try tb.out_flags.asSliceConst(u32))[0..1],
            .sum_exp = (try tb.out_sum_exp.asSliceConst(f32))[0..1],
            .logits = (try self.verify_logits_buf.?.asSliceConst(f32))[0..total],
            .top_k = top_k,
        };
    }

    pub fn restoreStateTo(self: *Qwen4MetalSession, accepted_count: usize) !void {
        const snap = &(self.verify_snap orelse return error.InvalidConfig);
        if (!snap.valid or accepted_count > snap.last_verify_m) return error.ContextLengthExceeded;

        const cfg = &self.weights.config;

        // O(1) zero-blit, zero-sync Ping-Pong restore for M = 2 verify!
        if (snap.ping_pong_m2 and snap.last_verify_m == 2) {
            const used_fused_conv = (cfg.linear_key_head_dim == 128 and cfg.linear_value_head_dim == 128 and cfg.linear_conv_kernel_dim == 4);
            if (accepted_count == 2) {
                for (self.layer_states) |*st| {
                    switch (st.*) {
                        .linear_attention => |*g| {
                            g.ssm_active ^= 1;
                            g.conv_active = if (used_fused_conv) (g.conv_active + 2) % 3 else (g.conv_active + 1) % 3;
                        },
                        .full_attention => |*q| {
                            q.tail_active ^= 1;
                        },
                    }
                }
                if (cfg.has_ple) self.ple_active ^= 1;
                self.last_hyper_override_row0 = false;
                self.verify_hyper_rows = @min(self.verify_hyper_rows, 2);
                snap.valid = false;
                snap.ping_pong_m2 = false;
                return;
            }
            if (accepted_count == 1) {
                // `ssm_active` already holds exact post-step-0 GDN & PLE states!
                if (used_fused_conv) {
                    for (self.layer_states) |*st| {
                        if (st.* == .linear_attention) {
                            st.linear_attention.conv_active = (st.linear_attention.conv_active + 1) % 3;
                        }
                    }
                }
                self.ple_prev = snap.saved_ple_prev;
                if (cfg.has_ple) {
                    const hist_len = cfg.ngram_size - 1;
                    for (0..hist_len - 1) |j| self.ple_prev[j] = self.ple_prev[j + 1];
                    self.ple_prev[hist_len - 1] = snap.verify_tokens[0];
                }
                self.pos = snap.saved_pos + 1;
                self.last_hyper_override_row0 = true;
                self.verify_hyper_rows = @min(self.verify_hyper_rows, 1);
                snap.valid = false;
                snap.ping_pong_m2 = false;
                return;
            }
            return error.InvalidConfig;
        }

        // Zero-blit Ping-Pong restore for M in {1, 3..16} verify:
        // - Full accept (`accepted_count == M`): O(1) buffer-index swap, ZERO GPU work!
        // - Zero accept (`accepted_count == 0`): `cur` still holds exact base state, O(1), ZERO GPU work!
        // - Partial accept (`0 < acc < M`): defer replay; next step fuses in-register SSM replay directly
        //   into its GDN kernel (skipping 30 standalone `gdn_commit_replay` DRAM passes!).
        if (snap.ping_pong_multi) {
            if (accepted_count == snap.last_verify_m and snap.last_verify_m > 0) {
                for (self.layer_states) |*st| {
                    switch (st.*) {
                        .linear_attention => |*g| {
                            g.ssm_active ^= 1;
                            g.conv_active = (g.conv_active + 1) % 3;
                        },
                        .full_attention => |*q| {
                            q.tail_active ^= 1;
                        },
                    }
                }
                if (cfg.has_ple) self.ple_active ^= 1;
                self.last_hyper_override_row0 = false;
                self.verify_hyper_rows = @min(self.verify_hyper_rows, accepted_count);
                snap.valid = false;
                snap.ping_pong_multi = false;
                return;
            }

            if (accepted_count == 0) {
                self.ple_prev = snap.saved_ple_prev;
                self.pos = snap.saved_pos;
                self.last_hyper_override_row0 = false;
                self.verify_hyper_rows = 0;
                snap.valid = false;
                snap.ping_pong_multi = false;
                return;
            }

            // Defer GPU replay to the start of the NEXT step's command buffer (ZERO extra `commitAndWait`!).
            // `flushPendingReplay()` guarantees 100% consistency before checkpoints, MTP, or inspection.
            self.pending_commit_replay = .{
                .accepted_count = accepted_count,
                .cap_slot = snap.cap_active,
                .saved_pos = snap.saved_pos,
            };

            self.ple_prev = snap.saved_ple_prev;
            if (cfg.has_ple) {
                const hist_len = cfg.ngram_size - 1;
                for (0..accepted_count) |i| {
                    for (0..hist_len - 1) |j| self.ple_prev[j] = self.ple_prev[j + 1];
                    self.ple_prev[hist_len - 1] = snap.verify_tokens[i];
                }
            }
            self.pos = snap.saved_pos + accepted_count;
            self.last_hyper_override_row0 = false;
            self.verify_hyper_rows = @min(self.verify_hyper_rows, accepted_count);
            snap.valid = false;
            snap.ping_pong_multi = false;
            return;
        }

        return error.InvalidConfig;
    }

    fn encodePendingReplayBlit(self: *Qwen4MetalSession, cmd: *metal.CommandBuffer) MetalError!void {
        const pend = self.pending_commit_replay orelse return;
        const lmh = &(self.last_pre_mixer_hyper orelse return);
        const vh = &(self.verify_pre_mixer_hyper orelse return);
        const hc_dim = self.weights.config.hcDim();
        const row_bytes: u64 = @as(u64, hc_dim) * @sizeOf(f32);
        var blit = try cmd.beginBlitEncoder();
        errdefer blit.end();
        try blit.copy(vh, @as(u64, pend.accepted_count - 1) * row_bytes, lmh, 0, row_bytes);
        blit.end();
    }

    fn encodePendingReplayCompute(self: *Qwen4MetalSession, enc: *ComputeEncoder, skip_gdn_ssm: bool) MetalError!void {
        const pend = self.pending_commit_replay orelse return;
        const snap = &(self.verify_snap orelse return);
        const cfg = &self.weights.config;
        const hc_dim = cfg.hcDim();
        const acc = pend.accepted_count;
        const slot = pend.cap_slot;

        if (cfg.has_ple) {
            if (self.curPleConv()) |p_base| {
                if (self.altPleConv()) |p_alt| {
                    try self.qwen4_kernels.encodePleConvCommitReplay(
                        enc,
                        BufferSlice.whole(&snap.capture_ple_conv_in.?),
                        BufferSlice.whole(p_base),
                        BufferSlice.whole(p_alt),
                        acc,
                        hc_dim,
                        cfg.ple_conv_kernel_size,
                        cfg.ngram_size,
                    );
                }
            }
        }

        const r_comp = cfg.indexer_compress_ratio;
        const old_tail_len = pend.saved_pos % r_comp;
        const acc_blks = (old_tail_len + acc) / r_comp;
        const new_tail_len = (old_tail_len + acc) % r_comp;

        for (self.layer_states, 0..) |*st, li| {
            if (snap.layer_to_gdn[li]) |gi| {
                const g = &st.linear_attention;
                try self.qwen4_kernels.encodeGdnConvCommitReplay(
                    enc,
                    BufferSlice.whole(&snap.capture_qkv_in[gi]),
                    BufferSlice.whole(g.curConv()),
                    BufferSlice.whole(g.nextConv1()),
                    acc,
                    cfg.gdnConvDim(),
                    cfg.linear_conv_kernel_dim,
                );
                if (!skip_gdn_ssm) {
                    // 128-TG dv-split in-place SSM commit replay (`curSsm -> curSsm`)
                    try self.qwen4_kernels.encodeGdnCommitReplay(
                        enc,
                        BufferSlice.whole(g.curSsm()),
                        BufferSlice.whole(g.curSsm()),
                        BufferSlice.whole(&snap.capture_sk[slot][gi]),
                        BufferSlice.whole(&snap.capture_delta[slot][gi]),
                        BufferSlice.whole(&snap.capture_decay[slot][gi]),
                        acc,
                        cfg.linear_num_key_heads,
                        cfg.linear_num_value_heads,
                        cfg.linear_key_head_dim,
                        cfg.linear_value_head_dim,
                    );
                }
            } else if (snap.layer_to_qsa[li]) |qi| {
                const qs = &st.full_attention;
                if (acc_blks == 0) {
                    try self.qwen4_kernels.encodeCopyF16Rows(
                        enc,
                        BufferSlice.whole(&snap.capture_idx_raw_k[qi]),
                        BufferSlice.whole(qs.curTail()),
                        0,
                        old_tail_len,
                        acc,
                        cfg.indexer_head_dim,
                    );
                } else if (new_tail_len > 0) {
                    try self.qwen4_kernels.encodeCopyF16Rows(
                        enc,
                        BufferSlice.whole(&snap.capture_idx_raw_k[qi]),
                        BufferSlice.whole(qs.curTail()),
                        acc_blks * r_comp - old_tail_len,
                        0,
                        new_tail_len,
                        cfg.indexer_head_dim,
                    );
                }
            }
        }
    }

    fn finishPendingReplayStateSwap(self: *Qwen4MetalSession) void {
        if (self.pending_commit_replay == null) return;
        for (self.layer_states) |*st| {
            if (st.* == .linear_attention) {
                const g = &st.linear_attention;
                // `curSsm()` was updated in-place (or will be fused in-register); only advance `conv_active`!
                g.conv_active = (g.conv_active + 1) % 3;
            }
        }
        if (self.weights.config.has_ple) self.ple_active ^= 1;
        self.pending_commit_replay = null;
    }

    /// Flushes any deferred partial-accept GDN/PLE commit replay synchronously.
    /// Automatically invoked before prefix-cache checkpoints and MTP steps; normal forward/verify
    /// steps fuse the replay directly into their own CommandBuffer (zero extra sync!).
    pub fn flushPendingReplay(self: *Qwen4MetalSession) !void {
        try self.waitInFlightPrefill();
        if (self.pending_commit_replay == null) return;
        var cmd = try self.device.beginCommandBuffer();
        defer cmd.deinit();
        try self.encodePendingReplayBlit(&cmd);
        {
            var enc = try cmd.beginComputeEncoderConcurrent();
            errdefer enc.end();
            try self.encodePendingReplayCompute(&enc, false);
            enc.end();
        }
        _ = try cmd.commitAndWait(null, "qwen4_gdn_commit_replay");
        self.finishPendingReplayStateSwap();
    }

    pub fn prefixKvBytesUsed(self: *const Qwen4MetalSession) u64 {
        var total: u64 = 0;
        for (self.prefix_ckpts) |ck_opt| {
            if (ck_opt) |ck| total += ck.qsa_kv_bytes;
        }
        return total;
    }

    pub fn prefixCheckpointHasQsaKv(self: *const Qwen4MetalSession, slot: usize) bool {
        if (slot >= MAX_PREFIX_CHECKPOINTS) return false;
        if (self.prefix_ckpts[slot]) |ck| return ck.valid and ck.has_qsa_kv;
        return false;
    }

    pub fn invalidatePrefixCheckpoint(self: *Qwen4MetalSession, slot: usize) void {
        if (slot >= MAX_PREFIX_CHECKPOINTS) return;
        if (self.prefix_ckpts[slot]) |*ck| {
            ck.freeQsaKv(self.allocator);
            ck.valid = false;
        }
    }

    pub fn prepareSavePrefixCheckpoint(self: *Qwen4MetalSession, slot: usize) !void {
        try self.waitInFlightPrefill();
        if (slot >= MAX_PREFIX_CHECKPOINTS) return error.InvalidConfig;
        try self.flushPendingReplay();
        const cfg = &self.weights.config;
        const num_gdn = cfg.numLinearAttnLayers();
        const num_qsa = cfg.numFullAttnLayers();
        if (self.prefix_ckpts[slot] == null) {
            self.prefix_ckpts[slot] = try PrefixCheckpoint.init(self.allocator, self.device, cfg, num_gdn, self.weights.mtp != null);
        }
        const ck = &self.prefix_ckpts[slot].?;
        // Free previous QSA KV snapshot on this slot BEFORE checking GPU budget!
        ck.freeQsaKv(self.allocator);

        var needed_kv_bytes: u64 = @as(u64, num_qsa) * QsaKvSnapshot.byteCost(cfg, self.pos, self.scfg.kv_precision);
        const want_mtp_kv = (self.mtp_qsa_state != null and self.mtp_pos > 0);
        if (want_mtp_kv) {
            needed_kv_bytes += QsaKvSnapshot.byteCost(cfg, self.mtp_pos, self.scfg.kv_precision);
        }
        if (self.pos > 0 and needed_kv_bytes <= self.prefix_kv_budget_bytes) {
            while (self.prefixKvBytesUsed() +| needed_kv_bytes > self.prefix_kv_budget_bytes) {
                var victim: ?usize = null;
                var oldest_pos: usize = std.math.maxInt(usize);
                for (&self.prefix_ckpts, 0..) |*other_opt, si| {
                    if (si == slot) continue;
                    if (other_opt.*) |*ock| {
                        if (ock.has_qsa_kv and ock.saved_pos < oldest_pos) {
                            oldest_pos = ock.saved_pos;
                            victim = si;
                        }
                    }
                }
                const v = victim orelse break;
                if (self.prefix_ckpts[v]) |*vck| vck.freeQsaKv(self.allocator);
            }
        }
        const can_save_qsa_kv = (self.pos > 0) and
            (self.prefixKvBytesUsed() +| needed_kv_bytes <= self.prefix_kv_budget_bytes);

        if (can_save_qsa_kv) {
            const snaps = try self.allocator.alloc(QsaKvSnapshot, num_qsa);
            var built: usize = 0;
            errdefer {
                for (0..built) |i| snaps[i].deinit();
                self.allocator.free(snaps);
            }
            for (0..num_qsa) |qi| {
                snaps[qi] = try QsaKvSnapshot.init(self.device, cfg, self.pos, self.scfg.kv_precision);
                built += 1;
            }
            var mtp_snap: ?QsaKvSnapshot = null;
            errdefer if (mtp_snap) |*ms| ms.deinit();
            if (want_mtp_kv) {
                mtp_snap = try QsaKvSnapshot.init(self.device, cfg, self.mtp_pos, self.scfg.kv_precision);
            }
            ck.saved_qsa_kv = snaps;
            ck.saved_mtp_qsa_kv = mtp_snap;
            ck.qsa_kv_bytes = needed_kv_bytes;
            ck.has_qsa_kv = true;
        }
    }

    pub fn encodeSavePrefixCheckpoint(self: *Qwen4MetalSession, slot: usize, blit: *metal.BlitEncoder) !void {
        if (slot >= MAX_PREFIX_CHECKPOINTS) return error.InvalidConfig;
        const ck = &(self.prefix_ckpts[slot] orelse return error.InvalidConfig);
        const cfg = &self.weights.config;
        var gi: usize = 0;
        var qi: usize = 0;
        for (self.layer_states) |*st| {
            switch (st.*) {
                .linear_attention => |*g| {
                    const cur_c = g.curConv();
                    const cur_s = g.curSsm();
                    try blit.copy(cur_c, 0, &ck.saved_conv[gi], 0, cur_c.logical_bytes);
                    try blit.copy(cur_s, 0, &ck.saved_ssm[gi], 0, cur_s.logical_bytes);
                    gi += 1;
                },
                .full_attention => |*q| {
                    const cur_t = q.curTail();
                    try blit.copy(cur_t, 0, &ck.saved_idx_raw_k_tail[qi], 0, cur_t.logical_bytes);
                    if (ck.saved_qsa_kv) |snaps| {
                        try snaps[qi].copyFromQsaState(blit, cfg, q);
                    }
                    qi += 1;
                },
            }
        }
        if (self.mtp_qsa_state) |*mq| {
            if (ck.saved_mtp_idx_raw_k_tail) |*dst| {
                const cur_t = mq.curTail();
                try blit.copy(cur_t, 0, dst, 0, cur_t.logical_bytes);
            }
            if (ck.saved_mtp_qsa_kv) |*ms| {
                try ms.copyFromQsaState(blit, cfg, mq);
            }
        }
        if (self.curPleConv()) |ps| {
            if (ck.saved_ple_conv) |*dst| {
                try blit.copy(ps, 0, dst, 0, ps.logical_bytes);
            }
        }
        if (ck.saved_last_hyper) |*slh| {
            if (self.last_pre_mixer_hyper != null) {
                try blit.copy(self.activeLastHyper(), 0, slh, 0, slh.logical_bytes);
            }
        }
    }

    pub fn finishSavePrefixCheckpoint(self: *Qwen4MetalSession, slot: usize) void {
        if (slot >= MAX_PREFIX_CHECKPOINTS) return;
        const ck = &(self.prefix_ckpts[slot] orelse return);
        ck.saved_ple_prev = self.ple_prev;
        ck.saved_pos = self.pos;
        ck.saved_mtp_pos = self.mtp_pos;
        ck.saved_mrope_pos_offset = self.mrope_pos_offset;
        ck.valid = true;
    }

    pub fn savePrefixCheckpoint(self: *Qwen4MetalSession, slot: usize) !void {
        try self.prepareSavePrefixCheckpoint(slot);
        errdefer if (self.prefix_ckpts[slot]) |*ck| ck.freeQsaKv(self.allocator);

        var cmd = try self.device.beginCommandBuffer();
        defer cmd.deinit();
        {
            var blit = try cmd.beginBlitEncoder();
            errdefer blit.end();
            try self.encodeSavePrefixCheckpoint(slot, &blit);
            blit.end();
        }
        _ = try cmd.commitAndWait(null, "qwen4_save_prefix");
        self.finishSavePrefixCheckpoint(slot);
    }

    pub fn prepareRestorePrefixCheckpoint(self: *Qwen4MetalSession, slot: usize) !void {
        try self.waitInFlightPrefill();
        if (slot >= MAX_PREFIX_CHECKPOINTS) return error.InvalidConfig;
        const ck = &(self.prefix_ckpts[slot] orelse return error.InvalidConfig);
        if (!ck.valid) return error.InvalidConfig;
        if (ck.saved_pos > 0) {
            try self.ensureQsaCapacity(ck.saved_pos);
        }
    }

    pub fn encodeRestorePrefixCheckpoint(self: *Qwen4MetalSession, slot: usize, blit: *metal.BlitEncoder) !void {
        if (slot >= MAX_PREFIX_CHECKPOINTS) return error.InvalidConfig;
        const ck = &(self.prefix_ckpts[slot] orelse return error.InvalidConfig);
        if (!ck.valid) return error.InvalidConfig;
        const cfg = &self.weights.config;
        var gi: usize = 0;
        var qi: usize = 0;
        for (self.layer_states) |*st| {
            switch (st.*) {
                .linear_attention => |*g| {
                    const cur_c = g.curConv();
                    const cur_s = g.curSsm();
                    try blit.copy(&ck.saved_conv[gi], 0, cur_c, 0, cur_c.logical_bytes);
                    try blit.copy(&ck.saved_ssm[gi], 0, cur_s, 0, cur_s.logical_bytes);
                    gi += 1;
                },
                .full_attention => |*q| {
                    const cur_t = q.curTail();
                    try blit.copy(&ck.saved_idx_raw_k_tail[qi], 0, cur_t, 0, cur_t.logical_bytes);
                    if (ck.saved_qsa_kv) |snaps| {
                        try snaps[qi].copyToQsaState(blit, cfg, q);
                    }
                    qi += 1;
                },
            }
        }
        if (self.mtp_qsa_state) |*mq| {
            if (ck.saved_mtp_idx_raw_k_tail) |*src| {
                const cur_t = mq.curTail();
                try blit.copy(src, 0, cur_t, 0, cur_t.logical_bytes);
            }
            if (ck.saved_mtp_qsa_kv) |*ms| {
                try ms.copyToQsaState(blit, cfg, mq);
            }
        }
        if (self.curPleConv()) |ps| {
            if (ck.saved_ple_conv) |*src| {
                try blit.copy(src, 0, ps, 0, ps.logical_bytes);
            }
        }
        if (ck.saved_last_hyper) |*slh| {
            if (self.last_pre_mixer_hyper) |*lmh| {
                try blit.copy(slh, 0, lmh, 0, lmh.logical_bytes);
            }
        }
    }

    pub fn finishRestorePrefixCheckpoint(self: *Qwen4MetalSession, slot: usize) void {
        if (slot >= MAX_PREFIX_CHECKPOINTS) return;
        const ck = &(self.prefix_ckpts[slot] orelse return);
        self.ple_prev = ck.saved_ple_prev;
        self.pos = ck.saved_pos;
        self.mtp_pos = ck.saved_mtp_pos;
        self.mrope_pos_offset = ck.saved_mrope_pos_offset;
        self.last_hyper_override_row0 = false;
        self.verify_hyper_rows = 0;
        self.tap_last_rows = 0;
        self.pending_commit_replay = null;
        if (self.verify_snap) |*vs| {
            vs.valid = false;
            vs.ping_pong_m2 = false;
            vs.ping_pong_multi = false;
        }
    }

    pub fn restorePrefixCheckpoint(self: *Qwen4MetalSession, slot: usize) !void {
        try self.prepareRestorePrefixCheckpoint(slot);
        var cmd = try self.device.beginCommandBuffer();
        defer cmd.deinit();
        {
            var blit = try cmd.beginBlitEncoder();
            errdefer blit.end();
            try self.encodeRestorePrefixCheckpoint(slot, &blit);
            blit.end();
        }
        _ = try cmd.commitAndWait(null, "qwen4_restore_prefix");
        self.finishRestorePrefixCheckpoint(slot);
    }

    // ------------------------------------------------------------------------
    // Optional Qwen4 Native MTP-N Drafting (zero overhead when `weights.mtp == null`)
    // ------------------------------------------------------------------------

    /// Fast 64-TG Split-V GPU-argmax+prob MTP draft step: reads 8 bytes `(token_id, prob)` from GPU.
    pub fn mtpDraftStepGreedy(
        self: *Qwen4MetalSession,
        accepted_drafts: []const u32,
        next_token_id: u32,
        from_chained: bool,
    ) !MtpDraftStepGreedyResult {
        try self.mtpStepCore(accepted_drafts, next_token_id, from_chained, .argmax_prob, 0);
        const tok = (try self.argmax_buf.asSliceConst(u32))[0];
        const prob = (try self.argmax_prob_buf.asSliceConst(f32))[0];
        return .{ .token_id = tok, .prob = prob };
    }

    /// Fast GPU Split-V Top-K MTP draft step for lossless stochastic speculative decoding.
    pub fn mtpDraftStepTopK(
        self: *Qwen4MetalSession,
        accepted_drafts: []const u32,
        next_token_id: u32,
        from_chained: bool,
        top_k: usize,
    ) !MtpDraftStepTopKResult {
        if (top_k == 0 or top_k > metal_kernels.TOPK_SPLITV_MAX_K) return error.InvalidConfig;
        try self.ensureVerifyTopKBuffers();
        try self.mtpStepCore(accepted_drafts, next_token_id, from_chained, .topk, top_k);
        const tb = &self.verify_topk_bufs.?;
        return .{
            .ids = (try tb.out_ids.asSliceConst(u32))[0..top_k],
            .vals = (try tb.out_vals.asSliceConst(f32))[0..top_k],
            .flags = (try tb.out_flags.asSliceConst(u32))[0..1],
            .top_k = top_k,
        };
    }

    pub fn setMtpDraftVocabWindow(self: *Qwen4MetalSession, window: qwen38.dflash2.DFlash2DraftVocabWindow) void {
        self.mtp_draft_vocab_window = window;
    }

    pub fn setMtpEmpStepAcc(self: *Qwen4MetalSession, emp_step_acc: f32) void {
        self.mtp_emp_step_acc = if (std.math.isFinite(emp_step_acc))
            std.math.clamp(emp_step_acc, 0.35, 0.96)
        else
            0.78;
    }

    pub fn lastMtpEarlyExitStopped(self: *const Qwen4MetalSession) bool {
        const ctrl_buf = &(self.mtp_ctrl_buf orelse return false);
        const ctrl = ctrl_buf.asSliceConst(u32) catch return false;
        return ctrl[0] != 0;
    }

    pub fn lastMtpExecutedSteps(self: *const Qwen4MetalSession) usize {
        const ctrl_buf = &(self.mtp_ctrl_buf orelse return 0);
        const ctrl = ctrl_buf.asSliceConst(u32) catch return 0;
        return @intCast(ctrl[1]);
    }

    fn resolveMtpVocabWindow(self: *const Qwen4MetalSession, k_cands: usize) struct { prefix_len: usize, tail_start: usize } {
        const vocab_size = self.weights.config.vocab_size;
        const w = self.mtp_draft_vocab_window;
        if (w.prefix_len == 0 or w.prefix_len >= vocab_size or w.prefix_len < k_cands) {
            return .{ .prefix_len = 0, .tail_start = 0 };
        }
        if (w.tail_start >= w.prefix_len and w.tail_start < vocab_size) {
            if (w.prefix_len + (vocab_size - w.tail_start) >= vocab_size) {
                return .{ .prefix_len = 0, .tail_start = 0 };
            }
            return .{ .prefix_len = w.prefix_len, .tail_start = w.tail_start };
        }
        return .{ .prefix_len = w.prefix_len, .tail_start = vocab_size };
    }

    /// Single-CommandBuffer, Single-ComputeEncoder Multi-Step MTP-N engine using Fused 2-bit Coarse
    /// `lm_head` (with adaptive draft vocab window & inline FWHT-256) -> Top-32 -> Exact HINT8 Rescore ->
    /// In-Kernel Greedy/Stochastic Sampler, token chaining, and hardware Indirect-Dispatch GPU Early-Exit!
    fn mtpDraftMultiStepFusedSingleCb(
        self: *Qwen4MetalSession,
        accepted_drafts: []const u32,
        first_token_id: u32,
        max_k: usize,
        is_stochastic: bool,
        top_k_out: usize,
        inv_temp: f32,
        top_p: f32,
        min_p: f32,
        u_rands: []const f32,
        min_step_prob: f32,
        min_cum_prob: f32,
    ) !usize {
        const mtp = &(self.weights.mtp orelse return error.InvalidConfig);
        const lm = &(self.weights.lm_head orelse return error.InvalidConfig);
        const coarse = &(self.weights.mtp_coarse_lm_head orelse return error.InvalidConfig);
        const cfg = &self.weights.config;
        try self.waitInFlightPrefill();

        const m_step0 = accepted_drafts.len + 1;
        if (m_step0 > self.max_batch or max_k == 0 or max_k > 8) return error.InvalidConfig;
        try self.ensureQsaCapacity(self.mtp_pos + m_step0 + (max_k - 1));
        if (self.mtp_qsa_state == null or self.last_pre_mixer_hyper == null or
            self.mtp_ctrl_buf == null or self.mtp_indirect_args == null) return error.InvalidConfig;

        const hc_dim = cfg.hcDim();
        const row_bytes: u64 = @as(u64, hc_dim) * @sizeOf(f32);
        const tok_dst = try self.curTokBuf().asSliceMut(u32);
        if (accepted_drafts.len > 0) {
            @memcpy(tok_dst[0..accepted_drafts.len], accepted_drafts);
        }
        tok_dst[accepted_drafts.len] = first_token_id;

        const ctrl_dst = try self.mtp_ctrl_buf.?.asSliceMut(u32);
        ctrl_dst[0] = 0; // stop_flag
        ctrl_dst[1] = 0; // executed_steps
        ctrl_dst[2] = @bitCast(@as(f32, 1.0)); // cum_prob
        ctrl_dst[3] = @intCast(max_k);
        ctrl_dst[4] = @bitCast(@as(f32, 0.0)); // cum_accept
        ctrl_dst[5] = @bitCast(@as(f32, 1.0)); // stochastic chain_decay
        ctrl_dst[6] = 0;
        ctrl_dst[7] = 0;

        var cmd = try self.device.beginCommandBuffer();
        defer cmd.deinit();

        const hid_in_step0: BufferSlice = if (accepted_drafts.len == 0)
            self.activeLastHyperSlice()
        else if ((self.verify_hyper_rows == m_step0 and self.verify_pre_mixer_hyper != null) or
            (self.pending_commit_replay != null and self.pending_commit_replay.?.accepted_count == m_step0))
            BufferSlice.whole(&(self.verify_pre_mixer_hyper orelse return error.InvalidConfig))
        else blk: {
            const vh = &(self.verify_pre_mixer_hyper orelse return error.InvalidConfig);
            const last_sl = self.activeLastHyperSlice();
            var blit = try cmd.beginBlitEncoder();
            errdefer blit.end();
            try blit.copy(vh, 0, &self.mtp_in_hyper.?, 0, @as(u64, accepted_drafts.len) * row_bytes);
            try blit.copy(last_sl.buffer, last_sl.offset, &self.mtp_in_hyper.?, @as(u64, accepted_drafts.len) * row_bytes, row_bytes);
            blit.end();
            break :blk BufferSlice.whole(&self.mtp_in_hyper.?);
        };

        const target_cands: usize = if (is_stochastic)
            (if (top_k_out <= 32) @as(usize, 64) else @as(usize, 96))
        else
            @as(usize, 32);
        const win_cap: usize = if (self.mtp_draft_vocab_window.prefix_len >= 32 and self.mtp_draft_vocab_window.prefix_len < cfg.vocab_size)
            self.mtp_draft_vocab_window.prefix_len
        else
            cfg.vocab_size;
        const k_cands: usize = @min(target_cands, @min(win_cap, cfg.vocab_size));
        const win = self.resolveMtpVocabWindow(k_cands);
        const inline_coarse_fwht = (cfg.hidden_size <= 2048) and ((cfg.hidden_size % HINT8_BLOCK_SIZE) == 0);
        const slots_per_step: usize = Qwen4KernelLib.MTP_INDIRECT_SLOTS_PER_STEP;
        const mq = &self.mtp_qsa_state.?;
        const saved_tail_active = mq.tail_active;
        defer mq.tail_active = saved_tail_active;

        {
            var enc = try cmd.beginComputeEncoderConcurrent();
            errdefer {
                enc.clearIndirectGate();
                enc.end();
            }

            var cur_mtp_pos = self.mtp_pos;
            for (0..max_k) |step| {
                const m_this: usize = if (step == 0) m_step0 else 1;
                const hid_this: BufferSlice = if (step == 0) hid_in_step0 else BufferSlice.whole(&self.mtp_prev_hyper.?);
                if (step == 1) {
                    mq.tail_active = saved_tail_active ^ 1;
                }
                if (step >= 1) {
                    try enc.setIndirectGate(
                        &self.mtp_indirect_args.?,
                        (step - 1) * slots_per_step,
                        slots_per_step,
                    );
                }

                if (step == 0 and m_step0 > 1) {
                    const mtp_rope0 = qwen38.gdn_cpu.effectiveRopePos(cur_mtp_pos, self.mrope_pos_offset);
                    try self.encodeMtpPrefixAndKvOnly(
                        &enc,
                        mtp,
                        mq,
                        BufferSlice.whole(self.curTokBuf()),
                        hid_in_step0,
                        m_step0 - 1,
                        cur_mtp_pos,
                        mtp_rope0,
                        .{},
                    );
                    enc.memoryBarrier();
                    try self.encodeMtpPrefixAndLayerAt(
                        &enc,
                        BufferSlice.at(self.curTokBuf(), @as(u64, m_step0 - 1) * @sizeOf(u32)),
                        BufferSlice.at(hid_in_step0.buffer, hid_in_step0.offset + @as(u64, m_step0 - 1) * row_bytes),
                        1,
                        cur_mtp_pos + m_step0 - 1,
                    );
                } else {
                    try self.encodeMtpPrefixAndLayer(&enc, hid_this, m_this, cur_mtp_pos);
                }

                const last_hyper = BufferSlice.whole(&self.hyper_buf);
                // Overlap `last_hyper -> mtp_prev_hyper` and (step 0) `curTail -> altTail` with `hc_mixer`!
                if (step + 1 < max_k) {
                    const copy_rows: usize = 32;
                    const copy_elems: usize = (hc_dim * 2) / copy_rows;
                    try self.qwen4_kernels.encodeCopyF16Rows(
                        &enc,
                        last_hyper,
                        BufferSlice.whole(&self.mtp_prev_hyper.?),
                        0,
                        0,
                        copy_rows,
                        copy_elems,
                    );
                    if (step == 0) {
                        try self.qwen4_kernels.encodeCopyF16Rows(
                            &enc,
                            BufferSlice.whole(mq.curTail()),
                            BufferSlice.whole(mq.altTail()),
                            0,
                            0,
                            cfg.indexer_compress_ratio,
                            cfg.indexer_head_dim,
                        );
                    }
                }
                switch (mtp.body) {
                    .hint8 => |*h8| try self.encodeHcForwardAt(&enc, &h8.hc_mixer, last_hyper, 1, false),
                    .q4_g64 => |*q4| try self.encodeHcQ4ForwardAt(&enc, &q4.hc_mixer, last_hyper, 1),
                }
                if (!inline_coarse_fwht) {
                    try self.int8_kernels.encodeRotateHint8B256(
                        &enc,
                        BufferSlice.whole(&self.mixed_buf),
                        BufferSlice.whole(&self.x_rot_buf),
                        1,
                        cfg.hidden_size,
                        HINT8_SEED,
                    );
                    enc.memoryBarrier();
                }
                const mtp_verify_ms = [9]f32{ 8.75, 11.40, 13.90, 16.00, 17.85, 19.60, 21.15, 22.55, 23.85 };
                const ctx_extra_ms: f32 = @min(@as(f32, 4.0), (@as(f32, @floatFromInt(self.pos)) / 1024.0) * 0.052);
                const step_draft_ms: f32 = if (win.prefix_len == 0)
                    0.55
                else if (win.prefix_len <= 32_768)
                    0.36
                else if (win.prefix_len <= 65_536)
                    0.40
                else
                    0.48;
                const enable_rate_gate = (min_step_prob > 0.0 and min_cum_prob > 0.0);
                const emp_acc_param: f32 = if (enable_rate_gate)
                    (if (self.mtp_emp_step_acc > 0.0) self.mtp_emp_step_acc else 0.78)
                else
                    0.0;
                const cur_verify_ms: f32 = mtp_verify_ms[@min(step + 1, mtp_verify_ms.len - 1)] + ctx_extra_ms;
                const next_verify_delta_ms: f32 = if (step + 2 < mtp_verify_ms.len)
                    mtp_verify_ms[step + 2] - mtp_verify_ms[step + 1]
                else
                    0.0;
                try self.qwen4_kernels.encodeCoarse2FusedRescoreAndSampleMtpWithRateGate(
                    &enc,
                    if (inline_coarse_fwht) BufferSlice.whole(&self.mixed_buf) else BufferSlice.whole(&self.x_rot_buf),
                    BufferSlice.whole(&self.x_rot_buf),
                    BufferSlice.whole(&coarse.coarse_w),
                    BufferSlice.whole(&coarse.coarse_sb),
                    lm.weightsSlice(),
                    lm.scalesSlice(),
                    BufferSlice.whole(&self.mtp_cand_part_ids.?),
                    BufferSlice.whole(&self.mtp_cand_part_vals.?),
                    BufferSlice.whole(&self.mtp_cand_ids.?),
                    BufferSlice.whole(&self.mtp_rescore_vals.?),
                    BufferSlice.whole(self.curTokBuf()),
                    BufferSlice.whole(&self.mtp_multi_out_tokens.?),
                    BufferSlice.whole(&self.mtp_multi_out_probs.?),
                    BufferSlice.whole(&self.mtp_multi_topk_ids.?),
                    BufferSlice.whole(&self.mtp_multi_topk_probs.?),
                    BufferSlice.whole(&self.mtp_multi_topk_lens.?),
                    BufferSlice.whole(&self.mtp_ctrl_buf.?),
                    BufferSlice.whole(&self.mtp_indirect_args.?),
                    cfg.vocab_size,
                    cfg.hidden_size,
                    k_cands,
                    top_k_out,
                    win.prefix_len,
                    win.tail_start,
                    inline_coarse_fwht,
                    step,
                    max_k,
                    slots_per_step,
                    is_stochastic,
                    inv_temp,
                    top_p,
                    min_p,
                    if (step < u_rands.len) u_rands[step] else 0.0,
                    min_step_prob,
                    min_cum_prob,
                    emp_acc_param,
                    cur_verify_ms,
                    step_draft_ms,
                    next_verify_delta_ms,
                );
                enc.clearIndirectGate();
                if (step + 1 < max_k) {
                    enc.memoryBarrier();
                }

                cur_mtp_pos += m_this;
            }
            enc.end();
        }

        _ = try cmd.commitAndWait(null, "qwen4_mtp_multistep_fused");
        self.mtp_pos += m_step0;
        const ctrl_out = try self.mtp_ctrl_buf.?.asSliceConst(u32);
        return @min(@as(usize, ctrl_out[1]), max_k);
    }

    /// Iterative confidence-gated multi-step MTP-N greedy drafting (`max_k <= MAX_VERIFY_TOKENS - 1`).
    /// Auto-rolls `self.mtp_pos` back to the post-step-0 cursor before returning so chained unverified
    /// tokens never pollute MTP's QSA KV cache!
    pub fn mtpDraftMultiStepGreedy(
        self: *Qwen4MetalSession,
        accepted_drafts: []const u32,
        first_token_id: u32,
        max_k: usize,
        min_step_prob: f32,
        min_cum_prob: f32,
        out_tokens: []u32,
        out_probs: []f32,
    ) !usize {
        if (max_k == 0 or max_k >= MAX_VERIFY_TOKENS or max_k > out_tokens.len or max_k > out_probs.len) {
            return error.InvalidConfig;
        }
        if (self.weights.mtp_coarse_lm_head != null and self.mtp_cand_part_ids != null and max_k <= 8 and
            ((self.weights.config.hidden_size % HINT8_BLOCK_SIZE) == 0))
        {
            const zeros = [8]f32{ 0, 0, 0, 0, 0, 0, 0, 0 };
            const executed = try self.mtpDraftMultiStepFusedSingleCb(
                accepted_drafts,
                first_token_id,
                max_k,
                false,
                1,
                1.0,
                1.0,
                0.0,
                zeros[0..max_k],
                min_step_prob,
                min_cum_prob,
            );
            const toks = try self.mtp_multi_out_tokens.?.asSliceConst(u32);
            const probs = try self.mtp_multi_out_probs.?.asSliceConst(f32);
            for (0..executed) |k| {
                out_tokens[k] = toks[k];
                out_probs[k] = probs[k];
            }
            return executed;
        }
        var count: usize = 0;
        var cum_prob: f32 = 1.0;
        var cur_tok = first_token_id;
        var post_step0_pos: usize = self.mtp_pos;
        var flipped_tail = false;
        defer {
            if (flipped_tail) {
                if (self.mtp_qsa_state) |*mq| mq.tail_active ^= 1;
            }
            self.mtp_pos = post_step0_pos;
        }
        for (0..max_k) |k| {
            if (k == 1) {
                if (self.mtp_qsa_state) |*mq| {
                    mq.tail_active ^= 1;
                    flipped_tail = true;
                }
            }
            const res = if (k == 0)
                try self.mtpDraftStepGreedy(accepted_drafts, cur_tok, false)
            else
                try self.mtpDraftStepGreedy(&.{}, cur_tok, true);
            if (k == 0) post_step0_pos = self.mtp_pos;
            cum_prob *= res.prob;
            out_tokens[count] = res.token_id;
            out_probs[count] = res.prob;
            count += 1;
            cur_tok = res.token_id;
            if (res.prob < min_step_prob or cum_prob < min_cum_prob) break;
        }
        return count;
    }

    pub const MAX_MTP_STOCHASTIC_K: usize = 8;
    pub const MAX_MTP_SPARSE_TOP_K: usize = 64;

    pub const MtpStochasticDraftResult = struct {
        len: usize = 0,
        tokens: [MAX_MTP_STOCHASTIC_K]u32 = @splat(0),
        slot_probs: [MAX_MTP_STOCHASTIC_K]f32 = @splat(0.0),
        topk_ids: [MAX_MTP_STOCHASTIC_K][MAX_MTP_SPARSE_TOP_K]u32 = @splat(@splat(0)),
        topk_probs: [MAX_MTP_STOCHASTIC_K][MAX_MTP_SPARSE_TOP_K]f64 = @splat(@splat(0.0)),
        topk_lens: [MAX_MTP_STOCHASTIC_K]usize = @splat(0),
    };

    /// Iterative confidence-gated multi-step MTP-N stochastic drafting (`max_k <= MAX_MTP_STOCHASTIC_K`).
    /// Uses 2-bit coarse `lm_head` + exact Top-64 HINT8 rescore when available, filters by
    /// `(temperature, top_k, min_p, top_p)`, records exact sparse draft distributions for lossless
    /// stochastic verification, and auto-rolls `self.mtp_pos` back to post-step-0 cursor.
    pub fn mtpDraftMultiStepStochastic(
        self: *Qwen4MetalSession,
        accepted_drafts: []const u32,
        first_token_id: u32,
        max_k_in: usize,
        sampling: generation.SamplingConfig,
        rng: *generation.SplitMix64,
        min_step_prob: f32,
        min_cum_prob: f32,
    ) !MtpStochasticDraftResult {
        const max_k = @min(max_k_in, @min(MAX_MTP_STOCHASTIC_K, MAX_VERIFY_TOKENS - 1));
        var out = MtpStochasticDraftResult{};
        if (max_k == 0) return out;

        const vocab_size = self.weights.config.vocab_size;
        const req_k: usize = if (sampling.top_k) |tk| @min(tk, MAX_MTP_SPARSE_TOP_K) else MAX_MTP_SPARSE_TOP_K;
        const k_fetch: usize = @max(@as(usize, 2), @min(req_k, vocab_size));
        const inv_t: f32 = if (sampling.temperature > 0.0) 1.0 / sampling.temperature else 1.0;

        if (self.weights.mtp_coarse_lm_head != null and self.mtp_cand_part_ids != null and
            ((self.weights.config.hidden_size % HINT8_BLOCK_SIZE) == 0))
        {
            var u_rands: [MAX_MTP_STOCHASTIC_K]f32 = undefined;
            for (0..max_k) |s| u_rands[s] = @floatCast(rng.nextUnitF64());
            const executed = try self.mtpDraftMultiStepFusedSingleCb(
                accepted_drafts,
                first_token_id,
                max_k,
                true,
                k_fetch,
                inv_t,
                sampling.top_p,
                sampling.min_p,
                u_rands[0..max_k],
                min_step_prob,
                min_cum_prob,
            );
            const toks = try self.mtp_multi_out_tokens.?.asSliceConst(u32);
            const top1s = try self.mtp_multi_out_probs.?.asSliceConst(f32);
            const all_ids = try self.mtp_multi_topk_ids.?.asSliceConst(u32);
            const all_probs = try self.mtp_multi_topk_probs.?.asSliceConst(f32);
            const all_lens = try self.mtp_multi_topk_lens.?.asSliceConst(u32);

            for (0..executed) |step| {
                const n_eff: usize = @min(@as(usize, all_lens[step]), MAX_MTP_SPARSE_TOP_K);
                if (n_eff == 0) break;
                const base = step * MAX_MTP_SPARSE_TOP_K;
                for (0..n_eff) |i| {
                    out.topk_ids[step][i] = all_ids[base + i];
                    out.topk_probs[step][i] = @floatCast(all_probs[base + i]);
                }
                out.topk_lens[step] = n_eff;
                out.tokens[step] = toks[step];
                out.slot_probs[step] = top1s[step];
                out.len = step + 1;
            }
            return out;
        }

        var cum_prob: f32 = 1.0;
        var cur_tok = first_token_id;
        var post_step0_pos: usize = self.mtp_pos;
        var flipped_tail = false;
        defer {
            if (flipped_tail) {
                if (self.mtp_qsa_state) |*mq| mq.tail_active ^= 1;
            }
            self.mtp_pos = post_step0_pos;
        }
        for (0..max_k) |step| {
            if (step == 1) {
                if (self.mtp_qsa_state) |*mq| {
                    mq.tail_active ^= 1;
                    flipped_tail = true;
                }
            }
            const res = if (step == 0)
                try self.mtpDraftStepTopK(accepted_drafts, cur_tok, false, k_fetch)
            else
                try self.mtpDraftStepTopK(&.{}, cur_tok, true, k_fetch);
            if (step == 0) post_step0_pos = self.mtp_pos;
            if (res.flags[0] != 0) break;

            const n_in = @min(res.top_k, MAX_MTP_SPARSE_TOP_K);
            if (n_in == 0) break;
            const max_logit = res.vals[0];

            var weights_arr: [MAX_MTP_SPARSE_TOP_K]f32 = undefined;
            var w_sum: f64 = 0.0;
            for (0..n_in) |i| {
                const w = @exp((res.vals[i] - max_logit) * inv_t);
                weights_arr[i] = w;
                w_sum += w;
            }
            if (!(w_sum > 0.0) or !std.math.isFinite(w_sum)) break;

            // Apply optional min_p and top_p filtering in descending probability order
            var n_eff: usize = n_in;
            if (sampling.min_p > 0.0) {
                const thresh = weights_arr[0] * sampling.min_p;
                var keep: usize = 1;
                while (keep < n_eff and weights_arr[keep] >= thresh) : (keep += 1) {}
                n_eff = keep;
            }
            if (sampling.top_p > 0.0 and sampling.top_p < 1.0) {
                var csum: f64 = 0.0;
                var keep: usize = 0;
                while (keep < n_eff) : (keep += 1) {
                    csum += weights_arr[keep] / w_sum;
                    if (csum >= @as(f64, sampling.top_p)) {
                        keep += 1;
                        break;
                    }
                }
                n_eff = @max(@as(usize, 1), @min(keep, n_eff));
            }

            var eff_sum: f64 = 0.0;
            for (0..n_eff) |i| eff_sum += weights_arr[i];
            if (!(eff_sum > 0.0)) break;

            const inv_eff: f64 = 1.0 / eff_sum;
            const u = rng.nextUnitF64();
            var cdf: f64 = 0.0;
            var picked_idx: usize = n_eff - 1;
            for (0..n_eff) |i| {
                const p_i: f64 = @as(f64, weights_arr[i]) * inv_eff;
                out.topk_ids[step][i] = res.ids[i];
                out.topk_probs[step][i] = p_i;
                cdf += p_i;
                if (picked_idx == n_eff - 1 and u <= cdf) {
                    picked_idx = i;
                }
            }
            out.topk_lens[step] = n_eff;
            const chosen_tok = res.ids[picked_idx];
            const top1_prob: f32 = @floatCast(out.topk_probs[step][0]);
            out.tokens[step] = chosen_tok;
            out.slot_probs[step] = top1_prob;
            out.len = step + 1;

            cum_prob *= top1_prob;
            cur_tok = chosen_tok;
            if (top1_prob < min_step_prob or cum_prob < min_cum_prob) break;
        }
        return out;
    }

    const MtpPostMode = enum { logits, argmax_prob, topk };

    fn encodeMtpPrefixAndLayer(
        self: *Qwen4MetalSession,
        enc: *ComputeEncoder,
        hid_in: BufferSlice,
        m_mtp: usize,
        mtp_pos_start: usize,
    ) MetalError!void {
        return self.encodeMtpPrefixAndLayerAt(enc, BufferSlice.whole(self.curTokBuf()), hid_in, m_mtp, mtp_pos_start);
    }

    fn encodeMtpPrefixAndLayerAt(
        self: *Qwen4MetalSession,
        enc: *ComputeEncoder,
        tok_slice: BufferSlice,
        hid_in: BufferSlice,
        m_mtp: usize,
        mtp_pos_start: usize,
    ) MetalError!void {
        const mtp = &self.weights.mtp.?;
        const qsa_st = &self.mtp_qsa_state.?;
        const cfg = &self.weights.config;
        const d = cfg.hidden_size;
        const hc = cfg.hc_count;

        const use_fused_prefix: bool = (m_mtp <= 16) and ((d % HINT8_BLOCK_SIZE) == 0) and switch (mtp.body) {
            .hint8 => !self.useW8A8Nax(m_mtp * hc) and (m_mtp * hc <= Int8KernelLib.hint8_small_m_max),
            .q4_g64 => |*q4| (q4.fc_hidden.seed == HINT8_SEED) and (q4.fc_embedding.seed == HINT8_SEED),
        };
        const mtp_rope_pos = qwen38.gdn_cpu.effectiveRopePos(mtp_pos_start, self.mrope_pos_offset);

        if (use_fused_prefix) {
            // Fused 4-barrier prefix: overlap embed + hidden norm/FWHT, then emb norm/FWHT + fc_hidden!
            try self.qwen4_kernels.encodeEmbedTile(
                enc,
                tok_slice,
                self.weights.embed_tokens.weightsSlice(),
                self.weights.embed_tokens.scalesSlice(),
                self.weights.embed_tokens.biasesSlice(),
                BufferSlice.whole(&self.mtp_emb_buf.?),
                m_mtp,
                d,
                1,
            );
            try self.qwen4_kernels.encodeGroupRmsNormRotateH8Bf16Ex(
                enc,
                hid_in,
                BufferSlice.whole(&mtp.pre_fc_norm_hidden),
                BufferSlice.whole(&self.hc_normed),
                BufferSlice.whole(&self.x_rot_buf),
                m_mtp,
                hc,
                d,
                cfg.rms_norm_eps,
                true,
            );
            enc.memoryBarrier();

            try self.qwen4_kernels.encodeGroupRmsNormRotateH8Bf16Ex(
                enc,
                BufferSlice.whole(&self.mtp_emb_buf.?),
                BufferSlice.whole(&mtp.pre_fc_norm_embedding),
                BufferSlice.whole(&self.mtp_fc_emb.?),
                BufferSlice.whole(&self.mtp_norm_emb.?),
                m_mtp,
                1,
                d,
                cfg.rms_norm_eps,
                false,
            );
            switch (mtp.body) {
                .hint8 => |*h8| {
                    try self.int8_kernels.encodeGemvHint8PcPreRotated(
                        enc,
                        BufferSlice.whole(&self.x_rot_buf),
                        h8.fc_hidden.weightsSlice(),
                        h8.fc_hidden.scalesSlice(),
                        null,
                        BufferSlice.whole(&self.mtp_fc_hid.?),
                        m_mtp * hc,
                        h8.fc_hidden.rows_per_expert,
                        h8.fc_hidden.cols,
                    );
                    enc.memoryBarrier();

                    try self.int8_kernels.encodeGemvHint8PcPreRotated(
                        enc,
                        BufferSlice.whole(&self.mtp_norm_emb.?),
                        h8.fc_embedding.weightsSlice(),
                        h8.fc_embedding.scalesSlice(),
                        null,
                        BufferSlice.whole(&self.mtp_fc_emb.?),
                        m_mtp,
                        h8.fc_embedding.rows_per_expert,
                        h8.fc_embedding.cols,
                    );
                    enc.memoryBarrier();
                },
                .q4_g64 => |*q4| {
                    try self.qwen4_kernels.encodeGemvQ4G64F32(
                        enc,
                        BufferSlice.whole(&self.x_rot_buf),
                        q4.fc_hidden.weightsSlice(),
                        q4.fc_hidden.sbSlice(),
                        BufferSlice.whole(&self.mtp_fc_hid.?),
                        m_mtp * hc,
                        q4.fc_hidden.rows_per_expert,
                        q4.fc_hidden.cols,
                    );
                    enc.memoryBarrier();

                    try self.qwen4_kernels.encodeGemvQ4G64F32(
                        enc,
                        BufferSlice.whole(&self.mtp_norm_emb.?),
                        q4.fc_embedding.weightsSlice(),
                        q4.fc_embedding.sbSlice(),
                        BufferSlice.whole(&self.mtp_fc_emb.?),
                        m_mtp,
                        q4.fc_embedding.rows_per_expert,
                        q4.fc_embedding.cols,
                    );
                    enc.memoryBarrier();
                },
            }

            try self.qwen4_kernels.encodeMtpCombine(
                enc,
                BufferSlice.whole(&self.mtp_fc_hid.?),
                BufferSlice.whole(&self.mtp_fc_emb.?),
                BufferSlice.whole(&self.hyper_buf),
                m_mtp,
                d,
                hc,
            );
            enc.memoryBarrier();

            var st_union = LayerState{ .full_attention = qsa_st.* };
            switch (mtp.body) {
                .hint8 => |*h8| {
                    try self.encodeDecoderLayer(enc, &h8.layer, &st_union, null, m_mtp, mtp_pos_start, mtp_rope_pos, .{}, null, .none, false, 0, 0);
                },
                .q4_g64 => |*q4| {
                    var view = LayerStateView.fromMain(&st_union);
                    try self.encodeDecoderLayerView(enc, null, q4, &view, null, m_mtp, mtp_pos_start, mtp_rope_pos, .{}, null, .none, false, 0, 0);
                },
            }
            qsa_st.* = st_union.full_attention;
        } else {
            try self.qwen4_kernels.encodeEmbedTile(
                enc,
                tok_slice,
                self.weights.embed_tokens.weightsSlice(),
                self.weights.embed_tokens.scalesSlice(),
                self.weights.embed_tokens.biasesSlice(),
                BufferSlice.whole(&self.mtp_emb_buf.?),
                m_mtp,
                d,
                1,
            );
            enc.memoryBarrier();
            try self.qwen4_kernels.encodeGroupRmsNormBf16(
                enc,
                BufferSlice.whole(&self.mtp_emb_buf.?),
                BufferSlice.whole(&mtp.pre_fc_norm_embedding),
                BufferSlice.whole(&self.mtp_norm_emb.?),
                m_mtp,
                1,
                d,
                cfg.rms_norm_eps,
            );
            try self.qwen4_kernels.encodeGroupRmsNormBf16(
                enc,
                hid_in,
                BufferSlice.whole(&mtp.pre_fc_norm_hidden),
                BufferSlice.whole(&self.hc_normed),
                m_mtp,
                hc,
                d,
                cfg.rms_norm_eps,
            );
            enc.memoryBarrier();
            try self.encodeMtpProjAndLayer(enc, mtp, qsa_st, m_mtp, mtp_pos_start, mtp_rope_pos, .{});
        }
    }

    /// Projects ONLY `[k_proj; v_proj]` and `idx_k` (last `idx_head_dim` rows of `idx_qk`) from `mixed_buf`,
    /// skipping `q_proj` (83%) and `idx_q` (5%) for bit-exact KV-only MTP prefill/ingest sync!
    fn encodeMtpQkvKvOnly(
        self: *const Qwen4MetalSession,
        enc: *ComputeEncoder,
        mtp: *const MetalMtpWeights,
        m_mtp: usize,
    ) MetalError!void {
        const cfg = &self.weights.config;
        const d = cfg.hidden_size;
        const idx_q_rows = cfg.indexer_n_heads * cfg.indexer_head_dim;
        const idx_k_rows = cfg.indexer_head_dim;
        const kv_row_bytes: u64 = @as(u64, cfg.kvDim()) * @sizeOf(f32);
        const idx_k_row_bytes: u64 = @as(u64, idx_k_rows) * @sizeOf(f32);

        switch (mtp.body) {
            .q4_g64 => |*q4| {
                const bank = &q4.qkv_idx_bank;
                const sr = [4]usize{ bank.slice_rows[1], bank.slice_rows[2], 0, 0 };
                const so = [4]usize{ bank.sb_elem_offsets[1], bank.sb_elem_offsets[2], 0, 0 };
                const idx_k_w = BufferSlice.at(&bank.weights, bank.weight_offsets[3] + @as(u64, idx_q_rows) * @as(u64, bank.cols / 2));
                const idx_k_sb = BufferSlice.at(&bank.sb, bank.sb_offsets[3] + @as(u64, idx_q_rows) * @as(u64, bank.groups) * 4);

                if (m_mtp > 8 and self.qwen4_kernels.hasQ4Nax()) {
                    const x_f16_cap: usize = @intCast(self.x_i8_buf.logical_bytes / (d * @sizeOf(f16)));
                    const max_strip: usize = @max(@as(usize, 1), x_f16_cap);
                    var off: usize = 0;
                    while (off < m_mtp) {
                        const strip = @min(max_strip, m_mtp - off);
                        const x_sl = BufferSlice.at(&self.mixed_buf, @as(u64, off) * @as(u64, d) * @sizeOf(f32));
                        const k_sl = BufferSlice.at(&self.k_buf, @as(u64, off) * kv_row_bytes);
                        const v_sl = BufferSlice.at(&self.v_buf, @as(u64, off) * kv_row_bytes);
                        const ik_sl = BufferSlice.at(&self.idx_qk_buf, @as(u64, off) * idx_k_row_bytes);
                        try self.qwen4_kernels.encodeRotateHint8B256F16(enc, x_sl, BufferSlice.whole(&self.x_i8_buf), strip, d, bank.seed);
                        enc.memoryBarrier();
                        try self.qwen4_kernels.encodeMatmulQ4G64Stacked4NaxF16InF32(
                            enc,
                            BufferSlice.whole(&self.x_i8_buf),
                            bank.sliceWeightSlice(1),
                            bank.sbSlice(),
                            k_sl,
                            v_sl,
                            null,
                            null,
                            strip,
                            bank.cols,
                            2,
                            sr,
                            so,
                        );
                        try self.qwen4_kernels.encodeMatmulQ4G64NaxF16InF32(
                            enc,
                            BufferSlice.whole(&self.x_i8_buf),
                            idx_k_w,
                            idx_k_sb,
                            ik_sl,
                            strip,
                            idx_k_rows,
                            bank.cols,
                        );
                        off += strip;
                        if (off < m_mtp) enc.memoryBarrier();
                    }
                } else {
                    const x_rot_floats: usize = @intCast(self.x_rot_buf.logical_bytes / @sizeOf(f32));
                    const max_strip: usize = @max(@as(usize, 1), x_rot_floats / d);
                    var off: usize = 0;
                    while (off < m_mtp) {
                        const strip = @min(max_strip, m_mtp - off);
                        const x_sl = BufferSlice.at(&self.mixed_buf, @as(u64, off) * @as(u64, d) * @sizeOf(f32));
                        const k_sl = BufferSlice.at(&self.k_buf, @as(u64, off) * kv_row_bytes);
                        const v_sl = BufferSlice.at(&self.v_buf, @as(u64, off) * kv_row_bytes);
                        const ik_sl = BufferSlice.at(&self.idx_qk_buf, @as(u64, off) * idx_k_row_bytes);
                        try self.int8_kernels.encodeRotateHint8B256(enc, x_sl, BufferSlice.whole(&self.x_rot_buf), strip, d, bank.seed);
                        enc.memoryBarrier();
                        try self.qwen4_kernels.encodeGemvQ4G64Stacked4F32(
                            enc,
                            BufferSlice.whole(&self.x_rot_buf),
                            bank.sliceWeightSlice(1),
                            bank.sbSlice(),
                            k_sl,
                            v_sl,
                            null,
                            null,
                            strip,
                            bank.cols,
                            2,
                            sr,
                            so,
                        );
                        try self.qwen4_kernels.encodeGemvQ4G64F32(
                            enc,
                            BufferSlice.whole(&self.x_rot_buf),
                            idx_k_w,
                            idx_k_sb,
                            ik_sl,
                            strip,
                            idx_k_rows,
                            bank.cols,
                        );
                        off += strip;
                        if (off < m_mtp) enc.memoryBarrier();
                    }
                }
            },
            .hint8 => |*h8| {
                const bank = &h8.layer.attn.full_attention.qkv_idx_bank;
                const sr = [4]usize{ bank.slice_rows[1], bank.slice_rows[2], 0, 0 };
                const so = [4]usize{ bank.scale_elem_offsets[1], bank.scale_elem_offsets[2], 0, 0 };
                const idx_k_w = BufferSlice.at(&bank.weights, bank.weight_offsets[3] + @as(u64, idx_q_rows) * @as(u64, bank.cols));
                const idx_k_s = BufferSlice.at(&bank.scales, bank.scale_offsets[3] + @as(u64, idx_q_rows) * @sizeOf(f32));
                try self.encodeLinearPrepare(enc, BufferSlice.whole(&self.mixed_buf), m_mtp, d);
                enc.memoryBarrier();
                if (self.useW8A8Nax(m_mtp)) {
                    try self.int8_kernels.encodeMatmulI8W8A8PcStacked4(
                        enc,
                        BufferSlice.whole(&self.x_i8_buf),
                        BufferSlice.whole(&self.x_scales_buf),
                        bank.sliceWeightSlice(1),
                        bank.scalesSlice(),
                        BufferSlice.whole(&self.k_buf),
                        BufferSlice.whole(&self.v_buf),
                        null,
                        null,
                        m_mtp,
                        bank.cols,
                        2,
                        sr,
                        so,
                        false,
                    );
                    try self.int8_kernels.encodeMatmulI8W8A8Pc(
                        enc,
                        BufferSlice.whole(&self.x_i8_buf),
                        BufferSlice.whole(&self.x_scales_buf),
                        idx_k_w,
                        idx_k_s,
                        null,
                        BufferSlice.whole(&self.idx_qk_buf),
                        m_mtp,
                        idx_k_rows,
                        bank.cols,
                    );
                } else {
                    try self.int8_kernels.encodeGemvHint8PcPreRotatedStacked(
                        enc,
                        BufferSlice.whole(&self.x_rot_buf),
                        bank.sliceWeightSlice(1),
                        bank.scalesSlice(),
                        BufferSlice.whole(&self.k_buf),
                        BufferSlice.whole(&self.v_buf),
                        null,
                        null,
                        m_mtp,
                        bank.cols,
                        2,
                        sr,
                        so,
                        false,
                    );
                    try self.int8_kernels.encodeGemvHint8PcPreRotated(
                        enc,
                        BufferSlice.whole(&self.x_rot_buf),
                        idx_k_w,
                        idx_k_s,
                        null,
                        BufferSlice.whole(&self.idx_qk_buf),
                        m_mtp,
                        idx_k_rows,
                        bank.cols,
                    );
                }
            },
        }
    }

    /// Runs ONLY `fc_emb + fc_hid -> combine -> attn_hc -> [k; v; idx_k] -> KV & idx_block_k write`
    /// for MTP prefill/ingest sync, skipping `q_proj`, `idx_q`, QSA SDPA, `o_proj`, `mlp_hc`, and MoE!
    fn encodeMtpProjAndKvOnly(
        self: *Qwen4MetalSession,
        enc: *ComputeEncoder,
        mtp: *const MetalMtpWeights,
        qsa_st: *QsaLayerState,
        m_mtp: usize,
        mtp_pos_start: usize,
        mtp_rope_pos: usize,
        mtp_mrope: MropeSpec,
    ) MetalError!void {
        if (m_mtp == 0) return;
        const cfg = &self.weights.config;
        const d = cfg.hidden_size;
        const hc = cfg.hc_count;

        switch (mtp.body) {
            .hint8 => |*h8| {
                try self.encodeHint8Linear(enc, &h8.fc_embedding, BufferSlice.whole(&self.mtp_norm_emb.?), BufferSlice.whole(&self.mtp_fc_emb.?), m_mtp);
                enc.memoryBarrier();
                if (!self.useW8A8Nax(m_mtp * hc) and m_mtp * hc <= Int8KernelLib.hint8_small_m_max) {
                    try self.encodeHint8LinearSmallM(enc, &h8.fc_hidden, BufferSlice.whole(&self.hc_normed), BufferSlice.whole(&self.mtp_fc_hid.?), m_mtp * hc);
                } else {
                    try self.encodeHint8Linear(enc, &h8.fc_hidden, BufferSlice.whole(&self.hc_normed), BufferSlice.whole(&self.mtp_fc_hid.?), m_mtp * hc);
                }
                enc.memoryBarrier();
            },
            .q4_g64 => |*q4| {
                try self.encodeQ4G64Linear(enc, &q4.fc_embedding, BufferSlice.whole(&self.mtp_norm_emb.?), BufferSlice.whole(&self.mtp_fc_emb.?), m_mtp);
                enc.memoryBarrier();
                try self.encodeQ4G64Linear(enc, &q4.fc_hidden, BufferSlice.whole(&self.hc_normed), BufferSlice.whole(&self.mtp_fc_hid.?), m_mtp * hc);
                enc.memoryBarrier();
            },
        }

        try self.qwen4_kernels.encodeMtpCombine(
            enc,
            BufferSlice.whole(&self.mtp_fc_hid.?),
            BufferSlice.whole(&self.mtp_fc_emb.?),
            BufferSlice.whole(&self.hyper_buf),
            m_mtp,
            d,
            hc,
        );
        enc.memoryBarrier();

        switch (mtp.body) {
            .hint8 => |*h8| try self.encodeHcForward(enc, &h8.layer.attn_hc, m_mtp, false),
            .q4_g64 => |*q4| try self.encodeHcQ4Forward(enc, &q4.attn_hc, m_mtp),
        }

        try self.encodeMtpQkvKvOnly(enc, mtp, m_mtp);
        enc.memoryBarrier();

        const k_norm_sl = switch (mtp.body) {
            .q4_g64 => |*q4| BufferSlice.whole(&q4.k_norm),
            .hint8 => |*h8| BufferSlice.whole(&h8.layer.attn.full_attention.k_norm),
        };
        const idx_qn_sl = switch (mtp.body) {
            .q4_g64 => |*q4| BufferSlice.whole(&q4.indexer_q_norm),
            .hint8 => |*h8| BufferSlice.whole(&h8.layer.attn.full_attention.indexer_q_norm),
        };
        const idx_kn_sl = switch (mtp.body) {
            .q4_g64 => |*q4| BufferSlice.whole(&q4.indexer_k_norm),
            .hint8 => |*h8| BufferSlice.whole(&h8.layer.attn.full_attention.indexer_k_norm),
        };

        const can_fuse_prep_k_i8 = (qsa_st.kv_precision == .i8 and cfg.head_dim == 256 and cfg.rotaryDim() == 64);
        const r_comp = cfg.indexer_compress_ratio;
        const tail_len = mtp_pos_start % r_comp;
        const total_raw_rows = tail_len + m_mtp;
        const first_blk = mtp_pos_start / r_comp;
        const num_new_blks = total_raw_rows / r_comp;
        const new_tail_len = total_raw_rows % r_comp;

        if (can_fuse_prep_k_i8) {
            try self.qwen4_kernels.encodeQsaPrepKKvWriteI8G64(
                enc,
                BufferSlice.whole(&self.k_buf),
                BufferSlice.whole(&self.v_buf),
                k_norm_sl,
                BufferSlice.whole(&qsa_st.k_cache),
                BufferSlice.whole(&qsa_st.v_cache),
                BufferSlice.whole(&qsa_st.k_scales.?),
                BufferSlice.whole(&qsa_st.v_scales.?),
                m_mtp,
                cfg.num_key_value_heads,
                cfg.head_dim,
                cfg.rotaryDim(),
                mtp_pos_start,
                mtp_rope_pos,
                qsa_st.padded_seq,
                cfg.rope_theta,
                cfg.rms_norm_eps,
                mtp_mrope,
            );
        } else {
            try self.qwen4_kernels.encodeQsaPrepK(
                enc,
                BufferSlice.whole(&self.k_buf),
                k_norm_sl,
                m_mtp,
                cfg.num_key_value_heads,
                cfg.head_dim,
                cfg.rotaryDim(),
                mtp_rope_pos,
                cfg.rope_theta,
                cfg.rms_norm_eps,
                mtp_mrope,
            );
        }
        if (num_new_blks > 0) {
            if (tail_len > 0) {
                try self.qwen4_kernels.encodeCopyF16Rows(
                    enc,
                    BufferSlice.whole(qsa_st.curTail()),
                    BufferSlice.whole(&self.idx_raw_k_scratch),
                    0,
                    0,
                    tail_len,
                    cfg.indexer_head_dim,
                );
            }
            try self.qwen4_kernels.encodeQsaIndexerPrep(
                enc,
                BufferSlice.whole(&self.idx_qk_buf),
                idx_qn_sl,
                BufferSlice.whole(&self.idx_q_buf),
                BufferSlice.whole(&self.idx_raw_k_scratch),
                m_mtp,
                0,
                cfg.indexer_head_dim,
                cfg.rotaryDim(),
                tail_len,
                mtp_rope_pos,
                cfg.rope_theta,
                cfg.rms_norm_eps,
                mtp_mrope,
            );
        } else {
            try self.qwen4_kernels.encodeQsaIndexerPrep(
                enc,
                BufferSlice.whole(&self.idx_qk_buf),
                idx_qn_sl,
                BufferSlice.whole(&self.idx_q_buf),
                BufferSlice.whole(qsa_st.curTail()),
                m_mtp,
                0,
                cfg.indexer_head_dim,
                cfg.rotaryDim(),
                tail_len,
                mtp_rope_pos,
                cfg.rope_theta,
                cfg.rms_norm_eps,
                mtp_mrope,
            );
        }

        if (!can_fuse_prep_k_i8 or num_new_blks > 0) {
            enc.memoryBarrier();
            if (!can_fuse_prep_k_i8) {
                if (qsa_st.kv_precision == .i8) {
                    try self.qwen4_kernels.encodeQsaKvWriteI8G64(
                        enc,
                        BufferSlice.whole(&self.k_buf),
                        BufferSlice.whole(&self.v_buf),
                        BufferSlice.whole(&qsa_st.k_cache),
                        BufferSlice.whole(&qsa_st.v_cache),
                        BufferSlice.whole(&qsa_st.k_scales.?),
                        BufferSlice.whole(&qsa_st.v_scales.?),
                        m_mtp,
                        cfg.num_key_value_heads,
                        cfg.head_dim,
                        mtp_pos_start,
                        qsa_st.padded_seq,
                    );
                } else {
                    try self.qwen38_kernels.encodeKvWriteF32(
                        enc,
                        BufferSlice.whole(&self.k_buf),
                        BufferSlice.whole(&self.v_buf),
                        BufferSlice.whole(&qsa_st.k_cache),
                        BufferSlice.whole(&qsa_st.v_cache),
                        m_mtp,
                        cfg.num_key_value_heads,
                        cfg.head_dim,
                        mtp_pos_start,
                        qsa_st.padded_seq,
                    );
                }
            }
            if (num_new_blks > 0) {
                try self.qwen4_kernels.encodeQsaUpdateBlockKeys(
                    enc,
                    BufferSlice.whole(&self.idx_raw_k_scratch),
                    idx_kn_sl,
                    BufferSlice.whole(&qsa_st.idx_block_k),
                    cfg.indexer_head_dim,
                    cfg.rotaryDim(),
                    r_comp,
                    first_blk,
                    num_new_blks,
                    cfg.rope_theta,
                    cfg.rms_norm_eps,
                );
                if (new_tail_len > 0) {
                    try self.qwen4_kernels.encodeCopyF16Rows(
                        enc,
                        BufferSlice.whole(&self.idx_raw_k_scratch),
                        BufferSlice.whole(qsa_st.curTail()),
                        num_new_blks * r_comp,
                        0,
                        new_tail_len,
                        cfg.indexer_head_dim,
                    );
                }
            }
        }
    }

    fn encodeMtpPrefixAndKvOnly(
        self: *Qwen4MetalSession,
        enc: *ComputeEncoder,
        mtp: *const MetalMtpWeights,
        qsa_st: *QsaLayerState,
        tok_slice: BufferSlice,
        hid_in: BufferSlice,
        m_mtp: usize,
        mtp_pos_start: usize,
        mtp_rope_pos: usize,
        mtp_mrope: MropeSpec,
    ) MetalError!void {
        if (m_mtp == 0) return;
        const cfg = &self.weights.config;
        const d = cfg.hidden_size;
        const hc = cfg.hc_count;
        try self.qwen4_kernels.encodeEmbedTile(
            enc,
            tok_slice,
            self.weights.embed_tokens.weightsSlice(),
            self.weights.embed_tokens.scalesSlice(),
            self.weights.embed_tokens.biasesSlice(),
            BufferSlice.whole(&self.mtp_emb_buf.?),
            m_mtp,
            d,
            1,
        );
        enc.memoryBarrier();
        try self.qwen4_kernels.encodeGroupRmsNormBf16(
            enc,
            BufferSlice.whole(&self.mtp_emb_buf.?),
            BufferSlice.whole(&mtp.pre_fc_norm_embedding),
            BufferSlice.whole(&self.mtp_norm_emb.?),
            m_mtp,
            1,
            d,
            cfg.rms_norm_eps,
        );
        try self.qwen4_kernels.encodeGroupRmsNormBf16(
            enc,
            hid_in,
            BufferSlice.whole(&mtp.pre_fc_norm_hidden),
            BufferSlice.whole(&self.hc_normed),
            m_mtp,
            hc,
            d,
            cfg.rms_norm_eps,
        );
        enc.memoryBarrier();
        try self.encodeMtpProjAndKvOnly(enc, mtp, qsa_st, m_mtp, mtp_pos_start, mtp_rope_pos, mtp_mrope);
    }

    /// Packed multi-slot KV-only MTP sync: writes K/V/`idx_block_k`/`curTail` for `slot_ids` in ONE
    /// shared `fc + attn_hc + [k; v; idx_k]` pass (skipping `q_proj`, QSA SDPA, `o_proj`, and MoE!).
    fn encodeMtpBatchKvOnlySync(
        self: *Qwen4MetalSession,
        enc: *ComputeEncoder,
        tok_slice: BufferSlice,
        hid_in: BufferSlice,
        slot_ids: []const usize,
        slot_pos: []const usize,
        row_off: []const usize,
        lens: []const usize,
        total_m: usize,
    ) MetalError!void {
        if (total_m == 0 or slot_ids.len == 0) return;
        const mtp = &self.weights.mtp.?;
        const cfg = &self.weights.config;
        const d = cfg.hidden_size;
        const hc = cfg.hc_count;

        try self.qwen4_kernels.encodeEmbedTile(
            enc,
            tok_slice,
            self.weights.embed_tokens.weightsSlice(),
            self.weights.embed_tokens.scalesSlice(),
            self.weights.embed_tokens.biasesSlice(),
            BufferSlice.whole(&self.mtp_emb_buf.?),
            total_m,
            d,
            1,
        );
        enc.memoryBarrier();
        try self.qwen4_kernels.encodeGroupRmsNormBf16(
            enc,
            BufferSlice.whole(&self.mtp_emb_buf.?),
            BufferSlice.whole(&mtp.pre_fc_norm_embedding),
            BufferSlice.whole(&self.mtp_norm_emb.?),
            total_m,
            1,
            d,
            cfg.rms_norm_eps,
        );
        try self.qwen4_kernels.encodeGroupRmsNormBf16(
            enc,
            hid_in,
            BufferSlice.whole(&mtp.pre_fc_norm_hidden),
            BufferSlice.whole(&self.hc_normed),
            total_m,
            hc,
            d,
            cfg.rms_norm_eps,
        );
        enc.memoryBarrier();

        switch (mtp.body) {
            .hint8 => |*h8| {
                try self.encodeHint8Linear(enc, &h8.fc_embedding, BufferSlice.whole(&self.mtp_norm_emb.?), BufferSlice.whole(&self.mtp_fc_emb.?), total_m);
                enc.memoryBarrier();
                if (!self.useW8A8Nax(total_m * hc) and total_m * hc <= Int8KernelLib.hint8_small_m_max) {
                    try self.encodeHint8LinearSmallM(enc, &h8.fc_hidden, BufferSlice.whole(&self.hc_normed), BufferSlice.whole(&self.mtp_fc_hid.?), total_m * hc);
                } else {
                    try self.encodeHint8Linear(enc, &h8.fc_hidden, BufferSlice.whole(&self.hc_normed), BufferSlice.whole(&self.mtp_fc_hid.?), total_m * hc);
                }
                enc.memoryBarrier();
            },
            .q4_g64 => |*q4| {
                try self.encodeQ4G64Linear(enc, &q4.fc_embedding, BufferSlice.whole(&self.mtp_norm_emb.?), BufferSlice.whole(&self.mtp_fc_emb.?), total_m);
                enc.memoryBarrier();
                try self.encodeQ4G64Linear(enc, &q4.fc_hidden, BufferSlice.whole(&self.hc_normed), BufferSlice.whole(&self.mtp_fc_hid.?), total_m * hc);
                enc.memoryBarrier();
            },
        }
        try self.qwen4_kernels.encodeMtpCombine(
            enc,
            BufferSlice.whole(&self.mtp_fc_hid.?),
            BufferSlice.whole(&self.mtp_fc_emb.?),
            BufferSlice.whole(&self.hyper_buf),
            total_m,
            d,
            hc,
        );
        enc.memoryBarrier();

        switch (mtp.body) {
            .hint8 => |*h8| try self.encodeHcForward(enc, &h8.layer.attn_hc, total_m, false),
            .q4_g64 => |*q4| try self.encodeHcQ4Forward(enc, &q4.attn_hc, total_m),
        }
        try self.encodeMtpQkvKvOnly(enc, mtp, total_m);
        enc.memoryBarrier();

        const k_norm_sl = switch (mtp.body) {
            .q4_g64 => |*q4| BufferSlice.whole(&q4.k_norm),
            .hint8 => |*h8| BufferSlice.whole(&h8.layer.attn.full_attention.k_norm),
        };
        const idx_qn_sl = switch (mtp.body) {
            .q4_g64 => |*q4| BufferSlice.whole(&q4.indexer_q_norm),
            .hint8 => |*h8| BufferSlice.whole(&h8.layer.attn.full_attention.indexer_q_norm),
        };
        const idx_kn_sl = switch (mtp.body) {
            .q4_g64 => |*q4| BufferSlice.whole(&q4.indexer_k_norm),
            .hint8 => |*h8| BufferSlice.whole(&h8.layer.attn.full_attention.indexer_k_norm),
        };

        const kv_row_bytes: u64 = @as(u64, cfg.kvDim()) * @sizeOf(f32);
        const idx_k_row_bytes: u64 = @as(u64, cfg.indexer_head_dim) * @sizeOf(f32);
        const raw_k_row_bytes: u64 = @as(u64, cfg.indexer_head_dim) * @sizeOf(f16);
        const can_fuse_shape = (cfg.head_dim == 256 and cfg.rotaryDim() == 64);
        const r_comp = cfg.indexer_compress_ratio;

        var slot_scratch_off: [MAX_BATCH_SLOTS]usize = @splat(0);
        var scratch_cursor: usize = 0;
        var any_unfused_kv = false;
        var any_new_blks = false;

        for (slot_ids, 0..) |si, bi| {
            const qs = &self.batch_slots[si].?.mtp_qsa_state.?;
            const ro64: u64 = @intCast(row_off[bi]);
            const len_b = lens[bi];
            const p_off = slot_pos[bi];
            if (can_fuse_shape and qs.kv_precision == .i8) {
                try self.qwen4_kernels.encodeQsaPrepKKvWriteI8G64(
                    enc,
                    BufferSlice.at(&self.k_buf, ro64 * kv_row_bytes),
                    BufferSlice.at(&self.v_buf, ro64 * kv_row_bytes),
                    k_norm_sl,
                    BufferSlice.whole(&qs.k_cache),
                    BufferSlice.whole(&qs.v_cache),
                    BufferSlice.whole(&qs.k_scales.?),
                    BufferSlice.whole(&qs.v_scales.?),
                    len_b,
                    cfg.num_key_value_heads,
                    cfg.head_dim,
                    cfg.rotaryDim(),
                    p_off,
                    p_off,
                    qs.padded_seq,
                    cfg.rope_theta,
                    cfg.rms_norm_eps,
                    .{},
                );
            } else {
                any_unfused_kv = true;
                try self.qwen4_kernels.encodeQsaPrepK(
                    enc,
                    BufferSlice.at(&self.k_buf, ro64 * kv_row_bytes),
                    k_norm_sl,
                    len_b,
                    cfg.num_key_value_heads,
                    cfg.head_dim,
                    cfg.rotaryDim(),
                    p_off,
                    cfg.rope_theta,
                    cfg.rms_norm_eps,
                    .{},
                );
            }
            const tail_len = p_off % r_comp;
            const total_raw_rows = tail_len + len_b;
            const num_new_blks_b = total_raw_rows / r_comp;
            if (num_new_blks_b > 0) {
                any_new_blks = true;
                slot_scratch_off[bi] = scratch_cursor;
                if (tail_len > 0) {
                    try self.qwen4_kernels.encodeCopyF16Rows(
                        enc,
                        BufferSlice.whole(qs.curTail()),
                        BufferSlice.whole(&self.idx_raw_k_scratch),
                        0,
                        scratch_cursor,
                        tail_len,
                        cfg.indexer_head_dim,
                    );
                }
                try self.qwen4_kernels.encodeQsaIndexerPrep(
                    enc,
                    BufferSlice.at(&self.idx_qk_buf, ro64 * idx_k_row_bytes),
                    idx_qn_sl,
                    BufferSlice.whole(&self.idx_q_buf),
                    BufferSlice.at(&self.idx_raw_k_scratch, @as(u64, scratch_cursor) * raw_k_row_bytes),
                    len_b,
                    0,
                    cfg.indexer_head_dim,
                    cfg.rotaryDim(),
                    tail_len,
                    p_off,
                    cfg.rope_theta,
                    cfg.rms_norm_eps,
                    .{},
                );
                scratch_cursor += total_raw_rows;
            } else {
                try self.qwen4_kernels.encodeQsaIndexerPrep(
                    enc,
                    BufferSlice.at(&self.idx_qk_buf, ro64 * idx_k_row_bytes),
                    idx_qn_sl,
                    BufferSlice.whole(&self.idx_q_buf),
                    BufferSlice.whole(qs.curTail()),
                    len_b,
                    0,
                    cfg.indexer_head_dim,
                    cfg.rotaryDim(),
                    tail_len,
                    p_off,
                    cfg.rope_theta,
                    cfg.rms_norm_eps,
                    .{},
                );
            }
        }

        if (any_unfused_kv or any_new_blks) {
            enc.memoryBarrier();
            for (slot_ids, 0..) |si, bi| {
                const qs = &self.batch_slots[si].?.mtp_qsa_state.?;
                const ro64: u64 = @intCast(row_off[bi]);
                const len_b = lens[bi];
                const p_off = slot_pos[bi];
                if (!(can_fuse_shape and qs.kv_precision == .i8)) {
                    if (qs.kv_precision == .i8) {
                        try self.qwen4_kernels.encodeQsaKvWriteI8G64(
                            enc,
                            BufferSlice.at(&self.k_buf, ro64 * kv_row_bytes),
                            BufferSlice.at(&self.v_buf, ro64 * kv_row_bytes),
                            BufferSlice.whole(&qs.k_cache),
                            BufferSlice.whole(&qs.v_cache),
                            BufferSlice.whole(&qs.k_scales.?),
                            BufferSlice.whole(&qs.v_scales.?),
                            len_b,
                            cfg.num_key_value_heads,
                            cfg.head_dim,
                            p_off,
                            qs.padded_seq,
                        );
                    } else {
                        try self.qwen38_kernels.encodeKvWriteF32(
                            enc,
                            BufferSlice.at(&self.k_buf, ro64 * kv_row_bytes),
                            BufferSlice.at(&self.v_buf, ro64 * kv_row_bytes),
                            BufferSlice.whole(&qs.k_cache),
                            BufferSlice.whole(&qs.v_cache),
                            len_b,
                            cfg.num_key_value_heads,
                            cfg.head_dim,
                            p_off,
                            qs.padded_seq,
                        );
                    }
                }
                const tail_len = p_off % r_comp;
                const total_raw_rows = tail_len + len_b;
                const first_blk = p_off / r_comp;
                const num_new_blks = total_raw_rows / r_comp;
                const new_tail_len = total_raw_rows % r_comp;
                if (num_new_blks > 0) {
                    const sc_off = slot_scratch_off[bi];
                    try self.qwen4_kernels.encodeQsaUpdateBlockKeys(
                        enc,
                        BufferSlice.at(&self.idx_raw_k_scratch, @as(u64, sc_off) * raw_k_row_bytes),
                        idx_kn_sl,
                        BufferSlice.whole(&qs.idx_block_k),
                        cfg.indexer_head_dim,
                        cfg.rotaryDim(),
                        r_comp,
                        first_blk,
                        num_new_blks,
                        cfg.rope_theta,
                        cfg.rms_norm_eps,
                    );
                    if (new_tail_len > 0) {
                        try self.qwen4_kernels.encodeCopyF16Rows(
                            enc,
                            BufferSlice.whole(&self.idx_raw_k_scratch),
                            BufferSlice.whole(qs.curTail()),
                            sc_off + num_new_blks * r_comp,
                            0,
                            new_tail_len,
                            cfg.indexer_head_dim,
                        );
                    }
                }
            }
        }
    }

    /// Runs ONE full batched MTP layer across `B = slot_ids.len` active slots (`1` row per slot),
    /// reading ALL MTP dense/HC/MoE weights ONCE across all `B` slots while running per-slot QSA SDPA!
    fn encodeMtpLayerBatchSlots(
        self: *Qwen4MetalSession,
        enc: *ComputeEncoder,
        tok_slice: BufferSlice,
        hid_in: BufferSlice,
        slot_ids: []const usize,
        slot_pos: []const usize,
    ) MetalError!void {
        const b_len = slot_ids.len;
        const mtp = &self.weights.mtp.?;
        const cfg = &self.weights.config;
        const d = cfg.hidden_size;
        const hc = cfg.hc_count;

        const use_fused_prefix: bool = (b_len <= 16) and ((d % HINT8_BLOCK_SIZE) == 0) and switch (mtp.body) {
            .hint8 => !self.useW8A8Nax(b_len * hc) and (b_len * hc <= Int8KernelLib.hint8_small_m_max),
            .q4_g64 => |*q4| (q4.fc_hidden.seed == HINT8_SEED) and (q4.fc_embedding.seed == HINT8_SEED),
        };
        if (use_fused_prefix) {
            try self.qwen4_kernels.encodeEmbedTile(
                enc,
                tok_slice,
                self.weights.embed_tokens.weightsSlice(),
                self.weights.embed_tokens.scalesSlice(),
                self.weights.embed_tokens.biasesSlice(),
                BufferSlice.whole(&self.mtp_emb_buf.?),
                b_len,
                d,
                1,
            );
            try self.qwen4_kernels.encodeGroupRmsNormRotateH8Bf16Ex(
                enc,
                hid_in,
                BufferSlice.whole(&mtp.pre_fc_norm_hidden),
                BufferSlice.whole(&self.hc_normed),
                BufferSlice.whole(&self.x_rot_buf),
                b_len,
                hc,
                d,
                cfg.rms_norm_eps,
                true,
            );
            enc.memoryBarrier();

            try self.qwen4_kernels.encodeGroupRmsNormRotateH8Bf16Ex(
                enc,
                BufferSlice.whole(&self.mtp_emb_buf.?),
                BufferSlice.whole(&mtp.pre_fc_norm_embedding),
                BufferSlice.whole(&self.mtp_fc_emb.?),
                BufferSlice.whole(&self.mtp_norm_emb.?),
                b_len,
                1,
                d,
                cfg.rms_norm_eps,
                false,
            );
            switch (mtp.body) {
                .hint8 => |*h8| {
                    try self.int8_kernels.encodeGemvHint8PcPreRotated(
                        enc,
                        BufferSlice.whole(&self.x_rot_buf),
                        h8.fc_hidden.weightsSlice(),
                        h8.fc_hidden.scalesSlice(),
                        null,
                        BufferSlice.whole(&self.mtp_fc_hid.?),
                        b_len * hc,
                        h8.fc_hidden.rows_per_expert,
                        h8.fc_hidden.cols,
                    );
                    enc.memoryBarrier();
                    try self.int8_kernels.encodeGemvHint8PcPreRotated(
                        enc,
                        BufferSlice.whole(&self.mtp_norm_emb.?),
                        h8.fc_embedding.weightsSlice(),
                        h8.fc_embedding.scalesSlice(),
                        null,
                        BufferSlice.whole(&self.mtp_fc_emb.?),
                        b_len,
                        h8.fc_embedding.rows_per_expert,
                        h8.fc_embedding.cols,
                    );
                    enc.memoryBarrier();
                },
                .q4_g64 => |*q4| {
                    try self.qwen4_kernels.encodeGemvQ4G64F32(
                        enc,
                        BufferSlice.whole(&self.x_rot_buf),
                        q4.fc_hidden.weightsSlice(),
                        q4.fc_hidden.sbSlice(),
                        BufferSlice.whole(&self.mtp_fc_hid.?),
                        b_len * hc,
                        q4.fc_hidden.rows_per_expert,
                        q4.fc_hidden.cols,
                    );
                    enc.memoryBarrier();
                    try self.qwen4_kernels.encodeGemvQ4G64F32(
                        enc,
                        BufferSlice.whole(&self.mtp_norm_emb.?),
                        q4.fc_embedding.weightsSlice(),
                        q4.fc_embedding.sbSlice(),
                        BufferSlice.whole(&self.mtp_fc_emb.?),
                        b_len,
                        q4.fc_embedding.rows_per_expert,
                        q4.fc_embedding.cols,
                    );
                    enc.memoryBarrier();
                },
            }
        } else {
            try self.qwen4_kernels.encodeEmbedTile(
                enc,
                tok_slice,
                self.weights.embed_tokens.weightsSlice(),
                self.weights.embed_tokens.scalesSlice(),
                self.weights.embed_tokens.biasesSlice(),
                BufferSlice.whole(&self.mtp_emb_buf.?),
                b_len,
                d,
                1,
            );
            enc.memoryBarrier();
            try self.qwen4_kernels.encodeGroupRmsNormBf16(
                enc,
                BufferSlice.whole(&self.mtp_emb_buf.?),
                BufferSlice.whole(&mtp.pre_fc_norm_embedding),
                BufferSlice.whole(&self.mtp_norm_emb.?),
                b_len,
                1,
                d,
                cfg.rms_norm_eps,
            );
            try self.qwen4_kernels.encodeGroupRmsNormBf16(
                enc,
                hid_in,
                BufferSlice.whole(&mtp.pre_fc_norm_hidden),
                BufferSlice.whole(&self.hc_normed),
                b_len,
                hc,
                d,
                cfg.rms_norm_eps,
            );
            enc.memoryBarrier();
            switch (mtp.body) {
                .hint8 => |*h8| {
                    try self.encodeHint8Linear(enc, &h8.fc_embedding, BufferSlice.whole(&self.mtp_norm_emb.?), BufferSlice.whole(&self.mtp_fc_emb.?), b_len);
                    enc.memoryBarrier();
                    try self.encodeHint8Linear(enc, &h8.fc_hidden, BufferSlice.whole(&self.hc_normed), BufferSlice.whole(&self.mtp_fc_hid.?), b_len * hc);
                    enc.memoryBarrier();
                },
                .q4_g64 => |*q4| {
                    try self.encodeQ4G64Linear(enc, &q4.fc_embedding, BufferSlice.whole(&self.mtp_norm_emb.?), BufferSlice.whole(&self.mtp_fc_emb.?), b_len);
                    enc.memoryBarrier();
                    try self.encodeQ4G64Linear(enc, &q4.fc_hidden, BufferSlice.whole(&self.hc_normed), BufferSlice.whole(&self.mtp_fc_hid.?), b_len * hc);
                    enc.memoryBarrier();
                },
            }
        }

        try self.qwen4_kernels.encodeMtpCombine(
            enc,
            BufferSlice.whole(&self.mtp_fc_hid.?),
            BufferSlice.whole(&self.mtp_fc_emb.?),
            BufferSlice.whole(&self.hyper_buf),
            b_len,
            d,
            hc,
        );
        enc.memoryBarrier();

        // 1. Attention HC + QKV/Idx projection across all B rows
        switch (mtp.body) {
            .q4_g64 => |*q4| {
                try self.encodeHcQ4Forward(enc, &q4.attn_hc, b_len);
                try self.encodeQ4G64Stacked4(
                    enc,
                    &q4.qkv_idx_bank,
                    BufferSlice.whole(&self.mixed_buf),
                    BufferSlice.whole(&self.q_gate_buf),
                    BufferSlice.whole(&self.k_buf),
                    BufferSlice.whole(&self.v_buf),
                    BufferSlice.whole(&self.idx_qk_buf),
                    b_len,
                );
            },
            .hint8 => |*h8| {
                try self.encodeHcForward(enc, &h8.layer.attn_hc, b_len, false);
                try self.encodeHint8Prepare(enc, BufferSlice.whole(&self.mixed_buf), b_len, d);
                enc.memoryBarrier();
                try self.encodeHint8StackedPrepared(
                    enc,
                    &h8.layer.attn.full_attention.qkv_idx_bank,
                    BufferSlice.whole(&self.q_gate_buf),
                    BufferSlice.whole(&self.k_buf),
                    BufferSlice.whole(&self.v_buf),
                    BufferSlice.whole(&self.idx_qk_buf),
                    b_len,
                );
            },
        }
        enc.memoryBarrier();

        // 2. Concurrent per-slot QSA Prep, KV write, sparse block select, and Split-K SDPA
        const q_norm_sl = switch (mtp.body) {
            .q4_g64 => |*q4| BufferSlice.whole(&q4.q_norm),
            .hint8 => |*h8| BufferSlice.whole(&h8.layer.attn.full_attention.q_norm),
        };
        const k_norm_sl = switch (mtp.body) {
            .q4_g64 => |*q4| BufferSlice.whole(&q4.k_norm),
            .hint8 => |*h8| BufferSlice.whole(&h8.layer.attn.full_attention.k_norm),
        };
        const idx_qn_sl = switch (mtp.body) {
            .q4_g64 => |*q4| BufferSlice.whole(&q4.indexer_q_norm),
            .hint8 => |*h8| BufferSlice.whole(&h8.layer.attn.full_attention.indexer_q_norm),
        };
        const idx_kn_sl = switch (mtp.body) {
            .q4_g64 => |*q4| BufferSlice.whole(&q4.indexer_k_norm),
            .hint8 => |*h8| BufferSlice.whole(&h8.layer.attn.full_attention.indexer_k_norm),
        };

        const qg_row_bytes: u64 = @as(u64, cfg.qProjOutDim()) * @sizeOf(f32);
        const q_row_bytes: u64 = @as(u64, cfg.qDim()) * @sizeOf(f32);
        const kv_row_bytes: u64 = @as(u64, cfg.kvDim()) * @sizeOf(f32);
        const idx_qk_row_bytes: u64 = @as(u64, cfg.indexerProjOutDim()) * @sizeOf(f32);
        const idx_q_row_bytes: u64 = @as(u64, cfg.indexer_n_heads * cfg.indexer_head_dim) * @sizeOf(f32);
        const raw_k_row_bytes: u64 = @as(u64, cfg.indexer_head_dim) * @sizeOf(f16);
        const can_fuse_shape = (cfg.head_dim == 256 and cfg.rotaryDim() == 64);
        const r_comp = cfg.indexer_compress_ratio;
        const max_sel = cfg.indexerBlockTopK() + 1;

        var slot_scratch_off: [MAX_BATCH_SLOTS]usize = @splat(0);
        var scratch_cursor: usize = 0;
        var any_unfused_kv = false;
        var any_new_blks = false;
        var any_sparse = false;
        var any_sparse_blocks = false;

        for (slot_ids, 0..) |si, bi| {
            const qs = &self.batch_slots[si].?.mtp_qsa_state.?;
            const bi64: u64 = @intCast(bi);
            const p_off = slot_pos[bi];
            const kv_len_b = p_off + 1;

            try self.qwen4_kernels.encodeQsaPrepQ(
                enc,
                BufferSlice.at(&self.q_gate_buf, bi64 * qg_row_bytes),
                q_norm_sl,
                BufferSlice.at(&self.q_buf, bi64 * q_row_bytes),
                BufferSlice.at(&self.gate_buf, bi64 * q_row_bytes),
                1,
                cfg.num_attention_heads,
                cfg.head_dim,
                cfg.rotaryDim(),
                p_off,
                cfg.rope_theta,
                cfg.rms_norm_eps,
                .{},
            );
            if (can_fuse_shape and qs.kv_precision == .i8) {
                try self.qwen4_kernels.encodeQsaPrepKKvWriteI8G64(
                    enc,
                    BufferSlice.at(&self.k_buf, bi64 * kv_row_bytes),
                    BufferSlice.at(&self.v_buf, bi64 * kv_row_bytes),
                    k_norm_sl,
                    BufferSlice.whole(&qs.k_cache),
                    BufferSlice.whole(&qs.v_cache),
                    BufferSlice.whole(&qs.k_scales.?),
                    BufferSlice.whole(&qs.v_scales.?),
                    1,
                    cfg.num_key_value_heads,
                    cfg.head_dim,
                    cfg.rotaryDim(),
                    p_off,
                    p_off,
                    qs.padded_seq,
                    cfg.rope_theta,
                    cfg.rms_norm_eps,
                    .{},
                );
            } else {
                any_unfused_kv = true;
                try self.qwen4_kernels.encodeQsaPrepK(
                    enc,
                    BufferSlice.at(&self.k_buf, bi64 * kv_row_bytes),
                    k_norm_sl,
                    1,
                    cfg.num_key_value_heads,
                    cfg.head_dim,
                    cfg.rotaryDim(),
                    p_off,
                    cfg.rope_theta,
                    cfg.rms_norm_eps,
                    .{},
                );
            }
            const tail_len = p_off % r_comp;
            const total_raw_rows = tail_len + 1;
            const num_new_blks_b = total_raw_rows / r_comp;
            if (num_new_blks_b > 0) {
                any_new_blks = true;
                slot_scratch_off[bi] = scratch_cursor;
                if (tail_len > 0) {
                    try self.qwen4_kernels.encodeCopyF16Rows(
                        enc,
                        BufferSlice.whole(qs.curTail()),
                        BufferSlice.whole(&self.idx_raw_k_scratch),
                        0,
                        scratch_cursor,
                        tail_len,
                        cfg.indexer_head_dim,
                    );
                }
                try self.qwen4_kernels.encodeQsaIndexerPrep(
                    enc,
                    BufferSlice.at(&self.idx_qk_buf, bi64 * idx_qk_row_bytes),
                    idx_qn_sl,
                    BufferSlice.at(&self.idx_q_buf, bi64 * idx_q_row_bytes),
                    BufferSlice.at(&self.idx_raw_k_scratch, @as(u64, scratch_cursor) * raw_k_row_bytes),
                    1,
                    cfg.indexer_n_heads,
                    cfg.indexer_head_dim,
                    cfg.rotaryDim(),
                    tail_len,
                    p_off,
                    cfg.rope_theta,
                    cfg.rms_norm_eps,
                    .{},
                );
                scratch_cursor += total_raw_rows;
            } else {
                try self.qwen4_kernels.encodeQsaIndexerPrep(
                    enc,
                    BufferSlice.at(&self.idx_qk_buf, bi64 * idx_qk_row_bytes),
                    idx_qn_sl,
                    BufferSlice.at(&self.idx_q_buf, bi64 * idx_q_row_bytes),
                    BufferSlice.whole(qs.curTail()),
                    1,
                    cfg.indexer_n_heads,
                    cfg.indexer_head_dim,
                    cfg.rotaryDim(),
                    tail_len,
                    p_off,
                    cfg.rope_theta,
                    cfg.rms_norm_eps,
                    .{},
                );
            }
            if (kv_len_b > cfg.indexer_budget) {
                any_sparse = true;
                if (kv_len_b / r_comp > 0) any_sparse_blocks = true;
            }
        }
        enc.memoryBarrier();

        if (any_unfused_kv or any_new_blks) {
            for (slot_ids, 0..) |si, bi| {
                const qs = &self.batch_slots[si].?.mtp_qsa_state.?;
                const bi64: u64 = @intCast(bi);
                const p_off = slot_pos[bi];
                if (!(can_fuse_shape and qs.kv_precision == .i8)) {
                    if (qs.kv_precision == .i8) {
                        try self.qwen4_kernels.encodeQsaKvWriteI8G64(
                            enc,
                            BufferSlice.at(&self.k_buf, bi64 * kv_row_bytes),
                            BufferSlice.at(&self.v_buf, bi64 * kv_row_bytes),
                            BufferSlice.whole(&qs.k_cache),
                            BufferSlice.whole(&qs.v_cache),
                            BufferSlice.whole(&qs.k_scales.?),
                            BufferSlice.whole(&qs.v_scales.?),
                            1,
                            cfg.num_key_value_heads,
                            cfg.head_dim,
                            p_off,
                            qs.padded_seq,
                        );
                    } else {
                        try self.qwen38_kernels.encodeKvWriteF32(
                            enc,
                            BufferSlice.at(&self.k_buf, bi64 * kv_row_bytes),
                            BufferSlice.at(&self.v_buf, bi64 * kv_row_bytes),
                            BufferSlice.whole(&qs.k_cache),
                            BufferSlice.whole(&qs.v_cache),
                            1,
                            cfg.num_key_value_heads,
                            cfg.head_dim,
                            p_off,
                            qs.padded_seq,
                        );
                    }
                }
                const tail_len = p_off % r_comp;
                const total_raw_rows = tail_len + 1;
                const first_blk = p_off / r_comp;
                const num_new_blks = total_raw_rows / r_comp;
                if (num_new_blks > 0) {
                    const sc_off = slot_scratch_off[bi];
                    try self.qwen4_kernels.encodeQsaUpdateBlockKeys(
                        enc,
                        BufferSlice.at(&self.idx_raw_k_scratch, @as(u64, sc_off) * raw_k_row_bytes),
                        idx_kn_sl,
                        BufferSlice.whole(&qs.idx_block_k),
                        cfg.indexer_head_dim,
                        cfg.rotaryDim(),
                        r_comp,
                        first_blk,
                        num_new_blks,
                        cfg.rope_theta,
                        cfg.rms_norm_eps,
                    );
                }
            }
            enc.memoryBarrier();
        }

        const scores_row_bytes: u64 = @as(u64, self.idx_scores_max_blocks) * @sizeOf(f32);
        const sel_row_bytes: u64 = @as(u64, max_sel) * @sizeOf(u32);
        if (any_sparse_blocks) {
            for (slot_ids, 0..) |si, bi| {
                const kv_len_b = slot_pos[bi] + 1;
                if (kv_len_b <= cfg.indexer_budget) continue;
                const qs = &self.batch_slots[si].?.mtp_qsa_state.?;
                const bi64: u64 = @intCast(bi);
                try self.qwen4_kernels.encodeQsaScoreBlocksOnly(
                    enc,
                    BufferSlice.at(&self.idx_q_buf, bi64 * idx_q_row_bytes),
                    BufferSlice.whole(&qs.idx_block_k),
                    BufferSlice.at(&self.idx_scores_buf, bi64 * scores_row_bytes),
                    1,
                    cfg.indexer_n_heads,
                    cfg.indexer_head_dim,
                    r_comp,
                    cfg.indexerBlockTopK(),
                    slot_pos[bi],
                    kv_len_b,
                );
            }
            enc.memoryBarrier();
        }
        if (any_sparse) {
            for (slot_ids, 0..) |_, bi| {
                const kv_len_b = slot_pos[bi] + 1;
                if (kv_len_b <= cfg.indexer_budget) continue;
                const bi64: u64 = @intCast(bi);
                try self.qwen4_kernels.encodeQsaSelectTopkOnly(
                    enc,
                    BufferSlice.at(&self.idx_scores_buf, bi64 * scores_row_bytes),
                    BufferSlice.at(&self.idx_sel_buf, bi64 * sel_row_bytes),
                    BufferSlice.at(&self.idx_num_sel_buf, bi64 * @sizeOf(u32)),
                    1,
                    cfg.indexer_n_heads,
                    cfg.indexer_head_dim,
                    r_comp,
                    cfg.indexerBlockTopK(),
                    slot_pos[bi],
                    kv_len_b,
                );
            }
            enc.memoryBarrier();
        }

        const row_pout_bytes: u64 = @as(u64, QSA_DECODE_SPLITS * cfg.num_attention_heads * cfg.head_dim) * @sizeOf(f32);
        const row_pml_bytes: u64 = @as(u64, QSA_DECODE_SPLITS * cfg.num_attention_heads * 2) * @sizeOf(f32);
        var slot_splits: [MAX_BATCH_SLOTS]usize = @splat(1);
        var any_merge = false;

        for (slot_ids, 0..) |si, bi| {
            const qs = &self.batch_slots[si].?.mtp_qsa_state.?;
            const bi64: u64 = @intCast(bi);
            const p_off = slot_pos[bi];
            const kv_len_b = p_off + 1;
            const q_slice = BufferSlice.at(&self.q_buf, bi64 * q_row_bytes);
            const out_slice = BufferSlice.at(&self.attn_out, bi64 * q_row_bytes);
            const pout_slice = BufferSlice.at(&self.sdpa_partial_out, bi64 * row_pout_bytes);
            const pml_slice = BufferSlice.at(&self.sdpa_partial_ml, bi64 * row_pml_bytes);

            if (kv_len_b > cfg.indexer_budget) {
                const splits: usize = QSA_DECODE_SPLITS;
                slot_splits[bi] = splits;
                any_merge = true;
                if (Qwen4KernelLib.canUseQsaSdpaSplitKGqa2I8(cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim, qs.kv_precision == .i8)) {
                    try self.qwen4_kernels.encodeQsaSdpaSplitKGqaI8Stage1(
                        enc,
                        q_slice,
                        BufferSlice.whole(&qs.k_cache),
                        BufferSlice.whole(&qs.v_cache),
                        BufferSlice.whole(&qs.k_scales.?),
                        BufferSlice.whole(&qs.v_scales.?),
                        BufferSlice.at(&self.idx_sel_buf, bi64 * sel_row_bytes),
                        BufferSlice.at(&self.idx_num_sel_buf, bi64 * @sizeOf(u32)),
                        pout_slice,
                        pml_slice,
                        out_slice,
                        1,
                        kv_len_b,
                        cfg.num_attention_heads,
                        cfg.num_key_value_heads,
                        cfg.head_dim,
                        p_off,
                        cfg.indexer_compress_ratio,
                        qs.padded_seq,
                        max_sel,
                        splits,
                    );
                } else {
                    try self.qwen4_kernels.encodeQsaSdpaSplitKStage1(
                        enc,
                        q_slice,
                        BufferSlice.whole(&qs.k_cache),
                        BufferSlice.whole(&qs.v_cache),
                        if (qs.k_scales) |*b| BufferSlice.whole(b) else null,
                        if (qs.v_scales) |*b| BufferSlice.whole(b) else null,
                        BufferSlice.at(&self.idx_sel_buf, bi64 * sel_row_bytes),
                        BufferSlice.at(&self.idx_num_sel_buf, bi64 * @sizeOf(u32)),
                        pout_slice,
                        pml_slice,
                        out_slice,
                        1,
                        kv_len_b,
                        cfg.num_attention_heads,
                        cfg.num_key_value_heads,
                        cfg.head_dim,
                        p_off,
                        cfg.indexer_compress_ratio,
                        qs.padded_seq,
                        max_sel,
                        splits,
                    );
                }
            } else {
                const total_blks = (kv_len_b + 31) / 32;
                const splits: usize = if (total_blks >= 16) QSA_DECODE_SPLITS else if (total_blks >= 4) 4 else 1;
                slot_splits[bi] = splits;
                if (splits > 1) any_merge = true;
                if (splits >= 4 and Qwen4KernelLib.canUseQsaSdpaSplitKGqa2I8(cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim, qs.kv_precision == .i8)) {
                    try self.qwen4_kernels.encodeQsaSdpaDenseSplitKGqaI8Stage1(
                        enc,
                        q_slice,
                        BufferSlice.whole(&qs.k_cache),
                        BufferSlice.whole(&qs.v_cache),
                        BufferSlice.whole(&qs.k_scales.?),
                        BufferSlice.whole(&qs.v_scales.?),
                        pout_slice,
                        pml_slice,
                        out_slice,
                        1,
                        kv_len_b,
                        cfg.num_attention_heads,
                        cfg.num_key_value_heads,
                        cfg.head_dim,
                        p_off,
                        qs.padded_seq,
                        splits,
                    );
                } else if (qs.kv_precision == .i8) {
                    try self.qwen4_kernels.encodeQsaSdpaDenseSplitKI8Stage1(
                        enc,
                        q_slice,
                        BufferSlice.whole(&qs.k_cache),
                        BufferSlice.whole(&qs.v_cache),
                        BufferSlice.whole(&qs.k_scales.?),
                        BufferSlice.whole(&qs.v_scales.?),
                        pout_slice,
                        pml_slice,
                        out_slice,
                        1,
                        kv_len_b,
                        cfg.num_attention_heads,
                        cfg.num_key_value_heads,
                        cfg.head_dim,
                        p_off,
                        qs.padded_seq,
                        splits,
                    );
                } else {
                    slot_splits[bi] = 1;
                    try self.fast_kernels.encodeDenseSdpaDecodeSplitKF32(
                        enc,
                        q_slice,
                        BufferSlice.whole(&qs.k_cache),
                        BufferSlice.whole(&qs.v_cache),
                        pout_slice,
                        pml_slice,
                        out_slice,
                        1,
                        kv_len_b,
                        cfg.num_attention_heads,
                        cfg.num_key_value_heads,
                        cfg.head_dim,
                        p_off,
                        32,
                        qs.padded_seq,
                        splits,
                    );
                }
            }
        }
        if (any_merge) {
            enc.memoryBarrier();
            for (slot_ids, 0..) |_, bi| {
                if (slot_splits[bi] <= 1) continue;
                const bi64: u64 = @intCast(bi);
                try self.qwen4_kernels.encodeQsaSdpaSplitKMerge(
                    enc,
                    BufferSlice.at(&self.sdpa_partial_out, bi64 * row_pout_bytes),
                    BufferSlice.at(&self.sdpa_partial_ml, bi64 * row_pml_bytes),
                    BufferSlice.at(&self.attn_out, bi64 * q_row_bytes),
                    1,
                    cfg.num_attention_heads,
                    cfg.head_dim,
                    slot_splits[bi],
                );
            }
        }
        enc.memoryBarrier();

        // 3. Shared Attn Sigmoid Gate + O Proj + HC Inject across all B rows
        switch (mtp.body) {
            .q4_g64 => |*q4| {
                if ((cfg.qDim() % HINT8_BLOCK_SIZE) == 0) {
                    try self.qwen4_kernels.encodeAttnSigmoidGateRotateH8(
                        enc,
                        BufferSlice.whole(&self.attn_out),
                        BufferSlice.whole(&self.gate_buf),
                        BufferSlice.whole(&self.x_rot_buf),
                        b_len,
                        cfg.qDim(),
                    );
                    enc.memoryBarrier();
                    if (b_len == 1) {
                        try self.qwen4_kernels.encodeQ4G64MvHcInject(
                            enc,
                            BufferSlice.whole(&self.x_rot_buf),
                            q4.o_proj.weightsSlice(),
                            q4.o_proj.sbSlice(),
                            BufferSlice.whole(&self.hc_inject),
                            BufferSlice.whole(&self.hyper_buf),
                            q4.o_proj.rows_per_expert,
                            q4.o_proj.cols,
                            hc,
                        );
                    } else {
                        try self.qwen4_kernels.encodeQ4G64SmallMHcInject(
                            enc,
                            BufferSlice.whole(&self.x_rot_buf),
                            q4.o_proj.weightsSlice(),
                            q4.o_proj.sbSlice(),
                            BufferSlice.whole(&self.hc_inject),
                            BufferSlice.whole(&self.hyper_buf),
                            b_len,
                            q4.o_proj.rows_per_expert,
                            q4.o_proj.cols,
                            hc,
                        );
                    }
                    enc.memoryBarrier();
                } else {
                    try self.qwen4_kernels.encodeAttnSigmoidGate(enc, BufferSlice.whole(&self.attn_out), BufferSlice.whole(&self.gate_buf), b_len * cfg.qDim());
                    enc.memoryBarrier();
                    try self.encodeQ4G64Linear(enc, &q4.o_proj, BufferSlice.whole(&self.attn_out), BufferSlice.whole(&self.sub_out), b_len);
                    enc.memoryBarrier();
                    try self.qwen4_kernels.encodeHcInject(enc, BufferSlice.whole(&self.hyper_buf), BufferSlice.whole(&self.sub_out), BufferSlice.whole(&self.hc_inject), b_len, d, hc);
                    enc.memoryBarrier();
                }
                // 4. Shared Q4-G64 MoE across all B rows!
                try self.encodeMoeSublayerQ4Mtp(enc, q4, b_len);
            },
            .hint8 => |*h8| {
                const aw = &h8.layer.attn.full_attention;
                try self.qwen4_kernels.encodeAttnSigmoidGate(enc, BufferSlice.whole(&self.attn_out), BufferSlice.whole(&self.gate_buf), b_len * cfg.qDim());
                enc.memoryBarrier();
                try self.encodeOutProjAndHcInject(enc, BufferSlice.whole(&self.attn_out), &aw.o_proj, b_len, false);
                try self.encodeMoeSublayer(enc, &h8.layer, b_len, false);
            },
        }
    }

    /// True Continuous Batched Multi-Step MTP-N Drafting (`B in 1..MAX_BATCH_SLOTS`, `max_k in 1..8`):
    /// Packs all `B` active slots into ONE CommandBuffer, amortizing Q4-G64 MTP layer weights and
    /// 2-bit coarse `lm_head` across all `B` streams and rolling back chained KV/tail cleanly to post-Step-0!
    pub fn mtpDraftBatchSlotsMultiStep(
        self: *Qwen4MetalSession,
        slot_indices: []const usize,
        accepted_drafts_list: []const []const u32,
        first_tokens: []const u32,
        max_k_in: usize,
        samplings: []const ?generation.SamplingConfig,
        rngs: []const ?*generation.SplitMix64,
        out_results: []MtpStochasticDraftResult,
    ) !void {
        const b_len = slot_indices.len;
        if (b_len == 0 or b_len > MAX_BATCH_SLOTS or accepted_drafts_list.len != b_len or
            first_tokens.len != b_len or samplings.len != b_len or rngs.len != b_len or out_results.len < b_len)
        {
            return error.InvalidConfig;
        }
        const max_k = @min(max_k_in, @min(MAX_MTP_STOCHASTIC_K, MAX_VERIFY_TOKENS - 1));
        if (max_k == 0) {
            for (0..b_len) |bi| out_results[bi] = .{};
            return;
        }
        const mtp = &(self.weights.mtp orelse return error.InvalidConfig);
        const lm = &(self.weights.lm_head orelse return error.InvalidConfig);
        const coarse = &(self.weights.mtp_coarse_lm_head orelse return error.InvalidConfig);
        const cfg = &self.weights.config;
        try self.waitInFlightPrefill();
        const mb = try self.ensureMtpBatchBuffers();

        var cur_mtp_pos: [MAX_BATCH_SLOTS]usize = undefined;
        var post_step0_pos: [MAX_BATCH_SLOTS]usize = undefined;
        var saved_tail_active: [MAX_BATCH_SLOTS]u1 = undefined;
        var pref_slot_ids: [MAX_BATCH_SLOTS]usize = undefined;
        var pref_slot_pos: [MAX_BATCH_SLOTS]usize = undefined;
        var pref_row_off: [MAX_BATCH_SLOTS]usize = undefined;
        var pref_lens: [MAX_BATCH_SLOTS]usize = undefined;
        var n_pref: usize = 0;
        var total_pref: usize = 0;

        for (slot_indices, 0..) |si, bi| {
            if (si >= MAX_BATCH_SLOTS) return error.InvalidConfig;
            const sl = &(self.batch_slots[si] orelse return error.InvalidConfig);
            if (!sl.active or sl.mtp_qsa_state == null or sl.last_pre_mixer_hyper == null) return error.InvalidConfig;
            const acc = accepted_drafts_list[bi];
            const needed = sl.mtp_pos + acc.len + max_k;
            try self.ensureSlotQsaCapacity(si, needed);
            cur_mtp_pos[bi] = sl.mtp_pos;
            saved_tail_active[bi] = sl.mtp_qsa_state.?.tail_active;
            if (acc.len > 0) {
                pref_slot_ids[n_pref] = si;
                pref_slot_pos[n_pref] = sl.mtp_pos;
                pref_row_off[n_pref] = total_pref;
                pref_lens[n_pref] = acc.len;
                total_pref += acc.len;
                n_pref += 1;
            }
        }
        if (total_pref > self.max_batch) return error.ContextLengthExceeded;

        // Upload step-0 anchor tokens to curTokBuf() and optional prefix accepted tokens to altTokBuf()!
        const tok_buf = self.curTokBuf();
        const tok_dst = try tok_buf.asSliceMut(u32);
        @memcpy(tok_dst[0..b_len], first_tokens);
        const alt_tok_buf = &self.tok_bufs[self.tok_buf_idx ^ 1];
        if (n_pref > 0) {
            const pref_tok_dst = try alt_tok_buf.asSliceMut(u32);
            for (0..n_pref) |pi| {
                const si = pref_slot_ids[pi];
                var bi_match: usize = 0;
                for (slot_indices, 0..) |cand_si, cbi| {
                    if (cand_si == si) {
                        bi_match = cbi;
                        break;
                    }
                }
                @memcpy(pref_tok_dst[pref_row_off[pi] .. pref_row_off[pi] + pref_lens[pi]], accepted_drafts_list[bi_match]);
            }
        }

        var max_stoch_k: usize = 0;
        for (0..b_len) |bi| {
            if (samplings[bi]) |sc| {
                if (sc.mode == .stochastic) {
                    const req_k: usize = if (sc.top_k) |tk| @min(tk, MAX_MTP_SPARSE_TOP_K) else MAX_MTP_SPARSE_TOP_K;
                    if (req_k > max_stoch_k) max_stoch_k = req_k;
                }
            }
        }
        const target_cands: usize = if (max_stoch_k > 32)
            96
        else if (max_stoch_k > 0)
            64
        else
            32;
        const win_cap: usize = if (self.mtp_draft_vocab_window.prefix_len >= 32 and self.mtp_draft_vocab_window.prefix_len < cfg.vocab_size)
            self.mtp_draft_vocab_window.prefix_len
        else
            cfg.vocab_size;
        const k_cands: usize = @min(target_cands, @min(win_cap, cfg.vocab_size));
        const win = self.resolveMtpVocabWindow(k_cands);
        const inline_coarse_fwht = (cfg.hidden_size <= 2048) and ((cfg.hidden_size % HINT8_BLOCK_SIZE) == 0);
        const hc_dim = cfg.hcDim();
        const row_bytes: u64 = @as(u64, hc_dim) * @sizeOf(f32);

        // Pre-sample per-step uniform random numbers on CPU for stochastic slots
        var step_specs: [MAX_MTP_STOCHASTIC_K]metal_kernels.MtpBatchSampleSpec = undefined;
        for (0..max_k) |step| {
            var sp = metal_kernels.MtpBatchSampleSpec{};
            for (0..b_len) |bi| {
                if (samplings[bi]) |sc| {
                    if (sc.mode == .stochastic) {
                        const req_k: usize = if (sc.top_k) |tk| @min(tk, MAX_MTP_SPARSE_TOP_K) else MAX_MTP_SPARSE_TOP_K;
                        sp.top_k_out[bi] = @intCast(@max(@as(usize, 2), @min(req_k, k_cands)));
                        sp.is_stochastic[bi] = 1;
                        sp.inv_temp[bi] = if (sc.temperature > 0.0) 1.0 / sc.temperature else 1.0;
                        sp.top_p[bi] = sc.top_p;
                        sp.min_p[bi] = sc.min_p;
                        sp.u_rand[bi] = if (rngs[bi]) |r| @floatCast(r.nextUnitF64()) else 0.0;
                    }
                }
            }
            step_specs[step] = sp;
        }

        defer {
            for (slot_indices, 0..) |si, bi| {
                if (self.batch_slots[si]) |*sl| {
                    if (sl.mtp_qsa_state) |*mq| mq.tail_active = saved_tail_active[bi];
                }
            }
        }

        var cmd = try self.device.beginCommandBuffer();
        defer cmd.deinit();
        {
            var enc = try cmd.beginComputeEncoderConcurrent();
            errdefer enc.end();

            // 1. Optional prefix KV-only MTP sync for previously accepted draft tokens
            if (n_pref > 0) {
                for (0..n_pref) |pi| {
                    const si = pref_slot_ids[pi];
                    const sl = &self.batch_slots[si].?;
                    try self.encodeCopyF32HyperRows(
                        &enc,
                        BufferSlice.whole(&sl.verify_pre_mixer_hyper.?),
                        BufferSlice.at(&self.mtp_in_hyper.?, @as(u64, pref_row_off[pi]) * row_bytes),
                        pref_lens[pi],
                    );
                }
                enc.memoryBarrier();
                try self.encodeMtpBatchKvOnlySync(
                    &enc,
                    BufferSlice.whole(alt_tok_buf),
                    BufferSlice.whole(&self.mtp_in_hyper.?),
                    pref_slot_ids[0..n_pref],
                    pref_slot_pos[0..n_pref],
                    pref_row_off[0..n_pref],
                    pref_lens[0..n_pref],
                    total_pref,
                );
                enc.memoryBarrier();
                for (slot_indices, 0..) |_, bi| {
                    cur_mtp_pos[bi] += accepted_drafts_list[bi].len;
                }
            }

            // 2. Gather B anchor pre-mixer hyper rows into `mtp_in_hyper[0..B]`
            for (slot_indices, 0..) |si, bi| {
                const sl = &self.batch_slots[si].?;
                try self.encodeCopyF32HyperRows(
                    &enc,
                    sl.activeLastHyperSlice(cfg),
                    BufferSlice.at(&self.mtp_in_hyper.?, @as(u64, bi) * row_bytes),
                    1,
                );
            }
            enc.memoryBarrier();

            // 3. Multi-step chained batched MTP drafting (Steps 0..max_k-1 in ONE CommandBuffer!)
            for (0..max_k) |step| {
                if (step == 1) {
                    for (slot_indices, 0..) |si, bi| {
                        self.batch_slots[si].?.mtp_qsa_state.?.tail_active = saved_tail_active[bi] ^ 1;
                    }
                }
                const hid_this = if (step == 0)
                    BufferSlice.whole(&self.mtp_in_hyper.?)
                else
                    BufferSlice.whole(&mb.prev_hyper);

                try self.encodeMtpLayerBatchSlots(
                    &enc,
                    BufferSlice.whole(tok_buf),
                    hid_this,
                    slot_indices,
                    cur_mtp_pos[0..b_len],
                );

                // Overlap `hyper_buf[0..B] -> mb.prev_hyper[0..B]` and (step 0) `curTail -> altTail` with `hc_mixer`!
                if (step + 1 < max_k) {
                    try self.encodeCopyF32HyperRows(&enc, BufferSlice.whole(&self.hyper_buf), BufferSlice.whole(&mb.prev_hyper), b_len);
                    if (step == 0) {
                        for (slot_indices) |si| {
                            const mq = &self.batch_slots[si].?.mtp_qsa_state.?;
                            try self.qwen4_kernels.encodeCopyF16Rows(
                                &enc,
                                BufferSlice.whole(mq.curTail()),
                                BufferSlice.whole(mq.altTail()),
                                0,
                                0,
                                cfg.indexer_compress_ratio,
                                cfg.indexer_head_dim,
                            );
                        }
                    }
                }

                switch (mtp.body) {
                    .hint8 => |*h8| try self.encodeHcForwardAt(&enc, &h8.hc_mixer, BufferSlice.whole(&self.hyper_buf), b_len, false),
                    .q4_g64 => |*q4| try self.encodeHcQ4ForwardAt(&enc, &q4.hc_mixer, BufferSlice.whole(&self.hyper_buf), b_len),
                }
                if (!inline_coarse_fwht) {
                    try self.int8_kernels.encodeRotateHint8B256(
                        &enc,
                        BufferSlice.whole(&self.mixed_buf),
                        BufferSlice.whole(&self.x_rot_buf),
                        b_len,
                        cfg.hidden_size,
                        HINT8_SEED,
                    );
                    enc.memoryBarrier();
                }

                try self.qwen4_kernels.encodeCoarse2FusedRescoreAndSampleMtpBatch(
                    &enc,
                    if (inline_coarse_fwht) BufferSlice.whole(&self.mixed_buf) else BufferSlice.whole(&self.x_rot_buf),
                    BufferSlice.whole(&self.x_rot_buf),
                    BufferSlice.whole(&coarse.coarse_w),
                    BufferSlice.whole(&coarse.coarse_sb),
                    lm.weightsSlice(),
                    lm.scalesSlice(),
                    BufferSlice.whole(&mb.cand_part_ids),
                    BufferSlice.whole(&mb.cand_part_vals),
                    BufferSlice.whole(&mb.cand_ids),
                    BufferSlice.whole(&mb.rescore_vals),
                    BufferSlice.whole(tok_buf),
                    BufferSlice.whole(&mb.out_tokens),
                    BufferSlice.whole(&mb.out_probs),
                    BufferSlice.whole(&mb.out_topk_ids),
                    BufferSlice.whole(&mb.out_topk_probs),
                    BufferSlice.whole(&mb.out_topk_lens),
                    b_len,
                    cfg.vocab_size,
                    cfg.hidden_size,
                    k_cands,
                    win.prefix_len,
                    win.tail_start,
                    inline_coarse_fwht,
                    step,
                    max_k,
                    step_specs[step],
                );
                if (step + 1 < max_k) {
                    enc.memoryBarrier();
                }

                for (0..b_len) |bi| {
                    cur_mtp_pos[bi] += 1;
                    if (step == 0) post_step0_pos[bi] = cur_mtp_pos[bi];
                }
            }
            enc.end();
        }

        _ = try cmd.commitAndWait(null, "qwen4_mtp_batch_multistep");
        for (slot_indices, 0..) |si, bi| {
            self.batch_slots[si].?.mtp_pos = post_step0_pos[bi];
        }

        const toks_all = try mb.out_tokens.asSliceConst(u32);
        const probs_all = try mb.out_probs.asSliceConst(f32);
        const ids_all = try mb.out_topk_ids.asSliceConst(u32);
        const tp_all = try mb.out_topk_probs.asSliceConst(f32);
        const lens_all = try mb.out_topk_lens.asSliceConst(u32);

        for (0..b_len) |bi| {
            var res = MtpStochasticDraftResult{};
            for (0..max_k) |step| {
                const flat = bi * max_k + step;
                const n_eff: usize = @min(@as(usize, lens_all[flat]), MAX_MTP_SPARSE_TOP_K);
                if (n_eff == 0) break;
                const base = flat * MAX_MTP_SPARSE_TOP_K;
                for (0..n_eff) |i| {
                    res.topk_ids[step][i] = ids_all[base + i];
                    res.topk_probs[step][i] = @floatCast(tp_all[base + i]);
                }
                res.topk_lens[step] = n_eff;
                res.tokens[step] = toks_all[flat];
                res.slot_probs[step] = probs_all[flat];
                res.len = step + 1;
            }
            out_results[bi] = res;
        }
    }

    /// Batched KV-only MTP ingest for slots that skip drafting (e.g. suffix match or hard-novel skip).
    pub fn mtpIngestBatchSlots(
        self: *Qwen4MetalSession,
        slot_indices: []const usize,
        accepted_drafts_list: []const []const u32,
        next_tokens: []const u32,
    ) !void {
        const b_len = slot_indices.len;
        if (b_len == 0 or b_len > MAX_BATCH_SLOTS or accepted_drafts_list.len != b_len or next_tokens.len != b_len) return;
        if (self.weights.mtp == null) return;
        try self.waitInFlightPrefill();
        const cfg = &self.weights.config;
        const row_bytes: u64 = @as(u64, cfg.hcDim()) * @sizeOf(f32);

        var slot_pos: [MAX_BATCH_SLOTS]usize = undefined;
        var row_off: [MAX_BATCH_SLOTS]usize = undefined;
        var lens: [MAX_BATCH_SLOTS]usize = undefined;
        var total_m: usize = 0;

        for (slot_indices, 0..) |si, bi| {
            const sl = &(self.batch_slots[si] orelse return error.InvalidConfig);
            if (!sl.active or sl.mtp_qsa_state == null or sl.last_pre_mixer_hyper == null) return error.InvalidConfig;
            const len_b = accepted_drafts_list[bi].len + 1;
            try self.ensureSlotQsaCapacity(si, sl.mtp_pos + len_b);
            slot_pos[bi] = sl.mtp_pos;
            row_off[bi] = total_m;
            lens[bi] = len_b;
            total_m += len_b;
        }
        if (total_m > self.max_batch) return error.ContextLengthExceeded;

        const tok_buf = self.curTokBuf();
        const tok_dst = try tok_buf.asSliceMut(u32);
        for (0..b_len) |bi| {
            const acc = accepted_drafts_list[bi];
            if (acc.len > 0) @memcpy(tok_dst[row_off[bi] .. row_off[bi] + acc.len], acc);
            tok_dst[row_off[bi] + acc.len] = next_tokens[bi];
        }

        var cmd = try self.device.beginCommandBuffer();
        defer cmd.deinit();
        {
            var enc = try cmd.beginComputeEncoderConcurrent();
            errdefer enc.end();
            for (slot_indices, 0..) |si, bi| {
                const sl = &self.batch_slots[si].?;
                const acc_len = accepted_drafts_list[bi].len;
                if (acc_len > 0) {
                    try self.encodeCopyF32HyperRows(
                        &enc,
                        BufferSlice.whole(&sl.verify_pre_mixer_hyper.?),
                        BufferSlice.at(&self.mtp_in_hyper.?, @as(u64, row_off[bi]) * row_bytes),
                        acc_len,
                    );
                }
                try self.encodeCopyF32HyperRows(
                    &enc,
                    sl.activeLastHyperSlice(cfg),
                    BufferSlice.at(&self.mtp_in_hyper.?, @as(u64, row_off[bi] + acc_len) * row_bytes),
                    1,
                );
            }
            enc.memoryBarrier();
            try self.encodeMtpBatchKvOnlySync(
                &enc,
                BufferSlice.whole(tok_buf),
                BufferSlice.whole(&self.mtp_in_hyper.?),
                slot_indices,
                slot_pos[0..b_len],
                row_off[0..b_len],
                lens[0..b_len],
                total_m,
            );
            enc.end();
        }
        _ = try cmd.commitAndWait(null, "qwen4_mtp_ingest_batch_slots");
        for (slot_indices, 0..) |si, bi| {
            self.batch_slots[si].?.mtp_pos += lens[bi];
        }
    }

    fn encodeMtpProjAndLayer(
        self: *Qwen4MetalSession,
        enc: *ComputeEncoder,
        mtp: *const MetalMtpWeights,
        qsa_st: *QsaLayerState,
        m_mtp: usize,
        mtp_pos_start: usize,
        mtp_rope_pos: usize,
        mtp_mrope: MropeSpec,
    ) MetalError!void {
        const cfg = &self.weights.config;
        const d = cfg.hidden_size;
        const hc = cfg.hc_count;

        switch (mtp.body) {
            .hint8 => |*h8| {
                try self.encodeHint8Linear(enc, &h8.fc_embedding, BufferSlice.whole(&self.mtp_norm_emb.?), BufferSlice.whole(&self.mtp_fc_emb.?), m_mtp);
                enc.memoryBarrier();
                if (!self.useW8A8Nax(m_mtp * hc) and m_mtp * hc <= Int8KernelLib.hint8_small_m_max) {
                    try self.encodeHint8LinearSmallM(enc, &h8.fc_hidden, BufferSlice.whole(&self.hc_normed), BufferSlice.whole(&self.mtp_fc_hid.?), m_mtp * hc);
                } else {
                    try self.encodeHint8Linear(enc, &h8.fc_hidden, BufferSlice.whole(&self.hc_normed), BufferSlice.whole(&self.mtp_fc_hid.?), m_mtp * hc);
                }
                enc.memoryBarrier();

                try self.qwen4_kernels.encodeMtpCombine(
                    enc,
                    BufferSlice.whole(&self.mtp_fc_hid.?),
                    BufferSlice.whole(&self.mtp_fc_emb.?),
                    BufferSlice.whole(&self.hyper_buf),
                    m_mtp,
                    d,
                    hc,
                );
                enc.memoryBarrier();

                var st_union = LayerState{ .full_attention = qsa_st.* };
                try self.encodeDecoderLayer(enc, &h8.layer, &st_union, null, m_mtp, mtp_pos_start, mtp_rope_pos, mtp_mrope, null, .none, false, 0, 0);
                qsa_st.* = st_union.full_attention;
            },
            .q4_g64 => |*q4| {
                try self.encodeQ4G64Linear(enc, &q4.fc_embedding, BufferSlice.whole(&self.mtp_norm_emb.?), BufferSlice.whole(&self.mtp_fc_emb.?), m_mtp);
                enc.memoryBarrier();
                try self.encodeQ4G64Linear(enc, &q4.fc_hidden, BufferSlice.whole(&self.hc_normed), BufferSlice.whole(&self.mtp_fc_hid.?), m_mtp * hc);
                enc.memoryBarrier();

                try self.qwen4_kernels.encodeMtpCombine(
                    enc,
                    BufferSlice.whole(&self.mtp_fc_hid.?),
                    BufferSlice.whole(&self.mtp_fc_emb.?),
                    BufferSlice.whole(&self.hyper_buf),
                    m_mtp,
                    d,
                    hc,
                );
                enc.memoryBarrier();

                var st_union = LayerState{ .full_attention = qsa_st.* };
                var view = LayerStateView.fromMain(&st_union);
                try self.encodeDecoderLayerView(enc, null, q4, &view, null, m_mtp, mtp_pos_start, mtp_rope_pos, mtp_mrope, null, .none, false, 0, 0);
                qsa_st.* = st_union.full_attention;
            },
        }
    }

    inline fn activeLastHyperSlice(self: *const Qwen4MetalSession) BufferSlice {
        if (self.pending_commit_replay) |pend| {
            const row_bytes: u64 = @as(u64, self.weights.config.hcDim()) * @sizeOf(f32);
            return BufferSlice.at(&self.verify_pre_mixer_hyper.?, @as(u64, pend.accepted_count - 1) * row_bytes);
        }
        return BufferSlice.whole(self.activeLastHyper());
    }

    fn mtpStepCore(
        self: *Qwen4MetalSession,
        accepted_drafts: []const u32,
        next_token_id: u32,
        from_chained: bool,
        post_mode: MtpPostMode,
        top_k: usize,
    ) !void {
        const mtp = &(self.weights.mtp orelse return error.InvalidConfig);
        const lm = &(self.weights.lm_head orelse return error.InvalidConfig);
        const cfg = &self.weights.config;
        try self.waitInFlightPrefill();
        const m_mtp = accepted_drafts.len + 1;
        if (m_mtp > self.max_batch) return error.ContextLengthExceeded;
        try self.ensureQsaCapacity(self.mtp_pos + m_mtp);
        if (self.mtp_qsa_state == null or self.last_pre_mixer_hyper == null) return error.InvalidConfig;

        const use_coarse2 = (post_mode != .logits) and (self.weights.mtp_coarse_lm_head != null) and
            (self.mtp_cand_ids != null) and (self.mtp_rescore_vals != null) and
            ((cfg.hidden_size % HINT8_BLOCK_SIZE) == 0);
        if (use_coarse2) {
            try self.ensureVerifyTopKBuffers();
        }

        const row_bytes: u64 = @as(u64, cfg.hcDim()) * @sizeOf(f32);
        const tok_dst = try self.curTokBuf().asSliceMut(u32);
        if (accepted_drafts.len > 0) {
            @memcpy(tok_dst[0..accepted_drafts.len], accepted_drafts);
        }
        tok_dst[accepted_drafts.len] = next_token_id;

        var cmd = try self.device.beginCommandBuffer();
        defer cmd.deinit();

        const hid_in_slice: BufferSlice = if (from_chained)
            BufferSlice.whole(&self.mtp_prev_hyper.?)
        else if (accepted_drafts.len == 0)
            self.activeLastHyperSlice()
        else if ((self.verify_hyper_rows == m_mtp and self.verify_pre_mixer_hyper != null) or
            (self.pending_commit_replay != null and self.pending_commit_replay.?.accepted_count == m_mtp))
            BufferSlice.whole(&(self.verify_pre_mixer_hyper orelse return error.InvalidConfig))
        else blk: {
            const vh = &(self.verify_pre_mixer_hyper orelse return error.InvalidConfig);
            const last_sl = self.activeLastHyperSlice();
            var blit = try cmd.beginBlitEncoder();
            errdefer blit.end();
            try blit.copy(vh, 0, &self.mtp_in_hyper.?, 0, @as(u64, accepted_drafts.len) * row_bytes);
            try blit.copy(last_sl.buffer, last_sl.offset, &self.mtp_in_hyper.?, @as(u64, accepted_drafts.len) * row_bytes, row_bytes);
            blit.end();
            break :blk BufferSlice.whole(&self.mtp_in_hyper.?);
        };

        {
            var enc = try cmd.beginComputeEncoderConcurrent();
            errdefer enc.end();

            try self.encodeMtpPrefixAndLayer(&enc, hid_in_slice, m_mtp, self.mtp_pos);

            const last_hyper = BufferSlice.at(&self.hyper_buf, @as(u64, m_mtp - 1) * row_bytes);
            switch (mtp.body) {
                .hint8 => |*h8| try self.encodeHcForwardAt(&enc, &h8.hc_mixer, last_hyper, 1, false),
                .q4_g64 => |*q4| try self.encodeHcQ4ForwardAt(&enc, &q4.hc_mixer, last_hyper, 1),
            }

            if (use_coarse2) {
                // Fast 2-bit coarse lm_head (159 MB, ~0.29 ms) -> Split-V Top-32 -> Exact HINT8 rescore (~0.015 ms)!
                const coarse = &self.weights.mtp_coarse_lm_head.?;
                const tb = &self.verify_topk_bufs.?;
                const k_cands: usize = @min(
                    @max(top_k, @as(usize, 32)),
                    @min(metal_kernels.TOPK_SPLITV_MAX_K, cfg.vocab_size),
                );
                try self.int8_kernels.encodeRotateHint8B256(
                    &enc,
                    BufferSlice.whole(&self.mixed_buf),
                    BufferSlice.whole(&self.x_rot_buf),
                    1,
                    cfg.hidden_size,
                    HINT8_SEED,
                );
                enc.memoryBarrier();
                const win = self.resolveMtpVocabWindow(k_cands);
                try self.qwen4_kernels.encodeCoarse2LmHeadWindowedF32(
                    &enc,
                    BufferSlice.whole(&self.x_rot_buf),
                    BufferSlice.whole(&coarse.coarse_w),
                    BufferSlice.whole(&coarse.coarse_sb),
                    BufferSlice.whole(&self.logits_buf),
                    cfg.vocab_size,
                    cfg.hidden_size,
                    win.prefix_len,
                    win.tail_start,
                );
                enc.memoryBarrier();
                try self.qwen4_kernels.encodeTopkSplitVF32(
                    &enc,
                    BufferSlice.whole(&self.logits_buf),
                    BufferSlice.whole(&tb.part_ids),
                    BufferSlice.whole(&tb.part_vals),
                    BufferSlice.whole(&tb.part_flags),
                    BufferSlice.whole(&self.mtp_cand_ids.?),
                    BufferSlice.whole(&tb.out_vals),
                    BufferSlice.whole(&tb.out_flags),
                    1,
                    cfg.vocab_size,
                    k_cands,
                );
                enc.memoryBarrier();
                try self.qwen4_kernels.encodeHint8RescoreCandidatesAndSortF32(
                    &enc,
                    BufferSlice.whole(&self.x_rot_buf),
                    lm.weightsSlice(),
                    lm.scalesSlice(),
                    BufferSlice.whole(&self.mtp_cand_ids.?),
                    BufferSlice.whole(&self.mtp_rescore_vals.?),
                    BufferSlice.whole(&tb.out_ids),
                    BufferSlice.whole(&tb.out_vals),
                    BufferSlice.whole(&tb.out_flags),
                    BufferSlice.whole(&self.argmax_buf),
                    BufferSlice.whole(&self.argmax_prob_buf),
                    cfg.vocab_size,
                    cfg.hidden_size,
                    k_cands,
                );
            } else {
                try self.encodeHint8Linear(&enc, lm, BufferSlice.whole(&self.mixed_buf), BufferSlice.whole(&self.logits_buf), 1);

                switch (post_mode) {
                    .logits => {},
                    .argmax_prob => {
                        enc.memoryBarrier();
                        try self.qwen4_kernels.encodeArgmaxProbSplitVF32(
                            &enc,
                            BufferSlice.whole(&self.logits_buf),
                            BufferSlice.whole(&self.argmax_part_vals),
                            BufferSlice.whole(&self.argmax_part_ids),
                            BufferSlice.whole(&self.argmax_part_sums),
                            BufferSlice.whole(&self.argmax_buf),
                            BufferSlice.whole(&self.argmax_prob_buf),
                            cfg.vocab_size,
                            1,
                        );
                    },
                    .topk => {
                        const tb = &self.verify_topk_bufs.?;
                        enc.memoryBarrier();
                        try self.qwen4_kernels.encodeTopkSplitVF32(
                            &enc,
                            BufferSlice.whole(&self.logits_buf),
                            BufferSlice.whole(&tb.part_ids),
                            BufferSlice.whole(&tb.part_vals),
                            BufferSlice.whole(&tb.part_flags),
                            BufferSlice.whole(&tb.out_ids),
                            BufferSlice.whole(&tb.out_vals),
                            BufferSlice.whole(&tb.out_flags),
                            1,
                            cfg.vocab_size,
                            top_k,
                        );
                    },
                }
            }

            enc.end();
        }

        {
            var blit = try cmd.beginBlitEncoder();
            errdefer blit.end();
            try blit.copy(&self.hyper_buf, @as(u64, m_mtp - 1) * row_bytes, &self.mtp_prev_hyper.?, 0, row_bytes);
            if (!from_chained) {
                // Snapshot post-step-0 indexer tail (512 B) to `altTail()` so chained steps `k >= 1`
                // can mutate `altTail()` and roll back cleanly with zero corruption across block boundaries!
                const mq = &self.mtp_qsa_state.?;
                try blit.copy(mq.curTail(), 0, mq.altTail(), 0, mq.curTail().logical_bytes);
            }
            blit.end();
        }

        _ = try cmd.commitAndWait(null, "qwen4_mtp_step");
        self.mtp_pos += m_mtp;
    }

    /// Async-pipelined batched MTP KV ingest in ONE CommandBuffer (zero `hc_mixer` / `lm_head`,
    /// zero BlitEncoder on contiguous verify rows, zero CPU-GPU sync round-trip!).
    /// Ingests `tokens.len` tokens whose hidden states come from `verify_pre_mixer_hyper[verify_row_start..]`
    /// (with the final row optionally sourced from `activeLastHyper()` when `use_last_hyper_tail == true`).
    pub fn mtpIngestBatch(
        self: *Qwen4MetalSession,
        verify_row_start: usize,
        tokens: []const u32,
        use_last_hyper_tail: bool,
    ) !void {
        if (tokens.len == 0) return;
        if (self.weights.mtp == null or self.mtp_qsa_state == null or self.last_pre_mixer_hyper == null) return;
        const cfg = &self.weights.config;
        const m_mtp = tokens.len;
        if (m_mtp > self.max_batch) return error.ContextLengthExceeded;
        if (self.mtp_pos + m_mtp > self.scfg.max_seq) return error.ContextLengthExceeded;
        try self.ensureQsaCapacity(self.mtp_pos + m_mtp);

        const row_bytes: u64 = @as(u64, cfg.hcDim()) * @sizeOf(f32);
        const tok_dst = try self.curTokBuf().asSliceMut(u32);
        @memcpy(tok_dst[0..m_mtp], tokens);

        var cmd = try self.device.beginCommandBuffer();
        var cmd_owned = true;
        defer if (cmd_owned) cmd.deinit();

        const hid_in: BufferSlice = if (use_last_hyper_tail and m_mtp == 1)
            self.activeLastHyperSlice()
        else if (!use_last_hyper_tail) blk: {
            const vh = &(self.verify_pre_mixer_hyper orelse return error.InvalidConfig);
            break :blk BufferSlice.at(vh, @as(u64, verify_row_start) * row_bytes);
        } else if (verify_row_start == 0 and ((self.verify_hyper_rows == m_mtp and self.verify_pre_mixer_hyper != null) or
            (self.pending_commit_replay != null and self.pending_commit_replay.?.accepted_count == m_mtp)))
            BufferSlice.whole(&(self.verify_pre_mixer_hyper orelse return error.InvalidConfig))
        else blk: {
            const vh = &(self.verify_pre_mixer_hyper orelse return error.InvalidConfig);
            const last_sl = self.activeLastHyperSlice();
            const prefix_rows = m_mtp - 1;
            var blit = try cmd.beginBlitEncoder();
            errdefer blit.end();
            try blit.copy(vh, @as(u64, verify_row_start) * row_bytes, &self.mtp_in_hyper.?, 0, @as(u64, prefix_rows) * row_bytes);
            try blit.copy(last_sl.buffer, last_sl.offset, &self.mtp_in_hyper.?, @as(u64, prefix_rows) * row_bytes, row_bytes);
            blit.end();
            break :blk BufferSlice.whole(&self.mtp_in_hyper.?);
        };

        {
            var enc = try cmd.beginComputeEncoderConcurrent();
            errdefer enc.end();
            const mtp = &self.weights.mtp.?;
            const qsa_st = &self.mtp_qsa_state.?;
            const mtp_rope_pos = qwen38.gdn_cpu.effectiveRopePos(self.mtp_pos, self.mrope_pos_offset);
            try self.encodeMtpPrefixAndKvOnly(
                &enc,
                mtp,
                qsa_st,
                BufferSlice.whole(self.curTokBuf()),
                hid_in,
                m_mtp,
                self.mtp_pos,
                mtp_rope_pos,
                .{},
            );
            enc.end();
        }

        try cmd.commit();
        try self.waitInFlightPrefill();
        self.in_flight_prefill_cmd = cmd;
        cmd_owned = false;
        self.in_flight_is_mtp_ingest = true;
        self.tok_buf_idx ^= 1;
        self.mtp_pos += m_mtp;
    }

    fn runChunkInternal(
        self: *Qwen4MetalSession,
        tokens: []const u32,
        compute_logits: bool,
        all_logits: bool,
        verify_snap: ?*VerifySnapshot,
        sync_mtp: bool,
        mm_opt: ?MultimodalChunkSpec,
        ple_preloaded: bool,
        next_ple_tokens: ?[]const u32,
        post_op: PostVerifyOp,
        async_submit: bool,
    ) !void {
        const cfg = &self.weights.config;
        const seq_len = tokens.len;
        try self.ensureQsaCapacity(self.pos + seq_len);
        const d = cfg.hidden_size;
        const hc = cfg.hc_count;
        const hc_dim = cfg.hcDim();
        const row_bytes: u64 = @as(u64, hc_dim) * @sizeOf(f32);
        const row_bytes_f16: u64 = @as(u64, hc_dim) * @sizeOf(f16);
        const verify_mode: VerifyMode = if (verify_snap) |vs|
            (if (vs.ping_pong_m2 and seq_len == 2)
                .ping_pong_m2
            else if (vs.ping_pong_multi and seq_len <= MAX_VERIFY_TOKENS)
                .ping_pong_multi
            else
                .none)
        else
            .none;

        const use_f16_hyper = (seq_len >= 64) and
            self.useW8A8Nax(seq_len) and
            (cfg.hidden_size % 64 == 0) and
            (cfg.hc_lowrank == HINT8_BLOCK_SIZE) and
            self.qwen4_kernels.hasF16HyperKernels() and
            (verify_mode == .none) and
            !all_logits;

        const do_mtp_sync = sync_mtp and self.mtp_enabled and self.weights.mtp != null and
            self.mtp_qsa_state != null and self.last_pre_mixer_hyper != null and
            (self.pos > 0 or seq_len >= 2);
        const save_mtp_hyper = self.mtp_enabled and self.weights.mtp != null and self.last_pre_mixer_hyper != null;

        const split_layer: usize = if (cfg.num_hidden_layers > 6 and seq_len <= MAX_VERIFY_TOKENS and !do_mtp_sync and next_ple_tokens == null and !async_submit)
            6
        else
            0;
        const overlap_ple_cb1: bool = cfg.has_ple and !self.weights.hasGpuEngram() and !ple_preloaded and
            cfg.ple_layer_idx > 0 and seq_len <= MAX_VERIFY_TOKENS and !do_mtp_sync and next_ple_tokens == null and !async_submit;
        if (overlap_ple_cb1 and !self.in_flight_is_mtp_ingest) {
            try self.waitInFlightPrefill();
        }

        const tok_buf = self.curTokBuf();
        const tok_dst = try tok_buf.asSliceMut(u32);
        @memcpy(tok_dst[0..seq_len], tokens);

        if (cfg.has_ple and !ple_preloaded and !overlap_ple_cb1) {
            const hist_len = cfg.ngram_size - 1;
            try self.preparePleInputSingle(tokens, self.ple_prev[0..hist_len], false);
        }

        const main_mrope: MropeSpec = if (mm_opt) |mm| .{
            .pos_thw = mm.pos_thw,
            .interleaved = cfg.mrope_interleaved,
            .section = cfg.mrope_section,
        } else .{};
        const main_rope_pos: usize = if (mm_opt != null)
            self.pos
        else
            qwen38.gdn_cpu.effectiveRopePos(self.pos, self.mrope_pos_offset);

        // Fused in-register pending GDN SSM replay: skips 30 standalone `gdn_commit_replay` DRAM passes!
        const can_fuse_gdn_hd128 = (cfg.linear_key_head_dim == 128 and cfg.linear_value_head_dim == 128 and cfg.linear_conv_kernel_dim == 4);
        const can_dvsplit_gdn_norm = can_fuse_gdn_hd128 and !use_f16_hyper and Qwen4KernelLib.canUseGdnNormGateFwhtI8Pc(cfg.gdnValueDim());
        const can_fuse_pending_gdn_replay = (self.pending_commit_replay != null) and can_dvsplit_gdn_norm and
            ((verify_mode == .ping_pong_multi) or
                (verify_mode == .ping_pong_m2) or
                (verify_mode == .none and seq_len == 1));
        const fused_replay_acc: usize = if (can_fuse_pending_gdn_replay) self.pending_commit_replay.?.accepted_count else 0;
        const fused_replay_slot: u1 = if (can_fuse_pending_gdn_replay) self.pending_commit_replay.?.cap_slot else 0;
        if (verify_mode == .ping_pong_multi and can_fuse_pending_gdn_replay) {
            // Flip capture write slot so new captures never clobber `rep_*` being read from `fused_replay_slot`!
            verify_snap.?.cap_active = 1 - fused_replay_slot;
        }

        // Multi-CB CPU-GPU overlap for small-M decode & verify:
        // - CB1 commits deferred replay + embed + Layers 0..cb1_end-1 immediately so GPU begins running.
        // - When `overlap_ple_cb1` (`ple_layer_idx > 0`), CPU runs 20 GB mmap `lookupEngramBatch` while GPU
        //   executes CB1 (`embed + Layer 0`), completely hiding PLE lookup latency!
        // - CB2 (if `cb2_end > cb1_end`) commits PLE + Layers ple_layer_idx..split_layer-1 so GPU keeps
        //   running while CPU encodes Layers split_layer..N-1 + hc_mixer + lm_head + GPU argmax/top-K!
        const cb1_end: usize = if (overlap_ple_cb1) cfg.ple_layer_idx else split_layer;
        const cb2_end: usize = if (overlap_ple_cb1 and split_layer > cfg.ple_layer_idx) split_layer else cb1_end;

        var cmd1: ?metal.CommandBuffer = null;
        defer if (cmd1) |*c| c.deinit();
        if (cb1_end > 0) {
            var c1 = try self.device.beginCommandBuffer();
            errdefer c1.deinit();
            if (!self.mtp_enabled) {
                try self.encodePendingReplayBlit(&c1);
            }
            var enc = try c1.beginComputeEncoderConcurrent();
            errdefer enc.end();
            try self.encodePendingReplayCompute(&enc, can_fuse_pending_gdn_replay);
            if (mm_opt) |mm| {
                try self.qwen4_kernels.encodeEmbedTileMultimodal(
                    &enc,
                    BufferSlice.whole(tok_buf),
                    mm.img_slots,
                    mm.img_embeds,
                    self.weights.embed_tokens.weightsSlice(),
                    self.weights.embed_tokens.scalesSlice(),
                    self.weights.embed_tokens.biasesSlice(),
                    BufferSlice.whole(&self.hyper_buf),
                    seq_len,
                    d,
                    hc,
                );
            } else {
                try self.qwen4_kernels.encodeEmbedTile(
                    &enc,
                    BufferSlice.whole(tok_buf),
                    self.weights.embed_tokens.weightsSlice(),
                    self.weights.embed_tokens.scalesSlice(),
                    self.weights.embed_tokens.biasesSlice(),
                    BufferSlice.whole(&self.hyper_buf),
                    seq_len,
                    d,
                    hc,
                );
            }
            enc.memoryBarrier();
            self.finishPendingReplayStateSwap();
            for (0..cb1_end) |li| {
                if (cfg.has_ple and li == cfg.ple_layer_idx) {
                    try self.encodePleLayer(&enc, seq_len, verify_mode, verify_snap, false);
                }
                try self.encodeDecoderLayer(
                    &enc,
                    &self.weights.layers[li],
                    &self.layer_states[li],
                    li,
                    seq_len,
                    self.pos,
                    main_rope_pos,
                    main_mrope,
                    verify_snap,
                    verify_mode,
                    false,
                    fused_replay_acc,
                    fused_replay_slot,
                );
            }
            enc.end();
            try c1.commit();
            cmd1 = c1;
        }

        if (overlap_ple_cb1) {
            const hist_len = cfg.ngram_size - 1;
            const emb_dst = (try self.curPleEmb().?.asSliceMut(f32))[0 .. seq_len * cfg.ple_embed_dim];
            self.weights.lookupEngramBatch(tokens, self.ple_prev[0..hist_len], emb_dst);
        }

        var cmd2: ?metal.CommandBuffer = null;
        defer if (cmd2) |*c| c.deinit();
        if (cb2_end > cb1_end) {
            var c2 = try self.device.beginCommandBuffer();
            errdefer c2.deinit();
            var enc = try c2.beginComputeEncoderConcurrent();
            errdefer enc.end();
            for (cb1_end..cb2_end) |li| {
                if (cfg.has_ple and li == cfg.ple_layer_idx) {
                    try self.encodePleLayer(&enc, seq_len, verify_mode, verify_snap, false);
                }
                try self.encodeDecoderLayer(
                    &enc,
                    &self.weights.layers[li],
                    &self.layer_states[li],
                    li,
                    seq_len,
                    self.pos,
                    main_rope_pos,
                    main_mrope,
                    verify_snap,
                    verify_mode,
                    false,
                    fused_replay_acc,
                    fused_replay_slot,
                );
            }
            enc.end();
            try c2.commit();
            cmd2 = c2;
        }

        var cmd = try self.device.beginCommandBuffer();
        var cmd_owned = true;
        defer if (cmd_owned) cmd.deinit();

        if (cb1_end == 0 and !save_mtp_hyper) {
            try self.encodePendingReplayBlit(&cmd);
        }

        {
            var enc = try cmd.beginComputeEncoderConcurrent();
            errdefer enc.end();

            if (cb1_end == 0) {
                try self.encodePendingReplayCompute(&enc, can_fuse_pending_gdn_replay);

                if (do_mtp_sync and self.pos > 0) {
                    try self.encodeCopyF32HyperRows(&enc, self.activeLastHyperSlice(), BufferSlice.whole(&self.mtp_in_hyper.?), 1);
                }

                // 1. Embedding lookup (text or multimodal visual injection) tiled across `hc_count` streams
                if (use_f16_hyper) {
                    if (mm_opt) |mm| {
                        try self.qwen4_kernels.encodeEmbedTileMultimodalF16(
                            &enc,
                            BufferSlice.whole(tok_buf),
                            mm.img_slots,
                            mm.img_embeds,
                            self.weights.embed_tokens.weightsSlice(),
                            self.weights.embed_tokens.scalesSlice(),
                            self.weights.embed_tokens.biasesSlice(),
                            BufferSlice.whole(&self.hyper_buf),
                            seq_len,
                            d,
                            hc,
                        );
                    } else {
                        try self.qwen4_kernels.encodeEmbedTileF16(
                            &enc,
                            BufferSlice.whole(tok_buf),
                            self.weights.embed_tokens.weightsSlice(),
                            self.weights.embed_tokens.scalesSlice(),
                            self.weights.embed_tokens.biasesSlice(),
                            BufferSlice.whole(&self.hyper_buf),
                            seq_len,
                            d,
                            hc,
                        );
                    }
                } else if (mm_opt) |mm| {
                    try self.qwen4_kernels.encodeEmbedTileMultimodal(
                        &enc,
                        BufferSlice.whole(tok_buf),
                        mm.img_slots,
                        mm.img_embeds,
                        self.weights.embed_tokens.weightsSlice(),
                        self.weights.embed_tokens.scalesSlice(),
                        self.weights.embed_tokens.biasesSlice(),
                        BufferSlice.whole(&self.hyper_buf),
                        seq_len,
                        d,
                        hc,
                    );
                } else {
                    try self.qwen4_kernels.encodeEmbedTile(
                        &enc,
                        BufferSlice.whole(tok_buf),
                        self.weights.embed_tokens.weightsSlice(),
                        self.weights.embed_tokens.scalesSlice(),
                        self.weights.embed_tokens.biasesSlice(),
                        BufferSlice.whole(&self.hyper_buf),
                        seq_len,
                        d,
                        hc,
                    );
                }
                enc.memoryBarrier();
                self.finishPendingReplayStateSwap();
            }

            // 2. Decoder layers (with PLE injection before `ple_layer_idx`)
            for (cb2_end..cfg.num_hidden_layers) |li| {
                if (cfg.has_ple and li == cfg.ple_layer_idx) {
                    try self.encodePleLayer(&enc, seq_len, verify_mode, verify_snap, use_f16_hyper);
                }
                try self.encodeDecoderLayer(
                    &enc,
                    &self.weights.layers[li],
                    &self.layer_states[li],
                    li,
                    seq_len,
                    self.pos,
                    main_rope_pos,
                    main_mrope,
                    verify_snap,
                    verify_mode,
                    use_f16_hyper,
                    fused_replay_acc,
                    fused_replay_slot,
                );
            }

            // 3. Final hyper-connection mixer + optional final-layer tap + LM head + optional GPU argmax/top-K
            const needs_final_tap = self.needsFinalLayerTap();
            if (use_f16_hyper and ((compute_logits and !all_logits and !needs_final_tap) or save_mtp_hyper or do_mtp_sync)) {
                const last_f16 = BufferSlice.at(&self.hyper_buf, @as(u64, seq_len - 1) * row_bytes_f16);
                const last_dst = if (save_mtp_hyper)
                    BufferSlice.whole(&self.last_pre_mixer_hyper.?)
                else
                    BufferSlice.whole(&self.final_hyper_f32);
                try self.qwen4_kernels.encodeF16ToF32(&enc, last_f16, last_dst, hc_dim);
                if (do_mtp_sync) {
                    if (self.pos == 0) {
                        try self.qwen4_kernels.encodeF16ToF32(
                            &enc,
                            BufferSlice.whole(&self.hyper_buf),
                            BufferSlice.whole(&self.mtp_in_hyper.?),
                            (seq_len - 1) * hc_dim,
                        );
                    } else if (seq_len > 1) {
                        try self.qwen4_kernels.encodeF16ToF32(
                            &enc,
                            BufferSlice.whole(&self.hyper_buf),
                            BufferSlice.at(&self.mtp_in_hyper.?, row_bytes),
                            (seq_len - 1) * hc_dim,
                        );
                    }
                }
                enc.memoryBarrier();
            } else if (save_mtp_hyper or do_mtp_sync) {
                // Save pre-mixer hyper rows and MTP context input inside the SAME ComputeEncoder
                // (runs concurrently alongside `hc_mixer` / `lm_head` / `Argmax`, zero BlitEncoder!).
                if (save_mtp_hyper) {
                    try self.encodeCopyF32HyperRows(
                        &enc,
                        BufferSlice.at(&self.hyper_buf, @as(u64, seq_len - 1) * row_bytes),
                        BufferSlice.whole(&self.last_pre_mixer_hyper.?),
                        1,
                    );
                    if (all_logits) {
                        if (self.verify_pre_mixer_hyper) |*vh| {
                            try self.encodeCopyF32HyperRows(&enc, BufferSlice.whole(&self.hyper_buf), BufferSlice.whole(vh), seq_len);
                        }
                    }
                }
                if (do_mtp_sync) {
                    if (self.pos == 0) {
                        try self.encodeCopyF32HyperRows(&enc, BufferSlice.whole(&self.hyper_buf), BufferSlice.whole(&self.mtp_in_hyper.?), seq_len - 1);
                    } else if (seq_len > 1) {
                        try self.encodeCopyF32HyperRows(&enc, BufferSlice.whole(&self.hyper_buf), BufferSlice.at(&self.mtp_in_hyper.?, row_bytes), seq_len - 1);
                    }
                }
            }

            if (compute_logits) {
                const lm = &(self.weights.lm_head orelse return error.InvalidConfig);
                if (all_logits) {
                    try self.encodeHcForward(&enc, &self.weights.hc_mixer, seq_len, false);
                    if (needs_final_tap) try self.encodeFinalLayerTapIfNeeded(&enc, seq_len);
                    switch (post_op) {
                        .none => {
                            try self.encodeLmHeadHint8(&enc, lm, BufferSlice.whole(&self.mixed_buf), BufferSlice.whole(&self.verify_logits_buf.?), seq_len);
                        },
                        .argmax => {
                            try self.encodeLmHeadArgmaxHint8(&enc, lm, BufferSlice.whole(&self.mixed_buf), seq_len);
                        },
                        .topk => |tk| {
                            try self.encodeLmHeadHint8(&enc, lm, BufferSlice.whole(&self.mixed_buf), BufferSlice.whole(&self.verify_logits_buf.?), seq_len);
                            const tb = &self.verify_topk_bufs.?;
                            enc.memoryBarrier();
                            if (tk.apply_penalties) {
                                try self.qwen4_kernels.encodeApplyPenaltiesVerifyF32(
                                    &enc,
                                    BufferSlice.whole(&self.verify_logits_buf.?),
                                    BufferSlice.whole(&tb.pen_base),
                                    BufferSlice.whole(&tb.pen_draft),
                                    seq_len,
                                    cfg.vocab_size,
                                    tk.num_base_pen,
                                    tk.num_draft_pen,
                                    tk.rep_penalty,
                                    tk.pres_penalty,
                                    tk.freq_penalty,
                                );
                                enc.memoryBarrier();
                            }
                            try self.qwen4_kernels.encodeTopkSplitVF32(
                                &enc,
                                BufferSlice.whole(&self.verify_logits_buf.?),
                                BufferSlice.whole(&tb.part_ids),
                                BufferSlice.whole(&tb.part_vals),
                                BufferSlice.whole(&tb.part_flags),
                                BufferSlice.whole(&tb.out_ids),
                                BufferSlice.whole(&tb.out_vals),
                                BufferSlice.whole(&tb.out_flags),
                                seq_len,
                                cfg.vocab_size,
                                tk.top_k,
                            );
                        },
                        .topk_stats => |tk| {
                            try self.encodeLmHeadHint8(&enc, lm, BufferSlice.whole(&self.mixed_buf), BufferSlice.whole(&self.verify_logits_buf.?), seq_len);
                            const tb = &self.verify_topk_bufs.?;
                            enc.memoryBarrier();
                            if (tk.apply_penalties) {
                                try self.qwen4_kernels.encodeApplyPenaltiesVerifyF32(
                                    &enc,
                                    BufferSlice.whole(&self.verify_logits_buf.?),
                                    BufferSlice.whole(&tb.pen_base),
                                    BufferSlice.whole(&tb.pen_draft),
                                    seq_len,
                                    cfg.vocab_size,
                                    tk.num_base_pen,
                                    tk.num_draft_pen,
                                    tk.rep_penalty,
                                    tk.pres_penalty,
                                    tk.freq_penalty,
                                );
                                enc.memoryBarrier();
                            }
                            try self.qwen4_kernels.encodeTopkSplitVStatsF32(
                                &enc,
                                BufferSlice.whole(&self.verify_logits_buf.?),
                                BufferSlice.whole(&tb.part_ids),
                                BufferSlice.whole(&tb.part_vals),
                                BufferSlice.whole(&tb.part_flags),
                                BufferSlice.whole(&tb.part_max),
                                BufferSlice.whole(&tb.part_sum_exp),
                                BufferSlice.whole(&tb.out_ids),
                                BufferSlice.whole(&tb.out_vals),
                                BufferSlice.whole(&tb.out_flags),
                                BufferSlice.whole(&tb.out_sum_exp),
                                seq_len,
                                cfg.vocab_size,
                                tk.top_k,
                                tk.inv_temp,
                            );
                        },
                    }
                } else {
                    if (needs_final_tap) {
                        try self.encodeHcForward(&enc, &self.weights.hc_mixer, seq_len, use_f16_hyper);
                        try self.encodeFinalLayerTapIfNeeded(&enc, seq_len);
                        const last_mixed = BufferSlice.at(&self.mixed_buf, @as(u64, seq_len - 1) * @as(u64, d) * @sizeOf(f32));
                        try self.encodeHint8Linear(&enc, lm, last_mixed, BufferSlice.whole(&self.logits_buf), 1);
                    } else if (use_f16_hyper) {
                        const last_src = if (save_mtp_hyper)
                            BufferSlice.whole(&self.last_pre_mixer_hyper.?)
                        else
                            BufferSlice.whole(&self.final_hyper_f32);
                        try self.encodeHcForwardAt(&enc, &self.weights.hc_mixer, last_src, 1, false);
                        try self.encodeHint8Linear(&enc, lm, BufferSlice.whole(&self.mixed_buf), BufferSlice.whole(&self.logits_buf), 1);
                    } else {
                        const last_hyper = BufferSlice.at(&self.hyper_buf, @as(u64, seq_len - 1) * row_bytes);
                        try self.encodeHcForwardAt(&enc, &self.weights.hc_mixer, last_hyper, 1, false);
                        try self.encodeHint8Linear(&enc, lm, BufferSlice.whole(&self.mixed_buf), BufferSlice.whole(&self.logits_buf), 1);
                    }
                    if (post_op == .argmax) {
                        enc.memoryBarrier();
                        try self.qwen4_kernels.encodeArgmaxSplitVF32(
                            &enc,
                            BufferSlice.whole(&self.logits_buf),
                            BufferSlice.whole(&self.argmax_part_vals),
                            BufferSlice.whole(&self.argmax_part_ids),
                            BufferSlice.whole(&self.argmax_buf),
                            cfg.vocab_size,
                            1,
                        );
                    }
                }
            } else if (needs_final_tap) {
                try self.encodeHcForward(&enc, &self.weights.hc_mixer, seq_len, use_f16_hyper);
                try self.encodeFinalLayerTapIfNeeded(&enc, seq_len);
            }

            // Optional batched 1-layer MTP prompt context sync in the SAME ComputeEncoder (zero mid-CB BlitEncoder!)
            if (do_mtp_sync) {
                if (compute_logits or needs_final_tap) {
                    enc.memoryBarrier();
                }
                const mtp = &self.weights.mtp.?;
                const qsa_st = &self.mtp_qsa_state.?;
                const m_mtp: usize = if (self.pos == 0) seq_len - 1 else seq_len;
                const tok_slice = if (self.pos == 0)
                    BufferSlice.at(tok_buf, @sizeOf(u32))
                else
                    BufferSlice.whole(tok_buf);
                const mtp_pos_start: usize = if (self.pos == 0) 0 else self.pos - 1;
                const mtp_mrope: MropeSpec = if (mm_opt) |mm| .{
                    .pos_thw = mm.mtp_pos_thw,
                    .interleaved = cfg.mrope_interleaved,
                    .section = cfg.mrope_section,
                } else .{};
                const mtp_rope_pos: usize = if (mm_opt != null)
                    mtp_pos_start
                else
                    qwen38.gdn_cpu.effectiveRopePos(mtp_pos_start, self.mrope_pos_offset);

                if (mm_opt) |mm| {
                    if (mm.mtp_img_slots) |mslots| {
                        try self.qwen4_kernels.encodeEmbedTileMultimodal(
                            &enc,
                            tok_slice,
                            mslots,
                            mm.img_embeds,
                            self.weights.embed_tokens.weightsSlice(),
                            self.weights.embed_tokens.scalesSlice(),
                            self.weights.embed_tokens.biasesSlice(),
                            BufferSlice.whole(&self.mtp_emb_buf.?),
                            m_mtp,
                            d,
                            1,
                        );
                    } else {
                        try self.qwen4_kernels.encodeEmbedTile(
                            &enc,
                            tok_slice,
                            self.weights.embed_tokens.weightsSlice(),
                            self.weights.embed_tokens.scalesSlice(),
                            self.weights.embed_tokens.biasesSlice(),
                            BufferSlice.whole(&self.mtp_emb_buf.?),
                            m_mtp,
                            d,
                            1,
                        );
                    }
                } else {
                    try self.qwen4_kernels.encodeEmbedTile(
                        &enc,
                        tok_slice,
                        self.weights.embed_tokens.weightsSlice(),
                        self.weights.embed_tokens.scalesSlice(),
                        self.weights.embed_tokens.biasesSlice(),
                        BufferSlice.whole(&self.mtp_emb_buf.?),
                        m_mtp,
                        d,
                        1,
                    );
                }
                enc.memoryBarrier();
                try self.qwen4_kernels.encodeGroupRmsNormBf16(
                    &enc,
                    BufferSlice.whole(&self.mtp_emb_buf.?),
                    BufferSlice.whole(&mtp.pre_fc_norm_embedding),
                    BufferSlice.whole(&self.mtp_norm_emb.?),
                    m_mtp,
                    1,
                    d,
                    cfg.rms_norm_eps,
                );
                try self.qwen4_kernels.encodeGroupRmsNormBf16(
                    &enc,
                    BufferSlice.whole(&self.mtp_in_hyper.?),
                    BufferSlice.whole(&mtp.pre_fc_norm_hidden),
                    BufferSlice.whole(&self.hc_normed),
                    m_mtp,
                    hc,
                    d,
                    cfg.rms_norm_eps,
                );
                enc.memoryBarrier();
                try self.encodeMtpProjAndKvOnly(&enc, mtp, qsa_st, m_mtp, mtp_pos_start, mtp_rope_pos, mtp_mrope);
                self.mtp_pos = mtp_pos_start + m_mtp;
            }
            enc.end();
        }

        // 2-deep async pipelined prefill + double-buffered Engram CPU/GPU overlap:
        // 1. Commit `cmd` immediately so GPU rolls straight from `prev` -> `cmd` with 0 ms bubble.
        // 2. Wait for `prev` (if any) so the alternate `(tok_buf, ple_emb)` slot is guaranteed free.
        // 3. Prefetch next chunk's PLE Engram rows on CPU into `altPleEmb()` while GPU runs `cmd`.
        // 4. For `async_submit`, keep `cmd` in flight and flip double-buffer slots immediately!
        try cmd.commit();
        try self.waitInFlightPrefill();
        if (cfg.has_ple) {
            if (next_ple_tokens) |ntoks| {
                const hist_len = cfg.ngram_size - 1;
                try self.preparePleInputSingle(ntoks, self.ple_prev[0..hist_len], true);
                self.ple_emb_idx ^= 1;
            }
        }
        if (async_submit) {
            self.in_flight_prefill_cmd = cmd;
            cmd_owned = false;
            self.in_flight_is_mtp_ingest = false;
            self.tok_buf_idx ^= 1;
        } else {
            _ = try cmd.wait(null, if (seq_len == 1) "qwen4_decode" else "qwen4_prefill");
        }
        self.last_hyper_override_row0 = false;
        self.verify_hyper_rows = if (save_mtp_hyper and !use_f16_hyper and all_logits and self.verify_pre_mixer_hyper != null) seq_len else 0;
        self.tap_last_rows = if (self.num_tap_layers > 0) seq_len else 0;
        self.pos += seq_len;
    }

    fn needsFinalLayerTap(self: *const Qwen4MetalSession) bool {
        if (self.num_tap_layers == 0 or !self.tap_next_layer_hc) return false;
        const last_li = self.weights.config.num_hidden_layers - 1;
        for (0..self.num_tap_layers) |ti| {
            if (self.tap_layers[ti] == last_li) return true;
        }
        return false;
    }

    fn encodeFinalLayerTapIfNeeded(self: *const Qwen4MetalSession, enc: *ComputeEncoder, seq_len: usize) MetalError!void {
        if (self.num_tap_layers == 0 or !self.tap_next_layer_hc) return;
        const tb = &(self.tap_hidden_buf orelse return);
        const last_li = self.weights.config.num_hidden_layers - 1;
        for (0..self.num_tap_layers) |ti| {
            if (self.tap_layers[ti] == last_li) {
                try self.qwen38_kernels.encodeTapHiddenCopy(
                    enc,
                    BufferSlice.whole(&self.mixed_buf),
                    BufferSlice.whole(tb),
                    seq_len,
                    self.weights.config.hidden_size,
                    self.num_tap_layers,
                    ti,
                    0,
                );
            }
        }
    }

    const Projection = enum { f32_rotated, dual_fp16, fp16, w8a8 };

    fn projection(self: *const Qwen4MetalSession, m: usize) Projection {
        if (m <= Int8KernelLib.hint8_small_m_route_max) return .f32_rotated;
        if (m <= Int8KernelLib.dual_fp16_max_m) {
            if (self.weights.config.hidden_size >= 512 and self.int8_kernels.hasDualFp16Nax() and
                self.int8_kernels.hasDualFp16NaxStacked4()) return .dual_fp16;
            return .f32_rotated;
        }
        if (m <= 16 and self.weights.config.hidden_size >= 512 and
            self.int8_kernels.hasFp16PcNax()) return .fp16;
        return if (self.int8_kernels.hasW8A8PcStacked()) .w8a8 else .f32_rotated;
    }

    inline fn useW8A8Nax(self: *const Qwen4MetalSession, m: usize) bool {
        return self.projection(m) == .w8a8;
    }

    fn encodeHint8Prepare(
        self: *const Qwen4MetalSession,
        enc: *ComputeEncoder,
        x: BufferSlice,
        m: usize,
        k: usize,
    ) MetalError!void {
        const rot = BufferSlice.whole(&self.x_rot_buf);
        switch (self.projection(m)) {
            .dual_fp16 => try self.int8_kernels.encodeRotateHint8DualFp16(enc, x, rot, m, k, HINT8_SEED),
            .fp16 => try self.qwen4_kernels.encodeRotateHint8B256F16(enc, x, rot, m, k, HINT8_SEED),
            else => try self.encodeLinearPrepare(enc, x, m, k),
        }
    }

    // Fused GDN and attention epilogues produce either FP32 rotations or W8A8 directly.
    fn encodeLinearPrepare(
        self: *const Qwen4MetalSession,
        enc: *ComputeEncoder,
        x: BufferSlice,
        m: usize,
        k: usize,
    ) MetalError!void {
        if (self.useW8A8Nax(m)) {
            try self.int8_kernels.encodeFwhtQuantizeI8Pc(
                enc,
                x,
                BufferSlice.whole(&self.x_i8_buf),
                BufferSlice.whole(&self.x_scales_buf),
                m,
                k,
                HINT8_SEED,
            );
        } else {
            try self.int8_kernels.encodeRotateHint8B256(
                enc,
                x,
                BufferSlice.whole(&self.x_rot_buf),
                m,
                k,
                HINT8_SEED,
            );
        }
    }

    fn encodeHint8LinearPrepared(
        self: *const Qwen4MetalSession,
        enc: *ComputeEncoder,
        w: *const MetalHint8Weight,
        out: BufferSlice,
        m: usize,
    ) MetalError!void {
        if (self.useW8A8Nax(m)) {
            if (m >= 17 and m <= 47 and
                self.qwen4_kernels.matmul_i8_w8a8_nax_pc_m32_sk4_f32 != null and
                self.qwen4_kernels.matmul_i8_w8a8_nax_pc_m64_f32 != null)
            {
                try self.qwen4_kernels.encodeMatmulI8W8A8NaxM64F32(
                    enc,
                    BufferSlice.whole(&self.x_i8_buf),
                    BufferSlice.whole(&self.x_scales_buf),
                    w.weightsSlice(),
                    w.scalesSlice(),
                    out,
                    m,
                    w.rows_per_expert,
                    w.cols,
                );
                return;
            }
            try self.int8_kernels.encodeMatmulI8W8A8Pc(
                enc,
                BufferSlice.whole(&self.x_i8_buf),
                BufferSlice.whole(&self.x_scales_buf),
                w.weightsSlice(),
                w.scalesSlice(),
                null,
                out,
                m,
                w.rows_per_expert,
                w.cols,
            );
        } else {
            try self.int8_kernels.encodeGemvHint8PcPreRotated(
                enc,
                BufferSlice.whole(&self.x_rot_buf),
                w.weightsSlice(),
                w.scalesSlice(),
                null,
                out,
                m,
                w.rows_per_expert,
                w.cols,
            );
        }
    }

    fn encodeHint8Linear(
        self: *const Qwen4MetalSession,
        enc: *ComputeEncoder,
        w: *const MetalHint8Weight,
        x: BufferSlice,
        out: BufferSlice,
        m: usize,
    ) MetalError!void {
        try self.encodeHint8Prepare(enc, x, m, w.cols);
        enc.memoryBarrier();
        const rot = BufferSlice.whole(&self.x_rot_buf);
        switch (self.projection(m)) {
            .dual_fp16 => try self.int8_kernels.encodeMatmulI8DualFp16Pc(enc, rot, w.weightsSlice(), w.scalesSlice(), null, out, m, w.rows_per_expert, w.cols),
            .fp16 => try self.int8_kernels.encodeMatmulI8Fp16Pc(enc, rot, w.weightsSlice(), w.scalesSlice(), out, m, w.rows_per_expert, w.cols),
            else => try self.encodeHint8LinearPrepared(enc, w, out, m),
        }
    }

    fn canUseLmHeadNax16x64(self: *const Qwen4MetalSession, lm: *const MetalHint8Weight, m: usize) bool {
        return (self.useW8A8Nax(m) or self.projection(m) == .dual_fp16) and
            m <= 64 and
            lm.rows_per_expert >= 4096 and
            (lm.rows_per_expert % 32) == 0 and
            (lm.cols % HINT8_BLOCK_SIZE) == 0;
    }

    fn encodeLmHeadHint8(
        self: *const Qwen4MetalSession,
        enc: *ComputeEncoder,
        lm: *const MetalHint8Weight,
        x: BufferSlice,
        out: BufferSlice,
        m: usize,
    ) MetalError!void {
        try self.encodeHint8Linear(enc, lm, x, out, m);
    }

    fn canUseFastCoarse2Argmax(self: *const Qwen4MetalSession, lm: *const MetalHint8Weight, m: usize) bool {
        if (!self.scfg.fast_coarse2_lm_head_argmax or m == 0 or m > 8) return false;
        if (self.coarse2_part_ids == null or self.coarse2_part_vals == null or
            self.coarse2_cand_ids == null or self.coarse2_rescore_vals == null or self.coarse2_x_c2_f16 == null) return false;
        if (self.weights.mtp_coarse_lm_head == null and (self.coarse2_target_w == null or self.coarse2_target_sb == null)) return false;
        if ((lm.cols % HINT8_BLOCK_SIZE) != 0 or lm.rows_per_expert < 64) return false;
        if (m >= 2 and self.qwen4_kernels.coarse2_lm_head_topk_stage1_nax_batch_f32 == null) return false;
        return true;
    }

    fn encodeFastCoarse2LmHeadArgmax(
        self: *const Qwen4MetalSession,
        enc: *ComputeEncoder,
        lm: *const MetalHint8Weight,
        x: BufferSlice,
        m: usize,
    ) MetalError!void {
        const cw = if (self.weights.mtp_coarse_lm_head) |*c| BufferSlice.whole(&c.coarse_w) else BufferSlice.whole(&self.coarse2_target_w.?);
        const csb = if (self.weights.mtp_coarse_lm_head) |*c| BufferSlice.whole(&c.coarse_sb) else BufferSlice.whole(&self.coarse2_target_sb.?);
        const k_cands: usize = @min(@as(usize, 64), lm.rows_per_expert);
        if (m == 1) {
            try self.qwen4_kernels.encodeCoarse2LmHeadArgmaxSingle(
                enc,
                x,
                BufferSlice.whole(&self.x_rot_buf),
                cw,
                csb,
                lm.weightsSlice(),
                lm.scalesSlice(),
                BufferSlice.whole(&self.coarse2_part_ids.?),
                BufferSlice.whole(&self.coarse2_part_vals.?),
                BufferSlice.whole(&self.coarse2_cand_ids.?),
                BufferSlice.whole(&self.coarse2_rescore_vals.?),
                BufferSlice.whole(&self.argmax_buf),
                lm.rows_per_expert,
                lm.cols,
                k_cands,
                true,
            );
        } else {
            try self.qwen4_kernels.encodeCoarse2LmHeadArgmaxNaxBatch(
                enc,
                x,
                BufferSlice.whole(&self.x_rot_buf),
                BufferSlice.whole(&self.coarse2_x_c2_f16.?),
                cw,
                csb,
                lm.weightsSlice(),
                lm.scalesSlice(),
                BufferSlice.whole(&self.coarse2_part_ids.?),
                BufferSlice.whole(&self.coarse2_part_vals.?),
                BufferSlice.whole(&self.coarse2_cand_ids.?),
                BufferSlice.whole(&self.coarse2_rescore_vals.?),
                BufferSlice.whole(&self.argmax_buf),
                m,
                lm.rows_per_expert,
                lm.cols,
                k_cands,
            );
        }
    }

    fn encodeLmHeadArgmaxHint8(
        self: *const Qwen4MetalSession,
        enc: *ComputeEncoder,
        lm: *const MetalHint8Weight,
        x: BufferSlice,
        m: usize,
    ) MetalError!void {
        if (self.canUseFastCoarse2Argmax(lm, m)) {
            try self.encodeFastCoarse2LmHeadArgmax(enc, lm, x, m);
            return;
        }
        const scratch = &self.verify_logits_buf.?;
        const use_m32_lm = m >= 17 and m <= 32 and (lm.rows_per_expert % 32) == 0 and
            self.qwen4_kernels.lm_head_argmax_w8a8_nax_m32_sk4_f32 != null;
        const use_m64_lm = m >= 33 and m <= 64 and (lm.rows_per_expert % 64) == 0 and
            self.qwen4_kernels.lm_head_argmax_w8a8_nax_m64_f32 != null;
        const use_w2_lm = use_m32_lm or use_m64_lm;
        const tile_div: usize = if (use_m64_lm) 64 else 32;
        const num_tiles = (lm.rows_per_expert + tile_div - 1) / tile_div;
        const vals_bytes = std.mem.alignForward(usize, m * num_tiles * @sizeOf(f32), 256);
        const ids_bytes = m * num_tiles * @sizeOf(u32);
        if (m >= 3 and m <= 8 and self.canUseLmHeadNax16x64(lm, m) and
            self.qwen4_kernels.lm_head_argmax_splitk_dualfp16_nax_16x32_f32 != null and
            vals_bytes + ids_bytes <= scratch.logical_bytes)
        {
            // Exact Dual-FP16 (hi+lo) 8-SG Split-K NAX lm_head + argmax: FP32-grade precision, zero W8A8 argmax drift!
            try self.qwen4_kernels.encodeRotateHint8B256DualFp16(
                enc,
                x,
                BufferSlice.whole(&self.x_rot_buf),
                m,
                lm.cols,
                HINT8_SEED,
            );
            enc.memoryBarrier();
            try self.qwen4_kernels.encodeLmHeadArgmaxSplitKDualFp16Nax16x32(
                enc,
                BufferSlice.whole(&self.x_rot_buf),
                lm.weightsSlice(),
                lm.scalesSlice(),
                BufferSlice.at(scratch, 0),
                BufferSlice.at(scratch, vals_bytes),
                BufferSlice.whole(&self.argmax_buf),
                m,
                lm.rows_per_expert,
                lm.cols,
            );
            return;
        }
        if (self.useW8A8Nax(m) and self.canUseLmHeadNax16x64(lm, m) and
            (use_w2_lm or (m <= 47 and self.qwen4_kernels.lm_head_argmax_splitk_w8a8_nax_16x32_f32 != null)) and
            vals_bytes + ids_bytes <= scratch.logical_bytes)
        {
            try self.int8_kernels.encodeFwhtQuantizeI8Pc(
                enc,
                x,
                BufferSlice.whole(&self.x_i8_buf),
                BufferSlice.whole(&self.x_scales_buf),
                m,
                lm.cols,
                HINT8_SEED,
            );
            enc.memoryBarrier();
            if (use_w2_lm) {
                try self.qwen4_kernels.encodeLmHeadArgmaxW8A8NaxM64(
                    enc,
                    BufferSlice.whole(&self.x_i8_buf),
                    BufferSlice.whole(&self.x_scales_buf),
                    lm.weightsSlice(),
                    lm.scalesSlice(),
                    BufferSlice.at(scratch, 0),
                    BufferSlice.at(scratch, vals_bytes),
                    BufferSlice.whole(&self.argmax_buf),
                    m,
                    lm.rows_per_expert,
                    lm.cols,
                );
            } else {
                try self.qwen4_kernels.encodeLmHeadArgmaxSplitKW8A8Nax16x32(
                    enc,
                    BufferSlice.whole(&self.x_i8_buf),
                    BufferSlice.whole(&self.x_scales_buf),
                    lm.weightsSlice(),
                    lm.scalesSlice(),
                    BufferSlice.at(scratch, 0),
                    BufferSlice.at(scratch, vals_bytes),
                    BufferSlice.whole(&self.argmax_buf),
                    m,
                    lm.rows_per_expert,
                    lm.cols,
                );
            }
            return;
        }
        try self.encodeHint8Linear(enc, lm, x, BufferSlice.whole(scratch), m);
        enc.memoryBarrier();
        try self.qwen4_kernels.encodeArgmaxSplitVF32(
            enc,
            BufferSlice.whole(scratch),
            BufferSlice.whole(&self.argmax_part_vals),
            BufferSlice.whole(&self.argmax_part_ids),
            BufferSlice.whole(&self.argmax_buf),
            lm.rows_per_expert,
            m,
        );
    }

    fn encodeHint8LinearSmallM(
        self: *const Qwen4MetalSession,
        enc: *ComputeEncoder,
        w: *const MetalHint8Weight,
        x: BufferSlice,
        out: BufferSlice,
        m: usize,
    ) MetalError!void {
        try self.int8_kernels.encodeRotateHint8B256(enc, x, BufferSlice.whole(&self.x_rot_buf), m, w.cols, HINT8_SEED);
        enc.memoryBarrier();
        try self.int8_kernels.encodeGemvHint8PcPreRotated(
            enc,
            BufferSlice.whole(&self.x_rot_buf),
            w.weightsSlice(),
            w.scalesSlice(),
            null,
            out,
            m,
            w.rows_per_expert,
            w.cols,
        );
    }

    fn encodeHint8StackedPrepared(
        self: *const Qwen4MetalSession,
        enc: *ComputeEncoder,
        bank: *const StackedHint8Bank,
        out0: BufferSlice,
        out1: ?BufferSlice,
        out2: ?BufferSlice,
        out3: ?BufferSlice,
        m: usize,
    ) MetalError!void {
        const rot = BufferSlice.whole(&self.x_rot_buf);
        switch (self.projection(m)) {
            .dual_fp16 => return self.int8_kernels.encodeMatmulI8DualFp16PcStacked4(
                enc,
                rot,
                bank.weightsSlice(),
                bank.scalesSlice(),
                out0,
                out1,
                out2,
                out3,
                m,
                bank.cols,
                bank.num_slices,
                bank.slice_rows,
                bank.scale_elem_offsets,
                false,
            ),
            .fp16 => return self.int8_kernels.encodeMatmulI8Fp16PcStacked4(
                enc,
                rot,
                bank.weightsSlice(),
                bank.scalesSlice(),
                out0,
                out1,
                out2,
                out3,
                m,
                bank.cols,
                bank.num_slices,
                bank.slice_rows,
                bank.scale_elem_offsets,
            ),
            else => {},
        }
        if (self.useW8A8Nax(m)) {
            if (try self.qwen4_kernels.encodeMatmulI8W8A8NaxStacked4Wave2(
                enc,
                BufferSlice.whole(&self.x_i8_buf),
                BufferSlice.whole(&self.x_scales_buf),
                bank.weightsSlice(),
                bank.scalesSlice(),
                out0,
                out1,
                out2,
                out3,
                m,
                bank.cols,
                bank.num_slices,
                bank.slice_rows,
                bank.scale_elem_offsets,
            )) {
                return;
            }
            try self.int8_kernels.encodeMatmulI8W8A8PcStacked4(
                enc,
                BufferSlice.whole(&self.x_i8_buf),
                BufferSlice.whole(&self.x_scales_buf),
                bank.weightsSlice(),
                bank.scalesSlice(),
                out0,
                out1,
                out2,
                out3,
                m,
                bank.cols,
                bank.num_slices,
                bank.slice_rows,
                bank.scale_elem_offsets,
                false,
            );
        } else {
            try self.int8_kernels.encodeGemvHint8PcPreRotatedStacked(
                enc,
                BufferSlice.whole(&self.x_rot_buf),
                bank.weightsSlice(),
                bank.scalesSlice(),
                out0,
                out1,
                out2,
                out3,
                m,
                bank.cols,
                bank.num_slices,
                bank.slice_rows,
                bank.scale_elem_offsets,
                false,
            );
        }
    }

    fn encodeHcForward(
        self: *const Qwen4MetalSession,
        enc: *ComputeEncoder,
        hc_w: *const MetalHcWeights,
        seq_len: usize,
        use_f16_hyper: bool,
    ) MetalError!void {
        return self.encodeHcForwardAt(enc, hc_w, BufferSlice.whole(&self.hyper_buf), seq_len, use_f16_hyper);
    }

    fn encodeHcForwardAt(
        self: *const Qwen4MetalSession,
        enc: *ComputeEncoder,
        hc_w: *const MetalHcWeights,
        hyper_slice: BufferSlice,
        seq_len: usize,
        use_f16_hyper: bool,
    ) MetalError!void {
        const cfg = &self.weights.config;

        if (!use_f16_hyper and seq_len == 1 and cfg.hc_lowrank == HINT8_BLOCK_SIZE) {
            // Fused M=1 HINT8 HC path: 3 dispatches + 3 barriers, 260-TG Split-K hc_down, uint4 hc_up_mix!
            try self.qwen4_kernels.encodeGroupRmsNormRotateH8Bf16(
                enc,
                hyper_slice,
                BufferSlice.whole(&hc_w.hc_norm),
                BufferSlice.whole(&self.hc_normed),
                BufferSlice.whole(&self.x_rot_buf),
                1,
                cfg.hc_count,
                cfg.hidden_size,
                cfg.rms_norm_eps,
            );
            enc.memoryBarrier();

            try self.qwen4_kernels.encodeHcDownActH8Mv(
                enc,
                BufferSlice.whole(&self.x_rot_buf),
                hc_w.down.weightsSlice(),
                hc_w.down.scalesSlice(),
                BufferSlice.whole(&self.hc_low),
                BufferSlice.whole(&self.hc_inject),
                hc_w.logical_down_rows,
                hc_w.down.rows_per_expert,
                cfg.hcDim(),
                cfg.hc_lowrank,
                cfg.hc_count,
                hc_w.use_combine,
            );
            enc.memoryBarrier();

            try self.qwen4_kernels.encodeHcUpMixH8Mv(
                enc,
                BufferSlice.whole(&self.hc_low),
                hc_w.up.weightsSlice(),
                hc_w.up.scalesSlice(),
                BufferSlice.whole(&self.hc_normed),
                BufferSlice.whole(&self.mixed_buf),
                cfg.hidden_size,
                cfg.hc_lowrank,
                cfg.hc_count,
            );
            enc.memoryBarrier();
            return;
        }

        const min_down_stride: usize = if (hc_w.use_combine) 320 else 256;
        const can_fuse_hc_down = (seq_len >= 9) and
            (cfg.hc_lowrank == HINT8_BLOCK_SIZE) and
            ((hc_w.down.cols % HINT8_BLOCK_SIZE) == 0) and
            ((hc_w.down.rows_per_expert % 64) == 0) and
            (hc_w.down.rows_per_expert >= min_down_stride) and
            (cfg.hc_count <= 64) and
            (self.qwen4_kernels.hc_down_act_fwht_i8_w8a8_nax != null);

        if (!use_f16_hyper and seq_len >= 2 and seq_len <= 8 and cfg.hc_lowrank == HINT8_BLOCK_SIZE and cfg.hcDim() >= 4096) {
            // Hybrid Small-M (M = 2..8) HINT8 HC path for speculative verify (`hc_dim >= 4096`, e.g. 8192):
            // - Norm: FP16 x_rot (`group_rmsnorm_rotate_h8_bf16_f16rot`)
            // - Down: 260-TG FP32-accum `hc_down_act_h8_smallm_f16in` (0.55-0.79 ms vs 1.33-1.65 ms f32!)
            // - Up+Mix: M=2 uses 1 KiB TG-SRAM `hc_up_mix_h8_m2`; M=3..8 uses `hc_low_fwht_i8_b256` ->
            //   `hc_up_mix_w8a8_nax_narrow` (constant 0.47 ms across M=3..8 -> 1.49-1.77 ms total vs 2.40 ms!)
            try self.qwen4_kernels.encodeGroupRmsNormRotateH8Bf16F16Rot(
                enc,
                hyper_slice,
                BufferSlice.whole(&hc_w.hc_norm),
                BufferSlice.whole(&self.hc_normed),
                BufferSlice.whole(&self.x_rot_buf),
                seq_len,
                cfg.hc_count,
                cfg.hidden_size,
                cfg.rms_norm_eps,
            );
            enc.memoryBarrier();

            try self.qwen4_kernels.encodeHcDownActH8SmallMF16In(
                enc,
                BufferSlice.whole(&self.x_rot_buf),
                hc_w.down.weightsSlice(),
                hc_w.down.scalesSlice(),
                BufferSlice.whole(&self.hc_low),
                BufferSlice.whole(&self.hc_inject),
                seq_len,
                hc_w.logical_down_rows,
                hc_w.down.rows_per_expert,
                cfg.hcDim(),
                cfg.hc_lowrank,
                cfg.hc_count,
                hc_w.use_combine,
            );
            enc.memoryBarrier();

            if (seq_len >= 3 and cfg.hc_count <= 4 and (cfg.hidden_size % 32) == 0 and
                self.qwen4_kernels.hc_up_mix_dualfp16_nax_narrow != null)
            {
                // Fused inline-FWHT + Dual-FP16 NAX hc_up_mix: eliminates 81 standalone FWHT launches + 81 global barriers!
                try self.qwen4_kernels.encodeHcUpMixDualFp16NaxNarrow(
                    enc,
                    BufferSlice.whole(&self.hc_low),
                    hc_w.up.weightsSlice(),
                    hc_w.up.scalesSlice(),
                    BufferSlice.whole(&self.hc_normed),
                    BufferSlice.whole(&self.mixed_buf),
                    seq_len,
                    cfg.hidden_size,
                    cfg.hc_count,
                    HINT8_SEED,
                );
            } else if (seq_len >= 3 and self.useW8A8Nax(seq_len) and self.qwen4_kernels.hc_up_mix_w8a8_nax_narrow != null) {
                try self.qwen4_kernels.encodeHcLowFwhtI8B256(
                    enc,
                    BufferSlice.whole(&self.hc_low),
                    BufferSlice.whole(&self.x_i8_buf),
                    BufferSlice.whole(&self.x_scales_buf),
                    seq_len,
                );
                enc.memoryBarrier();

                try self.qwen4_kernels.encodeHcUpMixW8A8NaxNarrow(
                    enc,
                    BufferSlice.whole(&self.x_i8_buf),
                    BufferSlice.whole(&self.x_scales_buf),
                    hc_w.up.weightsSlice(),
                    hc_w.up.scalesSlice(),
                    BufferSlice.whole(&self.hc_normed),
                    BufferSlice.whole(&self.mixed_buf),
                    seq_len,
                    cfg.hidden_size,
                    cfg.hc_count,
                );
            } else {
                try self.qwen4_kernels.encodeHcUpMixH8SmallM(
                    enc,
                    BufferSlice.whole(&self.hc_low),
                    hc_w.up.weightsSlice(),
                    hc_w.up.scalesSlice(),
                    BufferSlice.whole(&self.hc_normed),
                    BufferSlice.whole(&self.mixed_buf),
                    seq_len,
                    cfg.hidden_size,
                    cfg.hc_lowrank,
                    cfg.hc_count,
                );
            }
            enc.memoryBarrier();
            return;
        }

        // Prefill W8A8 NAX (or non-NAX fallback) HC path with 64-aligned `hc.down` (100% interior NAX tiles!)
        if (self.useW8A8Nax(seq_len)) {
            if (use_f16_hyper) {
                try self.qwen4_kernels.encodeGroupRmsNormFwhtI8Bf16F16(
                    enc,
                    hyper_slice,
                    BufferSlice.whole(&hc_w.hc_norm),
                    BufferSlice.whole(&self.hc_normed),
                    BufferSlice.whole(&self.x_i8_buf),
                    BufferSlice.whole(&self.x_scales_buf),
                    seq_len,
                    cfg.hc_count,
                    cfg.hidden_size,
                    cfg.rms_norm_eps,
                );
                enc.memoryBarrier();

                if (can_fuse_hc_down) {
                    // Fused `hc.down` NAX + `inv_hc` + `silu` + `hc_inject` + `FWHT-256` INT8 quantize (4 -> 3 dispatches, 0-ULP bit-exact!)
                    // Uses non-aliasing `hc_low` (i8) + `hc_down` (scales) scratch so `x_i8_buf` is never overwritten in-flight.
                    if (seq_len > 1024 and self.qwen4_kernels.hc_down_act_fwht_i8_w8a8_nax_m32 != null) {
                        try self.qwen4_kernels.encodeHcDownActFwhtI8W8A8NaxM32(
                            enc,
                            BufferSlice.whole(&self.x_i8_buf),
                            BufferSlice.whole(&self.x_scales_buf),
                            hc_w.down.weightsSlice(),
                            hc_w.down.scalesSlice(),
                            BufferSlice.whole(&self.hc_low),
                            BufferSlice.whole(&self.hc_down),
                            BufferSlice.whole(&self.hc_inject),
                            seq_len,
                            hc_w.down.cols,
                            cfg.hc_count,
                            hc_w.down.rows_per_expert,
                            hc_w.use_combine,
                        );
                    } else {
                        try self.qwen4_kernels.encodeHcDownActFwhtI8W8A8Nax(
                            enc,
                            BufferSlice.whole(&self.x_i8_buf),
                            BufferSlice.whole(&self.x_scales_buf),
                            hc_w.down.weightsSlice(),
                            hc_w.down.scalesSlice(),
                            BufferSlice.whole(&self.hc_low),
                            BufferSlice.whole(&self.hc_down),
                            BufferSlice.whole(&self.hc_inject),
                            seq_len,
                            hc_w.down.cols,
                            cfg.hc_count,
                            hc_w.down.rows_per_expert,
                            hc_w.use_combine,
                        );
                    }
                    enc.memoryBarrier();

                    try self.qwen4_kernels.encodeHcUpMixW8A8NaxF16Norm(
                        enc,
                        BufferSlice.whole(&self.hc_low),
                        BufferSlice.whole(&self.hc_down),
                        hc_w.up.weightsSlice(),
                        hc_w.up.scalesSlice(),
                        BufferSlice.whole(&self.hc_normed),
                        BufferSlice.whole(&self.mixed_buf),
                        seq_len,
                        cfg.hidden_size,
                        cfg.hc_count,
                    );
                    enc.memoryBarrier();
                    return;
                }

                try self.encodeHint8LinearPrepared(enc, &hc_w.down, BufferSlice.whole(&self.hc_down), seq_len);
                enc.memoryBarrier();

                try self.qwen4_kernels.encodeHcDownActFwhtI8B256(
                    enc,
                    BufferSlice.whole(&self.hc_down),
                    BufferSlice.whole(&self.x_i8_buf),
                    BufferSlice.whole(&self.x_scales_buf),
                    BufferSlice.whole(&self.hc_inject),
                    seq_len,
                    cfg.hc_count,
                    hc_w.use_combine,
                    hc_w.down.rows_per_expert,
                );
                enc.memoryBarrier();

                try self.qwen4_kernels.encodeHcUpMixW8A8NaxF16Norm(
                    enc,
                    BufferSlice.whole(&self.x_i8_buf),
                    BufferSlice.whole(&self.x_scales_buf),
                    hc_w.up.weightsSlice(),
                    hc_w.up.scalesSlice(),
                    BufferSlice.whole(&self.hc_normed),
                    BufferSlice.whole(&self.mixed_buf),
                    seq_len,
                    cfg.hidden_size,
                    cfg.hc_count,
                );
                enc.memoryBarrier();
                return;
            }

            try self.qwen4_kernels.encodeGroupRmsNormFwhtI8Bf16(
                enc,
                hyper_slice,
                BufferSlice.whole(&hc_w.hc_norm),
                BufferSlice.whole(&self.hc_normed),
                BufferSlice.whole(&self.x_i8_buf),
                BufferSlice.whole(&self.x_scales_buf),
                seq_len,
                cfg.hc_count,
                cfg.hidden_size,
                cfg.rms_norm_eps,
            );
            enc.memoryBarrier();

            if (can_fuse_hc_down and ((seq_len >= 64 and (cfg.hidden_size % 64) == 0 and self.qwen4_kernels.hc_up_mix_w8a8_nax != null) or
                (seq_len < 64 and (cfg.hidden_size % 32) == 0 and self.qwen4_kernels.hc_up_mix_w8a8_nax_narrow != null)))
            {
                if (seq_len > 1024 and self.qwen4_kernels.hc_down_act_fwht_i8_w8a8_nax_m32 != null) {
                    try self.qwen4_kernels.encodeHcDownActFwhtI8W8A8NaxM32(
                        enc,
                        BufferSlice.whole(&self.x_i8_buf),
                        BufferSlice.whole(&self.x_scales_buf),
                        hc_w.down.weightsSlice(),
                        hc_w.down.scalesSlice(),
                        BufferSlice.whole(&self.hc_low),
                        BufferSlice.whole(&self.hc_down),
                        BufferSlice.whole(&self.hc_inject),
                        seq_len,
                        hc_w.down.cols,
                        cfg.hc_count,
                        hc_w.down.rows_per_expert,
                        hc_w.use_combine,
                    );
                } else {
                    try self.qwen4_kernels.encodeHcDownActFwhtI8W8A8Nax(
                        enc,
                        BufferSlice.whole(&self.x_i8_buf),
                        BufferSlice.whole(&self.x_scales_buf),
                        hc_w.down.weightsSlice(),
                        hc_w.down.scalesSlice(),
                        BufferSlice.whole(&self.hc_low),
                        BufferSlice.whole(&self.hc_down),
                        BufferSlice.whole(&self.hc_inject),
                        seq_len,
                        hc_w.down.cols,
                        cfg.hc_count,
                        hc_w.down.rows_per_expert,
                        hc_w.use_combine,
                    );
                }
                enc.memoryBarrier();

                if (seq_len >= 64) {
                    try self.qwen4_kernels.encodeHcUpMixW8A8Nax(
                        enc,
                        BufferSlice.whole(&self.hc_low),
                        BufferSlice.whole(&self.hc_down),
                        hc_w.up.weightsSlice(),
                        hc_w.up.scalesSlice(),
                        BufferSlice.whole(&self.hc_normed),
                        BufferSlice.whole(&self.mixed_buf),
                        seq_len,
                        cfg.hidden_size,
                        cfg.hc_count,
                    );
                } else {
                    try self.qwen4_kernels.encodeHcUpMixW8A8NaxNarrow(
                        enc,
                        BufferSlice.whole(&self.hc_low),
                        BufferSlice.whole(&self.hc_down),
                        hc_w.up.weightsSlice(),
                        hc_w.up.scalesSlice(),
                        BufferSlice.whole(&self.hc_normed),
                        BufferSlice.whole(&self.mixed_buf),
                        seq_len,
                        cfg.hidden_size,
                        cfg.hc_count,
                    );
                }
                enc.memoryBarrier();
                return;
            }

            try self.encodeHint8LinearPrepared(enc, &hc_w.down, BufferSlice.whole(&self.hc_down), seq_len);
            enc.memoryBarrier();

            if (cfg.hc_lowrank == HINT8_BLOCK_SIZE) {
                // Fused `hc_down_act + FWHT-256 + i8 quant` -> zero `hc_low` R+W + kills 82 barriers!
                try self.qwen4_kernels.encodeHcDownActFwhtI8B256(
                    enc,
                    BufferSlice.whole(&self.hc_down),
                    BufferSlice.whole(&self.x_i8_buf),
                    BufferSlice.whole(&self.x_scales_buf),
                    BufferSlice.whole(&self.hc_inject),
                    seq_len,
                    cfg.hc_count,
                    hc_w.use_combine,
                    hc_w.down.rows_per_expert,
                );
                enc.memoryBarrier();

                if (seq_len >= 64 and (cfg.hidden_size % 64) == 0 and self.qwen4_kernels.hc_up_mix_w8a8_nax != null) {
                    // Fused `hc.up` W8A8 NAX + `sigmoid * hc_normed` + reduce -> kills 11 GB `hc_up` traffic!
                    try self.qwen4_kernels.encodeHcUpMixW8A8Nax(
                        enc,
                        BufferSlice.whole(&self.x_i8_buf),
                        BufferSlice.whole(&self.x_scales_buf),
                        hc_w.up.weightsSlice(),
                        hc_w.up.scalesSlice(),
                        BufferSlice.whole(&self.hc_normed),
                        BufferSlice.whole(&self.mixed_buf),
                        seq_len,
                        cfg.hidden_size,
                        cfg.hc_count,
                    );
                    enc.memoryBarrier();
                    return;
                }
                if ((cfg.hidden_size % 32) == 0 and self.qwen4_kernels.hc_up_mix_w8a8_nax_narrow != null) {
                    // Narrow (M = 5..63) fused `hc.up` W8A8 NAX (16x32) + `sigmoid * hc_normed` + reduce!
                    try self.qwen4_kernels.encodeHcUpMixW8A8NaxNarrow(
                        enc,
                        BufferSlice.whole(&self.x_i8_buf),
                        BufferSlice.whole(&self.x_scales_buf),
                        hc_w.up.weightsSlice(),
                        hc_w.up.scalesSlice(),
                        BufferSlice.whole(&self.hc_normed),
                        BufferSlice.whole(&self.mixed_buf),
                        seq_len,
                        cfg.hidden_size,
                        cfg.hc_count,
                    );
                    enc.memoryBarrier();
                    return;
                }

                try self.encodeHint8LinearPrepared(enc, &hc_w.up, BufferSlice.whole(&self.hc_up), seq_len);
                enc.memoryBarrier();
                try self.qwen4_kernels.encodeHcMixReduce(
                    enc,
                    BufferSlice.whole(&self.hc_normed),
                    BufferSlice.whole(&self.hc_up),
                    BufferSlice.whole(&self.mixed_buf),
                    seq_len,
                    cfg.hidden_size,
                    cfg.hc_count,
                );
                enc.memoryBarrier();
                return;
            }
        } else {
            try self.qwen4_kernels.encodeGroupRmsNormRotateH8Bf16(
                enc,
                hyper_slice,
                BufferSlice.whole(&hc_w.hc_norm),
                BufferSlice.whole(&self.hc_normed),
                BufferSlice.whole(&self.x_rot_buf),
                seq_len,
                cfg.hc_count,
                cfg.hidden_size,
                cfg.rms_norm_eps,
            );
            enc.memoryBarrier();

            try self.encodeHint8LinearPrepared(enc, &hc_w.down, BufferSlice.whole(&self.hc_down), seq_len);
            enc.memoryBarrier();
        }

        try self.qwen4_kernels.encodeHcDownAct(
            enc,
            BufferSlice.whole(&self.hc_down),
            BufferSlice.whole(&self.hc_low),
            BufferSlice.whole(&self.hc_inject),
            seq_len,
            cfg.hc_lowrank,
            cfg.hc_count,
            hc_w.use_combine,
            hc_w.down.rows_per_expert,
        );
        enc.memoryBarrier();

        try self.encodeHint8Linear(enc, &hc_w.up, BufferSlice.whole(&self.hc_low), BufferSlice.whole(&self.hc_up), seq_len);
        enc.memoryBarrier();

        try self.qwen4_kernels.encodeHcMixReduce(
            enc,
            BufferSlice.whole(&self.hc_normed),
            BufferSlice.whole(&self.hc_up),
            BufferSlice.whole(&self.mixed_buf),
            seq_len,
            cfg.hidden_size,
            cfg.hc_count,
        );
        enc.memoryBarrier();
    }

    fn encodePleLayer(
        self: *Qwen4MetalSession,
        enc: *ComputeEncoder,
        seq_len: usize,
        verify_mode: VerifyMode,
        verify_snap: ?*VerifySnapshot,
        use_f16_hyper: bool,
    ) MetalError!void {
        return self.encodePleLayerWithState(enc, seq_len, verify_mode, verify_snap, use_f16_hyper, self.curPleConv(), self.altPleConv(), &self.ple_active);
    }

    fn encodePleLayerWithState(
        self: *Qwen4MetalSession,
        enc: *ComputeEncoder,
        seq_len: usize,
        verify_mode: VerifyMode,
        verify_snap: ?*VerifySnapshot,
        use_f16_hyper: bool,
        ple_conv_cur: ?*Buffer,
        ple_conv_alt: ?*Buffer,
        ple_active_ptr: ?*u1,
    ) MetalError!void {
        const ple_w = &(self.weights.ple orelse return);
        const cfg = &self.weights.config;
        const d = cfg.hidden_size;
        const hc = cfg.hc_count;
        const hc_dim = cfg.hcDim();

        const emb = BufferSlice.whole(self.curPleEmb().?);
        if (use_f16_hyper) {
            try self.qwen4_kernels.encodeGroupRmsNormBf16F16In(
                enc,
                BufferSlice.whole(&self.hyper_buf),
                BufferSlice.whole(&ple_w.norm_query),
                BufferSlice.whole(&self.ple_query_norm.?),
                seq_len,
                hc,
                d,
                cfg.rms_norm_eps,
            );
        } else {
            try self.qwen4_kernels.encodeGroupRmsNormBf16(
                enc,
                BufferSlice.whole(&self.hyper_buf),
                BufferSlice.whole(&ple_w.norm_query),
                BufferSlice.whole(&self.ple_query_norm.?),
                seq_len,
                hc,
                d,
                cfg.rms_norm_eps,
            );
        }
        try self.encodePleEngramIfGpu(enc, seq_len);
        try self.encodeHint8Prepare(enc, emb, seq_len, cfg.ple_embed_dim);
        enc.memoryBarrier();

        // Single-dispatch Stacked HINT8 PLE `[key_proj; value_proj]`
        try self.encodeHint8StackedPrepared(
            enc,
            &ple_w.kv_bank,
            BufferSlice.whole(&self.ple_key_raw.?),
            BufferSlice.whole(&self.ple_value.?),
            null,
            null,
            seq_len,
        );
        enc.memoryBarrier();

        if (use_f16_hyper) {
            // Fused `norm_key + ple_gate + norm_conv` (-2 barriers, -768 MiB DRAM @ 8K!)
            try self.qwen4_kernels.encodePleNormKeyGateNormConvBf16(
                enc,
                BufferSlice.whole(&self.ple_key_raw.?),
                BufferSlice.whole(&ple_w.norm_key),
                BufferSlice.whole(&self.ple_query_norm.?),
                BufferSlice.whole(&self.ple_value.?),
                BufferSlice.whole(&ple_w.norm_conv),
                BufferSlice.whole(&self.ple_gated.?),
                BufferSlice.whole(&self.ple_conv_in.?),
                seq_len,
                hc,
                d,
                cfg.rms_norm_eps,
            );
            enc.memoryBarrier();
        } else {
            try self.qwen4_kernels.encodeGroupRmsNormBf16(
                enc,
                BufferSlice.whole(&self.ple_key_raw.?),
                BufferSlice.whole(&ple_w.norm_key),
                BufferSlice.whole(&self.ple_key_norm.?),
                seq_len,
                hc,
                d,
                cfg.rms_norm_eps,
            );
            enc.memoryBarrier();

            try self.qwen4_kernels.encodePleGate(
                enc,
                BufferSlice.whole(&self.ple_key_norm.?),
                BufferSlice.whole(&self.ple_query_norm.?),
                BufferSlice.whole(&self.ple_value.?),
                BufferSlice.whole(&self.ple_gated.?),
                seq_len,
                d,
                hc,
            );
            enc.memoryBarrier();

            try self.qwen4_kernels.encodeGroupRmsNormBf16(
                enc,
                BufferSlice.whole(&self.ple_gated.?),
                BufferSlice.whole(&ple_w.norm_conv),
                BufferSlice.whole(&self.ple_conv_in.?),
                seq_len,
                hc,
                d,
                cfg.rms_norm_eps,
            );
            enc.memoryBarrier();
        }

        switch (verify_mode) {
            .ping_pong_m2 => {
                try self.qwen4_kernels.encodePleDilatedConv1dAddM2PingPong(
                    enc,
                    BufferSlice.whole(&self.hyper_buf),
                    BufferSlice.whole(&self.ple_gated.?),
                    BufferSlice.whole(&self.ple_conv_in.?),
                    BufferSlice.whole(&ple_w.conv1d_weight),
                    BufferSlice.whole(ple_conv_cur.?),
                    BufferSlice.whole(ple_conv_alt.?),
                    hc_dim,
                    cfg.ple_conv_kernel_size,
                    cfg.ngram_size,
                );
            },
            .ping_pong_multi => {
                try self.qwen4_kernels.encodePleDilatedConv1dAddPingPong(
                    enc,
                    BufferSlice.whole(&self.hyper_buf),
                    BufferSlice.whole(&self.ple_gated.?),
                    BufferSlice.whole(&self.ple_conv_in.?),
                    BufferSlice.whole(&ple_w.conv1d_weight),
                    BufferSlice.whole(ple_conv_cur.?),
                    BufferSlice.whole(ple_conv_alt.?),
                    BufferSlice.whole(&verify_snap.?.capture_ple_conv_in.?),
                    seq_len,
                    hc_dim,
                    cfg.ple_conv_kernel_size,
                    cfg.ngram_size,
                );
            },
            .none => {
                if (use_f16_hyper) {
                    if (ple_conv_alt != null and ple_active_ptr != null) {
                        try self.qwen4_kernels.encodePleDilatedConv1dAddPrefillF16(
                            enc,
                            BufferSlice.whole(&self.hyper_buf),
                            BufferSlice.whole(&self.ple_gated.?),
                            BufferSlice.whole(&self.ple_conv_in.?),
                            BufferSlice.whole(&ple_w.conv1d_weight),
                            BufferSlice.whole(ple_conv_cur.?),
                            BufferSlice.whole(ple_conv_alt.?),
                            seq_len,
                            hc_dim,
                            cfg.ple_conv_kernel_size,
                            cfg.ngram_size,
                        );
                        ple_active_ptr.?.* ^= 1;
                    } else {
                        try self.qwen4_kernels.encodePleDilatedConv1dAddF16(
                            enc,
                            BufferSlice.whole(&self.hyper_buf),
                            BufferSlice.whole(&self.ple_gated.?),
                            BufferSlice.whole(&self.ple_conv_in.?),
                            BufferSlice.whole(&ple_w.conv1d_weight),
                            BufferSlice.whole(ple_conv_cur.?),
                            seq_len,
                            hc_dim,
                            cfg.ple_conv_kernel_size,
                            cfg.ngram_size,
                        );
                    }
                } else {
                    try self.qwen4_kernels.encodePleDilatedConv1dAdd(
                        enc,
                        BufferSlice.whole(&self.hyper_buf),
                        BufferSlice.whole(&self.ple_gated.?),
                        BufferSlice.whole(&self.ple_conv_in.?),
                        BufferSlice.whole(&ple_w.conv1d_weight),
                        BufferSlice.whole(ple_conv_cur.?),
                        seq_len,
                        hc_dim,
                        cfg.ple_conv_kernel_size,
                        cfg.ngram_size,
                    );
                }
            },
        }
        enc.memoryBarrier();
    }

    fn encodePleLayerBatch(
        self: *Qwen4MetalSession,
        enc: *ComputeEncoder,
        slot_indices: []const usize,
    ) MetalError!void {
        const ple_w = &(self.weights.ple orelse return);
        const cfg = &self.weights.config;
        const b_len = slot_indices.len;
        const d = cfg.hidden_size;
        const hc = cfg.hc_count;
        const hc_dim = cfg.hcDim();

        const emb = BufferSlice.whole(self.curPleEmb().?);
        try self.encodePleEngramIfGpu(enc, b_len);
        try self.encodeHint8Prepare(enc, emb, b_len, cfg.ple_embed_dim);
        try self.qwen4_kernels.encodeGroupRmsNormBf16(
            enc,
            BufferSlice.whole(&self.hyper_buf),
            BufferSlice.whole(&ple_w.norm_query),
            BufferSlice.whole(&self.ple_query_norm.?),
            b_len,
            hc,
            d,
            cfg.rms_norm_eps,
        );
        enc.memoryBarrier();

        try self.encodeHint8StackedPrepared(
            enc,
            &ple_w.kv_bank,
            BufferSlice.whole(&self.ple_key_raw.?),
            BufferSlice.whole(&self.ple_value.?),
            null,
            null,
            b_len,
        );
        enc.memoryBarrier();

        try self.qwen4_kernels.encodeGroupRmsNormBf16(
            enc,
            BufferSlice.whole(&self.ple_key_raw.?),
            BufferSlice.whole(&ple_w.norm_key),
            BufferSlice.whole(&self.ple_key_norm.?),
            b_len,
            hc,
            d,
            cfg.rms_norm_eps,
        );
        enc.memoryBarrier();

        try self.qwen4_kernels.encodePleGate(
            enc,
            BufferSlice.whole(&self.ple_key_norm.?),
            BufferSlice.whole(&self.ple_query_norm.?),
            BufferSlice.whole(&self.ple_value.?),
            BufferSlice.whole(&self.ple_gated.?),
            b_len,
            d,
            hc,
        );
        enc.memoryBarrier();

        try self.qwen4_kernels.encodeGroupRmsNormBf16(
            enc,
            BufferSlice.whole(&self.ple_gated.?),
            BufferSlice.whole(&ple_w.norm_conv),
            BufferSlice.whole(&self.ple_conv_in.?),
            b_len,
            hc,
            d,
            cfg.rms_norm_eps,
        );
        enc.memoryBarrier();

        const row_bytes: u64 = @as(u64, hc_dim) * @sizeOf(f32);
        for (slot_indices, 0..) |si, bi| {
            const slot = &self.batch_slots[si].?;
            const off = @as(u64, bi) * row_bytes;
            try self.qwen4_kernels.encodePleDilatedConv1dAdd(
                enc,
                BufferSlice.at(&self.hyper_buf, off),
                BufferSlice.at(&self.ple_gated.?, off),
                BufferSlice.at(&self.ple_conv_in.?, off),
                BufferSlice.whole(&ple_w.conv1d_weight),
                BufferSlice.whole(slot.curPleConv().?),
                1,
                hc_dim,
                cfg.ple_conv_kernel_size,
                cfg.ngram_size,
            );
        }
        enc.memoryBarrier();
    }

    fn encodePleLayerPacked(
        self: *Qwen4MetalSession,
        enc: *ComputeEncoder,
        slot_indices: []const usize,
        row_off: []const usize,
        lens: []const usize,
        total_m: usize,
        use_f16_hyper: bool,
    ) MetalError!void {
        const ple_w = &(self.weights.ple orelse return);
        const cfg = &self.weights.config;
        const d = cfg.hidden_size;
        const hc = cfg.hc_count;
        const hc_dim = cfg.hcDim();

        const emb = BufferSlice.whole(self.curPleEmb().?);
        if (use_f16_hyper) {
            try self.qwen4_kernels.encodeGroupRmsNormBf16F16In(
                enc,
                BufferSlice.whole(&self.hyper_buf),
                BufferSlice.whole(&ple_w.norm_query),
                BufferSlice.whole(&self.ple_query_norm.?),
                total_m,
                hc,
                d,
                cfg.rms_norm_eps,
            );
        } else {
            try self.qwen4_kernels.encodeGroupRmsNormBf16(
                enc,
                BufferSlice.whole(&self.hyper_buf),
                BufferSlice.whole(&ple_w.norm_query),
                BufferSlice.whole(&self.ple_query_norm.?),
                total_m,
                hc,
                d,
                cfg.rms_norm_eps,
            );
        }
        try self.encodePleEngramIfGpu(enc, total_m);
        try self.encodeHint8Prepare(enc, emb, total_m, cfg.ple_embed_dim);
        enc.memoryBarrier();

        try self.encodeHint8StackedPrepared(
            enc,
            &ple_w.kv_bank,
            BufferSlice.whole(&self.ple_key_raw.?),
            BufferSlice.whole(&self.ple_value.?),
            null,
            null,
            total_m,
        );
        enc.memoryBarrier();

        if (use_f16_hyper) {
            try self.qwen4_kernels.encodePleNormKeyGateNormConvBf16(
                enc,
                BufferSlice.whole(&self.ple_key_raw.?),
                BufferSlice.whole(&ple_w.norm_key),
                BufferSlice.whole(&self.ple_query_norm.?),
                BufferSlice.whole(&self.ple_value.?),
                BufferSlice.whole(&ple_w.norm_conv),
                BufferSlice.whole(&self.ple_gated.?),
                BufferSlice.whole(&self.ple_conv_in.?),
                total_m,
                hc,
                d,
                cfg.rms_norm_eps,
            );
            enc.memoryBarrier();
        } else {
            try self.qwen4_kernels.encodeGroupRmsNormBf16(
                enc,
                BufferSlice.whole(&self.ple_key_raw.?),
                BufferSlice.whole(&ple_w.norm_key),
                BufferSlice.whole(&self.ple_key_norm.?),
                total_m,
                hc,
                d,
                cfg.rms_norm_eps,
            );
            enc.memoryBarrier();

            try self.qwen4_kernels.encodePleGate(
                enc,
                BufferSlice.whole(&self.ple_key_norm.?),
                BufferSlice.whole(&self.ple_query_norm.?),
                BufferSlice.whole(&self.ple_value.?),
                BufferSlice.whole(&self.ple_gated.?),
                total_m,
                d,
                hc,
            );
            enc.memoryBarrier();

            try self.qwen4_kernels.encodeGroupRmsNormBf16(
                enc,
                BufferSlice.whole(&self.ple_gated.?),
                BufferSlice.whole(&ple_w.norm_conv),
                BufferSlice.whole(&self.ple_conv_in.?),
                total_m,
                hc,
                d,
                cfg.rms_norm_eps,
            );
            enc.memoryBarrier();
        }

        const row_bytes: u64 = @as(u64, hc_dim) * @sizeOf(f32);
        const row_bytes_f16: u64 = @as(u64, hc_dim) * @sizeOf(f16);
        for (slot_indices, 0..) |si, bi| {
            const slot = &self.batch_slots[si].?;
            const off_f32 = @as(u64, @intCast(row_off[bi])) * row_bytes;
            if (use_f16_hyper) {
                const off_f16 = @as(u64, @intCast(row_off[bi])) * row_bytes_f16;
                if (slot.altPleConv()) |alt_ple| {
                    try self.qwen4_kernels.encodePleDilatedConv1dAddPrefillF16(
                        enc,
                        BufferSlice.at(&self.hyper_buf, off_f16),
                        BufferSlice.at(&self.ple_gated.?, off_f32),
                        BufferSlice.at(&self.ple_conv_in.?, off_f32),
                        BufferSlice.whole(&ple_w.conv1d_weight),
                        BufferSlice.whole(slot.curPleConv().?),
                        BufferSlice.whole(alt_ple),
                        lens[bi],
                        hc_dim,
                        cfg.ple_conv_kernel_size,
                        cfg.ngram_size,
                    );
                    slot.ple_active ^= 1;
                } else {
                    try self.qwen4_kernels.encodePleDilatedConv1dAddF16(
                        enc,
                        BufferSlice.at(&self.hyper_buf, off_f16),
                        BufferSlice.at(&self.ple_gated.?, off_f32),
                        BufferSlice.at(&self.ple_conv_in.?, off_f32),
                        BufferSlice.whole(&ple_w.conv1d_weight),
                        BufferSlice.whole(slot.curPleConv().?),
                        lens[bi],
                        hc_dim,
                        cfg.ple_conv_kernel_size,
                        cfg.ngram_size,
                    );
                }
            } else {
                try self.qwen4_kernels.encodePleDilatedConv1dAdd(
                    enc,
                    BufferSlice.at(&self.hyper_buf, off_f32),
                    BufferSlice.at(&self.ple_gated.?, off_f32),
                    BufferSlice.at(&self.ple_conv_in.?, off_f32),
                    BufferSlice.whole(&ple_w.conv1d_weight),
                    BufferSlice.whole(slot.curPleConv().?),
                    lens[bi],
                    hc_dim,
                    cfg.ple_conv_kernel_size,
                    cfg.ngram_size,
                );
            }
        }
        enc.memoryBarrier();
    }

    fn encodePleLayerPackedVerify(
        self: *Qwen4MetalSession,
        enc: *ComputeEncoder,
        slot_indices: []const usize,
        row_off: []const usize,
        lens: []const usize,
        slot_ping_pong: []const bool,
        total_m: usize,
    ) MetalError!void {
        const ple_w = &(self.weights.ple orelse return);
        const cfg = &self.weights.config;
        const d = cfg.hidden_size;
        const hc = cfg.hc_count;
        const hc_dim = cfg.hcDim();

        const emb = BufferSlice.whole(self.curPleEmb().?);
        try self.encodePleEngramIfGpu(enc, total_m);
        try self.encodeHint8Prepare(enc, emb, total_m, cfg.ple_embed_dim);
        try self.qwen4_kernels.encodeGroupRmsNormBf16(
            enc,
            BufferSlice.whole(&self.hyper_buf),
            BufferSlice.whole(&ple_w.norm_query),
            BufferSlice.whole(&self.ple_query_norm.?),
            total_m,
            hc,
            d,
            cfg.rms_norm_eps,
        );
        enc.memoryBarrier();

        try self.encodeHint8StackedPrepared(
            enc,
            &ple_w.kv_bank,
            BufferSlice.whole(&self.ple_key_raw.?),
            BufferSlice.whole(&self.ple_value.?),
            null,
            null,
            total_m,
        );
        enc.memoryBarrier();

        try self.qwen4_kernels.encodeGroupRmsNormBf16(
            enc,
            BufferSlice.whole(&self.ple_key_raw.?),
            BufferSlice.whole(&ple_w.norm_key),
            BufferSlice.whole(&self.ple_key_norm.?),
            total_m,
            hc,
            d,
            cfg.rms_norm_eps,
        );
        enc.memoryBarrier();

        try self.qwen4_kernels.encodePleGate(
            enc,
            BufferSlice.whole(&self.ple_key_norm.?),
            BufferSlice.whole(&self.ple_query_norm.?),
            BufferSlice.whole(&self.ple_value.?),
            BufferSlice.whole(&self.ple_gated.?),
            total_m,
            d,
            hc,
        );
        enc.memoryBarrier();

        try self.qwen4_kernels.encodeGroupRmsNormBf16(
            enc,
            BufferSlice.whole(&self.ple_gated.?),
            BufferSlice.whole(&ple_w.norm_conv),
            BufferSlice.whole(&self.ple_conv_in.?),
            total_m,
            hc,
            d,
            cfg.rms_norm_eps,
        );
        enc.memoryBarrier();

        const row_bytes: u64 = @as(u64, hc_dim) * @sizeOf(f32);
        for (slot_indices, 0..) |si, bi| {
            const slot = &self.batch_slots[si].?;
            const off_f32 = @as(u64, @intCast(row_off[bi])) * row_bytes;
            if (slot_ping_pong[bi]) {
                try self.qwen4_kernels.encodePleDilatedConv1dAddPingPong(
                    enc,
                    BufferSlice.at(&self.hyper_buf, off_f32),
                    BufferSlice.at(&self.ple_gated.?, off_f32),
                    BufferSlice.at(&self.ple_conv_in.?, off_f32),
                    BufferSlice.whole(&ple_w.conv1d_weight),
                    BufferSlice.whole(slot.curPleConv().?),
                    BufferSlice.whole(slot.altPleConv().?),
                    BufferSlice.whole(&slot.verify_snap.?.capture_ple_conv_in.?),
                    lens[bi],
                    hc_dim,
                    cfg.ple_conv_kernel_size,
                    cfg.ngram_size,
                );
            } else {
                try self.qwen4_kernels.encodePleDilatedConv1dAdd(
                    enc,
                    BufferSlice.at(&self.hyper_buf, off_f32),
                    BufferSlice.at(&self.ple_gated.?, off_f32),
                    BufferSlice.at(&self.ple_conv_in.?, off_f32),
                    BufferSlice.whole(&ple_w.conv1d_weight),
                    BufferSlice.whole(slot.curPleConv().?),
                    lens[bi],
                    hc_dim,
                    cfg.ple_conv_kernel_size,
                    cfg.ngram_size,
                );
            }
        }
        enc.memoryBarrier();
    }

    fn encodeOutProjAndHcInject(
        self: *const Qwen4MetalSession,
        enc: *ComputeEncoder,
        src: BufferSlice,
        out_w: *const MetalHint8Weight,
        seq_len: usize,
        use_f16_hyper: bool,
    ) MetalError!void {
        const cfg = &self.weights.config;
        const d = cfg.hidden_size;
        const hc = cfg.hc_count;

        if (!use_f16_hyper and seq_len == 1) {
            try self.int8_kernels.encodeRotateHint8B256(enc, src, BufferSlice.whole(&self.x_rot_buf), 1, out_w.cols, HINT8_SEED);
            enc.memoryBarrier();
            try self.qwen4_kernels.encodeH8MvHcInject(
                enc,
                BufferSlice.whole(&self.x_rot_buf),
                out_w.weightsSlice(),
                out_w.scalesSlice(),
                BufferSlice.whole(&self.hc_inject),
                BufferSlice.whole(&self.hyper_buf),
                out_w.rows_per_expert,
                out_w.cols,
                hc,
            );
            enc.memoryBarrier();
            return;
        }
        if (!use_f16_hyper and !self.useW8A8Nax(seq_len) and seq_len <= 8) {
            try self.int8_kernels.encodeRotateHint8B256(enc, src, BufferSlice.whole(&self.x_rot_buf), seq_len, out_w.cols, HINT8_SEED);
            enc.memoryBarrier();
            try self.qwen4_kernels.encodeH8SmallMHcInject(
                enc,
                BufferSlice.whole(&self.x_rot_buf),
                out_w.weightsSlice(),
                out_w.scalesSlice(),
                BufferSlice.whole(&self.hc_inject),
                BufferSlice.whole(&self.hyper_buf),
                seq_len,
                out_w.rows_per_expert,
                out_w.cols,
                hc,
            );
            enc.memoryBarrier();
            return;
        }
        if (!use_f16_hyper and self.useW8A8Nax(seq_len) and seq_len <= 64 and (out_w.rows_per_expert % 32) == 0 and
            self.qwen4_kernels.matmul_i8_w8a8_nax_pc_narrow_hc_inject_16x32 != null)
        {
            try self.int8_kernels.encodeFwhtQuantizeI8Pc(
                enc,
                src,
                BufferSlice.whole(&self.x_i8_buf),
                BufferSlice.whole(&self.x_scales_buf),
                seq_len,
                out_w.cols,
                HINT8_SEED,
            );
            enc.memoryBarrier();
            try self.qwen4_kernels.encodeMatmulI8W8A8NaxNarrowHcInject(
                enc,
                BufferSlice.whole(&self.x_i8_buf),
                BufferSlice.whole(&self.x_scales_buf),
                out_w.weightsSlice(),
                out_w.scalesSlice(),
                BufferSlice.whole(&self.hc_inject),
                BufferSlice.whole(&self.hyper_buf),
                seq_len,
                out_w.rows_per_expert,
                out_w.cols,
                hc,
            );
            enc.memoryBarrier();
            return;
        }

        if (use_f16_hyper and self.useW8A8Nax(seq_len) and
            self.qwen4_kernels.matmul_i8_w8a8_nax_pc_layouts_hc_inject_f16 != null)
        {
            try self.int8_kernels.encodeFwhtQuantizeI8Pc(
                enc,
                src,
                BufferSlice.whole(&self.x_i8_buf),
                BufferSlice.whole(&self.x_scales_buf),
                seq_len,
                out_w.cols,
                HINT8_SEED,
            );
            enc.memoryBarrier();
            try self.qwen4_kernels.encodeMatmulI8W8A8NaxLayoutsHcInjectF16(
                enc,
                BufferSlice.whole(&self.x_i8_buf),
                BufferSlice.whole(&self.x_scales_buf),
                out_w.weightsSlice(),
                out_w.scalesSlice(),
                BufferSlice.whole(&self.hc_inject),
                BufferSlice.whole(&self.hyper_buf),
                seq_len,
                out_w.rows_per_expert,
                out_w.cols,
                hc,
            );
            enc.memoryBarrier();
            return;
        }

        try self.encodeHint8Linear(enc, out_w, src, BufferSlice.whole(&self.sub_out), seq_len);
        enc.memoryBarrier();
        if (use_f16_hyper) {
            try self.qwen4_kernels.encodeHcInjectF16(
                enc,
                BufferSlice.whole(&self.hyper_buf),
                BufferSlice.whole(&self.sub_out),
                BufferSlice.whole(&self.hc_inject),
                seq_len,
                d,
                hc,
            );
        } else {
            try self.qwen4_kernels.encodeHcInject(
                enc,
                BufferSlice.whole(&self.hyper_buf),
                BufferSlice.whole(&self.sub_out),
                BufferSlice.whole(&self.hc_inject),
                seq_len,
                d,
                hc,
            );
        }
        enc.memoryBarrier();
    }

    fn encodeGdnNormGateOutProjAndHcInject(
        self: *const Qwen4MetalSession,
        enc: *ComputeEncoder,
        gw: *const MetalGdnWeights,
        seq_len: usize,
        gate_mode: u32,
    ) MetalError!void {
        const cfg = &self.weights.config;
        const d = cfg.hidden_size;
        const hc = cfg.hc_count;
        const val_dim = cfg.gdnValueDim();

        if (!self.useW8A8Nax(seq_len)) {
            try self.qwen4_kernels.encodeGdnNormGateRotateH8(
                enc,
                BufferSlice.whole(&self.gdn_out),
                BufferSlice.whole(&self.gdn_z),
                BufferSlice.whole(&gw.norm_weight),
                BufferSlice.whole(&self.x_rot_buf),
                seq_len,
                val_dim,
                gate_mode,
                cfg.rms_norm_eps,
            );
            enc.memoryBarrier();
            if (seq_len == 1) {
                try self.qwen4_kernels.encodeH8MvHcInject(
                    enc,
                    BufferSlice.whole(&self.x_rot_buf),
                    gw.out_proj.weightsSlice(),
                    gw.out_proj.scalesSlice(),
                    BufferSlice.whole(&self.hc_inject),
                    BufferSlice.whole(&self.hyper_buf),
                    gw.out_proj.rows_per_expert,
                    gw.out_proj.cols,
                    hc,
                );
                enc.memoryBarrier();
                return;
            }
            if (seq_len <= 8) {
                try self.qwen4_kernels.encodeH8SmallMHcInject(
                    enc,
                    BufferSlice.whole(&self.x_rot_buf),
                    gw.out_proj.weightsSlice(),
                    gw.out_proj.scalesSlice(),
                    BufferSlice.whole(&self.hc_inject),
                    BufferSlice.whole(&self.hyper_buf),
                    seq_len,
                    gw.out_proj.rows_per_expert,
                    gw.out_proj.cols,
                    hc,
                );
                enc.memoryBarrier();
                return;
            }
            try self.encodeHint8LinearPrepared(enc, &gw.out_proj, BufferSlice.whole(&self.sub_out), seq_len);
            enc.memoryBarrier();
            try self.qwen4_kernels.encodeHcInject(
                enc,
                BufferSlice.whole(&self.hyper_buf),
                BufferSlice.whole(&self.sub_out),
                BufferSlice.whole(&self.hc_inject),
                seq_len,
                d,
                hc,
            );
            enc.memoryBarrier();
            return;
        }

        try self.qwen4_kernels.encodeGdnNormGateFwhtI8Pc(
            enc,
            BufferSlice.whole(&self.gdn_out),
            BufferSlice.whole(&self.gdn_z),
            BufferSlice.whole(&gw.norm_weight),
            BufferSlice.whole(&self.x_i8_buf),
            BufferSlice.whole(&self.x_scales_buf),
            seq_len,
            val_dim,
            gate_mode,
            cfg.rms_norm_eps,
        );
        enc.memoryBarrier();
        if (seq_len <= 64 and (gw.out_proj.rows_per_expert % 32) == 0 and
            self.qwen4_kernels.matmul_i8_w8a8_nax_pc_narrow_hc_inject_16x32 != null)
        {
            try self.qwen4_kernels.encodeMatmulI8W8A8NaxNarrowHcInject(
                enc,
                BufferSlice.whole(&self.x_i8_buf),
                BufferSlice.whole(&self.x_scales_buf),
                gw.out_proj.weightsSlice(),
                gw.out_proj.scalesSlice(),
                BufferSlice.whole(&self.hc_inject),
                BufferSlice.whole(&self.hyper_buf),
                seq_len,
                gw.out_proj.rows_per_expert,
                gw.out_proj.cols,
                hc,
            );
            enc.memoryBarrier();
            return;
        }
        try self.encodeHint8LinearPrepared(enc, &gw.out_proj, BufferSlice.whole(&self.sub_out), seq_len);
        enc.memoryBarrier();
        try self.qwen4_kernels.encodeHcInject(
            enc,
            BufferSlice.whole(&self.hyper_buf),
            BufferSlice.whole(&self.sub_out),
            BufferSlice.whole(&self.hc_inject),
            seq_len,
            d,
            hc,
        );
        enc.memoryBarrier();
    }

    fn encodeDecoderLayer(
        self: *Qwen4MetalSession,
        enc: *ComputeEncoder,
        lw: *const MetalLayerWeights,
        st: *LayerState,
        layer_idx: ?usize,
        seq_len: usize,
        pos_offset: usize,
        rope_pos_offset: usize,
        mrope: MropeSpec,
        verify_snap: ?*VerifySnapshot,
        verify_mode: VerifyMode,
        use_f16_hyper: bool,
        fused_gdn_replay_acc: usize,
        fused_gdn_replay_slot: u1,
    ) MetalError!void {
        var view = LayerStateView.fromMain(st);
        return self.encodeDecoderLayerView(
            enc,
            lw,
            null,
            &view,
            layer_idx,
            seq_len,
            pos_offset,
            rope_pos_offset,
            mrope,
            verify_snap,
            verify_mode,
            use_f16_hyper,
            fused_gdn_replay_acc,
            fused_gdn_replay_slot,
        );
    }

    fn encodeQ4G64Linear(
        self: *const Qwen4MetalSession,
        enc: *ComputeEncoder,
        w: *const MetalQ4G64Weight,
        x: BufferSlice,
        out: BufferSlice,
        m: usize,
    ) MetalError!void {
        if (m > 8 and self.qwen4_kernels.hasQ4Nax()) {
            const x_f16_cap: usize = @intCast(self.x_i8_buf.logical_bytes / (w.cols * @sizeOf(f16)));
            const max_strip: usize = @max(@as(usize, 1), x_f16_cap);
            var off: usize = 0;
            while (off < m) {
                const strip = @min(max_strip, m - off);
                const x_sl = BufferSlice.at(x.buffer, x.offset + @as(u64, @intCast(off * w.cols * @sizeOf(f32))));
                const o_sl = BufferSlice.at(out.buffer, out.offset + @as(u64, @intCast(off * w.rows_per_expert * @sizeOf(f32))));
                try self.qwen4_kernels.encodeRotateHint8B256F16(enc, x_sl, BufferSlice.whole(&self.x_i8_buf), strip, w.cols, w.seed);
                enc.memoryBarrier();
                try self.qwen4_kernels.encodeMatmulQ4G64NaxF16InF32(
                    enc,
                    BufferSlice.whole(&self.x_i8_buf),
                    w.weightsSlice(),
                    w.sbSlice(),
                    o_sl,
                    strip,
                    w.rows_per_expert,
                    w.cols,
                );
                off += strip;
                if (off < m) enc.memoryBarrier();
            }
            return;
        }
        const x_rot_floats: usize = @intCast(self.x_rot_buf.logical_bytes / @sizeOf(f32));
        const max_strip: usize = @max(@as(usize, 1), x_rot_floats / w.cols);
        var off: usize = 0;
        while (off < m) {
            const strip = @min(max_strip, m - off);
            const x_sl = BufferSlice.at(x.buffer, x.offset + @as(u64, @intCast(off * w.cols * @sizeOf(f32))));
            const o_sl = BufferSlice.at(out.buffer, out.offset + @as(u64, @intCast(off * w.rows_per_expert * @sizeOf(f32))));
            try self.int8_kernels.encodeRotateHint8B256(enc, x_sl, BufferSlice.whole(&self.x_rot_buf), strip, w.cols, w.seed);
            enc.memoryBarrier();
            try self.qwen4_kernels.encodeGemvQ4G64F32(
                enc,
                BufferSlice.whole(&self.x_rot_buf),
                w.weightsSlice(),
                w.sbSlice(),
                o_sl,
                strip,
                w.rows_per_expert,
                w.cols,
            );
            off += strip;
            if (off < m) enc.memoryBarrier();
        }
    }

    fn encodeQ4G64Stacked4(
        self: *const Qwen4MetalSession,
        enc: *ComputeEncoder,
        bank: *const StackedQ4G64Bank,
        x: BufferSlice,
        out0: BufferSlice,
        out1: ?BufferSlice,
        out2: ?BufferSlice,
        out3: ?BufferSlice,
        m: usize,
    ) MetalError!void {
        if (m > 8 and self.qwen4_kernels.hasQ4Nax()) {
            const x_f16_cap: usize = @intCast(self.x_i8_buf.logical_bytes / (bank.cols * @sizeOf(f16)));
            const max_strip: usize = @max(@as(usize, 1), x_f16_cap);
            var off: usize = 0;
            while (off < m) {
                const strip = @min(max_strip, m - off);
                const x_sl = BufferSlice.at(x.buffer, x.offset + @as(u64, @intCast(off * bank.cols * @sizeOf(f32))));
                const o0 = BufferSlice.at(out0.buffer, out0.offset + @as(u64, @intCast(off * bank.slice_rows[0] * @sizeOf(f32))));
                const o1: ?BufferSlice = if (out1) |b| BufferSlice.at(b.buffer, b.offset + @as(u64, @intCast(off * bank.slice_rows[1] * @sizeOf(f32)))) else null;
                const o2: ?BufferSlice = if (out2) |b| BufferSlice.at(b.buffer, b.offset + @as(u64, @intCast(off * bank.slice_rows[2] * @sizeOf(f32)))) else null;
                const o3: ?BufferSlice = if (out3) |b| BufferSlice.at(b.buffer, b.offset + @as(u64, @intCast(off * bank.slice_rows[3] * @sizeOf(f32)))) else null;
                try self.qwen4_kernels.encodeRotateHint8B256F16(enc, x_sl, BufferSlice.whole(&self.x_i8_buf), strip, bank.cols, bank.seed);
                enc.memoryBarrier();
                try self.qwen4_kernels.encodeMatmulQ4G64Stacked4NaxF16InF32(
                    enc,
                    BufferSlice.whole(&self.x_i8_buf),
                    bank.weightsSlice(),
                    bank.sbSlice(),
                    o0,
                    o1,
                    o2,
                    o3,
                    strip,
                    bank.cols,
                    bank.num_slices,
                    bank.slice_rows,
                    bank.sb_elem_offsets,
                );
                off += strip;
                if (off < m) enc.memoryBarrier();
            }
            return;
        }
        const x_rot_floats: usize = @intCast(self.x_rot_buf.logical_bytes / @sizeOf(f32));
        const max_strip: usize = @max(@as(usize, 1), x_rot_floats / bank.cols);
        var off: usize = 0;
        while (off < m) {
            const strip = @min(max_strip, m - off);
            const x_sl = BufferSlice.at(x.buffer, x.offset + @as(u64, @intCast(off * bank.cols * @sizeOf(f32))));
            const o0 = BufferSlice.at(out0.buffer, out0.offset + @as(u64, @intCast(off * bank.slice_rows[0] * @sizeOf(f32))));
            const o1: ?BufferSlice = if (out1) |b| BufferSlice.at(b.buffer, b.offset + @as(u64, @intCast(off * bank.slice_rows[1] * @sizeOf(f32)))) else null;
            const o2: ?BufferSlice = if (out2) |b| BufferSlice.at(b.buffer, b.offset + @as(u64, @intCast(off * bank.slice_rows[2] * @sizeOf(f32)))) else null;
            const o3: ?BufferSlice = if (out3) |b| BufferSlice.at(b.buffer, b.offset + @as(u64, @intCast(off * bank.slice_rows[3] * @sizeOf(f32)))) else null;
            try self.int8_kernels.encodeRotateHint8B256(enc, x_sl, BufferSlice.whole(&self.x_rot_buf), strip, bank.cols, bank.seed);
            enc.memoryBarrier();
            try self.qwen4_kernels.encodeGemvQ4G64Stacked4F32(
                enc,
                BufferSlice.whole(&self.x_rot_buf),
                bank.weightsSlice(),
                bank.sbSlice(),
                o0,
                o1,
                o2,
                o3,
                strip,
                bank.cols,
                bank.num_slices,
                bank.slice_rows,
                bank.sb_elem_offsets,
            );
            off += strip;
            if (off < m) enc.memoryBarrier();
        }
    }

    fn encodeDecoderLayerView(
        self: *Qwen4MetalSession,
        enc: *ComputeEncoder,
        lw: ?*const MetalLayerWeights,
        q4_mtp: ?*const MetalMtpQ4Body,
        st: *LayerStateView,
        layer_idx: ?usize,
        seq_len: usize,
        pos_offset: usize,
        rope_pos_offset: usize,
        mrope: MropeSpec,
        verify_snap: ?*VerifySnapshot,
        verify_mode: VerifyMode,
        use_f16_hyper: bool,
        fused_gdn_replay_acc: usize,
        fused_gdn_replay_slot: u1,
    ) MetalError!void {
        const cfg = &self.weights.config;
        const d = cfg.hidden_size;
        const hc = cfg.hc_count;

        // 1. Attention hyper-connection
        if (q4_mtp) |q4| {
            try self.encodeHcQ4Forward(enc, &q4.attn_hc, seq_len);
        } else {
            try self.encodeHcForward(enc, &lw.?.attn_hc, seq_len, use_f16_hyper);
        }

        // Optional DFlash-2 hidden-state tap (runs concurrently with attention input prep, zero barrier!)
        if (self.num_tap_layers > 0) {
            if (layer_idx) |li| {
                if (self.tap_hidden_buf) |*tb| {
                    for (0..self.num_tap_layers) |ti| {
                        const match = if (self.tap_next_layer_hc)
                            (@as(usize, self.tap_layers[ti]) + 1 == li)
                        else
                            (@as(usize, self.tap_layers[ti]) == li);
                        if (match) {
                            try self.qwen38_kernels.encodeTapHiddenCopy(
                                enc,
                                BufferSlice.whole(&self.mixed_buf),
                                BufferSlice.whole(tb),
                                seq_len,
                                d,
                                self.num_tap_layers,
                                ti,
                                0,
                            );
                        }
                    }
                }
            }
        }

        // 2. GDN or QSA Full/Sparse Attention -> fused out_proj + HC inject
        const is_full_attn = (q4_mtp != null) or (lw.?.attn == .full_attention);
        if (!is_full_attn) {
            const gw = &lw.?.attn.linear_attention;
            {
                const gs = &st.linear_attention;
                try self.encodeHint8Prepare(enc, BufferSlice.whole(&self.mixed_buf), seq_len, d);
                enc.memoryBarrier();
                // Single-dispatch Stacked HINT8 GDN `[qkv; z; b; a]` (rotates ONCE in L2!)
                try self.encodeHint8StackedPrepared(
                    enc,
                    &gw.in_proj_bank,
                    BufferSlice.whole(&self.gdn_qkv),
                    BufferSlice.whole(&self.gdn_z),
                    BufferSlice.whole(&self.gdn_b),
                    BufferSlice.whole(&self.gdn_a),
                    seq_len,
                );
                enc.memoryBarrier();

                const gate_mode: u32 = if (cfg.output_gate_type == .sigmoid) 1 else 0;
                const can_fuse_gdn_hd128 = (cfg.linear_key_head_dim == 128 and cfg.linear_value_head_dim == 128 and cfg.linear_conv_kernel_dim == 4);
                const can_dvsplit_gdn_norm = can_fuse_gdn_hd128 and !use_f16_hyper and Qwen4KernelLib.canUseGdnNormGateFwhtI8Pc(cfg.gdnValueDim());
                var gdn_injected = false;
                if (verify_mode == .ping_pong_m2) {
                    if (can_dvsplit_gdn_norm) {
                        const rep_sk = if (fused_gdn_replay_acc > 0)
                            BufferSlice.whole(&self.verify_snap.?.capture_sk[fused_gdn_replay_slot][self.verify_snap.?.layer_to_gdn[layer_idx.?].?])
                        else
                            BufferSlice.whole(&self.gdn_out);
                        const rep_delta = if (fused_gdn_replay_acc > 0)
                            BufferSlice.whole(&self.verify_snap.?.capture_delta[fused_gdn_replay_slot][self.verify_snap.?.layer_to_gdn[layer_idx.?].?])
                        else
                            BufferSlice.whole(&self.gdn_out);
                        const rep_decay = if (fused_gdn_replay_acc > 0)
                            BufferSlice.whole(&self.verify_snap.?.capture_decay[fused_gdn_replay_slot][self.verify_snap.?.layer_to_gdn[layer_idx.?].?])
                        else
                            BufferSlice.whole(&self.gdn_out);
                        try self.qwen4_kernels.encodeGdnConvStepM2PingPongHd128(
                            enc,
                            BufferSlice.whole(&self.gdn_qkv),
                            BufferSlice.whole(&gw.conv1d_weight),
                            BufferSlice.whole(gs.cur_conv),
                            BufferSlice.whole(gs.next_conv1),
                            BufferSlice.whole(gs.next_conv2.?),
                            BufferSlice.whole(&self.gdn_a),
                            BufferSlice.whole(&self.gdn_b),
                            BufferSlice.whole(&gw.a_log),
                            BufferSlice.whole(&gw.dt_bias),
                            BufferSlice.whole(gs.cur_ssm),
                            BufferSlice.whole(gs.alt_ssm.?),
                            BufferSlice.whole(&self.gdn_out),
                            rep_sk,
                            rep_delta,
                            rep_decay,
                            fused_gdn_replay_acc,
                            cfg.linear_num_key_heads,
                            cfg.linear_num_value_heads,
                            cfg.rms_norm_eps,
                            gate_mode,
                        );
                        enc.memoryBarrier();
                        try self.encodeGdnNormGateOutProjAndHcInject(enc, gw, 2, gate_mode);
                        gdn_injected = true;
                    } else {
                        try self.qwen4_kernels.encodeGdnConv1dSiluM2PingPong(
                            enc,
                            BufferSlice.whole(&self.gdn_qkv),
                            BufferSlice.whole(&gw.conv1d_weight),
                            BufferSlice.whole(gs.cur_conv),
                            BufferSlice.whole(gs.next_conv1),
                            BufferSlice.whole(&self.gdn_qkv_conv),
                            cfg.gdnConvDim(),
                            cfg.linear_conv_kernel_dim,
                        );
                        enc.memoryBarrier();
                        try self.qwen4_kernels.encodeGdnStepM2PingPong(
                            enc,
                            BufferSlice.whole(&self.gdn_qkv_conv),
                            BufferSlice.whole(&self.gdn_z),
                            BufferSlice.whole(&self.gdn_a),
                            BufferSlice.whole(&self.gdn_b),
                            BufferSlice.whole(&gw.a_log),
                            BufferSlice.whole(&gw.dt_bias),
                            BufferSlice.whole(&gw.norm_weight),
                            BufferSlice.whole(gs.cur_ssm),
                            BufferSlice.whole(gs.alt_ssm.?),
                            BufferSlice.whole(&self.gdn_out),
                            cfg.linear_num_key_heads,
                            cfg.linear_num_value_heads,
                            cfg.linear_key_head_dim,
                            cfg.linear_value_head_dim,
                            cfg.rms_norm_eps,
                            gate_mode,
                        );
                    }
                } else if (verify_mode == .ping_pong_multi) {
                    const vs = verify_snap.?;
                    const gi = vs.layer_to_gdn[layer_idx.?].?;
                    const w_slot = vs.cap_active;
                    const r_slot = fused_gdn_replay_slot;
                    if (can_dvsplit_gdn_norm) {
                        try self.qwen4_kernels.encodeGdnConvStepMultiPingPongHd128WithReplay(
                            enc,
                            BufferSlice.whole(&self.gdn_qkv),
                            BufferSlice.whole(&gw.conv1d_weight),
                            BufferSlice.whole(gs.cur_conv),
                            BufferSlice.whole(gs.next_conv1),
                            BufferSlice.whole(&self.gdn_a),
                            BufferSlice.whole(&self.gdn_b),
                            BufferSlice.whole(&gw.a_log),
                            BufferSlice.whole(&gw.dt_bias),
                            BufferSlice.whole(gs.cur_ssm),
                            BufferSlice.whole(gs.alt_ssm.?),
                            BufferSlice.whole(&self.gdn_out),
                            BufferSlice.whole(&vs.capture_qkv_in[gi]),
                            BufferSlice.whole(&vs.capture_sk[w_slot][gi]),
                            BufferSlice.whole(&vs.capture_delta[w_slot][gi]),
                            BufferSlice.whole(&vs.capture_decay[w_slot][gi]),
                            BufferSlice.whole(&vs.capture_sk[r_slot][gi]),
                            BufferSlice.whole(&vs.capture_delta[r_slot][gi]),
                            BufferSlice.whole(&vs.capture_decay[r_slot][gi]),
                            fused_gdn_replay_acc,
                            seq_len,
                            cfg.linear_num_key_heads,
                            cfg.linear_num_value_heads,
                            cfg.rms_norm_eps,
                            gate_mode,
                        );
                        enc.memoryBarrier();
                        try self.encodeGdnNormGateOutProjAndHcInject(enc, gw, seq_len, gate_mode);
                        gdn_injected = true;
                    } else {
                        try self.qwen4_kernels.encodeGdnConv1dSiluMultiPingPong(
                            enc,
                            BufferSlice.whole(&self.gdn_qkv),
                            BufferSlice.whole(&gw.conv1d_weight),
                            BufferSlice.whole(gs.cur_conv),
                            BufferSlice.whole(gs.next_conv1),
                            BufferSlice.whole(&self.gdn_qkv_conv),
                            BufferSlice.whole(&vs.capture_qkv_in[gi]),
                            seq_len,
                            cfg.gdnConvDim(),
                            cfg.linear_conv_kernel_dim,
                        );
                        enc.memoryBarrier();
                        try self.qwen4_kernels.encodeGdnStepMultiPingPong(
                            enc,
                            BufferSlice.whole(&self.gdn_qkv_conv),
                            BufferSlice.whole(&self.gdn_z),
                            BufferSlice.whole(&self.gdn_a),
                            BufferSlice.whole(&self.gdn_b),
                            BufferSlice.whole(&gw.a_log),
                            BufferSlice.whole(&gw.dt_bias),
                            BufferSlice.whole(&gw.norm_weight),
                            BufferSlice.whole(gs.cur_ssm),
                            BufferSlice.whole(gs.alt_ssm.?),
                            BufferSlice.whole(&self.gdn_out),
                            BufferSlice.whole(&vs.capture_sk[w_slot][gi]),
                            BufferSlice.whole(&vs.capture_delta[w_slot][gi]),
                            BufferSlice.whole(&vs.capture_decay[w_slot][gi]),
                            seq_len,
                            cfg.linear_num_key_heads,
                            cfg.linear_num_value_heads,
                            cfg.linear_key_head_dim,
                            cfg.linear_value_head_dim,
                            cfg.rms_norm_eps,
                            gate_mode,
                        );
                    }
                } else if (seq_len == 1 and can_dvsplit_gdn_norm) {
                    // 128-TG dv-split 1-pass `s_reg[32]` M=1 GDN (100% 40-core saturation + optional fused SSM replay!)
                    // followed directly by fused RMSNorm + gate(z) + FWHT-256 + `out_proj` + HC inject!
                    const rep_sk = if (fused_gdn_replay_acc > 0)
                        BufferSlice.whole(&self.verify_snap.?.capture_sk[fused_gdn_replay_slot][self.verify_snap.?.layer_to_gdn[layer_idx.?].?])
                    else
                        BufferSlice.whole(&self.gdn_out);
                    const rep_delta = if (fused_gdn_replay_acc > 0)
                        BufferSlice.whole(&self.verify_snap.?.capture_delta[fused_gdn_replay_slot][self.verify_snap.?.layer_to_gdn[layer_idx.?].?])
                    else
                        BufferSlice.whole(&self.gdn_out);
                    const rep_decay = if (fused_gdn_replay_acc > 0)
                        BufferSlice.whole(&self.verify_snap.?.capture_decay[fused_gdn_replay_slot][self.verify_snap.?.layer_to_gdn[layer_idx.?].?])
                    else
                        BufferSlice.whole(&self.gdn_out);
                    try self.qwen4_kernels.encodeGdnConvStepM1Hd128DvSplit(
                        enc,
                        BufferSlice.whole(&self.gdn_qkv),
                        BufferSlice.whole(&gw.conv1d_weight),
                        BufferSlice.whole(gs.cur_conv),
                        BufferSlice.whole(gs.next_conv1),
                        BufferSlice.whole(&self.gdn_a),
                        BufferSlice.whole(&self.gdn_b),
                        BufferSlice.whole(&gw.a_log),
                        BufferSlice.whole(&gw.dt_bias),
                        BufferSlice.whole(gs.cur_ssm),
                        BufferSlice.whole(&self.gdn_out),
                        rep_sk,
                        rep_delta,
                        rep_decay,
                        fused_gdn_replay_acc,
                        cfg.linear_num_key_heads,
                        cfg.linear_num_value_heads,
                        cfg.rms_norm_eps,
                        gate_mode,
                    );
                    gs.advanceConv();
                    enc.memoryBarrier();
                    try self.encodeGdnNormGateOutProjAndHcInject(enc, gw, 1, gate_mode);
                    gdn_injected = true;
                } else if (seq_len == 1 and can_fuse_gdn_hd128) {
                    // Fused M=1 Conv1d(K=4)+SiLU + GDN Step (race-free curConv -> nextConv1, kills 30 barriers!)
                    try self.qwen4_kernels.encodeGdnConvStepM1Hd128(
                        enc,
                        BufferSlice.whole(&self.gdn_qkv),
                        BufferSlice.whole(&gw.conv1d_weight),
                        BufferSlice.whole(gs.cur_conv),
                        BufferSlice.whole(gs.next_conv1),
                        BufferSlice.whole(&self.gdn_z),
                        BufferSlice.whole(&self.gdn_a),
                        BufferSlice.whole(&self.gdn_b),
                        BufferSlice.whole(&gw.a_log),
                        BufferSlice.whole(&gw.dt_bias),
                        BufferSlice.whole(&gw.norm_weight),
                        BufferSlice.whole(gs.cur_ssm),
                        BufferSlice.whole(&self.gdn_out),
                        cfg.linear_num_key_heads,
                        cfg.linear_num_value_heads,
                        cfg.rms_norm_eps,
                        gate_mode,
                    );
                    gs.advanceConv();
                } else {
                    if (seq_len >= 16) {
                        try self.qwen4_kernels.encodeGdnConv1dSiluPrefillPingPong(
                            enc,
                            BufferSlice.whole(&self.gdn_qkv),
                            BufferSlice.whole(&gw.conv1d_weight),
                            BufferSlice.whole(gs.cur_conv),
                            BufferSlice.whole(gs.next_conv1),
                            BufferSlice.whole(&self.gdn_qkv_conv),
                            seq_len,
                            cfg.gdnConvDim(),
                            cfg.linear_conv_kernel_dim,
                        );
                        gs.advanceConv();
                    } else {
                        try self.qwen38_kernels.encodeGdnConv1dSilu(
                            enc,
                            BufferSlice.whole(&self.gdn_qkv),
                            BufferSlice.whole(&gw.conv1d_weight),
                            BufferSlice.whole(gs.cur_conv),
                            BufferSlice.whole(&self.gdn_qkv_conv),
                            seq_len,
                            cfg.gdnConvDim(),
                            cfg.linear_conv_kernel_dim,
                        );
                    }
                    enc.memoryBarrier();

                    const use_wy64 = self.scfg.use_wy64_prefill and seq_len >= 16 and
                        cfg.linear_key_head_dim == 128 and cfg.linear_value_head_dim == 128;
                    const use_gdn_f16_out = use_f16_hyper and use_wy64 and self.fast_kernels.has_nax and
                        seq_len > 64 and cfg.gdnValueDim() >= 1024 and self.useW8A8Nax(seq_len) and
                        self.int8_kernels.hasFwhtQuantizeI8PcF16() and
                        self.qwen4_kernels.matmul_i8_w8a8_nax_pc_layouts_hc_inject_f16 != null;
                    if (use_gdn_f16_out) {
                        try self.fast_kernels.encodeGdnPrefillWy64Hd128F16OutWithGate(
                            enc,
                            BufferSlice.whole(&self.gdn_qkv_conv),
                            BufferSlice.whole(&self.gdn_z),
                            BufferSlice.whole(&self.gdn_a),
                            BufferSlice.whole(&self.gdn_b),
                            BufferSlice.whole(&gw.a_log),
                            BufferSlice.whole(&gw.dt_bias),
                            BufferSlice.whole(&gw.norm_weight),
                            BufferSlice.whole(gs.cur_ssm),
                            BufferSlice.whole(&self.gdn_out),
                            seq_len,
                            cfg.linear_num_key_heads,
                            cfg.linear_num_value_heads,
                            cfg.rms_norm_eps,
                            gate_mode,
                        );
                        enc.memoryBarrier();
                        try self.int8_kernels.encodeFwhtQuantizeI8PcF16(
                            enc,
                            BufferSlice.whole(&self.gdn_out),
                            BufferSlice.whole(&self.x_i8_buf),
                            BufferSlice.whole(&self.x_scales_buf),
                            seq_len,
                            gw.out_proj.cols,
                            HINT8_SEED,
                        );
                        enc.memoryBarrier();
                        try self.qwen4_kernels.encodeMatmulI8W8A8NaxLayoutsHcInjectF16(
                            enc,
                            BufferSlice.whole(&self.x_i8_buf),
                            BufferSlice.whole(&self.x_scales_buf),
                            gw.out_proj.weightsSlice(),
                            gw.out_proj.scalesSlice(),
                            BufferSlice.whole(&self.hc_inject),
                            BufferSlice.whole(&self.hyper_buf),
                            seq_len,
                            gw.out_proj.rows_per_expert,
                            gw.out_proj.cols,
                            hc,
                        );
                        enc.memoryBarrier();
                        gdn_injected = true;
                    } else if (use_wy64) {
                        try self.fast_kernels.encodeGdnPrefillWy64Hd128F32WithGate(
                            enc,
                            BufferSlice.whole(&self.gdn_qkv_conv),
                            BufferSlice.whole(&self.gdn_z),
                            BufferSlice.whole(&self.gdn_a),
                            BufferSlice.whole(&self.gdn_b),
                            BufferSlice.whole(&gw.a_log),
                            BufferSlice.whole(&gw.dt_bias),
                            BufferSlice.whole(&gw.norm_weight),
                            BufferSlice.whole(gs.cur_ssm),
                            BufferSlice.whole(&self.gdn_out),
                            seq_len,
                            cfg.linear_num_key_heads,
                            cfg.linear_num_value_heads,
                            cfg.rms_norm_eps,
                            gate_mode,
                        );
                    } else {
                        try self.qwen38_kernels.encodeGdnStepOrPrefillWithGate(
                            enc,
                            BufferSlice.whole(&self.gdn_qkv_conv),
                            BufferSlice.whole(&self.gdn_z),
                            BufferSlice.whole(&self.gdn_a),
                            BufferSlice.whole(&self.gdn_b),
                            BufferSlice.whole(&gw.a_log),
                            BufferSlice.whole(&gw.dt_bias),
                            BufferSlice.whole(&gw.norm_weight),
                            BufferSlice.whole(gs.cur_ssm),
                            BufferSlice.whole(&self.gdn_out),
                            seq_len,
                            cfg.linear_num_key_heads,
                            cfg.linear_num_value_heads,
                            cfg.linear_key_head_dim,
                            cfg.linear_value_head_dim,
                            cfg.rms_norm_eps,
                            seq_len >= 8,
                            gate_mode,
                        );
                    }
                }
                if (!gdn_injected) {
                    enc.memoryBarrier();
                    try self.encodeOutProjAndHcInject(enc, BufferSlice.whole(&self.gdn_out), &gw.out_proj, seq_len, use_f16_hyper);
                }
            }
        } else {
            {
                const qs = st.full_attention;
                const kv_len = pos_offset + seq_len;
                const q_norm_sl = if (q4_mtp) |q4| BufferSlice.whole(&q4.q_norm) else BufferSlice.whole(&lw.?.attn.full_attention.q_norm);
                const k_norm_sl = if (q4_mtp) |q4| BufferSlice.whole(&q4.k_norm) else BufferSlice.whole(&lw.?.attn.full_attention.k_norm);
                const idx_qn_sl = if (q4_mtp) |q4| BufferSlice.whole(&q4.indexer_q_norm) else BufferSlice.whole(&lw.?.attn.full_attention.indexer_q_norm);
                const idx_kn_sl = if (q4_mtp) |q4| BufferSlice.whole(&q4.indexer_k_norm) else BufferSlice.whole(&lw.?.attn.full_attention.indexer_k_norm);

                if (q4_mtp) |q4| {
                    try self.encodeQ4G64Stacked4(
                        enc,
                        &q4.qkv_idx_bank,
                        BufferSlice.whole(&self.mixed_buf),
                        BufferSlice.whole(&self.q_gate_buf),
                        BufferSlice.whole(&self.k_buf),
                        BufferSlice.whole(&self.v_buf),
                        BufferSlice.whole(&self.idx_qk_buf),
                        seq_len,
                    );
                } else {
                    const aw = &lw.?.attn.full_attention;
                    try self.encodeHint8Prepare(enc, BufferSlice.whole(&self.mixed_buf), seq_len, d);
                    enc.memoryBarrier();
                    // Single-dispatch Stacked HINT8 QSA `[q; k; v; idx_qk]` (rotates ONCE in L2!)
                    try self.encodeHint8StackedPrepared(
                        enc,
                        &aw.qkv_idx_bank,
                        BufferSlice.whole(&self.q_gate_buf),
                        BufferSlice.whole(&self.k_buf),
                        BufferSlice.whole(&self.v_buf),
                        BufferSlice.whole(&self.idx_qk_buf),
                        seq_len,
                    );
                }
                enc.memoryBarrier();

                const can_fuse_prep_k_i8 = (qs.kv_precision == .i8 and cfg.head_dim == 256 and cfg.rotaryDim() == 64);
                const r_comp = cfg.indexer_compress_ratio;
                const tail_len = pos_offset % r_comp;
                const total_raw_rows = tail_len + seq_len;
                const first_blk = pos_offset / r_comp;
                const num_new_blks = total_raw_rows / r_comp;
                const new_tail_len = total_raw_rows % r_comp;
                const use_raw_k_scratch = (num_new_blks > 0) or (verify_mode != .none);

                const use_qsa_sparse = kv_len > cfg.indexer_budget;
                const max_sel = cfg.indexerBlockTopK() + 1;
                const qsa_bq = Qwen4KernelLib.qsaBatchedQFactor(cfg.num_attention_heads, cfg.num_key_value_heads);
                const qsa_bq8 = Qwen4KernelLib.qsaBatchedQFactor64(cfg.num_attention_heads, cfg.num_key_value_heads);
                const packed_q8_bytes: u64 = if (qsa_bq8 > 0)
                    @as(u64, cfg.num_key_value_heads) * @as(u64, (seq_len + qsa_bq8 - 1) / qsa_bq8) * 64 * 256 * @sizeOf(f16)
                else
                    std.math.maxInt(u64);
                const use_qsa_dense_bq8_t32 = !use_qsa_sparse and (seq_len >= 64) and
                    (packed_q8_bytes <= self.q_buf.logical_bytes) and
                    self.qwen4_kernels.canUseQsaSdpaDensePrefillGqaNaxBq8T32(
                        cfg.num_attention_heads,
                        cfg.num_key_value_heads,
                        cfg.head_dim,
                        cfg.rotaryDim(),
                        qs.kv_precision == .i8,
                    );
                const packed_q_bytes: u64 = if (qsa_bq > 0)
                    @as(u64, cfg.num_key_value_heads) * @as(u64, (seq_len + qsa_bq - 1) / qsa_bq) * 32 * 256 * @sizeOf(f16)
                else
                    std.math.maxInt(u64);
                const use_qsa_bq4_t32 = !use_qsa_dense_bq8_t32 and (seq_len > 16) and
                    (packed_q_bytes <= self.q_buf.logical_bytes) and
                    self.qwen4_kernels.canUseQsaSdpaPrefillGqaNaxBq4T32(
                        cfg.num_attention_heads,
                        cfg.num_key_value_heads,
                        cfg.head_dim,
                        cfg.rotaryDim(),
                        cfg.indexer_compress_ratio,
                        max_sel,
                        qs.kv_precision == .i8,
                        use_qsa_sparse,
                    );

                // Q RMSNorm + M-RoPE + K-prep/KV-write + Indexer prep (all concurrent!)
                if (use_qsa_dense_bq8_t32) {
                    try self.qwen4_kernels.encodeQsaPrepQPackedF16Bq8(
                        enc,
                        BufferSlice.whole(&self.q_gate_buf),
                        q_norm_sl,
                        BufferSlice.whole(&self.q_buf),
                        BufferSlice.whole(&self.gate_buf),
                        seq_len,
                        cfg.num_attention_heads,
                        cfg.num_key_value_heads,
                        cfg.head_dim,
                        cfg.rotaryDim(),
                        rope_pos_offset,
                        cfg.rope_theta,
                        cfg.rms_norm_eps,
                        mrope,
                    );
                } else if (use_qsa_bq4_t32) {
                    try self.qwen4_kernels.encodeQsaPrepQPackedF16(
                        enc,
                        BufferSlice.whole(&self.q_gate_buf),
                        q_norm_sl,
                        BufferSlice.whole(&self.q_buf),
                        BufferSlice.whole(&self.gate_buf),
                        seq_len,
                        cfg.num_attention_heads,
                        cfg.num_key_value_heads,
                        cfg.head_dim,
                        cfg.rotaryDim(),
                        rope_pos_offset,
                        cfg.rope_theta,
                        cfg.rms_norm_eps,
                        mrope,
                    );
                } else {
                    try self.qwen4_kernels.encodeQsaPrepQ(
                        enc,
                        BufferSlice.whole(&self.q_gate_buf),
                        q_norm_sl,
                        BufferSlice.whole(&self.q_buf),
                        BufferSlice.whole(&self.gate_buf),
                        seq_len,
                        cfg.num_attention_heads,
                        cfg.head_dim,
                        cfg.rotaryDim(),
                        rope_pos_offset,
                        cfg.rope_theta,
                        cfg.rms_norm_eps,
                        mrope,
                    );
                }
                if (can_fuse_prep_k_i8) {
                    try self.qwen4_kernels.encodeQsaPrepKKvWriteI8G64(
                        enc,
                        BufferSlice.whole(&self.k_buf),
                        BufferSlice.whole(&self.v_buf),
                        k_norm_sl,
                        BufferSlice.whole(&qs.k_cache),
                        BufferSlice.whole(&qs.v_cache),
                        BufferSlice.whole(&qs.k_scales.?),
                        BufferSlice.whole(&qs.v_scales.?),
                        seq_len,
                        cfg.num_key_value_heads,
                        cfg.head_dim,
                        cfg.rotaryDim(),
                        pos_offset,
                        rope_pos_offset,
                        qs.padded_seq,
                        cfg.rope_theta,
                        cfg.rms_norm_eps,
                        mrope,
                    );
                } else {
                    try self.qwen4_kernels.encodeQsaPrepK(
                        enc,
                        BufferSlice.whole(&self.k_buf),
                        k_norm_sl,
                        seq_len,
                        cfg.num_key_value_heads,
                        cfg.head_dim,
                        cfg.rotaryDim(),
                        rope_pos_offset,
                        cfg.rope_theta,
                        cfg.rms_norm_eps,
                        mrope,
                    );
                }
                if (use_raw_k_scratch) {
                    if (tail_len > 0) {
                        try self.qwen4_kernels.encodeCopyF16Rows(
                            enc,
                            BufferSlice.whole(qs.curTail()),
                            BufferSlice.whole(&self.idx_raw_k_scratch),
                            0,
                            0,
                            tail_len,
                            cfg.indexer_head_dim,
                        );
                    }
                    try self.qwen4_kernels.encodeQsaIndexerPrep(
                        enc,
                        BufferSlice.whole(&self.idx_qk_buf),
                        idx_qn_sl,
                        BufferSlice.whole(&self.idx_q_buf),
                        BufferSlice.whole(&self.idx_raw_k_scratch),
                        seq_len,
                        cfg.indexer_n_heads,
                        cfg.indexer_head_dim,
                        cfg.rotaryDim(),
                        tail_len,
                        rope_pos_offset,
                        cfg.rope_theta,
                        cfg.rms_norm_eps,
                        mrope,
                    );
                } else {
                    try self.qwen4_kernels.encodeQsaIndexerPrep(
                        enc,
                        BufferSlice.whole(&self.idx_qk_buf),
                        idx_qn_sl,
                        BufferSlice.whole(&self.idx_q_buf),
                        BufferSlice.whole(qs.curTail()),
                        seq_len,
                        cfg.indexer_n_heads,
                        cfg.indexer_head_dim,
                        cfg.rotaryDim(),
                        tail_len,
                        rope_pos_offset,
                        cfg.rope_theta,
                        cfg.rms_norm_eps,
                        mrope,
                    );
                }
                enc.memoryBarrier();

                if (!can_fuse_prep_k_i8) {
                    if (qs.kv_precision == .i8) {
                        try self.qwen4_kernels.encodeQsaKvWriteI8G64(
                            enc,
                            BufferSlice.whole(&self.k_buf),
                            BufferSlice.whole(&self.v_buf),
                            BufferSlice.whole(&qs.k_cache),
                            BufferSlice.whole(&qs.v_cache),
                            BufferSlice.whole(&qs.k_scales.?),
                            BufferSlice.whole(&qs.v_scales.?),
                            seq_len,
                            cfg.num_key_value_heads,
                            cfg.head_dim,
                            pos_offset,
                            qs.padded_seq,
                        );
                    } else {
                        try self.qwen38_kernels.encodeKvWriteF32(
                            enc,
                            BufferSlice.whole(&self.k_buf),
                            BufferSlice.whole(&self.v_buf),
                            BufferSlice.whole(&qs.k_cache),
                            BufferSlice.whole(&qs.v_cache),
                            seq_len,
                            cfg.num_key_value_heads,
                            cfg.head_dim,
                            pos_offset,
                            qs.padded_seq,
                        );
                    }
                }
                if (num_new_blks > 0) {
                    try self.qwen4_kernels.encodeQsaUpdateBlockKeys(
                        enc,
                        BufferSlice.whole(&self.idx_raw_k_scratch),
                        idx_kn_sl,
                        BufferSlice.whole(&qs.idx_block_k),
                        cfg.indexer_head_dim,
                        cfg.rotaryDim(),
                        r_comp,
                        first_blk,
                        num_new_blks,
                        cfg.rope_theta,
                        cfg.rms_norm_eps,
                    );
                }
                if (verify_mode == .none) {
                    if (num_new_blks > 0 and new_tail_len > 0) {
                        try self.qwen4_kernels.encodeCopyF16Rows(
                            enc,
                            BufferSlice.whole(&self.idx_raw_k_scratch),
                            BufferSlice.whole(qs.curTail()),
                            num_new_blks * r_comp,
                            0,
                            new_tail_len,
                            cfg.indexer_head_dim,
                        );
                    }
                } else {
                    if (new_tail_len > 0) {
                        try self.qwen4_kernels.encodeCopyF16Rows(
                            enc,
                            BufferSlice.whole(&self.idx_raw_k_scratch),
                            BufferSlice.whole(qs.altTail()),
                            num_new_blks * r_comp,
                            0,
                            new_tail_len,
                            cfg.indexer_head_dim,
                        );
                    }
                    if (verify_mode == .ping_pong_m2) {
                        if (tail_len + 1 < r_comp) {
                            try self.qwen4_kernels.encodeCopyF16Rows(
                                enc,
                                BufferSlice.whole(&self.idx_raw_k_scratch),
                                BufferSlice.whole(qs.curTail()),
                                tail_len,
                                tail_len,
                                1,
                                cfg.indexer_head_dim,
                            );
                        }
                    } else if (verify_snap) |vs| {
                        if (layer_idx) |li| {
                            if (vs.layer_to_qsa[li]) |qi| {
                                try self.qwen4_kernels.encodeCopyF16Rows(
                                    enc,
                                    BufferSlice.whole(&self.idx_raw_k_scratch),
                                    BufferSlice.whole(&vs.capture_idx_raw_k[qi]),
                                    tail_len,
                                    0,
                                    seq_len,
                                    cfg.indexer_head_dim,
                                );
                            }
                        }
                    }
                }
                if (!can_fuse_prep_k_i8 or (use_qsa_sparse and num_new_blks > 0)) {
                    enc.memoryBarrier();
                }

                const can_fuse_merge_gate_fwht = !use_f16_hyper and (q4_mtp != null or !self.useW8A8Nax(seq_len)) and seq_len <= 8 and
                    cfg.head_dim == 256 and (cfg.qDim() % HINT8_BLOCK_SIZE) == 0;
                const can_fuse_merge_gate_fwht_i8 = (q4_mtp == null) and self.useW8A8Nax(seq_len) and seq_len <= 16 and
                    (cfg.qDim() % HINT8_BLOCK_SIZE) == 0 and
                    self.qwen4_kernels.canUseQsaSdpaSplitKMergeGateFwhtI8(cfg.num_attention_heads, cfg.head_dim);
                var qsa_x_rot_ready = false;
                var qsa_x_i8_ready = false;

                if (use_qsa_sparse) {
                    const max_complete = kv_len / r_comp;
                    const dyn_score_rows: usize = if (self.max_batch >= 1024 and max_complete > 0)
                        @intCast(self.idx_scores_buf.logical_bytes / (@as(u64, max_complete) * @sizeOf(f32)))
                    else
                        self.idx_scores_tile_rows;
                    const score_tile_cap = @max(@as(usize, 1), @max(self.idx_scores_tile_rows, dyn_score_rows));
                    if (seq_len <= score_tile_cap) {
                        if (max_complete > 0) {
                            try self.qwen4_kernels.encodeQsaScoreBlocksOnly(
                                enc,
                                BufferSlice.whole(&self.idx_q_buf),
                                BufferSlice.whole(&qs.idx_block_k),
                                BufferSlice.whole(&self.idx_scores_buf),
                                seq_len,
                                cfg.indexer_n_heads,
                                cfg.indexer_head_dim,
                                r_comp,
                                cfg.indexerBlockTopK(),
                                pos_offset,
                                kv_len,
                            );
                            enc.memoryBarrier();
                        }
                        if (seq_len <= QSA_TOPK_MULTI_MAX_M and max_complete > 8192 and cfg.indexerBlockTopK() <= 512) {
                            try self.qwen4_kernels.encodeQsaSelectTopkMulti(
                                enc,
                                BufferSlice.whole(&self.idx_scores_buf),
                                BufferSlice.whole(&self.qsa_topk_part_blks),
                                BufferSlice.whole(&self.qsa_topk_part_scores),
                                BufferSlice.whole(&self.qsa_topk_part_counts),
                                BufferSlice.whole(&self.idx_sel_buf),
                                BufferSlice.whole(&self.idx_num_sel_buf),
                                seq_len,
                                cfg.indexer_n_heads,
                                cfg.indexer_head_dim,
                                r_comp,
                                cfg.indexerBlockTopK(),
                                pos_offset,
                                kv_len,
                            );
                        } else {
                            try self.qwen4_kernels.encodeQsaSelectTopkOnly(
                                enc,
                                BufferSlice.whole(&self.idx_scores_buf),
                                BufferSlice.whole(&self.idx_sel_buf),
                                BufferSlice.whole(&self.idx_num_sel_buf),
                                seq_len,
                                cfg.indexer_n_heads,
                                cfg.indexer_head_dim,
                                r_comp,
                                cfg.indexerBlockTopK(),
                                pos_offset,
                                kv_len,
                            );
                        }
                        enc.memoryBarrier();
                    } else {
                        const idx_q_row_bytes: u64 = @as(u64, cfg.indexer_n_heads * cfg.indexer_head_dim) * @sizeOf(f32);
                        const sel_row_bytes: u64 = @as(u64, cfg.indexerBlockTopK() + 1) * @sizeOf(u32);
                        var q_off: usize = 0;
                        while (q_off < seq_len) {
                            const q_len = nextQsaScoreTileLen(seq_len - q_off, score_tile_cap);
                            const q_off64: u64 = @intCast(q_off);
                            if (max_complete > 0) {
                                try self.qwen4_kernels.encodeQsaScoreBlocksOnly(
                                    enc,
                                    BufferSlice.at(&self.idx_q_buf, q_off64 * idx_q_row_bytes),
                                    BufferSlice.whole(&qs.idx_block_k),
                                    BufferSlice.whole(&self.idx_scores_buf),
                                    q_len,
                                    cfg.indexer_n_heads,
                                    cfg.indexer_head_dim,
                                    r_comp,
                                    cfg.indexerBlockTopK(),
                                    pos_offset + q_off,
                                    kv_len,
                                );
                                enc.memoryBarrier();
                            }
                            try self.qwen4_kernels.encodeQsaSelectTopkOnly(
                                enc,
                                BufferSlice.whole(&self.idx_scores_buf),
                                BufferSlice.at(&self.idx_sel_buf, q_off64 * sel_row_bytes),
                                BufferSlice.at(&self.idx_num_sel_buf, q_off64 * @sizeOf(u32)),
                                q_len,
                                cfg.indexer_n_heads,
                                cfg.indexer_head_dim,
                                r_comp,
                                cfg.indexerBlockTopK(),
                                pos_offset + q_off,
                                kv_len,
                            );
                            enc.memoryBarrier();
                            q_off += q_len;
                        }
                    }

                    if (use_qsa_bq4_t32) {
                        try self.qwen4_kernels.encodeQsaBuildBlockUnion(
                            enc,
                            BufferSlice.whole(&self.idx_sel_buf),
                            BufferSlice.whole(&self.idx_num_sel_buf),
                            BufferSlice.whole(&self.qsa_union_blks),
                            BufferSlice.whole(&self.qsa_union_counts),
                            seq_len,
                            max_sel,
                            qsa_bq,
                        );
                        enc.memoryBarrier();
                        try self.qwen4_kernels.encodeQsaSdpaPrefillGqaNaxBq4T32(
                            enc,
                            BufferSlice.whole(&self.q_buf),
                            BufferSlice.whole(&qs.k_cache),
                            BufferSlice.whole(&qs.v_cache),
                            if (qs.k_scales) |*b| BufferSlice.whole(b) else null,
                            if (qs.v_scales) |*b| BufferSlice.whole(b) else null,
                            BufferSlice.whole(&self.qsa_union_blks),
                            BufferSlice.whole(&self.qsa_union_counts),
                            BufferSlice.whole(&self.attn_out),
                            seq_len,
                            kv_len,
                            cfg.num_attention_heads,
                            cfg.num_key_value_heads,
                            cfg.head_dim,
                            pos_offset,
                            cfg.indexer_compress_ratio,
                            qs.padded_seq,
                            qsa_bq * max_sel,
                            qsa_bq,
                        );
                    } else if (seq_len > 16 and self.qwen4_kernels.canUseQsaSdpaPrefillGqaNaxBq4(
                        cfg.num_attention_heads,
                        cfg.num_key_value_heads,
                        cfg.head_dim,
                        cfg.indexer_compress_ratio,
                        max_sel,
                        qs.kv_precision == .i8,
                    )) {
                        try self.qwen4_kernels.encodeQsaBuildBlockUnion(
                            enc,
                            BufferSlice.whole(&self.idx_sel_buf),
                            BufferSlice.whole(&self.idx_num_sel_buf),
                            BufferSlice.whole(&self.qsa_union_blks),
                            BufferSlice.whole(&self.qsa_union_counts),
                            seq_len,
                            max_sel,
                            qsa_bq,
                        );
                        enc.memoryBarrier();
                        try self.qwen4_kernels.encodeQsaSdpaPrefillGqaNaxBq4(
                            enc,
                            BufferSlice.whole(&self.q_buf),
                            BufferSlice.whole(&qs.k_cache),
                            BufferSlice.whole(&qs.v_cache),
                            if (qs.k_scales) |*b| BufferSlice.whole(b) else null,
                            if (qs.v_scales) |*b| BufferSlice.whole(b) else null,
                            BufferSlice.whole(&self.qsa_union_blks),
                            BufferSlice.whole(&self.qsa_union_counts),
                            BufferSlice.whole(&self.attn_out),
                            seq_len,
                            kv_len,
                            cfg.num_attention_heads,
                            cfg.num_key_value_heads,
                            cfg.head_dim,
                            pos_offset,
                            cfg.indexer_compress_ratio,
                            qs.padded_seq,
                            qsa_bq * max_sel,
                            qsa_bq,
                        );
                    } else if (seq_len > 16 and self.qwen4_kernels.canUseQsaSdpaPrefillGqaNax(
                        cfg.num_attention_heads,
                        cfg.num_key_value_heads,
                        cfg.head_dim,
                        cfg.indexer_compress_ratio,
                        qs.kv_precision == .i8,
                    )) {
                        try self.qwen4_kernels.encodeQsaSdpaPrefillGqaNax(
                            enc,
                            BufferSlice.whole(&self.q_buf),
                            BufferSlice.whole(&qs.k_cache),
                            BufferSlice.whole(&qs.v_cache),
                            if (qs.k_scales) |*b| BufferSlice.whole(b) else null,
                            if (qs.v_scales) |*b| BufferSlice.whole(b) else null,
                            BufferSlice.whole(&self.idx_sel_buf),
                            BufferSlice.whole(&self.idx_num_sel_buf),
                            BufferSlice.whole(&self.attn_out),
                            seq_len,
                            kv_len,
                            cfg.num_attention_heads,
                            cfg.num_key_value_heads,
                            cfg.head_dim,
                            pos_offset,
                            cfg.indexer_compress_ratio,
                            qs.padded_seq,
                            max_sel,
                        );
                    } else if (seq_len >= 2 and seq_len <= 16 and kv_len >= 256 and self.qwen4_kernels.canUseQsaSdpaVerifySplitKGqaNaxBq4(
                        cfg.num_attention_heads,
                        cfg.num_key_value_heads,
                        cfg.head_dim,
                        cfg.indexer_compress_ratio,
                        max_sel,
                        qs.kv_precision == .i8,
                    )) {
                        const splits: usize = if (seq_len <= 4) 32 else if (seq_len <= 8) 20 else 16;
                        try self.qwen4_kernels.encodeQsaBuildBlockUnion(
                            enc,
                            BufferSlice.whole(&self.idx_sel_buf),
                            BufferSlice.whole(&self.idx_num_sel_buf),
                            BufferSlice.whole(&self.qsa_union_blks),
                            BufferSlice.whole(&self.qsa_union_counts),
                            seq_len,
                            max_sel,
                            qsa_bq,
                        );
                        enc.memoryBarrier();
                        try self.qwen4_kernels.encodeQsaSdpaVerifySplitKGqaNaxBq4I8(
                            enc,
                            BufferSlice.whole(&self.q_buf),
                            BufferSlice.whole(&qs.k_cache),
                            BufferSlice.whole(&qs.v_cache),
                            BufferSlice.whole(&qs.k_scales.?),
                            BufferSlice.whole(&qs.v_scales.?),
                            BufferSlice.whole(&self.qsa_union_blks),
                            BufferSlice.whole(&self.qsa_union_counts),
                            BufferSlice.whole(&self.sdpa_partial_out),
                            BufferSlice.whole(&self.sdpa_partial_ml),
                            BufferSlice.whole(&self.attn_out),
                            seq_len,
                            kv_len,
                            cfg.num_attention_heads,
                            cfg.num_key_value_heads,
                            cfg.head_dim,
                            pos_offset,
                            cfg.indexer_compress_ratio,
                            qs.padded_seq,
                            qsa_bq * max_sel,
                            qsa_bq,
                            splits,
                        );
                        if (splits > 1) {
                            enc.memoryBarrier();
                            if (can_fuse_merge_gate_fwht) {
                                try self.qwen4_kernels.encodeQsaSdpaSplitKMergeGateFwht(
                                    enc,
                                    BufferSlice.whole(&self.sdpa_partial_out),
                                    BufferSlice.whole(&self.sdpa_partial_ml),
                                    BufferSlice.whole(&self.gate_buf),
                                    BufferSlice.whole(&self.x_rot_buf),
                                    seq_len,
                                    cfg.num_attention_heads,
                                    cfg.head_dim,
                                    splits,
                                );
                                qsa_x_rot_ready = true;
                            } else if (can_fuse_merge_gate_fwht_i8) {
                                try self.qwen4_kernels.encodeQsaSdpaSplitKMergeGateFwhtI8(
                                    enc,
                                    BufferSlice.whole(&self.sdpa_partial_out),
                                    BufferSlice.whole(&self.sdpa_partial_ml),
                                    BufferSlice.whole(&self.gate_buf),
                                    BufferSlice.whole(&self.x_i8_buf),
                                    BufferSlice.whole(&self.x_scales_buf),
                                    seq_len,
                                    cfg.num_attention_heads,
                                    cfg.head_dim,
                                    splits,
                                );
                                qsa_x_i8_ready = true;
                            } else {
                                try self.qwen4_kernels.encodeQsaSdpaSplitKMerge(
                                    enc,
                                    BufferSlice.whole(&self.sdpa_partial_out),
                                    BufferSlice.whole(&self.sdpa_partial_ml),
                                    BufferSlice.whole(&self.attn_out),
                                    seq_len,
                                    cfg.num_attention_heads,
                                    cfg.head_dim,
                                    splits,
                                );
                            }
                        }
                    } else if (seq_len <= 16 and Qwen4KernelLib.canUseQsaSdpaSplitKGqa2I8(
                        cfg.num_attention_heads,
                        cfg.num_key_value_heads,
                        cfg.head_dim,
                        qs.kv_precision == .i8,
                    )) {
                        const splits: usize = if (seq_len <= 4) 16 else QSA_DECODE_SPLITS;
                        try self.qwen4_kernels.encodeQsaSdpaSplitKGqaI8Stage1(
                            enc,
                            BufferSlice.whole(&self.q_buf),
                            BufferSlice.whole(&qs.k_cache),
                            BufferSlice.whole(&qs.v_cache),
                            BufferSlice.whole(&qs.k_scales.?),
                            BufferSlice.whole(&qs.v_scales.?),
                            BufferSlice.whole(&self.idx_sel_buf),
                            BufferSlice.whole(&self.idx_num_sel_buf),
                            BufferSlice.whole(&self.sdpa_partial_out),
                            BufferSlice.whole(&self.sdpa_partial_ml),
                            BufferSlice.whole(&self.attn_out),
                            seq_len,
                            kv_len,
                            cfg.num_attention_heads,
                            cfg.num_key_value_heads,
                            cfg.head_dim,
                            pos_offset,
                            cfg.indexer_compress_ratio,
                            qs.padded_seq,
                            max_sel,
                            splits,
                        );
                        if (splits > 1) {
                            enc.memoryBarrier();
                            if (can_fuse_merge_gate_fwht) {
                                try self.qwen4_kernels.encodeQsaSdpaSplitKMergeGateFwht(
                                    enc,
                                    BufferSlice.whole(&self.sdpa_partial_out),
                                    BufferSlice.whole(&self.sdpa_partial_ml),
                                    BufferSlice.whole(&self.gate_buf),
                                    BufferSlice.whole(&self.x_rot_buf),
                                    seq_len,
                                    cfg.num_attention_heads,
                                    cfg.head_dim,
                                    splits,
                                );
                                qsa_x_rot_ready = true;
                            } else if (can_fuse_merge_gate_fwht_i8) {
                                try self.qwen4_kernels.encodeQsaSdpaSplitKMergeGateFwhtI8(
                                    enc,
                                    BufferSlice.whole(&self.sdpa_partial_out),
                                    BufferSlice.whole(&self.sdpa_partial_ml),
                                    BufferSlice.whole(&self.gate_buf),
                                    BufferSlice.whole(&self.x_i8_buf),
                                    BufferSlice.whole(&self.x_scales_buf),
                                    seq_len,
                                    cfg.num_attention_heads,
                                    cfg.head_dim,
                                    splits,
                                );
                                qsa_x_i8_ready = true;
                            } else {
                                try self.qwen4_kernels.encodeQsaSdpaSplitKMerge(
                                    enc,
                                    BufferSlice.whole(&self.sdpa_partial_out),
                                    BufferSlice.whole(&self.sdpa_partial_ml),
                                    BufferSlice.whole(&self.attn_out),
                                    seq_len,
                                    cfg.num_attention_heads,
                                    cfg.head_dim,
                                    splits,
                                );
                            }
                        }
                    } else {
                        const splits: usize = if (seq_len <= 16) QSA_DECODE_SPLITS else 1;
                        try self.qwen4_kernels.encodeQsaSdpaSplitKStage1(
                            enc,
                            BufferSlice.whole(&self.q_buf),
                            BufferSlice.whole(&qs.k_cache),
                            BufferSlice.whole(&qs.v_cache),
                            if (qs.k_scales) |*b| BufferSlice.whole(b) else null,
                            if (qs.v_scales) |*b| BufferSlice.whole(b) else null,
                            BufferSlice.whole(&self.idx_sel_buf),
                            BufferSlice.whole(&self.idx_num_sel_buf),
                            BufferSlice.whole(&self.sdpa_partial_out),
                            BufferSlice.whole(&self.sdpa_partial_ml),
                            BufferSlice.whole(&self.attn_out),
                            seq_len,
                            kv_len,
                            cfg.num_attention_heads,
                            cfg.num_key_value_heads,
                            cfg.head_dim,
                            pos_offset,
                            cfg.indexer_compress_ratio,
                            qs.padded_seq,
                            max_sel,
                            splits,
                        );
                        if (splits > 1) {
                            enc.memoryBarrier();
                            if (can_fuse_merge_gate_fwht) {
                                try self.qwen4_kernels.encodeQsaSdpaSplitKMergeGateFwht(
                                    enc,
                                    BufferSlice.whole(&self.sdpa_partial_out),
                                    BufferSlice.whole(&self.sdpa_partial_ml),
                                    BufferSlice.whole(&self.gate_buf),
                                    BufferSlice.whole(&self.x_rot_buf),
                                    seq_len,
                                    cfg.num_attention_heads,
                                    cfg.head_dim,
                                    splits,
                                );
                                qsa_x_rot_ready = true;
                            } else if (can_fuse_merge_gate_fwht_i8) {
                                try self.qwen4_kernels.encodeQsaSdpaSplitKMergeGateFwhtI8(
                                    enc,
                                    BufferSlice.whole(&self.sdpa_partial_out),
                                    BufferSlice.whole(&self.sdpa_partial_ml),
                                    BufferSlice.whole(&self.gate_buf),
                                    BufferSlice.whole(&self.x_i8_buf),
                                    BufferSlice.whole(&self.x_scales_buf),
                                    seq_len,
                                    cfg.num_attention_heads,
                                    cfg.head_dim,
                                    splits,
                                );
                                qsa_x_i8_ready = true;
                            } else {
                                try self.qwen4_kernels.encodeQsaSdpaSplitKMerge(
                                    enc,
                                    BufferSlice.whole(&self.sdpa_partial_out),
                                    BufferSlice.whole(&self.sdpa_partial_ml),
                                    BufferSlice.whole(&self.attn_out),
                                    seq_len,
                                    cfg.num_attention_heads,
                                    cfg.head_dim,
                                    splits,
                                );
                            }
                        }
                    }
                } else if (seq_len > 8) {
                    if (use_qsa_dense_bq8_t32) {
                        try self.qwen4_kernels.encodeQsaSdpaDensePrefillGqaNaxBq8T32(
                            enc,
                            BufferSlice.whole(&self.q_buf),
                            BufferSlice.whole(&qs.k_cache),
                            BufferSlice.whole(&qs.v_cache),
                            if (qs.k_scales) |*b| BufferSlice.whole(b) else null,
                            if (qs.v_scales) |*b| BufferSlice.whole(b) else null,
                            BufferSlice.whole(&self.attn_out),
                            seq_len,
                            kv_len,
                            cfg.num_attention_heads,
                            cfg.num_key_value_heads,
                            cfg.head_dim,
                            pos_offset,
                            qs.padded_seq,
                            qsa_bq8,
                        );
                    } else if (use_qsa_bq4_t32) {
                        try self.qwen4_kernels.encodeQsaSdpaDensePrefillGqaNaxBq4T32(
                            enc,
                            BufferSlice.whole(&self.q_buf),
                            BufferSlice.whole(&qs.k_cache),
                            BufferSlice.whole(&qs.v_cache),
                            if (qs.k_scales) |*b| BufferSlice.whole(b) else null,
                            if (qs.v_scales) |*b| BufferSlice.whole(b) else null,
                            BufferSlice.whole(&self.attn_out),
                            seq_len,
                            kv_len,
                            cfg.num_attention_heads,
                            cfg.num_key_value_heads,
                            cfg.head_dim,
                            pos_offset,
                            qs.padded_seq,
                            qsa_bq,
                        );
                    } else if (self.qwen4_kernels.canUseQsaSdpaDensePrefillGqaNax(
                        cfg.num_attention_heads,
                        cfg.num_key_value_heads,
                        cfg.head_dim,
                        qs.kv_precision == .i8,
                    )) {
                        try self.qwen4_kernels.encodeQsaSdpaDensePrefillGqaNax(
                            enc,
                            BufferSlice.whole(&self.q_buf),
                            BufferSlice.whole(&qs.k_cache),
                            BufferSlice.whole(&qs.v_cache),
                            if (qs.k_scales) |*b| BufferSlice.whole(b) else null,
                            if (qs.v_scales) |*b| BufferSlice.whole(b) else null,
                            BufferSlice.whole(&self.attn_out),
                            seq_len,
                            kv_len,
                            cfg.num_attention_heads,
                            cfg.num_key_value_heads,
                            cfg.head_dim,
                            pos_offset,
                            qs.padded_seq,
                            qsa_bq,
                        );
                    } else if (qs.kv_precision == .i8) {
                        try self.qwen4_kernels.encodeQsaSdpaDenseSplitKI8(
                            enc,
                            BufferSlice.whole(&self.q_buf),
                            BufferSlice.whole(&qs.k_cache),
                            BufferSlice.whole(&qs.v_cache),
                            BufferSlice.whole(&qs.k_scales.?),
                            BufferSlice.whole(&qs.v_scales.?),
                            BufferSlice.whole(&self.sdpa_partial_out),
                            BufferSlice.whole(&self.sdpa_partial_ml),
                            BufferSlice.whole(&self.attn_out),
                            seq_len,
                            kv_len,
                            cfg.num_attention_heads,
                            cfg.num_key_value_heads,
                            cfg.head_dim,
                            pos_offset,
                            qs.padded_seq,
                            1,
                        );
                    } else {
                        try self.fast_kernels.encodeDenseSdpaPrefillFastF32(
                            enc,
                            BufferSlice.whole(&self.q_buf),
                            BufferSlice.whole(&qs.k_cache),
                            BufferSlice.whole(&qs.v_cache),
                            BufferSlice.whole(&self.attn_out),
                            seq_len,
                            kv_len,
                            cfg.num_attention_heads,
                            cfg.num_key_value_heads,
                            cfg.head_dim,
                            pos_offset,
                            32,
                            qs.padded_seq,
                        );
                    }
                } else {
                    const total_blks = (kv_len + 31) / 32;
                    if (seq_len >= 2 and kv_len >= 256 and self.qwen4_kernels.canUseQsaSdpaDenseVerifySplitKGqaNaxBq4(
                        cfg.num_attention_heads,
                        cfg.num_key_value_heads,
                        cfg.head_dim,
                        qs.kv_precision == .i8,
                    )) {
                        const total_tiles = (kv_len + 15) / 16;
                        const splits: usize = @min(total_tiles, if (seq_len <= 4) @as(usize, 32) else @as(usize, 20));
                        try self.qwen4_kernels.encodeQsaSdpaDenseVerifySplitKGqaNaxBq4I8(
                            enc,
                            BufferSlice.whole(&self.q_buf),
                            BufferSlice.whole(&qs.k_cache),
                            BufferSlice.whole(&qs.v_cache),
                            BufferSlice.whole(&qs.k_scales.?),
                            BufferSlice.whole(&qs.v_scales.?),
                            BufferSlice.whole(&self.sdpa_partial_out),
                            BufferSlice.whole(&self.sdpa_partial_ml),
                            BufferSlice.whole(&self.attn_out),
                            seq_len,
                            kv_len,
                            cfg.num_attention_heads,
                            cfg.num_key_value_heads,
                            cfg.head_dim,
                            pos_offset,
                            qs.padded_seq,
                            qsa_bq,
                            splits,
                        );
                        if (splits > 1) {
                            enc.memoryBarrier();
                            if (can_fuse_merge_gate_fwht) {
                                try self.qwen4_kernels.encodeQsaSdpaSplitKMergeGateFwht(
                                    enc,
                                    BufferSlice.whole(&self.sdpa_partial_out),
                                    BufferSlice.whole(&self.sdpa_partial_ml),
                                    BufferSlice.whole(&self.gate_buf),
                                    BufferSlice.whole(&self.x_rot_buf),
                                    seq_len,
                                    cfg.num_attention_heads,
                                    cfg.head_dim,
                                    splits,
                                );
                                qsa_x_rot_ready = true;
                            } else if (can_fuse_merge_gate_fwht_i8) {
                                try self.qwen4_kernels.encodeQsaSdpaSplitKMergeGateFwhtI8(
                                    enc,
                                    BufferSlice.whole(&self.sdpa_partial_out),
                                    BufferSlice.whole(&self.sdpa_partial_ml),
                                    BufferSlice.whole(&self.gate_buf),
                                    BufferSlice.whole(&self.x_i8_buf),
                                    BufferSlice.whole(&self.x_scales_buf),
                                    seq_len,
                                    cfg.num_attention_heads,
                                    cfg.head_dim,
                                    splits,
                                );
                                qsa_x_i8_ready = true;
                            } else {
                                try self.qwen4_kernels.encodeQsaSdpaSplitKMerge(
                                    enc,
                                    BufferSlice.whole(&self.sdpa_partial_out),
                                    BufferSlice.whole(&self.sdpa_partial_ml),
                                    BufferSlice.whole(&self.attn_out),
                                    seq_len,
                                    cfg.num_attention_heads,
                                    cfg.head_dim,
                                    splits,
                                );
                            }
                        }
                    } else {
                        const splits: usize = if (seq_len <= 4 and total_blks >= 32) 16 else if (total_blks >= 16) QSA_DECODE_SPLITS else if (total_blks >= 4) 4 else 1;
                        if (splits >= 4 and Qwen4KernelLib.canUseQsaSdpaSplitKGqa2I8(
                            cfg.num_attention_heads,
                            cfg.num_key_value_heads,
                            cfg.head_dim,
                            qs.kv_precision == .i8,
                        )) {
                            try self.qwen4_kernels.encodeQsaSdpaDenseSplitKGqaI8Stage1(
                                enc,
                                BufferSlice.whole(&self.q_buf),
                                BufferSlice.whole(&qs.k_cache),
                                BufferSlice.whole(&qs.v_cache),
                                BufferSlice.whole(&qs.k_scales.?),
                                BufferSlice.whole(&qs.v_scales.?),
                                BufferSlice.whole(&self.sdpa_partial_out),
                                BufferSlice.whole(&self.sdpa_partial_ml),
                                BufferSlice.whole(&self.attn_out),
                                seq_len,
                                kv_len,
                                cfg.num_attention_heads,
                                cfg.num_key_value_heads,
                                cfg.head_dim,
                                pos_offset,
                                qs.padded_seq,
                                splits,
                            );
                            enc.memoryBarrier();
                            if (can_fuse_merge_gate_fwht) {
                                try self.qwen4_kernels.encodeQsaSdpaSplitKMergeGateFwht(
                                    enc,
                                    BufferSlice.whole(&self.sdpa_partial_out),
                                    BufferSlice.whole(&self.sdpa_partial_ml),
                                    BufferSlice.whole(&self.gate_buf),
                                    BufferSlice.whole(&self.x_rot_buf),
                                    seq_len,
                                    cfg.num_attention_heads,
                                    cfg.head_dim,
                                    splits,
                                );
                                qsa_x_rot_ready = true;
                            } else if (can_fuse_merge_gate_fwht_i8) {
                                try self.qwen4_kernels.encodeQsaSdpaSplitKMergeGateFwhtI8(
                                    enc,
                                    BufferSlice.whole(&self.sdpa_partial_out),
                                    BufferSlice.whole(&self.sdpa_partial_ml),
                                    BufferSlice.whole(&self.gate_buf),
                                    BufferSlice.whole(&self.x_i8_buf),
                                    BufferSlice.whole(&self.x_scales_buf),
                                    seq_len,
                                    cfg.num_attention_heads,
                                    cfg.head_dim,
                                    splits,
                                );
                                qsa_x_i8_ready = true;
                            } else {
                                try self.qwen4_kernels.encodeQsaSdpaSplitKMerge(
                                    enc,
                                    BufferSlice.whole(&self.sdpa_partial_out),
                                    BufferSlice.whole(&self.sdpa_partial_ml),
                                    BufferSlice.whole(&self.attn_out),
                                    seq_len,
                                    cfg.num_attention_heads,
                                    cfg.head_dim,
                                    splits,
                                );
                            }
                        } else if (qs.kv_precision == .i8) {
                            try self.qwen4_kernels.encodeQsaSdpaDenseSplitKI8Stage1(
                                enc,
                                BufferSlice.whole(&self.q_buf),
                                BufferSlice.whole(&qs.k_cache),
                                BufferSlice.whole(&qs.v_cache),
                                BufferSlice.whole(&qs.k_scales.?),
                                BufferSlice.whole(&qs.v_scales.?),
                                BufferSlice.whole(&self.sdpa_partial_out),
                                BufferSlice.whole(&self.sdpa_partial_ml),
                                BufferSlice.whole(&self.attn_out),
                                seq_len,
                                kv_len,
                                cfg.num_attention_heads,
                                cfg.num_key_value_heads,
                                cfg.head_dim,
                                pos_offset,
                                qs.padded_seq,
                                splits,
                            );
                            if (splits > 1) {
                                enc.memoryBarrier();
                                if (can_fuse_merge_gate_fwht) {
                                    try self.qwen4_kernels.encodeQsaSdpaSplitKMergeGateFwht(
                                        enc,
                                        BufferSlice.whole(&self.sdpa_partial_out),
                                        BufferSlice.whole(&self.sdpa_partial_ml),
                                        BufferSlice.whole(&self.gate_buf),
                                        BufferSlice.whole(&self.x_rot_buf),
                                        seq_len,
                                        cfg.num_attention_heads,
                                        cfg.head_dim,
                                        splits,
                                    );
                                    qsa_x_rot_ready = true;
                                } else if (can_fuse_merge_gate_fwht_i8) {
                                    try self.qwen4_kernels.encodeQsaSdpaSplitKMergeGateFwhtI8(
                                        enc,
                                        BufferSlice.whole(&self.sdpa_partial_out),
                                        BufferSlice.whole(&self.sdpa_partial_ml),
                                        BufferSlice.whole(&self.gate_buf),
                                        BufferSlice.whole(&self.x_i8_buf),
                                        BufferSlice.whole(&self.x_scales_buf),
                                        seq_len,
                                        cfg.num_attention_heads,
                                        cfg.head_dim,
                                        splits,
                                    );
                                    qsa_x_i8_ready = true;
                                } else {
                                    try self.qwen4_kernels.encodeQsaSdpaSplitKMerge(
                                        enc,
                                        BufferSlice.whole(&self.sdpa_partial_out),
                                        BufferSlice.whole(&self.sdpa_partial_ml),
                                        BufferSlice.whole(&self.attn_out),
                                        seq_len,
                                        cfg.num_attention_heads,
                                        cfg.head_dim,
                                        splits,
                                    );
                                }
                            }
                        } else {
                            try self.fast_kernels.encodeDenseSdpaDecodeSplitKF32(
                                enc,
                                BufferSlice.whole(&self.q_buf),
                                BufferSlice.whole(&qs.k_cache),
                                BufferSlice.whole(&qs.v_cache),
                                BufferSlice.whole(&self.sdpa_partial_out),
                                BufferSlice.whole(&self.sdpa_partial_ml),
                                BufferSlice.whole(&self.attn_out),
                                seq_len,
                                kv_len,
                                cfg.num_attention_heads,
                                cfg.num_key_value_heads,
                                cfg.head_dim,
                                pos_offset,
                                32,
                                qs.padded_seq,
                                splits,
                            );
                        }
                    }
                }
                enc.memoryBarrier();

                if (q4_mtp) |q4| {
                    if (qsa_x_rot_ready) {
                        if (seq_len == 1) {
                            try self.qwen4_kernels.encodeQ4G64MvHcInject(
                                enc,
                                BufferSlice.whole(&self.x_rot_buf),
                                q4.o_proj.weightsSlice(),
                                q4.o_proj.sbSlice(),
                                BufferSlice.whole(&self.hc_inject),
                                BufferSlice.whole(&self.hyper_buf),
                                q4.o_proj.rows_per_expert,
                                q4.o_proj.cols,
                                hc,
                            );
                        } else {
                            try self.qwen4_kernels.encodeQ4G64SmallMHcInject(
                                enc,
                                BufferSlice.whole(&self.x_rot_buf),
                                q4.o_proj.weightsSlice(),
                                q4.o_proj.sbSlice(),
                                BufferSlice.whole(&self.hc_inject),
                                BufferSlice.whole(&self.hyper_buf),
                                seq_len,
                                q4.o_proj.rows_per_expert,
                                q4.o_proj.cols,
                                hc,
                            );
                        }
                        enc.memoryBarrier();
                    } else if (!use_f16_hyper and seq_len <= 8 and (cfg.qDim() % HINT8_BLOCK_SIZE) == 0) {
                        try self.qwen4_kernels.encodeAttnSigmoidGateRotateH8(
                            enc,
                            BufferSlice.whole(&self.attn_out),
                            BufferSlice.whole(&self.gate_buf),
                            BufferSlice.whole(&self.x_rot_buf),
                            seq_len,
                            cfg.qDim(),
                        );
                        enc.memoryBarrier();
                        if (seq_len == 1) {
                            try self.qwen4_kernels.encodeQ4G64MvHcInject(
                                enc,
                                BufferSlice.whole(&self.x_rot_buf),
                                q4.o_proj.weightsSlice(),
                                q4.o_proj.sbSlice(),
                                BufferSlice.whole(&self.hc_inject),
                                BufferSlice.whole(&self.hyper_buf),
                                q4.o_proj.rows_per_expert,
                                q4.o_proj.cols,
                                hc,
                            );
                        } else {
                            try self.qwen4_kernels.encodeQ4G64SmallMHcInject(
                                enc,
                                BufferSlice.whole(&self.x_rot_buf),
                                q4.o_proj.weightsSlice(),
                                q4.o_proj.sbSlice(),
                                BufferSlice.whole(&self.hc_inject),
                                BufferSlice.whole(&self.hyper_buf),
                                seq_len,
                                q4.o_proj.rows_per_expert,
                                q4.o_proj.cols,
                                hc,
                            );
                        }
                        enc.memoryBarrier();
                    } else {
                        try self.qwen4_kernels.encodeAttnSigmoidGate(
                            enc,
                            BufferSlice.whole(&self.attn_out),
                            BufferSlice.whole(&self.gate_buf),
                            seq_len * cfg.qDim(),
                        );
                        enc.memoryBarrier();
                        try self.encodeQ4G64Linear(enc, &q4.o_proj, BufferSlice.whole(&self.attn_out), BufferSlice.whole(&self.sub_out), seq_len);
                        enc.memoryBarrier();
                        if (use_f16_hyper) {
                            try self.qwen4_kernels.encodeHcInjectF16(
                                enc,
                                BufferSlice.whole(&self.hyper_buf),
                                BufferSlice.whole(&self.sub_out),
                                BufferSlice.whole(&self.hc_inject),
                                seq_len,
                                d,
                                hc,
                            );
                        } else {
                            try self.qwen4_kernels.encodeHcInject(
                                enc,
                                BufferSlice.whole(&self.hyper_buf),
                                BufferSlice.whole(&self.sub_out),
                                BufferSlice.whole(&self.hc_inject),
                                seq_len,
                                d,
                                hc,
                            );
                        }
                        enc.memoryBarrier();
                    }
                } else {
                    const aw = &lw.?.attn.full_attention;
                    if (qsa_x_rot_ready) {
                        if (seq_len == 1) {
                            try self.qwen4_kernels.encodeH8MvHcInject(
                                enc,
                                BufferSlice.whole(&self.x_rot_buf),
                                aw.o_proj.weightsSlice(),
                                aw.o_proj.scalesSlice(),
                                BufferSlice.whole(&self.hc_inject),
                                BufferSlice.whole(&self.hyper_buf),
                                aw.o_proj.rows_per_expert,
                                aw.o_proj.cols,
                                hc,
                            );
                        } else {
                            try self.qwen4_kernels.encodeH8SmallMHcInject(
                                enc,
                                BufferSlice.whole(&self.x_rot_buf),
                                aw.o_proj.weightsSlice(),
                                aw.o_proj.scalesSlice(),
                                BufferSlice.whole(&self.hc_inject),
                                BufferSlice.whole(&self.hyper_buf),
                                seq_len,
                                aw.o_proj.rows_per_expert,
                                aw.o_proj.cols,
                                hc,
                            );
                        }
                        enc.memoryBarrier();
                    } else if (!use_f16_hyper and !self.useW8A8Nax(seq_len) and seq_len <= 8 and (cfg.qDim() % HINT8_BLOCK_SIZE) == 0) {
                        // Fused `attn_out * sigmoid(gate)` + FWHT-256 -> `x_rot_buf` (kills 11 dispatches + 11 barriers!)
                        try self.qwen4_kernels.encodeAttnSigmoidGateRotateH8(
                            enc,
                            BufferSlice.whole(&self.attn_out),
                            BufferSlice.whole(&self.gate_buf),
                            BufferSlice.whole(&self.x_rot_buf),
                            seq_len,
                            cfg.qDim(),
                        );
                        enc.memoryBarrier();
                        if (seq_len == 1) {
                            try self.qwen4_kernels.encodeH8MvHcInject(
                                enc,
                                BufferSlice.whole(&self.x_rot_buf),
                                aw.o_proj.weightsSlice(),
                                aw.o_proj.scalesSlice(),
                                BufferSlice.whole(&self.hc_inject),
                                BufferSlice.whole(&self.hyper_buf),
                                aw.o_proj.rows_per_expert,
                                aw.o_proj.cols,
                                hc,
                            );
                        } else {
                            try self.qwen4_kernels.encodeH8SmallMHcInject(
                                enc,
                                BufferSlice.whole(&self.x_rot_buf),
                                aw.o_proj.weightsSlice(),
                                aw.o_proj.scalesSlice(),
                                BufferSlice.whole(&self.hc_inject),
                                BufferSlice.whole(&self.hyper_buf),
                                seq_len,
                                aw.o_proj.rows_per_expert,
                                aw.o_proj.cols,
                                hc,
                            );
                        }
                        enc.memoryBarrier();
                    } else if (self.useW8A8Nax(seq_len) and (cfg.qDim() % HINT8_BLOCK_SIZE) == 0) {
                        if (!qsa_x_i8_ready) {
                            // Fused `attn_out * sigmoid(gate)` + FWHT-256 + per-row i8 quant -> `x_i8_buf` / `x_scales_buf` (kills 10 barriers!)
                            try self.qwen4_kernels.encodeAttnSigmoidGateFwhtI8(
                                enc,
                                BufferSlice.whole(&self.attn_out),
                                BufferSlice.whole(&self.gate_buf),
                                BufferSlice.whole(&self.x_i8_buf),
                                BufferSlice.whole(&self.x_scales_buf),
                                seq_len,
                                cfg.qDim(),
                            );
                            enc.memoryBarrier();
                        }
                        if (!use_f16_hyper and seq_len <= 64 and (aw.o_proj.rows_per_expert % 32) == 0 and
                            self.qwen4_kernels.matmul_i8_w8a8_nax_pc_narrow_hc_inject_16x32 != null)
                        {
                            try self.qwen4_kernels.encodeMatmulI8W8A8NaxNarrowHcInject(
                                enc,
                                BufferSlice.whole(&self.x_i8_buf),
                                BufferSlice.whole(&self.x_scales_buf),
                                aw.o_proj.weightsSlice(),
                                aw.o_proj.scalesSlice(),
                                BufferSlice.whole(&self.hc_inject),
                                BufferSlice.whole(&self.hyper_buf),
                                seq_len,
                                aw.o_proj.rows_per_expert,
                                aw.o_proj.cols,
                                hc,
                            );
                            enc.memoryBarrier();
                        } else if (use_f16_hyper and self.qwen4_kernels.matmul_i8_w8a8_nax_pc_layouts_hc_inject_f16 != null) {
                            try self.qwen4_kernels.encodeMatmulI8W8A8NaxLayoutsHcInjectF16(
                                enc,
                                BufferSlice.whole(&self.x_i8_buf),
                                BufferSlice.whole(&self.x_scales_buf),
                                aw.o_proj.weightsSlice(),
                                aw.o_proj.scalesSlice(),
                                BufferSlice.whole(&self.hc_inject),
                                BufferSlice.whole(&self.hyper_buf),
                                seq_len,
                                aw.o_proj.rows_per_expert,
                                aw.o_proj.cols,
                                hc,
                            );
                            enc.memoryBarrier();
                        } else {
                            try self.encodeHint8LinearPrepared(enc, &aw.o_proj, BufferSlice.whole(&self.sub_out), seq_len);
                            enc.memoryBarrier();
                            if (use_f16_hyper) {
                                try self.qwen4_kernels.encodeHcInjectF16(
                                    enc,
                                    BufferSlice.whole(&self.hyper_buf),
                                    BufferSlice.whole(&self.sub_out),
                                    BufferSlice.whole(&self.hc_inject),
                                    seq_len,
                                    d,
                                    hc,
                                );
                            } else {
                                try self.qwen4_kernels.encodeHcInject(
                                    enc,
                                    BufferSlice.whole(&self.hyper_buf),
                                    BufferSlice.whole(&self.sub_out),
                                    BufferSlice.whole(&self.hc_inject),
                                    seq_len,
                                    d,
                                    hc,
                                );
                            }
                            enc.memoryBarrier();
                        }
                    } else {
                        try self.qwen4_kernels.encodeAttnSigmoidGate(
                            enc,
                            BufferSlice.whole(&self.attn_out),
                            BufferSlice.whole(&self.gate_buf),
                            seq_len * cfg.qDim(),
                        );
                        enc.memoryBarrier();

                        try self.encodeOutProjAndHcInject(enc, BufferSlice.whole(&self.attn_out), &aw.o_proj, seq_len, use_f16_hyper);
                    }
                }
            }
        }

        // 3. MoE hyper-connection + Sparse MoE + Shared Expert -> inject
        if (q4_mtp) |q4| {
            try self.encodeMoeSublayerQ4Mtp(enc, q4, seq_len);
        } else {
            try self.encodeMoeSublayer(enc, lw.?, seq_len, use_f16_hyper);
        }
    }

    fn encodeDecoderLayerBatch(
        self: *Qwen4MetalSession,
        enc: *ComputeEncoder,
        lw: *const MetalLayerWeights,
        li: usize,
        slot_indices: []const usize,
        slot_pos: []const usize,
    ) MetalError!void {
        const cfg = &self.weights.config;
        const b_len = slot_indices.len;
        const d = cfg.hidden_size;
        const hc = cfg.hc_count;

        // 1. Shared Attention HC across all B streams (single weight read!)
        try self.encodeHcForward(enc, &lw.attn_hc, b_len, false);

        // 2. Shared In-Proj -> Concurrent Per-Slot GDN/QSA -> Shared Out-Proj + HC Inject
        switch (lw.attn) {
            .linear_attention => |*gw| {
                try self.encodeHint8Prepare(enc, BufferSlice.whole(&self.mixed_buf), b_len, d);
                enc.memoryBarrier();
                try self.encodeHint8StackedPrepared(
                    enc,
                    &gw.in_proj_bank,
                    BufferSlice.whole(&self.gdn_qkv),
                    BufferSlice.whole(&self.gdn_z),
                    BufferSlice.whole(&self.gdn_b),
                    BufferSlice.whole(&self.gdn_a),
                    b_len,
                );
                enc.memoryBarrier();

                const gate_mode: u32 = if (cfg.output_gate_type == .sigmoid) 1 else 0;
                const can_fuse_gdn_hd128 = (cfg.linear_key_head_dim == 128 and cfg.linear_value_head_dim == 128 and cfg.linear_conv_kernel_dim == 4);
                const can_dvsplit_b1_inline = (b_len == 1) and can_fuse_gdn_hd128 and ((cfg.gdnValueDim() % HINT8_BLOCK_SIZE) == 0);
                const can_pair_hd128 = can_fuse_gdn_hd128 and
                    (cfg.linear_num_value_heads % 2) == 0 and
                    ((cfg.linear_num_value_heads / cfg.linear_num_key_heads) % 2) == 0;
                const can_pair_gdn_fwht = can_pair_hd128 and b_len <= 8 and !self.useW8A8Nax(b_len);

                const qkv_row_bytes: u64 = @as(u64, cfg.gdnConvDim()) * @sizeOf(f32);
                const val_row_bytes: u64 = @as(u64, cfg.gdnValueDim()) * @sizeOf(f32);
                const ab_row_bytes: u64 = @as(u64, cfg.linear_num_value_heads) * @sizeOf(f32);
                var gdn_prepared = false;
                var gdn_injected = false;

                if (can_dvsplit_b1_inline) {
                    const gs = &self.batch_slots[slot_indices[0]].?.layer_states[li].linear_attention;
                    try self.qwen4_kernels.encodeGdnConvStepM1Hd128DvSplit(
                        enc,
                        BufferSlice.whole(&self.gdn_qkv),
                        BufferSlice.whole(&gw.conv1d_weight),
                        BufferSlice.whole(gs.curConv()),
                        BufferSlice.whole(gs.nextConv1()),
                        BufferSlice.whole(&self.gdn_a),
                        BufferSlice.whole(&self.gdn_b),
                        BufferSlice.whole(&gw.a_log),
                        BufferSlice.whole(&gw.dt_bias),
                        BufferSlice.whole(gs.curSsm()),
                        BufferSlice.whole(&self.gdn_out),
                        BufferSlice.whole(&self.gdn_out),
                        BufferSlice.whole(&self.gdn_out),
                        BufferSlice.whole(&self.gdn_out),
                        0,
                        cfg.linear_num_key_heads,
                        cfg.linear_num_value_heads,
                        cfg.rms_norm_eps,
                        gate_mode,
                    );
                    gs.conv_active ^= 1;
                    enc.memoryBarrier();
                    try self.qwen4_kernels.encodeGdnNormGateRotateH8(
                        enc,
                        BufferSlice.whole(&self.gdn_out),
                        BufferSlice.whole(&self.gdn_z),
                        BufferSlice.whole(&gw.norm_weight),
                        BufferSlice.whole(&self.x_rot_buf),
                        1,
                        cfg.gdnValueDim(),
                        gate_mode,
                        cfg.rms_norm_eps,
                    );
                    enc.memoryBarrier();
                    try self.qwen4_kernels.encodeH8MvHcInject(
                        enc,
                        BufferSlice.whole(&self.x_rot_buf),
                        gw.out_proj.weightsSlice(),
                        gw.out_proj.scalesSlice(),
                        BufferSlice.whole(&self.hc_inject),
                        BufferSlice.whole(&self.hyper_buf),
                        gw.out_proj.rows_per_expert,
                        gw.out_proj.cols,
                        hc,
                    );
                    enc.memoryBarrier();
                    gdn_injected = true;
                } else if (can_pair_gdn_fwht) {
                    // Single-dispatch parallel 2-head batched GDN + inline FWHT-256 directly into `x_rot_buf`!
                    var descs: [MAX_BATCH_SLOTS]metal_kernels.GdnBatchSlotDesc = undefined;
                    for (slot_indices, 0..) |si, bi| {
                        const gs = &self.batch_slots[si].?.layer_states[li].linear_attention;
                        descs[bi] = .{
                            .conv_state_in_addr = gs.curConv().gpu_address,
                            .conv_state_out_addr = gs.nextConv1().gpu_address,
                            .ssm_state_addr = gs.curSsm().gpu_address,
                        };
                        gs.conv_active ^= 1;
                    }
                    try self.qwen4_kernels.encodeGdnConvStepBatchHd128Fwht(
                        enc,
                        BufferSlice.whole(&self.gdn_qkv),
                        BufferSlice.whole(&gw.conv1d_weight),
                        BufferSlice.whole(&self.gdn_z),
                        BufferSlice.whole(&self.gdn_a),
                        BufferSlice.whole(&self.gdn_b),
                        BufferSlice.whole(&gw.a_log),
                        BufferSlice.whole(&gw.dt_bias),
                        BufferSlice.whole(&gw.norm_weight),
                        BufferSlice.whole(&self.x_rot_buf),
                        descs[0..b_len],
                        cfg.linear_num_key_heads,
                        cfg.linear_num_value_heads,
                        cfg.rms_norm_eps,
                        gate_mode,
                    );
                    gdn_prepared = true;
                } else if (can_fuse_gdn_hd128) {
                    // Single-dispatch full-occupancy batched GDN (`(nv, B, 1)`, 1-pass S read, zero device fences) -> `gdn_out`!
                    var descs: [MAX_BATCH_SLOTS]metal_kernels.GdnBatchSlotDesc = undefined;
                    for (slot_indices, 0..) |si, bi| {
                        const gs = &self.batch_slots[si].?.layer_states[li].linear_attention;
                        descs[bi] = .{
                            .conv_state_in_addr = gs.curConv().gpu_address,
                            .conv_state_out_addr = gs.nextConv1().gpu_address,
                            .ssm_state_addr = gs.curSsm().gpu_address,
                        };
                        gs.conv_active ^= 1;
                    }
                    try self.qwen4_kernels.encodeGdnConvStepBatchHd128F32(
                        enc,
                        BufferSlice.whole(&self.gdn_qkv),
                        BufferSlice.whole(&gw.conv1d_weight),
                        BufferSlice.whole(&self.gdn_z),
                        BufferSlice.whole(&self.gdn_a),
                        BufferSlice.whole(&self.gdn_b),
                        BufferSlice.whole(&gw.a_log),
                        BufferSlice.whole(&gw.dt_bias),
                        BufferSlice.whole(&gw.norm_weight),
                        BufferSlice.whole(&self.gdn_out),
                        descs[0..b_len],
                        cfg.linear_num_key_heads,
                        cfg.linear_num_value_heads,
                        cfg.rms_norm_eps,
                        gate_mode,
                    );
                } else {
                    // Generic head-dim path (e.g. dk=dv=64): concurrent conv -> 1 barrier -> concurrent step!
                    for (slot_indices, 0..) |si, bi| {
                        const gs = &self.batch_slots[si].?.layer_states[li].linear_attention;
                        const bi64: u64 = @intCast(bi);
                        try self.qwen38_kernels.encodeGdnConv1dSilu(
                            enc,
                            BufferSlice.at(&self.gdn_qkv, bi64 * qkv_row_bytes),
                            BufferSlice.whole(&gw.conv1d_weight),
                            BufferSlice.whole(gs.curConv()),
                            BufferSlice.at(&self.gdn_qkv_conv, bi64 * qkv_row_bytes),
                            1,
                            cfg.gdnConvDim(),
                            cfg.linear_conv_kernel_dim,
                        );
                    }
                    enc.memoryBarrier();
                    for (slot_indices, 0..) |si, bi| {
                        const gs = &self.batch_slots[si].?.layer_states[li].linear_attention;
                        const bi64: u64 = @intCast(bi);
                        try self.qwen38_kernels.encodeGdnStepOrPrefillWithGate(
                            enc,
                            BufferSlice.at(&self.gdn_qkv_conv, bi64 * qkv_row_bytes),
                            BufferSlice.at(&self.gdn_z, bi64 * val_row_bytes),
                            BufferSlice.at(&self.gdn_a, bi64 * ab_row_bytes),
                            BufferSlice.at(&self.gdn_b, bi64 * ab_row_bytes),
                            BufferSlice.whole(&gw.a_log),
                            BufferSlice.whole(&gw.dt_bias),
                            BufferSlice.whole(&gw.norm_weight),
                            BufferSlice.whole(gs.curSsm()),
                            BufferSlice.at(&self.gdn_out, bi64 * val_row_bytes),
                            1,
                            cfg.linear_num_key_heads,
                            cfg.linear_num_value_heads,
                            cfg.linear_key_head_dim,
                            cfg.linear_value_head_dim,
                            cfg.rms_norm_eps,
                            false,
                            gate_mode,
                        );
                    }
                }

                if (!gdn_injected) {
                    enc.memoryBarrier();
                    if (gdn_prepared) {
                        if (b_len == 1) {
                            try self.qwen4_kernels.encodeH8MvHcInject(
                                enc,
                                BufferSlice.whole(&self.x_rot_buf),
                                gw.out_proj.weightsSlice(),
                                gw.out_proj.scalesSlice(),
                                BufferSlice.whole(&self.hc_inject),
                                BufferSlice.whole(&self.hyper_buf),
                                gw.out_proj.rows_per_expert,
                                gw.out_proj.cols,
                                hc,
                            );
                        } else {
                            try self.qwen4_kernels.encodeH8SmallMHcInject(
                                enc,
                                BufferSlice.whole(&self.x_rot_buf),
                                gw.out_proj.weightsSlice(),
                                gw.out_proj.scalesSlice(),
                                BufferSlice.whole(&self.hc_inject),
                                BufferSlice.whole(&self.hyper_buf),
                                b_len,
                                gw.out_proj.rows_per_expert,
                                gw.out_proj.cols,
                                hc,
                            );
                        }
                        enc.memoryBarrier();
                    } else {
                        try self.encodeOutProjAndHcInject(enc, BufferSlice.whole(&self.gdn_out), &gw.out_proj, b_len, false);
                    }
                }
            },
            .full_attention => |*aw| {
                try self.encodeHint8Prepare(enc, BufferSlice.whole(&self.mixed_buf), b_len, d);
                enc.memoryBarrier();
                try self.encodeHint8StackedPrepared(
                    enc,
                    &aw.qkv_idx_bank,
                    BufferSlice.whole(&self.q_gate_buf),
                    BufferSlice.whole(&self.k_buf),
                    BufferSlice.whole(&self.v_buf),
                    BufferSlice.whole(&self.idx_qk_buf),
                    b_len,
                );
                enc.memoryBarrier();

                const qg_row_bytes: u64 = @as(u64, cfg.qProjOutDim()) * @sizeOf(f32);
                const q_row_bytes: u64 = @as(u64, cfg.qDim()) * @sizeOf(f32);
                const kv_row_bytes: u64 = @as(u64, cfg.kvDim()) * @sizeOf(f32);
                const idx_qk_row_bytes: u64 = @as(u64, cfg.indexerProjOutDim()) * @sizeOf(f32);
                const idx_q_row_bytes: u64 = @as(u64, cfg.indexer_n_heads * cfg.indexer_head_dim) * @sizeOf(f32);
                const max_sel = cfg.indexerBlockTopK() + 1;
                const can_fuse_shape = (cfg.head_dim == 256 and cfg.rotaryDim() == 64);

                // Batched Q RMSNorm + RoPE + K-prep/KV-write + Indexer prep (single dispatch per stage when B > 1!)
                const r_comp = cfg.indexer_compress_ratio;
                const raw_k_row_bytes: u64 = @as(u64, cfg.indexer_head_dim) * @sizeOf(f16);
                var any_unfused_kv = false;
                var any_new_blks = false;
                var any_sparse = false;
                var any_sparse_blocks = false;
                if (b_len > 1) {
                    var prep_descs: [MAX_BATCH_SLOTS]metal_kernels.QsaBatchPrepSlotDesc = undefined;
                    var all_fused_i8 = can_fuse_shape;
                    for (slot_indices, 0..) |si, bi| {
                        const qs = &self.batch_slots[si].?.layer_states[li].full_attention;
                        const p_off = slot_pos[bi];
                        const kv_len_b = p_off + 1;
                        const tail_len = p_off % r_comp;
                        const completes_blk = (kv_len_b / r_comp > p_off / r_comp);
                        if (qs.kv_precision != .i8) all_fused_i8 = false;
                        const rk_addr: u64 = if (completes_blk) blk_addr: {
                            const scratch_row_off = bi * r_comp;
                            if (tail_len > 0) {
                                try self.qwen4_kernels.encodeCopyF16Rows(
                                    enc,
                                    BufferSlice.whole(qs.curTail()),
                                    BufferSlice.whole(&self.idx_raw_k_scratch),
                                    0,
                                    scratch_row_off,
                                    tail_len,
                                    cfg.indexer_head_dim,
                                );
                            }
                            break :blk_addr self.idx_raw_k_scratch.gpu_address + @as(u64, scratch_row_off) * raw_k_row_bytes;
                        } else qs.curTail().gpu_address;
                        prep_descs[bi] = .{
                            .k_cache_addr = qs.k_cache.gpu_address,
                            .v_cache_addr = qs.v_cache.gpu_address,
                            .k_scales_addr = if (qs.k_scales) |b| b.gpu_address else 0,
                            .v_scales_addr = if (qs.v_scales) |b| b.gpu_address else 0,
                            .idx_raw_k_addr = rk_addr,
                            .pos_offset = @intCast(p_off),
                            .max_seq = @intCast(qs.padded_seq),
                            .idx_raw_k_row = @intCast(tail_len),
                        };
                        if (completes_blk) any_new_blks = true;
                        if (kv_len_b > cfg.indexer_budget) {
                            any_sparse = true;
                            if (kv_len_b / r_comp > 0) any_sparse_blocks = true;
                        }
                    }
                    try self.qwen4_kernels.encodeQsaPrepQBatch(
                        enc,
                        BufferSlice.whole(&self.q_gate_buf),
                        BufferSlice.whole(&aw.q_norm),
                        BufferSlice.whole(&self.q_buf),
                        BufferSlice.whole(&self.gate_buf),
                        prep_descs[0..b_len],
                        cfg.num_attention_heads,
                        cfg.head_dim,
                        cfg.rotaryDim(),
                        cfg.rope_theta,
                        cfg.rms_norm_eps,
                    );
                    if (all_fused_i8) {
                        try self.qwen4_kernels.encodeQsaPrepKKvWriteBatchI8G64(
                            enc,
                            BufferSlice.whole(&self.k_buf),
                            BufferSlice.whole(&self.v_buf),
                            BufferSlice.whole(&aw.k_norm),
                            prep_descs[0..b_len],
                            cfg.num_key_value_heads,
                            cfg.head_dim,
                            cfg.rotaryDim(),
                            cfg.rope_theta,
                            cfg.rms_norm_eps,
                        );
                    } else {
                        for (slot_indices, 0..) |si, bi| {
                            const qs = &self.batch_slots[si].?.layer_states[li].full_attention;
                            const bi64: u64 = @intCast(bi);
                            const p_off = slot_pos[bi];
                            if (can_fuse_shape and qs.kv_precision == .i8) {
                                try self.qwen4_kernels.encodeQsaPrepKKvWriteI8G64(
                                    enc,
                                    BufferSlice.at(&self.k_buf, bi64 * kv_row_bytes),
                                    BufferSlice.at(&self.v_buf, bi64 * kv_row_bytes),
                                    BufferSlice.whole(&aw.k_norm),
                                    BufferSlice.whole(&qs.k_cache),
                                    BufferSlice.whole(&qs.v_cache),
                                    BufferSlice.whole(&qs.k_scales.?),
                                    BufferSlice.whole(&qs.v_scales.?),
                                    1,
                                    cfg.num_key_value_heads,
                                    cfg.head_dim,
                                    cfg.rotaryDim(),
                                    p_off,
                                    p_off,
                                    qs.padded_seq,
                                    cfg.rope_theta,
                                    cfg.rms_norm_eps,
                                    .{},
                                );
                            } else {
                                any_unfused_kv = true;
                                try self.qwen4_kernels.encodeQsaPrepK(
                                    enc,
                                    BufferSlice.at(&self.k_buf, bi64 * kv_row_bytes),
                                    BufferSlice.whole(&aw.k_norm),
                                    1,
                                    cfg.num_key_value_heads,
                                    cfg.head_dim,
                                    cfg.rotaryDim(),
                                    p_off,
                                    cfg.rope_theta,
                                    cfg.rms_norm_eps,
                                    .{},
                                );
                            }
                        }
                    }
                    try self.qwen4_kernels.encodeQsaIndexerPrepBatch(
                        enc,
                        BufferSlice.whole(&self.idx_qk_buf),
                        BufferSlice.whole(&aw.indexer_q_norm),
                        BufferSlice.whole(&self.idx_q_buf),
                        prep_descs[0..b_len],
                        cfg.indexer_n_heads,
                        cfg.indexer_head_dim,
                        cfg.rotaryDim(),
                        cfg.rope_theta,
                        cfg.rms_norm_eps,
                    );
                } else {
                    for (slot_indices, 0..) |si, bi| {
                        const qs = &self.batch_slots[si].?.layer_states[li].full_attention;
                        const bi64: u64 = @intCast(bi);
                        const p_off = slot_pos[bi];
                        const kv_len_b = p_off + 1;
                        try self.qwen4_kernels.encodeQsaPrepQ(
                            enc,
                            BufferSlice.at(&self.q_gate_buf, bi64 * qg_row_bytes),
                            BufferSlice.whole(&aw.q_norm),
                            BufferSlice.at(&self.q_buf, bi64 * q_row_bytes),
                            BufferSlice.at(&self.gate_buf, bi64 * q_row_bytes),
                            1,
                            cfg.num_attention_heads,
                            cfg.head_dim,
                            cfg.rotaryDim(),
                            p_off,
                            cfg.rope_theta,
                            cfg.rms_norm_eps,
                            .{},
                        );
                        if (can_fuse_shape and qs.kv_precision == .i8) {
                            try self.qwen4_kernels.encodeQsaPrepKKvWriteI8G64(
                                enc,
                                BufferSlice.at(&self.k_buf, bi64 * kv_row_bytes),
                                BufferSlice.at(&self.v_buf, bi64 * kv_row_bytes),
                                BufferSlice.whole(&aw.k_norm),
                                BufferSlice.whole(&qs.k_cache),
                                BufferSlice.whole(&qs.v_cache),
                                BufferSlice.whole(&qs.k_scales.?),
                                BufferSlice.whole(&qs.v_scales.?),
                                1,
                                cfg.num_key_value_heads,
                                cfg.head_dim,
                                cfg.rotaryDim(),
                                p_off,
                                p_off,
                                qs.padded_seq,
                                cfg.rope_theta,
                                cfg.rms_norm_eps,
                                .{},
                            );
                        } else {
                            any_unfused_kv = true;
                            try self.qwen4_kernels.encodeQsaPrepK(
                                enc,
                                BufferSlice.at(&self.k_buf, bi64 * kv_row_bytes),
                                BufferSlice.whole(&aw.k_norm),
                                1,
                                cfg.num_key_value_heads,
                                cfg.head_dim,
                                cfg.rotaryDim(),
                                p_off,
                                cfg.rope_theta,
                                cfg.rms_norm_eps,
                                .{},
                            );
                        }
                        const tail_len = p_off % r_comp;
                        const completes_blk = (kv_len_b / r_comp > p_off / r_comp);
                        const rk_dst: BufferSlice = if (completes_blk) blk_dst: {
                            const scratch_row_off = bi * r_comp;
                            if (tail_len > 0) {
                                try self.qwen4_kernels.encodeCopyF16Rows(
                                    enc,
                                    BufferSlice.whole(qs.curTail()),
                                    BufferSlice.whole(&self.idx_raw_k_scratch),
                                    0,
                                    scratch_row_off,
                                    tail_len,
                                    cfg.indexer_head_dim,
                                );
                            }
                            break :blk_dst BufferSlice.at(&self.idx_raw_k_scratch, @as(u64, scratch_row_off) * raw_k_row_bytes);
                        } else BufferSlice.whole(qs.curTail());
                        try self.qwen4_kernels.encodeQsaIndexerPrep(
                            enc,
                            BufferSlice.at(&self.idx_qk_buf, bi64 * idx_qk_row_bytes),
                            BufferSlice.whole(&aw.indexer_q_norm),
                            BufferSlice.at(&self.idx_q_buf, bi64 * idx_q_row_bytes),
                            rk_dst,
                            1,
                            cfg.indexer_n_heads,
                            cfg.indexer_head_dim,
                            cfg.rotaryDim(),
                            tail_len,
                            p_off,
                            cfg.rope_theta,
                            cfg.rms_norm_eps,
                            .{},
                        );
                        if (completes_blk) any_new_blks = true;
                        if (kv_len_b > cfg.indexer_budget) {
                            any_sparse = true;
                            if (kv_len_b / r_comp > 0) any_sparse_blocks = true;
                        }
                    }
                }
                enc.memoryBarrier();

                if (any_unfused_kv or any_new_blks) {
                    for (slot_indices, 0..) |si, bi| {
                        const qs = &self.batch_slots[si].?.layer_states[li].full_attention;
                        const bi64: u64 = @intCast(bi);
                        const p_off = slot_pos[bi];
                        const kv_len_b = p_off + 1;
                        if (!(can_fuse_shape and qs.kv_precision == .i8)) {
                            if (qs.kv_precision == .i8) {
                                try self.qwen4_kernels.encodeQsaKvWriteI8G64(
                                    enc,
                                    BufferSlice.at(&self.k_buf, bi64 * kv_row_bytes),
                                    BufferSlice.at(&self.v_buf, bi64 * kv_row_bytes),
                                    BufferSlice.whole(&qs.k_cache),
                                    BufferSlice.whole(&qs.v_cache),
                                    BufferSlice.whole(&qs.k_scales.?),
                                    BufferSlice.whole(&qs.v_scales.?),
                                    1,
                                    cfg.num_key_value_heads,
                                    cfg.head_dim,
                                    p_off,
                                    qs.padded_seq,
                                );
                            } else {
                                try self.qwen38_kernels.encodeKvWriteF32(
                                    enc,
                                    BufferSlice.at(&self.k_buf, bi64 * kv_row_bytes),
                                    BufferSlice.at(&self.v_buf, bi64 * kv_row_bytes),
                                    BufferSlice.whole(&qs.k_cache),
                                    BufferSlice.whole(&qs.v_cache),
                                    1,
                                    cfg.num_key_value_heads,
                                    cfg.head_dim,
                                    p_off,
                                    qs.padded_seq,
                                );
                            }
                        }
                        const first_blk = p_off / r_comp;
                        const end_blk = kv_len_b / r_comp;
                        const num_new_blks = if (end_blk > first_blk) end_blk - first_blk else 0;
                        if (num_new_blks > 0) {
                            try self.qwen4_kernels.encodeQsaUpdateBlockKeys(
                                enc,
                                BufferSlice.at(&self.idx_raw_k_scratch, @as(u64, bi * r_comp) * raw_k_row_bytes),
                                BufferSlice.whole(&aw.indexer_k_norm),
                                BufferSlice.whole(&qs.idx_block_k),
                                cfg.indexer_head_dim,
                                cfg.rotaryDim(),
                                r_comp,
                                first_blk,
                                num_new_blks,
                                cfg.rope_theta,
                                cfg.rms_norm_eps,
                            );
                        }
                    }
                    enc.memoryBarrier();
                }

                // 2-phase concurrent sparse block scoring & selection across all sparse slots
                const scores_stride_bytes: u64 = @as(u64, self.idx_scores_max_blocks) * @sizeOf(f32);
                const sel_stride_bytes: u64 = @as(u64, max_sel) * @sizeOf(u32);
                if (any_sparse_blocks) {
                    for (slot_indices, 0..) |si, bi| {
                        const kv_len_b = slot_pos[bi] + 1;
                        if (kv_len_b <= cfg.indexer_budget) continue;
                        const qs = &self.batch_slots[si].?.layer_states[li].full_attention;
                        const bi64: u64 = @intCast(bi);
                        try self.qwen4_kernels.encodeQsaScoreBlocksOnly(
                            enc,
                            BufferSlice.at(&self.idx_q_buf, bi64 * idx_q_row_bytes),
                            BufferSlice.whole(&qs.idx_block_k),
                            BufferSlice.at(&self.idx_scores_buf, bi64 * scores_stride_bytes),
                            1,
                            cfg.indexer_n_heads,
                            cfg.indexer_head_dim,
                            cfg.indexer_compress_ratio,
                            cfg.indexerBlockTopK(),
                            slot_pos[bi],
                            kv_len_b,
                        );
                    }
                    enc.memoryBarrier();
                }
                if (any_sparse) {
                    const part_blk_stride: u64 = @as(u64, metal_kernels.QSA_TOPK_MULTI_SPLITS * @max(@as(usize, 1), cfg.indexerBlockTopK())) * @sizeOf(u32);
                    const part_cnt_stride: u64 = @as(u64, metal_kernels.QSA_TOPK_MULTI_SPLITS) * @sizeOf(u32);
                    for (slot_indices, 0..) |_, bi| {
                        const kv_len_b = slot_pos[bi] + 1;
                        if (kv_len_b <= cfg.indexer_budget) continue;
                        const bi64: u64 = @intCast(bi);
                        const max_comp = kv_len_b / cfg.indexer_compress_ratio;
                        if (max_comp > 8192 and cfg.indexerBlockTopK() <= 512) {
                            try self.qwen4_kernels.encodeQsaSelectTopkMulti(
                                enc,
                                BufferSlice.at(&self.idx_scores_buf, bi64 * scores_stride_bytes),
                                BufferSlice.at(&self.qsa_topk_part_blks, bi64 * part_blk_stride),
                                BufferSlice.at(&self.qsa_topk_part_scores, bi64 * part_blk_stride),
                                BufferSlice.at(&self.qsa_topk_part_counts, bi64 * part_cnt_stride),
                                BufferSlice.at(&self.idx_sel_buf, bi64 * sel_stride_bytes),
                                BufferSlice.at(&self.idx_num_sel_buf, bi64 * @sizeOf(u32)),
                                1,
                                cfg.indexer_n_heads,
                                cfg.indexer_head_dim,
                                cfg.indexer_compress_ratio,
                                cfg.indexerBlockTopK(),
                                slot_pos[bi],
                                kv_len_b,
                            );
                        } else {
                            try self.qwen4_kernels.encodeQsaSelectTopkOnly(
                                enc,
                                BufferSlice.at(&self.idx_scores_buf, bi64 * scores_stride_bytes),
                                BufferSlice.at(&self.idx_sel_buf, bi64 * sel_stride_bytes),
                                BufferSlice.at(&self.idx_num_sel_buf, bi64 * @sizeOf(u32)),
                                1,
                                cfg.indexer_n_heads,
                                cfg.indexer_head_dim,
                                cfg.indexer_compress_ratio,
                                cfg.indexerBlockTopK(),
                                slot_pos[bi],
                                kv_len_b,
                            );
                        }
                    }
                    enc.memoryBarrier();
                }

                // Single-dispatch Batched GQA Split-K SDPA across all B slots (dense + sparse mixed in 1 grid!)
                const slot_max_splits: usize = if (b_len <= 2) QSA_BATCH_MAX_SPLITS else QSA_DECODE_SPLITS;
                const pout_slot_bytes: u64 = @as(u64, slot_max_splits * cfg.num_attention_heads * cfg.head_dim) * @sizeOf(f32);
                const pml_slot_bytes: u64 = @as(u64, slot_max_splits * cfg.num_attention_heads * 2) * @sizeOf(f32);
                var slot_splits: [MAX_BATCH_SLOTS]usize = @splat(1);
                var slot_needs_merge: [MAX_BATCH_SLOTS]bool = @splat(false);
                var any_merge = false;
                var sdpa_descs: [MAX_BATCH_SLOTS]metal_kernels.QsaBatchSdpaSlotDesc = undefined;
                var used_batch_sdpa_gqa_i8 = false;

                const can_batch_gqa_i8_shape = b_len > 1 and Qwen4KernelLib.canUseQsaSdpaSplitKGqa2I8(
                    cfg.num_attention_heads,
                    cfg.num_key_value_heads,
                    cfg.head_dim,
                    true,
                );
                var all_slots_i8 = can_batch_gqa_i8_shape;
                if (all_slots_i8) {
                    for (slot_indices) |si| {
                        if (self.batch_slots[si].?.layer_states[li].full_attention.kv_precision != .i8) {
                            all_slots_i8 = false;
                            break;
                        }
                    }
                }

                if (all_slots_i8) {
                    var grid_max_splits: usize = 1;
                    for (slot_indices, 0..) |si, bi| {
                        const qs = &self.batch_slots[si].?.layer_states[li].full_attention;
                        const p_off = slot_pos[bi];
                        const kv_len_b = p_off + 1;
                        const is_sparse_b = kv_len_b > cfg.indexer_budget;
                        const splits: usize = if (is_sparse_b)
                            (if (b_len <= 2) QSA_BATCH_MAX_SPLITS else QSA_DECODE_SPLITS)
                        else blk: {
                            const total_blks = (kv_len_b + 31) / 32;
                            break :blk if (b_len <= 2 and total_blks >= 32) QSA_BATCH_MAX_SPLITS else if (total_blks >= 16) QSA_DECODE_SPLITS else if (total_blks >= 4) 4 else 1;
                        };
                        slot_splits[bi] = splits;
                        if (splits > grid_max_splits) grid_max_splits = splits;
                        if (splits > 1) {
                            slot_needs_merge[bi] = true;
                            any_merge = true;
                        }
                        sdpa_descs[bi] = .{
                            .k_cache_addr = qs.k_cache.gpu_address,
                            .v_cache_addr = qs.v_cache.gpu_address,
                            .k_scales_addr = qs.k_scales.?.gpu_address,
                            .v_scales_addr = qs.v_scales.?.gpu_address,
                            .pos_offset = @intCast(p_off),
                            .kv_len = @intCast(kv_len_b),
                            .max_seq = @intCast(qs.padded_seq),
                            .num_splits = @intCast(splits),
                            .is_sparse = if (is_sparse_b) 1 else 0,
                        };
                    }
                    try self.qwen4_kernels.encodeQsaSdpaSplitKBatchGqaI8Stage1(
                        enc,
                        BufferSlice.whole(&self.q_buf),
                        BufferSlice.whole(&self.idx_sel_buf),
                        BufferSlice.whole(&self.idx_num_sel_buf),
                        BufferSlice.whole(&self.sdpa_partial_out),
                        BufferSlice.whole(&self.sdpa_partial_ml),
                        BufferSlice.whole(&self.attn_out),
                        sdpa_descs[0..b_len],
                        cfg.num_attention_heads,
                        cfg.num_key_value_heads,
                        cfg.head_dim,
                        cfg.indexer_compress_ratio,
                        max_sel,
                        slot_max_splits,
                        grid_max_splits,
                    );
                    used_batch_sdpa_gqa_i8 = true;
                } else for (slot_indices, 0..) |si, bi| {
                    const qs = &self.batch_slots[si].?.layer_states[li].full_attention;
                    const bi64: u64 = @intCast(bi);
                    const p_off = slot_pos[bi];
                    const kv_len_b = p_off + 1;
                    const q_slice = BufferSlice.at(&self.q_buf, bi64 * q_row_bytes);
                    const out_slice = BufferSlice.at(&self.attn_out, bi64 * q_row_bytes);
                    const pout_slice = BufferSlice.at(&self.sdpa_partial_out, bi64 * pout_slot_bytes);
                    const pml_slice = BufferSlice.at(&self.sdpa_partial_ml, bi64 * pml_slot_bytes);

                    if (kv_len_b > cfg.indexer_budget) {
                        const splits: usize = if (b_len <= 2) QSA_BATCH_MAX_SPLITS else QSA_DECODE_SPLITS;
                        slot_splits[bi] = splits;
                        if (Qwen4KernelLib.canUseQsaSdpaSplitKGqa2I8(
                            cfg.num_attention_heads,
                            cfg.num_key_value_heads,
                            cfg.head_dim,
                            qs.kv_precision == .i8,
                        )) {
                            try self.qwen4_kernels.encodeQsaSdpaSplitKGqaI8Stage1(
                                enc,
                                q_slice,
                                BufferSlice.whole(&qs.k_cache),
                                BufferSlice.whole(&qs.v_cache),
                                BufferSlice.whole(&qs.k_scales.?),
                                BufferSlice.whole(&qs.v_scales.?),
                                BufferSlice.at(&self.idx_sel_buf, bi64 * sel_stride_bytes),
                                BufferSlice.at(&self.idx_num_sel_buf, bi64 * @sizeOf(u32)),
                                pout_slice,
                                pml_slice,
                                out_slice,
                                1,
                                kv_len_b,
                                cfg.num_attention_heads,
                                cfg.num_key_value_heads,
                                cfg.head_dim,
                                p_off,
                                cfg.indexer_compress_ratio,
                                qs.padded_seq,
                                max_sel,
                                splits,
                            );
                        } else {
                            try self.qwen4_kernels.encodeQsaSdpaSplitKStage1(
                                enc,
                                q_slice,
                                BufferSlice.whole(&qs.k_cache),
                                BufferSlice.whole(&qs.v_cache),
                                if (qs.k_scales) |*b| BufferSlice.whole(b) else null,
                                if (qs.v_scales) |*b| BufferSlice.whole(b) else null,
                                BufferSlice.at(&self.idx_sel_buf, bi64 * sel_stride_bytes),
                                BufferSlice.at(&self.idx_num_sel_buf, bi64 * @sizeOf(u32)),
                                pout_slice,
                                pml_slice,
                                out_slice,
                                1,
                                kv_len_b,
                                cfg.num_attention_heads,
                                cfg.num_key_value_heads,
                                cfg.head_dim,
                                p_off,
                                cfg.indexer_compress_ratio,
                                qs.padded_seq,
                                max_sel,
                                splits,
                            );
                        }
                        if (splits > 1) {
                            slot_needs_merge[bi] = true;
                            any_merge = true;
                        }
                    } else {
                        const total_blks = (kv_len_b + 31) / 32;
                        const splits: usize = if (b_len <= 2 and total_blks >= 32) QSA_BATCH_MAX_SPLITS else if (total_blks >= 16) QSA_DECODE_SPLITS else if (total_blks >= 4) 4 else 1;
                        slot_splits[bi] = splits;
                        if (splits >= 4 and Qwen4KernelLib.canUseQsaSdpaSplitKGqa2I8(
                            cfg.num_attention_heads,
                            cfg.num_key_value_heads,
                            cfg.head_dim,
                            qs.kv_precision == .i8,
                        )) {
                            try self.qwen4_kernels.encodeQsaSdpaDenseSplitKGqaI8Stage1(
                                enc,
                                q_slice,
                                BufferSlice.whole(&qs.k_cache),
                                BufferSlice.whole(&qs.v_cache),
                                BufferSlice.whole(&qs.k_scales.?),
                                BufferSlice.whole(&qs.v_scales.?),
                                pout_slice,
                                pml_slice,
                                out_slice,
                                1,
                                kv_len_b,
                                cfg.num_attention_heads,
                                cfg.num_key_value_heads,
                                cfg.head_dim,
                                p_off,
                                qs.padded_seq,
                                splits,
                            );
                            slot_needs_merge[bi] = true;
                            any_merge = true;
                        } else if (qs.kv_precision == .i8) {
                            try self.qwen4_kernels.encodeQsaSdpaDenseSplitKI8Stage1(
                                enc,
                                q_slice,
                                BufferSlice.whole(&qs.k_cache),
                                BufferSlice.whole(&qs.v_cache),
                                BufferSlice.whole(&qs.k_scales.?),
                                BufferSlice.whole(&qs.v_scales.?),
                                pout_slice,
                                pml_slice,
                                out_slice,
                                1,
                                kv_len_b,
                                cfg.num_attention_heads,
                                cfg.num_key_value_heads,
                                cfg.head_dim,
                                p_off,
                                qs.padded_seq,
                                splits,
                            );
                            if (splits > 1) {
                                slot_needs_merge[bi] = true;
                                any_merge = true;
                            }
                        } else {
                            try self.fast_kernels.encodeDenseSdpaDecodeSplitKF32(
                                enc,
                                q_slice,
                                BufferSlice.whole(&qs.k_cache),
                                BufferSlice.whole(&qs.v_cache),
                                pout_slice,
                                pml_slice,
                                out_slice,
                                1,
                                kv_len_b,
                                cfg.num_attention_heads,
                                cfg.num_key_value_heads,
                                cfg.head_dim,
                                p_off,
                                32,
                                qs.padded_seq,
                                splits,
                            );
                        }
                    }
                }

                // Shared Attention Merge + Sigmoid Gate + O Proj + HC Inject across all B streams
                if (b_len <= 8 and !self.useW8A8Nax(b_len) and cfg.head_dim == 256 and (cfg.qDim() % HINT8_BLOCK_SIZE) == 0) {
                    enc.memoryBarrier();
                    if (used_batch_sdpa_gqa_i8) {
                        try self.qwen4_kernels.encodeQsaSdpaSplitKMergeGateFwhtBatch(
                            enc,
                            BufferSlice.whole(&self.sdpa_partial_out),
                            BufferSlice.whole(&self.sdpa_partial_ml),
                            BufferSlice.whole(&self.attn_out),
                            BufferSlice.whole(&self.gate_buf),
                            BufferSlice.whole(&self.x_rot_buf),
                            sdpa_descs[0..b_len],
                            cfg.num_attention_heads,
                            cfg.head_dim,
                            slot_max_splits,
                        );
                    } else {
                        for (0..b_len) |bi| {
                            const bi64: u64 = @intCast(bi);
                            if (slot_needs_merge[bi]) {
                                try self.qwen4_kernels.encodeQsaSdpaSplitKMergeGateFwht(
                                    enc,
                                    BufferSlice.at(&self.sdpa_partial_out, bi64 * pout_slot_bytes),
                                    BufferSlice.at(&self.sdpa_partial_ml, bi64 * pml_slot_bytes),
                                    BufferSlice.at(&self.gate_buf, bi64 * q_row_bytes),
                                    BufferSlice.at(&self.x_rot_buf, bi64 * q_row_bytes),
                                    1,
                                    cfg.num_attention_heads,
                                    cfg.head_dim,
                                    slot_splits[bi],
                                );
                            } else {
                                try self.qwen4_kernels.encodeAttnSigmoidGateRotateH8(
                                    enc,
                                    BufferSlice.at(&self.attn_out, bi64 * q_row_bytes),
                                    BufferSlice.at(&self.gate_buf, bi64 * q_row_bytes),
                                    BufferSlice.at(&self.x_rot_buf, bi64 * q_row_bytes),
                                    1,
                                    cfg.qDim(),
                                );
                            }
                        }
                    }
                    enc.memoryBarrier();
                    if (b_len == 1) {
                        try self.qwen4_kernels.encodeH8MvHcInject(
                            enc,
                            BufferSlice.whole(&self.x_rot_buf),
                            aw.o_proj.weightsSlice(),
                            aw.o_proj.scalesSlice(),
                            BufferSlice.whole(&self.hc_inject),
                            BufferSlice.whole(&self.hyper_buf),
                            aw.o_proj.rows_per_expert,
                            aw.o_proj.cols,
                            hc,
                        );
                    } else {
                        try self.qwen4_kernels.encodeH8SmallMHcInject(
                            enc,
                            BufferSlice.whole(&self.x_rot_buf),
                            aw.o_proj.weightsSlice(),
                            aw.o_proj.scalesSlice(),
                            BufferSlice.whole(&self.hc_inject),
                            BufferSlice.whole(&self.hyper_buf),
                            b_len,
                            aw.o_proj.rows_per_expert,
                            aw.o_proj.cols,
                            hc,
                        );
                    }
                    enc.memoryBarrier();
                } else if (self.useW8A8Nax(b_len) and (cfg.qDim() % HINT8_BLOCK_SIZE) == 0 and
                    self.qwen4_kernels.canUseQsaSdpaSplitKMergeGateFwhtI8(cfg.num_attention_heads, cfg.head_dim))
                {
                    // Fused Split-K Merge + Sigmoid Gate + FWHT-256 + per-row INT8 quant across all B slots (1 dispatch!)
                    enc.memoryBarrier();
                    if (used_batch_sdpa_gqa_i8) {
                        try self.qwen4_kernels.encodeQsaSdpaSplitKMergeGateFwhtI8Batch(
                            enc,
                            BufferSlice.whole(&self.sdpa_partial_out),
                            BufferSlice.whole(&self.sdpa_partial_ml),
                            BufferSlice.whole(&self.attn_out),
                            BufferSlice.whole(&self.gate_buf),
                            BufferSlice.whole(&self.x_i8_buf),
                            BufferSlice.whole(&self.x_scales_buf),
                            sdpa_descs[0..b_len],
                            cfg.num_attention_heads,
                            cfg.head_dim,
                            slot_max_splits,
                        );
                    } else {
                        const q_i8_row_bytes: u64 = @as(u64, cfg.qDim());
                        for (0..b_len) |bi| {
                            const bi64: u64 = @intCast(bi);
                            if (slot_needs_merge[bi]) {
                                try self.qwen4_kernels.encodeQsaSdpaSplitKMergeGateFwhtI8(
                                    enc,
                                    BufferSlice.at(&self.sdpa_partial_out, bi64 * pout_slot_bytes),
                                    BufferSlice.at(&self.sdpa_partial_ml, bi64 * pml_slot_bytes),
                                    BufferSlice.at(&self.gate_buf, bi64 * q_row_bytes),
                                    BufferSlice.at(&self.x_i8_buf, bi64 * q_i8_row_bytes),
                                    BufferSlice.at(&self.x_scales_buf, bi64 * @sizeOf(f32)),
                                    1,
                                    cfg.num_attention_heads,
                                    cfg.head_dim,
                                    slot_splits[bi],
                                );
                            } else {
                                try self.qwen4_kernels.encodeAttnSigmoidGateFwhtI8(
                                    enc,
                                    BufferSlice.at(&self.attn_out, bi64 * q_row_bytes),
                                    BufferSlice.at(&self.gate_buf, bi64 * q_row_bytes),
                                    BufferSlice.at(&self.x_i8_buf, bi64 * q_i8_row_bytes),
                                    BufferSlice.at(&self.x_scales_buf, bi64 * @sizeOf(f32)),
                                    1,
                                    cfg.qDim(),
                                );
                            }
                        }
                    }
                    enc.memoryBarrier();
                    if ((aw.o_proj.rows_per_expert % 32) == 0 and self.qwen4_kernels.matmul_i8_w8a8_nax_pc_narrow_hc_inject_16x32 != null) {
                        try self.qwen4_kernels.encodeMatmulI8W8A8NaxNarrowHcInject(
                            enc,
                            BufferSlice.whole(&self.x_i8_buf),
                            BufferSlice.whole(&self.x_scales_buf),
                            aw.o_proj.weightsSlice(),
                            aw.o_proj.scalesSlice(),
                            BufferSlice.whole(&self.hc_inject),
                            BufferSlice.whole(&self.hyper_buf),
                            b_len,
                            aw.o_proj.rows_per_expert,
                            aw.o_proj.cols,
                            hc,
                        );
                        enc.memoryBarrier();
                    } else {
                        try self.encodeHint8LinearPrepared(enc, &aw.o_proj, BufferSlice.whole(&self.sub_out), b_len);
                        enc.memoryBarrier();
                        try self.qwen4_kernels.encodeHcInject(
                            enc,
                            BufferSlice.whole(&self.hyper_buf),
                            BufferSlice.whole(&self.sub_out),
                            BufferSlice.whole(&self.hc_inject),
                            b_len,
                            d,
                            hc,
                        );
                        enc.memoryBarrier();
                    }
                } else {
                    if (any_merge) {
                        enc.memoryBarrier();
                        for (0..b_len) |bi| {
                            if (!slot_needs_merge[bi]) continue;
                            const bi64: u64 = @intCast(bi);
                            try self.qwen4_kernels.encodeQsaSdpaSplitKMerge(
                                enc,
                                BufferSlice.at(&self.sdpa_partial_out, bi64 * pout_slot_bytes),
                                BufferSlice.at(&self.sdpa_partial_ml, bi64 * pml_slot_bytes),
                                BufferSlice.at(&self.attn_out, bi64 * q_row_bytes),
                                1,
                                cfg.num_attention_heads,
                                cfg.head_dim,
                                slot_splits[bi],
                            );
                        }
                    }
                    enc.memoryBarrier();

                    if (b_len <= 8 and !self.useW8A8Nax(b_len) and (cfg.qDim() % HINT8_BLOCK_SIZE) == 0) {
                        try self.qwen4_kernels.encodeAttnSigmoidGateRotateH8(
                            enc,
                            BufferSlice.whole(&self.attn_out),
                            BufferSlice.whole(&self.gate_buf),
                            BufferSlice.whole(&self.x_rot_buf),
                            b_len,
                            cfg.qDim(),
                        );
                        enc.memoryBarrier();
                        if (b_len == 1) {
                            try self.qwen4_kernels.encodeH8MvHcInject(
                                enc,
                                BufferSlice.whole(&self.x_rot_buf),
                                aw.o_proj.weightsSlice(),
                                aw.o_proj.scalesSlice(),
                                BufferSlice.whole(&self.hc_inject),
                                BufferSlice.whole(&self.hyper_buf),
                                aw.o_proj.rows_per_expert,
                                aw.o_proj.cols,
                                hc,
                            );
                        } else {
                            try self.qwen4_kernels.encodeH8SmallMHcInject(
                                enc,
                                BufferSlice.whole(&self.x_rot_buf),
                                aw.o_proj.weightsSlice(),
                                aw.o_proj.scalesSlice(),
                                BufferSlice.whole(&self.hc_inject),
                                BufferSlice.whole(&self.hyper_buf),
                                b_len,
                                aw.o_proj.rows_per_expert,
                                aw.o_proj.cols,
                                hc,
                            );
                        }
                        enc.memoryBarrier();
                    } else if (self.useW8A8Nax(b_len) and (cfg.qDim() % HINT8_BLOCK_SIZE) == 0) {
                        try self.qwen4_kernels.encodeAttnSigmoidGateFwhtI8(
                            enc,
                            BufferSlice.whole(&self.attn_out),
                            BufferSlice.whole(&self.gate_buf),
                            BufferSlice.whole(&self.x_i8_buf),
                            BufferSlice.whole(&self.x_scales_buf),
                            b_len,
                            cfg.qDim(),
                        );
                        enc.memoryBarrier();
                        if ((aw.o_proj.rows_per_expert % 32) == 0 and self.qwen4_kernels.matmul_i8_w8a8_nax_pc_narrow_hc_inject_16x32 != null) {
                            try self.qwen4_kernels.encodeMatmulI8W8A8NaxNarrowHcInject(
                                enc,
                                BufferSlice.whole(&self.x_i8_buf),
                                BufferSlice.whole(&self.x_scales_buf),
                                aw.o_proj.weightsSlice(),
                                aw.o_proj.scalesSlice(),
                                BufferSlice.whole(&self.hc_inject),
                                BufferSlice.whole(&self.hyper_buf),
                                b_len,
                                aw.o_proj.rows_per_expert,
                                aw.o_proj.cols,
                                hc,
                            );
                            enc.memoryBarrier();
                        } else {
                            try self.encodeHint8LinearPrepared(enc, &aw.o_proj, BufferSlice.whole(&self.sub_out), b_len);
                            enc.memoryBarrier();
                            try self.qwen4_kernels.encodeHcInject(
                                enc,
                                BufferSlice.whole(&self.hyper_buf),
                                BufferSlice.whole(&self.sub_out),
                                BufferSlice.whole(&self.hc_inject),
                                b_len,
                                d,
                                hc,
                            );
                            enc.memoryBarrier();
                        }
                    } else {
                        try self.qwen4_kernels.encodeAttnSigmoidGate(
                            enc,
                            BufferSlice.whole(&self.attn_out),
                            BufferSlice.whole(&self.gate_buf),
                            b_len * cfg.qDim(),
                        );
                        enc.memoryBarrier();
                        try self.encodeOutProjAndHcInject(enc, BufferSlice.whole(&self.attn_out), &aw.o_proj, b_len, false);
                    }
                }
            },
        }

        // 3. Shared MoE HC + Deduplicated Routed Experts + Shared Expert -> HC Inject (single weight read across B!)
        try self.encodeMoeSublayer(enc, lw, b_len, false);
    }

    fn encodeDecoderLayerPacked(
        self: *Qwen4MetalSession,
        enc: *ComputeEncoder,
        lw: *const MetalLayerWeights,
        li: usize,
        slot_indices: []const usize,
        slot_pos: []const usize,
        row_off: []const usize,
        lens: []const usize,
        total_m: usize,
        use_f16_hyper: bool,
    ) MetalError!void {
        const cfg = &self.weights.config;
        const d = cfg.hidden_size;
        const hc = cfg.hc_count;

        // 1. Shared Attention HC across all `total_m` packed tokens
        try self.encodeHcForward(enc, &lw.attn_hc, total_m, use_f16_hyper);

        // Optional DFlash-2 hidden-state tap across all `total_m` packed tokens!
        if (self.num_tap_layers > 0) {
            if (self.tap_hidden_buf) |*tb| {
                for (0..self.num_tap_layers) |ti| {
                    const match = if (self.tap_next_layer_hc)
                        (@as(usize, self.tap_layers[ti]) + 1 == li)
                    else
                        (@as(usize, self.tap_layers[ti]) == li);
                    if (match) {
                        try self.qwen38_kernels.encodeTapHiddenCopy(
                            enc,
                            BufferSlice.whole(&self.mixed_buf),
                            BufferSlice.whole(tb),
                            total_m,
                            d,
                            self.num_tap_layers,
                            ti,
                            0,
                        );
                    }
                }
            }
        }

        // 2. Shared In-Proj -> Per-Slot GDN/QSA -> Shared Out-Proj + HC Inject
        switch (lw.attn) {
            .linear_attention => |*gw| {
                try self.encodeHint8Prepare(enc, BufferSlice.whole(&self.mixed_buf), total_m, d);
                enc.memoryBarrier();
                try self.encodeHint8StackedPrepared(
                    enc,
                    &gw.in_proj_bank,
                    BufferSlice.whole(&self.gdn_qkv),
                    BufferSlice.whole(&self.gdn_z),
                    BufferSlice.whole(&self.gdn_b),
                    BufferSlice.whole(&self.gdn_a),
                    total_m,
                );
                enc.memoryBarrier();

                const gate_mode: u32 = if (cfg.output_gate_type == .sigmoid) 1 else 0;
                const qkv_row_bytes: u64 = @as(u64, cfg.gdnConvDim()) * @sizeOf(f32);
                const val_row_bytes: u64 = @as(u64, cfg.gdnValueDim()) * @sizeOf(f32);
                const ab_row_bytes: u64 = @as(u64, cfg.linear_num_value_heads) * @sizeOf(f32);

                for (slot_indices, 0..) |si, bi| {
                    const gs = &self.batch_slots[si].?.layer_states[li].linear_attention;
                    const ro64: u64 = @intCast(row_off[bi]);
                    const len_b = lens[bi];
                    if (len_b >= 16) {
                        try self.qwen4_kernels.encodeGdnConv1dSiluPrefillPingPong(
                            enc,
                            BufferSlice.at(&self.gdn_qkv, ro64 * qkv_row_bytes),
                            BufferSlice.whole(&gw.conv1d_weight),
                            BufferSlice.whole(gs.curConv()),
                            BufferSlice.whole(gs.nextConv1()),
                            BufferSlice.at(&self.gdn_qkv_conv, ro64 * qkv_row_bytes),
                            len_b,
                            cfg.gdnConvDim(),
                            cfg.linear_conv_kernel_dim,
                        );
                        gs.conv_active ^= 1;
                    } else {
                        try self.qwen38_kernels.encodeGdnConv1dSilu(
                            enc,
                            BufferSlice.at(&self.gdn_qkv, ro64 * qkv_row_bytes),
                            BufferSlice.whole(&gw.conv1d_weight),
                            BufferSlice.whole(gs.curConv()),
                            BufferSlice.at(&self.gdn_qkv_conv, ro64 * qkv_row_bytes),
                            len_b,
                            cfg.gdnConvDim(),
                            cfg.linear_conv_kernel_dim,
                        );
                    }
                }
                enc.memoryBarrier();

                var all_use_wy64 = self.scfg.use_wy64_prefill and cfg.linear_key_head_dim == 128 and cfg.linear_value_head_dim == 128;
                if (all_use_wy64) {
                    for (lens) |len_b| {
                        if (len_b < 16) {
                            all_use_wy64 = false;
                            break;
                        }
                    }
                }
                const use_packed_gdn_f16 = use_f16_hyper and all_use_wy64 and self.fast_kernels.has_nax and
                    total_m > 64 and cfg.gdnValueDim() >= 1024 and self.useW8A8Nax(total_m) and
                    self.int8_kernels.hasFwhtQuantizeI8PcF16() and
                    self.qwen4_kernels.matmul_i8_w8a8_nax_pc_layouts_hc_inject_f16 != null;
                const val_f16_row_bytes: u64 = @as(u64, cfg.gdnValueDim()) * @sizeOf(f16);

                var prev_used_wy64_par = false;
                for (slot_indices, 0..) |si, bi| {
                    const gs = &self.batch_slots[si].?.layer_states[li].linear_attention;
                    const ro64: u64 = @intCast(row_off[bi]);
                    const len_b = lens[bi];
                    const use_wy64 = self.scfg.use_wy64_prefill and len_b >= 16 and
                        cfg.linear_key_head_dim == 128 and cfg.linear_value_head_dim == 128;
                    const uses_wy64_par = use_wy64 and self.fast_kernels.has_nax and len_b > 64 and
                        cfg.linear_num_key_heads > 0 and cfg.linear_num_value_heads > 0 and
                        cfg.linear_num_value_heads <= qwen38.gdn_fast_dispatch.GDN_WY64_PAR_MAX_V_SLOTS and
                        cfg.linear_num_key_heads <= qwen38.gdn_fast_dispatch.GDN_WY64_PAR_MAX_K_SLOTS;
                    if (uses_wy64_par and prev_used_wy64_par) {
                        enc.memoryBarrier();
                    }
                    if (use_packed_gdn_f16) {
                        try self.fast_kernels.encodeGdnPrefillWy64Hd128F16OutWithGate(
                            enc,
                            BufferSlice.at(&self.gdn_qkv_conv, ro64 * qkv_row_bytes),
                            BufferSlice.at(&self.gdn_z, ro64 * val_row_bytes),
                            BufferSlice.at(&self.gdn_a, ro64 * ab_row_bytes),
                            BufferSlice.at(&self.gdn_b, ro64 * ab_row_bytes),
                            BufferSlice.whole(&gw.a_log),
                            BufferSlice.whole(&gw.dt_bias),
                            BufferSlice.whole(&gw.norm_weight),
                            BufferSlice.whole(gs.curSsm()),
                            BufferSlice.at(&self.gdn_out, ro64 * val_f16_row_bytes),
                            len_b,
                            cfg.linear_num_key_heads,
                            cfg.linear_num_value_heads,
                            cfg.rms_norm_eps,
                            gate_mode,
                        );
                        if (uses_wy64_par) prev_used_wy64_par = true;
                    } else if (use_wy64) {
                        try self.fast_kernels.encodeGdnPrefillWy64Hd128F32WithGate(
                            enc,
                            BufferSlice.at(&self.gdn_qkv_conv, ro64 * qkv_row_bytes),
                            BufferSlice.at(&self.gdn_z, ro64 * val_row_bytes),
                            BufferSlice.at(&self.gdn_a, ro64 * ab_row_bytes),
                            BufferSlice.at(&self.gdn_b, ro64 * ab_row_bytes),
                            BufferSlice.whole(&gw.a_log),
                            BufferSlice.whole(&gw.dt_bias),
                            BufferSlice.whole(&gw.norm_weight),
                            BufferSlice.whole(gs.curSsm()),
                            BufferSlice.at(&self.gdn_out, ro64 * val_row_bytes),
                            len_b,
                            cfg.linear_num_key_heads,
                            cfg.linear_num_value_heads,
                            cfg.rms_norm_eps,
                            gate_mode,
                        );
                        if (uses_wy64_par) prev_used_wy64_par = true;
                    } else {
                        try self.qwen38_kernels.encodeGdnStepOrPrefillWithGate(
                            enc,
                            BufferSlice.at(&self.gdn_qkv_conv, ro64 * qkv_row_bytes),
                            BufferSlice.at(&self.gdn_z, ro64 * val_row_bytes),
                            BufferSlice.at(&self.gdn_a, ro64 * ab_row_bytes),
                            BufferSlice.at(&self.gdn_b, ro64 * ab_row_bytes),
                            BufferSlice.whole(&gw.a_log),
                            BufferSlice.whole(&gw.dt_bias),
                            BufferSlice.whole(&gw.norm_weight),
                            BufferSlice.whole(gs.curSsm()),
                            BufferSlice.at(&self.gdn_out, ro64 * val_row_bytes),
                            len_b,
                            cfg.linear_num_key_heads,
                            cfg.linear_num_value_heads,
                            cfg.linear_key_head_dim,
                            cfg.linear_value_head_dim,
                            cfg.rms_norm_eps,
                            len_b >= 8,
                            gate_mode,
                        );
                    }
                }
                enc.memoryBarrier();

                if (use_packed_gdn_f16) {
                    try self.int8_kernels.encodeFwhtQuantizeI8PcF16(
                        enc,
                        BufferSlice.whole(&self.gdn_out),
                        BufferSlice.whole(&self.x_i8_buf),
                        BufferSlice.whole(&self.x_scales_buf),
                        total_m,
                        gw.out_proj.cols,
                        HINT8_SEED,
                    );
                    enc.memoryBarrier();
                    try self.qwen4_kernels.encodeMatmulI8W8A8NaxLayoutsHcInjectF16(
                        enc,
                        BufferSlice.whole(&self.x_i8_buf),
                        BufferSlice.whole(&self.x_scales_buf),
                        gw.out_proj.weightsSlice(),
                        gw.out_proj.scalesSlice(),
                        BufferSlice.whole(&self.hc_inject),
                        BufferSlice.whole(&self.hyper_buf),
                        total_m,
                        gw.out_proj.rows_per_expert,
                        gw.out_proj.cols,
                        hc,
                    );
                    enc.memoryBarrier();
                } else {
                    try self.encodeOutProjAndHcInject(enc, BufferSlice.whole(&self.gdn_out), &gw.out_proj, total_m, use_f16_hyper);
                }
            },
            .full_attention => |*aw| {
                try self.encodeHint8Prepare(enc, BufferSlice.whole(&self.mixed_buf), total_m, d);
                enc.memoryBarrier();
                try self.encodeHint8StackedPrepared(
                    enc,
                    &aw.qkv_idx_bank,
                    BufferSlice.whole(&self.q_gate_buf),
                    BufferSlice.whole(&self.k_buf),
                    BufferSlice.whole(&self.v_buf),
                    BufferSlice.whole(&self.idx_qk_buf),
                    total_m,
                );
                enc.memoryBarrier();

                const qg_row_bytes: u64 = @as(u64, cfg.qProjOutDim()) * @sizeOf(f32);
                const q_row_bytes: u64 = @as(u64, cfg.qDim()) * @sizeOf(f32);
                const kv_row_bytes: u64 = @as(u64, cfg.kvDim()) * @sizeOf(f32);
                const idx_qk_row_bytes: u64 = @as(u64, cfg.indexerProjOutDim()) * @sizeOf(f32);
                const idx_q_row_bytes: u64 = @as(u64, cfg.indexer_n_heads * cfg.indexer_head_dim) * @sizeOf(f32);
                const max_sel = cfg.indexerBlockTopK() + 1;
                const can_fuse_shape = (cfg.head_dim == 256 and cfg.rotaryDim() == 64);

                const r_comp = cfg.indexer_compress_ratio;
                const raw_k_row_bytes: u64 = @as(u64, cfg.indexer_head_dim) * @sizeOf(f16);
                var slot_scratch_off: [MAX_BATCH_SLOTS]usize = @splat(0);
                var scratch_cursor: usize = 0;

                const qsa_bq = Qwen4KernelLib.qsaBatchedQFactor(cfg.num_attention_heads, cfg.num_key_value_heads);
                const qsa_bq8 = Qwen4KernelLib.qsaBatchedQFactor64(cfg.num_attention_heads, cfg.num_key_value_heads);
                var slot_q_mode: [MAX_BATCH_SLOTS]u8 = @splat(0); // 0=f32, 1=bq4_t32_f16, 2=bq8_t32_f16
                var slot_q_byte_off: [MAX_BATCH_SLOTS]u64 = @splat(0);
                {
                    var q_cursor: u64 = 0;
                    var fits_packed = true;
                    for (slot_indices, 0..) |si, bi| {
                        const qs = &self.batch_slots[si].?.layer_states[li].full_attention;
                        const len_b = lens[bi];
                        const kv_len_b = slot_pos[bi] + len_b;
                        const is_sp = kv_len_b > cfg.indexer_budget;
                        const can_bq8 = !is_sp and (len_b >= 64) and (qsa_bq8 > 0) and
                            self.qwen4_kernels.canUseQsaSdpaDensePrefillGqaNaxBq8T32(
                                cfg.num_attention_heads,
                                cfg.num_key_value_heads,
                                cfg.head_dim,
                                cfg.rotaryDim(),
                                qs.kv_precision == .i8,
                            );
                        const can_bq4 = !can_bq8 and (len_b > 16) and (qsa_bq > 0) and
                            self.qwen4_kernels.canUseQsaSdpaPrefillGqaNaxBq4T32(
                                cfg.num_attention_heads,
                                cfg.num_key_value_heads,
                                cfg.head_dim,
                                cfg.rotaryDim(),
                                cfg.indexer_compress_ratio,
                                max_sel,
                                qs.kv_precision == .i8,
                                is_sp,
                            );
                        const aligned_off = std.mem.alignForward(u64, q_cursor, 256);
                        slot_q_byte_off[bi] = aligned_off;
                        if (can_bq8) {
                            slot_q_mode[bi] = 2;
                            q_cursor = aligned_off + @as(u64, cfg.num_key_value_heads) * @as(u64, (len_b + qsa_bq8 - 1) / qsa_bq8) * 64 * 256 * @sizeOf(f16);
                        } else if (can_bq4) {
                            slot_q_mode[bi] = 1;
                            q_cursor = aligned_off + @as(u64, cfg.num_key_value_heads) * @as(u64, (len_b + qsa_bq - 1) / qsa_bq) * 32 * 256 * @sizeOf(f16);
                        } else {
                            slot_q_mode[bi] = 0;
                            q_cursor = aligned_off + @as(u64, len_b) * q_row_bytes;
                        }
                        if (q_cursor > self.q_buf.logical_bytes) {
                            fits_packed = false;
                            break;
                        }
                    }
                    if (!fits_packed) {
                        for (0..slot_indices.len) |bi| {
                            slot_q_mode[bi] = 0;
                            slot_q_byte_off[bi] = @as(u64, @intCast(row_off[bi])) * q_row_bytes;
                        }
                    }
                }

                var any_unfused_kv = false;
                var any_new_blks = false;
                var any_sparse = false;
                var any_sparse_blocks = false;
                for (slot_indices, 0..) |si, bi| {
                    const qs = &self.batch_slots[si].?.layer_states[li].full_attention;
                    const ro64: u64 = @intCast(row_off[bi]);
                    const len_b = lens[bi];
                    const p_off = slot_pos[bi];
                    const kv_len_b = p_off + len_b;
                    if (slot_q_mode[bi] == 2) {
                        try self.qwen4_kernels.encodeQsaPrepQPackedF16Bq8(
                            enc,
                            BufferSlice.at(&self.q_gate_buf, ro64 * qg_row_bytes),
                            BufferSlice.whole(&aw.q_norm),
                            BufferSlice.at(&self.q_buf, slot_q_byte_off[bi]),
                            BufferSlice.at(&self.gate_buf, ro64 * q_row_bytes),
                            len_b,
                            cfg.num_attention_heads,
                            cfg.num_key_value_heads,
                            cfg.head_dim,
                            cfg.rotaryDim(),
                            p_off,
                            cfg.rope_theta,
                            cfg.rms_norm_eps,
                            .{},
                        );
                    } else if (slot_q_mode[bi] == 1) {
                        try self.qwen4_kernels.encodeQsaPrepQPackedF16(
                            enc,
                            BufferSlice.at(&self.q_gate_buf, ro64 * qg_row_bytes),
                            BufferSlice.whole(&aw.q_norm),
                            BufferSlice.at(&self.q_buf, slot_q_byte_off[bi]),
                            BufferSlice.at(&self.gate_buf, ro64 * q_row_bytes),
                            len_b,
                            cfg.num_attention_heads,
                            cfg.num_key_value_heads,
                            cfg.head_dim,
                            cfg.rotaryDim(),
                            p_off,
                            cfg.rope_theta,
                            cfg.rms_norm_eps,
                            .{},
                        );
                    } else {
                        try self.qwen4_kernels.encodeQsaPrepQ(
                            enc,
                            BufferSlice.at(&self.q_gate_buf, ro64 * qg_row_bytes),
                            BufferSlice.whole(&aw.q_norm),
                            BufferSlice.at(&self.q_buf, slot_q_byte_off[bi]),
                            BufferSlice.at(&self.gate_buf, ro64 * q_row_bytes),
                            len_b,
                            cfg.num_attention_heads,
                            cfg.head_dim,
                            cfg.rotaryDim(),
                            p_off,
                            cfg.rope_theta,
                            cfg.rms_norm_eps,
                            .{},
                        );
                    }
                    if (can_fuse_shape and qs.kv_precision == .i8) {
                        try self.qwen4_kernels.encodeQsaPrepKKvWriteI8G64(
                            enc,
                            BufferSlice.at(&self.k_buf, ro64 * kv_row_bytes),
                            BufferSlice.at(&self.v_buf, ro64 * kv_row_bytes),
                            BufferSlice.whole(&aw.k_norm),
                            BufferSlice.whole(&qs.k_cache),
                            BufferSlice.whole(&qs.v_cache),
                            BufferSlice.whole(&qs.k_scales.?),
                            BufferSlice.whole(&qs.v_scales.?),
                            len_b,
                            cfg.num_key_value_heads,
                            cfg.head_dim,
                            cfg.rotaryDim(),
                            p_off,
                            p_off,
                            qs.padded_seq,
                            cfg.rope_theta,
                            cfg.rms_norm_eps,
                            .{},
                        );
                    } else {
                        any_unfused_kv = true;
                        try self.qwen4_kernels.encodeQsaPrepK(
                            enc,
                            BufferSlice.at(&self.k_buf, ro64 * kv_row_bytes),
                            BufferSlice.whole(&aw.k_norm),
                            len_b,
                            cfg.num_key_value_heads,
                            cfg.head_dim,
                            cfg.rotaryDim(),
                            p_off,
                            cfg.rope_theta,
                            cfg.rms_norm_eps,
                            .{},
                        );
                    }
                    const tail_len = p_off % r_comp;
                    const total_raw_rows = tail_len + len_b;
                    const num_new_blks_b = total_raw_rows / r_comp;
                    if (num_new_blks_b > 0) {
                        any_new_blks = true;
                        slot_scratch_off[bi] = scratch_cursor;
                        if (tail_len > 0) {
                            try self.qwen4_kernels.encodeCopyF16Rows(
                                enc,
                                BufferSlice.whole(qs.curTail()),
                                BufferSlice.whole(&self.idx_raw_k_scratch),
                                0,
                                scratch_cursor,
                                tail_len,
                                cfg.indexer_head_dim,
                            );
                        }
                        try self.qwen4_kernels.encodeQsaIndexerPrep(
                            enc,
                            BufferSlice.at(&self.idx_qk_buf, ro64 * idx_qk_row_bytes),
                            BufferSlice.whole(&aw.indexer_q_norm),
                            BufferSlice.at(&self.idx_q_buf, ro64 * idx_q_row_bytes),
                            BufferSlice.at(&self.idx_raw_k_scratch, @as(u64, scratch_cursor) * raw_k_row_bytes),
                            len_b,
                            cfg.indexer_n_heads,
                            cfg.indexer_head_dim,
                            cfg.rotaryDim(),
                            tail_len,
                            p_off,
                            cfg.rope_theta,
                            cfg.rms_norm_eps,
                            .{},
                        );
                        scratch_cursor += total_raw_rows;
                    } else {
                        try self.qwen4_kernels.encodeQsaIndexerPrep(
                            enc,
                            BufferSlice.at(&self.idx_qk_buf, ro64 * idx_qk_row_bytes),
                            BufferSlice.whole(&aw.indexer_q_norm),
                            BufferSlice.at(&self.idx_q_buf, ro64 * idx_q_row_bytes),
                            BufferSlice.whole(qs.curTail()),
                            len_b,
                            cfg.indexer_n_heads,
                            cfg.indexer_head_dim,
                            cfg.rotaryDim(),
                            tail_len,
                            p_off,
                            cfg.rope_theta,
                            cfg.rms_norm_eps,
                            .{},
                        );
                    }
                    if (kv_len_b > cfg.indexer_budget) {
                        any_sparse = true;
                        if (kv_len_b / r_comp > 0) any_sparse_blocks = true;
                    }
                }
                enc.memoryBarrier();

                if (any_unfused_kv or any_new_blks) {
                    for (slot_indices, 0..) |si, bi| {
                        const qs = &self.batch_slots[si].?.layer_states[li].full_attention;
                        const ro64: u64 = @intCast(row_off[bi]);
                        const len_b = lens[bi];
                        const p_off = slot_pos[bi];
                        if (!(can_fuse_shape and qs.kv_precision == .i8)) {
                            if (qs.kv_precision == .i8) {
                                try self.qwen4_kernels.encodeQsaKvWriteI8G64(
                                    enc,
                                    BufferSlice.at(&self.k_buf, ro64 * kv_row_bytes),
                                    BufferSlice.at(&self.v_buf, ro64 * kv_row_bytes),
                                    BufferSlice.whole(&qs.k_cache),
                                    BufferSlice.whole(&qs.v_cache),
                                    BufferSlice.whole(&qs.k_scales.?),
                                    BufferSlice.whole(&qs.v_scales.?),
                                    len_b,
                                    cfg.num_key_value_heads,
                                    cfg.head_dim,
                                    p_off,
                                    qs.padded_seq,
                                );
                            } else {
                                try self.qwen38_kernels.encodeKvWriteF32(
                                    enc,
                                    BufferSlice.at(&self.k_buf, ro64 * kv_row_bytes),
                                    BufferSlice.at(&self.v_buf, ro64 * kv_row_bytes),
                                    BufferSlice.whole(&qs.k_cache),
                                    BufferSlice.whole(&qs.v_cache),
                                    len_b,
                                    cfg.num_key_value_heads,
                                    cfg.head_dim,
                                    p_off,
                                    qs.padded_seq,
                                );
                            }
                        }
                        const tail_len = p_off % r_comp;
                        const total_raw_rows = tail_len + len_b;
                        const first_blk = p_off / r_comp;
                        const num_new_blks = total_raw_rows / r_comp;
                        const new_tail_len = total_raw_rows % r_comp;
                        if (num_new_blks > 0) {
                            const sc_off = slot_scratch_off[bi];
                            try self.qwen4_kernels.encodeQsaUpdateBlockKeys(
                                enc,
                                BufferSlice.at(&self.idx_raw_k_scratch, @as(u64, sc_off) * raw_k_row_bytes),
                                BufferSlice.whole(&aw.indexer_k_norm),
                                BufferSlice.whole(&qs.idx_block_k),
                                cfg.indexer_head_dim,
                                cfg.rotaryDim(),
                                r_comp,
                                first_blk,
                                num_new_blks,
                                cfg.rope_theta,
                                cfg.rms_norm_eps,
                            );
                            if (new_tail_len > 0) {
                                try self.qwen4_kernels.encodeCopyF16Rows(
                                    enc,
                                    BufferSlice.whole(&self.idx_raw_k_scratch),
                                    BufferSlice.whole(qs.curTail()),
                                    sc_off + num_new_blks * r_comp,
                                    0,
                                    new_tail_len,
                                    cfg.indexer_head_dim,
                                );
                            }
                        }
                    }
                    enc.memoryBarrier();
                }

                const scores_row_bytes: u64 = @as(u64, self.idx_scores_max_blocks) * @sizeOf(f32);
                const sel_row_bytes: u64 = @as(u64, max_sel) * @sizeOf(u32);
                const score_tile_cap = self.idx_scores_tile_rows;
                if (total_m <= score_tile_cap) {
                    if (any_sparse_blocks) {
                        for (slot_indices, 0..) |si, bi| {
                            const len_b = lens[bi];
                            const kv_len_b = slot_pos[bi] + len_b;
                            if (kv_len_b <= cfg.indexer_budget) continue;
                            const qs = &self.batch_slots[si].?.layer_states[li].full_attention;
                            const ro64: u64 = @intCast(row_off[bi]);
                            try self.qwen4_kernels.encodeQsaScoreBlocksOnly(
                                enc,
                                BufferSlice.at(&self.idx_q_buf, ro64 * idx_q_row_bytes),
                                BufferSlice.whole(&qs.idx_block_k),
                                BufferSlice.at(&self.idx_scores_buf, ro64 * scores_row_bytes),
                                len_b,
                                cfg.indexer_n_heads,
                                cfg.indexer_head_dim,
                                r_comp,
                                cfg.indexerBlockTopK(),
                                slot_pos[bi],
                                kv_len_b,
                            );
                        }
                        enc.memoryBarrier();
                    }
                    if (any_sparse) {
                        for (slot_indices, 0..) |_, bi| {
                            const len_b = lens[bi];
                            const kv_len_b = slot_pos[bi] + len_b;
                            if (kv_len_b <= cfg.indexer_budget) continue;
                            const ro64: u64 = @intCast(row_off[bi]);
                            try self.qwen4_kernels.encodeQsaSelectTopkOnly(
                                enc,
                                BufferSlice.at(&self.idx_scores_buf, ro64 * scores_row_bytes),
                                BufferSlice.at(&self.idx_sel_buf, ro64 * sel_row_bytes),
                                BufferSlice.at(&self.idx_num_sel_buf, ro64 * @sizeOf(u32)),
                                len_b,
                                cfg.indexer_n_heads,
                                cfg.indexer_head_dim,
                                r_comp,
                                cfg.indexerBlockTopK(),
                                slot_pos[bi],
                                kv_len_b,
                            );
                        }
                        enc.memoryBarrier();
                    }
                } else if (any_sparse) {
                    for (slot_indices, 0..) |si, bi| {
                        const len_b = lens[bi];
                        const kv_len_b = slot_pos[bi] + len_b;
                        if (kv_len_b <= cfg.indexer_budget) continue;
                        const qs = &self.batch_slots[si].?.layer_states[li].full_attention;
                        const max_comp_b = kv_len_b / r_comp;
                        const ro64: u64 = @intCast(row_off[bi]);
                        var q_off: usize = 0;
                        while (q_off < len_b) {
                            const q_len = nextQsaScoreTileLen(len_b - q_off, score_tile_cap);
                            const abs_row64 = ro64 + @as(u64, @intCast(q_off));
                            if (max_comp_b > 0) {
                                try self.qwen4_kernels.encodeQsaScoreBlocksOnly(
                                    enc,
                                    BufferSlice.at(&self.idx_q_buf, abs_row64 * idx_q_row_bytes),
                                    BufferSlice.whole(&qs.idx_block_k),
                                    BufferSlice.whole(&self.idx_scores_buf),
                                    q_len,
                                    cfg.indexer_n_heads,
                                    cfg.indexer_head_dim,
                                    r_comp,
                                    cfg.indexerBlockTopK(),
                                    slot_pos[bi] + q_off,
                                    kv_len_b,
                                );
                                enc.memoryBarrier();
                            }
                            try self.qwen4_kernels.encodeQsaSelectTopkOnly(
                                enc,
                                BufferSlice.whole(&self.idx_scores_buf),
                                BufferSlice.at(&self.idx_sel_buf, abs_row64 * sel_row_bytes),
                                BufferSlice.at(&self.idx_num_sel_buf, abs_row64 * @sizeOf(u32)),
                                q_len,
                                cfg.indexer_n_heads,
                                cfg.indexer_head_dim,
                                r_comp,
                                cfg.indexerBlockTopK(),
                                slot_pos[bi] + q_off,
                                kv_len_b,
                            );
                            enc.memoryBarrier();
                            q_off += q_len;
                        }
                    }
                }

                // Concurrent per-slot QSA SDPA (packed-F16 Bq8T32 / Bq4T32 NAX SDPA matching single-stream prefill!)
                const max_union_per_group: u64 = if (qsa_bq >= 2) @intCast(qsa_bq * max_sel) else 1;
                var slot_use_bq4: [MAX_BATCH_SLOTS]bool = @splat(false);
                var slot_union_off: [MAX_BATCH_SLOTS]u64 = @splat(0);
                var union_grp_cursor: u64 = 0;
                var any_bq4 = false;

                if (any_sparse and qsa_bq >= 2) {
                    for (slot_indices, 0..) |si, bi| {
                        const qs = &self.batch_slots[si].?.layer_states[li].full_attention;
                        const len_b = lens[bi];
                        const kv_len_b = slot_pos[bi] + len_b;
                        if (kv_len_b <= cfg.indexer_budget or len_b <= 8) continue;
                        if (slot_q_mode[bi] != 1 and !self.qwen4_kernels.canUseQsaSdpaPrefillGqaNaxBq4(
                            cfg.num_attention_heads,
                            cfg.num_key_value_heads,
                            cfg.head_dim,
                            cfg.indexer_compress_ratio,
                            max_sel,
                            qs.kv_precision == .i8,
                        )) continue;
                        const ro64: u64 = @intCast(row_off[bi]);
                        const grp_off = union_grp_cursor;
                        const n_grps: u64 = @intCast((len_b + qsa_bq - 1) / qsa_bq);
                        try self.qwen4_kernels.encodeQsaBuildBlockUnion(
                            enc,
                            BufferSlice.at(&self.idx_sel_buf, ro64 * sel_row_bytes),
                            BufferSlice.at(&self.idx_num_sel_buf, ro64 * @sizeOf(u32)),
                            BufferSlice.at(&self.qsa_union_blks, grp_off * max_union_per_group * @sizeOf(u32)),
                            BufferSlice.at(&self.qsa_union_counts, grp_off * @sizeOf(u32)),
                            len_b,
                            max_sel,
                            qsa_bq,
                        );
                        slot_use_bq4[bi] = true;
                        slot_union_off[bi] = grp_off;
                        union_grp_cursor += n_grps;
                        any_bq4 = true;
                    }
                    if (any_bq4) enc.memoryBarrier();
                }

                for (slot_indices, 0..) |si, bi| {
                    const qs = &self.batch_slots[si].?.layer_states[li].full_attention;
                    const ro64: u64 = @intCast(row_off[bi]);
                    const len_b = lens[bi];
                    const p_off = slot_pos[bi];
                    const kv_len_b = p_off + len_b;
                    const q_slice = BufferSlice.at(&self.q_buf, slot_q_byte_off[bi]);
                    const out_slice = BufferSlice.at(&self.attn_out, ro64 * q_row_bytes);

                    if (kv_len_b > cfg.indexer_budget) {
                        if (slot_use_bq4[bi] and slot_q_mode[bi] == 1) {
                            const grp_off = slot_union_off[bi];
                            try self.qwen4_kernels.encodeQsaSdpaPrefillGqaNaxBq4T32(
                                enc,
                                q_slice,
                                BufferSlice.whole(&qs.k_cache),
                                BufferSlice.whole(&qs.v_cache),
                                if (qs.k_scales) |*b| BufferSlice.whole(b) else null,
                                if (qs.v_scales) |*b| BufferSlice.whole(b) else null,
                                BufferSlice.at(&self.qsa_union_blks, grp_off * max_union_per_group * @sizeOf(u32)),
                                BufferSlice.at(&self.qsa_union_counts, grp_off * @sizeOf(u32)),
                                out_slice,
                                len_b,
                                kv_len_b,
                                cfg.num_attention_heads,
                                cfg.num_key_value_heads,
                                cfg.head_dim,
                                p_off,
                                cfg.indexer_compress_ratio,
                                qs.padded_seq,
                                qsa_bq * max_sel,
                                qsa_bq,
                            );
                        } else if (slot_use_bq4[bi]) {
                            const grp_off = slot_union_off[bi];
                            try self.qwen4_kernels.encodeQsaSdpaPrefillGqaNaxBq4(
                                enc,
                                q_slice,
                                BufferSlice.whole(&qs.k_cache),
                                BufferSlice.whole(&qs.v_cache),
                                if (qs.k_scales) |*b| BufferSlice.whole(b) else null,
                                if (qs.v_scales) |*b| BufferSlice.whole(b) else null,
                                BufferSlice.at(&self.qsa_union_blks, grp_off * max_union_per_group * @sizeOf(u32)),
                                BufferSlice.at(&self.qsa_union_counts, grp_off * @sizeOf(u32)),
                                out_slice,
                                len_b,
                                kv_len_b,
                                cfg.num_attention_heads,
                                cfg.num_key_value_heads,
                                cfg.head_dim,
                                p_off,
                                cfg.indexer_compress_ratio,
                                qs.padded_seq,
                                qsa_bq * max_sel,
                                qsa_bq,
                            );
                        } else if (len_b > 8 and self.qwen4_kernels.canUseQsaSdpaPrefillGqaNax(
                            cfg.num_attention_heads,
                            cfg.num_key_value_heads,
                            cfg.head_dim,
                            cfg.indexer_compress_ratio,
                            qs.kv_precision == .i8,
                        )) {
                            try self.qwen4_kernels.encodeQsaSdpaPrefillGqaNax(
                                enc,
                                q_slice,
                                BufferSlice.whole(&qs.k_cache),
                                BufferSlice.whole(&qs.v_cache),
                                if (qs.k_scales) |*b| BufferSlice.whole(b) else null,
                                if (qs.v_scales) |*b| BufferSlice.whole(b) else null,
                                BufferSlice.at(&self.idx_sel_buf, ro64 * sel_row_bytes),
                                BufferSlice.at(&self.idx_num_sel_buf, ro64 * @sizeOf(u32)),
                                out_slice,
                                len_b,
                                kv_len_b,
                                cfg.num_attention_heads,
                                cfg.num_key_value_heads,
                                cfg.head_dim,
                                p_off,
                                cfg.indexer_compress_ratio,
                                qs.padded_seq,
                                max_sel,
                            );
                        } else {
                            try self.qwen4_kernels.encodeQsaSdpaSplitKStage1(
                                enc,
                                q_slice,
                                BufferSlice.whole(&qs.k_cache),
                                BufferSlice.whole(&qs.v_cache),
                                if (qs.k_scales) |*b| BufferSlice.whole(b) else null,
                                if (qs.v_scales) |*b| BufferSlice.whole(b) else null,
                                BufferSlice.at(&self.idx_sel_buf, ro64 * sel_row_bytes),
                                BufferSlice.at(&self.idx_num_sel_buf, ro64 * @sizeOf(u32)),
                                out_slice,
                                BufferSlice.whole(&self.sdpa_partial_ml),
                                out_slice,
                                len_b,
                                kv_len_b,
                                cfg.num_attention_heads,
                                cfg.num_key_value_heads,
                                cfg.head_dim,
                                p_off,
                                cfg.indexer_compress_ratio,
                                qs.padded_seq,
                                max_sel,
                                1,
                            );
                        }
                    } else if (slot_q_mode[bi] == 2) {
                        try self.qwen4_kernels.encodeQsaSdpaDensePrefillGqaNaxBq8T32(
                            enc,
                            q_slice,
                            BufferSlice.whole(&qs.k_cache),
                            BufferSlice.whole(&qs.v_cache),
                            if (qs.k_scales) |*b| BufferSlice.whole(b) else null,
                            if (qs.v_scales) |*b| BufferSlice.whole(b) else null,
                            out_slice,
                            len_b,
                            kv_len_b,
                            cfg.num_attention_heads,
                            cfg.num_key_value_heads,
                            cfg.head_dim,
                            p_off,
                            qs.padded_seq,
                            qsa_bq8,
                        );
                    } else if (slot_q_mode[bi] == 1) {
                        try self.qwen4_kernels.encodeQsaSdpaDensePrefillGqaNaxBq4T32(
                            enc,
                            q_slice,
                            BufferSlice.whole(&qs.k_cache),
                            BufferSlice.whole(&qs.v_cache),
                            if (qs.k_scales) |*b| BufferSlice.whole(b) else null,
                            if (qs.v_scales) |*b| BufferSlice.whole(b) else null,
                            out_slice,
                            len_b,
                            kv_len_b,
                            cfg.num_attention_heads,
                            cfg.num_key_value_heads,
                            cfg.head_dim,
                            p_off,
                            qs.padded_seq,
                            qsa_bq,
                        );
                    } else if (len_b > 8 and self.qwen4_kernels.canUseQsaSdpaDensePrefillGqaNax(
                        cfg.num_attention_heads,
                        cfg.num_key_value_heads,
                        cfg.head_dim,
                        qs.kv_precision == .i8,
                    )) {
                        try self.qwen4_kernels.encodeQsaSdpaDensePrefillGqaNax(
                            enc,
                            q_slice,
                            BufferSlice.whole(&qs.k_cache),
                            BufferSlice.whole(&qs.v_cache),
                            if (qs.k_scales) |*b| BufferSlice.whole(b) else null,
                            if (qs.v_scales) |*b| BufferSlice.whole(b) else null,
                            out_slice,
                            len_b,
                            kv_len_b,
                            cfg.num_attention_heads,
                            cfg.num_key_value_heads,
                            cfg.head_dim,
                            p_off,
                            qs.padded_seq,
                            qsa_bq,
                        );
                    } else if (qs.kv_precision == .i8) {
                        try self.qwen4_kernels.encodeQsaSdpaDenseSplitKI8Stage1(
                            enc,
                            q_slice,
                            BufferSlice.whole(&qs.k_cache),
                            BufferSlice.whole(&qs.v_cache),
                            BufferSlice.whole(&qs.k_scales.?),
                            BufferSlice.whole(&qs.v_scales.?),
                            out_slice,
                            BufferSlice.whole(&self.sdpa_partial_ml),
                            out_slice,
                            len_b,
                            kv_len_b,
                            cfg.num_attention_heads,
                            cfg.num_key_value_heads,
                            cfg.head_dim,
                            p_off,
                            qs.padded_seq,
                            1,
                        );
                    } else {
                        try self.fast_kernels.encodeDenseSdpaPrefillFastF32(
                            enc,
                            q_slice,
                            BufferSlice.whole(&qs.k_cache),
                            BufferSlice.whole(&qs.v_cache),
                            out_slice,
                            len_b,
                            kv_len_b,
                            cfg.num_attention_heads,
                            cfg.num_key_value_heads,
                            cfg.head_dim,
                            p_off,
                            32,
                            qs.padded_seq,
                        );
                    }
                }
                enc.memoryBarrier();

                // Shared Attention Sigmoid Gate + O Proj + HC Inject across `total_m`
                if (self.useW8A8Nax(total_m) and (cfg.qDim() % HINT8_BLOCK_SIZE) == 0) {
                    try self.qwen4_kernels.encodeAttnSigmoidGateFwhtI8(
                        enc,
                        BufferSlice.whole(&self.attn_out),
                        BufferSlice.whole(&self.gate_buf),
                        BufferSlice.whole(&self.x_i8_buf),
                        BufferSlice.whole(&self.x_scales_buf),
                        total_m,
                        cfg.qDim(),
                    );
                    enc.memoryBarrier();
                    if (!use_f16_hyper and total_m <= 64 and (aw.o_proj.rows_per_expert % 32) == 0 and
                        self.qwen4_kernels.matmul_i8_w8a8_nax_pc_narrow_hc_inject_16x32 != null)
                    {
                        try self.qwen4_kernels.encodeMatmulI8W8A8NaxNarrowHcInject(
                            enc,
                            BufferSlice.whole(&self.x_i8_buf),
                            BufferSlice.whole(&self.x_scales_buf),
                            aw.o_proj.weightsSlice(),
                            aw.o_proj.scalesSlice(),
                            BufferSlice.whole(&self.hc_inject),
                            BufferSlice.whole(&self.hyper_buf),
                            total_m,
                            aw.o_proj.rows_per_expert,
                            aw.o_proj.cols,
                            hc,
                        );
                        enc.memoryBarrier();
                    } else if (use_f16_hyper and self.qwen4_kernels.matmul_i8_w8a8_nax_pc_layouts_hc_inject_f16 != null) {
                        try self.qwen4_kernels.encodeMatmulI8W8A8NaxLayoutsHcInjectF16(
                            enc,
                            BufferSlice.whole(&self.x_i8_buf),
                            BufferSlice.whole(&self.x_scales_buf),
                            aw.o_proj.weightsSlice(),
                            aw.o_proj.scalesSlice(),
                            BufferSlice.whole(&self.hc_inject),
                            BufferSlice.whole(&self.hyper_buf),
                            total_m,
                            aw.o_proj.rows_per_expert,
                            aw.o_proj.cols,
                            hc,
                        );
                        enc.memoryBarrier();
                    } else {
                        try self.encodeHint8LinearPrepared(enc, &aw.o_proj, BufferSlice.whole(&self.sub_out), total_m);
                        enc.memoryBarrier();
                        if (use_f16_hyper) {
                            try self.qwen4_kernels.encodeHcInjectF16(
                                enc,
                                BufferSlice.whole(&self.hyper_buf),
                                BufferSlice.whole(&self.sub_out),
                                BufferSlice.whole(&self.hc_inject),
                                total_m,
                                d,
                                hc,
                            );
                        } else {
                            try self.qwen4_kernels.encodeHcInject(
                                enc,
                                BufferSlice.whole(&self.hyper_buf),
                                BufferSlice.whole(&self.sub_out),
                                BufferSlice.whole(&self.hc_inject),
                                total_m,
                                d,
                                hc,
                            );
                        }
                        enc.memoryBarrier();
                    }
                } else {
                    try self.qwen4_kernels.encodeAttnSigmoidGate(
                        enc,
                        BufferSlice.whole(&self.attn_out),
                        BufferSlice.whole(&self.gate_buf),
                        total_m * cfg.qDim(),
                    );
                    enc.memoryBarrier();
                    try self.encodeOutProjAndHcInject(enc, BufferSlice.whole(&self.attn_out), &aw.o_proj, total_m, use_f16_hyper);
                }
            },
        }

        // 3. Shared MoE across all `total_m` packed tokens (reads all 256 experts ONCE across all B prompts!)
        try self.encodeMoeSublayer(enc, lw, total_m, use_f16_hyper);
    }

    fn encodeDecoderLayerPackedVerify(
        self: *Qwen4MetalSession,
        enc: *ComputeEncoder,
        lw: *const MetalLayerWeights,
        li: usize,
        slot_indices: []const usize,
        slot_pos: []const usize,
        row_off: []const usize,
        lens: []const usize,
        slot_ping_pong: []const bool,
        total_m: usize,
    ) MetalError!void {
        const cfg = &self.weights.config;
        const d = cfg.hidden_size;
        const hc = cfg.hc_count;

        // 1. Shared Attention HC across all `total_m` packed verify rows
        try self.encodeHcForward(enc, &lw.attn_hc, total_m, false);

        // Optional DFlash-2 hidden-state tap across all `total_m` verify rows!
        if (self.num_tap_layers > 0) {
            if (self.tap_hidden_buf) |*tb| {
                for (0..self.num_tap_layers) |ti| {
                    const match = if (self.tap_next_layer_hc)
                        (@as(usize, self.tap_layers[ti]) + 1 == li)
                    else
                        (@as(usize, self.tap_layers[ti]) == li);
                    if (match) {
                        try self.qwen38_kernels.encodeTapHiddenCopy(
                            enc,
                            BufferSlice.whole(&self.mixed_buf),
                            BufferSlice.whole(tb),
                            total_m,
                            d,
                            self.num_tap_layers,
                            ti,
                            0,
                        );
                    }
                }
            }
        }

        // 2. Shared In-Proj -> Concurrent Per-Slot Ping-Pong GDN / Split-K QSA -> Shared Out-Proj + HC Inject
        switch (lw.attn) {
            .linear_attention => |*gw| {
                try self.encodeHint8Prepare(enc, BufferSlice.whole(&self.mixed_buf), total_m, d);
                enc.memoryBarrier();
                try self.encodeHint8StackedPrepared(
                    enc,
                    &gw.in_proj_bank,
                    BufferSlice.whole(&self.gdn_qkv),
                    BufferSlice.whole(&self.gdn_z),
                    BufferSlice.whole(&self.gdn_b),
                    BufferSlice.whole(&self.gdn_a),
                    total_m,
                );
                enc.memoryBarrier();

                const gate_mode: u32 = if (cfg.output_gate_type == .sigmoid) 1 else 0;
                const can_fuse_gdn_hd128 = (cfg.linear_key_head_dim == 128 and cfg.linear_value_head_dim == 128 and cfg.linear_conv_kernel_dim == 4);
                const can_dvsplit_gdn_norm = can_fuse_gdn_hd128 and Qwen4KernelLib.canUseGdnNormGateFwhtI8Pc(cfg.gdnValueDim());
                const qkv_row_bytes: u64 = @as(u64, cfg.gdnConvDim()) * @sizeOf(f32);
                const val_row_bytes: u64 = @as(u64, cfg.gdnValueDim()) * @sizeOf(f32);
                const ab_row_bytes: u64 = @as(u64, cfg.linear_num_value_heads) * @sizeOf(f32);

                if (can_dvsplit_gdn_norm) {
                    for (slot_indices, 0..) |si, bi| {
                        const sl = &self.batch_slots[si].?;
                        const gs = &sl.layer_states[li].linear_attention;
                        const ro64: u64 = @intCast(row_off[bi]);
                        const len_b = lens[bi];
                        if (slot_ping_pong[bi]) {
                            const vs = &sl.verify_snap.?;
                            const gi = vs.layer_to_gdn[li].?;
                            const w_slot = vs.cap_active;
                            try self.qwen4_kernels.encodeGdnConvStepMultiPingPongHd128(
                                enc,
                                BufferSlice.at(&self.gdn_qkv, ro64 * qkv_row_bytes),
                                BufferSlice.whole(&gw.conv1d_weight),
                                BufferSlice.whole(gs.curConv()),
                                BufferSlice.whole(gs.nextConv1()),
                                BufferSlice.at(&self.gdn_a, ro64 * ab_row_bytes),
                                BufferSlice.at(&self.gdn_b, ro64 * ab_row_bytes),
                                BufferSlice.whole(&gw.a_log),
                                BufferSlice.whole(&gw.dt_bias),
                                BufferSlice.whole(gs.curSsm()),
                                BufferSlice.whole(gs.altSsm()),
                                BufferSlice.at(&self.gdn_out, ro64 * val_row_bytes),
                                BufferSlice.whole(&vs.capture_qkv_in[gi]),
                                BufferSlice.whole(&vs.capture_sk[w_slot][gi]),
                                BufferSlice.whole(&vs.capture_delta[w_slot][gi]),
                                BufferSlice.whole(&vs.capture_decay[w_slot][gi]),
                                len_b,
                                cfg.linear_num_key_heads,
                                cfg.linear_num_value_heads,
                                cfg.rms_norm_eps,
                                gate_mode,
                            );
                        } else {
                            try self.qwen4_kernels.encodeGdnConvStepM1Hd128DvSplit(
                                enc,
                                BufferSlice.at(&self.gdn_qkv, ro64 * qkv_row_bytes),
                                BufferSlice.whole(&gw.conv1d_weight),
                                BufferSlice.whole(gs.curConv()),
                                BufferSlice.whole(gs.nextConv1()),
                                BufferSlice.at(&self.gdn_a, ro64 * ab_row_bytes),
                                BufferSlice.at(&self.gdn_b, ro64 * ab_row_bytes),
                                BufferSlice.whole(&gw.a_log),
                                BufferSlice.whole(&gw.dt_bias),
                                BufferSlice.whole(gs.curSsm()),
                                BufferSlice.at(&self.gdn_out, ro64 * val_row_bytes),
                                BufferSlice.whole(&self.gdn_out),
                                BufferSlice.whole(&self.gdn_out),
                                BufferSlice.whole(&self.gdn_out),
                                0,
                                cfg.linear_num_key_heads,
                                cfg.linear_num_value_heads,
                                cfg.rms_norm_eps,
                                gate_mode,
                            );
                            gs.conv_active ^= 1;
                        }
                    }
                    enc.memoryBarrier();
                    try self.encodeGdnNormGateOutProjAndHcInject(enc, gw, total_m, gate_mode);
                } else {
                    for (slot_indices, 0..) |si, bi| {
                        const sl = &self.batch_slots[si].?;
                        const gs = &sl.layer_states[li].linear_attention;
                        const ro64: u64 = @intCast(row_off[bi]);
                        const len_b = lens[bi];
                        if (slot_ping_pong[bi]) {
                            const vs = &sl.verify_snap.?;
                            const gi = vs.layer_to_gdn[li].?;
                            try self.qwen4_kernels.encodeGdnConv1dSiluMultiPingPong(
                                enc,
                                BufferSlice.at(&self.gdn_qkv, ro64 * qkv_row_bytes),
                                BufferSlice.whole(&gw.conv1d_weight),
                                BufferSlice.whole(gs.curConv()),
                                BufferSlice.whole(gs.nextConv1()),
                                BufferSlice.at(&self.gdn_qkv_conv, ro64 * qkv_row_bytes),
                                BufferSlice.whole(&vs.capture_qkv_in[gi]),
                                len_b,
                                cfg.gdnConvDim(),
                                cfg.linear_conv_kernel_dim,
                            );
                        } else {
                            try self.qwen38_kernels.encodeGdnConv1dSilu(
                                enc,
                                BufferSlice.at(&self.gdn_qkv, ro64 * qkv_row_bytes),
                                BufferSlice.whole(&gw.conv1d_weight),
                                BufferSlice.whole(gs.curConv()),
                                BufferSlice.at(&self.gdn_qkv_conv, ro64 * qkv_row_bytes),
                                len_b,
                                cfg.gdnConvDim(),
                                cfg.linear_conv_kernel_dim,
                            );
                        }
                    }
                    enc.memoryBarrier();
                    for (slot_indices, 0..) |si, bi| {
                        const sl = &self.batch_slots[si].?;
                        const gs = &sl.layer_states[li].linear_attention;
                        const ro64: u64 = @intCast(row_off[bi]);
                        const len_b = lens[bi];
                        if (slot_ping_pong[bi]) {
                            const vs = &sl.verify_snap.?;
                            const gi = vs.layer_to_gdn[li].?;
                            const w_slot = vs.cap_active;
                            try self.qwen4_kernels.encodeGdnStepMultiPingPong(
                                enc,
                                BufferSlice.at(&self.gdn_qkv_conv, ro64 * qkv_row_bytes),
                                BufferSlice.at(&self.gdn_z, ro64 * val_row_bytes),
                                BufferSlice.at(&self.gdn_a, ro64 * ab_row_bytes),
                                BufferSlice.at(&self.gdn_b, ro64 * ab_row_bytes),
                                BufferSlice.whole(&gw.a_log),
                                BufferSlice.whole(&gw.dt_bias),
                                BufferSlice.whole(&gw.norm_weight),
                                BufferSlice.whole(gs.curSsm()),
                                BufferSlice.whole(gs.altSsm()),
                                BufferSlice.at(&self.gdn_out, ro64 * val_row_bytes),
                                BufferSlice.whole(&vs.capture_sk[w_slot][gi]),
                                BufferSlice.whole(&vs.capture_delta[w_slot][gi]),
                                BufferSlice.whole(&vs.capture_decay[w_slot][gi]),
                                len_b,
                                cfg.linear_num_key_heads,
                                cfg.linear_num_value_heads,
                                cfg.linear_key_head_dim,
                                cfg.linear_value_head_dim,
                                cfg.rms_norm_eps,
                                gate_mode,
                            );
                        } else {
                            try self.qwen38_kernels.encodeGdnStepOrPrefillWithGate(
                                enc,
                                BufferSlice.at(&self.gdn_qkv_conv, ro64 * qkv_row_bytes),
                                BufferSlice.at(&self.gdn_z, ro64 * val_row_bytes),
                                BufferSlice.at(&self.gdn_a, ro64 * ab_row_bytes),
                                BufferSlice.at(&self.gdn_b, ro64 * ab_row_bytes),
                                BufferSlice.whole(&gw.a_log),
                                BufferSlice.whole(&gw.dt_bias),
                                BufferSlice.whole(&gw.norm_weight),
                                BufferSlice.whole(gs.curSsm()),
                                BufferSlice.at(&self.gdn_out, ro64 * val_row_bytes),
                                len_b,
                                cfg.linear_num_key_heads,
                                cfg.linear_num_value_heads,
                                cfg.linear_key_head_dim,
                                cfg.linear_value_head_dim,
                                cfg.rms_norm_eps,
                                false,
                                gate_mode,
                            );
                        }
                    }
                    enc.memoryBarrier();
                    try self.encodeOutProjAndHcInject(enc, BufferSlice.whole(&self.gdn_out), &gw.out_proj, total_m, false);
                }
            },
            .full_attention => |*aw| {
                try self.encodeHint8Prepare(enc, BufferSlice.whole(&self.mixed_buf), total_m, d);
                enc.memoryBarrier();
                try self.encodeHint8StackedPrepared(
                    enc,
                    &aw.qkv_idx_bank,
                    BufferSlice.whole(&self.q_gate_buf),
                    BufferSlice.whole(&self.k_buf),
                    BufferSlice.whole(&self.v_buf),
                    BufferSlice.whole(&self.idx_qk_buf),
                    total_m,
                );
                enc.memoryBarrier();

                const qg_row_bytes: u64 = @as(u64, cfg.qProjOutDim()) * @sizeOf(f32);
                const q_row_bytes: u64 = @as(u64, cfg.qDim()) * @sizeOf(f32);
                const kv_row_bytes: u64 = @as(u64, cfg.kvDim()) * @sizeOf(f32);
                const idx_qk_row_bytes: u64 = @as(u64, cfg.indexerProjOutDim()) * @sizeOf(f32);
                const idx_q_row_bytes: u64 = @as(u64, cfg.indexer_n_heads * cfg.indexer_head_dim) * @sizeOf(f32);
                const max_sel = cfg.indexerBlockTopK() + 1;
                const can_fuse_shape = (cfg.head_dim == 256 and cfg.rotaryDim() == 64);

                const r_comp = cfg.indexer_compress_ratio;
                const raw_k_row_bytes: u64 = @as(u64, cfg.indexer_head_dim) * @sizeOf(f16);
                var slot_scratch_off: [MAX_BATCH_SLOTS]usize = @splat(0);
                var scratch_cursor: usize = 0;

                var any_unfused_kv = false;
                var any_post_idx_work = false;
                var any_sparse = false;
                var any_sparse_blocks = false;
                for (slot_indices, 0..) |si, bi| {
                    const sl = &self.batch_slots[si].?;
                    const qs = &sl.layer_states[li].full_attention;
                    const ro64: u64 = @intCast(row_off[bi]);
                    const len_b = lens[bi];
                    const p_off = slot_pos[bi];
                    const kv_len_b = p_off + len_b;
                    try self.qwen4_kernels.encodeQsaPrepQ(
                        enc,
                        BufferSlice.at(&self.q_gate_buf, ro64 * qg_row_bytes),
                        BufferSlice.whole(&aw.q_norm),
                        BufferSlice.at(&self.q_buf, ro64 * q_row_bytes),
                        BufferSlice.at(&self.gate_buf, ro64 * q_row_bytes),
                        len_b,
                        cfg.num_attention_heads,
                        cfg.head_dim,
                        cfg.rotaryDim(),
                        p_off,
                        cfg.rope_theta,
                        cfg.rms_norm_eps,
                        .{},
                    );
                    if (can_fuse_shape and qs.kv_precision == .i8) {
                        try self.qwen4_kernels.encodeQsaPrepKKvWriteI8G64(
                            enc,
                            BufferSlice.at(&self.k_buf, ro64 * kv_row_bytes),
                            BufferSlice.at(&self.v_buf, ro64 * kv_row_bytes),
                            BufferSlice.whole(&aw.k_norm),
                            BufferSlice.whole(&qs.k_cache),
                            BufferSlice.whole(&qs.v_cache),
                            BufferSlice.whole(&qs.k_scales.?),
                            BufferSlice.whole(&qs.v_scales.?),
                            len_b,
                            cfg.num_key_value_heads,
                            cfg.head_dim,
                            cfg.rotaryDim(),
                            p_off,
                            p_off,
                            qs.padded_seq,
                            cfg.rope_theta,
                            cfg.rms_norm_eps,
                            .{},
                        );
                    } else {
                        any_unfused_kv = true;
                        try self.qwen4_kernels.encodeQsaPrepK(
                            enc,
                            BufferSlice.at(&self.k_buf, ro64 * kv_row_bytes),
                            BufferSlice.whole(&aw.k_norm),
                            len_b,
                            cfg.num_key_value_heads,
                            cfg.head_dim,
                            cfg.rotaryDim(),
                            p_off,
                            cfg.rope_theta,
                            cfg.rms_norm_eps,
                            .{},
                        );
                    }
                    const tail_len = p_off % r_comp;
                    const total_raw_rows = tail_len + len_b;
                    const num_new_blks_b = total_raw_rows / r_comp;
                    const use_scratch = (num_new_blks_b > 0) or slot_ping_pong[bi];
                    if (use_scratch) {
                        any_post_idx_work = true;
                        slot_scratch_off[bi] = scratch_cursor;
                        if (tail_len > 0) {
                            try self.qwen4_kernels.encodeCopyF16Rows(
                                enc,
                                BufferSlice.whole(qs.curTail()),
                                BufferSlice.whole(&self.idx_raw_k_scratch),
                                0,
                                scratch_cursor,
                                tail_len,
                                cfg.indexer_head_dim,
                            );
                        }
                        try self.qwen4_kernels.encodeQsaIndexerPrep(
                            enc,
                            BufferSlice.at(&self.idx_qk_buf, ro64 * idx_qk_row_bytes),
                            BufferSlice.whole(&aw.indexer_q_norm),
                            BufferSlice.at(&self.idx_q_buf, ro64 * idx_q_row_bytes),
                            BufferSlice.at(&self.idx_raw_k_scratch, @as(u64, scratch_cursor) * raw_k_row_bytes),
                            len_b,
                            cfg.indexer_n_heads,
                            cfg.indexer_head_dim,
                            cfg.rotaryDim(),
                            tail_len,
                            p_off,
                            cfg.rope_theta,
                            cfg.rms_norm_eps,
                            .{},
                        );
                        scratch_cursor += total_raw_rows;
                    } else {
                        try self.qwen4_kernels.encodeQsaIndexerPrep(
                            enc,
                            BufferSlice.at(&self.idx_qk_buf, ro64 * idx_qk_row_bytes),
                            BufferSlice.whole(&aw.indexer_q_norm),
                            BufferSlice.at(&self.idx_q_buf, ro64 * idx_q_row_bytes),
                            BufferSlice.whole(qs.curTail()),
                            len_b,
                            cfg.indexer_n_heads,
                            cfg.indexer_head_dim,
                            cfg.rotaryDim(),
                            tail_len,
                            p_off,
                            cfg.rope_theta,
                            cfg.rms_norm_eps,
                            .{},
                        );
                    }
                    if (kv_len_b > cfg.indexer_budget) {
                        any_sparse = true;
                        if (kv_len_b / r_comp > 0) any_sparse_blocks = true;
                    }
                }
                enc.memoryBarrier();

                if (any_unfused_kv or any_post_idx_work) {
                    var any_sparse_new_blks = false;
                    for (slot_indices, 0..) |si, bi| {
                        const sl = &self.batch_slots[si].?;
                        const qs = &sl.layer_states[li].full_attention;
                        const ro64: u64 = @intCast(row_off[bi]);
                        const len_b = lens[bi];
                        const p_off = slot_pos[bi];
                        const kv_len_b = p_off + len_b;
                        if (!(can_fuse_shape and qs.kv_precision == .i8)) {
                            if (qs.kv_precision == .i8) {
                                try self.qwen4_kernels.encodeQsaKvWriteI8G64(
                                    enc,
                                    BufferSlice.at(&self.k_buf, ro64 * kv_row_bytes),
                                    BufferSlice.at(&self.v_buf, ro64 * kv_row_bytes),
                                    BufferSlice.whole(&qs.k_cache),
                                    BufferSlice.whole(&qs.v_cache),
                                    BufferSlice.whole(&qs.k_scales.?),
                                    BufferSlice.whole(&qs.v_scales.?),
                                    len_b,
                                    cfg.num_key_value_heads,
                                    cfg.head_dim,
                                    p_off,
                                    qs.padded_seq,
                                );
                            } else {
                                try self.qwen38_kernels.encodeKvWriteF32(
                                    enc,
                                    BufferSlice.at(&self.k_buf, ro64 * kv_row_bytes),
                                    BufferSlice.at(&self.v_buf, ro64 * kv_row_bytes),
                                    BufferSlice.whole(&qs.k_cache),
                                    BufferSlice.whole(&qs.v_cache),
                                    len_b,
                                    cfg.num_key_value_heads,
                                    cfg.head_dim,
                                    p_off,
                                    qs.padded_seq,
                                );
                            }
                        }
                        const tail_len = p_off % r_comp;
                        const total_raw_rows = tail_len + len_b;
                        const first_blk = p_off / r_comp;
                        const num_new_blks = total_raw_rows / r_comp;
                        const new_tail_len = total_raw_rows % r_comp;
                        const sc_off = slot_scratch_off[bi];
                        if (num_new_blks > 0) {
                            if (kv_len_b > cfg.indexer_budget) any_sparse_new_blks = true;
                            try self.qwen4_kernels.encodeQsaUpdateBlockKeys(
                                enc,
                                BufferSlice.at(&self.idx_raw_k_scratch, @as(u64, sc_off) * raw_k_row_bytes),
                                BufferSlice.whole(&aw.indexer_k_norm),
                                BufferSlice.whole(&qs.idx_block_k),
                                cfg.indexer_head_dim,
                                cfg.rotaryDim(),
                                r_comp,
                                first_blk,
                                num_new_blks,
                                cfg.rope_theta,
                                cfg.rms_norm_eps,
                            );
                        }
                        if (!slot_ping_pong[bi]) {
                            if (num_new_blks > 0 and new_tail_len > 0) {
                                try self.qwen4_kernels.encodeCopyF16Rows(
                                    enc,
                                    BufferSlice.whole(&self.idx_raw_k_scratch),
                                    BufferSlice.whole(qs.curTail()),
                                    sc_off + num_new_blks * r_comp,
                                    0,
                                    new_tail_len,
                                    cfg.indexer_head_dim,
                                );
                            }
                        } else {
                            if (new_tail_len > 0) {
                                try self.qwen4_kernels.encodeCopyF16Rows(
                                    enc,
                                    BufferSlice.whole(&self.idx_raw_k_scratch),
                                    BufferSlice.whole(qs.altTail()),
                                    sc_off + num_new_blks * r_comp,
                                    0,
                                    new_tail_len,
                                    cfg.indexer_head_dim,
                                );
                            }
                            const vs = &sl.verify_snap.?;
                            if (vs.layer_to_qsa[li]) |qi| {
                                try self.qwen4_kernels.encodeCopyF16Rows(
                                    enc,
                                    BufferSlice.whole(&self.idx_raw_k_scratch),
                                    BufferSlice.whole(&vs.capture_idx_raw_k[qi]),
                                    sc_off + tail_len,
                                    0,
                                    len_b,
                                    cfg.indexer_head_dim,
                                );
                            }
                        }
                    }
                    if (any_unfused_kv or any_sparse_new_blks) {
                        enc.memoryBarrier();
                    }
                }

                // Concurrent sparse block scoring & selection across all sparse slots (`total_m <= 64 <= score_tile_cap`)
                const scores_row_bytes: u64 = @as(u64, self.idx_scores_max_blocks) * @sizeOf(f32);
                const sel_row_bytes: u64 = @as(u64, max_sel) * @sizeOf(u32);
                if (any_sparse_blocks) {
                    for (slot_indices, 0..) |si, bi| {
                        const len_b = lens[bi];
                        const kv_len_b = slot_pos[bi] + len_b;
                        if (kv_len_b <= cfg.indexer_budget) continue;
                        const qs = &self.batch_slots[si].?.layer_states[li].full_attention;
                        const ro64: u64 = @intCast(row_off[bi]);
                        try self.qwen4_kernels.encodeQsaScoreBlocksOnly(
                            enc,
                            BufferSlice.at(&self.idx_q_buf, ro64 * idx_q_row_bytes),
                            BufferSlice.whole(&qs.idx_block_k),
                            BufferSlice.at(&self.idx_scores_buf, ro64 * scores_row_bytes),
                            len_b,
                            cfg.indexer_n_heads,
                            cfg.indexer_head_dim,
                            r_comp,
                            cfg.indexerBlockTopK(),
                            slot_pos[bi],
                            kv_len_b,
                        );
                    }
                    enc.memoryBarrier();
                }
                if (any_sparse) {
                    const topk_part_blks_row_bytes: u64 = @as(u64, metal_kernels.QSA_TOPK_MULTI_SPLITS * @max(@as(usize, 1), cfg.indexerBlockTopK())) * @sizeOf(u32);
                    const topk_part_scores_row_bytes: u64 = @as(u64, metal_kernels.QSA_TOPK_MULTI_SPLITS * @max(@as(usize, 1), cfg.indexerBlockTopK())) * @sizeOf(f32);
                    const topk_part_counts_row_bytes: u64 = @as(u64, metal_kernels.QSA_TOPK_MULTI_SPLITS) * @sizeOf(u32);
                    for (slot_indices, 0..) |_, bi| {
                        const len_b = lens[bi];
                        const kv_len_b = slot_pos[bi] + len_b;
                        if (kv_len_b <= cfg.indexer_budget) continue;
                        const ro64: u64 = @intCast(row_off[bi]);
                        const max_comp_b = kv_len_b / r_comp;
                        if (row_off[bi] + len_b <= QSA_TOPK_MULTI_MAX_M and max_comp_b > 8192 and cfg.indexerBlockTopK() <= 512) {
                            try self.qwen4_kernels.encodeQsaSelectTopkMulti(
                                enc,
                                BufferSlice.at(&self.idx_scores_buf, ro64 * scores_row_bytes),
                                BufferSlice.at(&self.qsa_topk_part_blks, ro64 * topk_part_blks_row_bytes),
                                BufferSlice.at(&self.qsa_topk_part_scores, ro64 * topk_part_scores_row_bytes),
                                BufferSlice.at(&self.qsa_topk_part_counts, ro64 * topk_part_counts_row_bytes),
                                BufferSlice.at(&self.idx_sel_buf, ro64 * sel_row_bytes),
                                BufferSlice.at(&self.idx_num_sel_buf, ro64 * @sizeOf(u32)),
                                len_b,
                                cfg.indexer_n_heads,
                                cfg.indexer_head_dim,
                                r_comp,
                                cfg.indexerBlockTopK(),
                                slot_pos[bi],
                                kv_len_b,
                            );
                        } else {
                            try self.qwen4_kernels.encodeQsaSelectTopkOnly(
                                enc,
                                BufferSlice.at(&self.idx_scores_buf, ro64 * scores_row_bytes),
                                BufferSlice.at(&self.idx_sel_buf, ro64 * sel_row_bytes),
                                BufferSlice.at(&self.idx_num_sel_buf, ro64 * @sizeOf(u32)),
                                len_b,
                                cfg.indexer_n_heads,
                                cfg.indexer_head_dim,
                                r_comp,
                                cfg.indexerBlockTopK(),
                                slot_pos[bi],
                                kv_len_b,
                            );
                        }
                    }
                    enc.memoryBarrier();
                }

                // Concurrent per-slot Split-K GQA SDPA across all B slots (full 40-core saturation!)
                const row_pout_bytes: u64 = @as(u64, QSA_DECODE_SPLITS * cfg.num_attention_heads * cfg.head_dim) * @sizeOf(f32);
                const row_pml_bytes: u64 = @as(u64, QSA_DECODE_SPLITS * cfg.num_attention_heads * 2) * @sizeOf(f32);
                var slot_splits: [MAX_BATCH_SLOTS]usize = @splat(1);
                var any_merge = false;

                for (slot_indices, 0..) |si, bi| {
                    const qs = &self.batch_slots[si].?.layer_states[li].full_attention;
                    const ro64: u64 = @intCast(row_off[bi]);
                    const len_b = lens[bi];
                    const p_off = slot_pos[bi];
                    const kv_len_b = p_off + len_b;
                    const q_slice = BufferSlice.at(&self.q_buf, ro64 * q_row_bytes);
                    const out_slice = BufferSlice.at(&self.attn_out, ro64 * q_row_bytes);
                    const pout_slice = BufferSlice.at(&self.sdpa_partial_out, ro64 * row_pout_bytes);
                    const pml_slice = BufferSlice.at(&self.sdpa_partial_ml, ro64 * row_pml_bytes);

                    if (kv_len_b > cfg.indexer_budget) {
                        const splits: usize = if (len_b <= 8) QSA_DECODE_SPLITS else 4;
                        slot_splits[bi] = splits;
                        if (splits > 1) any_merge = true;
                        if (len_b <= 8 and Qwen4KernelLib.canUseQsaSdpaSplitKGqa2I8(
                            cfg.num_attention_heads,
                            cfg.num_key_value_heads,
                            cfg.head_dim,
                            qs.kv_precision == .i8,
                        )) {
                            try self.qwen4_kernels.encodeQsaSdpaSplitKGqaI8Stage1(
                                enc,
                                q_slice,
                                BufferSlice.whole(&qs.k_cache),
                                BufferSlice.whole(&qs.v_cache),
                                BufferSlice.whole(&qs.k_scales.?),
                                BufferSlice.whole(&qs.v_scales.?),
                                BufferSlice.at(&self.idx_sel_buf, ro64 * sel_row_bytes),
                                BufferSlice.at(&self.idx_num_sel_buf, ro64 * @sizeOf(u32)),
                                pout_slice,
                                pml_slice,
                                out_slice,
                                len_b,
                                kv_len_b,
                                cfg.num_attention_heads,
                                cfg.num_key_value_heads,
                                cfg.head_dim,
                                p_off,
                                cfg.indexer_compress_ratio,
                                qs.padded_seq,
                                max_sel,
                                splits,
                            );
                        } else {
                            try self.qwen4_kernels.encodeQsaSdpaSplitKStage1(
                                enc,
                                q_slice,
                                BufferSlice.whole(&qs.k_cache),
                                BufferSlice.whole(&qs.v_cache),
                                if (qs.k_scales) |*b| BufferSlice.whole(b) else null,
                                if (qs.v_scales) |*b| BufferSlice.whole(b) else null,
                                BufferSlice.at(&self.idx_sel_buf, ro64 * sel_row_bytes),
                                BufferSlice.at(&self.idx_num_sel_buf, ro64 * @sizeOf(u32)),
                                pout_slice,
                                pml_slice,
                                out_slice,
                                len_b,
                                kv_len_b,
                                cfg.num_attention_heads,
                                cfg.num_key_value_heads,
                                cfg.head_dim,
                                p_off,
                                cfg.indexer_compress_ratio,
                                qs.padded_seq,
                                max_sel,
                                splits,
                            );
                        }
                    } else {
                        const total_blks = (kv_len_b + 31) / 32;
                        const splits: usize = if (total_blks >= 16) QSA_DECODE_SPLITS else if (total_blks >= 4) 4 else 1;
                        slot_splits[bi] = splits;
                        if (splits > 1) any_merge = true;
                        if (splits >= 4 and len_b <= 8 and Qwen4KernelLib.canUseQsaSdpaSplitKGqa2I8(
                            cfg.num_attention_heads,
                            cfg.num_key_value_heads,
                            cfg.head_dim,
                            qs.kv_precision == .i8,
                        )) {
                            try self.qwen4_kernels.encodeQsaSdpaDenseSplitKGqaI8Stage1(
                                enc,
                                q_slice,
                                BufferSlice.whole(&qs.k_cache),
                                BufferSlice.whole(&qs.v_cache),
                                BufferSlice.whole(&qs.k_scales.?),
                                BufferSlice.whole(&qs.v_scales.?),
                                pout_slice,
                                pml_slice,
                                out_slice,
                                len_b,
                                kv_len_b,
                                cfg.num_attention_heads,
                                cfg.num_key_value_heads,
                                cfg.head_dim,
                                p_off,
                                qs.padded_seq,
                                splits,
                            );
                        } else if (qs.kv_precision == .i8) {
                            try self.qwen4_kernels.encodeQsaSdpaDenseSplitKI8Stage1(
                                enc,
                                q_slice,
                                BufferSlice.whole(&qs.k_cache),
                                BufferSlice.whole(&qs.v_cache),
                                BufferSlice.whole(&qs.k_scales.?),
                                BufferSlice.whole(&qs.v_scales.?),
                                pout_slice,
                                pml_slice,
                                out_slice,
                                len_b,
                                kv_len_b,
                                cfg.num_attention_heads,
                                cfg.num_key_value_heads,
                                cfg.head_dim,
                                p_off,
                                qs.padded_seq,
                                splits,
                            );
                        } else {
                            // F32 dense decode handles merge internally -> mark `slot_splits[bi] = 1`
                            slot_splits[bi] = 1;
                            try self.fast_kernels.encodeDenseSdpaDecodeSplitKF32(
                                enc,
                                q_slice,
                                BufferSlice.whole(&qs.k_cache),
                                BufferSlice.whole(&qs.v_cache),
                                pout_slice,
                                pml_slice,
                                out_slice,
                                len_b,
                                kv_len_b,
                                cfg.num_attention_heads,
                                cfg.num_key_value_heads,
                                cfg.head_dim,
                                p_off,
                                32,
                                qs.padded_seq,
                                splits,
                            );
                        }
                    }
                }
                var all_merged = any_merge;
                if (all_merged) {
                    for (0..slot_indices.len) |bi| {
                        if (slot_splits[bi] <= 1) {
                            all_merged = false;
                            break;
                        }
                    }
                }
                const fused_packed_merge_i8 = all_merged and self.useW8A8Nax(total_m) and
                    (cfg.qDim() % HINT8_BLOCK_SIZE) == 0 and
                    self.qwen4_kernels.canUseQsaSdpaSplitKMergeGateFwhtI8(cfg.num_attention_heads, cfg.head_dim);
                if (any_merge) {
                    enc.memoryBarrier();
                    for (slot_indices, 0..) |_, bi| {
                        if (slot_splits[bi] <= 1) continue;
                        const ro64: u64 = @intCast(row_off[bi]);
                        if (fused_packed_merge_i8) {
                            try self.qwen4_kernels.encodeQsaSdpaSplitKMergeGateFwhtI8(
                                enc,
                                BufferSlice.at(&self.sdpa_partial_out, ro64 * row_pout_bytes),
                                BufferSlice.at(&self.sdpa_partial_ml, ro64 * row_pml_bytes),
                                BufferSlice.at(&self.gate_buf, ro64 * q_row_bytes),
                                BufferSlice.at(&self.x_i8_buf, ro64 * @as(u64, cfg.qDim())),
                                BufferSlice.at(&self.x_scales_buf, ro64 * @sizeOf(f32)),
                                lens[bi],
                                cfg.num_attention_heads,
                                cfg.head_dim,
                                slot_splits[bi],
                            );
                        } else {
                            try self.qwen4_kernels.encodeQsaSdpaSplitKMerge(
                                enc,
                                BufferSlice.at(&self.sdpa_partial_out, ro64 * row_pout_bytes),
                                BufferSlice.at(&self.sdpa_partial_ml, ro64 * row_pml_bytes),
                                BufferSlice.at(&self.attn_out, ro64 * q_row_bytes),
                                lens[bi],
                                cfg.num_attention_heads,
                                cfg.head_dim,
                                slot_splits[bi],
                            );
                        }
                    }
                }
                enc.memoryBarrier();

                // Shared Attention Sigmoid Gate + O Proj + HC Inject across all `total_m` verify rows
                if (!self.useW8A8Nax(total_m) and total_m <= 8 and (cfg.qDim() % HINT8_BLOCK_SIZE) == 0) {
                    try self.qwen4_kernels.encodeAttnSigmoidGateRotateH8(
                        enc,
                        BufferSlice.whole(&self.attn_out),
                        BufferSlice.whole(&self.gate_buf),
                        BufferSlice.whole(&self.x_rot_buf),
                        total_m,
                        cfg.qDim(),
                    );
                    enc.memoryBarrier();
                    if (total_m == 1) {
                        try self.qwen4_kernels.encodeH8MvHcInject(
                            enc,
                            BufferSlice.whole(&self.x_rot_buf),
                            aw.o_proj.weightsSlice(),
                            aw.o_proj.scalesSlice(),
                            BufferSlice.whole(&self.hc_inject),
                            BufferSlice.whole(&self.hyper_buf),
                            aw.o_proj.rows_per_expert,
                            aw.o_proj.cols,
                            hc,
                        );
                    } else {
                        try self.qwen4_kernels.encodeH8SmallMHcInject(
                            enc,
                            BufferSlice.whole(&self.x_rot_buf),
                            aw.o_proj.weightsSlice(),
                            aw.o_proj.scalesSlice(),
                            BufferSlice.whole(&self.hc_inject),
                            BufferSlice.whole(&self.hyper_buf),
                            total_m,
                            aw.o_proj.rows_per_expert,
                            aw.o_proj.cols,
                            hc,
                        );
                    }
                    enc.memoryBarrier();
                } else if (self.useW8A8Nax(total_m) and (cfg.qDim() % HINT8_BLOCK_SIZE) == 0) {
                    if (!fused_packed_merge_i8) {
                        try self.qwen4_kernels.encodeAttnSigmoidGateFwhtI8(
                            enc,
                            BufferSlice.whole(&self.attn_out),
                            BufferSlice.whole(&self.gate_buf),
                            BufferSlice.whole(&self.x_i8_buf),
                            BufferSlice.whole(&self.x_scales_buf),
                            total_m,
                            cfg.qDim(),
                        );
                        enc.memoryBarrier();
                    }
                    if (total_m <= 64 and (aw.o_proj.rows_per_expert % 32) == 0 and
                        self.qwen4_kernels.matmul_i8_w8a8_nax_pc_narrow_hc_inject_16x32 != null)
                    {
                        try self.qwen4_kernels.encodeMatmulI8W8A8NaxNarrowHcInject(
                            enc,
                            BufferSlice.whole(&self.x_i8_buf),
                            BufferSlice.whole(&self.x_scales_buf),
                            aw.o_proj.weightsSlice(),
                            aw.o_proj.scalesSlice(),
                            BufferSlice.whole(&self.hc_inject),
                            BufferSlice.whole(&self.hyper_buf),
                            total_m,
                            aw.o_proj.rows_per_expert,
                            aw.o_proj.cols,
                            hc,
                        );
                        enc.memoryBarrier();
                    } else {
                        try self.encodeHint8LinearPrepared(enc, &aw.o_proj, BufferSlice.whole(&self.sub_out), total_m);
                        enc.memoryBarrier();
                        try self.qwen4_kernels.encodeHcInject(
                            enc,
                            BufferSlice.whole(&self.hyper_buf),
                            BufferSlice.whole(&self.sub_out),
                            BufferSlice.whole(&self.hc_inject),
                            total_m,
                            d,
                            hc,
                        );
                        enc.memoryBarrier();
                    }
                } else {
                    try self.qwen4_kernels.encodeAttnSigmoidGate(
                        enc,
                        BufferSlice.whole(&self.attn_out),
                        BufferSlice.whole(&self.gate_buf),
                        total_m * cfg.qDim(),
                    );
                    enc.memoryBarrier();
                    try self.encodeOutProjAndHcInject(enc, BufferSlice.whole(&self.attn_out), &aw.o_proj, total_m, false);
                }
            },
        }

        // 3. Shared MoE across all `total_m` packed verify tokens!
        try self.encodeMoeSublayer(enc, lw, total_m, false);
    }

    fn encodeMoeSublayer(
        self: *Qwen4MetalSession,
        enc: *ComputeEncoder,
        lw: *const MetalLayerWeights,
        seq_len: usize,
        use_f16_hyper: bool,
    ) MetalError!void {
        const cfg = &self.weights.config;
        const d = cfg.hidden_size;
        const hc = cfg.hc_count;

        try self.encodeHcForward(enc, &lw.mlp_hc, seq_len, use_f16_hyper);
        const mw = &lw.moe;

        if (seq_len == 1) {
            // Wave 1: Overlap input FWHT-256 rotation with BF16 router projection
            try self.int8_kernels.encodeRotateHint8B256(enc, BufferSlice.whole(&self.mixed_buf), BufferSlice.whole(&self.x_rot_buf), 1, d, HINT8_SEED);
            try self.qwen4_kernels.encodeMoeRouterProjOnly(
                enc,
                BufferSlice.whole(&self.mixed_buf),
                BufferSlice.whole(&mw.router_gate),
                BufferSlice.whole(&mw.shared_expert_gate),
                BufferSlice.whole(&self.moe_router_logits),
                BufferSlice.whole(&self.moe_sh_gate),
                1,
                d,
                cfg.num_experts,
                cfg.num_experts_per_tok,
            );
            enc.memoryBarrier();

            if (cfg.num_experts <= 256 and cfg.num_experts_per_tok <= 32) {
                // Wave 2: 512-TG Fused TopK+Routed Gate/Up/SiLU || 64-TG Shared SwiGLU (576 TGs concurrent, kills 40 barriers!)
                try self.qwen4_kernels.encodeMoeTopkGateUpSiluH8(
                    enc,
                    BufferSlice.whole(&self.x_rot_buf),
                    BufferSlice.whole(&self.moe_router_logits),
                    BufferSlice.whole(&self.moe_topk_idx),
                    BufferSlice.whole(&self.moe_topk_w),
                    mw.experts_gate.weightsSlice(),
                    mw.experts_gate.scalesSlice(),
                    mw.experts_up.weightsSlice(),
                    mw.experts_up.scalesSlice(),
                    BufferSlice.whole(&self.moe_act),
                    d,
                    cfg.moe_intermediate_size,
                    cfg.num_experts_per_tok,
                    cfg.num_experts,
                );
                try self.qwen4_kernels.encodeSharedSwiGluSmallMH8(
                    enc,
                    BufferSlice.whole(&self.x_rot_buf),
                    mw.shared_gate_up_bank.sliceWeightSlice(0),
                    mw.shared_gate_up_bank.sliceScaleSlice(0),
                    mw.shared_gate_up_bank.sliceWeightSlice(1),
                    mw.shared_gate_up_bank.sliceScaleSlice(1),
                    BufferSlice.whole(&self.moe_sh_act),
                    1,
                    cfg.shared_expert_intermediate_size,
                    d,
                );
                enc.memoryBarrier();

                // Wave 3: 16-TG Routed || 2-TG Shared L2-resident FWHT-256 (concurrent in ONE wave!)
                // (Beats redundant 256-TG inline FWHT `moe_down_inject_inline_h8` on M=1 decode: 8.69 vs 8.78 ms/tok.)
                try self.int8_kernels.encodeRotateHint8B256(
                    enc,
                    BufferSlice.whole(&self.moe_act),
                    BufferSlice.whole(&self.moe_act_rot),
                    cfg.num_experts_per_tok,
                    cfg.moe_intermediate_size,
                    HINT8_SEED,
                );
                try self.int8_kernels.encodeRotateHint8B256(
                    enc,
                    BufferSlice.whole(&self.moe_sh_act),
                    BufferSlice.whole(&self.moe_sh_act_rot),
                    1,
                    cfg.shared_expert_intermediate_size,
                    HINT8_SEED,
                );
                enc.memoryBarrier();
            } else {
                // Fallback for E > 256 or K > 32: standalone TopK || Shared SwiGLU -> Routed Gate/Up -> FWHT
                try self.qwen4_kernels.encodeMoeRouterTopkOnly(
                    enc,
                    BufferSlice.whole(&self.moe_router_logits),
                    BufferSlice.whole(&self.moe_topk_idx),
                    BufferSlice.whole(&self.moe_topk_w),
                    1,
                    d,
                    cfg.num_experts,
                    cfg.num_experts_per_tok,
                );
                try self.qwen4_kernels.encodeSharedSwiGluSmallMH8(
                    enc,
                    BufferSlice.whole(&self.x_rot_buf),
                    mw.shared_gate_up_bank.sliceWeightSlice(0),
                    mw.shared_gate_up_bank.sliceScaleSlice(0),
                    mw.shared_gate_up_bank.sliceWeightSlice(1),
                    mw.shared_gate_up_bank.sliceScaleSlice(1),
                    BufferSlice.whole(&self.moe_sh_act),
                    1,
                    cfg.shared_expert_intermediate_size,
                    d,
                );
                enc.memoryBarrier();

                try self.qwen4_kernels.encodeMoeGateUpSiluH8(
                    enc,
                    BufferSlice.whole(&self.x_rot_buf),
                    BufferSlice.whole(&self.moe_topk_idx),
                    mw.experts_gate.weightsSlice(),
                    mw.experts_gate.scalesSlice(),
                    mw.experts_up.weightsSlice(),
                    mw.experts_up.scalesSlice(),
                    BufferSlice.whole(&self.moe_act),
                    1,
                    d,
                    cfg.moe_intermediate_size,
                    cfg.num_experts_per_tok,
                    cfg.num_experts,
                );
                try self.int8_kernels.encodeRotateHint8B256(
                    enc,
                    BufferSlice.whole(&self.moe_sh_act),
                    BufferSlice.whole(&self.moe_sh_act_rot),
                    1,
                    cfg.shared_expert_intermediate_size,
                    HINT8_SEED,
                );
                enc.memoryBarrier();

                try self.int8_kernels.encodeRotateHint8B256(
                    enc,
                    BufferSlice.whole(&self.moe_act),
                    BufferSlice.whole(&self.moe_act_rot),
                    cfg.num_experts_per_tok,
                    cfg.moe_intermediate_size,
                    HINT8_SEED,
                );
                enc.memoryBarrier();
            }

            // Wave 4 (or Wave 5 fallback): Zero-barrier 256-TG HINT8 routed down + shared down + HC inject!
            try self.qwen4_kernels.encodeMoeDownInjectH8(
                enc,
                BufferSlice.whole(&self.moe_act_rot),
                BufferSlice.whole(&self.moe_topk_idx),
                BufferSlice.whole(&self.moe_topk_w),
                mw.experts_down.weightsSlice(),
                mw.experts_down.scalesSlice(),
                BufferSlice.whole(&self.moe_sh_act_rot),
                BufferSlice.whole(&self.moe_sh_gate),
                mw.shared_down.weightsSlice(),
                mw.shared_down.scalesSlice(),
                BufferSlice.whole(&self.hc_inject),
                BufferSlice.whole(&self.hyper_buf),
                d,
                cfg.moe_intermediate_size,
                cfg.shared_expert_intermediate_size,
                cfg.num_experts_per_tok,
                cfg.num_experts,
                hc,
            );
            enc.memoryBarrier();
            return;
        }

        if (seq_len <= 8 and seq_len * cfg.num_experts_per_tok <= 64) {
            const use_ep_down = (seq_len >= 3) and (cfg.moe_intermediate_size <= 0xFFFF) and (d <= 0xFFFF);
            const use_smallm_moe_nax = use_ep_down and
                self.qwen4_kernels.has_nax and
                (d % 32) == 0 and
                (cfg.moe_intermediate_size % 16) == 0 and
                (cfg.shared_expert_intermediate_size % 16) == 0 and
                (d >= 4 * HINT8_BLOCK_SIZE) and
                (cfg.moe_intermediate_size >= 2 * HINT8_BLOCK_SIZE) and
                (cfg.shared_expert_intermediate_size >= 2 * HINT8_BLOCK_SIZE) and
                self.qwen4_kernels.shared_swiglu_dualfp16_nax_16_f32 != null and
                self.qwen4_kernels.moe_gate_up_silu_hot_dualfp16_nax_16 != null and
                self.qwen4_kernels.shared_down_dualfp16_nax_f32 != null and
                self.qwen4_kernels.moe_down_hot_nax_f16 != null;

            // Wave 1: Overlap input rotation (Dual-FP16 for NAX M=3..8, else FP16) with FP32 BF16 router projection
            if (use_smallm_moe_nax) {
                try self.qwen4_kernels.encodeRotateHint8B256DualFp16(enc, BufferSlice.whole(&self.mixed_buf), BufferSlice.whole(&self.x_rot_buf), seq_len, d, HINT8_SEED);
            } else {
                try self.qwen4_kernels.encodeRotateHint8B256F16(enc, BufferSlice.whole(&self.mixed_buf), BufferSlice.whole(&self.x_rot_buf), seq_len, d, HINT8_SEED);
            }
            try self.qwen4_kernels.encodeMoeRouterProjOnly(
                enc,
                BufferSlice.whole(&self.mixed_buf),
                BufferSlice.whole(&mw.router_gate),
                BufferSlice.whole(&mw.shared_expert_gate),
                BufferSlice.whole(&self.moe_router_logits),
                BufferSlice.whole(&self.moe_sh_gate),
                seq_len,
                d,
                cfg.num_experts,
                cfg.num_experts_per_tok,
            );
            enc.memoryBarrier();

            // Wave 2: 1-TG parallel TopK+Dedup || Shared SwiGLU (Dual-FP16 NAX-16 for M=3..8, FP16 GEMV for M=2)
            if (use_smallm_moe_nax) {
                try self.qwen4_kernels.encodeMoeRouterTopkDedupSmallMHot(
                    enc,
                    BufferSlice.whole(&self.moe_router_logits),
                    BufferSlice.whole(&self.moe_topk_idx),
                    BufferSlice.whole(&self.moe_topk_w),
                    BufferSlice.whole(&self.moe_exp_offsets),
                    BufferSlice.whole(&self.moe_sorted_slots),
                    seq_len,
                    cfg.moe_intermediate_size,
                    d,
                    cfg.num_experts,
                    cfg.num_experts_per_tok,
                    2,
                );
                try self.qwen4_kernels.encodeSharedSwiGluDualFp16Nax(
                    enc,
                    BufferSlice.whole(&self.x_rot_buf),
                    mw.shared_gate_up_bank.sliceWeightSlice(0),
                    mw.shared_gate_up_bank.sliceScaleSlice(0),
                    mw.shared_gate_up_bank.sliceWeightSlice(1),
                    mw.shared_gate_up_bank.sliceScaleSlice(1),
                    BufferSlice.whole(&self.moe_sh_act),
                    seq_len,
                    cfg.shared_expert_intermediate_size,
                    d,
                );
            } else {
                if (use_ep_down) {
                    try self.qwen4_kernels.encodeMoeRouterTopkDedupSmallMWithDown(
                        enc,
                        BufferSlice.whole(&self.moe_router_logits),
                        BufferSlice.whole(&self.moe_topk_idx),
                        BufferSlice.whole(&self.moe_topk_w),
                        BufferSlice.whole(&self.moe_exp_offsets),
                        BufferSlice.whole(&self.moe_sorted_slots),
                        seq_len,
                        cfg.moe_intermediate_size,
                        d,
                        cfg.num_experts,
                        cfg.num_experts_per_tok,
                    );
                } else {
                    try self.qwen4_kernels.encodeMoeRouterTopkDedupSmallMOnly(
                        enc,
                        BufferSlice.whole(&self.moe_router_logits),
                        BufferSlice.whole(&self.moe_topk_idx),
                        BufferSlice.whole(&self.moe_topk_w),
                        BufferSlice.whole(&self.moe_exp_offsets),
                        BufferSlice.whole(&self.moe_sorted_slots),
                        seq_len,
                        cfg.moe_intermediate_size,
                        cfg.num_experts,
                        cfg.num_experts_per_tok,
                    );
                }
                try self.qwen4_kernels.encodeSharedSwiGluSmallMH8F16In(
                    enc,
                    BufferSlice.whole(&self.x_rot_buf),
                    mw.shared_gate_up_bank.sliceWeightSlice(0),
                    mw.shared_gate_up_bank.sliceScaleSlice(0),
                    mw.shared_gate_up_bank.sliceWeightSlice(1),
                    mw.shared_gate_up_bank.sliceScaleSlice(1),
                    BufferSlice.whole(&self.moe_sh_act),
                    seq_len,
                    cfg.shared_expert_intermediate_size,
                    d,
                );
            }
            enc.memoryBarrier();

            // Wave 3: Routed gate+up+SiLU (single-slot GEMV || multi-slot Dual-FP16 NAX-16 at M=3..8) || shared FWHT-256
            if (use_smallm_moe_nax) {
                try self.qwen4_kernels.encodeMoeGateUpSiluSingleAndMultiDualFp16Nax(
                    enc,
                    BufferSlice.whole(&self.x_rot_buf),
                    BufferSlice.whole(&self.moe_exp_offsets),
                    BufferSlice.whole(&self.moe_sorted_slots),
                    mw.experts_gate.weightsSlice(),
                    mw.experts_gate.scalesSlice(),
                    mw.experts_up.weightsSlice(),
                    mw.experts_up.scalesSlice(),
                    BufferSlice.whole(&self.moe_act),
                    seq_len,
                    d,
                    cfg.moe_intermediate_size,
                    cfg.num_experts_per_tok,
                    cfg.num_experts,
                );
                try self.qwen4_kernels.encodeRotateHint8B256DualFp16(
                    enc,
                    BufferSlice.whole(&self.moe_sh_act),
                    BufferSlice.whole(&self.moe_sh_act_rot),
                    seq_len,
                    cfg.shared_expert_intermediate_size,
                    HINT8_SEED,
                );
            } else {
                try self.qwen4_kernels.encodeMoeGateUpSiluDedupH8F16In(
                    enc,
                    BufferSlice.whole(&self.x_rot_buf),
                    BufferSlice.whole(&self.moe_exp_offsets),
                    BufferSlice.whole(&self.moe_sorted_slots),
                    mw.experts_gate.weightsSlice(),
                    mw.experts_gate.scalesSlice(),
                    mw.experts_up.weightsSlice(),
                    mw.experts_up.scalesSlice(),
                    BufferSlice.whole(&self.moe_act),
                    seq_len,
                    d,
                    cfg.moe_intermediate_size,
                    cfg.num_experts_per_tok,
                    cfg.num_experts,
                );
                try self.qwen4_kernels.encodeRotateHint8B256F16(
                    enc,
                    BufferSlice.whole(&self.moe_sh_act),
                    BufferSlice.whole(&self.moe_sh_act_rot),
                    seq_len,
                    cfg.shared_expert_intermediate_size,
                    HINT8_SEED,
                );
            }
            enc.memoryBarrier();

            // Wave 4: L2-resident FP16 FWHT-256 of routed activations (rotates ONCE -> zero per-TG redundant FWHT!)
            try self.qwen4_kernels.encodeRotateHint8B256F16(
                enc,
                BufferSlice.whole(&self.moe_act),
                BufferSlice.whole(&self.moe_act_rot),
                seq_len * cfg.num_experts_per_tok,
                cfg.moe_intermediate_size,
                HINT8_SEED,
            );
            enc.memoryBarrier();

            // Wave 5: Expert-parallel routed down (single GEMV || multi-slot NAX) || shared down (Dual-FP16 NAX) -> reduce + HC inject!
            if (use_smallm_moe_nax) {
                try self.qwen4_kernels.encodeMoeDownExpertParallelSmallMNax(
                    enc,
                    BufferSlice.whole(&self.moe_act_rot),
                    BufferSlice.whole(&self.moe_exp_offsets),
                    BufferSlice.whole(&self.moe_sorted_slots),
                    BufferSlice.whole(&self.moe_topk_w),
                    mw.experts_down.weightsSlice(),
                    mw.experts_down.scalesSlice(),
                    BufferSlice.whole(&self.moe_sorted_down),
                    BufferSlice.whole(&self.moe_sh_act_rot),
                    BufferSlice.whole(&self.moe_sh_gate),
                    mw.shared_down.weightsSlice(),
                    mw.shared_down.scalesSlice(),
                    BufferSlice.whole(&self.moe_sh_down),
                    BufferSlice.whole(&self.hc_inject),
                    BufferSlice.whole(&self.hyper_buf),
                    seq_len,
                    d,
                    cfg.moe_intermediate_size,
                    cfg.shared_expert_intermediate_size,
                    cfg.num_experts_per_tok,
                    cfg.num_experts,
                    hc,
                );
            } else if (use_ep_down) {
                try self.qwen4_kernels.encodeMoeDownExpertParallelSmallMH8F16(
                    enc,
                    BufferSlice.whole(&self.moe_act_rot),
                    BufferSlice.whole(&self.moe_exp_offsets),
                    BufferSlice.whole(&self.moe_sorted_slots),
                    BufferSlice.whole(&self.moe_topk_w),
                    mw.experts_down.weightsSlice(),
                    mw.experts_down.scalesSlice(),
                    BufferSlice.whole(&self.moe_sorted_down),
                    BufferSlice.whole(&self.moe_sh_act_rot),
                    BufferSlice.whole(&self.moe_sh_gate),
                    mw.shared_down.weightsSlice(),
                    mw.shared_down.scalesSlice(),
                    BufferSlice.whole(&self.moe_sh_down),
                    BufferSlice.whole(&self.hc_inject),
                    BufferSlice.whole(&self.hyper_buf),
                    seq_len,
                    d,
                    cfg.moe_intermediate_size,
                    cfg.shared_expert_intermediate_size,
                    cfg.num_experts_per_tok,
                    cfg.num_experts,
                    hc,
                );
            } else {
                try self.qwen4_kernels.encodeMoeDownInjectDedupH8F16(
                    enc,
                    BufferSlice.whole(&self.moe_act_rot),
                    BufferSlice.whole(&self.moe_exp_offsets),
                    BufferSlice.whole(&self.moe_sorted_slots),
                    BufferSlice.whole(&self.moe_topk_w),
                    mw.experts_down.weightsSlice(),
                    mw.experts_down.scalesSlice(),
                    BufferSlice.whole(&self.moe_sh_act_rot),
                    BufferSlice.whole(&self.moe_sh_gate),
                    mw.shared_down.weightsSlice(),
                    mw.shared_down.scalesSlice(),
                    BufferSlice.whole(&self.hc_inject),
                    BufferSlice.whole(&self.hyper_buf),
                    seq_len,
                    d,
                    cfg.moe_intermediate_size,
                    cfg.shared_expert_intermediate_size,
                    cfg.num_experts_per_tok,
                    cfg.num_experts,
                    hc,
                );
            }
            enc.memoryBarrier();
            return;
        }

        // Pair-density crossover guard (M = 9..MOE_SPARSE_PAIR_MAX_M with <= 1.0 avg token/expert):
        // Avoids 32-row NAX tile zero-padding & low-TG Gate+Up under-occupancy when active experts
        // average 1-3 tokens each, using indirect-grid 4-tok/pass bucketed HINT8 GEMV instead!
        const total_pairs: usize = seq_len * cfg.num_experts_per_tok;
        const use_sparse_pair_moe = seq_len > 8 and
            seq_len <= MOE_SPARSE_PAIR_MAX_M and
            total_pairs <= cfg.num_experts and
            ((d + 7) / 8) <= 1023 and
            ((cfg.moe_intermediate_size + 7) / 8) <= 1023;

        if (use_sparse_pair_moe) {
            const can_fuse_topk_bucket = (cfg.num_experts <= 256 and cfg.num_experts_per_tok <= 32);
            // Wave 1: Overlap FP16 input rotation (halves `x_rot` BW!) with BF16 router projection
            try self.qwen4_kernels.encodeRotateHint8B256F16(enc, BufferSlice.whole(&self.mixed_buf), BufferSlice.whole(&self.x_rot_buf), seq_len, d, HINT8_SEED);
            if (can_fuse_topk_bucket) {
                try self.qwen4_kernels.encodeMoeRouterProjOnly(
                    enc,
                    BufferSlice.whole(&self.mixed_buf),
                    BufferSlice.whole(&mw.router_gate),
                    BufferSlice.whole(&mw.shared_expert_gate),
                    BufferSlice.whole(&self.moe_router_logits),
                    BufferSlice.whole(&self.moe_sh_gate),
                    seq_len,
                    d,
                    cfg.num_experts,
                    cfg.num_experts_per_tok,
                );
            } else {
                try self.qwen4_kernels.encodeMoeRouter(
                    enc,
                    BufferSlice.whole(&self.mixed_buf),
                    BufferSlice.whole(&mw.router_gate),
                    BufferSlice.whole(&mw.shared_expert_gate),
                    BufferSlice.whole(&self.moe_router_logits),
                    BufferSlice.whole(&self.moe_topk_idx),
                    BufferSlice.whole(&self.moe_topk_w),
                    BufferSlice.whole(&self.moe_sh_gate),
                    seq_len,
                    d,
                    cfg.num_experts,
                    cfg.num_experts_per_tok,
                );
            }
            enc.memoryBarrier();

            // Wave 2: Fused TopK + Bucket-Sort (+ sparse indirect args) || Single-dispatch FP16-in Shared SwiGLU!
            if (can_fuse_topk_bucket) {
                try self.qwen4_kernels.encodeMoeRouterTopkBucketSortSparse(
                    enc,
                    BufferSlice.whole(&self.moe_router_logits),
                    BufferSlice.whole(&self.moe_topk_idx),
                    BufferSlice.whole(&self.moe_topk_w),
                    BufferSlice.whole(&self.moe_exp_offsets),
                    BufferSlice.whole(&self.moe_sorted_slots),
                    BufferSlice.whole(&self.moe_slot_to_sorted),
                    BufferSlice.whole(&self.moe_worklist),
                    seq_len,
                    d,
                    cfg.moe_intermediate_size,
                    cfg.num_experts,
                    cfg.num_experts_per_tok,
                );
            } else {
                try self.qwen4_kernels.encodeMoeBucketSortWithIndirectSparse(
                    enc,
                    BufferSlice.whole(&self.moe_topk_idx),
                    BufferSlice.whole(&self.moe_exp_offsets),
                    BufferSlice.whole(&self.moe_sorted_slots),
                    BufferSlice.whole(&self.moe_slot_to_sorted),
                    BufferSlice.whole(&self.moe_worklist),
                    seq_len,
                    d,
                    cfg.moe_intermediate_size,
                    cfg.num_experts,
                    cfg.num_experts_per_tok,
                );
            }
            try self.qwen4_kernels.encodeSharedSwiGluBatchH8F16In(
                enc,
                BufferSlice.whole(&self.x_rot_buf),
                mw.shared_gate_up_bank.sliceWeightSlice(0),
                mw.shared_gate_up_bank.sliceScaleSlice(0),
                mw.shared_gate_up_bank.sliceWeightSlice(1),
                mw.shared_gate_up_bank.sliceScaleSlice(1),
                BufferSlice.whole(&self.moe_sh_act),
                seq_len,
                cfg.shared_expert_intermediate_size,
                d,
            );
            enc.memoryBarrier();

            // Wave 3: FP16-in Indirect Sparse-Pair Bucketed Routed Gate+Up+SiLU || Shared Down Prep
            try self.qwen4_kernels.encodeMoeSparseGateUpSiluH8F16InIndirect(
                enc,
                BufferSlice.whole(&self.x_rot_buf),
                BufferSlice.whole(&self.moe_exp_offsets),
                BufferSlice.whole(&self.moe_sorted_slots),
                BufferSlice.whole(&self.moe_worklist),
                mw.experts_gate.weightsSlice(),
                mw.experts_gate.scalesSlice(),
                mw.experts_up.weightsSlice(),
                mw.experts_up.scalesSlice(),
                BufferSlice.whole(&self.moe_act),
                seq_len,
                d,
                cfg.moe_intermediate_size,
                cfg.num_experts_per_tok,
                cfg.num_experts,
            );
            const shared_fp16 = self.projection(seq_len) == .fp16;
            if (shared_fp16) {
                try self.qwen4_kernels.encodeRotateHint8B256F16(
                    enc,
                    BufferSlice.whole(&self.moe_sh_act),
                    BufferSlice.whole(&self.moe_sh_act_rot),
                    seq_len,
                    cfg.shared_expert_intermediate_size,
                    HINT8_SEED,
                );
            } else if (self.int8_kernels.hasW8A8PcNax()) {
                try self.int8_kernels.encodeFwhtQuantizeI8Pc(
                    enc,
                    BufferSlice.whole(&self.moe_sh_act),
                    BufferSlice.whole(&self.moe_sh_act_i8),
                    BufferSlice.whole(&self.moe_sh_act_scales),
                    seq_len,
                    cfg.shared_expert_intermediate_size,
                    HINT8_SEED,
                );
            } else {
                try self.int8_kernels.encodeRotateHint8B256(
                    enc,
                    BufferSlice.whole(&self.moe_sh_act),
                    BufferSlice.whole(&self.moe_sh_act_rot),
                    seq_len,
                    cfg.shared_expert_intermediate_size,
                    HINT8_SEED,
                );
            }
            enc.memoryBarrier();

            // Wave 4: L2-resident FP16 FWHT-256 of sorted routed acts || Shared Down Matmul (single-read m64 for M=17..32!)
            try self.qwen4_kernels.encodeRotateHint8B256F16(
                enc,
                BufferSlice.whole(&self.moe_act),
                BufferSlice.whole(&self.moe_act_rot),
                total_pairs,
                cfg.moe_intermediate_size,
                HINT8_SEED,
            );
            if (shared_fp16) {
                try self.int8_kernels.encodeMatmulI8Fp16Pc(
                    enc,
                    BufferSlice.whole(&self.moe_sh_act_rot),
                    mw.shared_down.weightsSlice(),
                    mw.shared_down.scalesSlice(),
                    BufferSlice.whole(&self.moe_sh_down),
                    seq_len,
                    d,
                    cfg.shared_expert_intermediate_size,
                );
            } else if (self.int8_kernels.hasW8A8PcNax()) {
                if (seq_len >= 17 and self.qwen4_kernels.matmul_i8_w8a8_nax_pc_m64_f32 != null) {
                    try self.qwen4_kernels.encodeMatmulI8W8A8NaxM64F32(
                        enc,
                        BufferSlice.whole(&self.moe_sh_act_i8),
                        BufferSlice.whole(&self.moe_sh_act_scales),
                        mw.shared_down.weightsSlice(),
                        mw.shared_down.scalesSlice(),
                        BufferSlice.whole(&self.moe_sh_down),
                        seq_len,
                        d,
                        cfg.shared_expert_intermediate_size,
                    );
                } else {
                    try self.int8_kernels.encodeMatmulI8W8A8Pc(
                        enc,
                        BufferSlice.whole(&self.moe_sh_act_i8),
                        BufferSlice.whole(&self.moe_sh_act_scales),
                        mw.shared_down.weightsSlice(),
                        mw.shared_down.scalesSlice(),
                        null,
                        BufferSlice.whole(&self.moe_sh_down),
                        seq_len,
                        d,
                        cfg.shared_expert_intermediate_size,
                    );
                }
            } else {
                try self.int8_kernels.encodeGemvHint8PcPreRotated(
                    enc,
                    BufferSlice.whole(&self.moe_sh_act_rot),
                    mw.shared_down.weightsSlice(),
                    mw.shared_down.scalesSlice(),
                    null,
                    BufferSlice.whole(&self.moe_sh_down),
                    seq_len,
                    d,
                    cfg.shared_expert_intermediate_size,
                );
            }
            enc.memoryBarrier();

            // Wave 5: Indirect Sparse-Pair Bucketed 4-row/SG Routed Down -> FP16 `moe_sorted_down`!
            try self.qwen4_kernels.encodeMoeSparseDownH8F16Indirect(
                enc,
                BufferSlice.whole(&self.moe_act_rot),
                BufferSlice.whole(&self.moe_exp_offsets),
                BufferSlice.whole(&self.moe_worklist),
                mw.experts_down.weightsSlice(),
                mw.experts_down.scalesSlice(),
                BufferSlice.whole(&self.moe_sorted_down),
                seq_len,
                d,
                cfg.moe_intermediate_size,
                cfg.num_experts_per_tok,
                cfg.num_experts,
            );
            enc.memoryBarrier();
        } else if (self.qwen4_kernels.has_nax and self.int8_kernels.hasW8A8PcStacked()) {
            const use_fused_moe_gu_fwht = cfg.moe_intermediate_size == 512 and
                self.qwen4_kernels.moe_grouped_gate_up_silu_fwht_i8_w8a8_nax_pc != null;
            const use_moe_tile64 = use_fused_moe_gu_fwht and
                seq_len >= 1024 and
                self.qwen4_kernels.moe_grouped_gate_up_silu_fwht_i8_w8a8_nax_m64_pc != null and
                self.qwen4_kernels.moe_grouped_down_w8a8_nax_m64_pc != null;

            // Wave 1: FWHT + per-row i8 quantize || Router projection (NAX)
            try self.int8_kernels.encodeFwhtQuantizeI8Pc(
                enc,
                BufferSlice.whole(&self.mixed_buf),
                BufferSlice.whole(&self.x_i8_buf),
                BufferSlice.whole(&self.x_scales_buf),
                seq_len,
                d,
                HINT8_SEED,
            );
            try self.qwen4_kernels.encodeMoeRouterProjOnly(
                enc,
                BufferSlice.whole(&self.mixed_buf),
                BufferSlice.whole(&mw.router_gate),
                BufferSlice.whole(&mw.shared_expert_gate),
                BufferSlice.whole(&self.moe_router_logits),
                BufferSlice.whole(&self.moe_sh_gate),
                seq_len,
                d,
                cfg.num_experts,
                cfg.num_experts_per_tok,
            );
            enc.memoryBarrier();

            // Wave 2: Router top-K select || Single-dispatch Stacked Shared `[gate; up]` (128x128_sg8 / m64!)
            try self.qwen4_kernels.encodeMoeRouterTopkOnly(
                enc,
                BufferSlice.whole(&self.moe_router_logits),
                BufferSlice.whole(&self.moe_topk_idx),
                BufferSlice.whole(&self.moe_topk_w),
                seq_len,
                d,
                cfg.num_experts,
                cfg.num_experts_per_tok,
            );
            if (!(try self.qwen4_kernels.encodeMatmulI8W8A8NaxStacked4Wave2(
                enc,
                BufferSlice.whole(&self.x_i8_buf),
                BufferSlice.whole(&self.x_scales_buf),
                mw.shared_gate_up_bank.weightsSlice(),
                mw.shared_gate_up_bank.scalesSlice(),
                BufferSlice.whole(&self.moe_sh_act),
                BufferSlice.whole(&self.moe_sh_up_tmp),
                null,
                null,
                seq_len,
                d,
                mw.shared_gate_up_bank.num_slices,
                mw.shared_gate_up_bank.slice_rows,
                mw.shared_gate_up_bank.scale_elem_offsets,
            ))) {
                try self.int8_kernels.encodeMatmulI8W8A8PcStacked4(
                    enc,
                    BufferSlice.whole(&self.x_i8_buf),
                    BufferSlice.whole(&self.x_scales_buf),
                    mw.shared_gate_up_bank.weightsSlice(),
                    mw.shared_gate_up_bank.scalesSlice(),
                    BufferSlice.whole(&self.moe_sh_act),
                    BufferSlice.whole(&self.moe_sh_up_tmp),
                    null,
                    null,
                    seq_len,
                    d,
                    mw.shared_gate_up_bank.num_slices,
                    mw.shared_gate_up_bank.slice_rows,
                    mw.shared_gate_up_bank.scale_elem_offsets,
                    false,
                );
            }
            enc.memoryBarrier();

            // Wave 3: Shared SiLU*up + FWHT + i8 || Parallel 32-TG (or 1-TG small-M) bucket-sort (64-row tiles for M>=1024!)
            try self.int8_kernels.encodeSiluMulFwhtI8Pc(
                enc,
                BufferSlice.whole(&self.moe_sh_act),
                BufferSlice.whole(&self.moe_sh_up_tmp),
                BufferSlice.whole(&self.moe_sh_act_i8),
                BufferSlice.whole(&self.moe_sh_act_scales),
                seq_len,
                cfg.shared_expert_intermediate_size,
                HINT8_SEED,
            );
            if (total_pairs >= 2048 and cfg.num_experts <= 512) {
                try self.qwen4_kernels.encodeMoeBucketSortMultiWithIndirect(
                    enc,
                    BufferSlice.whole(&self.moe_topk_idx),
                    BufferSlice.whole(&self.moe_bucket_part_counts),
                    BufferSlice.whole(&self.moe_exp_offsets),
                    BufferSlice.whole(&self.moe_sorted_slots),
                    BufferSlice.whole(&self.moe_slot_to_sorted),
                    BufferSlice.whole(&self.moe_worklist),
                    seq_len,
                    d,
                    cfg.moe_intermediate_size,
                    cfg.num_experts,
                    cfg.num_experts_per_tok,
                    use_moe_tile64,
                );
            } else if (use_moe_tile64) {
                try self.qwen4_kernels.encodeMoeBucketSortWithIndirectM64(
                    enc,
                    BufferSlice.whole(&self.moe_topk_idx),
                    BufferSlice.whole(&self.moe_exp_offsets),
                    BufferSlice.whole(&self.moe_sorted_slots),
                    BufferSlice.whole(&self.moe_slot_to_sorted),
                    BufferSlice.whole(&self.moe_worklist),
                    seq_len,
                    d,
                    cfg.moe_intermediate_size,
                    cfg.num_experts,
                    cfg.num_experts_per_tok,
                );
            } else {
                try self.qwen4_kernels.encodeMoeBucketSortWithIndirect(
                    enc,
                    BufferSlice.whole(&self.moe_topk_idx),
                    BufferSlice.whole(&self.moe_exp_offsets),
                    BufferSlice.whole(&self.moe_sorted_slots),
                    BufferSlice.whole(&self.moe_slot_to_sorted),
                    BufferSlice.whole(&self.moe_worklist),
                    seq_len,
                    d,
                    cfg.moe_intermediate_size,
                    cfg.num_experts,
                    cfg.num_experts_per_tok,
                );
            }
            enc.memoryBarrier();

            // Wave 4: Gather expert-sorted x_i8 || Shared expert down (completes shared expert before routed MoE!)
            try self.qwen4_kernels.encodeMoeGatherXI8(
                enc,
                BufferSlice.whole(&self.x_i8_buf),
                BufferSlice.whole(&self.x_scales_buf),
                BufferSlice.whole(&self.moe_sorted_slots),
                BufferSlice.whole(&self.moe_sorted_x_i8),
                BufferSlice.whole(&self.moe_sorted_x_scales),
                seq_len,
                d,
                cfg.num_experts_per_tok,
                cfg.num_experts,
            );
            if (seq_len >= 17 and seq_len <= 47 and self.qwen4_kernels.matmul_i8_w8a8_nax_pc_m64_f32 != null) {
                try self.qwen4_kernels.encodeMatmulI8W8A8NaxM64F32(
                    enc,
                    BufferSlice.whole(&self.moe_sh_act_i8),
                    BufferSlice.whole(&self.moe_sh_act_scales),
                    mw.shared_down.weightsSlice(),
                    mw.shared_down.scalesSlice(),
                    BufferSlice.whole(&self.moe_sh_down),
                    seq_len,
                    d,
                    cfg.shared_expert_intermediate_size,
                );
            } else {
                try self.int8_kernels.encodeMatmulI8W8A8Pc(
                    enc,
                    BufferSlice.whole(&self.moe_sh_act_i8),
                    BufferSlice.whole(&self.moe_sh_act_scales),
                    mw.shared_down.weightsSlice(),
                    mw.shared_down.scalesSlice(),
                    null,
                    BufferSlice.whole(&self.moe_sh_down),
                    seq_len,
                    d,
                    cfg.shared_expert_intermediate_size,
                );
            }
            enc.memoryBarrier();

            // Wave 5: Indirect-grid Fused Grouped W8A8 NAX routed gate+up+SiLU+FWHT-256+i8 (TILE_M=64 for M>=1024!)
            if (use_moe_tile64) {
                try self.qwen4_kernels.encodeMoeGroupedGateUpSiluFwhtI8W8A8NaxM64Indirect(
                    enc,
                    BufferSlice.whole(&self.moe_sorted_x_i8),
                    BufferSlice.whole(&self.moe_sorted_x_scales),
                    BufferSlice.whole(&self.moe_exp_offsets),
                    BufferSlice.whole(&self.moe_worklist),
                    mw.experts_gate.weightsSlice(),
                    mw.experts_gate.scalesSlice(),
                    mw.experts_up.weightsSlice(),
                    mw.experts_up.scalesSlice(),
                    BufferSlice.whole(&self.moe_sorted_act_i8),
                    BufferSlice.whole(&self.moe_sorted_act_scales),
                    seq_len,
                    d,
                    cfg.moe_intermediate_size,
                    cfg.num_experts_per_tok,
                    cfg.num_experts,
                );
            } else if (use_fused_moe_gu_fwht) {
                try self.qwen4_kernels.encodeMoeGroupedGateUpSiluFwhtI8W8A8NaxIndirect(
                    enc,
                    BufferSlice.whole(&self.moe_sorted_x_i8),
                    BufferSlice.whole(&self.moe_sorted_x_scales),
                    BufferSlice.whole(&self.moe_exp_offsets),
                    BufferSlice.whole(&self.moe_worklist),
                    mw.experts_gate.weightsSlice(),
                    mw.experts_gate.scalesSlice(),
                    mw.experts_up.weightsSlice(),
                    mw.experts_up.scalesSlice(),
                    BufferSlice.whole(&self.moe_sorted_act_i8),
                    BufferSlice.whole(&self.moe_sorted_act_scales),
                    seq_len,
                    d,
                    cfg.moe_intermediate_size,
                    cfg.num_experts_per_tok,
                    cfg.num_experts,
                );
            } else {
                try self.qwen4_kernels.encodeMoeGroupedGateUpSiluW8A8NaxIndirect(
                    enc,
                    BufferSlice.whole(&self.moe_sorted_x_i8),
                    BufferSlice.whole(&self.moe_sorted_x_scales),
                    BufferSlice.whole(&self.moe_exp_offsets),
                    BufferSlice.whole(&self.moe_worklist),
                    mw.experts_gate.weightsSlice(),
                    mw.experts_gate.scalesSlice(),
                    mw.experts_up.weightsSlice(),
                    mw.experts_up.scalesSlice(),
                    BufferSlice.whole(&self.moe_act),
                    seq_len,
                    d,
                    cfg.moe_intermediate_size,
                    cfg.num_experts_per_tok,
                    cfg.num_experts,
                );
            }
            enc.memoryBarrier();

            if (!use_fused_moe_gu_fwht) {
                // FWHT + per-row INT8 quantize sorted routed activations
                try self.int8_kernels.encodeFwhtQuantizeI8Pc(
                    enc,
                    BufferSlice.whole(&self.moe_act),
                    BufferSlice.whole(&self.moe_sorted_act_i8),
                    BufferSlice.whole(&self.moe_sorted_act_scales),
                    seq_len * cfg.num_experts_per_tok,
                    cfg.moe_intermediate_size,
                    HINT8_SEED,
                );
                enc.memoryBarrier();
            }

            // Wave 6: Direct-Device Indirect-grid Grouped W8A8 NAX routed down -> FP16 `moe_sorted_down`!
            if (use_moe_tile64) {
                try self.qwen4_kernels.encodeMoeGroupedDownW8A8NaxM64Indirect(
                    enc,
                    BufferSlice.whole(&self.moe_sorted_act_i8),
                    BufferSlice.whole(&self.moe_sorted_act_scales),
                    BufferSlice.whole(&self.moe_exp_offsets),
                    BufferSlice.whole(&self.moe_worklist),
                    mw.experts_down.weightsSlice(),
                    mw.experts_down.scalesSlice(),
                    BufferSlice.whole(&self.moe_sorted_down),
                    seq_len,
                    d,
                    cfg.moe_intermediate_size,
                    cfg.num_experts_per_tok,
                    cfg.num_experts,
                );
            } else {
                try self.qwen4_kernels.encodeMoeGroupedDownW8A8NaxIndirect(
                    enc,
                    BufferSlice.whole(&self.moe_sorted_act_i8),
                    BufferSlice.whole(&self.moe_sorted_act_scales),
                    BufferSlice.whole(&self.moe_exp_offsets),
                    BufferSlice.whole(&self.moe_worklist),
                    mw.experts_down.weightsSlice(),
                    mw.experts_down.scalesSlice(),
                    BufferSlice.whole(&self.moe_sorted_down),
                    seq_len,
                    d,
                    cfg.moe_intermediate_size,
                    cfg.num_experts_per_tok,
                    cfg.num_experts,
                );
            }
            enc.memoryBarrier();
        } else {
            // Non-NAX HINT8-PC grouped prefill fallback
            try self.int8_kernels.encodeRotateHint8B256(enc, BufferSlice.whole(&self.mixed_buf), BufferSlice.whole(&self.x_rot_buf), seq_len, d, HINT8_SEED);
            try self.qwen4_kernels.encodeMoeRouter(
                enc,
                BufferSlice.whole(&self.mixed_buf),
                BufferSlice.whole(&mw.router_gate),
                BufferSlice.whole(&mw.shared_expert_gate),
                BufferSlice.whole(&self.moe_router_logits),
                BufferSlice.whole(&self.moe_topk_idx),
                BufferSlice.whole(&self.moe_topk_w),
                BufferSlice.whole(&self.moe_sh_gate),
                seq_len,
                d,
                cfg.num_experts,
                cfg.num_experts_per_tok,
            );
            enc.memoryBarrier();

            try self.qwen4_kernels.encodeMoeBucketSort(
                enc,
                BufferSlice.whole(&self.moe_topk_idx),
                BufferSlice.whole(&self.moe_exp_offsets),
                BufferSlice.whole(&self.moe_sorted_slots),
                BufferSlice.whole(&self.moe_slot_to_sorted),
                BufferSlice.whole(&self.moe_worklist),
                seq_len,
                cfg.num_experts,
                cfg.num_experts_per_tok,
            );
            var sh_off: usize = 0;
            while (sh_off < seq_len) : (sh_off += 8) {
                const chunk: usize = @min(@as(usize, 8), seq_len - sh_off);
                try self.qwen4_kernels.encodeSharedSwiGluSmallMH8(
                    enc,
                    BufferSlice.at(&self.x_rot_buf, @intCast(sh_off * d * @sizeOf(f32))),
                    mw.shared_gate_up_bank.sliceWeightSlice(0),
                    mw.shared_gate_up_bank.sliceScaleSlice(0),
                    mw.shared_gate_up_bank.sliceWeightSlice(1),
                    mw.shared_gate_up_bank.sliceScaleSlice(1),
                    BufferSlice.at(&self.moe_sh_act, @intCast(sh_off * cfg.shared_expert_intermediate_size * @sizeOf(f32))),
                    chunk,
                    cfg.shared_expert_intermediate_size,
                    d,
                );
            }
            enc.memoryBarrier();

            try self.qwen4_kernels.encodeMoeGroupedGateUpSiluH8Fallback(
                enc,
                BufferSlice.whole(&self.x_rot_buf),
                BufferSlice.whole(&self.moe_exp_offsets),
                BufferSlice.whole(&self.moe_sorted_slots),
                mw.experts_gate.weightsSlice(),
                mw.experts_gate.scalesSlice(),
                mw.experts_up.weightsSlice(),
                mw.experts_up.scalesSlice(),
                BufferSlice.whole(&self.moe_act),
                seq_len,
                d,
                cfg.moe_intermediate_size,
                cfg.num_experts_per_tok,
                cfg.num_experts,
            );
            try self.int8_kernels.encodeRotateHint8B256(
                enc,
                BufferSlice.whole(&self.moe_sh_act),
                BufferSlice.whole(&self.moe_sh_act_rot),
                seq_len,
                cfg.shared_expert_intermediate_size,
                HINT8_SEED,
            );
            enc.memoryBarrier();

            try self.int8_kernels.encodeRotateHint8B256(
                enc,
                BufferSlice.whole(&self.moe_act),
                BufferSlice.whole(&self.moe_act_rot),
                seq_len * cfg.num_experts_per_tok,
                cfg.moe_intermediate_size,
                HINT8_SEED,
            );
            try self.int8_kernels.encodeGemvHint8PcPreRotated(
                enc,
                BufferSlice.whole(&self.moe_sh_act_rot),
                mw.shared_down.weightsSlice(),
                mw.shared_down.scalesSlice(),
                null,
                BufferSlice.whole(&self.moe_sh_down),
                seq_len,
                d,
                cfg.shared_expert_intermediate_size,
            );
            enc.memoryBarrier();

            try self.qwen4_kernels.encodeMoeGroupedDownH8Fallback(
                enc,
                BufferSlice.whole(&self.moe_act_rot),
                BufferSlice.whole(&self.moe_exp_offsets),
                mw.experts_down.weightsSlice(),
                mw.experts_down.scalesSlice(),
                BufferSlice.whole(&self.moe_sorted_down),
                seq_len,
                d,
                cfg.moe_intermediate_size,
                cfg.num_experts_per_tok,
                cfg.num_experts,
            );
            enc.memoryBarrier();
        }

        // Fused MoE Gather-Reduce (FP16 `moe_sorted_down`) + HC Inject (kills `sub_out` R+W + 41 barriers!)
        if (use_f16_hyper) {
            try self.qwen4_kernels.encodeMoeGatherReduceHcInjectF16Hyper(
                enc,
                BufferSlice.whole(&self.moe_sorted_down),
                BufferSlice.whole(&self.moe_slot_to_sorted),
                BufferSlice.whole(&self.moe_topk_w),
                BufferSlice.whole(&self.moe_sh_down),
                BufferSlice.whole(&self.moe_sh_gate),
                BufferSlice.whole(&self.hc_inject),
                BufferSlice.whole(&self.hyper_buf),
                seq_len,
                d,
                cfg.num_experts_per_tok,
                hc,
            );
        } else {
            try self.qwen4_kernels.encodeMoeGatherReduceHcInjectF16(
                enc,
                BufferSlice.whole(&self.moe_sorted_down),
                BufferSlice.whole(&self.moe_slot_to_sorted),
                BufferSlice.whole(&self.moe_topk_w),
                BufferSlice.whole(&self.moe_sh_down),
                BufferSlice.whole(&self.moe_sh_gate),
                BufferSlice.whole(&self.hc_inject),
                BufferSlice.whole(&self.hyper_buf),
                seq_len,
                d,
                cfg.num_experts_per_tok,
                hc,
            );
        }
        enc.memoryBarrier();
    }

    fn encodeHcQ4Forward(
        self: *const Qwen4MetalSession,
        enc: *ComputeEncoder,
        hc_w: *const MetalHcQ4Weights,
        seq_len: usize,
    ) MetalError!void {
        return self.encodeHcQ4ForwardAt(enc, hc_w, BufferSlice.whole(&self.hyper_buf), seq_len);
    }

    fn encodeHcQ4ForwardAt(
        self: *const Qwen4MetalSession,
        enc: *ComputeEncoder,
        hc_w: *const MetalHcQ4Weights,
        hyper_slice: BufferSlice,
        seq_len: usize,
    ) MetalError!void {
        const cfg = &self.weights.config;

        if (seq_len <= 8 and cfg.hc_lowrank == HINT8_BLOCK_SIZE and
            (cfg.hcDim() % 64) == 0 and (cfg.hc_lowrank % 64) == 0)
        {
            try self.qwen4_kernels.encodeGroupRmsNormRotateH8Bf16(
                enc,
                hyper_slice,
                BufferSlice.whole(&hc_w.hc_norm),
                BufferSlice.whole(&self.hc_normed),
                BufferSlice.whole(&self.x_rot_buf),
                seq_len,
                cfg.hc_count,
                cfg.hidden_size,
                cfg.rms_norm_eps,
            );
            enc.memoryBarrier();

            try self.qwen4_kernels.encodeHcDownActQ4G64(
                enc,
                BufferSlice.whole(&self.x_rot_buf),
                hc_w.down.weightsSlice(),
                hc_w.down.sbSlice(),
                BufferSlice.whole(&self.hc_low),
                BufferSlice.whole(&self.hc_inject),
                seq_len,
                hc_w.logical_down_rows,
                cfg.hcDim(),
                cfg.hc_lowrank,
                cfg.hc_count,
                hc_w.use_combine,
            );
            enc.memoryBarrier();

            try self.qwen4_kernels.encodeHcUpMixQ4G64(
                enc,
                BufferSlice.whole(&self.hc_low),
                hc_w.up.weightsSlice(),
                hc_w.up.sbSlice(),
                BufferSlice.whole(&self.hc_normed),
                BufferSlice.whole(&self.mixed_buf),
                seq_len,
                cfg.hidden_size,
                cfg.hc_lowrank,
                cfg.hc_count,
            );
            enc.memoryBarrier();
            return;
        }

        try self.qwen4_kernels.encodeGroupRmsNormBf16(
            enc,
            hyper_slice,
            BufferSlice.whole(&hc_w.hc_norm),
            BufferSlice.whole(&self.hc_normed),
            seq_len,
            cfg.hc_count,
            cfg.hidden_size,
            cfg.rms_norm_eps,
        );
        enc.memoryBarrier();

        try self.encodeQ4G64Linear(enc, &hc_w.down, BufferSlice.whole(&self.hc_normed), BufferSlice.whole(&self.hc_down), seq_len);
        enc.memoryBarrier();

        try self.qwen4_kernels.encodeHcDownAct(
            enc,
            BufferSlice.whole(&self.hc_down),
            BufferSlice.whole(&self.hc_low),
            BufferSlice.whole(&self.hc_inject),
            seq_len,
            cfg.hc_lowrank,
            cfg.hc_count,
            hc_w.use_combine,
            hc_w.down.rows_per_expert,
        );
        enc.memoryBarrier();

        try self.encodeQ4G64Linear(enc, &hc_w.up, BufferSlice.whole(&self.hc_low), BufferSlice.whole(&self.hc_up), seq_len);
        enc.memoryBarrier();

        try self.qwen4_kernels.encodeHcMixReduce(
            enc,
            BufferSlice.whole(&self.hc_normed),
            BufferSlice.whole(&self.hc_up),
            BufferSlice.whole(&self.mixed_buf),
            seq_len,
            cfg.hidden_size,
            cfg.hc_count,
        );
        enc.memoryBarrier();
    }

    fn encodeMoeSublayerQ4Mtp(
        self: *Qwen4MetalSession,
        enc: *ComputeEncoder,
        q4: *const MetalMtpQ4Body,
        seq_len: usize,
    ) MetalError!void {
        const cfg = &self.weights.config;
        const d = cfg.hidden_size;
        const hc = cfg.hc_count;
        const hc_dim = cfg.hcDim();

        try self.encodeHcQ4Forward(enc, &q4.mlp_hc, seq_len);

        // Full-chunk M5 NAX Q4-G64 prefill path (M > 8): reuses existing scratch buffers (0 extra VRAM!),
        // running ALL 4096 tokens in ONE pass instead of 32 x 128-token SIMT strips!
        if (seq_len > 8 and self.qwen4_kernels.hasQ4Nax() and
            ((d + 127) / 128) <= 1023 and ((cfg.moe_intermediate_size + 127) / 128) <= 1023)
        {
            const x_f16_cap: usize = @intCast(self.x_i8_buf.logical_bytes / (d * @sizeOf(f16)));
            const act_rot_buf: *const Buffer = if (self.moe_sorted_x_i8.logical_bytes >= self.moe_act_rot.logical_bytes)
                &self.moe_sorted_x_i8
            else
                &self.moe_act_rot;
            const act_rot_cap: usize = @intCast(act_rot_buf.logical_bytes / (cfg.num_experts_per_tok * cfg.moe_intermediate_size * @sizeOf(f16)));
            const sh_rot_buf: *const Buffer = if (self.sub_out.logical_bytes >= self.moe_sh_act_rot.logical_bytes)
                &self.sub_out
            else
                &self.moe_sh_act_rot;
            const sh_rot_cap: usize = @intCast(sh_rot_buf.logical_bytes / (cfg.shared_expert_intermediate_size * @sizeOf(f16)));
            const nax_strip_cap: usize = @max(@as(usize, 1), @min(x_f16_cap, @min(act_rot_cap, sh_rot_cap)));

            var tok_off: usize = 0;
            while (tok_off < seq_len) {
                const chunk = @min(nax_strip_cap, seq_len - tok_off);
                const chunk_pairs = chunk * cfg.num_experts_per_tok;
                const x_in = BufferSlice.at(&self.mixed_buf, @intCast(tok_off * d * @sizeOf(f32)));
                const hc_inj_in = BufferSlice.at(&self.hc_inject, @intCast(tok_off * hc * @sizeOf(f32)));
                const hyp_in = BufferSlice.at(&self.hyper_buf, @intCast(tok_off * hc_dim * @sizeOf(f32)));

                // Wave 1: FWHT-256 -> FP16 into x_i8_buf || Router Top-K
                try self.qwen4_kernels.encodeRotateHint8B256F16(enc, x_in, BufferSlice.whole(&self.x_i8_buf), chunk, d, HINT8_SEED);
                try self.qwen4_kernels.encodeMoeRouter(
                    enc,
                    x_in,
                    BufferSlice.whole(&q4.router_gate),
                    BufferSlice.whole(&q4.shared_expert_gate),
                    BufferSlice.whole(&self.moe_router_logits),
                    BufferSlice.whole(&self.moe_topk_idx),
                    BufferSlice.whole(&self.moe_topk_w),
                    BufferSlice.whole(&self.moe_sh_gate),
                    chunk,
                    d,
                    cfg.num_experts,
                    cfg.num_experts_per_tok,
                );
                enc.memoryBarrier();

                // Wave 2: Bucket Sort (NAX 128-col indirect grids) || Shared Gate+Up NAX
                try self.qwen4_kernels.encodeMoeBucketSortWithIndirectQ4Nax(
                    enc,
                    BufferSlice.whole(&self.moe_topk_idx),
                    BufferSlice.whole(&self.moe_exp_offsets),
                    BufferSlice.whole(&self.moe_sorted_slots),
                    BufferSlice.whole(&self.moe_slot_to_sorted),
                    BufferSlice.whole(&self.moe_worklist),
                    chunk,
                    d,
                    cfg.moe_intermediate_size,
                    cfg.num_experts,
                    cfg.num_experts_per_tok,
                );
                try self.qwen4_kernels.encodeMatmulQ4G64Stacked4NaxF16InF32(
                    enc,
                    BufferSlice.whole(&self.x_i8_buf),
                    q4.shared_gate_up_bank.weightsSlice(),
                    q4.shared_gate_up_bank.sbSlice(),
                    BufferSlice.whole(&self.moe_sh_act),
                    BufferSlice.whole(&self.moe_sh_up_tmp),
                    null,
                    null,
                    chunk,
                    q4.shared_gate_up_bank.cols,
                    q4.shared_gate_up_bank.num_slices,
                    q4.shared_gate_up_bank.slice_rows,
                    q4.shared_gate_up_bank.sb_elem_offsets,
                );
                enc.memoryBarrier();

                // Wave 3: Routed Gate+Up+SiLU NAX (gathers x_i8_buf inline!) || Shared SiLU*Up + FWHT-256 -> FP16
                try self.qwen4_kernels.encodeMoeGroupedGateUpSiluQ4G64NaxIndirect(
                    enc,
                    BufferSlice.whole(&self.x_i8_buf),
                    BufferSlice.whole(&self.moe_exp_offsets),
                    BufferSlice.whole(&self.moe_sorted_slots),
                    BufferSlice.whole(&self.moe_worklist),
                    q4.experts_gate.weightsSlice(),
                    q4.experts_gate.sbSlice(),
                    q4.experts_up.weightsSlice(),
                    q4.experts_up.sbSlice(),
                    BufferSlice.whole(&self.moe_act),
                    chunk,
                    d,
                    cfg.moe_intermediate_size,
                    cfg.num_experts_per_tok,
                    cfg.num_experts,
                );
                try self.qwen4_kernels.encodeSiluMulRotateF16(
                    enc,
                    BufferSlice.whole(&self.moe_sh_act),
                    BufferSlice.whole(&self.moe_sh_up_tmp),
                    BufferSlice.whole(sh_rot_buf),
                    chunk,
                    cfg.shared_expert_intermediate_size,
                    HINT8_SEED,
                );
                enc.memoryBarrier();

                // Wave 4: Routed Act FWHT-256 -> FP16 || Shared Down NAX
                try self.qwen4_kernels.encodeRotateHint8B256F16(
                    enc,
                    BufferSlice.whole(&self.moe_act),
                    BufferSlice.whole(act_rot_buf),
                    chunk_pairs,
                    cfg.moe_intermediate_size,
                    HINT8_SEED,
                );
                try self.qwen4_kernels.encodeMatmulQ4G64NaxF16InF32(
                    enc,
                    BufferSlice.whole(sh_rot_buf),
                    q4.shared_down.weightsSlice(),
                    q4.shared_down.sbSlice(),
                    BufferSlice.whole(&self.moe_sh_down),
                    chunk,
                    d,
                    cfg.shared_expert_intermediate_size,
                );
                enc.memoryBarrier();

                // Wave 5: Routed Down NAX -> FP16 sorted_down
                try self.qwen4_kernels.encodeMoeGroupedDownQ4G64NaxF16Indirect(
                    enc,
                    BufferSlice.whole(act_rot_buf),
                    BufferSlice.whole(&self.moe_exp_offsets),
                    BufferSlice.whole(&self.moe_worklist),
                    q4.experts_down.weightsSlice(),
                    q4.experts_down.sbSlice(),
                    BufferSlice.whole(&self.moe_sorted_down),
                    chunk,
                    d,
                    cfg.moe_intermediate_size,
                    cfg.num_experts_per_tok,
                    cfg.num_experts,
                );
                enc.memoryBarrier();

                // Wave 6: Gather + Reduce + HC Inject
                try self.qwen4_kernels.encodeMoeGatherReduceHcInjectF16(
                    enc,
                    BufferSlice.whole(&self.moe_sorted_down),
                    BufferSlice.whole(&self.moe_slot_to_sorted),
                    BufferSlice.whole(&self.moe_topk_w),
                    BufferSlice.whole(&self.moe_sh_down),
                    BufferSlice.whole(&self.moe_sh_gate),
                    hc_inj_in,
                    hyp_in,
                    chunk,
                    d,
                    cfg.num_experts_per_tok,
                    hc,
                );
                enc.memoryBarrier();

                tok_off += chunk;
            }
            return;
        }

        const x_rot_cap: usize = @intCast(self.x_rot_buf.logical_bytes / (d * @sizeOf(f32)));
        const moe_act_f16_cap: usize = @intCast(self.moe_act_rot.logical_bytes / (cfg.num_experts_per_tok * cfg.moe_intermediate_size * @sizeOf(f16)));
        const sh_rot_cap: usize = @intCast(self.moe_sh_act_rot.logical_bytes / (cfg.shared_expert_intermediate_size * @sizeOf(f32)));
        const can_sparse_indirect = ((d + 7) / 8) <= 1023 and ((cfg.moe_intermediate_size + 7) / 8) <= 1023;
        var strip_cap: usize = @max(@as(usize, 1), @min(x_rot_cap, @min(moe_act_f16_cap, sh_rot_cap)));
        if (!can_sparse_indirect) {
            strip_cap = @max(@as(usize, 1), @min(strip_cap, @min(@as(usize, 8), 64 / cfg.num_experts_per_tok)));
        }

        var tok_off: usize = 0;
        while (tok_off < seq_len) {
            const chunk = @min(strip_cap, seq_len - tok_off);
            const x_in = BufferSlice.at(&self.mixed_buf, @intCast(tok_off * d * @sizeOf(f32)));
            const hc_inj_in = BufferSlice.at(&self.hc_inject, @intCast(tok_off * hc * @sizeOf(f32)));
            const hyp_in = BufferSlice.at(&self.hyper_buf, @intCast(tok_off * hc_dim * @sizeOf(f32)));

            if (chunk == 1) {
                try self.int8_kernels.encodeRotateHint8B256(enc, x_in, BufferSlice.whole(&self.x_rot_buf), 1, d, HINT8_SEED);
                try self.qwen4_kernels.encodeMoeRouterProjOnly(
                    enc,
                    x_in,
                    BufferSlice.whole(&q4.router_gate),
                    BufferSlice.whole(&q4.shared_expert_gate),
                    BufferSlice.whole(&self.moe_router_logits),
                    BufferSlice.whole(&self.moe_sh_gate),
                    1,
                    d,
                    cfg.num_experts,
                    cfg.num_experts_per_tok,
                );
                enc.memoryBarrier();

                if (cfg.num_experts <= 256 and cfg.num_experts_per_tok <= 32) {
                    try self.qwen4_kernels.encodeMoeTopkGateUpSiluQ4G64(
                        enc,
                        BufferSlice.whole(&self.x_rot_buf),
                        BufferSlice.whole(&self.moe_router_logits),
                        BufferSlice.whole(&self.moe_topk_idx),
                        BufferSlice.whole(&self.moe_topk_w),
                        q4.experts_gate.weightsSlice(),
                        q4.experts_gate.sbSlice(),
                        q4.experts_up.weightsSlice(),
                        q4.experts_up.sbSlice(),
                        BufferSlice.whole(&self.moe_act),
                        d,
                        cfg.moe_intermediate_size,
                        cfg.num_experts_per_tok,
                        cfg.num_experts,
                    );
                    try self.qwen4_kernels.encodeSharedSwiGluSmallMQ4G64(
                        enc,
                        BufferSlice.whole(&self.x_rot_buf),
                        q4.shared_gate_up_bank.sliceWeightSlice(0),
                        q4.shared_gate_up_bank.sliceSbSlice(0),
                        q4.shared_gate_up_bank.sliceWeightSlice(1),
                        q4.shared_gate_up_bank.sliceSbSlice(1),
                        BufferSlice.whole(&self.moe_sh_act),
                        1,
                        cfg.shared_expert_intermediate_size,
                        d,
                    );
                    enc.memoryBarrier();

                    try self.int8_kernels.encodeRotateHint8B256(
                        enc,
                        BufferSlice.whole(&self.moe_act),
                        BufferSlice.whole(&self.moe_act_rot),
                        cfg.num_experts_per_tok,
                        cfg.moe_intermediate_size,
                        HINT8_SEED,
                    );
                    try self.int8_kernels.encodeRotateHint8B256(
                        enc,
                        BufferSlice.whole(&self.moe_sh_act),
                        BufferSlice.whole(&self.moe_sh_act_rot),
                        1,
                        cfg.shared_expert_intermediate_size,
                        HINT8_SEED,
                    );
                    enc.memoryBarrier();
                } else {
                    try self.qwen4_kernels.encodeMoeRouterTopkOnly(
                        enc,
                        BufferSlice.whole(&self.moe_router_logits),
                        BufferSlice.whole(&self.moe_topk_idx),
                        BufferSlice.whole(&self.moe_topk_w),
                        1,
                        d,
                        cfg.num_experts,
                        cfg.num_experts_per_tok,
                    );
                    try self.qwen4_kernels.encodeSharedSwiGluSmallMQ4G64(
                        enc,
                        BufferSlice.whole(&self.x_rot_buf),
                        q4.shared_gate_up_bank.sliceWeightSlice(0),
                        q4.shared_gate_up_bank.sliceSbSlice(0),
                        q4.shared_gate_up_bank.sliceWeightSlice(1),
                        q4.shared_gate_up_bank.sliceSbSlice(1),
                        BufferSlice.whole(&self.moe_sh_act),
                        1,
                        cfg.shared_expert_intermediate_size,
                        d,
                    );
                    enc.memoryBarrier();

                    try self.qwen4_kernels.encodeMoeGateUpSiluQ4G64(
                        enc,
                        BufferSlice.whole(&self.x_rot_buf),
                        BufferSlice.whole(&self.moe_topk_idx),
                        q4.experts_gate.weightsSlice(),
                        q4.experts_gate.sbSlice(),
                        q4.experts_up.weightsSlice(),
                        q4.experts_up.sbSlice(),
                        BufferSlice.whole(&self.moe_act),
                        d,
                        cfg.moe_intermediate_size,
                        cfg.num_experts_per_tok,
                        cfg.num_experts,
                    );
                    try self.int8_kernels.encodeRotateHint8B256(
                        enc,
                        BufferSlice.whole(&self.moe_sh_act),
                        BufferSlice.whole(&self.moe_sh_act_rot),
                        1,
                        cfg.shared_expert_intermediate_size,
                        HINT8_SEED,
                    );
                    enc.memoryBarrier();

                    try self.int8_kernels.encodeRotateHint8B256(
                        enc,
                        BufferSlice.whole(&self.moe_act),
                        BufferSlice.whole(&self.moe_act_rot),
                        cfg.num_experts_per_tok,
                        cfg.moe_intermediate_size,
                        HINT8_SEED,
                    );
                    enc.memoryBarrier();
                }

                try self.qwen4_kernels.encodeMoeDownInjectQ4G64(
                    enc,
                    BufferSlice.whole(&self.moe_act_rot),
                    BufferSlice.whole(&self.moe_topk_idx),
                    BufferSlice.whole(&self.moe_topk_w),
                    q4.experts_down.weightsSlice(),
                    q4.experts_down.sbSlice(),
                    BufferSlice.whole(&self.moe_sh_act_rot),
                    BufferSlice.whole(&self.moe_sh_gate),
                    q4.shared_down.weightsSlice(),
                    q4.shared_down.sbSlice(),
                    hc_inj_in,
                    hyp_in,
                    d,
                    cfg.moe_intermediate_size,
                    cfg.shared_expert_intermediate_size,
                    cfg.num_experts_per_tok,
                    cfg.num_experts,
                    hc,
                );
                enc.memoryBarrier();
            } else if (chunk <= 8 and chunk * cfg.num_experts_per_tok <= 64) {
                try self.int8_kernels.encodeRotateHint8B256(enc, x_in, BufferSlice.whole(&self.x_rot_buf), chunk, d, HINT8_SEED);
                try self.qwen4_kernels.encodeMoeRouterProjOnly(
                    enc,
                    x_in,
                    BufferSlice.whole(&q4.router_gate),
                    BufferSlice.whole(&q4.shared_expert_gate),
                    BufferSlice.whole(&self.moe_router_logits),
                    BufferSlice.whole(&self.moe_sh_gate),
                    chunk,
                    d,
                    cfg.num_experts,
                    cfg.num_experts_per_tok,
                );
                enc.memoryBarrier();

                try self.qwen4_kernels.encodeMoeRouterTopkDedupSmallMOnly(
                    enc,
                    BufferSlice.whole(&self.moe_router_logits),
                    BufferSlice.whole(&self.moe_topk_idx),
                    BufferSlice.whole(&self.moe_topk_w),
                    BufferSlice.whole(&self.moe_exp_offsets),
                    BufferSlice.whole(&self.moe_sorted_slots),
                    chunk,
                    cfg.moe_intermediate_size,
                    cfg.num_experts,
                    cfg.num_experts_per_tok,
                );
                try self.qwen4_kernels.encodeSharedSwiGluSmallMQ4G64(
                    enc,
                    BufferSlice.whole(&self.x_rot_buf),
                    q4.shared_gate_up_bank.sliceWeightSlice(0),
                    q4.shared_gate_up_bank.sliceSbSlice(0),
                    q4.shared_gate_up_bank.sliceWeightSlice(1),
                    q4.shared_gate_up_bank.sliceSbSlice(1),
                    BufferSlice.whole(&self.moe_sh_act),
                    chunk,
                    cfg.shared_expert_intermediate_size,
                    d,
                );
                enc.memoryBarrier();

                try self.qwen4_kernels.encodeMoeGateUpSiluDedupQ4G64(
                    enc,
                    BufferSlice.whole(&self.x_rot_buf),
                    BufferSlice.whole(&self.moe_exp_offsets),
                    BufferSlice.whole(&self.moe_sorted_slots),
                    q4.experts_gate.weightsSlice(),
                    q4.experts_gate.sbSlice(),
                    q4.experts_up.weightsSlice(),
                    q4.experts_up.sbSlice(),
                    BufferSlice.whole(&self.moe_act),
                    chunk,
                    d,
                    cfg.moe_intermediate_size,
                    cfg.num_experts_per_tok,
                    cfg.num_experts,
                );
                try self.qwen4_kernels.encodeRotateHint8B256F16(
                    enc,
                    BufferSlice.whole(&self.moe_sh_act),
                    BufferSlice.whole(&self.moe_sh_act_rot),
                    chunk,
                    cfg.shared_expert_intermediate_size,
                    HINT8_SEED,
                );
                enc.memoryBarrier();

                try self.qwen4_kernels.encodeRotateHint8B256F16(
                    enc,
                    BufferSlice.whole(&self.moe_act),
                    BufferSlice.whole(&self.moe_act_rot),
                    chunk * cfg.num_experts_per_tok,
                    cfg.moe_intermediate_size,
                    HINT8_SEED,
                );
                enc.memoryBarrier();

                try self.qwen4_kernels.encodeMoeDownInjectDedupQ4G64F16(
                    enc,
                    BufferSlice.whole(&self.moe_act_rot),
                    BufferSlice.whole(&self.moe_exp_offsets),
                    BufferSlice.whole(&self.moe_sorted_slots),
                    BufferSlice.whole(&self.moe_topk_w),
                    q4.experts_down.weightsSlice(),
                    q4.experts_down.sbSlice(),
                    BufferSlice.whole(&self.moe_sh_act_rot),
                    BufferSlice.whole(&self.moe_sh_gate),
                    q4.shared_down.weightsSlice(),
                    q4.shared_down.sbSlice(),
                    hc_inj_in,
                    hyp_in,
                    chunk,
                    d,
                    cfg.moe_intermediate_size,
                    cfg.shared_expert_intermediate_size,
                    cfg.num_experts_per_tok,
                    cfg.num_experts,
                    hc,
                );
                enc.memoryBarrier();
            } else {
                const chunk_pairs = chunk * cfg.num_experts_per_tok;
                try self.int8_kernels.encodeRotateHint8B256(enc, x_in, BufferSlice.whole(&self.x_rot_buf), chunk, d, HINT8_SEED);
                try self.qwen4_kernels.encodeMoeRouter(
                    enc,
                    x_in,
                    BufferSlice.whole(&q4.router_gate),
                    BufferSlice.whole(&q4.shared_expert_gate),
                    BufferSlice.whole(&self.moe_router_logits),
                    BufferSlice.whole(&self.moe_topk_idx),
                    BufferSlice.whole(&self.moe_topk_w),
                    BufferSlice.whole(&self.moe_sh_gate),
                    chunk,
                    d,
                    cfg.num_experts,
                    cfg.num_experts_per_tok,
                );
                enc.memoryBarrier();

                try self.qwen4_kernels.encodeMoeBucketSortWithIndirectSparse(
                    enc,
                    BufferSlice.whole(&self.moe_topk_idx),
                    BufferSlice.whole(&self.moe_exp_offsets),
                    BufferSlice.whole(&self.moe_sorted_slots),
                    BufferSlice.whole(&self.moe_slot_to_sorted),
                    BufferSlice.whole(&self.moe_worklist),
                    chunk,
                    d,
                    cfg.moe_intermediate_size,
                    cfg.num_experts,
                    cfg.num_experts_per_tok,
                );
                try self.qwen4_kernels.encodeSharedSwiGluSmallMQ4G64(
                    enc,
                    BufferSlice.whole(&self.x_rot_buf),
                    q4.shared_gate_up_bank.sliceWeightSlice(0),
                    q4.shared_gate_up_bank.sliceSbSlice(0),
                    q4.shared_gate_up_bank.sliceWeightSlice(1),
                    q4.shared_gate_up_bank.sliceSbSlice(1),
                    BufferSlice.whole(&self.moe_sh_act),
                    chunk,
                    cfg.shared_expert_intermediate_size,
                    d,
                );
                enc.memoryBarrier();

                try self.qwen4_kernels.encodeMoeSparseGateUpSiluQ4G64Indirect(
                    enc,
                    BufferSlice.whole(&self.x_rot_buf),
                    BufferSlice.whole(&self.moe_exp_offsets),
                    BufferSlice.whole(&self.moe_sorted_slots),
                    BufferSlice.whole(&self.moe_worklist),
                    q4.experts_gate.weightsSlice(),
                    q4.experts_gate.sbSlice(),
                    q4.experts_up.weightsSlice(),
                    q4.experts_up.sbSlice(),
                    BufferSlice.whole(&self.moe_act),
                    chunk,
                    d,
                    cfg.moe_intermediate_size,
                    cfg.num_experts_per_tok,
                    cfg.num_experts,
                );
                try self.int8_kernels.encodeRotateHint8B256(
                    enc,
                    BufferSlice.whole(&self.moe_sh_act),
                    BufferSlice.whole(&self.moe_sh_act_rot),
                    chunk,
                    cfg.shared_expert_intermediate_size,
                    HINT8_SEED,
                );
                enc.memoryBarrier();

                try self.qwen4_kernels.encodeRotateHint8B256F16(
                    enc,
                    BufferSlice.whole(&self.moe_act),
                    BufferSlice.whole(&self.moe_act_rot),
                    chunk_pairs,
                    cfg.moe_intermediate_size,
                    HINT8_SEED,
                );
                try self.qwen4_kernels.encodeGemvQ4G64F32(
                    enc,
                    BufferSlice.whole(&self.moe_sh_act_rot),
                    q4.shared_down.weightsSlice(),
                    q4.shared_down.sbSlice(),
                    BufferSlice.whole(&self.moe_sh_down),
                    chunk,
                    d,
                    cfg.shared_expert_intermediate_size,
                );
                enc.memoryBarrier();

                try self.qwen4_kernels.encodeMoeSparseDownQ4G64F16Indirect(
                    enc,
                    BufferSlice.whole(&self.moe_act_rot),
                    BufferSlice.whole(&self.moe_exp_offsets),
                    BufferSlice.whole(&self.moe_worklist),
                    q4.experts_down.weightsSlice(),
                    q4.experts_down.sbSlice(),
                    BufferSlice.whole(&self.moe_sorted_down),
                    chunk,
                    d,
                    cfg.moe_intermediate_size,
                    cfg.num_experts_per_tok,
                    cfg.num_experts,
                );
                enc.memoryBarrier();

                try self.qwen4_kernels.encodeMoeGatherReduceHcInjectF16(
                    enc,
                    BufferSlice.whole(&self.moe_sorted_down),
                    BufferSlice.whole(&self.moe_slot_to_sorted),
                    BufferSlice.whole(&self.moe_topk_w),
                    BufferSlice.whole(&self.moe_sh_down),
                    BufferSlice.whole(&self.moe_sh_gate),
                    hc_inj_in,
                    hyp_in,
                    chunk,
                    d,
                    cfg.num_experts_per_tok,
                    hc,
                );
                enc.memoryBarrier();
            }

            tok_off += chunk;
        }
    }
};
