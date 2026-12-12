const std = @import("std");
const core = @import("../core/mod.zig");
const metal = @import("../metal/mod.zig");
const qwen38 = @import("../qwen38/mod.zig");
const config_mod = @import("config.zig");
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
const MetalHcWeights = metal_weights.MetalHcWeights;
const MetalHint8Weight = metal_weights.MetalHint8Weight;
const StackedHint8Bank = metal_weights.StackedHint8Bank;
const Qwen38KernelLib = qwen38.Qwen38KernelLib;
const Qwen38FastKernelLib = qwen38.Qwen38FastKernelLib;

pub const DEFAULT_PREFILL_CHUNK: usize = 2048;
pub const INITIAL_QSA_KV_CAP: usize = 32768;
pub const MAX_PREFIX_CHECKPOINTS: usize = 4;
pub const MAX_TAP_LAYERS: usize = qwen38.dflash2.MAX_DFLASH2_TAPS;
const QSA_DECODE_SPLITS: usize = 8;
const HINT8_SEED: u32 = config_mod.HINT8_SEED;
const HINT8_BLOCK_SIZE: usize = config_mod.HINT8_BLOCK_SIZE;

const VerifyMode = enum {
    none,
    ping_pong_m2,
    ping_pong_multi,
};

pub const Qwen4SessionConfig = struct {
    max_seq: usize = 32768,
    initial_kv_cap: ?usize = null,
    max_prefill_chunk: usize = DEFAULT_PREFILL_CHUNK,
    max_verify_tokens: usize = 8,
    kv_precision: KvPrecision = .i8,
    use_wy64_prefill: bool = true,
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
    idx_raw_k: Buffer, // [padded_seq, idx_hd] f16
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

        var rk = try device.allocPrivate(padded_seq * cfg.indexer_head_dim * @sizeOf(f16));
        errdefer rk.deinit();
        const bk = try device.allocPrivate(max_blocks * cfg.indexer_head_dim * @sizeOf(f16));

        return .{
            .kv_precision = kv_precision,
            .padded_seq = padded_seq,
            .max_blocks = max_blocks,
            .k_cache = kc,
            .v_cache = vc,
            .k_scales = ks,
            .v_scales = vs,
            .idx_raw_k = rk,
            .idx_block_k = bk,
        };
    }

    fn deinit(self: *QsaLayerState) void {
        self.idx_block_k.deinit();
        self.idx_raw_k.deinit();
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

const VerifySnapshot = struct {
    allocator: std.mem.Allocator,
    num_gdn: usize,
    layer_to_gdn: []?usize,
    capture_qkv_in: []Buffer, // [max_verify, conv_dim] f32
    capture_sk: []Buffer, // [max_verify, n_k, dk] f32
    capture_delta: []Buffer, // [max_verify, n_v, dv] f32
    capture_decay: []Buffer, // [max_verify, n_v] f32
    capture_ple_conv_in: ?Buffer = null,
    saved_ple_prev: [config_mod.MAX_NGRAM_SIZE]u32 = @splat(0),
    verify_tokens: [16]u32 = @splat(0),
    saved_pos: usize = 0,
    last_verify_m: usize = 0,
    valid: bool = false,
    ping_pong_m2: bool = false,
    ping_pong_multi: bool = false,

    fn init(allocator: std.mem.Allocator, device: *Device, cfg: *const Qwen4Config, max_verify: usize) !VerifySnapshot {
        const map = try allocator.alloc(?usize, cfg.num_hidden_layers);
        errdefer allocator.free(map);
        var num_gdn: usize = 0;
        for (cfg.layer_types, 0..) |lt, li| {
            if (lt == .linear_attention) {
                map[li] = num_gdn;
                num_gdn += 1;
            } else {
                map[li] = null;
            }
        }

        const cap_qkv_in = try allocator.alloc(Buffer, num_gdn);
        errdefer allocator.free(cap_qkv_in);
        const cap_sk = try allocator.alloc(Buffer, num_gdn);
        errdefer allocator.free(cap_sk);
        const cap_delta = try allocator.alloc(Buffer, num_gdn);
        errdefer allocator.free(cap_delta);
        const cap_decay = try allocator.alloc(Buffer, num_gdn);
        errdefer allocator.free(cap_decay);

        var built: usize = 0;
        errdefer {
            for (0..built) |i| {
                cap_decay[i].deinit();
                cap_delta[i].deinit();
                cap_sk[i].deinit();
                cap_qkv_in[i].deinit();
            }
        }

        const qkv_bytes = max_verify * cfg.gdnConvDim() * @sizeOf(f32);
        const sk_bytes = max_verify * cfg.gdnKeyDim() * @sizeOf(f32);
        const delta_bytes = max_verify * cfg.gdnValueDim() * @sizeOf(f32);
        const decay_bytes = max_verify * cfg.linear_num_value_heads * @sizeOf(f32);

        for (0..num_gdn) |i| {
            cap_qkv_in[i] = try device.allocPrivate(qkv_bytes);
            errdefer cap_qkv_in[i].deinit();
            cap_sk[i] = try device.allocPrivate(sk_bytes);
            errdefer cap_sk[i].deinit();
            cap_delta[i] = try device.allocPrivate(delta_bytes);
            errdefer cap_delta[i].deinit();
            cap_decay[i] = try device.allocPrivate(decay_bytes);
            built += 1;
        }

        var cap_ple_in: ?Buffer = null;
        if (cfg.has_ple) {
            cap_ple_in = try device.allocPrivate(max_verify * cfg.hcDim() * @sizeOf(f32));
        }

        return .{
            .allocator = allocator,
            .num_gdn = num_gdn,
            .layer_to_gdn = map,
            .capture_qkv_in = cap_qkv_in,
            .capture_sk = cap_sk,
            .capture_delta = cap_delta,
            .capture_decay = cap_decay,
            .capture_ple_conv_in = cap_ple_in,
        };
    }

    fn deinit(self: *VerifySnapshot) void {
        if (self.capture_ple_conv_in) |*b| b.deinit();
        for (0..self.num_gdn) |i| {
            self.capture_decay[i].deinit();
            self.capture_delta[i].deinit();
            self.capture_sk[i].deinit();
            self.capture_qkv_in[i].deinit();
        }
        self.allocator.free(self.capture_decay);
        self.allocator.free(self.capture_delta);
        self.allocator.free(self.capture_sk);
        self.allocator.free(self.capture_qkv_in);
        self.allocator.free(self.layer_to_gdn);
    }
};

const PrefixCheckpoint = struct {
    saved_conv: []Buffer,
    saved_ssm: []Buffer,
    saved_last_hyper: Buffer,
    saved_ple_conv: ?Buffer = null,
    saved_ple_prev: [config_mod.MAX_NGRAM_SIZE]u32 = @splat(0),
    saved_pos: usize = 0,
    saved_mtp_pos: usize = 0,
    saved_mrope_pos_offset: i64 = 0,
    valid: bool = false,

    fn init(allocator: std.mem.Allocator, device: *Device, cfg: *const Qwen4Config, num_gdn: usize) !PrefixCheckpoint {
        const sc = try allocator.alloc(Buffer, num_gdn);
        errdefer allocator.free(sc);
        const ss = try allocator.alloc(Buffer, num_gdn);
        errdefer allocator.free(ss);
        var built: usize = 0;
        errdefer {
            for (0..built) |i| {
                ss[i].deinit();
                sc[i].deinit();
            }
        }
        const conv_bytes = cfg.linear_conv_kernel_dim * cfg.gdnConvDim() * @sizeOf(f32);
        const ssm_bytes = cfg.linear_num_value_heads * cfg.linear_key_head_dim * cfg.linear_value_head_dim * @sizeOf(f32);
        for (0..num_gdn) |i| {
            sc[i] = try device.allocPrivate(conv_bytes);
            errdefer sc[i].deinit();
            ss[i] = try device.allocPrivate(ssm_bytes);
            built += 1;
        }
        var slh = try device.allocPrivate(cfg.hcDim() * @sizeOf(f32));
        errdefer slh.deinit();
        var sp: ?Buffer = null;
        if (cfg.has_ple) {
            sp = try device.allocPrivate(cfg.pleConvStateLen() * cfg.hcDim() * @sizeOf(f32));
        }
        return .{ .saved_conv = sc, .saved_ssm = ss, .saved_last_hyper = slh, .saved_ple_conv = sp };
    }

    fn deinit(self: *PrefixCheckpoint, allocator: std.mem.Allocator) void {
        if (self.saved_ple_conv) |*b| b.deinit();
        self.saved_last_hyper.deinit();
        for (self.saved_ssm) |*b| b.deinit();
        for (self.saved_conv) |*b| b.deinit();
        allocator.free(self.saved_ssm);
        allocator.free(self.saved_conv);
    }
};

const PendingCommitReplay = struct {
    accepted_count: usize,
};

pub const MAX_GPU_PENALTY_BASE: usize = 8192;
pub const MAX_GPU_PENALTY_DRAFT: usize = 64;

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
};

const VerifyTopKBuffers = struct {
    part_ids: Buffer,
    part_vals: Buffer,
    part_flags: Buffer,
    out_ids: Buffer,
    out_vals: Buffer,
    out_flags: Buffer,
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
        var out_ids = try device.allocShared(m_cap * max_k * @sizeOf(u32));
        errdefer out_ids.deinit();
        var out_vals = try device.allocShared(m_cap * max_k * @sizeOf(f32));
        errdefer out_vals.deinit();
        var out_flags = try device.allocShared(m_cap * @sizeOf(u32));
        errdefer out_flags.deinit();
        var pen_base = try device.allocShared(MAX_GPU_PENALTY_BASE * @sizeOf(metal_kernels.PenEntry));
        errdefer pen_base.deinit();
        const pen_draft = try device.allocShared(MAX_GPU_PENALTY_DRAFT * @sizeOf(metal_kernels.DraftPenEntry));
        return .{
            .part_ids = part_ids,
            .part_vals = part_vals,
            .part_flags = part_flags,
            .out_ids = out_ids,
            .out_vals = out_vals,
            .out_flags = out_flags,
            .pen_base = pen_base,
            .pen_draft = pen_draft,
        };
    }

    fn deinit(self: *VerifyTopKBuffers) void {
        self.pen_draft.deinit();
        self.pen_base.deinit();
        self.out_flags.deinit();
        self.out_vals.deinit();
        self.out_ids.deinit();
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
    weights: *const Qwen4MetalWeights,
    scfg: Qwen4SessionConfig,

    pos: usize = 0,
    mtp_pos: usize = 0,
    kv_cap: usize = 0,
    mrope_pos_offset: i64 = 0,
    ple_prev: [config_mod.MAX_NGRAM_SIZE]u32 = @splat(0),

    layer_states: []LayerState,
    ple_conv_state: ?[2]Buffer = null, // double-buffered [state_len, hc_dim] f32 for zero-blit M=2 ping-pong
    ple_active: u1 = 0,
    mtp_qsa_state: ?QsaLayerState = null,
    last_pre_mixer_hyper: Buffer, // [hc_dim] f32 (saved before final hc_mixer for MTP)
    verify_pre_mixer_hyper: ?Buffer = null, // [max_verify, hc_dim] f32
    last_hyper_override_row0: bool = false, // true after O(1) ping-pong restoreStateTo(1)

    // Scratch buffers sized for `max_batch = @max(max_prefill_chunk, max_verify_tokens)`
    max_batch: usize,
    tok_buf: Buffer, // [max_batch] u32 shared
    hyper_buf: Buffer, // [max_batch, hc_dim] f32
    hc_normed: Buffer, // [max_batch, hc_dim] f32
    hc_down: Buffer, // [max_batch, hc_lowrank + hc_count] f32
    hc_low: Buffer, // [max_batch, hc_lowrank] f32
    hc_inject: Buffer, // [max_batch, hc_count] f32
    hc_up: Buffer, // [max_batch, hc_dim] f32
    mixed_buf: Buffer, // [max_batch, D] f32
    sub_out: Buffer, // [max_batch, D] f32

    // Shared HINT8-B256 activation rotation / W8A8 NAX quantization scratch
    x_rot_buf: Buffer, // [rot_rows, max_k_lin] f32
    x_i8_buf: Buffer, // [padded_rows, max_k_lin] i8
    x_scales_buf: Buffer, // [max_k_lin / 256, max_rows] f32

    // Lazy multimodal upload buffers (only allocated if `prefillMultimodal` is invoked)
    mm_pos_thw_buf: ?Buffer = null, // [3 * expanded_len] u32 shared
    mm_img_slots_buf: ?Buffer = null, // [expanded_len] i32 shared
    mm_img_embeds_buf: ?Buffer = null, // [total_img_tokens, D] f32 shared

    // PLE scratch (double-buffered `ple_emb_buf` for async CPU/GPU prefill overlap!)
    ple_emb_buf: ?[2]Buffer = null, // 2 x [max_batch, ple_embed_dim] f32 shared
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
    idx_scores_buf: Buffer, // [max_batch, max_blocks] f32
    idx_sel_buf: Buffer, // [max_batch, block_topk + 1] u32
    idx_num_sel_buf: Buffer, // [max_batch] u32
    qsa_union_blks: Buffer, // [ceil(max_batch / bq), bq * max_sel] u32 packed (qmask << 28) | blk
    qsa_union_counts: Buffer, // [ceil(max_batch / bq)] u32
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
    moe_sh_act_scales: Buffer, // [shared_ff / 256, max_batch] f32
    moe_exp_offsets: Buffer, // [max(num_experts + 2, 1 + 8 * top_k)] u32
    moe_worklist: Buffer, // [(max_batch * top_k)/32 + num_experts + 1] uint2
    moe_sorted_slots: Buffer, // max(max_batch * top_k * u32, 8 * top_k * u64) for sorted slots / dedup masks
    moe_slot_to_sorted: Buffer, // [max_batch * top_k] u32
    moe_sorted_x_i8: Buffer, // [max_batch * top_k + 32, D] i8
    moe_sorted_x_scales: Buffer, // [D / 256, max_batch * top_k + 32] f32
    moe_sorted_act_i8: Buffer, // [max_batch * top_k + 32, moe_ff] i8
    moe_sorted_act_scales: Buffer, // [moe_ff / 256, max_batch * top_k + 32] f32
    moe_sorted_down: Buffer, // [max_batch * top_k, D] f16!
    moe_sh_down: Buffer, // [max_batch, D] f32

    // Output logits & GPU argmax / top-K readback
    logits_buf: Buffer, // [1, V] f32 shared
    verify_logits_buf: ?Buffer = null, // [max_verify, V] f32 shared
    argmax_buf: Buffer, // [16] u32 shared (up to 8 verify rows or 4 MTP bridge slots)
    argmax_prob_buf: Buffer, // [16] f32 shared (fused GPU argmax max-softmax probability!)
    verify_topk_bufs: ?VerifyTopKBuffers = null,

    // Speculative & prefix state
    verify_snap: ?VerifySnapshot = null,
    pending_commit_replay: ?PendingCommitReplay = null,
    prefix_ckpts: [MAX_PREFIX_CHECKPOINTS]?PrefixCheckpoint = @splat(null),

    // DFlash-2 hidden-state tap capture (lazily allocated via `setHiddenTapLayers`)
    // Captures `self.mixed_buf` right after `next_layer.attn_hc` (`tap_next_layer_hc == true`)
    // — NEVER `hyper_buf.mean()`!
    tap_hidden_buf: ?Buffer = null, // private [max_batch, num_taps * D] f32
    tap_buf_num_taps: usize = 0,
    tap_layers: [MAX_TAP_LAYERS]u16 = @splat(0),
    num_tap_layers: usize = 0,
    tap_last_rows: usize = 0,
    tap_next_layer_hc: bool = true,

    // MTP scratch (sized for `max_batch` so prefill can ingest the full prompt into MTP KV in 1 pass!)
    mtp_emb_buf: ?Buffer = null, // [max_batch, D] f32
    mtp_norm_emb: ?Buffer = null, // [max_batch, D] f32
    mtp_fc_emb: ?Buffer = null, // [max_batch, D] f32
    mtp_fc_hid: ?Buffer = null, // [max_batch, hc_dim] f32
    mtp_prev_hyper: ?Buffer = null, // [hc_dim] f32
    mtp_in_hyper: ?Buffer = null, // [max_batch, hc_dim] f32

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

        var fast_kernels = try Qwen38FastKernelLib.init(device);
        errdefer fast_kernels.deinit();

        var int8_kernels = try Int8KernelLib.init(device);
        errdefer int8_kernels.deinit();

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
        if (weights.mtp != null) {
            mtp_qsa_state = try QsaLayerState.init(device, cfg, init_kv_cap, scfg.kv_precision);
        }

        var last_pre_mixer = try device.allocPrivate(hc_dim * @sizeOf(f32));
        errdefer last_pre_mixer.deinit();

        var tok_buf = try device.allocShared(max_batch * @sizeOf(u32));
        errdefer tok_buf.deinit();
        var hyper_buf = try device.allocPrivate(max_batch * hc_dim * @sizeOf(f32));
        errdefer hyper_buf.deinit();
        var hc_normed = try device.allocPrivate(max_batch * hc_dim * @sizeOf(f32));
        errdefer hc_normed.deinit();
        const padded_hc_down_dim = std.mem.alignForward(usize, cfg.hcDownDim(), 64);
        var hc_down = try device.allocPrivate(max_batch * padded_hc_down_dim * @sizeOf(f32));
        errdefer hc_down.deinit();
        var hc_low = try device.allocPrivate(max_batch * cfg.hc_lowrank * @sizeOf(f32));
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
        const has_w8a8 = int8_kernels.hasW8A8Nax();
        const rot_rows: usize = if (has_w8a8) @min(max_batch, @as(usize, 8)) else max_batch;
        const rot_elems: usize = @max(rot_rows * max_k_lin, @min(max_batch, @as(usize, 8)) * hc * d);
        var x_rot_buf = try device.allocPrivate(rot_elems * @sizeOf(f32));
        errdefer x_rot_buf.deinit();

        const x_i8_bytes: usize = @max(
            std.mem.alignForward(usize, max_batch, 32) * max_k_lin,
            std.mem.alignForward(usize, max_batch * hc, 32) * d,
        );
        var x_i8_buf = try device.allocPrivate(x_i8_bytes);
        errdefer x_i8_buf.deinit();

        const x_scales_elems: usize = @max(
            max_batch * (max_k_lin / HINT8_BLOCK_SIZE),
            (max_batch * hc) * (d / HINT8_BLOCK_SIZE),
        );
        var x_scales_buf = try device.allocPrivate(x_scales_elems * @sizeOf(f32));
        errdefer x_scales_buf.deinit();

        var ple_emb_buf: ?[2]Buffer = null;
        errdefer if (ple_emb_buf) |*arr| {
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
        var idx_scores_buf = try device.allocPrivate(max_batch * max_blocks * @sizeOf(f32));
        errdefer idx_scores_buf.deinit();
        var idx_sel_buf = try device.allocPrivate(max_batch * max_sel * @sizeOf(u32));
        errdefer idx_sel_buf.deinit();
        var idx_num_sel_buf = try device.allocPrivate(max_batch * @sizeOf(u32));
        errdefer idx_num_sel_buf.deinit();

        const qsa_bq = Qwen4KernelLib.qsaBatchedQFactor(cfg.num_attention_heads, cfg.num_key_value_heads);
        const max_union_groups: usize = if (qsa_bq >= 2) (max_batch + qsa_bq - 1) / qsa_bq else 1;
        const max_union_per_group: usize = if (qsa_bq >= 2) qsa_bq * max_sel else 1;
        var qsa_union_blks = try device.allocPrivate(@max(@as(usize, 16), max_union_groups * max_union_per_group) * @sizeOf(u32));
        errdefer qsa_union_blks.deinit();
        var qsa_union_counts = try device.allocPrivate(@max(@as(usize, 16), max_union_groups) * @sizeOf(u32));
        errdefer qsa_union_counts.deinit();

        const sdpa_slots = @max(max_batch, @max(scfg.max_verify_tokens, @as(usize, 8)) * QSA_DECODE_SPLITS);
        var sdpa_partial_out = try device.allocPrivate(sdpa_slots * cfg.num_attention_heads * cfg.head_dim * @sizeOf(f32));
        errdefer sdpa_partial_out.deinit();
        var sdpa_partial_ml = try device.allocPrivate(sdpa_slots * cfg.num_attention_heads * 2 * @sizeOf(f32));
        errdefer sdpa_partial_ml.deinit();

        const max_pairs = max_batch * cfg.num_experts_per_tok;
        const moe_rot_rows: usize = (if (qwen4_kernels.has_nax and has_w8a8) @min(max_batch, @as(usize, 8)) else max_batch) * cfg.num_experts_per_tok;
        const sh_rot_rows: usize = if (qwen4_kernels.has_nax and has_w8a8) @min(max_batch, @as(usize, 8)) else max_batch;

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
        var moe_act_rot = try device.allocPrivate(moe_rot_rows * cfg.moe_intermediate_size * @sizeOf(f32));
        errdefer moe_act_rot.deinit();
        var moe_sh_act = try device.allocPrivate(max_batch * cfg.shared_expert_intermediate_size * @sizeOf(f32));
        errdefer moe_sh_act.deinit();
        var moe_sh_up_tmp = try device.allocPrivate(max_batch * cfg.shared_expert_intermediate_size * @sizeOf(f32));
        errdefer moe_sh_up_tmp.deinit();
        var moe_sh_act_rot = try device.allocPrivate(sh_rot_rows * cfg.shared_expert_intermediate_size * @sizeOf(f32));
        errdefer moe_sh_act_rot.deinit();
        var moe_sh_act_i8 = try device.allocPrivate(std.mem.alignForward(usize, max_batch, 16) * cfg.shared_expert_intermediate_size);
        errdefer moe_sh_act_i8.deinit();
        var moe_sh_act_scales = try device.allocPrivate((cfg.shared_expert_intermediate_size / HINT8_BLOCK_SIZE) * max_batch * @sizeOf(f32));
        errdefer moe_sh_act_scales.deinit();
        const exp_off_len = @max(cfg.num_experts + 2, @max(@as(usize, 160), 1 + 8 * cfg.num_experts_per_tok));
        var moe_exp_offsets = try device.allocPrivate(exp_off_len * @sizeOf(u32));
        errdefer moe_exp_offsets.deinit();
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
        var moe_sorted_x_scales = try device.allocPrivate((d / HINT8_BLOCK_SIZE) * (max_pairs + 32) * @sizeOf(f32));
        errdefer moe_sorted_x_scales.deinit();
        var moe_sorted_act_i8 = try device.allocPrivate((max_pairs + 32) * cfg.moe_intermediate_size);
        errdefer moe_sorted_act_i8.deinit();
        var moe_sorted_act_scales = try device.allocPrivate((cfg.moe_intermediate_size / HINT8_BLOCK_SIZE) * (max_pairs + 32) * @sizeOf(f32));
        errdefer moe_sorted_act_scales.deinit();
        var moe_sorted_down = try device.allocPrivate(max_pairs * d * @sizeOf(f16));
        errdefer moe_sorted_down.deinit();
        var moe_sh_down = try device.allocPrivate(max_batch * d * @sizeOf(f32));
        errdefer moe_sh_down.deinit();

        var logits_buf = try device.allocShared(cfg.vocab_size * @sizeOf(f32));
        errdefer logits_buf.deinit();
        var argmax_buf = try device.allocShared(16 * @sizeOf(u32));
        errdefer argmax_buf.deinit();
        var argmax_prob_buf = try device.allocShared(16 * @sizeOf(f32));
        errdefer argmax_prob_buf.deinit();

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
        if (weights.mtp != null) {
            mtp_emb_buf = try device.allocPrivate(max_batch * d * @sizeOf(f32));
            mtp_norm_emb = try device.allocPrivate(max_batch * d * @sizeOf(f32));
            mtp_fc_emb = try device.allocPrivate(max_batch * d * @sizeOf(f32));
            mtp_fc_hid = try device.allocPrivate(max_batch * hc_dim * @sizeOf(f32));
            mtp_prev_hyper = try device.allocPrivate(hc_dim * @sizeOf(f32));
            mtp_in_hyper = try device.allocPrivate(max_batch * hc_dim * @sizeOf(f32));
        }

        var sess = Qwen4MetalSession{
            .allocator = allocator,
            .device = device,
            .qwen4_kernels = qwen4_kernels,
            .qwen38_kernels = qwen38_kernels,
            .fast_kernels = fast_kernels,
            .int8_kernels = int8_kernels,
            .weights = weights,
            .scfg = scfg,
            .kv_cap = init_kv_cap,
            .layer_states = layer_states,
            .ple_conv_state = ple_conv_state,
            .mtp_qsa_state = mtp_qsa_state,
            .last_pre_mixer_hyper = last_pre_mixer,
            .max_batch = max_batch,
            .tok_buf = tok_buf,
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
            .idx_scores_buf = idx_scores_buf,
            .idx_sel_buf = idx_sel_buf,
            .idx_num_sel_buf = idx_num_sel_buf,
            .qsa_union_blks = qsa_union_blks,
            .qsa_union_counts = qsa_union_counts,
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
            .mtp_emb_buf = mtp_emb_buf,
            .mtp_norm_emb = mtp_norm_emb,
            .mtp_fc_emb = mtp_fc_emb,
            .mtp_fc_hid = mtp_fc_hid,
            .mtp_prev_hyper = mtp_prev_hyper,
            .mtp_in_hyper = mtp_in_hyper,
        };
        try sess.reset();
        return sess;
    }

    pub fn deinit(self: *Qwen4MetalSession) void {
        if (self.tap_hidden_buf) |*b| b.deinit();
        for (&self.prefix_ckpts) |*slot| {
            if (slot.*) |*ck| ck.deinit(self.allocator);
        }
        if (self.verify_topk_bufs) |*tb| tb.deinit();
        if (self.verify_snap) |*vs| vs.deinit();
        if (self.verify_logits_buf) |*b| b.deinit();
        if (self.verify_pre_mixer_hyper) |*b| b.deinit();
        if (self.mtp_in_hyper) |*b| b.deinit();
        if (self.mtp_prev_hyper) |*b| b.deinit();
        if (self.mtp_fc_hid) |*b| b.deinit();
        if (self.mtp_fc_emb) |*b| b.deinit();
        if (self.mtp_norm_emb) |*b| b.deinit();
        if (self.mtp_emb_buf) |*b| b.deinit();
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
        self.qsa_union_counts.deinit();
        self.qsa_union_blks.deinit();
        self.idx_num_sel_buf.deinit();
        self.idx_sel_buf.deinit();
        self.idx_scores_buf.deinit();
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
        self.tok_buf.deinit();
        self.last_pre_mixer_hyper.deinit();
        if (self.mtp_qsa_state) |*q| q.deinit();
        if (self.ple_conv_state) |*arr| {
            arr[1].deinit();
            arr[0].deinit();
        }
        for (self.layer_states) |*st| st.deinit();
        self.allocator.free(self.layer_states);
        self.int8_kernels.deinit();
        self.fast_kernels.deinit();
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

    inline fn activeLastHyper(self: *const Qwen4MetalSession) *const Buffer {
        return if (self.last_hyper_override_row0) &self.verify_pre_mixer_hyper.? else &self.last_pre_mixer_hyper;
    }

    pub fn reset(self: *Qwen4MetalSession) MetalError!void {
        self.pos = 0;
        self.mtp_pos = 0;
        self.mrope_pos_offset = 0;
        self.ple_active = 0;
        self.ple_emb_idx = 0;
        self.last_hyper_override_row0 = false;
        self.tap_last_rows = 0;
        self.pending_commit_replay = null;
        @memset(&self.ple_prev, self.weights.config.eos_token_id);
        if (self.verify_snap) |*vs| {
            vs.valid = false;
            vs.ping_pong_m2 = false;
            vs.ping_pong_multi = false;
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
                .full_attention => {},
            }
        }
        if (self.ple_conv_state) |*arr| {
            @memset(try arr[0].asBytesMut(), 0);
            @memset(try arr[1].asBytesMut(), 0);
        }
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
                    .weight = BufferSlice.whole(&self.weights.embed_tokens.weight),
                    .scales = BufferSlice.whole(&self.weights.embed_tokens.scales),
                    .biases = BufferSlice.whole(&self.weights.embed_tokens.biases),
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
        return self.prefillChunkOverlapped(tokens, compute_logits, false, false, null);
    }

    /// Runs a single prefill chunk with optional MTP KV sync and double-buffered async PLE
    /// Engram prefetch overlap for the next chunk (`next_ple_tokens`).
    pub fn prefillChunkOverlapped(
        self: *Qwen4MetalSession,
        tokens: []const u32,
        compute_logits: bool,
        sync_mtp: bool,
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
            sync_mtp and self.weights.mtp != null,
            null,
            ple_preloaded,
            next_ple_tokens,
            .none,
        );
        if (!compute_logits) return null;
        return (try self.logits_buf.asSliceConst(f32))[0..self.weights.config.vocab_size];
    }

    pub fn prefill(self: *Qwen4MetalSession, tokens: []const u32) ![]const f32 {
        return self.prefillInternal(tokens, false);
    }

    pub fn prefillWithMtp(self: *Qwen4MetalSession, tokens: []const u32) ![]const f32 {
        return self.prefillInternal(tokens, self.weights.mtp != null);
    }

    fn copyQsaStatePrefix(
        cmd: *metal.CommandBuffer,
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
            try cmd.encodeBlitCopy(&old.k_cache, old_off, &new.k_cache, new_off, row_bytes);
            try cmd.encodeBlitCopy(&old.v_cache, old_off, &new.v_cache, new_off, row_bytes);
            if (old.kv_precision == .i8) {
                const sc_bytes: u64 = @as(u64, copy_len) * n_kv_groups * @sizeOf(f16);
                const old_sc_off: u64 = @as(u64, h) * @as(u64, old.padded_seq) * n_kv_groups * @sizeOf(f16);
                const new_sc_off: u64 = @as(u64, h) * @as(u64, new.padded_seq) * n_kv_groups * @sizeOf(f16);
                try cmd.encodeBlitCopy(&old.k_scales.?, old_sc_off, &new.k_scales.?, new_sc_off, sc_bytes);
                try cmd.encodeBlitCopy(&old.v_scales.?, old_sc_off, &new.v_scales.?, new_sc_off, sc_bytes);
            }
        }

        const raw_k_bytes: u64 = @as(u64, copy_len) * @as(u64, cfg.indexer_head_dim) * @sizeOf(f16);
        try cmd.encodeBlitCopy(&old.idx_raw_k, 0, &new.idx_raw_k, 0, raw_k_bytes);

        const used_blks = copy_len / cfg.indexer_compress_ratio;
        if (used_blks > 0) {
            const blk_k_bytes: u64 = @as(u64, used_blks) * @as(u64, cfg.indexer_head_dim) * @sizeOf(f16);
            try cmd.encodeBlitCopy(&old.idx_block_k, 0, &new.idx_block_k, 0, blk_k_bytes);
        }
    }

    /// Grows all QSA KV caches, indexer caches, and `idx_scores_buf` on demand up to `scfg.max_seq`
    /// (up to 1M tokens) while preserving all active tokens and saved prefix checkpoints bit-for-bit.
    fn ensureQsaCapacity(self: *Qwen4MetalSession, needed_seq: usize) !void {
        if (needed_seq > self.scfg.max_seq) return error.ContextLengthExceeded;
        if (needed_seq <= self.kv_cap) return;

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

        var new_mtp: ?QsaLayerState = null;
        errdefer if (new_mtp) |*q| q.deinit();
        if (self.mtp_qsa_state != null) {
            new_mtp = try QsaLayerState.init(self.device, cfg, target, self.scfg.kv_precision);
        }

        const new_max_blocks = @max(@as(usize, 1), (target + cfg.indexer_compress_ratio - 1) / cfg.indexer_compress_ratio);
        var new_scores = try self.device.allocPrivate(self.max_batch * new_max_blocks * @sizeOf(f32));
        errdefer new_scores.deinit();

        if (live_main_pos > 0 or live_mtp_pos > 0) {
            var cmd = try self.device.beginCommandBuffer();
            defer cmd.deinit();
            var qi: usize = 0;
            for (self.layer_states) |*st| {
                if (st.* == .full_attention) {
                    try copyQsaStatePrefix(&cmd, cfg, &st.full_attention, &new_qsa[qi], live_main_pos);
                    qi += 1;
                }
            }
            if (self.mtp_qsa_state) |*old_mtp| {
                if (new_mtp) |*nm| {
                    try copyQsaStatePrefix(&cmd, cfg, old_mtp, nm, live_mtp_pos);
                }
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
        if (self.mtp_qsa_state) |*old_mtp| {
            old_mtp.deinit();
            self.mtp_qsa_state = new_mtp;
        }
        self.idx_scores_buf.deinit();
        self.idx_scores_buf = new_scores;
        self.kv_cap = target;
    }

    fn prefillInternal(self: *Qwen4MetalSession, tokens: []const u32, sync_mtp: bool) ![]const f32 {
        if (tokens.len == 0) return error.EmptyPrompt;
        try self.ensureQsaCapacity(self.pos + tokens.len);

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
            try self.runChunkInternal(tokens[off..next_off], is_last, false, null, sync_mtp, null, ple_preloaded, next_tokens, .none);
            ple_preloaded = (next_tokens != null);
            off = next_off;
        }
        return (try self.logits_buf.asSliceConst(f32))[0..self.weights.config.vocab_size];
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
        return self.prefillMultimodalWithMtp(prompt_tokens, images, false, null);
    }

    /// Multimodal prefill that optionally streams the final `<= ring_cap` hidden-state taps
    /// into a `DFlash2MetalSession` chunk-by-chunk.
    pub fn prefillMultimodalWithDFlash2(
        self: *Qwen4MetalSession,
        prompt_tokens: []const u32,
        images: []const qwen38.gdn_cpu.MultimodalImageSpan,
        df_opt: ?*qwen38.dflash2.DFlash2MetalSession,
    ) ![]const f32 {
        return self.prefillMultimodalWithMtp(prompt_tokens, images, false, df_opt);
    }

    /// Multimodal prefill with optional MTP KV sync and/or DFlash-2 hidden-state tap streaming.
    pub fn prefillMultimodalWithMtp(
        self: *Qwen4MetalSession,
        prompt_tokens: []const u32,
        images: []const qwen38.gdn_cpu.MultimodalImageSpan,
        sync_mtp: bool,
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

        const want_mtp = sync_mtp and self.weights.mtp != null;
        const df_win_start: usize = if (df_opt) |df|
            (if (expanded.tokens.len > df.ring_cap) expanded.tokens.len - df.ring_cap else 0)
        else
            0;
        var off: usize = 0;
        var ple_preloaded = false;
        while (off < expanded.tokens.len) {
            const chunk_len = @min(self.scfg.max_prefill_chunk, expanded.tokens.len - off);
            const next_off = off + chunk_len;
            const is_last = (next_off == expanded.tokens.len);
            const next_tokens: ?[]const u32 = if (!is_last)
                expanded.tokens[next_off .. next_off + @min(self.scfg.max_prefill_chunk, expanded.tokens.len - next_off)]
            else
                null;
            const mtp_pos_start: usize = if (off == 0) 0 else off - 1;
            const mm_spec = MultimodalChunkSpec{
                .img_slots = BufferSlice.at(slots_buf, @as(u64, off) * @sizeOf(i32)),
                .img_embeds = BufferSlice.whole(embeds_buf),
                .pos_thw = BufferSlice.at(pos_buf, @as(u64, off) * 3 * @sizeOf(u32)),
                .mtp_img_slots = if (mtp_pos_start + 1 < expanded.tokens.len)
                    BufferSlice.at(slots_buf, @as(u64, mtp_pos_start + 1) * @sizeOf(i32))
                else
                    null,
                .mtp_pos_thw = BufferSlice.at(pos_buf, @as(u64, mtp_pos_start) * 3 * @sizeOf(u32)),
            };
            try self.runChunkInternal(expanded.tokens[off..next_off], is_last, false, null, want_mtp, mm_spec, ple_preloaded, next_tokens, .none);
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

    pub const MtpM2StepResult = struct {
        accepted: bool,
        tok0: u32,
        tok1: u32,
        next_draft: u32,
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

    pub fn decodeStep(self: *Qwen4MetalSession, token_id: u32) ![]const f32 {
        if (self.pos + 1 > self.scfg.max_seq) return error.ContextLengthExceeded;
        const tok = [_]u32{token_id};
        try self.runChunkInternal(&tok, true, false, null, false, null, false, null, .none);
        return (try self.logits_buf.asSliceConst(f32))[0..self.weights.config.vocab_size];
    }

    /// Fast greedy decode step: fuses GPU argmax at the end of the decode CommandBuffer
    /// so the CPU reads 4 bytes instead of scanning a 1 MB logit vector!
    pub fn decodeStepGreedy(self: *Qwen4MetalSession, token_id: u32) !u32 {
        if (self.pos + 1 > self.scfg.max_seq) return error.ContextLengthExceeded;
        const cfg = &self.weights.config;
        const lm = &(self.weights.lm_head orelse return error.InvalidConfig);
        try self.ensureQsaCapacity(self.pos + 1);
        const d = cfg.hidden_size;
        const hc = cfg.hc_count;
        const hc_dim = cfg.hcDim();
        const row_bytes: u64 = @as(u64, hc_dim) * @sizeOf(f32);

        const tok_dst = try self.tok_buf.asSliceMut(u32);
        tok_dst[0] = token_id;
        if (cfg.has_ple) {
            const hist_len = cfg.ngram_size - 1;
            const emb_dst = (try self.curPleEmb().?.asSliceMut(f32))[0..cfg.ple_embed_dim];
            self.weights.lookupEngramBatch(tok_dst[0..1], self.ple_prev[0..hist_len], emb_dst);
        }

        const main_rope_pos = qwen38.gdn_cpu.effectiveRopePos(self.pos, self.mrope_pos_offset);
        const split_layer: usize = if (cfg.num_hidden_layers > 6) 6 else 0;

        // 2-CB CPU-GPU overlap: commit Layers 0..5 immediately so GPU starts running while CPU encodes Layers 6..39 + LM head!
        var cmd1: ?metal.CommandBuffer = null;
        defer if (cmd1) |*c| c.deinit();
        if (split_layer > 0) {
            var c1 = try self.device.beginCommandBuffer();
            errdefer c1.deinit();
            try self.encodePendingReplayBlit(&c1);
            var enc = try c1.beginComputeEncoderConcurrent();
            errdefer enc.end();
            try self.encodePendingReplayCompute(&enc);
            try self.qwen4_kernels.encodeEmbedTile(
                &enc,
                BufferSlice.whole(&self.tok_buf),
                BufferSlice.whole(&self.weights.embed_tokens.weight),
                BufferSlice.whole(&self.weights.embed_tokens.scales),
                BufferSlice.whole(&self.weights.embed_tokens.biases),
                BufferSlice.whole(&self.hyper_buf),
                1,
                d,
                hc,
            );
            enc.memoryBarrier();
            self.finishPendingReplayStateSwap();
            for (0..split_layer) |li| {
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
                );
            }
            enc.end();
            try c1.commit();
            cmd1 = c1;
        }

        var cmd = try self.device.beginCommandBuffer();
        defer cmd.deinit();
        if (split_layer == 0) {
            try self.encodePendingReplayBlit(&cmd);
        }

        {
            var enc = try cmd.beginComputeEncoderConcurrent();
            errdefer enc.end();

            if (split_layer == 0) {
                try self.encodePendingReplayCompute(&enc);
                try self.qwen4_kernels.encodeEmbedTile(
                    &enc,
                    BufferSlice.whole(&self.tok_buf),
                    BufferSlice.whole(&self.weights.embed_tokens.weight),
                    BufferSlice.whole(&self.weights.embed_tokens.scales),
                    BufferSlice.whole(&self.weights.embed_tokens.biases),
                    BufferSlice.whole(&self.hyper_buf),
                    1,
                    d,
                    hc,
                );
                enc.memoryBarrier();
                self.finishPendingReplayStateSwap();
            }

            for (split_layer..cfg.num_hidden_layers) |li| {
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
                );
            }

            try self.encodeHcForward(&enc, &self.weights.hc_mixer, 1, false);
            try self.encodeFinalLayerTapIfNeeded(&enc, 1);
            try self.encodeHint8Linear(&enc, lm, BufferSlice.whole(&self.mixed_buf), BufferSlice.whole(&self.logits_buf), 1);
            enc.memoryBarrier();
            try self.qwen4_kernels.encodeArgmaxF32(
                &enc,
                BufferSlice.whole(&self.logits_buf),
                BufferSlice.whole(&self.argmax_buf),
                cfg.vocab_size,
                1,
            );
            enc.end();
        }
        try cmd.encodeBlitCopy(&self.hyper_buf, 0, &self.last_pre_mixer_hyper, 0, row_bytes);

        _ = try cmd.commitAndWait(null, "qwen4_decode_greedy");
        self.last_hyper_override_row0 = false;
        self.tap_last_rows = if (self.num_tap_layers > 0) 1 else 0;
        self.pos += 1;
        return (try self.argmax_buf.asSliceConst(u32))[0];
    }

    /// Single-CB fused `draft_k == 1` greedy speculative step:
    /// Encodes Main Verify(M=2, Ping-Pong) -> GPU Argmax -> MTP Bridge -> MTP(M=2) -> Row Select ->
    /// MTP hc_mixer(1) -> lm_head(1) -> GPU Argmax in ONE CommandBuffer & ONE `commitAndWait`!
    /// Bit-exact for BOTH accept (`pos += 2, mtp_pos += 2`) AND reject (`pos += 1, mtp_pos += 1`)!
    pub fn verifyAndMtpStepM2Greedy(self: *Qwen4MetalSession, cur_tok: u32, draft_tok: u32) !MtpM2StepResult {
        const mtp = &(self.weights.mtp orelse return error.InvalidConfig);
        const lm = &(self.weights.lm_head orelse return error.InvalidConfig);
        const qsa_st = &(self.mtp_qsa_state orelse return error.InvalidConfig);
        const cfg = &self.weights.config;

        if (self.pos + 2 > self.scfg.max_seq or self.mtp_pos + 2 > self.scfg.max_seq) {
            return error.ContextLengthExceeded;
        }
        try self.ensureQsaCapacity(@max(self.pos, self.mtp_pos) + 2);
        try self.ensureSpeculativeBuffers();

        const d = cfg.hidden_size;
        const hc = cfg.hc_count;
        const hc_dim = cfg.hcDim();

        const saved_ple_prev = self.ple_prev;
        const tok_dst = try self.tok_buf.asSliceMut(u32);
        tok_dst[0] = cur_tok;
        tok_dst[1] = draft_tok;

        if (cfg.has_ple) {
            const hist_len = cfg.ngram_size - 1;
            const emb_dst = (try self.curPleEmb().?.asSliceMut(f32))[0 .. 2 * cfg.ple_embed_dim];
            self.weights.lookupEngramBatch(tok_dst[0..2], self.ple_prev[0..hist_len], emb_dst);
        }

        const main_rope_pos = qwen38.gdn_cpu.effectiveRopePos(self.pos, self.mrope_pos_offset);
        const mtp_rope_pos = qwen38.gdn_cpu.effectiveRopePos(self.mtp_pos, self.mrope_pos_offset);
        const split_layer: usize = if (cfg.num_hidden_layers > 6) 6 else 0;

        var cmd1: ?metal.CommandBuffer = null;
        defer if (cmd1) |*c| c.deinit();
        if (split_layer > 0) {
            var c1 = try self.device.beginCommandBuffer();
            errdefer c1.deinit();
            try self.encodePendingReplayBlit(&c1);
            var enc = try c1.beginComputeEncoderConcurrent();
            errdefer enc.end();
            try self.encodePendingReplayCompute(&enc);
            try self.qwen4_kernels.encodeEmbedTile(
                &enc,
                BufferSlice.whole(&self.tok_buf),
                BufferSlice.whole(&self.weights.embed_tokens.weight),
                BufferSlice.whole(&self.weights.embed_tokens.scales),
                BufferSlice.whole(&self.weights.embed_tokens.biases),
                BufferSlice.whole(&self.hyper_buf),
                2,
                d,
                hc,
            );
            enc.memoryBarrier();
            self.finishPendingReplayStateSwap();
            for (0..split_layer) |li| {
                if (cfg.has_ple and li == cfg.ple_layer_idx) {
                    try self.encodePleLayer(&enc, 2, .ping_pong_m2, null, false);
                }
                try self.encodeDecoderLayer(
                    &enc,
                    &self.weights.layers[li],
                    &self.layer_states[li],
                    li,
                    2,
                    self.pos,
                    main_rope_pos,
                    .{},
                    null,
                    .ping_pong_m2,
                    false,
                );
            }
            enc.end();
            try c1.commit();
            cmd1 = c1;
        }

        var cmd = try self.device.beginCommandBuffer();
        defer cmd.deinit();
        if (split_layer == 0) {
            try self.encodePendingReplayBlit(&cmd);
        }

        {
            var enc = try cmd.beginComputeEncoderConcurrent();
            errdefer enc.end();

            if (split_layer == 0) {
                try self.encodePendingReplayCompute(&enc);
                try self.qwen4_kernels.encodeEmbedTile(
                    &enc,
                    BufferSlice.whole(&self.tok_buf),
                    BufferSlice.whole(&self.weights.embed_tokens.weight),
                    BufferSlice.whole(&self.weights.embed_tokens.scales),
                    BufferSlice.whole(&self.weights.embed_tokens.biases),
                    BufferSlice.whole(&self.hyper_buf),
                    2,
                    d,
                    hc,
                );
                enc.memoryBarrier();
                self.finishPendingReplayStateSwap();
            }

            for (split_layer..cfg.num_hidden_layers) |li| {
                if (cfg.has_ple and li == cfg.ple_layer_idx) {
                    try self.encodePleLayer(&enc, 2, .ping_pong_m2, null, false);
                }
                try self.encodeDecoderLayer(
                    &enc,
                    &self.weights.layers[li],
                    &self.layer_states[li],
                    li,
                    2,
                    self.pos,
                    main_rope_pos,
                    .{},
                    null,
                    .ping_pong_m2,
                    false,
                );
            }

            try self.encodeHcForward(&enc, &self.weights.hc_mixer, 2, false);
            try self.encodeHint8Linear(&enc, lm, BufferSlice.whole(&self.mixed_buf), BufferSlice.whole(&self.verify_logits_buf.?), 2);
            enc.memoryBarrier();

            try self.qwen4_kernels.encodeArgmaxF32(
                &enc,
                BufferSlice.whole(&self.verify_logits_buf.?),
                BufferSlice.whole(&self.argmax_buf),
                cfg.vocab_size,
                2,
            );
            enc.memoryBarrier();

            try self.qwen4_kernels.encodeMtpPrepareM2FromVerify(
                &enc,
                BufferSlice.whole(&self.argmax_buf),
                BufferSlice.whole(&self.tok_buf),
                BufferSlice.whole(&self.hyper_buf),
                BufferSlice.whole(&self.last_pre_mixer_hyper),
                hc_dim,
                draft_tok,
            );
            enc.memoryBarrier();

            try self.qwen4_kernels.encodeEmbedTile(
                &enc,
                BufferSlice.whole(&self.tok_buf),
                BufferSlice.whole(&self.weights.embed_tokens.weight),
                BufferSlice.whole(&self.weights.embed_tokens.scales),
                BufferSlice.whole(&self.weights.embed_tokens.biases),
                BufferSlice.whole(&self.mtp_emb_buf.?),
                2,
                d,
                1,
            );
            enc.memoryBarrier();

            try self.qwen4_kernels.encodeGroupRmsNormBf16(
                &enc,
                BufferSlice.whole(&self.mtp_emb_buf.?),
                BufferSlice.whole(&mtp.pre_fc_norm_embedding),
                BufferSlice.whole(&self.mtp_norm_emb.?),
                2,
                1,
                d,
                cfg.rms_norm_eps,
            );
            try self.qwen4_kernels.encodeGroupRmsNormBf16(
                &enc,
                BufferSlice.whole(&self.hyper_buf),
                BufferSlice.whole(&mtp.pre_fc_norm_hidden),
                BufferSlice.whole(&self.hc_normed),
                2,
                hc,
                d,
                cfg.rms_norm_eps,
            );
            enc.memoryBarrier();

            try self.encodeHint8Linear(&enc, &mtp.fc_embedding, BufferSlice.whole(&self.mtp_norm_emb.?), BufferSlice.whole(&self.mtp_fc_emb.?), 2);
            enc.memoryBarrier();
            if (!self.useW8A8Nax(2 * hc) and 2 * hc <= Int8KernelLib.hint8_small_m_max) {
                try self.encodeHint8LinearSmallM(&enc, &mtp.fc_hidden, BufferSlice.whole(&self.hc_normed), BufferSlice.whole(&self.mtp_fc_hid.?), 2 * hc);
            } else {
                try self.encodeHint8Linear(&enc, &mtp.fc_hidden, BufferSlice.whole(&self.hc_normed), BufferSlice.whole(&self.mtp_fc_hid.?), 2 * hc);
            }
            enc.memoryBarrier();

            try self.qwen4_kernels.encodeMtpCombine(
                &enc,
                BufferSlice.whole(&self.mtp_fc_hid.?),
                BufferSlice.whole(&self.mtp_fc_emb.?),
                BufferSlice.whole(&self.hyper_buf),
                2,
                d,
                hc,
            );
            enc.memoryBarrier();

            var st_union = LayerState{ .full_attention = qsa_st.* };
            try self.encodeDecoderLayer(&enc, &mtp.layer, &st_union, null, 2, self.mtp_pos, mtp_rope_pos, .{}, null, .none, false);
            qsa_st.* = st_union.full_attention;

            try self.qwen4_kernels.encodeMtpSelectRowHyper(
                &enc,
                BufferSlice.whole(&self.argmax_buf),
                BufferSlice.whole(&self.hyper_buf),
                BufferSlice.whole(&self.mtp_prev_hyper.?),
                hc_dim,
            );
            enc.memoryBarrier();

            try self.encodeHcForwardAt(&enc, &mtp.hc_mixer, BufferSlice.whole(&self.hyper_buf), 1, false);
            try self.encodeHint8Linear(&enc, lm, BufferSlice.whole(&self.mixed_buf), BufferSlice.whole(&self.logits_buf), 1);
            enc.memoryBarrier();
            try self.qwen4_kernels.encodeArgmaxF32(
                &enc,
                BufferSlice.whole(&self.logits_buf),
                BufferSlice.at(&self.argmax_buf, 2 * @sizeOf(u32)),
                cfg.vocab_size,
                1,
            );
            enc.end();
        }

        _ = try cmd.commitAndWait(null, "qwen4_verify_mtp_m2_greedy");

        const res = (try self.argmax_buf.asSliceConst(u32))[0..4];
        const tok0 = res[0];
        const tok1 = res[1];
        const next_draft = res[2];
        const accepted = (res[3] != 0);

        const used_fused_conv = (cfg.linear_key_head_dim == 128 and cfg.linear_value_head_dim == 128 and cfg.linear_conv_kernel_dim == 4);
        self.last_hyper_override_row0 = false;
        if (accepted) {
            for (self.layer_states) |*st| {
                if (st.* == .linear_attention) {
                    const g = &st.linear_attention;
                    g.ssm_active ^= 1;
                    g.conv_active = if (used_fused_conv) (g.conv_active + 2) % 3 else (g.conv_active + 1) % 3;
                }
            }
            if (cfg.has_ple) self.ple_active ^= 1;
            self.pos += 2;
            self.mtp_pos += 2;
            return .{ .accepted = true, .tok0 = tok0, .tok1 = tok1, .next_draft = next_draft };
        } else {
            if (used_fused_conv) {
                for (self.layer_states) |*st| {
                    if (st.* == .linear_attention) {
                        st.linear_attention.conv_active = (st.linear_attention.conv_active + 1) % 3;
                    }
                }
            }
            self.ple_prev = saved_ple_prev;
            if (cfg.has_ple) {
                const hist_len = cfg.ngram_size - 1;
                for (0..hist_len - 1) |j| self.ple_prev[j] = self.ple_prev[j + 1];
                self.ple_prev[hist_len - 1] = cur_tok;
            }
            self.pos += 1;
            self.mtp_pos += 1;
            return .{ .accepted = false, .tok0 = tok0, .tok1 = 0, .next_draft = next_draft };
        }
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
        if (self.verify_pre_mixer_hyper == null) {
            self.verify_pre_mixer_hyper = try self.device.allocPrivate(m_cap * cfg.hcDim() * @sizeOf(f32));
        }
    }

    /// Marks the session state for zero-sync ping-pong speculative verify (`M = 1..8`).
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

    fn ensureVerifyTopKBuffers(self: *Qwen4MetalSession) !void {
        if (self.verify_topk_bufs == null) {
            const m_cap = @max(@as(usize, 8), self.scfg.max_verify_tokens);
            self.verify_topk_bufs = try VerifyTopKBuffers.init(self.device, m_cap);
        }
    }

    fn prepareVerifyPingPong(self: *Qwen4MetalSession, tokens: []const u32) !*VerifySnapshot {
        if (tokens.len == 0) return error.EmptyPrompt;
        if (tokens.len > self.scfg.max_verify_tokens or tokens.len > 8) return error.ContextLengthExceeded;
        if (self.pos + tokens.len > self.scfg.max_seq) return error.ContextLengthExceeded;
        try self.ensureSpeculativeBuffers();
        const snap = &self.verify_snap.?;
        if (!snap.valid or snap.saved_pos != self.pos) {
            try self.snapshotState();
        }
        @memcpy(snap.verify_tokens[0..tokens.len], tokens);
        // Zero-blit Ping-Pong fast paths:
        // - M == 2: step t=0 writes `cur` (acc=1) and t=1 writes `alt` (acc=2), O(1) restore for both!
        // - M in {1, 3..8}: single-read multi-token kernel reads `cur` (S_base) ONCE and writes `alt` (S_cur) ONCE,
        //   caching tiny `(sk, delta, decay)` (~5.8 MB). Full accept swaps in O(1); partial accept defers
        //   single-pass `gdn_commit_replay` to the start of the NEXT step's CB (zero extra `commitAndWait`!).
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
        try self.runChunkInternal(tokens, true, true, snap, false, null, false, null, .none);
        snap.last_verify_m = tokens.len;
        const total = tokens.len * self.weights.config.vocab_size;
        return (try self.verify_logits_buf.?.asSliceConst(f32))[0..total];
    }

    /// Fast greedy multi-token verification (`M = 1..8`): fuses GPU argmax at the end of CB2
    /// so CPU reads `M * 4 <= 32` bytes instead of scanning up to 8 MB of FP32 logits!
    pub fn verifyDraftTokensGreedy(self: *Qwen4MetalSession, tokens: []const u32) ![]const u32 {
        const snap = try self.prepareVerifyPingPong(tokens);
        try self.runChunkInternal(tokens, true, true, snap, false, null, false, null, .argmax);
        snap.last_verify_m = tokens.len;
        return (try self.argmax_buf.asSliceConst(u32))[0..tokens.len];
    }

    /// Fast GPU-assisted stochastic multi-token verification (`M = 1..8`, `top_k in 1..64`):
    /// optionally applies exact HF/OpenAI penalties in-place on GPU, then runs spill-free
    /// Split-V GPU Top-K (64 TGs at M=8) so CPU reads `< 4 KB` instead of scanning 8 MB!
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

        try self.runChunkInternal(tokens, true, true, snap, false, null, false, null, post_op);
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

    pub fn restoreStateTo(self: *Qwen4MetalSession, accepted_count: usize) !void {
        const snap = &(self.verify_snap orelse return error.InvalidConfig);
        if (!snap.valid or accepted_count > snap.last_verify_m) return error.ContextLengthExceeded;

        const cfg = &self.weights.config;

        // O(1) zero-blit, zero-sync Ping-Pong restore for M = 2 verify!
        if (snap.ping_pong_m2 and snap.last_verify_m == 2) {
            const used_fused_conv = (cfg.linear_key_head_dim == 128 and cfg.linear_value_head_dim == 128 and cfg.linear_conv_kernel_dim == 4);
            if (accepted_count == 2) {
                for (self.layer_states) |*st| {
                    if (st.* == .linear_attention) {
                        const g = &st.linear_attention;
                        g.ssm_active ^= 1;
                        g.conv_active = if (used_fused_conv) (g.conv_active + 2) % 3 else (g.conv_active + 1) % 3;
                    }
                }
                if (cfg.has_ple) self.ple_active ^= 1;
                self.last_hyper_override_row0 = false;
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
                snap.valid = false;
                snap.ping_pong_m2 = false;
                return;
            }
            return error.InvalidConfig;
        }

        // Zero-blit Ping-Pong restore for M in {1, 3..8} verify:
        // - Full accept (`accepted_count == M`): O(1) buffer-index swap, ZERO GPU work!
        // - Zero accept (`accepted_count == 0`): `cur` still holds exact base state, O(1), ZERO GPU work!
        // - Partial accept (`0 < acc < M`): single-pass `gdn_commit_replay` + `gdn_conv_commit_replay` +
        //   `ple_conv_commit_replay` reading `cur` ONCE -> `alt` ONCE, then swap!
        if (snap.ping_pong_multi) {
            if (accepted_count == snap.last_verify_m and snap.last_verify_m > 0) {
                for (self.layer_states) |*st| {
                    if (st.* == .linear_attention) {
                        const g = &st.linear_attention;
                        g.ssm_active ^= 1;
                        g.conv_active = (g.conv_active + 1) % 3;
                    }
                }
                if (cfg.has_ple) self.ple_active ^= 1;
                self.last_hyper_override_row0 = false;
                snap.valid = false;
                snap.ping_pong_multi = false;
                return;
            }

            if (accepted_count == 0) {
                self.ple_prev = snap.saved_ple_prev;
                self.pos = snap.saved_pos;
                self.last_hyper_override_row0 = false;
                snap.valid = false;
                snap.ping_pong_multi = false;
                return;
            }

            // Defer GPU replay to the start of the NEXT step's command buffer (ZERO extra `commitAndWait`!).
            // `flushPendingReplay()` guarantees 100% consistency before checkpoints, MTP, or inspection.
            self.pending_commit_replay = .{ .accepted_count = accepted_count };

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
            snap.valid = false;
            snap.ping_pong_multi = false;
            return;
        }

        return error.InvalidConfig;
    }

    fn encodePendingReplayBlit(self: *Qwen4MetalSession, cmd: *metal.CommandBuffer) !void {
        const pend = self.pending_commit_replay orelse return;
        const hc_dim = self.weights.config.hcDim();
        if (self.verify_pre_mixer_hyper) |*vh| {
            const row_bytes: u64 = @as(u64, hc_dim) * @sizeOf(f32);
            try cmd.encodeBlitCopy(vh, @as(u64, pend.accepted_count - 1) * row_bytes, &self.last_pre_mixer_hyper, 0, row_bytes);
        }
    }

    fn encodePendingReplayCompute(self: *Qwen4MetalSession, enc: *ComputeEncoder) MetalError!void {
        const pend = self.pending_commit_replay orelse return;
        const snap = &(self.verify_snap orelse return);
        const cfg = &self.weights.config;
        const hc_dim = cfg.hcDim();
        const acc = pend.accepted_count;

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
                try self.qwen4_kernels.encodeGdnCommitReplay(
                    enc,
                    BufferSlice.whole(g.curSsm()),
                    BufferSlice.whole(g.altSsm()),
                    BufferSlice.whole(&snap.capture_sk[gi]),
                    BufferSlice.whole(&snap.capture_delta[gi]),
                    BufferSlice.whole(&snap.capture_decay[gi]),
                    acc,
                    cfg.linear_num_key_heads,
                    cfg.linear_num_value_heads,
                    cfg.linear_key_head_dim,
                    cfg.linear_value_head_dim,
                );
            }
        }
    }

    fn finishPendingReplayStateSwap(self: *Qwen4MetalSession) void {
        if (self.pending_commit_replay == null) return;
        for (self.layer_states) |*st| {
            if (st.* == .linear_attention) {
                const g = &st.linear_attention;
                g.ssm_active ^= 1;
                g.conv_active = (g.conv_active + 1) % 3;
            }
        }
        if (self.weights.config.has_ple) self.ple_active ^= 1;
        self.pending_commit_replay = null;
    }

    /// Flushes any deferred partial-accept GDN/PLE commit replay synchronously.
    /// Automatically invoked before prefix-cache checkpoints and MTP steps; normal forward/verify
    /// steps fuse the replay directly at the start of their own CommandBuffer (zero extra sync!).
    pub fn flushPendingReplay(self: *Qwen4MetalSession) !void {
        if (self.pending_commit_replay == null) return;
        var cmd = try self.device.beginCommandBuffer();
        defer cmd.deinit();
        try self.encodePendingReplayBlit(&cmd);
        {
            var enc = try cmd.beginComputeEncoderConcurrent();
            errdefer enc.end();
            try self.encodePendingReplayCompute(&enc);
            enc.end();
        }
        _ = try cmd.commitAndWait(null, "qwen4_gdn_commit_replay");
        self.finishPendingReplayStateSwap();
    }

    pub fn savePrefixCheckpoint(self: *Qwen4MetalSession, slot: usize) !void {
        if (slot >= MAX_PREFIX_CHECKPOINTS) return error.InvalidConfig;
        try self.flushPendingReplay();
        const cfg = &self.weights.config;
        const num_gdn = cfg.numLinearAttnLayers();
        if (self.prefix_ckpts[slot] == null) {
            self.prefix_ckpts[slot] = try PrefixCheckpoint.init(self.allocator, self.device, cfg, num_gdn);
        }
        const ck = &self.prefix_ckpts[slot].?;
        var cmd = try self.device.beginCommandBuffer();
        defer cmd.deinit();
        var gi: usize = 0;
        for (self.layer_states) |*st| {
            if (st.* == .linear_attention) {
                const g = &st.linear_attention;
                const cur_c = g.curConv();
                const cur_s = g.curSsm();
                try cmd.encodeBlitCopy(cur_c, 0, &ck.saved_conv[gi], 0, cur_c.logical_bytes);
                try cmd.encodeBlitCopy(cur_s, 0, &ck.saved_ssm[gi], 0, cur_s.logical_bytes);
                gi += 1;
            }
        }
        if (self.curPleConv()) |ps| {
            if (ck.saved_ple_conv) |*dst| {
                try cmd.encodeBlitCopy(ps, 0, dst, 0, ps.logical_bytes);
            }
        }
        try cmd.encodeBlitCopy(self.activeLastHyper(), 0, &ck.saved_last_hyper, 0, ck.saved_last_hyper.logical_bytes);
        _ = try cmd.commitAndWait(null, "qwen4_save_prefix");
        ck.saved_ple_prev = self.ple_prev;
        ck.saved_pos = self.pos;
        ck.saved_mtp_pos = self.mtp_pos;
        ck.saved_mrope_pos_offset = self.mrope_pos_offset;
        ck.valid = true;
    }

    pub fn restorePrefixCheckpoint(self: *Qwen4MetalSession, slot: usize) !void {
        if (slot >= MAX_PREFIX_CHECKPOINTS) return error.InvalidConfig;
        const ck = &(self.prefix_ckpts[slot] orelse return error.InvalidConfig);
        if (!ck.valid) return error.InvalidConfig;
        var cmd = try self.device.beginCommandBuffer();
        defer cmd.deinit();
        var gi: usize = 0;
        for (self.layer_states) |*st| {
            if (st.* == .linear_attention) {
                const g = &st.linear_attention;
                const cur_c = g.curConv();
                const cur_s = g.curSsm();
                try cmd.encodeBlitCopy(&ck.saved_conv[gi], 0, cur_c, 0, cur_c.logical_bytes);
                try cmd.encodeBlitCopy(&ck.saved_ssm[gi], 0, cur_s, 0, cur_s.logical_bytes);
                gi += 1;
            }
        }
        if (self.curPleConv()) |ps| {
            if (ck.saved_ple_conv) |*src| {
                try cmd.encodeBlitCopy(src, 0, ps, 0, ps.logical_bytes);
            }
        }
        try cmd.encodeBlitCopy(&ck.saved_last_hyper, 0, &self.last_pre_mixer_hyper, 0, self.last_pre_mixer_hyper.logical_bytes);
        _ = try cmd.commitAndWait(null, "qwen4_restore_prefix");
        self.ple_prev = ck.saved_ple_prev;
        self.pos = ck.saved_pos;
        self.mtp_pos = ck.saved_mtp_pos;
        self.mrope_pos_offset = ck.saved_mrope_pos_offset;
        self.last_hyper_override_row0 = false;
        self.tap_last_rows = 0;
        self.pending_commit_replay = null;
        if (self.verify_snap) |*vs| {
            vs.valid = false;
            vs.ping_pong_m2 = false;
            vs.ping_pong_multi = false;
        }
    }

    pub fn setMtpPos(self: *Qwen4MetalSession, new_pos: usize) void {
        self.mtp_pos = new_pos;
    }

    pub fn mtpStepFromLastHidden(self: *Qwen4MetalSession, next_token_id: u32) ![]const f32 {
        return self.mtpIngestAndStep(&.{}, next_token_id);
    }

    pub fn mtpIngestAndStep(self: *Qwen4MetalSession, accepted_drafts: []const u32, next_token_id: u32) ![]const f32 {
        try self.mtpStepCore(accepted_drafts, next_token_id, false, .logits, 0);
        return (try self.logits_buf.asSliceConst(f32))[0..self.weights.config.vocab_size];
    }

    pub fn mtpStepChained(self: *Qwen4MetalSession, next_token_id: u32) ![]const f32 {
        try self.mtpStepCore(&.{}, next_token_id, true, .logits, 0);
        return (try self.logits_buf.asSliceConst(f32))[0..self.weights.config.vocab_size];
    }

    /// Fast GPU-argmax+prob MTP draft step: reads 8 bytes `(token_id, prob)` from GPU
    /// instead of scanning a 1 MB FP32 logit vector on CPU!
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

    /// Fast GPU Split-V Top-K MTP draft step for lossless stochastic speculative decoding:
    /// reads `< 1 KB` from GPU instead of scanning a 1 MB FP32 logit vector!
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

    /// Iterative confidence-gated multi-step MTP greedy drafting (`max_k <= 6`).
    /// Feeds each step's `mtp_out_hyper` into the next step's `pre_fc_norm_hidden`,
    /// recording per-step `(token_id, prob)` and stopping early when `p_dk < min_step_prob`
    /// or cumulative probability `P_cum < min_cum_prob`.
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
        if (max_k == 0 or max_k > 6 or max_k > out_tokens.len or max_k > out_probs.len) {
            return error.InvalidConfig;
        }
        var count: usize = 0;
        var cum_prob: f32 = 1.0;
        var cur_tok = first_token_id;
        for (0..max_k) |k| {
            const res = if (k == 0)
                try self.mtpDraftStepGreedy(accepted_drafts, cur_tok, false)
            else
                try self.mtpDraftStepGreedy(&.{}, cur_tok, true);
            cum_prob *= res.prob;
            out_tokens[count] = res.token_id;
            out_probs[count] = res.prob;
            count += 1;
            cur_tok = res.token_id;
            if (res.prob < min_step_prob or cum_prob < min_cum_prob) break;
        }
        return count;
    }

    const MtpPostMode = enum { logits, argmax_prob, topk };

    fn encodeMtpPrefixAndLayer(
        self: *Qwen4MetalSession,
        enc: *ComputeEncoder,
        hid_in: BufferSlice,
        m_mtp: usize,
        mtp_pos_start: usize,
    ) MetalError!void {
        const mtp = &self.weights.mtp.?;
        const qsa_st = &self.mtp_qsa_state.?;
        const cfg = &self.weights.config;
        const d = cfg.hidden_size;
        const hc = cfg.hc_count;

        try self.qwen4_kernels.encodeEmbedTile(
            enc,
            BufferSlice.whole(&self.tok_buf),
            BufferSlice.whole(&self.weights.embed_tokens.weight),
            BufferSlice.whole(&self.weights.embed_tokens.scales),
            BufferSlice.whole(&self.weights.embed_tokens.biases),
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

        try self.encodeHint8Linear(enc, &mtp.fc_embedding, BufferSlice.whole(&self.mtp_norm_emb.?), BufferSlice.whole(&self.mtp_fc_emb.?), m_mtp);
        enc.memoryBarrier();
        if (!self.useW8A8Nax(m_mtp * hc) and m_mtp * hc <= Int8KernelLib.hint8_small_m_max) {
            try self.encodeHint8LinearSmallM(enc, &mtp.fc_hidden, BufferSlice.whole(&self.hc_normed), BufferSlice.whole(&self.mtp_fc_hid.?), m_mtp * hc);
        } else {
            try self.encodeHint8Linear(enc, &mtp.fc_hidden, BufferSlice.whole(&self.hc_normed), BufferSlice.whole(&self.mtp_fc_hid.?), m_mtp * hc);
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

        const mtp_rope_pos = qwen38.gdn_cpu.effectiveRopePos(mtp_pos_start, self.mrope_pos_offset);
        var st_union = LayerState{ .full_attention = qsa_st.* };
        try self.encodeDecoderLayer(enc, &mtp.layer, &st_union, null, m_mtp, mtp_pos_start, mtp_rope_pos, .{}, null, .none, false);
        qsa_st.* = st_union.full_attention;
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
        try self.flushPendingReplay();
        const m_mtp = accepted_drafts.len + 1;
        if (m_mtp > self.max_batch) return error.ContextLengthExceeded;
        try self.ensureQsaCapacity(self.mtp_pos + m_mtp);
        if (self.mtp_qsa_state == null) return error.InvalidConfig;

        const row_bytes: u64 = @as(u64, cfg.hcDim()) * @sizeOf(f32);
        const tok_dst = try self.tok_buf.asSliceMut(u32);
        if (accepted_drafts.len > 0) {
            @memcpy(tok_dst[0..accepted_drafts.len], accepted_drafts);
        }
        tok_dst[accepted_drafts.len] = next_token_id;

        var cmd = try self.device.beginCommandBuffer();
        defer cmd.deinit();

        const hid_in_buf: *const Buffer = if (from_chained)
            &self.mtp_prev_hyper.?
        else if (accepted_drafts.len == 0)
            self.activeLastHyper()
        else blk: {
            const vh = &(self.verify_pre_mixer_hyper orelse return error.InvalidConfig);
            try cmd.encodeBlitCopy(vh, 0, &self.mtp_in_hyper.?, 0, @as(u64, accepted_drafts.len) * row_bytes);
            try cmd.encodeBlitCopy(self.activeLastHyper(), 0, &self.mtp_in_hyper.?, @as(u64, accepted_drafts.len) * row_bytes, row_bytes);
            break :blk &self.mtp_in_hyper.?;
        };

        {
            var enc = try cmd.beginComputeEncoderConcurrent();
            errdefer enc.end();

            try self.encodeMtpPrefixAndLayer(&enc, BufferSlice.whole(hid_in_buf), m_mtp, self.mtp_pos);

            // Run MTP hc_mixer ONLY on final row `m_mtp - 1` -> lm_head -> optional GPU argmax+prob or Top-K!
            const last_hyper = BufferSlice.at(&self.hyper_buf, @as(u64, m_mtp - 1) * row_bytes);
            try self.encodeHcForwardAt(&enc, &mtp.hc_mixer, last_hyper, 1, false);
            try self.encodeHint8Linear(&enc, lm, BufferSlice.whole(&self.mixed_buf), BufferSlice.whole(&self.logits_buf), 1);

            switch (post_mode) {
                .logits => {},
                .argmax_prob => {
                    enc.memoryBarrier();
                    try self.qwen4_kernels.encodeArgmaxWithProbF32(
                        &enc,
                        BufferSlice.whole(&self.logits_buf),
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

            enc.end();
        }

        // Save final row of MTP `hyper_buf` into `mtp_prev_hyper` for zero-sync chaining (`K = 2..6`)!
        try cmd.encodeBlitCopy(&self.hyper_buf, @as(u64, m_mtp - 1) * row_bytes, &self.mtp_prev_hyper.?, 0, row_bytes);

        _ = try cmd.commitAndWait(null, "qwen4_mtp_step");
        self.mtp_pos += m_mtp;
    }

    /// Batched MTP KV ingest in ONE CommandBuffer (zero `hc_mixer` / `lm_head`):
    /// ingests `tokens.len` tokens whose hidden states come from `verify_pre_mixer_hyper[verify_row_start..]`
    /// (with the final row optionally sourced from `activeLastHyper()` when `use_last_hyper_tail == true`).
    pub fn mtpIngestBatch(
        self: *Qwen4MetalSession,
        verify_row_start: usize,
        tokens: []const u32,
        use_last_hyper_tail: bool,
    ) !void {
        if (tokens.len == 0) return;
        if (self.weights.mtp == null or self.mtp_qsa_state == null) return;
        const cfg = &self.weights.config;
        try self.flushPendingReplay();
        const m_mtp = tokens.len;
        if (m_mtp > self.max_batch) return error.ContextLengthExceeded;
        if (self.mtp_pos + m_mtp > self.scfg.max_seq) return error.ContextLengthExceeded;
        try self.ensureQsaCapacity(self.mtp_pos + m_mtp);

        const row_bytes: u64 = @as(u64, cfg.hcDim()) * @sizeOf(f32);
        const tok_dst = try self.tok_buf.asSliceMut(u32);
        @memcpy(tok_dst[0..m_mtp], tokens);

        var cmd = try self.device.beginCommandBuffer();
        defer cmd.deinit();

        const hid_in: BufferSlice = if (use_last_hyper_tail and m_mtp == 1)
            BufferSlice.whole(self.activeLastHyper())
        else if (!use_last_hyper_tail) blk: {
            const vh = &(self.verify_pre_mixer_hyper orelse return error.InvalidConfig);
            break :blk BufferSlice.at(vh, @as(u64, verify_row_start) * row_bytes);
        } else blk: {
            const vh = &(self.verify_pre_mixer_hyper orelse return error.InvalidConfig);
            const prefix_rows = m_mtp - 1;
            try cmd.encodeBlitCopy(
                vh,
                @as(u64, verify_row_start) * row_bytes,
                &self.mtp_in_hyper.?,
                0,
                @as(u64, prefix_rows) * row_bytes,
            );
            try cmd.encodeBlitCopy(
                self.activeLastHyper(),
                0,
                &self.mtp_in_hyper.?,
                @as(u64, prefix_rows) * row_bytes,
                row_bytes,
            );
            break :blk BufferSlice.whole(&self.mtp_in_hyper.?);
        };

        {
            var enc = try cmd.beginComputeEncoderConcurrent();
            errdefer enc.end();
            try self.encodeMtpPrefixAndLayer(&enc, hid_in, m_mtp, self.mtp_pos);
            enc.end();
        }

        try cmd.encodeBlitCopy(&self.hyper_buf, @as(u64, m_mtp - 1) * row_bytes, &self.mtp_prev_hyper.?, 0, row_bytes);
        _ = try cmd.commitAndWait(null, "qwen4_mtp_ingest_batch");
        self.mtp_pos += m_mtp;
    }

    pub fn mtpIngestVerifiedRow(self: *Qwen4MetalSession, verify_row_idx: usize, next_token_id: u32) !void {
        const tok = [_]u32{next_token_id};
        try self.mtpIngestBatch(verify_row_idx, &tok, false);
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
            else if (vs.ping_pong_multi and seq_len <= 8)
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

        const tok_dst = try self.tok_buf.asSliceMut(u32);
        @memcpy(tok_dst[0..seq_len], tokens);

        if (cfg.has_ple and !ple_preloaded) {
            const hist_len = cfg.ngram_size - 1;
            const emb_dst = (try self.curPleEmb().?.asSliceMut(f32))[0 .. seq_len * cfg.ple_embed_dim];
            self.weights.lookupEngramBatch(tokens, self.ple_prev[0..hist_len], emb_dst);
        }

        const do_mtp_sync = sync_mtp and self.weights.mtp != null and self.mtp_qsa_state != null and
            (self.pos > 0 or seq_len >= 2);

        const main_mrope: MropeSpec = if (mm_opt) |mm| .{
            .pos_thw = mm.pos_thw,
            .interleaved = cfg.mrope_interleaved,
            .section = cfg.mrope_section,
        } else .{};
        const main_rope_pos: usize = if (mm_opt != null)
            self.pos
        else
            qwen38.gdn_cpu.effectiveRopePos(self.pos, self.mrope_pos_offset);

        // 2-CB CPU-GPU encoding overlap for small-M decode & verify (`split_layer = 6`):
        // commits deferred replay + embed + Layers 0..5 immediately so GPU begins running while
        // CPU finishes encoding Layers 6..39 + hc_mixer + lm_head + GPU argmax/top-K!
        const split_layer: usize = if (cfg.num_hidden_layers > 6 and seq_len <= 8 and !do_mtp_sync and next_ple_tokens == null)
            6
        else
            0;

        var cmd1: ?metal.CommandBuffer = null;
        defer if (cmd1) |*c| c.deinit();
        if (split_layer > 0) {
            var c1 = try self.device.beginCommandBuffer();
            errdefer c1.deinit();
            try self.encodePendingReplayBlit(&c1);
            var enc = try c1.beginComputeEncoderConcurrent();
            errdefer enc.end();
            try self.encodePendingReplayCompute(&enc);
            if (mm_opt) |mm| {
                try self.qwen4_kernels.encodeEmbedTileMultimodal(
                    &enc,
                    BufferSlice.whole(&self.tok_buf),
                    mm.img_slots,
                    mm.img_embeds,
                    BufferSlice.whole(&self.weights.embed_tokens.weight),
                    BufferSlice.whole(&self.weights.embed_tokens.scales),
                    BufferSlice.whole(&self.weights.embed_tokens.biases),
                    BufferSlice.whole(&self.hyper_buf),
                    seq_len,
                    d,
                    hc,
                );
            } else {
                try self.qwen4_kernels.encodeEmbedTile(
                    &enc,
                    BufferSlice.whole(&self.tok_buf),
                    BufferSlice.whole(&self.weights.embed_tokens.weight),
                    BufferSlice.whole(&self.weights.embed_tokens.scales),
                    BufferSlice.whole(&self.weights.embed_tokens.biases),
                    BufferSlice.whole(&self.hyper_buf),
                    seq_len,
                    d,
                    hc,
                );
            }
            enc.memoryBarrier();
            self.finishPendingReplayStateSwap();
            for (0..split_layer) |li| {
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
                );
            }
            enc.end();
            try c1.commit();
            cmd1 = c1;
        }

        var cmd = try self.device.beginCommandBuffer();
        defer cmd.deinit();

        if (split_layer == 0) {
            try self.encodePendingReplayBlit(&cmd);
        }

        if (do_mtp_sync and self.pos > 0) {
            try cmd.encodeBlitCopy(self.activeLastHyper(), 0, &self.mtp_prev_hyper.?, 0, row_bytes);
        }

        {
            var enc = try cmd.beginComputeEncoderConcurrent();
            errdefer enc.end();

            if (split_layer == 0) {
                try self.encodePendingReplayCompute(&enc);

                // 1. Embedding lookup (text or multimodal visual injection) tiled across `hc_count` streams
                if (use_f16_hyper) {
                    if (mm_opt) |mm| {
                        try self.qwen4_kernels.encodeEmbedTileMultimodalF16(
                            &enc,
                            BufferSlice.whole(&self.tok_buf),
                            mm.img_slots,
                            mm.img_embeds,
                            BufferSlice.whole(&self.weights.embed_tokens.weight),
                            BufferSlice.whole(&self.weights.embed_tokens.scales),
                            BufferSlice.whole(&self.weights.embed_tokens.biases),
                            BufferSlice.whole(&self.hyper_buf),
                            seq_len,
                            d,
                            hc,
                        );
                    } else {
                        try self.qwen4_kernels.encodeEmbedTileF16(
                            &enc,
                            BufferSlice.whole(&self.tok_buf),
                            BufferSlice.whole(&self.weights.embed_tokens.weight),
                            BufferSlice.whole(&self.weights.embed_tokens.scales),
                            BufferSlice.whole(&self.weights.embed_tokens.biases),
                            BufferSlice.whole(&self.hyper_buf),
                            seq_len,
                            d,
                            hc,
                        );
                    }
                } else if (mm_opt) |mm| {
                    try self.qwen4_kernels.encodeEmbedTileMultimodal(
                        &enc,
                        BufferSlice.whole(&self.tok_buf),
                        mm.img_slots,
                        mm.img_embeds,
                        BufferSlice.whole(&self.weights.embed_tokens.weight),
                        BufferSlice.whole(&self.weights.embed_tokens.scales),
                        BufferSlice.whole(&self.weights.embed_tokens.biases),
                        BufferSlice.whole(&self.hyper_buf),
                        seq_len,
                        d,
                        hc,
                    );
                } else {
                    try self.qwen4_kernels.encodeEmbedTile(
                        &enc,
                        BufferSlice.whole(&self.tok_buf),
                        BufferSlice.whole(&self.weights.embed_tokens.weight),
                        BufferSlice.whole(&self.weights.embed_tokens.scales),
                        BufferSlice.whole(&self.weights.embed_tokens.biases),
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
            for (split_layer..cfg.num_hidden_layers) |li| {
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
                );
            }

            if (use_f16_hyper) {
                // Convert final FP16 hyper row -> FP32 `last_pre_mixer_hyper` (for final hc_mixer, MTP & checkpoints!)
                const last_f16 = BufferSlice.at(&self.hyper_buf, @as(u64, seq_len - 1) * row_bytes_f16);
                try self.qwen4_kernels.encodeF16ToF32(&enc, last_f16, BufferSlice.whole(&self.last_pre_mixer_hyper), hc_dim);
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
            }

            // 3. Final hyper-connection mixer + optional final-layer tap + LM head + optional GPU argmax/top-K
            const needs_final_tap = self.needsFinalLayerTap();
            if (compute_logits) {
                const lm = &(self.weights.lm_head orelse return error.InvalidConfig);
                if (all_logits) {
                    try self.encodeHcForward(&enc, &self.weights.hc_mixer, seq_len, false);
                    if (needs_final_tap) try self.encodeFinalLayerTapIfNeeded(&enc, seq_len);
                    try self.encodeHint8Linear(&enc, lm, BufferSlice.whole(&self.mixed_buf), BufferSlice.whole(&self.verify_logits_buf.?), seq_len);
                    switch (post_op) {
                        .none => {},
                        .argmax => {
                            enc.memoryBarrier();
                            try self.qwen4_kernels.encodeArgmaxF32(
                                &enc,
                                BufferSlice.whole(&self.verify_logits_buf.?),
                                BufferSlice.whole(&self.argmax_buf),
                                cfg.vocab_size,
                                seq_len,
                            );
                        },
                        .topk => |tk| {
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
                    }
                } else {
                    if (needs_final_tap) {
                        try self.encodeHcForward(&enc, &self.weights.hc_mixer, seq_len, use_f16_hyper);
                        try self.encodeFinalLayerTapIfNeeded(&enc, seq_len);
                        const last_mixed = BufferSlice.at(&self.mixed_buf, @as(u64, seq_len - 1) * @as(u64, d) * @sizeOf(f32));
                        try self.encodeHint8Linear(&enc, lm, last_mixed, BufferSlice.whole(&self.logits_buf), 1);
                    } else if (use_f16_hyper) {
                        try self.encodeHcForwardAt(&enc, &self.weights.hc_mixer, BufferSlice.whole(&self.last_pre_mixer_hyper), 1, false);
                        try self.encodeHint8Linear(&enc, lm, BufferSlice.whole(&self.mixed_buf), BufferSlice.whole(&self.logits_buf), 1);
                    } else {
                        const last_hyper = BufferSlice.at(&self.hyper_buf, @as(u64, seq_len - 1) * row_bytes);
                        try self.encodeHcForwardAt(&enc, &self.weights.hc_mixer, last_hyper, 1, false);
                        try self.encodeHint8Linear(&enc, lm, BufferSlice.whole(&self.mixed_buf), BufferSlice.whole(&self.logits_buf), 1);
                    }
                }
            } else if (needs_final_tap) {
                try self.encodeHcForward(&enc, &self.weights.hc_mixer, seq_len, use_f16_hyper);
                try self.encodeFinalLayerTapIfNeeded(&enc, seq_len);
            }

            enc.end();
        }

        if (!use_f16_hyper) {
            try cmd.encodeBlitCopy(&self.hyper_buf, @as(u64, seq_len - 1) * row_bytes, &self.last_pre_mixer_hyper, 0, row_bytes);
            if (all_logits) {
                if (self.verify_pre_mixer_hyper) |*vh| {
                    try cmd.encodeBlitCopy(&self.hyper_buf, 0, vh, 0, @as(u64, seq_len) * row_bytes);
                }
            }
        }

        // 4. Batched 1-layer MTP prompt context sync
        if (do_mtp_sync) {
            const mtp = &self.weights.mtp.?;
            const qsa_st = &self.mtp_qsa_state.?;
            const m_mtp: usize = if (self.pos == 0) seq_len - 1 else seq_len;
            const tok_slice = if (self.pos == 0)
                BufferSlice.at(&self.tok_buf, @sizeOf(u32))
            else
                BufferSlice.whole(&self.tok_buf);
            if (use_f16_hyper) {
                if (self.pos > 0) {
                    try cmd.encodeBlitCopy(&self.mtp_prev_hyper.?, 0, &self.mtp_in_hyper.?, 0, row_bytes);
                }
            } else if (self.pos == 0) {
                try cmd.encodeBlitCopy(&self.hyper_buf, 0, &self.mtp_in_hyper.?, 0, @as(u64, m_mtp) * row_bytes);
            } else {
                try cmd.encodeBlitCopy(&self.mtp_prev_hyper.?, 0, &self.mtp_in_hyper.?, 0, row_bytes);
                if (seq_len > 1) {
                    try cmd.encodeBlitCopy(&self.hyper_buf, 0, &self.mtp_in_hyper.?, row_bytes, @as(u64, seq_len - 1) * row_bytes);
                }
            }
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

            var enc = try cmd.beginComputeEncoderConcurrent();
            errdefer enc.end();

            if (mm_opt) |mm| {
                if (mm.mtp_img_slots) |mslots| {
                    try self.qwen4_kernels.encodeEmbedTileMultimodal(
                        &enc,
                        tok_slice,
                        mslots,
                        mm.img_embeds,
                        BufferSlice.whole(&self.weights.embed_tokens.weight),
                        BufferSlice.whole(&self.weights.embed_tokens.scales),
                        BufferSlice.whole(&self.weights.embed_tokens.biases),
                        BufferSlice.whole(&self.mtp_emb_buf.?),
                        m_mtp,
                        d,
                        1,
                    );
                } else {
                    try self.qwen4_kernels.encodeEmbedTile(
                        &enc,
                        tok_slice,
                        BufferSlice.whole(&self.weights.embed_tokens.weight),
                        BufferSlice.whole(&self.weights.embed_tokens.scales),
                        BufferSlice.whole(&self.weights.embed_tokens.biases),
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
                    BufferSlice.whole(&self.weights.embed_tokens.weight),
                    BufferSlice.whole(&self.weights.embed_tokens.scales),
                    BufferSlice.whole(&self.weights.embed_tokens.biases),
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
            try self.encodeHint8Linear(&enc, &mtp.fc_embedding, BufferSlice.whole(&self.mtp_norm_emb.?), BufferSlice.whole(&self.mtp_fc_emb.?), m_mtp);
            enc.memoryBarrier();
            try self.encodeHint8Linear(&enc, &mtp.fc_hidden, BufferSlice.whole(&self.hc_normed), BufferSlice.whole(&self.mtp_fc_hid.?), m_mtp * hc);
            enc.memoryBarrier();
            try self.qwen4_kernels.encodeMtpCombine(
                &enc,
                BufferSlice.whole(&self.mtp_fc_hid.?),
                BufferSlice.whole(&self.mtp_fc_emb.?),
                BufferSlice.whole(&self.hyper_buf),
                m_mtp,
                d,
                hc,
            );
            enc.memoryBarrier();

            var st_union = LayerState{ .full_attention = qsa_st.* };
            try self.encodeDecoderLayer(&enc, &mtp.layer, &st_union, null, m_mtp, mtp_pos_start, mtp_rope_pos, mtp_mrope, null, .none, false);
            qsa_st.* = st_union.full_attention;
            enc.end();
            self.mtp_pos = mtp_pos_start + m_mtp;
        }

        // Async double-buffered Engram CPU/GPU overlap: commit GPU chunk now, prefetch next chunk's Engram rows on CPU!
        try cmd.commit();
        if (cfg.has_ple) {
            if (next_ple_tokens) |ntoks| {
                const hist_len = cfg.ngram_size - 1;
                const alt_dst = (try self.altPleEmb().?.asSliceMut(f32))[0 .. ntoks.len * cfg.ple_embed_dim];
                self.weights.lookupEngramBatch(ntoks, self.ple_prev[0..hist_len], alt_dst);
                self.ple_emb_idx ^= 1;
            }
        }
        _ = try cmd.wait(null, if (seq_len == 1) "qwen4_decode" else "qwen4_prefill");
        self.last_hyper_override_row0 = false;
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

    inline fn useW8A8Nax(self: *const Qwen4MetalSession, m: usize) bool {
        const small_m_limit: usize = if (self.weights.config.hidden_size >= 512)
            Int8KernelLib.hint8_small_m_route_max
        else
            Int8KernelLib.hint8_small_m_max;
        return m > small_m_limit and self.int8_kernels.hasW8A8Nax();
    }

    fn encodeHint8Prepare(
        self: *const Qwen4MetalSession,
        enc: *ComputeEncoder,
        x: BufferSlice,
        m: usize,
        k: usize,
    ) MetalError!void {
        if (self.useW8A8Nax(m)) {
            try self.int8_kernels.encodeFwhtQuantizeI8B256(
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
            try self.int8_kernels.encodeMatmulI8W8A8HadamardB256(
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
            try self.int8_kernels.encodeGemvHint8PreRotated(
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
        try self.encodeHint8LinearPrepared(enc, w, out, m);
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
        try self.int8_kernels.encodeGemvHint8PreRotated(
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
        if (self.useW8A8Nax(m)) {
            try self.int8_kernels.encodeMatmulI8W8A8HadamardB256Stacked4(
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
            try self.int8_kernels.encodeGemvHint8PreRotatedStacked(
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

        if (!use_f16_hyper and !self.useW8A8Nax(seq_len) and seq_len <= 8 and cfg.hc_lowrank == HINT8_BLOCK_SIZE) {
            // Fused Small-M (M = 2..4) HINT8 HC path for speculative verify (130-TG Split-K, single weight read!)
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

            try self.qwen4_kernels.encodeHcDownActH8SmallM(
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
        const ple_w = &(self.weights.ple orelse return);
        const cfg = &self.weights.config;
        const d = cfg.hidden_size;
        const hc = cfg.hc_count;
        const hc_dim = cfg.hcDim();

        const emb = BufferSlice.whole(self.curPleEmb().?);
        try self.encodeHint8Prepare(enc, emb, seq_len, cfg.ple_embed_dim);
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

        switch (verify_mode) {
            .ping_pong_m2 => {
                try self.qwen4_kernels.encodePleDilatedConv1dAddM2PingPong(
                    enc,
                    BufferSlice.whole(&self.hyper_buf),
                    BufferSlice.whole(&self.ple_gated.?),
                    BufferSlice.whole(&self.ple_conv_in.?),
                    BufferSlice.whole(&ple_w.conv1d_weight),
                    BufferSlice.whole(self.curPleConv().?),
                    BufferSlice.whole(self.altPleConv().?),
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
                    BufferSlice.whole(self.curPleConv().?),
                    BufferSlice.whole(self.altPleConv().?),
                    BufferSlice.whole(&verify_snap.?.capture_ple_conv_in.?),
                    seq_len,
                    hc_dim,
                    cfg.ple_conv_kernel_size,
                    cfg.ngram_size,
                );
            },
            .none => {
                if (use_f16_hyper) {
                    try self.qwen4_kernels.encodePleDilatedConv1dAddF16(
                        enc,
                        BufferSlice.whole(&self.hyper_buf),
                        BufferSlice.whole(&self.ple_gated.?),
                        BufferSlice.whole(&self.ple_conv_in.?),
                        BufferSlice.whole(&ple_w.conv1d_weight),
                        BufferSlice.whole(self.curPleConv().?),
                        seq_len,
                        hc_dim,
                        cfg.ple_conv_kernel_size,
                        cfg.ngram_size,
                    );
                } else {
                    try self.qwen4_kernels.encodePleDilatedConv1dAdd(
                        enc,
                        BufferSlice.whole(&self.hyper_buf),
                        BufferSlice.whole(&self.ple_gated.?),
                        BufferSlice.whole(&self.ple_conv_in.?),
                        BufferSlice.whole(&ple_w.conv1d_weight),
                        BufferSlice.whole(self.curPleConv().?),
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
    ) MetalError!void {
        const cfg = &self.weights.config;
        const d = cfg.hidden_size;
        const hc = cfg.hc_count;

        // 1. Attention hyper-connection
        try self.encodeHcForward(enc, &lw.attn_hc, seq_len, use_f16_hyper);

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
        switch (lw.attn) {
            .linear_attention => |*gw| {
                const gs = &st.linear_attention;
                try self.encodeHint8Prepare(enc, BufferSlice.whole(&self.mixed_buf), seq_len, d);
                enc.memoryBarrier();
                // Single-dispatch Stacked HINT8 GDN `[qkv; z; b; a]` (kills 3 dispatches + N=32 boundary NAX!)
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
                if (verify_mode == .ping_pong_m2) {
                    if (can_fuse_gdn_hd128) {
                        // Fused Conv1d(K=4)+SiLU + 2-Pass `S_cur` Ping-Pong GDN Step (kills 30 barriers + -120 MB DRAM!)
                        try self.qwen4_kernels.encodeGdnConvStepM2PingPongHd128(
                            enc,
                            BufferSlice.whole(&self.gdn_qkv),
                            BufferSlice.whole(&gw.conv1d_weight),
                            BufferSlice.whole(gs.curConv()),
                            BufferSlice.whole(gs.nextConv1()),
                            BufferSlice.whole(gs.nextConv2()),
                            BufferSlice.whole(&self.gdn_z),
                            BufferSlice.whole(&self.gdn_a),
                            BufferSlice.whole(&self.gdn_b),
                            BufferSlice.whole(&gw.a_log),
                            BufferSlice.whole(&gw.dt_bias),
                            BufferSlice.whole(&gw.norm_weight),
                            BufferSlice.whole(gs.curSsm()),
                            BufferSlice.whole(gs.altSsm()),
                            BufferSlice.whole(&self.gdn_out),
                            cfg.linear_num_key_heads,
                            cfg.linear_num_value_heads,
                            cfg.rms_norm_eps,
                            gate_mode,
                        );
                    } else {
                        try self.qwen4_kernels.encodeGdnConv1dSiluM2PingPong(
                            enc,
                            BufferSlice.whole(&self.gdn_qkv),
                            BufferSlice.whole(&gw.conv1d_weight),
                            BufferSlice.whole(gs.curConv()),
                            BufferSlice.whole(gs.nextConv1()),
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
                            BufferSlice.whole(gs.curSsm()),
                            BufferSlice.whole(gs.altSsm()),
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
                    if (can_fuse_gdn_hd128) {
                        try self.qwen4_kernels.encodeGdnConvStepMultiPingPongHd128(
                            enc,
                            BufferSlice.whole(&self.gdn_qkv),
                            BufferSlice.whole(&gw.conv1d_weight),
                            BufferSlice.whole(gs.curConv()),
                            BufferSlice.whole(gs.nextConv1()),
                            BufferSlice.whole(&self.gdn_z),
                            BufferSlice.whole(&self.gdn_a),
                            BufferSlice.whole(&self.gdn_b),
                            BufferSlice.whole(&gw.a_log),
                            BufferSlice.whole(&gw.dt_bias),
                            BufferSlice.whole(&gw.norm_weight),
                            BufferSlice.whole(gs.curSsm()),
                            BufferSlice.whole(gs.altSsm()),
                            BufferSlice.whole(&self.gdn_out),
                            BufferSlice.whole(&vs.capture_qkv_in[gi]),
                            BufferSlice.whole(&vs.capture_sk[gi]),
                            BufferSlice.whole(&vs.capture_delta[gi]),
                            BufferSlice.whole(&vs.capture_decay[gi]),
                            seq_len,
                            cfg.linear_num_key_heads,
                            cfg.linear_num_value_heads,
                            cfg.rms_norm_eps,
                            gate_mode,
                        );
                    } else {
                        try self.qwen4_kernels.encodeGdnConv1dSiluMultiPingPong(
                            enc,
                            BufferSlice.whole(&self.gdn_qkv),
                            BufferSlice.whole(&gw.conv1d_weight),
                            BufferSlice.whole(gs.curConv()),
                            BufferSlice.whole(gs.nextConv1()),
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
                            BufferSlice.whole(gs.curSsm()),
                            BufferSlice.whole(gs.altSsm()),
                            BufferSlice.whole(&self.gdn_out),
                            BufferSlice.whole(&vs.capture_sk[gi]),
                            BufferSlice.whole(&vs.capture_delta[gi]),
                            BufferSlice.whole(&vs.capture_decay[gi]),
                            seq_len,
                            cfg.linear_num_key_heads,
                            cfg.linear_num_value_heads,
                            cfg.linear_key_head_dim,
                            cfg.linear_value_head_dim,
                            cfg.rms_norm_eps,
                            gate_mode,
                        );
                    }
                } else if (seq_len == 1 and can_fuse_gdn_hd128) {
                    // Fused M=1 Conv1d(K=4)+SiLU + GDN Step (race-free curConv -> nextConv1, kills 30 barriers!)
                    try self.qwen4_kernels.encodeGdnConvStepM1Hd128(
                        enc,
                        BufferSlice.whole(&self.gdn_qkv),
                        BufferSlice.whole(&gw.conv1d_weight),
                        BufferSlice.whole(gs.curConv()),
                        BufferSlice.whole(gs.nextConv1()),
                        BufferSlice.whole(&self.gdn_z),
                        BufferSlice.whole(&self.gdn_a),
                        BufferSlice.whole(&self.gdn_b),
                        BufferSlice.whole(&gw.a_log),
                        BufferSlice.whole(&gw.dt_bias),
                        BufferSlice.whole(&gw.norm_weight),
                        BufferSlice.whole(gs.curSsm()),
                        BufferSlice.whole(&self.gdn_out),
                        cfg.linear_num_key_heads,
                        cfg.linear_num_value_heads,
                        cfg.rms_norm_eps,
                        gate_mode,
                    );
                    gs.conv_active = (gs.conv_active + 1) % 3;
                } else {
                    if (seq_len >= 16) {
                        try self.qwen4_kernels.encodeGdnConv1dSiluPrefill(
                            enc,
                            BufferSlice.whole(&self.gdn_qkv),
                            BufferSlice.whole(&gw.conv1d_weight),
                            BufferSlice.whole(gs.curConv()),
                            BufferSlice.whole(&self.gdn_qkv_conv),
                            seq_len,
                            cfg.gdnConvDim(),
                            cfg.linear_conv_kernel_dim,
                        );
                    } else {
                        try self.qwen38_kernels.encodeGdnConv1dSilu(
                            enc,
                            BufferSlice.whole(&self.gdn_qkv),
                            BufferSlice.whole(&gw.conv1d_weight),
                            BufferSlice.whole(gs.curConv()),
                            BufferSlice.whole(&self.gdn_qkv_conv),
                            seq_len,
                            cfg.gdnConvDim(),
                            cfg.linear_conv_kernel_dim,
                        );
                    }
                    enc.memoryBarrier();

                    const use_wy64 = self.scfg.use_wy64_prefill and seq_len >= 16 and
                        cfg.linear_key_head_dim == 128 and cfg.linear_value_head_dim == 128;
                    if (use_wy64) {
                        try self.fast_kernels.encodeGdnPrefillWy64Hd128F32WithGate(
                            enc,
                            BufferSlice.whole(&self.gdn_qkv_conv),
                            BufferSlice.whole(&self.gdn_z),
                            BufferSlice.whole(&self.gdn_a),
                            BufferSlice.whole(&self.gdn_b),
                            BufferSlice.whole(&gw.a_log),
                            BufferSlice.whole(&gw.dt_bias),
                            BufferSlice.whole(&gw.norm_weight),
                            BufferSlice.whole(gs.curSsm()),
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
                            BufferSlice.whole(gs.curSsm()),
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
                enc.memoryBarrier();

                try self.encodeOutProjAndHcInject(enc, BufferSlice.whole(&self.gdn_out), &gw.out_proj, seq_len, use_f16_hyper);
            },
            .full_attention => |*aw| {
                const qs = &st.full_attention;
                const kv_len = pos_offset + seq_len;

                try self.encodeHint8Prepare(enc, BufferSlice.whole(&self.mixed_buf), seq_len, d);
                enc.memoryBarrier();
                // Single-dispatch Stacked HINT8 QSA `[q; k; v; idx_qk]` (kills 3 dispatches/layer!)
                try self.encodeHint8StackedPrepared(
                    enc,
                    &aw.qkv_idx_bank,
                    BufferSlice.whole(&self.q_gate_buf),
                    BufferSlice.whole(&self.k_buf),
                    BufferSlice.whole(&self.v_buf),
                    BufferSlice.whole(&self.idx_qk_buf),
                    seq_len,
                );
                enc.memoryBarrier();

                // Q/K RMSNorm + 3D Interleaved M-RoPE + Indexer Q/K prep (all concurrent!)
                try self.qwen4_kernels.encodeQsaPrepQ(
                    enc,
                    BufferSlice.whole(&self.q_gate_buf),
                    BufferSlice.whole(&aw.q_norm),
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
                try self.qwen4_kernels.encodeQsaPrepK(
                    enc,
                    BufferSlice.whole(&self.k_buf),
                    BufferSlice.whole(&aw.k_norm),
                    seq_len,
                    cfg.num_key_value_heads,
                    cfg.head_dim,
                    cfg.rotaryDim(),
                    rope_pos_offset,
                    cfg.rope_theta,
                    cfg.rms_norm_eps,
                    mrope,
                );
                try self.qwen4_kernels.encodeQsaIndexerPrep(
                    enc,
                    BufferSlice.whole(&self.idx_qk_buf),
                    BufferSlice.whole(&aw.indexer_q_norm),
                    BufferSlice.whole(&self.idx_q_buf),
                    BufferSlice.whole(&qs.idx_raw_k),
                    seq_len,
                    cfg.indexer_n_heads,
                    cfg.indexer_head_dim,
                    cfg.rotaryDim(),
                    pos_offset,
                    rope_pos_offset,
                    cfg.rope_theta,
                    cfg.rms_norm_eps,
                    mrope,
                );
                enc.memoryBarrier();

                // Append K/V to cache (Group-64 f16 scales for i8!) + compress newly completed QSA indexer blocks concurrently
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

                const first_blk = pos_offset / cfg.indexer_compress_ratio;
                const end_blk = kv_len / cfg.indexer_compress_ratio;
                const num_new_blks = if (end_blk > first_blk) end_blk - first_blk else 0;
                if (num_new_blks > 0) {
                    try self.qwen4_kernels.encodeQsaUpdateBlockKeys(
                        enc,
                        BufferSlice.whole(&qs.idx_raw_k),
                        BufferSlice.whole(&aw.indexer_k_norm),
                        BufferSlice.whole(&qs.idx_block_k),
                        cfg.indexer_head_dim,
                        cfg.rotaryDim(),
                        cfg.indexer_compress_ratio,
                        first_blk,
                        num_new_blks,
                        cfg.rope_theta,
                        cfg.rms_norm_eps,
                    );
                }
                enc.memoryBarrier();

                const use_qsa_sparse = kv_len > cfg.indexer_budget;
                if (use_qsa_sparse) {
                    try self.qwen4_kernels.encodeQsaScoreAndSelect(
                        enc,
                        BufferSlice.whole(&self.idx_q_buf),
                        BufferSlice.whole(&qs.idx_block_k),
                        BufferSlice.whole(&self.idx_scores_buf),
                        BufferSlice.whole(&self.idx_sel_buf),
                        BufferSlice.whole(&self.idx_num_sel_buf),
                        seq_len,
                        cfg.indexer_n_heads,
                        cfg.indexer_head_dim,
                        cfg.indexer_compress_ratio,
                        cfg.indexerBlockTopK(),
                        pos_offset,
                        kv_len,
                    );
                    enc.memoryBarrier();

                    const max_sel = cfg.indexerBlockTopK() + 1;
                    const qsa_bq = Qwen4KernelLib.qsaBatchedQFactor(cfg.num_attention_heads, cfg.num_key_value_heads);
                    if (seq_len > 8 and self.qwen4_kernels.canUseQsaSdpaPrefillGqaNaxBq4(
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
                    } else if (seq_len > 8 and self.qwen4_kernels.canUseQsaSdpaPrefillGqaNax(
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
                    } else {
                        const splits: usize = if (seq_len <= 8) QSA_DECODE_SPLITS else 1;
                        try self.qwen4_kernels.encodeQsaSdpaSplitK(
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
                    }
                } else if (seq_len > 8) {
                    if (self.qwen4_kernels.canUseQsaSdpaDensePrefillGqaNax(
                        cfg.num_attention_heads,
                        cfg.num_key_value_heads,
                        cfg.head_dim,
                        qs.kv_precision == .i8,
                    )) {
                        const qsa_bq = Qwen4KernelLib.qsaBatchedQFactor(cfg.num_attention_heads, cfg.num_key_value_heads);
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
                    const splits: usize = if (total_blks >= 16) QSA_DECODE_SPLITS else if (total_blks >= 4) 4 else 1;
                    if (qs.kv_precision == .i8) {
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
                            splits,
                        );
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
                enc.memoryBarrier();

                if (!use_f16_hyper and !self.useW8A8Nax(seq_len) and seq_len <= 8 and (cfg.qDim() % HINT8_BLOCK_SIZE) == 0) {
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
            },
        }

        // 3. MoE hyper-connection + Sparse MoE + Shared Expert -> inject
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

            // Wave 2: Overlap 1-TG TopK selection with 64-TG shared expert SwiGLU (uses all 39 idle cores!)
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
            try self.int8_kernels.encodeGemvHint8PreRotatedSwiGlu(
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

            // Wave 3: Routed experts gate+up+SiLU (HINT8) || rotate shared expert activation concurrently!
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

            // Wave 4: Rotate routed intermediate activations
            try self.int8_kernels.encodeRotateHint8B256(
                enc,
                BufferSlice.whole(&self.moe_act),
                BufferSlice.whole(&self.moe_act_rot),
                cfg.num_experts_per_tok,
                cfg.moe_intermediate_size,
                HINT8_SEED,
            );
            enc.memoryBarrier();

            // Wave 5: Fused HINT8 routed down + HINT8 shared down + HC inject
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
            // Wave 1: Overlap input rotation with single-read BF16 router projection
            try self.int8_kernels.encodeRotateHint8B256(enc, BufferSlice.whole(&self.mixed_buf), BufferSlice.whole(&self.x_rot_buf), seq_len, d, HINT8_SEED);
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

            // Wave 2: Overlap 1-TG parallel TopK+Dedup with specialized Small-M shared expert SwiGLU!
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
            try self.qwen4_kernels.encodeSharedSwiGluSmallMH8(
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

            // Wave 3: Deduplicated HINT8 routed gate+up+SiLU || rotate shared expert activation concurrently!
            try self.qwen4_kernels.encodeMoeGateUpSiluDedupH8(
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

            // Wave 4: Rotate routed intermediate activations
            try self.int8_kernels.encodeRotateHint8B256(
                enc,
                BufferSlice.whole(&self.moe_act),
                BufferSlice.whole(&self.moe_act_rot),
                seq_len * cfg.num_experts_per_tok,
                cfg.moe_intermediate_size,
                HINT8_SEED,
            );
            enc.memoryBarrier();

            try self.qwen4_kernels.encodeMoeDownInjectDedupH8(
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
            enc.memoryBarrier();
            return;
        }

        // Prefill MoE (M >= 9): native int8xint8->int32 W8A8 NAX Grouped MoE on Apple10+, or HINT8 fallback
        if (self.qwen4_kernels.has_nax and self.int8_kernels.hasW8A8Nax()) {
            try self.int8_kernels.encodeFwhtQuantizeI8B256(
                enc,
                BufferSlice.whole(&self.mixed_buf),
                BufferSlice.whole(&self.x_i8_buf),
                BufferSlice.whole(&self.x_scales_buf),
                seq_len,
                d,
                HINT8_SEED,
            );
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

            // Bucket-sort routed slots (+ flattened tile worklist) || Single-dispatch Stacked Shared `[gate; up]`!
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
            try self.int8_kernels.encodeMatmulI8W8A8HadamardB256Stacked4(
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
            enc.memoryBarrier();

            // Gather expert-sorted x_i8 || Fused SiLU*up + FWHT + i8 quantize for shared expert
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
            try self.int8_kernels.encodeSiluMulFwhtI8B256(
                enc,
                BufferSlice.whole(&self.moe_sh_act),
                BufferSlice.whole(&self.moe_sh_up_tmp),
                BufferSlice.whole(&self.moe_sh_act_i8),
                BufferSlice.whole(&self.moe_sh_act_scales),
                seq_len,
                cfg.shared_expert_intermediate_size,
                HINT8_SEED,
            );
            enc.memoryBarrier();

            // Worklist-balanced Fused Grouped W8A8 NAX routed gate+up+SiLU+FWHT-256+i8 || W8A8 NAX shared expert down
            const use_fused_moe_gu_fwht = self.qwen4_kernels.moe_grouped_gate_up_silu_fwht_i8_w8a8_nax != null and
                (cfg.moe_intermediate_size % HINT8_BLOCK_SIZE) == 0;
            if (use_fused_moe_gu_fwht) {
                try self.qwen4_kernels.encodeMoeGroupedGateUpSiluFwhtI8W8A8Nax(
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
                try self.qwen4_kernels.encodeMoeGroupedGateUpSiluW8A8Nax(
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
            try self.int8_kernels.encodeMatmulI8W8A8HadamardB256(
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
            enc.memoryBarrier();

            if (!use_fused_moe_gu_fwht) {
                // FWHT + INT8 quantize sorted routed activations
                try self.int8_kernels.encodeFwhtQuantizeI8B256(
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

            // Worklist-balanced Grouped W8A8 NAX routed down -> FP16 `moe_sorted_down`!
            try self.qwen4_kernels.encodeMoeGroupedDownW8A8Nax(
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
            enc.memoryBarrier();
        } else {
            // Non-NAX HINT8 grouped prefill fallback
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
            try self.int8_kernels.encodeGemvHint8PreRotatedSwiGlu(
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
            try self.int8_kernels.encodeGemvHint8PreRotated(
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
};
