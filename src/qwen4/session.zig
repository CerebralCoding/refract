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
const MetalError = core.MetalError;
const Qwen4Config = config_mod.Qwen4Config;
const Qwen4KernelLib = metal_kernels.Qwen4KernelLib;
const Qwen4MetalWeights = metal_weights.Qwen4MetalWeights;
const MetalLayerWeights = metal_weights.MetalLayerWeights;
const MetalHcWeights = metal_weights.MetalHcWeights;
const MetalAffineG64Weight = metal_weights.MetalAffineG64Weight;
const Qwen38KernelLib = qwen38.Qwen38KernelLib;
const Qwen38FastKernelLib = qwen38.Qwen38FastKernelLib;

pub const DEFAULT_PREFILL_CHUNK: usize = 1024;
pub const MAX_PREFIX_CHECKPOINTS: usize = 4;
const QSA_DECODE_SPLITS: usize = 8;

pub const Qwen4SessionConfig = struct {
    max_seq: usize = 32768,
    max_prefill_chunk: usize = DEFAULT_PREFILL_CHUNK,
    max_verify_tokens: usize = 8,
    kv_precision: KvPrecision = .i8,
    use_wy64_prefill: bool = true,
};

const GdnLayerState = struct {
    conv_state: Buffer, // [(K-1), conv_dim] f32
    ssm_state: Buffer, // [n_v, dk, dv] f32

    fn init(device: *Device, cfg: *const Qwen4Config) MetalError!GdnLayerState {
        var cs = try device.allocShared(cfg.linear_conv_kernel_dim * cfg.gdnConvDim() * @sizeOf(f32));
        errdefer cs.deinit();
        const ss = try device.allocShared(cfg.linear_num_value_heads * cfg.linear_key_head_dim * cfg.linear_value_head_dim * @sizeOf(f32));
        return .{ .conv_state = cs, .ssm_state = ss };
    }

    fn deinit(self: *GdnLayerState) void {
        self.ssm_state.deinit();
        self.conv_state.deinit();
    }
};

const QsaLayerState = struct {
    kv_precision: KvPrecision,
    padded_seq: usize,
    max_blocks: usize,
    k_cache: Buffer, // [n_kv, padded_seq, hd] f32 or i8
    v_cache: Buffer,
    k_scales: ?Buffer = null, // [n_kv, padded_seq] f32 (i8 only)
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
            ks = try device.allocPrivate(cfg.num_key_value_heads * padded_seq * @sizeOf(f32));
            vs = try device.allocPrivate(cfg.num_key_value_heads * padded_seq * @sizeOf(f32));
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
    saved_conv: []Buffer,
    saved_ssm: []Buffer,
    capture_qkv_in: []Buffer, // [max_verify, conv_dim] f32
    capture_qkv_conv: []Buffer, // [max_verify, conv_dim] f32
    capture_a: []Buffer, // [max_verify, n_v] f32
    capture_b: []Buffer, // [max_verify, n_v] f32
    saved_ple_conv: ?Buffer = null,
    capture_ple_conv_in: ?Buffer = null,
    saved_ple_prev: [config_mod.MAX_NGRAM_SIZE]u32 = @splat(0),
    verify_tokens: [16]u32 = @splat(0),
    saved_pos: usize = 0,
    last_verify_m: usize = 0,
    valid: bool = false,
    needs_gpu_copy: bool = false,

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

        const saved_conv = try allocator.alloc(Buffer, num_gdn);
        errdefer allocator.free(saved_conv);
        const saved_ssm = try allocator.alloc(Buffer, num_gdn);
        errdefer allocator.free(saved_ssm);
        const cap_qkv_in = try allocator.alloc(Buffer, num_gdn);
        errdefer allocator.free(cap_qkv_in);
        const cap_qkv = try allocator.alloc(Buffer, num_gdn);
        errdefer allocator.free(cap_qkv);
        const cap_a = try allocator.alloc(Buffer, num_gdn);
        errdefer allocator.free(cap_a);
        const cap_b = try allocator.alloc(Buffer, num_gdn);
        errdefer allocator.free(cap_b);

        var built: usize = 0;
        errdefer {
            for (0..built) |i| {
                cap_b[i].deinit();
                cap_a[i].deinit();
                cap_qkv[i].deinit();
                cap_qkv_in[i].deinit();
                saved_ssm[i].deinit();
                saved_conv[i].deinit();
            }
        }

        const conv_bytes = cfg.linear_conv_kernel_dim * cfg.gdnConvDim() * @sizeOf(f32);
        const ssm_bytes = cfg.linear_num_value_heads * cfg.linear_key_head_dim * cfg.linear_value_head_dim * @sizeOf(f32);
        const qkv_bytes = max_verify * cfg.gdnConvDim() * @sizeOf(f32);
        const ab_bytes = max_verify * cfg.linear_num_value_heads * @sizeOf(f32);

        for (0..num_gdn) |i| {
            saved_conv[i] = try device.allocPrivate(conv_bytes);
            errdefer saved_conv[i].deinit();
            saved_ssm[i] = try device.allocPrivate(ssm_bytes);
            errdefer saved_ssm[i].deinit();
            cap_qkv_in[i] = try device.allocPrivate(qkv_bytes);
            errdefer cap_qkv_in[i].deinit();
            cap_qkv[i] = try device.allocPrivate(qkv_bytes);
            errdefer cap_qkv[i].deinit();
            cap_a[i] = try device.allocPrivate(ab_bytes);
            errdefer cap_a[i].deinit();
            cap_b[i] = try device.allocPrivate(ab_bytes);
            built += 1;
        }

        var saved_ple: ?Buffer = null;
        errdefer if (saved_ple) |*b| b.deinit();
        var cap_ple_in: ?Buffer = null;
        errdefer if (cap_ple_in) |*b| b.deinit();
        if (cfg.has_ple) {
            saved_ple = try device.allocPrivate(cfg.pleConvStateLen() * cfg.hcDim() * @sizeOf(f32));
            cap_ple_in = try device.allocPrivate(max_verify * cfg.hcDim() * @sizeOf(f32));
        }

        return .{
            .allocator = allocator,
            .num_gdn = num_gdn,
            .layer_to_gdn = map,
            .saved_conv = saved_conv,
            .saved_ssm = saved_ssm,
            .capture_qkv_in = cap_qkv_in,
            .capture_qkv_conv = cap_qkv,
            .capture_a = cap_a,
            .capture_b = cap_b,
            .saved_ple_conv = saved_ple,
            .capture_ple_conv_in = cap_ple_in,
        };
    }

    fn deinit(self: *VerifySnapshot) void {
        if (self.capture_ple_conv_in) |*b| b.deinit();
        if (self.saved_ple_conv) |*b| b.deinit();
        for (0..self.num_gdn) |i| {
            self.capture_b[i].deinit();
            self.capture_a[i].deinit();
            self.capture_qkv_conv[i].deinit();
            self.capture_qkv_in[i].deinit();
            self.saved_ssm[i].deinit();
            self.saved_conv[i].deinit();
        }
        self.allocator.free(self.capture_b);
        self.allocator.free(self.capture_a);
        self.allocator.free(self.capture_qkv_conv);
        self.allocator.free(self.capture_qkv_in);
        self.allocator.free(self.saved_ssm);
        self.allocator.free(self.saved_conv);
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

pub const Qwen4MetalSession = struct {
    allocator: std.mem.Allocator,
    device: *Device,
    qwen4_kernels: *const Qwen4KernelLib,
    qwen38_kernels: *const Qwen38KernelLib,
    fast_kernels: Qwen38FastKernelLib,
    weights: *const Qwen4MetalWeights,
    scfg: Qwen4SessionConfig,

    pos: usize = 0,
    mtp_pos: usize = 0,
    ple_prev: [config_mod.MAX_NGRAM_SIZE]u32 = @splat(0),

    layer_states: []LayerState,
    ple_conv_state: ?Buffer = null, // [state_len, hc_dim] f32
    mtp_qsa_state: ?QsaLayerState = null,
    last_pre_mixer_hyper: Buffer, // [hc_dim] f32 (saved before final hc_mixer for MTP)
    verify_pre_mixer_hyper: ?Buffer = null, // [max_verify, hc_dim] f32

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

    // PLE scratch
    ple_emb_buf: ?Buffer = null, // [max_batch, ple_embed_dim] f32 shared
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
    sdpa_partial_out: Buffer, // [max_batch_or_splits, n_heads, hd] f32
    sdpa_partial_ml: Buffer,

    // MoE scratch
    moe_router_logits: Buffer, // [max_batch, num_experts] f32
    moe_topk_idx: Buffer, // [max_batch, top_k] u32
    moe_topk_w: Buffer, // [max_batch, top_k] f32
    moe_sh_gate: Buffer, // [max_batch] f32
    moe_act: Buffer, // [max_batch * top_k, moe_ff] f32
    moe_sh_act: Buffer, // [max_batch, shared_ff] f32
    moe_exp_offsets: Buffer, // [num_experts + 1] u32
    moe_sorted_slots: Buffer, // [max_batch * top_k] u32
    moe_slot_to_sorted: Buffer, // [max_batch * top_k] u32
    moe_sorted_down: Buffer, // [max_batch * top_k, D] f32
    moe_sh_down: Buffer, // [max_batch, D] f32

    // Output logits
    logits_buf: Buffer, // [1, V] f32 shared
    verify_logits_buf: ?Buffer = null, // [max_verify, V] f32 shared

    // Speculative & prefix state
    verify_snap: ?VerifySnapshot = null,
    prefix_ckpts: [MAX_PREFIX_CHECKPOINTS]?PrefixCheckpoint = @splat(null),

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
        const hc_dim = cfg.hcDim();

        var fast_kernels = try Qwen38FastKernelLib.init(device);
        errdefer fast_kernels.deinit();

        const layer_states = try allocator.alloc(LayerState, cfg.num_hidden_layers);
        var built: usize = 0;
        errdefer {
            for (0..built) |i| layer_states[i].deinit();
            allocator.free(layer_states);
        }
        for (0..cfg.num_hidden_layers) |li| {
            layer_states[li] = switch (cfg.layer_types[li]) {
                .linear_attention => .{ .linear_attention = try GdnLayerState.init(device, cfg) },
                .full_attention => .{ .full_attention = try QsaLayerState.init(device, cfg, scfg.max_seq, scfg.kv_precision) },
            };
            built += 1;
        }

        var ple_conv_state: ?Buffer = null;
        errdefer if (ple_conv_state) |*b| b.deinit();
        if (cfg.has_ple) {
            ple_conv_state = try device.allocShared(cfg.pleConvStateLen() * hc_dim * @sizeOf(f32));
        }

        var mtp_qsa_state: ?QsaLayerState = null;
        errdefer if (mtp_qsa_state) |*q| q.deinit();
        if (weights.mtp != null) {
            mtp_qsa_state = try QsaLayerState.init(device, cfg, scfg.max_seq, scfg.kv_precision);
        }

        var last_pre_mixer = try device.allocPrivate(hc_dim * @sizeOf(f32));
        errdefer last_pre_mixer.deinit();

        var tok_buf = try device.allocShared(max_batch * @sizeOf(u32));
        errdefer tok_buf.deinit();
        var hyper_buf = try device.allocPrivate(max_batch * hc_dim * @sizeOf(f32));
        errdefer hyper_buf.deinit();
        var hc_normed = try device.allocPrivate(max_batch * hc_dim * @sizeOf(f32));
        errdefer hc_normed.deinit();
        var hc_down = try device.allocPrivate(max_batch * cfg.hcDownDim() * @sizeOf(f32));
        errdefer hc_down.deinit();
        var hc_low = try device.allocPrivate(max_batch * cfg.hc_lowrank * @sizeOf(f32));
        errdefer hc_low.deinit();
        var hc_inject = try device.allocPrivate(max_batch * cfg.hc_count * @sizeOf(f32));
        errdefer hc_inject.deinit();
        var hc_up = try device.allocPrivate(max_batch * hc_dim * @sizeOf(f32));
        errdefer hc_up.deinit();
        var mixed_buf = try device.allocPrivate(max_batch * d * @sizeOf(f32));
        errdefer mixed_buf.deinit();
        var sub_out = try device.allocPrivate(max_batch * d * @sizeOf(f32));
        errdefer sub_out.deinit();

        var ple_emb_buf: ?Buffer = null;
        errdefer if (ple_emb_buf) |*b| b.deinit();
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
            ple_emb_buf = try device.allocShared(max_batch * cfg.ple_embed_dim * @sizeOf(f32));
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

        const padded_seq = ((scfg.max_seq + 31) / 32) * 32;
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

        const sdpa_slots = @max(max_batch, @max(scfg.max_verify_tokens, @as(usize, 8)) * QSA_DECODE_SPLITS);
        var sdpa_partial_out = try device.allocPrivate(sdpa_slots * cfg.num_attention_heads * cfg.head_dim * @sizeOf(f32));
        errdefer sdpa_partial_out.deinit();
        var sdpa_partial_ml = try device.allocPrivate(sdpa_slots * cfg.num_attention_heads * 2 * @sizeOf(f32));
        errdefer sdpa_partial_ml.deinit();

        var moe_router_logits = try device.allocPrivate(max_batch * cfg.num_experts * @sizeOf(f32));
        errdefer moe_router_logits.deinit();
        var moe_topk_idx = try device.allocPrivate(max_batch * cfg.num_experts_per_tok * @sizeOf(u32));
        errdefer moe_topk_idx.deinit();
        var moe_topk_w = try device.allocPrivate(max_batch * cfg.num_experts_per_tok * @sizeOf(f32));
        errdefer moe_topk_w.deinit();
        var moe_sh_gate = try device.allocPrivate(max_batch * @sizeOf(f32));
        errdefer moe_sh_gate.deinit();
        var moe_act = try device.allocPrivate(max_batch * cfg.num_experts_per_tok * cfg.moe_intermediate_size * @sizeOf(f32));
        errdefer moe_act.deinit();
        var moe_sh_act = try device.allocPrivate(max_batch * cfg.shared_expert_intermediate_size * @sizeOf(f32));
        errdefer moe_sh_act.deinit();
        var moe_exp_offsets = try device.allocPrivate((cfg.num_experts + 1) * @sizeOf(u32));
        errdefer moe_exp_offsets.deinit();
        var moe_sorted_slots = try device.allocPrivate(max_batch * cfg.num_experts_per_tok * @sizeOf(u32));
        errdefer moe_sorted_slots.deinit();
        var moe_slot_to_sorted = try device.allocPrivate(max_batch * cfg.num_experts_per_tok * @sizeOf(u32));
        errdefer moe_slot_to_sorted.deinit();
        var moe_sorted_down = try device.allocPrivate(max_batch * cfg.num_experts_per_tok * d * @sizeOf(f32));
        errdefer moe_sorted_down.deinit();
        var moe_sh_down = try device.allocPrivate(max_batch * d * @sizeOf(f32));
        errdefer moe_sh_down.deinit();

        var logits_buf = try device.allocShared(cfg.vocab_size * @sizeOf(f32));
        errdefer logits_buf.deinit();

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
            .weights = weights,
            .scfg = scfg,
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
            .sdpa_partial_out = sdpa_partial_out,
            .sdpa_partial_ml = sdpa_partial_ml,
            .moe_router_logits = moe_router_logits,
            .moe_topk_idx = moe_topk_idx,
            .moe_topk_w = moe_topk_w,
            .moe_sh_gate = moe_sh_gate,
            .moe_act = moe_act,
            .moe_sh_act = moe_sh_act,
            .moe_exp_offsets = moe_exp_offsets,
            .moe_sorted_slots = moe_sorted_slots,
            .moe_slot_to_sorted = moe_slot_to_sorted,
            .moe_sorted_down = moe_sorted_down,
            .moe_sh_down = moe_sh_down,
            .logits_buf = logits_buf,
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
        for (&self.prefix_ckpts) |*slot| {
            if (slot.*) |*ck| ck.deinit(self.allocator);
        }
        if (self.verify_snap) |*vs| vs.deinit();
        if (self.verify_logits_buf) |*b| b.deinit();
        if (self.verify_pre_mixer_hyper) |*b| b.deinit();
        if (self.mtp_in_hyper) |*b| b.deinit();
        if (self.mtp_prev_hyper) |*b| b.deinit();
        if (self.mtp_fc_hid) |*b| b.deinit();
        if (self.mtp_fc_emb) |*b| b.deinit();
        if (self.mtp_norm_emb) |*b| b.deinit();
        if (self.mtp_emb_buf) |*b| b.deinit();
        self.logits_buf.deinit();
        self.moe_sh_down.deinit();
        self.moe_sorted_down.deinit();
        self.moe_slot_to_sorted.deinit();
        self.moe_sorted_slots.deinit();
        self.moe_exp_offsets.deinit();
        self.moe_sh_act.deinit();
        self.moe_act.deinit();
        self.moe_sh_gate.deinit();
        self.moe_topk_w.deinit();
        self.moe_topk_idx.deinit();
        self.moe_router_logits.deinit();
        self.sdpa_partial_ml.deinit();
        self.sdpa_partial_out.deinit();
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
        if (self.ple_emb_buf) |*b| b.deinit();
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
        if (self.ple_conv_state) |*b| b.deinit();
        for (self.layer_states) |*st| st.deinit();
        self.allocator.free(self.layer_states);
        self.fast_kernels.deinit();
    }

    pub fn reset(self: *Qwen4MetalSession) MetalError!void {
        self.pos = 0;
        self.mtp_pos = 0;
        @memset(&self.ple_prev, self.weights.config.eos_token_id);
        if (self.verify_snap) |*vs| vs.valid = false;

        for (self.layer_states) |*st| {
            switch (st.*) {
                .linear_attention => |*g| {
                    @memset(try g.conv_state.asBytesMut(), 0);
                    @memset(try g.ssm_state.asBytesMut(), 0);
                },
                .full_attention => {},
            }
        }
        if (self.ple_conv_state) |*ps| {
            @memset(try ps.asBytesMut(), 0);
        }
    }

    pub fn prefill(self: *Qwen4MetalSession, tokens: []const u32) ![]const f32 {
        return self.prefillInternal(tokens, false);
    }

    pub fn prefillWithMtp(self: *Qwen4MetalSession, tokens: []const u32) ![]const f32 {
        return self.prefillInternal(tokens, self.weights.mtp != null);
    }

    fn prefillInternal(self: *Qwen4MetalSession, tokens: []const u32, sync_mtp: bool) ![]const f32 {
        if (tokens.len == 0) return error.EmptyPrompt;
        if (self.pos + tokens.len > self.scfg.max_seq) return error.ContextLengthExceeded;

        var off: usize = 0;
        while (off < tokens.len) {
            const chunk_len = @min(self.scfg.max_prefill_chunk, tokens.len - off);
            const is_last = (off + chunk_len == tokens.len);
            try self.runChunkInternal(tokens[off .. off + chunk_len], is_last, false, null, sync_mtp);
            off += chunk_len;
        }
        return (try self.logits_buf.asSliceConst(f32))[0..self.weights.config.vocab_size];
    }

    pub fn decodeStep(self: *Qwen4MetalSession, token_id: u32) ![]const f32 {
        if (self.pos + 1 > self.scfg.max_seq) return error.ContextLengthExceeded;
        const tok = [_]u32{token_id};
        try self.runChunkInternal(&tok, true, false, null, false);
        return (try self.logits_buf.asSliceConst(f32))[0..self.weights.config.vocab_size];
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

    /// Marks the session state for zero-sync fused GPU snapshot at the start of `verifyDraftTokens`.
    pub fn snapshotState(self: *Qwen4MetalSession) !void {
        try self.ensureSpeculativeBuffers();
        const snap = &self.verify_snap.?;
        snap.saved_pos = self.pos;
        snap.saved_ple_prev = self.ple_prev;
        snap.last_verify_m = 0;
        snap.valid = true;
        snap.needs_gpu_copy = true;
    }

    pub fn verifyDraftTokens(self: *Qwen4MetalSession, tokens: []const u32) ![]const f32 {
        if (tokens.len == 0) return error.EmptyPrompt;
        if (tokens.len > self.scfg.max_verify_tokens) return error.ContextLengthExceeded;
        if (self.pos + tokens.len > self.scfg.max_seq) return error.ContextLengthExceeded;
        try self.ensureSpeculativeBuffers();
        const snap = &self.verify_snap.?;
        if (!snap.valid or snap.saved_pos != self.pos) {
            try self.snapshotState();
        }
        @memcpy(snap.verify_tokens[0..tokens.len], tokens);
        try self.runChunkInternal(tokens, true, true, snap, false);
        snap.last_verify_m = tokens.len;
        const total = tokens.len * self.weights.config.vocab_size;
        return (try self.verify_logits_buf.?.asSliceConst(f32))[0..total];
    }

    pub fn restoreStateTo(self: *Qwen4MetalSession, accepted_count: usize) !void {
        const snap = &(self.verify_snap orelse return error.InvalidConfig);
        if (!snap.valid or accepted_count > snap.last_verify_m) return error.ContextLengthExceeded;

        const cfg = &self.weights.config;
        const hc_dim = cfg.hcDim();

        if (accepted_count == snap.last_verify_m and snap.last_verify_m > 0) {
            // Keep the last verified token's pre-mixer hyper in `last_pre_mixer_hyper` (already copied in runChunkInternal!)
            snap.valid = false;
            return;
        }

        // Restore saved GDN & PLE states and fast-replay only the `accepted_count` accepted tokens (zero matmuls!).
        var cmd = try self.device.beginCommandBuffer();
        defer cmd.deinit();

        {
            for (self.layer_states, 0..) |*st, li| {
                if (snap.layer_to_gdn[li]) |gi| {
                    const g = &st.linear_attention;
                    try cmd.encodeBlitCopy(&snap.saved_conv[gi], 0, &g.conv_state, 0, g.conv_state.logical_bytes);
                    try cmd.encodeBlitCopy(&snap.saved_ssm[gi], 0, &g.ssm_state, 0, g.ssm_state.logical_bytes);
                }
            }
            if (self.ple_conv_state) |*ps| {
                if (snap.saved_ple_conv) |*src| {
                    try cmd.encodeBlitCopy(src, 0, ps, 0, ps.logical_bytes);
                }
            }
            // Copy accepted_count-1 pre-mixer hyper into `last_pre_mixer_hyper` for MTP continuity
            if (accepted_count > 0) {
                if (self.verify_pre_mixer_hyper) |*vh| {
                    const row_bytes: u64 = hc_dim * @sizeOf(f32);
                    try cmd.encodeBlitCopy(vh, @as(u64, accepted_count - 1) * row_bytes, &self.last_pre_mixer_hyper, 0, row_bytes);
                }
            }
        }

        if (accepted_count > 0) {
            var enc = try cmd.beginComputeEncoderConcurrent();
            errdefer enc.end();

            // Replay PLE dilated conv1d state across `accepted_count` frames (writing dummy sum into `hyper_buf`)
            if (self.weights.ple) |*ple_w| {
                if (self.ple_conv_state) |*ps| {
                    try self.qwen4_kernels.encodePleDilatedConv1dAdd(
                        &enc,
                        BufferSlice.whole(&self.hyper_buf),
                        BufferSlice.whole(&self.ple_gated.?),
                        BufferSlice.whole(&snap.capture_ple_conv_in.?),
                        BufferSlice.whole(&ple_w.conv1d_weight),
                        BufferSlice.whole(ps),
                        accepted_count,
                        hc_dim,
                        cfg.ple_conv_kernel_size,
                        cfg.ngram_size,
                    );
                }
            }

            // Replay all 30 GDN layers' conv_state & ssm_state across `accepted_count` steps (zero matmuls!)
            for (self.layer_states, 0..) |*st, li| {
                if (snap.layer_to_gdn[li]) |gi| {
                    const g = &st.linear_attention;
                    const gw = &self.weights.layers[li].attn.linear_attention;
                    try self.qwen38_kernels.encodeGdnConv1dSilu(
                        &enc,
                        BufferSlice.whole(&snap.capture_qkv_in[gi]),
                        BufferSlice.whole(&gw.conv1d_weight),
                        BufferSlice.whole(&g.conv_state),
                        BufferSlice.whole(&self.gdn_qkv_conv),
                        accepted_count,
                        cfg.gdnConvDim(),
                        cfg.linear_conv_kernel_dim,
                    );
                    enc.memoryBarrier();
                    try self.qwen38_kernels.encodeGdnReplayState(
                        &enc,
                        BufferSlice.whole(&snap.capture_qkv_conv[gi]),
                        BufferSlice.whole(&snap.capture_a[gi]),
                        BufferSlice.whole(&snap.capture_b[gi]),
                        BufferSlice.whole(&gw.a_log),
                        BufferSlice.whole(&gw.dt_bias),
                        BufferSlice.whole(&g.ssm_state),
                        accepted_count,
                        cfg.linear_num_key_heads,
                        cfg.linear_num_value_heads,
                        cfg.linear_key_head_dim,
                        cfg.linear_value_head_dim,
                        cfg.rms_norm_eps,
                    );
                }
            }
            enc.end();
        }
        _ = try cmd.commitAndWait(null, "qwen4_restore_state");

        // Rewind CPU PLE token history to `saved_pos + accepted_count`
        self.ple_prev = snap.saved_ple_prev;
        if (cfg.has_ple) {
            const hist_len = cfg.ngram_size - 1;
            for (0..accepted_count) |i| {
                for (0..hist_len - 1) |j| self.ple_prev[j] = self.ple_prev[j + 1];
                self.ple_prev[hist_len - 1] = snap.verify_tokens[i];
            }
        }
        self.pos = snap.saved_pos + accepted_count;
        snap.valid = false;
    }

    pub fn savePrefixCheckpoint(self: *Qwen4MetalSession, slot: usize) !void {
        if (slot >= MAX_PREFIX_CHECKPOINTS) return error.InvalidConfig;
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
                try cmd.encodeBlitCopy(&g.conv_state, 0, &ck.saved_conv[gi], 0, g.conv_state.logical_bytes);
                try cmd.encodeBlitCopy(&g.ssm_state, 0, &ck.saved_ssm[gi], 0, g.ssm_state.logical_bytes);
                gi += 1;
            }
        }
        if (self.ple_conv_state) |*ps| {
            if (ck.saved_ple_conv) |*dst| {
                try cmd.encodeBlitCopy(ps, 0, dst, 0, ps.logical_bytes);
            }
        }
        try cmd.encodeBlitCopy(&self.last_pre_mixer_hyper, 0, &ck.saved_last_hyper, 0, self.last_pre_mixer_hyper.logical_bytes);
        _ = try cmd.commitAndWait(null, "qwen4_save_prefix");
        ck.saved_ple_prev = self.ple_prev;
        ck.saved_pos = self.pos;
        ck.saved_mtp_pos = self.mtp_pos;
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
                try cmd.encodeBlitCopy(&ck.saved_conv[gi], 0, &g.conv_state, 0, g.conv_state.logical_bytes);
                try cmd.encodeBlitCopy(&ck.saved_ssm[gi], 0, &g.ssm_state, 0, g.ssm_state.logical_bytes);
                gi += 1;
            }
        }
        if (self.ple_conv_state) |*ps| {
            if (ck.saved_ple_conv) |*src| {
                try cmd.encodeBlitCopy(src, 0, ps, 0, ps.logical_bytes);
            }
        }
        try cmd.encodeBlitCopy(&ck.saved_last_hyper, 0, &self.last_pre_mixer_hyper, 0, self.last_pre_mixer_hyper.logical_bytes);
        _ = try cmd.commitAndWait(null, "qwen4_restore_prefix");
        self.ple_prev = ck.saved_ple_prev;
        self.pos = ck.saved_pos;
        self.mtp_pos = ck.saved_mtp_pos;
        if (self.verify_snap) |*vs| vs.valid = false;
    }

    /// Runs ONE step of Qwen4's 1-layer MTP speculative draft head given the trunk's
    /// `last_pre_mixer_hyper` (`[4, D]`, already resident on GPU!) and `next_token_id`,
    /// returning FP32 draft logits `[vocab_size]`.
    pub fn mtpStepFromLastHidden(self: *Qwen4MetalSession, next_token_id: u32) ![]const f32 {
        return self.mtpIngestAndStep(&.{}, next_token_id);
    }

    /// Fused single-command-buffer MTP catch-up + draft prediction:
    /// Ingests `accepted_drafts` (`verify_pre_mixer_hyper[0..acc]` paired with `accepted_drafts`)
    /// AND predicts the next draft from `(last_pre_mixer_hyper, next_token_id)` in ONE batched GPU pass
    /// (`m_mtp = accepted_drafts.len + 1`), running `lm_head` ONLY on the final row!
    pub fn mtpIngestAndStep(self: *Qwen4MetalSession, accepted_drafts: []const u32, next_token_id: u32) ![]const f32 {
        return self.mtpStepInternal(accepted_drafts, next_token_id, false);
    }

    /// Rewinds MTP's KV/QSA position (for speculative rejection / reset).
    pub fn setMtpPos(self: *Qwen4MetalSession, new_pos: usize) void {
        self.mtp_pos = new_pos;
    }

    /// Runs ONE MTP draft step from the chained `mtp_prev_hyper` (saved at the end of the previous
    /// `mtpIngestAndStep` or `mtpStepChained` in the same command buffer!) so `draft_k = 2..4`
    /// multi-step MTP drafting chains in a single command buffer per step.
    pub fn mtpStepChained(self: *Qwen4MetalSession, next_token_id: u32) ![]const f32 {
        return self.mtpStepInternal(&.{}, next_token_id, true);
    }

    fn mtpStepInternal(
        self: *Qwen4MetalSession,
        accepted_drafts: []const u32,
        next_token_id: u32,
        from_chained: bool,
    ) ![]const f32 {
        const mtp = &(self.weights.mtp orelse return error.InvalidConfig);
        const qsa_st = &(self.mtp_qsa_state orelse return error.InvalidConfig);
        const cfg = &self.weights.config;
        const m_mtp = accepted_drafts.len + 1;
        if (m_mtp > self.max_batch) return error.ContextLengthExceeded;
        if (self.mtp_pos + m_mtp > self.scfg.max_seq) return error.ContextLengthExceeded;

        const d = cfg.hidden_size;
        const hc = cfg.hc_count;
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
            &self.last_pre_mixer_hyper
        else blk: {
            const vh = &(self.verify_pre_mixer_hyper orelse return error.InvalidConfig);
            try cmd.encodeBlitCopy(vh, 0, &self.mtp_in_hyper.?, 0, @as(u64, accepted_drafts.len) * row_bytes);
            try cmd.encodeBlitCopy(&self.last_pre_mixer_hyper, 0, &self.mtp_in_hyper.?, @as(u64, accepted_drafts.len) * row_bytes, row_bytes);
            break :blk &self.mtp_in_hyper.?;
        };

        {
            var enc = try cmd.beginComputeEncoderConcurrent();
            errdefer enc.end();

            // 1. embed(tokens) -> rms_norm(pre_fc_norm_emb) -> fc_embedding -> mtp_fc_emb [m_mtp, D]
            try self.qwen4_kernels.encodeEmbedTileA8G64(
                &enc,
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
                BufferSlice.whole(hid_in_buf),
                BufferSlice.whole(&mtp.pre_fc_norm_hidden),
                BufferSlice.whole(&self.hc_normed),
                m_mtp,
                hc,
                d,
                cfg.rms_norm_eps,
            );
            enc.memoryBarrier();

            try self.encodeAffine(&enc, &mtp.fc_embedding, BufferSlice.whole(&self.mtp_norm_emb.?), BufferSlice.whole(&self.mtp_fc_emb.?), m_mtp);
            // Apply fc_hidden per stream (`m = m_mtp * hc_count` rows of `[D]`)
            try self.encodeAffine(&enc, &mtp.fc_hidden, BufferSlice.whole(&self.hc_normed), BufferSlice.whole(&self.mtp_fc_hid.?), m_mtp * hc);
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

            // 2. Run MTP 1-layer full-attention + MoE decoder layer across `m_mtp` rows
            var st_union = LayerState{ .full_attention = qsa_st.* };
            try self.encodeDecoderLayer(&enc, &mtp.layer, &st_union, m_mtp, self.mtp_pos, null);
            qsa_st.* = st_union.full_attention;

            // 3. MTP hc_mixer -> lm_head ONLY on final row `m_mtp - 1` -> logits_buf
            try self.encodeHcForward(&enc, &mtp.hc_mixer, m_mtp);
            const lm = if (self.weights.lm_head) |*w| w else &self.weights.embed_tokens;
            const last_mixed = BufferSlice.at(&self.mixed_buf, @as(u64, m_mtp - 1) * @as(u64, d) * @sizeOf(f32));
            try self.encodeAffine(&enc, lm, last_mixed, BufferSlice.whole(&self.logits_buf), 1);

            enc.end();
        }

        // Save final row of MTP `hyper_buf` into `mtp_prev_hyper` for zero-sync chaining (`draft_k >= 2`)!
        try cmd.encodeBlitCopy(&self.hyper_buf, @as(u64, m_mtp - 1) * row_bytes, &self.mtp_prev_hyper.?, 0, row_bytes);

        _ = try cmd.commitAndWait(null, "qwen4_mtp_step");
        self.mtp_pos += m_mtp;
        return (try self.logits_buf.asSliceConst(f32))[0..cfg.vocab_size];
    }

    /// Fast 1-layer MTP state catch-up for a single verified `(verify_pre_mixer_hyper[row], next_token_id)` pair
    /// (updates MTP's QSA KV + indexer cache without running `lm_head`).
    pub fn mtpIngestVerifiedRow(self: *Qwen4MetalSession, verify_row_idx: usize, next_token_id: u32) !void {
        const mtp = &(self.weights.mtp orelse return);
        const qsa_st = &(self.mtp_qsa_state orelse return);
        const vh = &(self.verify_pre_mixer_hyper orelse return);
        const cfg = &self.weights.config;
        if (self.mtp_pos >= self.scfg.max_seq) return;

        const d = cfg.hidden_size;
        const hc = cfg.hc_count;
        const row_bytes: u64 = @as(u64, cfg.hcDim()) * @sizeOf(f32);
        const tok_dst = try self.tok_buf.asSliceMut(u32);
        tok_dst[0] = next_token_id;

        var cmd = try self.device.beginCommandBuffer();
        defer cmd.deinit();
        try cmd.encodeBlitCopy(vh, @as(u64, verify_row_idx) * row_bytes, &self.hyper_buf, 0, row_bytes);

        var enc = try cmd.beginComputeEncoderConcurrent();
        errdefer enc.end();
        try self.qwen4_kernels.encodeEmbedTileA8G64(
            &enc,
            BufferSlice.whole(&self.tok_buf),
            BufferSlice.whole(&self.weights.embed_tokens.weight),
            BufferSlice.whole(&self.weights.embed_tokens.scales),
            BufferSlice.whole(&self.weights.embed_tokens.biases),
            BufferSlice.whole(&self.mtp_emb_buf.?),
            1,
            d,
            1,
        );
        enc.memoryBarrier();
        try self.qwen4_kernels.encodeGroupRmsNormBf16(
            &enc,
            BufferSlice.whole(&self.mtp_emb_buf.?),
            BufferSlice.whole(&mtp.pre_fc_norm_embedding),
            BufferSlice.whole(&self.mtp_norm_emb.?),
            1,
            1,
            d,
            cfg.rms_norm_eps,
        );
        try self.qwen4_kernels.encodeGroupRmsNormBf16(
            &enc,
            BufferSlice.whole(&self.hyper_buf),
            BufferSlice.whole(&mtp.pre_fc_norm_hidden),
            BufferSlice.whole(&self.hc_normed),
            1,
            hc,
            d,
            cfg.rms_norm_eps,
        );
        enc.memoryBarrier();
        try self.encodeAffine(&enc, &mtp.fc_embedding, BufferSlice.whole(&self.mtp_norm_emb.?), BufferSlice.whole(&self.mtp_fc_emb.?), 1);
        try self.encodeAffine(&enc, &mtp.fc_hidden, BufferSlice.whole(&self.hc_normed), BufferSlice.whole(&self.mtp_fc_hid.?), hc);
        enc.memoryBarrier();
        try self.qwen4_kernels.encodeMtpCombine(
            &enc,
            BufferSlice.whole(&self.mtp_fc_hid.?),
            BufferSlice.whole(&self.mtp_fc_emb.?),
            BufferSlice.whole(&self.hyper_buf),
            1,
            d,
            hc,
        );
        enc.memoryBarrier();

        var st_union = LayerState{ .full_attention = qsa_st.* };
        try self.encodeDecoderLayer(&enc, &mtp.layer, &st_union, 1, self.mtp_pos, null);
        qsa_st.* = st_union.full_attention;
        enc.end();
        _ = try cmd.commitAndWait(null, "qwen4_mtp_ingest");
        self.mtp_pos += 1;
    }

    fn runChunkInternal(
        self: *Qwen4MetalSession,
        tokens: []const u32,
        compute_logits: bool,
        all_logits: bool,
        verify_snap: ?*VerifySnapshot,
        sync_mtp: bool,
    ) !void {
        const cfg = &self.weights.config;
        const seq_len = tokens.len;
        const d = cfg.hidden_size;
        const hc = cfg.hc_count;
        const hc_dim = cfg.hcDim();
        const row_bytes: u64 = @as(u64, hc_dim) * @sizeOf(f32);

        // Upload token IDs
        const tok_dst = try self.tok_buf.asSliceMut(u32);
        @memcpy(tok_dst[0..seq_len], tokens);

        // Perform zero-VRAM CPU Engram lookup BEFORE encoding the single GPU command buffer!
        if (cfg.has_ple) {
            const hist_len = cfg.ngram_size - 1;
            const emb_dst = (try self.ple_emb_buf.?.asSliceMut(f32))[0 .. seq_len * cfg.ple_embed_dim];
            self.weights.lookupEngramBatch(tokens, self.ple_prev[0..hist_len], emb_dst);
        }

        const do_mtp_sync = sync_mtp and self.weights.mtp != null and self.mtp_qsa_state != null and
            (self.pos > 0 or seq_len >= 2);

        var cmd = try self.device.beginCommandBuffer();
        defer cmd.deinit();

        // Fused zero-sync GPU state snapshot at start of speculative verify!
        if (verify_snap) |vs| {
            if (vs.needs_gpu_copy) {
                for (self.layer_states, 0..) |*st, li| {
                    if (vs.layer_to_gdn[li]) |gi| {
                        const g = &st.linear_attention;
                        try cmd.encodeBlitCopy(&g.conv_state, 0, &vs.saved_conv[gi], 0, g.conv_state.logical_bytes);
                        try cmd.encodeBlitCopy(&g.ssm_state, 0, &vs.saved_ssm[gi], 0, g.ssm_state.logical_bytes);
                    }
                }
                if (self.ple_conv_state) |*ps| {
                    if (vs.saved_ple_conv) |*dst| {
                        try cmd.encodeBlitCopy(ps, 0, dst, 0, ps.logical_bytes);
                    }
                }
                vs.needs_gpu_copy = false;
            }
        }

        if (do_mtp_sync and self.pos > 0) {
            try cmd.encodeBlitCopy(&self.last_pre_mixer_hyper, 0, &self.mtp_prev_hyper.?, 0, row_bytes);
        }

        {
            var enc = try cmd.beginComputeEncoderConcurrent();
            errdefer enc.end();

            // 1. Embedding lookup tiled across `hc_count` streams -> `hyper_buf [seq_len, hc_dim]`
            try self.qwen4_kernels.encodeEmbedTileA8G64(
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
            enc.memoryBarrier();

            // 2. 40 Decoder Layers (with PLE injection before `ple_layer_idx`)
            for (0..cfg.num_hidden_layers) |li| {
                if (cfg.has_ple and li == cfg.ple_layer_idx) {
                    try self.encodePleLayer(&enc, seq_len, verify_snap);
                }
                const gdn_cap_idx: ?usize = if (verify_snap) |vs| vs.layer_to_gdn[li] else null;
                try self.encodeDecoderLayer(&enc, &self.weights.layers[li], &self.layer_states[li], seq_len, self.pos, if (gdn_cap_idx != null) verify_snap else null);
            }

            // 3. Final hyper-connection mixer + LM head
            if (compute_logits) {
                try self.encodeHcForward(&enc, &self.weights.hc_mixer, seq_len);
                const lm = if (self.weights.lm_head) |*w| w else &self.weights.embed_tokens;
                if (all_logits) {
                    try self.encodeAffine(&enc, lm, BufferSlice.whole(&self.mixed_buf), BufferSlice.whole(&self.verify_logits_buf.?), seq_len);
                } else {
                    const last_mixed = BufferSlice.at(&self.mixed_buf, @as(u64, seq_len - 1) * @as(u64, d) * @sizeOf(f32));
                    try self.encodeAffine(&enc, lm, last_mixed, BufferSlice.whole(&self.logits_buf), 1);
                }
            }

            enc.end();
        }

        // Save pre-mixer `hyper_buf` tail row (and all rows on verify) via fast GPU blit for MTP!
        {
            try cmd.encodeBlitCopy(&self.hyper_buf, @as(u64, seq_len - 1) * row_bytes, &self.last_pre_mixer_hyper, 0, row_bytes);
            if (all_logits) {
                if (self.verify_pre_mixer_hyper) |*vh| {
                    try cmd.encodeBlitCopy(&self.hyper_buf, 0, vh, 0, @as(u64, seq_len) * row_bytes);
                }
            }
            if (verify_snap) |vs| {
                if (self.ple_conv_in) |*pci| {
                    if (vs.capture_ple_conv_in) |*dst| {
                        try cmd.encodeBlitCopy(pci, 0, dst, 0, @as(u64, seq_len) * @as(u64, hc_dim) * @sizeOf(f32));
                    }
                }
            }
        }

        // 4. Batched 1-layer MTP prompt context sync: ingests `(H[t], tok[t+1])` into `mtp_qsa_state`
        //    so MTP's QSA KV cache has the full prompt context and exact RoPE positions!
        var mtp_added: usize = 0;
        if (do_mtp_sync) {
            const mtp = &self.weights.mtp.?;
            const qsa_st = &self.mtp_qsa_state.?;
            const m_mtp: usize = if (self.pos == 0) seq_len - 1 else seq_len;
            const tok_slice = if (self.pos == 0)
                BufferSlice.at(&self.tok_buf, @sizeOf(u32))
            else
                BufferSlice.whole(&self.tok_buf);
            if (self.pos == 0) {
                try cmd.encodeBlitCopy(&self.hyper_buf, 0, &self.mtp_in_hyper.?, 0, @as(u64, m_mtp) * row_bytes);
            } else {
                try cmd.encodeBlitCopy(&self.mtp_prev_hyper.?, 0, &self.mtp_in_hyper.?, 0, row_bytes);
                if (seq_len > 1) {
                    try cmd.encodeBlitCopy(&self.hyper_buf, 0, &self.mtp_in_hyper.?, row_bytes, @as(u64, seq_len - 1) * row_bytes);
                }
            }
            const mtp_pos_start: usize = if (self.pos == 0) 0 else self.pos - 1;
            var enc = try cmd.beginComputeEncoderConcurrent();
            errdefer enc.end();

            try self.qwen4_kernels.encodeEmbedTileA8G64(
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
            try self.encodeAffine(&enc, &mtp.fc_embedding, BufferSlice.whole(&self.mtp_norm_emb.?), BufferSlice.whole(&self.mtp_fc_emb.?), m_mtp);
            try self.encodeAffine(&enc, &mtp.fc_hidden, BufferSlice.whole(&self.hc_normed), BufferSlice.whole(&self.mtp_fc_hid.?), m_mtp * hc);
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
            try self.encodeDecoderLayer(&enc, &mtp.layer, &st_union, m_mtp, mtp_pos_start, null);
            qsa_st.* = st_union.full_attention;
            enc.end();
            mtp_added = m_mtp;
            self.mtp_pos = mtp_pos_start + mtp_added;
        }

        _ = try cmd.commitAndWait(null, if (seq_len == 1) "qwen4_decode" else "qwen4_prefill");
        self.pos += seq_len;
    }

    fn encodeAffine(
        self: *const Qwen4MetalSession,
        enc: *ComputeEncoder,
        w: *const MetalAffineG64Weight,
        x: BufferSlice,
        out: BufferSlice,
        m: usize,
    ) MetalError!void {
        try self.qwen4_kernels.encodeLinearA8G64(
            enc,
            x,
            BufferSlice.whole(&w.weight),
            BufferSlice.whole(&w.scales),
            BufferSlice.whole(&w.biases),
            out,
            m,
            w.rows,
            w.cols,
        );
    }

    fn encodeHcForward(self: *const Qwen4MetalSession, enc: *ComputeEncoder, hc_w: *const MetalHcWeights, seq_len: usize) MetalError!void {
        const cfg = &self.weights.config;
        try self.qwen4_kernels.encodeGroupRmsNormBf16(
            enc,
            BufferSlice.whole(&self.hyper_buf),
            BufferSlice.whole(&hc_w.hc_norm),
            BufferSlice.whole(&self.hc_normed),
            seq_len,
            cfg.hc_count,
            cfg.hidden_size,
            cfg.rms_norm_eps,
        );
        enc.memoryBarrier();

        if (seq_len == 1) {
            // Fused M=1 HC path: 3 dispatches + 3 barriers (instead of 5 + 5), zero `hc_down`/`hc_up` traffic!
            try self.qwen4_kernels.encodeHcDownActMv(
                enc,
                BufferSlice.whole(&self.hc_normed),
                BufferSlice.whole(&hc_w.down.weight),
                BufferSlice.whole(&hc_w.down.scales),
                BufferSlice.whole(&hc_w.down.biases),
                BufferSlice.whole(&self.hc_low),
                BufferSlice.whole(&self.hc_inject),
                cfg.hcDim(),
                cfg.hc_lowrank,
                cfg.hc_count,
                hc_w.use_combine,
            );
            enc.memoryBarrier();

            try self.qwen4_kernels.encodeHcUpMixMv(
                enc,
                BufferSlice.whole(&self.hc_low),
                BufferSlice.whole(&self.hc_normed),
                BufferSlice.whole(&hc_w.up.weight),
                BufferSlice.whole(&hc_w.up.scales),
                BufferSlice.whole(&hc_w.up.biases),
                BufferSlice.whole(&self.mixed_buf),
                cfg.hidden_size,
                cfg.hc_lowrank,
                cfg.hc_count,
            );
            enc.memoryBarrier();
            return;
        }

        if (seq_len <= 4) {
            // Fused Small-M (M = 2..4) HC path for speculative verify: reads `W_down` & `W_up` ONCE!
            try self.qwen4_kernels.encodeHcDownActSmallM(
                enc,
                BufferSlice.whole(&self.hc_normed),
                BufferSlice.whole(&hc_w.down.weight),
                BufferSlice.whole(&hc_w.down.scales),
                BufferSlice.whole(&hc_w.down.biases),
                BufferSlice.whole(&self.hc_low),
                BufferSlice.whole(&self.hc_inject),
                seq_len,
                cfg.hcDim(),
                cfg.hc_lowrank,
                cfg.hc_count,
                hc_w.use_combine,
            );
            enc.memoryBarrier();

            try self.qwen4_kernels.encodeHcUpMixSmallM(
                enc,
                BufferSlice.whole(&self.hc_low),
                BufferSlice.whole(&self.hc_normed),
                BufferSlice.whole(&hc_w.up.weight),
                BufferSlice.whole(&hc_w.up.scales),
                BufferSlice.whole(&hc_w.up.biases),
                BufferSlice.whole(&self.mixed_buf),
                seq_len,
                cfg.hidden_size,
                cfg.hc_lowrank,
                cfg.hc_count,
            );
            enc.memoryBarrier();
            return;
        }

        try self.encodeAffine(enc, &hc_w.down, BufferSlice.whole(&self.hc_normed), BufferSlice.whole(&self.hc_down), seq_len);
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
        );
        enc.memoryBarrier();

        try self.encodeAffine(enc, &hc_w.up, BufferSlice.whole(&self.hc_low), BufferSlice.whole(&self.hc_up), seq_len);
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

    fn encodePleLayer(self: *Qwen4MetalSession, enc: *ComputeEncoder, seq_len: usize, _: ?*VerifySnapshot) MetalError!void {
        const ple_w = &(self.weights.ple orelse return);
        const cfg = &self.weights.config;
        const d = cfg.hidden_size;
        const hc = cfg.hc_count;
        const hc_dim = cfg.hcDim();

        const emb = BufferSlice.whole(&self.ple_emb_buf.?);
        try self.encodeAffine(enc, &ple_w.key_proj, emb, BufferSlice.whole(&self.ple_key_raw.?), seq_len);
        try self.encodeAffine(enc, &ple_w.value_proj, emb, BufferSlice.whole(&self.ple_value.?), seq_len);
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

        try self.qwen4_kernels.encodePleDilatedConv1dAdd(
            enc,
            BufferSlice.whole(&self.hyper_buf),
            BufferSlice.whole(&self.ple_gated.?),
            BufferSlice.whole(&self.ple_conv_in.?),
            BufferSlice.whole(&ple_w.conv1d_weight),
            BufferSlice.whole(&self.ple_conv_state.?),
            seq_len,
            hc_dim,
            cfg.ple_conv_kernel_size,
            cfg.ngram_size,
        );
        enc.memoryBarrier();
    }

    fn encodeDecoderLayer(
        self: *Qwen4MetalSession,
        enc: *ComputeEncoder,
        lw: *const MetalLayerWeights,
        st: *LayerState,
        seq_len: usize,
        pos_offset: usize,
        verify_snap: ?*VerifySnapshot,
    ) MetalError!void {
        const cfg = &self.weights.config;
        const d = cfg.hidden_size;
        const hc = cfg.hc_count;

        // 1. Attention hyper-connection
        try self.encodeHcForward(enc, &lw.attn_hc, seq_len);

        // 2. GDN or QSA Full/Sparse Attention -> `sub_out [seq_len, D]`
        switch (lw.attn) {
            .linear_attention => |*gw| {
                const gs = &st.linear_attention;
                const mixed = BufferSlice.whole(&self.mixed_buf);
                try self.encodeAffine(enc, &gw.in_proj_qkv, mixed, BufferSlice.whole(&self.gdn_qkv), seq_len);
                try self.encodeAffine(enc, &gw.in_proj_z, mixed, BufferSlice.whole(&self.gdn_z), seq_len);
                try self.encodeAffine(enc, &gw.in_proj_b, mixed, BufferSlice.whole(&self.gdn_b), seq_len);
                try self.encodeAffine(enc, &gw.in_proj_a, mixed, BufferSlice.whole(&self.gdn_a), seq_len);
                enc.memoryBarrier();

                try self.qwen38_kernels.encodeGdnConv1dSilu(
                    enc,
                    BufferSlice.whole(&self.gdn_qkv),
                    BufferSlice.whole(&gw.conv1d_weight),
                    BufferSlice.whole(&gs.conv_state),
                    BufferSlice.whole(&self.gdn_qkv_conv),
                    seq_len,
                    cfg.gdnConvDim(),
                    cfg.linear_conv_kernel_dim,
                );
                enc.memoryBarrier();

                // Capture GDN inputs during speculative verify for O(1) rollback replay
                if (verify_snap) |vs| {
                    // Find layer index by pointer arithmetic
                    const base_ptr = @intFromPtr(self.weights.layers.ptr);
                    const cur_ptr = @intFromPtr(lw);
                    if (cur_ptr >= base_ptr and cur_ptr < base_ptr + self.weights.layers.len * @sizeOf(MetalLayerWeights)) {
                        const li = (cur_ptr - base_ptr) / @sizeOf(MetalLayerWeights);
                        if (vs.layer_to_gdn[li]) |gi| {
                            try self.qwen38_kernels.encodeCopyF32(enc, BufferSlice.whole(&self.gdn_qkv), BufferSlice.whole(&vs.capture_qkv_in[gi]), seq_len * cfg.gdnConvDim());
                            try self.qwen38_kernels.encodeCopyF32(enc, BufferSlice.whole(&self.gdn_qkv_conv), BufferSlice.whole(&vs.capture_qkv_conv[gi]), seq_len * cfg.gdnConvDim());
                            try self.qwen38_kernels.encodeCopyF32(enc, BufferSlice.whole(&self.gdn_a), BufferSlice.whole(&vs.capture_a[gi]), seq_len * cfg.linear_num_value_heads);
                            try self.qwen38_kernels.encodeCopyF32(enc, BufferSlice.whole(&self.gdn_b), BufferSlice.whole(&vs.capture_b[gi]), seq_len * cfg.linear_num_value_heads);
                            enc.memoryBarrier();
                        }
                    }
                }

                const gate_mode: u32 = if (cfg.output_gate_type == .sigmoid) 1 else 0;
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
                        BufferSlice.whole(&gs.ssm_state),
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
                        BufferSlice.whole(&gs.ssm_state),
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
                enc.memoryBarrier();

                if (seq_len == 1) {
                    try self.qwen4_kernels.encodeLinearA8G64MvHcInject(
                        enc,
                        BufferSlice.whole(&self.gdn_out),
                        BufferSlice.whole(&gw.out_proj.weight),
                        BufferSlice.whole(&gw.out_proj.scales),
                        BufferSlice.whole(&gw.out_proj.biases),
                        BufferSlice.whole(&self.hc_inject),
                        BufferSlice.whole(&self.hyper_buf),
                        gw.out_proj.rows,
                        gw.out_proj.cols,
                        hc,
                    );
                } else if (seq_len <= 4) {
                    try self.qwen4_kernels.encodeLinearA8G64SmallMHcInject(
                        enc,
                        BufferSlice.whole(&self.gdn_out),
                        BufferSlice.whole(&gw.out_proj.weight),
                        BufferSlice.whole(&gw.out_proj.scales),
                        BufferSlice.whole(&gw.out_proj.biases),
                        BufferSlice.whole(&self.hc_inject),
                        BufferSlice.whole(&self.hyper_buf),
                        seq_len,
                        gw.out_proj.rows,
                        gw.out_proj.cols,
                        hc,
                    );
                } else {
                    try self.encodeAffine(enc, &gw.out_proj, BufferSlice.whole(&self.gdn_out), BufferSlice.whole(&self.sub_out), seq_len);
                }
                enc.memoryBarrier();
            },
            .full_attention => |*aw| {
                const qs = &st.full_attention;
                const kv_len = pos_offset + seq_len;
                const mixed = BufferSlice.whole(&self.mixed_buf);

                try self.encodeAffine(enc, &aw.q_proj, mixed, BufferSlice.whole(&self.q_gate_buf), seq_len);
                try self.encodeAffine(enc, &aw.k_proj, mixed, BufferSlice.whole(&self.k_buf), seq_len);
                try self.encodeAffine(enc, &aw.v_proj, mixed, BufferSlice.whole(&self.v_buf), seq_len);
                try self.encodeAffine(enc, &aw.indexer_qk_proj, mixed, BufferSlice.whole(&self.idx_qk_buf), seq_len);
                enc.memoryBarrier();

                try self.qwen4_kernels.encodeQsaPrepQkBf16(
                    enc,
                    BufferSlice.whole(&self.q_gate_buf),
                    BufferSlice.whole(&aw.q_norm),
                    BufferSlice.whole(&self.q_buf),
                    BufferSlice.whole(&self.gate_buf),
                    BufferSlice.whole(&self.k_buf),
                    BufferSlice.whole(&aw.k_norm),
                    seq_len,
                    cfg.num_attention_heads,
                    cfg.num_key_value_heads,
                    cfg.head_dim,
                    cfg.rotaryDim(),
                    pos_offset,
                    cfg.rope_theta,
                    cfg.rms_norm_eps,
                );
                enc.memoryBarrier();

                // Append K/V to cache
                if (qs.kv_precision == .i8) {
                    try self.qwen38_kernels.encodeKvWriteI8(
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

                // Always update QSA indexer raw_k + complete block keys; select top-K blocks iff kv_len > budget!
                const use_qsa_sparse = kv_len > cfg.indexer_budget;
                try self.qwen4_kernels.encodeQsaIndexerUpdateAndSelect(
                    enc,
                    BufferSlice.whole(&self.idx_qk_buf),
                    BufferSlice.whole(&aw.indexer_q_norm),
                    BufferSlice.whole(&aw.indexer_k_norm),
                    BufferSlice.whole(&self.idx_q_buf),
                    BufferSlice.whole(&qs.idx_raw_k),
                    BufferSlice.whole(&qs.idx_block_k),
                    BufferSlice.whole(&self.idx_scores_buf),
                    BufferSlice.whole(&self.idx_sel_buf),
                    BufferSlice.whole(&self.idx_num_sel_buf),
                    seq_len,
                    pos_offset,
                    kv_len,
                    cfg,
                    use_qsa_sparse,
                );
                enc.memoryBarrier();

                if (use_qsa_sparse) {
                    const splits: usize = if (seq_len <= 8) QSA_DECODE_SPLITS else 1;
                    try self.qwen4_kernels.encodeQsaSdpaSplitK(
                        enc,
                        qs.kv_precision,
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
                        cfg.indexerBlockTopK() + 1,
                        splits,
                    );
                } else if (seq_len >= 8) {
                    // Exact dense NAX FlashAttention-2 prefill (kv_len <= 2048)
                    if (qs.kv_precision == .i8) {
                        try self.fast_kernels.encodeDenseSdpaPrefillFastI8(
                            enc,
                            BufferSlice.whole(&self.q_buf),
                            BufferSlice.whole(&qs.k_cache),
                            BufferSlice.whole(&qs.v_cache),
                            BufferSlice.whole(&qs.k_scales.?),
                            BufferSlice.whole(&qs.v_scales.?),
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
                    // Exact dense Split-K decode (seq_len = 1..7, kv_len <= 2048)
                    const total_blks = (kv_len + 31) / 32;
                    const splits: usize = if (total_blks >= 16) QSA_DECODE_SPLITS else if (total_blks >= 4) 4 else 1;
                    if (qs.kv_precision == .i8) {
                        try self.fast_kernels.encodeDenseSdpaDecodeSplitKI8(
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
                            32,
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

                try self.qwen4_kernels.encodeAttnSigmoidGate(
                    enc,
                    BufferSlice.whole(&self.attn_out),
                    BufferSlice.whole(&self.gate_buf),
                    seq_len * cfg.qDim(),
                );
                enc.memoryBarrier();

                if (seq_len == 1) {
                    try self.qwen4_kernels.encodeLinearA8G64MvHcInject(
                        enc,
                        BufferSlice.whole(&self.attn_out),
                        BufferSlice.whole(&aw.o_proj.weight),
                        BufferSlice.whole(&aw.o_proj.scales),
                        BufferSlice.whole(&aw.o_proj.biases),
                        BufferSlice.whole(&self.hc_inject),
                        BufferSlice.whole(&self.hyper_buf),
                        aw.o_proj.rows,
                        aw.o_proj.cols,
                        hc,
                    );
                } else if (seq_len <= 4) {
                    try self.qwen4_kernels.encodeLinearA8G64SmallMHcInject(
                        enc,
                        BufferSlice.whole(&self.attn_out),
                        BufferSlice.whole(&aw.o_proj.weight),
                        BufferSlice.whole(&aw.o_proj.scales),
                        BufferSlice.whole(&aw.o_proj.biases),
                        BufferSlice.whole(&self.hc_inject),
                        BufferSlice.whole(&self.hyper_buf),
                        seq_len,
                        aw.o_proj.rows,
                        aw.o_proj.cols,
                        hc,
                    );
                } else {
                    try self.encodeAffine(enc, &aw.o_proj, BufferSlice.whole(&self.attn_out), BufferSlice.whole(&self.sub_out), seq_len);
                }
                enc.memoryBarrier();
            },
        }

        if (seq_len > 4) {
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

        // 3. MoE hyper-connection + Sparse MoE + Shared Expert -> `sub_out` -> inject
        try self.encodeHcForward(enc, &lw.mlp_hc, seq_len);

        const mw = &lw.moe;
        try self.qwen4_kernels.encodeMoeRouterTopkBf16(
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

        if (seq_len == 1) {
            try self.qwen4_kernels.encodeMoeDecodeMvInject(
                enc,
                BufferSlice.whole(&self.mixed_buf),
                BufferSlice.whole(&self.moe_topk_idx),
                BufferSlice.whole(&self.moe_topk_w),
                BufferSlice.whole(&self.moe_sh_gate),
                BufferSlice.whole(&mw.experts_gate.weight),
                BufferSlice.whole(&mw.experts_gate.scales),
                BufferSlice.whole(&mw.experts_gate.biases),
                BufferSlice.whole(&mw.experts_up.weight),
                BufferSlice.whole(&mw.experts_up.scales),
                BufferSlice.whole(&mw.experts_up.biases),
                BufferSlice.whole(&mw.experts_down.weight),
                BufferSlice.whole(&mw.experts_down.scales),
                BufferSlice.whole(&mw.experts_down.biases),
                BufferSlice.whole(&mw.shared_gate.weight),
                BufferSlice.whole(&mw.shared_gate.scales),
                BufferSlice.whole(&mw.shared_gate.biases),
                BufferSlice.whole(&mw.shared_up.weight),
                BufferSlice.whole(&mw.shared_up.scales),
                BufferSlice.whole(&mw.shared_up.biases),
                BufferSlice.whole(&mw.shared_down.weight),
                BufferSlice.whole(&mw.shared_down.scales),
                BufferSlice.whole(&mw.shared_down.biases),
                BufferSlice.whole(&self.moe_act),
                BufferSlice.whole(&self.moe_sh_act),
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

        if (seq_len <= 4) {
            try self.qwen4_kernels.encodeMoeSmallMInject(
                enc,
                BufferSlice.whole(&self.mixed_buf),
                BufferSlice.whole(&self.moe_topk_idx),
                BufferSlice.whole(&self.moe_topk_w),
                BufferSlice.whole(&self.moe_sh_gate),
                BufferSlice.whole(&mw.experts_gate.weight),
                BufferSlice.whole(&mw.experts_gate.scales),
                BufferSlice.whole(&mw.experts_gate.biases),
                BufferSlice.whole(&mw.experts_up.weight),
                BufferSlice.whole(&mw.experts_up.scales),
                BufferSlice.whole(&mw.experts_up.biases),
                BufferSlice.whole(&mw.experts_down.weight),
                BufferSlice.whole(&mw.experts_down.scales),
                BufferSlice.whole(&mw.experts_down.biases),
                BufferSlice.whole(&mw.shared_gate.weight),
                BufferSlice.whole(&mw.shared_gate.scales),
                BufferSlice.whole(&mw.shared_gate.biases),
                BufferSlice.whole(&mw.shared_up.weight),
                BufferSlice.whole(&mw.shared_up.scales),
                BufferSlice.whole(&mw.shared_up.biases),
                BufferSlice.whole(&mw.shared_down.weight),
                BufferSlice.whole(&mw.shared_down.scales),
                BufferSlice.whole(&mw.shared_down.biases),
                BufferSlice.whole(&self.moe_exp_offsets),
                BufferSlice.whole(&self.moe_sorted_slots),
                BufferSlice.whole(&self.moe_act),
                BufferSlice.whole(&self.moe_sh_act),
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

        if (seq_len <= 8) {
            try self.qwen4_kernels.encodeMoeDecodeOrSmallM(
                enc,
                BufferSlice.whole(&self.mixed_buf),
                BufferSlice.whole(&self.moe_topk_idx),
                BufferSlice.whole(&self.moe_topk_w),
                BufferSlice.whole(&self.moe_sh_gate),
                BufferSlice.whole(&mw.experts_gate.weight),
                BufferSlice.whole(&mw.experts_gate.scales),
                BufferSlice.whole(&mw.experts_gate.biases),
                BufferSlice.whole(&mw.experts_up.weight),
                BufferSlice.whole(&mw.experts_up.scales),
                BufferSlice.whole(&mw.experts_up.biases),
                BufferSlice.whole(&mw.experts_down.weight),
                BufferSlice.whole(&mw.experts_down.scales),
                BufferSlice.whole(&mw.experts_down.biases),
                BufferSlice.whole(&mw.shared_gate.weight),
                BufferSlice.whole(&mw.shared_gate.scales),
                BufferSlice.whole(&mw.shared_gate.biases),
                BufferSlice.whole(&mw.shared_up.weight),
                BufferSlice.whole(&mw.shared_up.scales),
                BufferSlice.whole(&mw.shared_up.biases),
                BufferSlice.whole(&mw.shared_down.weight),
                BufferSlice.whole(&mw.shared_down.scales),
                BufferSlice.whole(&mw.shared_down.biases),
                BufferSlice.whole(&self.moe_act),
                BufferSlice.whole(&self.moe_sh_act),
                BufferSlice.whole(&self.sub_out),
                seq_len,
                d,
                cfg.moe_intermediate_size,
                cfg.shared_expert_intermediate_size,
                cfg.num_experts_per_tok,
                cfg.num_experts,
            );
        } else {
            try self.qwen4_kernels.encodeMoeGroupedPrefill(
                enc,
                BufferSlice.whole(&self.mixed_buf),
                BufferSlice.whole(&self.moe_topk_idx),
                BufferSlice.whole(&self.moe_topk_w),
                BufferSlice.whole(&self.moe_sh_gate),
                BufferSlice.whole(&mw.experts_gate.weight),
                BufferSlice.whole(&mw.experts_gate.scales),
                BufferSlice.whole(&mw.experts_gate.biases),
                BufferSlice.whole(&mw.experts_up.weight),
                BufferSlice.whole(&mw.experts_up.scales),
                BufferSlice.whole(&mw.experts_up.biases),
                BufferSlice.whole(&mw.experts_down.weight),
                BufferSlice.whole(&mw.experts_down.scales),
                BufferSlice.whole(&mw.experts_down.biases),
                BufferSlice.whole(&mw.shared_gate.weight),
                BufferSlice.whole(&mw.shared_gate.scales),
                BufferSlice.whole(&mw.shared_gate.biases),
                BufferSlice.whole(&mw.shared_up.weight),
                BufferSlice.whole(&mw.shared_up.scales),
                BufferSlice.whole(&mw.shared_up.biases),
                BufferSlice.whole(&mw.shared_down.weight),
                BufferSlice.whole(&mw.shared_down.scales),
                BufferSlice.whole(&mw.shared_down.biases),
                BufferSlice.whole(&self.moe_exp_offsets),
                BufferSlice.whole(&self.moe_sorted_slots),
                BufferSlice.whole(&self.moe_slot_to_sorted),
                BufferSlice.whole(&self.moe_act),
                BufferSlice.whole(&self.moe_sorted_down),
                BufferSlice.whole(&self.moe_sh_act),
                BufferSlice.whole(&self.moe_sh_down),
                BufferSlice.whole(&self.sub_out),
                seq_len,
                d,
                cfg.moe_intermediate_size,
                cfg.shared_expert_intermediate_size,
                cfg.num_experts_per_tok,
                cfg.num_experts,
            );
        }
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
};
