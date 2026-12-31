const std = @import("std");
const core = @import("../core/mod.zig");
const metal = @import("../metal/mod.zig");
const generation = @import("../generation/mod.zig");
const config_mod = @import("config.zig");
const gdn_cpu = @import("gdn_cpu.zig");
const gdn_metal = @import("gdn_metal.zig");
const fast_mod = @import("gdn_fast_dispatch.zig");
const hybrid_photon = @import("hybrid_photon.zig");
const dflash2 = @import("dflash2.zig");

const Device = metal.Device;
const Buffer = metal.Buffer;
const BufferSlice = metal.BufferSlice;
const PhotonKernelLib = metal.PhotonKernelLib;
const Int8KernelLib = metal.int8_kernels.Int8KernelLib;
const KvPrecision = metal.KvPrecision;
const MetalError = core.MetalError;

const Qwen38Config = config_mod.Qwen38Config;
const Qwen38HostWeights = config_mod.Qwen38HostWeights;
const MtpHostWeights = config_mod.MtpHostWeights;
const Qwen38Error = config_mod.Qwen38Error;
const MetalRuntimeError = gdn_metal.MetalRuntimeError;
const Qwen38KernelLib = gdn_metal.Qwen38KernelLib;
const Qwen38FastKernelLib = fast_mod.Qwen38FastKernelLib;
const Qwen38MetalWeights = gdn_metal.Qwen38MetalWeights;
const MtpMetalWeights = gdn_metal.MtpMetalWeights;
const MetalFullKvState = gdn_metal.MetalFullKvState;
const Qwen38MetalSession = gdn_metal.Qwen38MetalSession;
const Qwen38HybridPhotonSession = hybrid_photon.Qwen38HybridPhotonSession;

const SamplingConfig = generation.SamplingConfig;
const SplitMix64 = generation.SplitMix64;
const AdaptiveSuffixDrafter = generation.AdaptiveSuffixDrafter;
const speculative = generation.speculative;
const SpeculativeStats = speculative.SpeculativeStats;

pub const DrafterError = MetalRuntimeError || speculative.SpeculativeError || dflash2.DFlash2Error || generation.SuffixError;

// ============================================================================
// 1. CPU Reference Oracle for Native Qwen3.8 / Qwen3.5 MTP-1 Drafter
//    (exact FP64-accumulated oracle for QWEN38-DRAFT-3 CPU-vs-Metal parity!)
// ============================================================================

pub const MtpCpuSession = struct {
    allocator: std.mem.Allocator,
    weights: *const Qwen38HostWeights,
    mtp: *const MtpHostWeights,
    max_seq: usize,
    pos: usize = 0,

    k_cache: []f32, // [max_seq, kv_dim]
    v_cache: []f32, // [max_seq, kv_dim]

    // Scratch
    emb_norm: []f32,
    hid_norm: []f32,
    concat_buf: []f32, // [2 * D]
    hidden: []f32, // [D]
    normed: []f32, // [D]
    sub_out: []f32, // [D]
    q_gate_buf: []f32,
    q_buf: []f32,
    gate_buf: []f32,
    k_buf: []f32,
    v_buf: []f32,
    attn_out: []f32,
    ffn_gate: []f32,
    ffn_up: []f32,
    logits: []f32,

    pub fn init(
        allocator: std.mem.Allocator,
        weights: *const Qwen38HostWeights,
        mtp: *const MtpHostWeights,
        max_seq: usize,
    ) Qwen38Error!MtpCpuSession {
        const cfg = &weights.config;
        const d = cfg.hidden_size;
        const ff = cfg.intermediate_size;
        const kv_dim = cfg.kvDim();

        const k_cache = try allocator.alloc(f32, max_seq * kv_dim);
        errdefer allocator.free(k_cache);
        @memset(k_cache, 0.0);
        const v_cache = try allocator.alloc(f32, max_seq * kv_dim);
        errdefer allocator.free(v_cache);
        @memset(v_cache, 0.0);

        const emb_norm = try allocator.alloc(f32, d);
        errdefer allocator.free(emb_norm);
        const hid_norm = try allocator.alloc(f32, d);
        errdefer allocator.free(hid_norm);
        const concat_buf = try allocator.alloc(f32, 2 * d);
        errdefer allocator.free(concat_buf);
        const hidden = try allocator.alloc(f32, d);
        errdefer allocator.free(hidden);
        const normed = try allocator.alloc(f32, d);
        errdefer allocator.free(normed);
        const sub_out = try allocator.alloc(f32, d);
        errdefer allocator.free(sub_out);
        const q_gate_buf = try allocator.alloc(f32, cfg.qProjOutDim());
        errdefer allocator.free(q_gate_buf);
        const q_buf = try allocator.alloc(f32, cfg.qDim());
        errdefer allocator.free(q_buf);
        const gate_buf = try allocator.alloc(f32, cfg.qDim());
        errdefer allocator.free(gate_buf);
        const k_buf = try allocator.alloc(f32, kv_dim);
        errdefer allocator.free(k_buf);
        const v_buf = try allocator.alloc(f32, kv_dim);
        errdefer allocator.free(v_buf);
        const attn_out = try allocator.alloc(f32, cfg.qDim());
        errdefer allocator.free(attn_out);
        const ffn_gate = try allocator.alloc(f32, ff);
        errdefer allocator.free(ffn_gate);
        const ffn_up = try allocator.alloc(f32, ff);
        errdefer allocator.free(ffn_up);
        const logits = try allocator.alloc(f32, cfg.vocab_size);

        return .{
            .allocator = allocator,
            .weights = weights,
            .mtp = mtp,
            .max_seq = max_seq,
            .k_cache = k_cache,
            .v_cache = v_cache,
            .emb_norm = emb_norm,
            .hid_norm = hid_norm,
            .concat_buf = concat_buf,
            .hidden = hidden,
            .normed = normed,
            .sub_out = sub_out,
            .q_gate_buf = q_gate_buf,
            .q_buf = q_buf,
            .gate_buf = gate_buf,
            .k_buf = k_buf,
            .v_buf = v_buf,
            .attn_out = attn_out,
            .ffn_gate = ffn_gate,
            .ffn_up = ffn_up,
            .logits = logits,
        };
    }

    pub fn deinit(self: *MtpCpuSession) void {
        self.allocator.free(self.logits);
        self.allocator.free(self.ffn_up);
        self.allocator.free(self.ffn_gate);
        self.allocator.free(self.attn_out);
        self.allocator.free(self.v_buf);
        self.allocator.free(self.k_buf);
        self.allocator.free(self.gate_buf);
        self.allocator.free(self.q_buf);
        self.allocator.free(self.q_gate_buf);
        self.allocator.free(self.sub_out);
        self.allocator.free(self.normed);
        self.allocator.free(self.hidden);
        self.allocator.free(self.concat_buf);
        self.allocator.free(self.hid_norm);
        self.allocator.free(self.emb_norm);
        self.allocator.free(self.v_cache);
        self.allocator.free(self.k_cache);
    }

    pub fn reset(self: *MtpCpuSession) void {
        self.pos = 0;
    }

    /// Runs one exact `Qwen3_5` MTP-1 step:
    /// 1. `e = rmsnorm(embed(tok), pre_fc_norm_embedding)`
    /// 2. `h = rmsnorm(prev_hidden, pre_fc_norm_hidden)`
    /// 3. `x = fc(concat(e, h))`
    /// 4. `y = mtp.layers.0(x)` (causal full_attention + SwiGLU MLP, KV at `self.pos`, RoPE at `rope_pos`)
    /// 5. `logits = lm_head(rmsnorm(y, mtp.norm))`
    pub fn step(self: *MtpCpuSession, token_id: u32, prev_hidden: []const f32, rope_pos: usize) Qwen38Error![]const f32 {
        const cfg = &self.weights.config;
        if (token_id >= cfg.vocab_size) return error.InvalidTokenId;
        if (self.pos >= self.max_seq) return error.ContextLengthExceeded;

        const d = cfg.hidden_size;
        const ff = cfg.intermediate_size;
        const n_heads = cfg.num_attention_heads;
        const n_kv = cfg.num_key_value_heads;
        const hd = cfg.head_dim;
        const rdim = cfg.rotaryDim();
        const q_dim = cfg.qDim();
        const kv_dim = cfg.kvDim();

        // 1-3. Norm embed & prev_hidden, concat [e, h], project via mtp.fc
        const emb = self.weights.embed_tokens[@as(usize, token_id) * d ..][0..d];
        gdn_cpu.rmsNormF64(emb, self.mtp.pre_fc_norm_embedding, self.emb_norm, cfg.rms_norm_eps);
        gdn_cpu.rmsNormF64(prev_hidden[0..d], self.mtp.pre_fc_norm_hidden, self.hid_norm, cfg.rms_norm_eps);
        @memcpy(self.concat_buf[0..d], self.emb_norm);
        @memcpy(self.concat_buf[d .. 2 * d], self.hid_norm);
        gdn_cpu.matvecF64(self.concat_buf, self.mtp.fc, self.hidden, d, 2 * d);

        // 4. mtp.layers.0 (standard Qwen3_5 full_attention + SwiGLU MLP)
        const w = &self.mtp.layer0;
        gdn_cpu.rmsNormF64(self.hidden, w.input_layernorm, self.normed, cfg.rms_norm_eps);
        if (cfg.attn_output_gate) {
            gdn_cpu.matvecF64(self.normed, w.q_proj, self.q_gate_buf, cfg.qProjOutDim(), d);
            for (0..n_heads) |h| {
                const src = self.q_gate_buf[h * 2 * hd ..];
                @memcpy(self.q_buf[h * hd ..][0..hd], src[0..hd]);
                @memcpy(self.gate_buf[h * hd ..][0..hd], src[hd .. 2 * hd]);
            }
        } else {
            gdn_cpu.matvecF64(self.normed, w.q_proj, self.q_buf, q_dim, d);
        }
        gdn_cpu.matvecF64(self.normed, w.k_proj, self.k_buf, kv_dim, d);
        gdn_cpu.matvecF64(self.normed, w.v_proj, self.v_buf, kv_dim, d);

        for (0..n_heads) |h| gdn_cpu.rmsNormF64(self.q_buf[h * hd ..][0..hd], w.q_norm, self.q_buf[h * hd ..][0..hd], cfg.rms_norm_eps);
        for (0..n_kv) |h| gdn_cpu.rmsNormF64(self.k_buf[h * hd ..][0..hd], w.k_norm, self.k_buf[h * hd ..][0..hd], cfg.rms_norm_eps);

        gdn_cpu.applyPartialRopeInPlace(self.q_buf, n_heads, hd, rdim, rope_pos, cfg.rope_theta);
        gdn_cpu.applyPartialRopeInPlace(self.k_buf, n_kv, hd, rdim, rope_pos, cfg.rope_theta);

        @memcpy(self.k_cache[self.pos * kv_dim ..][0..kv_dim], self.k_buf);
        @memcpy(self.v_cache[self.pos * kv_dim ..][0..kv_dim], self.v_buf);
        const kv_len = self.pos + 1;

        const gqa = n_heads / n_kv;
        const scale: f64 = 1.0 / @sqrt(@as(f64, @floatFromInt(hd)));
        for (0..n_heads) |h| {
            const kvh = h / gqa;
            const q_h = self.q_buf[h * hd ..][0..hd];
            const out_h = self.attn_out[h * hd ..][0..hd];

            var max_s: f64 = -std.math.inf(f64);
            var sum_e: f64 = 0.0;
            var acc: [256]f64 = undefined;
            @memset(acc[0..hd], 0.0);

            for (0..kv_len) |t| {
                const k_t = self.k_cache[(t * n_kv + kvh) * hd ..][0..hd];
                const v_t = self.v_cache[(t * n_kv + kvh) * hd ..][0..hd];
                var dot: f64 = 0.0;
                for (0..hd) |i| dot += @as(f64, q_h[i]) * @as(f64, k_t[i]);
                const s = dot * scale;
                if (s > max_s) {
                    const corr = if (std.math.isFinite(max_s)) @exp(max_s - s) else 0.0;
                    sum_e = sum_e * corr + 1.0;
                    for (0..hd) |i| acc[i] = acc[i] * corr + @as(f64, v_t[i]);
                    max_s = s;
                } else {
                    const wt = @exp(s - max_s);
                    sum_e += wt;
                    for (0..hd) |i| acc[i] += wt * @as(f64, v_t[i]);
                }
            }
            const inv_s = 1.0 / sum_e;
            for (0..hd) |i| out_h[i] = @floatCast(acc[i] * inv_s);
        }

        if (cfg.attn_output_gate) {
            for (0..q_dim) |i| {
                const sig: f64 = 1.0 / (1.0 + @exp(-@as(f64, self.gate_buf[i])));
                self.attn_out[i] = @floatCast(@as(f64, self.attn_out[i]) * sig);
            }
        }

        gdn_cpu.matvecF64(self.attn_out, w.o_proj, self.sub_out, d, q_dim);
        for (0..d) |i| self.hidden[i] += self.sub_out[i];

        gdn_cpu.rmsNormF64(self.hidden, w.post_attention_layernorm, self.normed, cfg.rms_norm_eps);
        gdn_cpu.matvecF64(self.normed, w.mlp_gate, self.ffn_gate, ff, d);
        gdn_cpu.matvecF64(self.normed, w.mlp_up, self.ffn_up, ff, d);
        for (0..ff) |i| self.ffn_gate[i] = @floatCast(gdn_cpu.siluF64(@as(f64, self.ffn_gate[i])) * @as(f64, self.ffn_up[i]));
        gdn_cpu.matvecF64(self.ffn_gate, w.mlp_down, self.sub_out, d, ff);
        for (0..d) |i| self.hidden[i] += self.sub_out[i];

        // 5. Output norm + shared lm_head
        gdn_cpu.rmsNormF64(self.hidden, self.mtp.norm, self.normed, cfg.rms_norm_eps);
        gdn_cpu.matvecF64(self.normed, self.weights.lmHeadWeights(), self.logits, cfg.vocab_size, d);

        self.pos += 1;
        return self.logits;
    }
};

// ============================================================================
// 2. Drafter Mode A — Native Qwen3.8-27B / Qwen3.5 MTP-1 Metal GPU Drafter
//    (`~425 MB` i8 at 27B, shares `embed_tokens` + `lm_head` with Target!)
// ============================================================================

pub const MAX_MTP_CHAIN_K: usize = 8;
pub const MAX_MTP_REFRESH_TOKENS: usize = 16;
pub const MTP_SPARSE_TOP_K: usize = 128;
pub const MTP_PREFILL_CHUNK: usize = 256;
pub const MTP_MAX_PREFIX_CHECKPOINTS: usize = Qwen38HybridPhotonSession.MAX_PREFIX_CHECKPOINTS;
pub const MTP_MAX_BATCH_SLOTS: usize = Qwen38HybridPhotonSession.MAX_BATCH_SLOTS;

pub const MtpPendingBridge = struct {
    token_id: u32,
    hidden: BufferSlice,
    rope_pos: usize,
};

/// Contiguous accepted draft tokens `[d_0 .. d_{count-1}]` paired with Target's exact verified
/// post-`final_norm` hiddens (`verify_normed_hidden_buf[0..count]`) for zero-drift KV refresh
/// fused at the start of the next `draftCoarse2ChainZeroDrift` GPU CommandBuffer.
pub const MtpPendingRefresh = struct {
    tokens: [MAX_MTP_REFRESH_TOKENS]u32 = @splat(0),
    count: usize = 0,
    hiddens: BufferSlice = undefined,
    base_rope_pos: usize = 0,
};

/// Per-slot pending exact KV refresh metadata for `draftBatchChainZeroDrift` /
/// `flushBatchSlotDeferredRefreshAndSeeds`.
pub const MtpBatchPendingRefresh = struct {
    tokens: [MAX_MTP_REFRESH_TOKENS]u32 = @splat(0),
    count: usize = 0,
    src_row_off: usize = 0,
    base_rope_pos: usize = 0,
};

/// Rate-maximizing + nucleus-calibrated (`n_eff`) GPU Early-Exit V2 parameters for
/// `draftCoarse2ChainZeroDriftGatedV2` (`qwen38_rescore_sort_sample_mtp_gated_v2_f32`).
/// When `emp_step_acc <= 0.0`, falls back to classic V1 threshold gating.
pub const MtpGateV2Config = struct {
    emp_step_acc: f32 = 0.0,
    cur_verify_ms: f32 = 58.0,
    step_draft_ms: f32 = 1.9,
    next_verify_delta_ms: f32 = 0.35,
};

pub const MtpChainDraftResult = struct {
    tokens: [MAX_MTP_CHAIN_K]u32 = @splat(0),
    top1_probs: [MAX_MTP_CHAIN_K]f32 = @splat(0.0),
    topk_ids: [MAX_MTP_CHAIN_K][MTP_SPARSE_TOP_K]u32 = @splat(@splat(0)),
    topk_probs: [MAX_MTP_CHAIN_K][MTP_SPARSE_TOP_K]f64 = @splat(@splat(0.0)),
    topk_lens: [MAX_MTP_CHAIN_K]usize = @splat(0),
    len: usize = 0,
    saved_pos: usize = 0,
};

const MtpQ4Weight = struct {
    w: Buffer, // [rows, cols/2] u8
    sb: Buffer, // [rows, cols/64] half2

    fn initAlloc(device: *Device, rows: usize, cols: usize) MetalError!MtpQ4Weight {
        var w = try device.allocPrivate(rows * (cols / 2));
        errdefer w.deinit();
        const sb = try device.allocPrivate(rows * (cols / 64) * 4);
        return .{ .w = w, .sb = sb };
    }

    fn deinit(self: *MtpQ4Weight) void {
        self.sb.deinit();
        self.w.deinit();
    }
};

const MtpQ4Body = struct {
    fc: MtpQ4Weight,
    q_proj: MtpQ4Weight,
    k_proj: MtpQ4Weight,
    v_proj: MtpQ4Weight,
    o_proj: MtpQ4Weight,
    mlp_gate: MtpQ4Weight,
    mlp_up: MtpQ4Weight,
    mlp_down: MtpQ4Weight,

    fn isPerRowI8(w: *const gdn_metal.MetalLinearWeight) bool {
        return switch (w.*) {
            .i8 => |qw| !qw.is_hint8 and qw.scheme == .per_row,
            else => false,
        };
    }

    fn canBuild(cfg: *const Qwen38Config, mw: *const MtpMetalWeights) bool {
        const d = cfg.hidden_size;
        const ff = cfg.intermediate_size;
        const q_dim = cfg.qDim();
        if (d == 0 or (d % 64) != 0 or (q_dim % 64) != 0 or (ff % 64) != 0) return false;
        const l0 = &mw.layer0;
        return isPerRowI8(&mw.fc) and isPerRowI8(&l0.q_proj) and isPerRowI8(&l0.k_proj) and
            isPerRowI8(&l0.v_proj) and isPerRowI8(&l0.o_proj) and
            isPerRowI8(&l0.mlp_gate) and isPerRowI8(&l0.mlp_up) and isPerRowI8(&l0.mlp_down);
    }

    fn init(
        device: *Device,
        qwen38_kernels: *const Qwen38KernelLib,
        cfg: *const Qwen38Config,
        mw: *const MtpMetalWeights,
    ) MetalRuntimeError!MtpQ4Body {
        const d = cfg.hidden_size;
        const ff = cfg.intermediate_size;
        const q_out = if (cfg.attn_output_gate) cfg.qProjOutDim() else cfg.qDim();
        const q_dim = cfg.qDim();
        const kv_dim = cfg.kvDim();
        const l0 = &mw.layer0;

        var fc = try MtpQ4Weight.initAlloc(device, d, 2 * d);
        errdefer fc.deinit();
        var q_proj = try MtpQ4Weight.initAlloc(device, q_out, d);
        errdefer q_proj.deinit();
        var k_proj = try MtpQ4Weight.initAlloc(device, kv_dim, d);
        errdefer k_proj.deinit();
        var v_proj = try MtpQ4Weight.initAlloc(device, kv_dim, d);
        errdefer v_proj.deinit();
        var o_proj = try MtpQ4Weight.initAlloc(device, d, q_dim);
        errdefer o_proj.deinit();
        var mlp_gate = try MtpQ4Weight.initAlloc(device, ff, d);
        errdefer mlp_gate.deinit();
        var mlp_up = try MtpQ4Weight.initAlloc(device, ff, d);
        errdefer mlp_up.deinit();
        var mlp_down = try MtpQ4Weight.initAlloc(device, d, ff);
        errdefer mlp_down.deinit();

        var cmd = try device.beginCommandBuffer();
        defer cmd.deinit();
        {
            var enc = try cmd.beginComputeEncoderConcurrent();
            errdefer enc.end();
            try qwen38_kernels.encodeI8ToQ4G64(&enc, mw.fc.i8.weightsSlice(), mw.fc.i8.scalesSlice(), BufferSlice.whole(&fc.w), BufferSlice.whole(&fc.sb), d, 2 * d);
            try qwen38_kernels.encodeI8ToQ4G64(&enc, l0.q_proj.i8.weightsSlice(), l0.q_proj.i8.scalesSlice(), BufferSlice.whole(&q_proj.w), BufferSlice.whole(&q_proj.sb), q_out, d);
            try qwen38_kernels.encodeI8ToQ4G64(&enc, l0.k_proj.i8.weightsSlice(), l0.k_proj.i8.scalesSlice(), BufferSlice.whole(&k_proj.w), BufferSlice.whole(&k_proj.sb), kv_dim, d);
            try qwen38_kernels.encodeI8ToQ4G64(&enc, l0.v_proj.i8.weightsSlice(), l0.v_proj.i8.scalesSlice(), BufferSlice.whole(&v_proj.w), BufferSlice.whole(&v_proj.sb), kv_dim, d);
            try qwen38_kernels.encodeI8ToQ4G64(&enc, l0.o_proj.i8.weightsSlice(), l0.o_proj.i8.scalesSlice(), BufferSlice.whole(&o_proj.w), BufferSlice.whole(&o_proj.sb), d, q_dim);
            try qwen38_kernels.encodeI8ToQ4G64(&enc, l0.mlp_gate.i8.weightsSlice(), l0.mlp_gate.i8.scalesSlice(), BufferSlice.whole(&mlp_gate.w), BufferSlice.whole(&mlp_gate.sb), ff, d);
            try qwen38_kernels.encodeI8ToQ4G64(&enc, l0.mlp_up.i8.weightsSlice(), l0.mlp_up.i8.scalesSlice(), BufferSlice.whole(&mlp_up.w), BufferSlice.whole(&mlp_up.sb), ff, d);
            try qwen38_kernels.encodeI8ToQ4G64(&enc, l0.mlp_down.i8.weightsSlice(), l0.mlp_down.i8.scalesSlice(), BufferSlice.whole(&mlp_down.w), BufferSlice.whole(&mlp_down.sb), d, ff);
            enc.end();
        }
        _ = try cmd.commitAndWait(null, "qwen38_mtp_build_q4_body");

        return .{
            .fc = fc,
            .q_proj = q_proj,
            .k_proj = k_proj,
            .v_proj = v_proj,
            .o_proj = o_proj,
            .mlp_gate = mlp_gate,
            .mlp_up = mlp_up,
            .mlp_down = mlp_down,
        };
    }

    fn deinit(self: *MtpQ4Body) void {
        self.mlp_down.deinit();
        self.mlp_up.deinit();
        self.mlp_gate.deinit();
        self.o_proj.deinit();
        self.v_proj.deinit();
        self.k_proj.deinit();
        self.q_proj.deinit();
        self.fc.deinit();
    }
};

const MtpPrefillScratch = struct {
    tok_buf: Buffer, // [MTP_PREFILL_CHUNK] u32 shared
    concat_buf: Buffer, // [MTP_PREFILL_CHUNK, 2 * D] f32 private
    x_f16: Buffer, // [MTP_PREFILL_CHUNK, 2 * D] f16 private
    hidden: Buffer, // [MTP_PREFILL_CHUNK, D] f32 private
    normed: Buffer, // [MTP_PREFILL_CHUNK, D] f32 private
    k_buf: Buffer, // [MTP_PREFILL_CHUNK, kv_dim] f32 private
    v_buf: Buffer, // [MTP_PREFILL_CHUNK, kv_dim] f32 private

    fn init(device: *Device, cfg: *const Qwen38Config) MetalError!MtpPrefillScratch {
        const d = cfg.hidden_size;
        const kv_dim = cfg.kvDim();
        var tok_buf = try device.allocShared(MTP_PREFILL_CHUNK * @sizeOf(u32));
        errdefer tok_buf.deinit();
        var concat_buf = try device.allocPrivate(MTP_PREFILL_CHUNK * 2 * d * @sizeOf(f32));
        errdefer concat_buf.deinit();
        var x_f16 = try device.allocPrivate(MTP_PREFILL_CHUNK * 2 * d * @sizeOf(u16));
        errdefer x_f16.deinit();
        var hidden = try device.allocPrivate(MTP_PREFILL_CHUNK * d * @sizeOf(f32));
        errdefer hidden.deinit();
        var normed = try device.allocPrivate(MTP_PREFILL_CHUNK * d * @sizeOf(f32));
        errdefer normed.deinit();
        var k_buf = try device.allocPrivate(MTP_PREFILL_CHUNK * kv_dim * @sizeOf(f32));
        errdefer k_buf.deinit();
        const v_buf = try device.allocPrivate(MTP_PREFILL_CHUNK * kv_dim * @sizeOf(f32));
        return .{
            .tok_buf = tok_buf,
            .concat_buf = concat_buf,
            .x_f16 = x_f16,
            .hidden = hidden,
            .normed = normed,
            .k_buf = k_buf,
            .v_buf = v_buf,
        };
    }

    fn deinit(self: *MtpPrefillScratch) void {
        self.v_buf.deinit();
        self.k_buf.deinit();
        self.normed.deinit();
        self.hidden.deinit();
        self.x_f16.deinit();
        self.concat_buf.deinit();
        self.tok_buf.deinit();
    }
};

const MtpPrefixKvCheckpoint = struct {
    saved_pos: usize = 0,
    valid: bool = false,
    fast_layout: bool = false,
    precision: KvPrecision = .i8,
    has_seed_hidden: bool = false,
    k_cache: Buffer,
    v_cache: Buffer,
    k_scales: ?Buffer = null,
    v_scales: ?Buffer = null,
    seed_hidden: ?Buffer = null,

    fn init(device: *Device, cfg: *const Qwen38Config, pos: usize, precision: KvPrecision, fast_layout: bool, alloc_seed: bool) MetalError!MtpPrefixKvCheckpoint {
        const elem_bytes: usize = if (precision == .i8) @sizeOf(i8) else @sizeOf(f32);
        const kv_bytes = pos * cfg.kvDim() * elem_bytes;
        var k_cache = try device.allocPrivate(kv_bytes);
        errdefer k_cache.deinit();
        var v_cache = try device.allocPrivate(kv_bytes);
        errdefer v_cache.deinit();
        var k_scales: ?Buffer = null;
        errdefer if (k_scales) |*b| b.deinit();
        var v_scales: ?Buffer = null;
        errdefer if (v_scales) |*b| b.deinit();
        var seed_hidden: ?Buffer = null;
        errdefer if (seed_hidden) |*b| b.deinit();
        if (precision == .i8) {
            const sc_bytes = pos * cfg.num_key_value_heads * @sizeOf(f32);
            k_scales = try device.allocPrivate(sc_bytes);
            v_scales = try device.allocPrivate(sc_bytes);
        }
        if (alloc_seed) {
            seed_hidden = try device.allocPrivate(cfg.hidden_size * @sizeOf(f32));
        }
        return .{
            .saved_pos = pos,
            .valid = false,
            .fast_layout = fast_layout,
            .precision = precision,
            .has_seed_hidden = false,
            .k_cache = k_cache,
            .v_cache = v_cache,
            .k_scales = k_scales,
            .v_scales = v_scales,
            .seed_hidden = seed_hidden,
        };
    }

    fn deinit(self: *MtpPrefixKvCheckpoint) void {
        if (self.seed_hidden) |*b| b.deinit();
        if (self.v_scales) |*b| b.deinit();
        if (self.k_scales) |*b| b.deinit();
        self.v_cache.deinit();
        self.k_cache.deinit();
    }
};

const MtpCoarse2State = struct {
    coarse_w: Buffer, // [V, D/4] u8
    coarse_sb: Buffer, // [V, D/64] half2
    owns_weights: bool = true,
    part_ids: Buffer, // [2048] u32
    part_vals: Buffer, // [2048] f32
    cand_ids: Buffer, // [32] u32
    rescored_vals: Buffer, // [32] f32
    out_tokens: Buffer, // [8] u32 shared
    out_top1_probs: Buffer, // [8] f32 shared
    out_topk_ids: Buffer, // [8 * 32] u32 shared
    out_topk_probs: Buffer, // [8 * 32] f32 shared
    out_topk_lens: Buffer, // [8] u32 shared
    ctrl_buf: Buffer, // [8] u32 shared (V1 uses [0..4], V2 uses [0..6])
    indirect_args: Buffer, // [MAX_MTP_CHAIN_K * MTP_INDIRECT_SLOTS_PER_STEP * 4] u32 shared

    fn initScratchOnly(device: *Device, coarse_w: Buffer, coarse_sb: Buffer, owns_weights: bool) MetalError!MtpCoarse2State {
        var part_ids = try device.allocPrivate(gdn_metal.COARSE2_STAGE1_CANDS * @sizeOf(u32));
        errdefer part_ids.deinit();
        var part_vals = try device.allocPrivate(gdn_metal.COARSE2_STAGE1_CANDS * @sizeOf(f32));
        errdefer part_vals.deinit();
        var cand_ids = try device.allocPrivate(MTP_SPARSE_TOP_K * @sizeOf(u32));
        errdefer cand_ids.deinit();
        var rescored_vals = try device.allocPrivate(MTP_SPARSE_TOP_K * @sizeOf(f32));
        errdefer rescored_vals.deinit();
        var out_tokens = try device.allocShared(MAX_MTP_CHAIN_K * @sizeOf(u32));
        errdefer out_tokens.deinit();
        var out_top1_probs = try device.allocShared(MAX_MTP_CHAIN_K * @sizeOf(f32));
        errdefer out_top1_probs.deinit();
        var out_topk_ids = try device.allocShared(MAX_MTP_CHAIN_K * MTP_SPARSE_TOP_K * @sizeOf(u32));
        errdefer out_topk_ids.deinit();
        var out_topk_probs = try device.allocShared(MAX_MTP_CHAIN_K * MTP_SPARSE_TOP_K * @sizeOf(f32));
        errdefer out_topk_probs.deinit();
        var out_topk_lens = try device.allocShared(MAX_MTP_CHAIN_K * @sizeOf(u32));
        errdefer out_topk_lens.deinit();
        var ctrl_buf = try device.allocShared(8 * @sizeOf(u32));
        errdefer ctrl_buf.deinit();
        const indirect_args = try device.allocShared(MAX_MTP_CHAIN_K * gdn_metal.MTP_INDIRECT_SLOTS_PER_STEP * 4 * @sizeOf(u32));

        return .{
            .coarse_w = coarse_w,
            .coarse_sb = coarse_sb,
            .owns_weights = owns_weights,
            .part_ids = part_ids,
            .part_vals = part_vals,
            .cand_ids = cand_ids,
            .rescored_vals = rescored_vals,
            .out_tokens = out_tokens,
            .out_top1_probs = out_top1_probs,
            .out_topk_ids = out_topk_ids,
            .out_topk_probs = out_topk_probs,
            .out_topk_lens = out_topk_lens,
            .ctrl_buf = ctrl_buf,
            .indirect_args = indirect_args,
        };
    }

    fn init(
        device: *Device,
        qwen38_kernels: *const Qwen38KernelLib,
        lm_w: BufferSlice,
        lm_s: BufferSlice,
        vocab_size: usize,
        d: usize,
    ) MetalRuntimeError!MtpCoarse2State {
        if (vocab_size == 0 or d == 0 or (d % 64) != 0) return error.InvalidConfig;
        var coarse_w = try device.allocPrivate(vocab_size * (d / 4));
        errdefer coarse_w.deinit();
        var coarse_sb = try device.allocPrivate(vocab_size * (d / 64) * 4);
        errdefer coarse_sb.deinit();

        var state = try initScratchOnly(device, coarse_w, coarse_sb, true);
        errdefer state.deinit();

        var cmd = try device.beginCommandBuffer();
        defer cmd.deinit();
        {
            var enc = try cmd.beginComputeEncoderConcurrent();
            errdefer enc.end();
            try qwen38_kernels.encodeI8ToCoarse2G64(
                &enc,
                lm_w,
                lm_s,
                BufferSlice.whole(&state.coarse_w),
                BufferSlice.whole(&state.coarse_sb),
                vocab_size,
                d,
            );
            enc.end();
        }
        _ = try cmd.commitAndWait(null, "qwen38_mtp_build_coarse2");

        return state;
    }

    fn deinit(self: *MtpCoarse2State) void {
        self.indirect_args.deinit();
        self.ctrl_buf.deinit();
        self.out_topk_lens.deinit();
        self.out_topk_probs.deinit();
        self.out_topk_ids.deinit();
        self.out_top1_probs.deinit();
        self.out_tokens.deinit();
        self.rescored_vals.deinit();
        self.cand_ids.deinit();
        self.part_vals.deinit();
        self.part_ids.deinit();
        if (self.owns_weights) {
            self.coarse_sb.deinit();
            self.coarse_w.deinit();
        }
    }
};

const MtpBatchSlot = struct {
    kv: MetalFullKvState,
    seed_hidden: Buffer, // [D] f32 private
    bridge_hidden: Buffer, // [D] f32 private
    pos: usize = 0,

    fn init(device: *Device, cfg: *const Qwen38Config, max_seq: usize, precision: KvPrecision) MetalError!MtpBatchSlot {
        var kv = try MetalFullKvState.init(device, cfg, max_seq, precision);
        errdefer kv.deinit();
        var seed_hidden = try device.allocPrivate(cfg.hidden_size * @sizeOf(f32));
        errdefer seed_hidden.deinit();
        const bridge_hidden = try device.allocPrivate(cfg.hidden_size * @sizeOf(f32));
        return .{
            .kv = kv,
            .seed_hidden = seed_hidden,
            .bridge_hidden = bridge_hidden,
            .pos = 0,
        };
    }

    fn deinit(self: *MtpBatchSlot) void {
        self.bridge_hidden.deinit();
        self.seed_hidden.deinit();
        self.kv.deinit();
    }
};

const MtpBatchState = struct {
    slots: [MTP_MAX_BATCH_SLOTS]?MtpBatchSlot = @splat(null),
    tok_buf: Buffer, // [8] u32 shared
    bridge_tok_buf: Buffer, // [8] u32 shared
    seed_h_buf: Buffer, // [16, D] f32 private (0..br_n = bridge, br_n..br_n+B = active seeds)
    concat_buf: Buffer, // [8, 2*D] f32 private
    hidden_a: Buffer, // [8, D] f32 private
    hidden_b: Buffer, // [8, D] f32 private
    normed: Buffer, // [8, D] f32 private
    q_gate_buf: Buffer, // [8, q_proj_out] f32 private
    q_buf: Buffer, // [8, q_dim] f32 private
    gate_buf: Buffer, // [8, q_dim] f32 private
    k_buf: Buffer, // [8, kv_dim] f32 private
    v_buf: Buffer, // [8, kv_dim] f32 private
    attn_out: Buffer, // [8, q_dim] f32 private
    ffn_gate: Buffer, // [8, ff] f32 private
    splitk_partial_out: Buffer, // [8, 32, H_q, hd] f32 private
    splitk_partial_ml: Buffer, // [8, 32, H_q, 2] f32 private
    part_ids: Buffer, // [8, 2048] u32 private
    part_vals: Buffer, // [8, 2048] f32 private
    cand_ids: Buffer, // [8, 32] u32 private
    rescored_vals: Buffer, // [8, 32] f32 private
    sample_params: Buffer, // [8 * 8] MtpBatchSlotSampleParam shared
    out_tokens: Buffer, // [8 * 8] u32 shared
    out_top1_probs: Buffer, // [8 * 8] f32 shared
    out_topk_ids: Buffer, // [8 * 8 * 32] u32 shared
    out_topk_probs: Buffer, // [8 * 8 * 32] f32 shared
    out_topk_lens: Buffer, // [8 * 8] u32 shared

    fn init(device: *Device, cfg: *const Qwen38Config) MetalError!MtpBatchState {
        const B = MTP_MAX_BATCH_SLOTS;
        const d = cfg.hidden_size;
        const ff = cfg.intermediate_size;
        var tok_buf = try device.allocShared(B * @sizeOf(u32));
        errdefer tok_buf.deinit();
        var bridge_tok_buf = try device.allocShared(B * @sizeOf(u32));
        errdefer bridge_tok_buf.deinit();
        var seed_h_buf = try device.allocPrivate(2 * B * d * @sizeOf(f32));
        errdefer seed_h_buf.deinit();
        var concat_buf = try device.allocPrivate(B * 2 * d * @sizeOf(f32));
        errdefer concat_buf.deinit();
        var hidden_a = try device.allocPrivate(B * d * @sizeOf(f32));
        errdefer hidden_a.deinit();
        var hidden_b = try device.allocPrivate(B * d * @sizeOf(f32));
        errdefer hidden_b.deinit();
        var normed = try device.allocPrivate(B * d * @sizeOf(f32));
        errdefer normed.deinit();
        var q_gate_buf = try device.allocPrivate(B * cfg.qProjOutDim() * @sizeOf(f32));
        errdefer q_gate_buf.deinit();
        var q_buf = try device.allocPrivate(B * cfg.qDim() * @sizeOf(f32));
        errdefer q_buf.deinit();
        var gate_buf = try device.allocPrivate(B * cfg.qDim() * @sizeOf(f32));
        errdefer gate_buf.deinit();
        var k_buf = try device.allocPrivate(B * cfg.kvDim() * @sizeOf(f32));
        errdefer k_buf.deinit();
        var v_buf = try device.allocPrivate(B * cfg.kvDim() * @sizeOf(f32));
        errdefer v_buf.deinit();
        var attn_out = try device.allocPrivate(B * cfg.qDim() * @sizeOf(f32));
        errdefer attn_out.deinit();
        var ffn_gate = try device.allocPrivate(B * ff * @sizeOf(f32));
        errdefer ffn_gate.deinit();
        var splitk_partial_out = try device.allocPrivate(B * 32 * cfg.num_attention_heads * cfg.head_dim * @sizeOf(f32));
        errdefer splitk_partial_out.deinit();
        var splitk_partial_ml = try device.allocPrivate(B * 32 * cfg.num_attention_heads * 2 * @sizeOf(f32));
        errdefer splitk_partial_ml.deinit();
        var part_ids = try device.allocPrivate(B * gdn_metal.COARSE2_STAGE1_CANDS * @sizeOf(u32));
        errdefer part_ids.deinit();
        var part_vals = try device.allocPrivate(B * gdn_metal.COARSE2_STAGE1_CANDS * @sizeOf(f32));
        errdefer part_vals.deinit();
        var cand_ids = try device.allocPrivate(B * MTP_SPARSE_TOP_K * @sizeOf(u32));
        errdefer cand_ids.deinit();
        var rescored_vals = try device.allocPrivate(B * MTP_SPARSE_TOP_K * @sizeOf(f32));
        errdefer rescored_vals.deinit();
        var sample_params = try device.allocShared(MAX_MTP_CHAIN_K * B * @sizeOf(gdn_metal.MtpBatchSlotSampleParam));
        errdefer sample_params.deinit();
        var out_tokens = try device.allocShared(B * MAX_MTP_CHAIN_K * @sizeOf(u32));
        errdefer out_tokens.deinit();
        var out_top1_probs = try device.allocShared(B * MAX_MTP_CHAIN_K * @sizeOf(f32));
        errdefer out_top1_probs.deinit();
        var out_topk_ids = try device.allocShared(B * MAX_MTP_CHAIN_K * MTP_SPARSE_TOP_K * @sizeOf(u32));
        errdefer out_topk_ids.deinit();
        var out_topk_probs = try device.allocShared(B * MAX_MTP_CHAIN_K * MTP_SPARSE_TOP_K * @sizeOf(f32));
        errdefer out_topk_probs.deinit();
        const out_topk_lens = try device.allocShared(B * MAX_MTP_CHAIN_K * @sizeOf(u32));

        return .{
            .tok_buf = tok_buf,
            .bridge_tok_buf = bridge_tok_buf,
            .seed_h_buf = seed_h_buf,
            .concat_buf = concat_buf,
            .hidden_a = hidden_a,
            .hidden_b = hidden_b,
            .normed = normed,
            .q_gate_buf = q_gate_buf,
            .q_buf = q_buf,
            .gate_buf = gate_buf,
            .k_buf = k_buf,
            .v_buf = v_buf,
            .attn_out = attn_out,
            .ffn_gate = ffn_gate,
            .splitk_partial_out = splitk_partial_out,
            .splitk_partial_ml = splitk_partial_ml,
            .part_ids = part_ids,
            .part_vals = part_vals,
            .cand_ids = cand_ids,
            .rescored_vals = rescored_vals,
            .sample_params = sample_params,
            .out_tokens = out_tokens,
            .out_top1_probs = out_top1_probs,
            .out_topk_ids = out_topk_ids,
            .out_topk_probs = out_topk_probs,
            .out_topk_lens = out_topk_lens,
        };
    }

    fn deinit(self: *MtpBatchState) void {
        for (&self.slots) |*s| {
            if (s.*) |*sl| sl.deinit();
            s.* = null;
        }
        self.out_topk_lens.deinit();
        self.out_topk_probs.deinit();
        self.out_topk_ids.deinit();
        self.out_top1_probs.deinit();
        self.out_tokens.deinit();
        self.sample_params.deinit();
        self.rescored_vals.deinit();
        self.cand_ids.deinit();
        self.part_vals.deinit();
        self.part_ids.deinit();
        self.splitk_partial_ml.deinit();
        self.splitk_partial_out.deinit();
        self.ffn_gate.deinit();
        self.attn_out.deinit();
        self.v_buf.deinit();
        self.k_buf.deinit();
        self.gate_buf.deinit();
        self.q_buf.deinit();
        self.q_gate_buf.deinit();
        self.normed.deinit();
        self.hidden_b.deinit();
        self.hidden_a.deinit();
        self.concat_buf.deinit();
        self.seed_h_buf.deinit();
        self.bridge_tok_buf.deinit();
        self.tok_buf.deinit();
    }
};

pub const MtpMetalSession = struct {
    device: *Device,
    photon_kernels: *const PhotonKernelLib,
    qwen38_kernels: *const Qwen38KernelLib,
    fast_kernels: ?*const Qwen38FastKernelLib = null,
    int8_kernels: ?*const Int8KernelLib,
    target_weights: *const Qwen38MetalWeights,
    mtp_weights: *const MtpMetalWeights,
    max_seq: usize,
    pos: usize = 0,
    /// When true, feeds target's post-`final_norm` hidden state (HF `Qwen3_5` default);
    /// when false, feeds raw final-layer hidden state.
    use_normed_target_hidden: bool = true,
    /// Optional frequent-vocab prefix cap for greedy MTP `lm_head` GEMV (`0` = full vocab).
    draft_vocab_window: usize = 0,
    /// When true (default on I8 weights), compresses MTP body weights on GPU to Q4-G64 (1.78x faster).
    use_q4_body: bool = true,

    kv: MetalFullKvState,
    splitk_partial_out: ?Buffer = null, // [32, H_q, head_dim] f32 private
    splitk_partial_ml: ?Buffer = null, // [32, H_q, 2] f32 private

    // Single-token GPU scratch
    tok_buf: Buffer, // [4] u32 shared (slot 0 = bridge, slot 1 = active chain token)
    prev_hidden_host_stage: Buffer, // [D] f32 shared (for CPU-parity host hidden upload)
    emb_buf: Buffer, // [D] f32 private
    emb_norm: Buffer, // [D] f32 private
    hid_norm: Buffer, // [D] f32 private
    concat_buf: Buffer, // [2*D] f32 private
    hidden_a: Buffer, // [D] f32 private (holds current MTP output `y` for chaining!)
    hidden_b: Buffer, // [D] f32 private
    normed: Buffer, // [D] f32 private
    sub_out: Buffer, // [D] f32 private
    q_gate_buf: Buffer,
    q_buf: Buffer,
    gate_buf: Buffer,
    k_buf: Buffer,
    v_buf: Buffer,
    attn_out: Buffer,
    ffn_gate: Buffer,
    ffn_up: Buffer,
    logits_buf: Buffer, // [vocab_size] f32 shared
    argmax_vals: Buffer,
    argmax_idxs: Buffer,
    argmax_out: Buffer,
    coarse2: ?MtpCoarse2State = null,
    coarse2_init_attempted: bool = false,
    q4_body: ?MtpQ4Body = null,
    shared_q4_body: ?*const MtpQ4Body = null,
    q4_body_init_attempted: bool = false,
    prefill_scratch: ?MtpPrefillScratch = null,
    saved_seed_hidden: ?Buffer = null,
    has_saved_seed_hidden: bool = false,
    prefix_ckpts: [MTP_MAX_PREFIX_CHECKPOINTS]?MtpPrefixKvCheckpoint = @splat(null),
    batch_state: ?MtpBatchState = null,

    pub fn init(
        device: *Device,
        photon_kernels: *const PhotonKernelLib,
        qwen38_kernels: *const Qwen38KernelLib,
        int8_kernels: ?*const Int8KernelLib,
        target_weights: *const Qwen38MetalWeights,
        mtp_weights: *const MtpMetalWeights,
        max_seq: usize,
        kv_precision: KvPrecision,
    ) MetalRuntimeError!MtpMetalSession {
        const cfg = &target_weights.config;
        const d = cfg.hidden_size;
        const ff = cfg.intermediate_size;

        var kv = try MetalFullKvState.init(device, cfg, max_seq, kv_precision);
        errdefer kv.deinit();

        var tok_buf = try device.allocShared(4 * @sizeOf(u32));
        errdefer tok_buf.deinit();
        var prev_hidden_host_stage = try device.allocShared(d * @sizeOf(f32));
        errdefer prev_hidden_host_stage.deinit();
        var emb_buf = try device.allocPrivate(d * @sizeOf(f32));
        errdefer emb_buf.deinit();
        var emb_norm = try device.allocPrivate(d * @sizeOf(f32));
        errdefer emb_norm.deinit();
        var hid_norm = try device.allocPrivate(d * @sizeOf(f32));
        errdefer hid_norm.deinit();
        var concat_buf = try device.allocPrivate(2 * d * @sizeOf(f32));
        errdefer concat_buf.deinit();
        var hidden_a = try device.allocPrivate(d * @sizeOf(f32));
        errdefer hidden_a.deinit();
        var hidden_b = try device.allocPrivate(d * @sizeOf(f32));
        errdefer hidden_b.deinit();
        var normed = try device.allocPrivate(d * @sizeOf(f32));
        errdefer normed.deinit();
        var sub_out = try device.allocPrivate(d * @sizeOf(f32));
        errdefer sub_out.deinit();
        var q_gate_buf = try device.allocPrivate(cfg.qProjOutDim() * @sizeOf(f32));
        errdefer q_gate_buf.deinit();
        var q_buf = try device.allocPrivate(cfg.qDim() * @sizeOf(f32));
        errdefer q_buf.deinit();
        var gate_buf = try device.allocPrivate(cfg.qDim() * @sizeOf(f32));
        errdefer gate_buf.deinit();
        var k_buf = try device.allocPrivate(cfg.kvDim() * @sizeOf(f32));
        errdefer k_buf.deinit();
        var v_buf = try device.allocPrivate(cfg.kvDim() * @sizeOf(f32));
        errdefer v_buf.deinit();
        var attn_out = try device.allocPrivate(cfg.qDim() * @sizeOf(f32));
        errdefer attn_out.deinit();
        var ffn_gate = try device.allocPrivate(ff * @sizeOf(f32));
        errdefer ffn_gate.deinit();
        var ffn_up = try device.allocPrivate(ff * @sizeOf(f32));
        errdefer ffn_up.deinit();
        var logits_buf = try device.allocShared(cfg.vocab_size * @sizeOf(f32));
        errdefer logits_buf.deinit();
        var argmax_vals = try device.allocPrivate(metal.photon_kernels.ARGMAX_MAX_BLOCKS * @sizeOf(f32));
        errdefer argmax_vals.deinit();
        var argmax_idxs = try device.allocPrivate(metal.photon_kernels.ARGMAX_MAX_BLOCKS * @sizeOf(u32));
        errdefer argmax_idxs.deinit();
        const argmax_out = try device.allocShared(16 * @sizeOf(u32));

        return .{
            .device = device,
            .photon_kernels = photon_kernels,
            .qwen38_kernels = qwen38_kernels,
            .int8_kernels = int8_kernels,
            .target_weights = target_weights,
            .mtp_weights = mtp_weights,
            .max_seq = max_seq,
            .kv = kv,
            .tok_buf = tok_buf,
            .prev_hidden_host_stage = prev_hidden_host_stage,
            .emb_buf = emb_buf,
            .emb_norm = emb_norm,
            .hid_norm = hid_norm,
            .concat_buf = concat_buf,
            .hidden_a = hidden_a,
            .hidden_b = hidden_b,
            .normed = normed,
            .sub_out = sub_out,
            .q_gate_buf = q_gate_buf,
            .q_buf = q_buf,
            .gate_buf = gate_buf,
            .k_buf = k_buf,
            .v_buf = v_buf,
            .attn_out = attn_out,
            .ffn_gate = ffn_gate,
            .ffn_up = ffn_up,
            .logits_buf = logits_buf,
            .argmax_vals = argmax_vals,
            .argmax_idxs = argmax_idxs,
            .argmax_out = argmax_out,
        };
    }

    pub fn deinit(self: *MtpMetalSession) void {
        if (self.batch_state) |*bs| bs.deinit();
        for (&self.prefix_ckpts) |*ck| {
            if (ck.*) |*c| c.deinit();
            ck.* = null;
        }
        if (self.saved_seed_hidden) |*b| b.deinit();
        if (self.prefill_scratch) |*ps| ps.deinit();
        if (self.q4_body) |*qb| qb.deinit();
        if (self.coarse2) |*c2| c2.deinit();
        if (self.splitk_partial_ml) |*b| b.deinit();
        if (self.splitk_partial_out) |*b| b.deinit();
        self.argmax_out.deinit();
        self.argmax_idxs.deinit();
        self.argmax_vals.deinit();
        self.logits_buf.deinit();
        self.ffn_up.deinit();
        self.ffn_gate.deinit();
        self.attn_out.deinit();
        self.v_buf.deinit();
        self.k_buf.deinit();
        self.gate_buf.deinit();
        self.q_buf.deinit();
        self.q_gate_buf.deinit();
        self.sub_out.deinit();
        self.normed.deinit();
        self.hidden_b.deinit();
        self.hidden_a.deinit();
        self.concat_buf.deinit();
        self.hid_norm.deinit();
        self.emb_norm.deinit();
        self.emb_buf.deinit();
        self.prev_hidden_host_stage.deinit();
        self.tok_buf.deinit();
        self.kv.deinit();
    }

    /// Attaches `Qwen38FastKernelLib` to enable per-KV-head Split-K GQA-6 SDPA (`3-5x` faster at 4K-16K).
    /// Must be called while `self.pos == 0` (before writing KV entries).
    pub fn attachFastKernels(self: *MtpMetalSession, fast_kernels: *const Qwen38FastKernelLib) MetalError!void {
        if (self.splitk_partial_out == null) {
            const cfg = &self.target_weights.config;
            const max_splits: usize = 32;
            var po = try self.device.allocPrivate(max_splits * cfg.num_attention_heads * cfg.head_dim * @sizeOf(f32));
            errdefer po.deinit();
            const pml = try self.device.allocPrivate(max_splits * cfg.num_attention_heads * 2 * @sizeOf(f32));
            self.splitk_partial_out = po;
            self.splitk_partial_ml = pml;
        }
        self.fast_kernels = fast_kernels;
    }

    /// Shares `src`'s GPU-compressed Q4-G64 body & Coarse-2 `lm_head` weights with a compact guest
    /// `MtpMetalSession` (`0` extra weight VRAM, `0 ms` setup!).
    pub fn shareOptimizedWeightsFrom(self: *MtpMetalSession, src: *MtpMetalSession) MetalError!void {
        if (src.ensureQ4Body()) |qb| {
            self.shared_q4_body = qb;
            self.q4_body_init_attempted = true;
        }
        if (self.coarse2 == null) {
            if (src.ensureCoarse2()) |sc2| {
                self.coarse2 = try MtpCoarse2State.initScratchOnly(self.device, sc2.coarse_w, sc2.coarse_sb, false);
                self.coarse2_init_attempted = true;
            }
        }
    }

    /// Pre-builds Q4-G64 MTP body & 2-bit Coarse-2 `lm_head` weights off the Request-1 critical path.
    pub fn warmupOptimizedWeights(self: *MtpMetalSession) void {
        _ = self.ensureQ4Body();
        _ = self.ensureCoarse2();
    }

    pub fn reset(self: *MtpMetalSession) void {
        self.pos = 0;
        self.has_saved_seed_hidden = false;
    }

    pub fn invalidateAllPrefixCheckpoints(self: *MtpMetalSession) void {
        for (&self.prefix_ckpts) |*ck| {
            if (ck.*) |*c| {
                c.valid = false;
                c.saved_pos = 0;
                c.has_seed_hidden = false;
            }
        }
    }

    pub fn prefixCheckpointPosAt(self: *const MtpMetalSession, slot: usize) ?usize {
        if (slot >= MTP_MAX_PREFIX_CHECKPOINTS) return null;
        if (self.prefix_ckpts[slot]) |*c| {
            if (c.valid) return c.saved_pos;
        }
        return null;
    }

    pub fn prefixCheckpointHasSeedAt(self: *const MtpMetalSession, slot: usize) bool {
        if (slot >= MTP_MAX_PREFIX_CHECKPOINTS) return false;
        if (self.prefix_ckpts[slot]) |*c| {
            return c.valid and c.has_seed_hidden and c.seed_hidden != null;
        }
        return false;
    }

    pub fn savedSeedHiddenSlice(self: *const MtpMetalSession) ?BufferSlice {
        if (!self.has_saved_seed_hidden) return null;
        if (self.saved_seed_hidden) |*b| return BufferSlice.whole(b);
        return null;
    }

    fn ensureSavedSeedHidden(self: *MtpMetalSession) MetalError!*Buffer {
        if (self.saved_seed_hidden == null) {
            const d_bytes = self.target_weights.config.hidden_size * @sizeOf(f32);
            self.saved_seed_hidden = try self.device.allocPrivate(d_bytes);
        }
        return &self.saved_seed_hidden.?;
    }

    pub fn saveSeedHiddenFromGpu(self: *MtpMetalSession, src: BufferSlice) MetalError!void {
        const dst = try self.ensureSavedSeedHidden();
        const d_bytes: u64 = @intCast(self.target_weights.config.hidden_size * @sizeOf(f32));
        var cmd = try self.device.beginCommandBuffer();
        defer cmd.deinit();
        var blit = try cmd.beginBlitEncoder();
        errdefer blit.end();
        try blit.copy(src.buffer, src.offset, dst, 0, d_bytes);
        blit.end();
        _ = try cmd.commitAndWait(null, "qwen38_mtp_save_seed_hidden");
        self.has_saved_seed_hidden = true;
    }

    pub fn encodeSavePrefixCheckpointAt(self: *MtpMetalSession, slot: usize, blit: *metal.BlitEncoder) MetalError!bool {
        return self.encodeSavePrefixCheckpointWithSeedAt(slot, blit, null);
    }

    pub fn encodeSavePrefixCheckpointWithSeedAt(
        self: *MtpMetalSession,
        slot: usize,
        blit: *metal.BlitEncoder,
        seed_hidden_opt: ?BufferSlice,
    ) MetalError!bool {
        if (slot >= MTP_MAX_PREFIX_CHECKPOINTS or self.pos == 0) return false;
        if (self.prefix_ckpts[slot]) |*old| {
            old.deinit();
            self.prefix_ckpts[slot] = null;
        }
        const cfg = &self.target_weights.config;
        const fast_layout = (self.fast_kernels != null);
        var ckpt = try MtpPrefixKvCheckpoint.init(self.device, cfg, self.pos, self.kv.precision, fast_layout, seed_hidden_opt != null);
        errdefer ckpt.deinit();

        const elem_bytes: usize = if (self.kv.precision == .i8) @sizeOf(i8) else @sizeOf(f32);
        if (fast_layout) {
            const n_kv = cfg.num_key_value_heads;
            const rb = cfg.head_dim * elem_bytes;
            const kv_copy: u64 = @intCast(self.pos * rb);
            const sc_copy: u64 = @intCast(self.pos * @sizeOf(f32));
            for (0..n_kv) |h| {
                try blit.copy(&self.kv.k_cache, @intCast(h * self.kv.max_seq * rb), &ckpt.k_cache, @intCast(h * self.pos * rb), kv_copy);
                try blit.copy(&self.kv.v_cache, @intCast(h * self.kv.max_seq * rb), &ckpt.v_cache, @intCast(h * self.pos * rb), kv_copy);
                if (self.kv.precision == .i8) {
                    try blit.copy(&self.kv.k_scales.?, @intCast(h * self.kv.max_seq * @sizeOf(f32)), &ckpt.k_scales.?, @intCast(h * self.pos * @sizeOf(f32)), sc_copy);
                    try blit.copy(&self.kv.v_scales.?, @intCast(h * self.kv.max_seq * @sizeOf(f32)), &ckpt.v_scales.?, @intCast(h * self.pos * @sizeOf(f32)), sc_copy);
                }
            }
        } else {
            const kv_copy: u64 = @intCast(self.pos * cfg.kvDim() * elem_bytes);
            try blit.copy(&self.kv.k_cache, 0, &ckpt.k_cache, 0, kv_copy);
            try blit.copy(&self.kv.v_cache, 0, &ckpt.v_cache, 0, kv_copy);
            if (self.kv.precision == .i8) {
                const sc_copy: u64 = @intCast(self.pos * cfg.num_key_value_heads * @sizeOf(f32));
                try blit.copy(&self.kv.k_scales.?, 0, &ckpt.k_scales.?, 0, sc_copy);
                try blit.copy(&self.kv.v_scales.?, 0, &ckpt.v_scales.?, 0, sc_copy);
            }
        }
        if (seed_hidden_opt) |sh| {
            const d_bytes: u64 = @intCast(cfg.hidden_size * @sizeOf(f32));
            try blit.copy(sh.buffer, sh.offset, &ckpt.seed_hidden.?, 0, d_bytes);
            ckpt.has_seed_hidden = true;
        }
        self.prefix_ckpts[slot] = ckpt;
        return true;
    }

    pub fn finishSavePrefixCheckpointAt(self: *MtpMetalSession, slot: usize) void {
        if (slot >= MTP_MAX_PREFIX_CHECKPOINTS) return;
        if (self.prefix_ckpts[slot]) |*c| {
            c.saved_pos = self.pos;
            c.valid = true;
        }
    }

    pub fn encodeRestorePrefixCheckpointAt(self: *MtpMetalSession, slot: usize, blit: *metal.BlitEncoder) MetalError!bool {
        return self.encodeRestorePrefixCheckpointWithSeedAt(slot, blit, false);
    }

    pub fn encodeRestorePrefixCheckpointWithSeedAt(
        self: *MtpMetalSession,
        slot: usize,
        blit: *metal.BlitEncoder,
        restore_seed: bool,
    ) MetalError!bool {
        if (slot >= MTP_MAX_PREFIX_CHECKPOINTS) return false;
        const ckpt = &(self.prefix_ckpts[slot] orelse return false);
        const fast_layout = (self.fast_kernels != null);
        if (!ckpt.valid or ckpt.saved_pos == 0 or ckpt.saved_pos > self.max_seq or ckpt.fast_layout != fast_layout or ckpt.precision != self.kv.precision) {
            return false;
        }
        const cfg = &self.target_weights.config;
        const elem_bytes: usize = if (self.kv.precision == .i8) @sizeOf(i8) else @sizeOf(f32);
        if (fast_layout) {
            const n_kv = cfg.num_key_value_heads;
            const rb = cfg.head_dim * elem_bytes;
            const kv_copy: u64 = @intCast(ckpt.saved_pos * rb);
            const sc_copy: u64 = @intCast(ckpt.saved_pos * @sizeOf(f32));
            for (0..n_kv) |h| {
                try blit.copy(&ckpt.k_cache, @intCast(h * ckpt.saved_pos * rb), &self.kv.k_cache, @intCast(h * self.kv.max_seq * rb), kv_copy);
                try blit.copy(&ckpt.v_cache, @intCast(h * ckpt.saved_pos * rb), &self.kv.v_cache, @intCast(h * self.kv.max_seq * rb), kv_copy);
                if (self.kv.precision == .i8) {
                    try blit.copy(&ckpt.k_scales.?, @intCast(h * ckpt.saved_pos * @sizeOf(f32)), &self.kv.k_scales.?, @intCast(h * self.kv.max_seq * @sizeOf(f32)), sc_copy);
                    try blit.copy(&ckpt.v_scales.?, @intCast(h * ckpt.saved_pos * @sizeOf(f32)), &self.kv.v_scales.?, @intCast(h * self.kv.max_seq * @sizeOf(f32)), sc_copy);
                }
            }
        } else {
            const kv_copy: u64 = @intCast(ckpt.saved_pos * cfg.kvDim() * elem_bytes);
            try blit.copy(&ckpt.k_cache, 0, &self.kv.k_cache, 0, kv_copy);
            try blit.copy(&ckpt.v_cache, 0, &self.kv.v_cache, 0, kv_copy);
            if (self.kv.precision == .i8) {
                const sc_copy: u64 = @intCast(ckpt.saved_pos * cfg.num_key_value_heads * @sizeOf(f32));
                try blit.copy(&ckpt.k_scales.?, 0, &self.kv.k_scales.?, 0, sc_copy);
                try blit.copy(&ckpt.v_scales.?, 0, &self.kv.v_scales.?, 0, sc_copy);
            }
        }
        if (restore_seed and ckpt.has_seed_hidden) {
            if (ckpt.seed_hidden) |*sh| {
                const dst = try self.ensureSavedSeedHidden();
                const d_bytes: u64 = @intCast(cfg.hidden_size * @sizeOf(f32));
                try blit.copy(sh, 0, dst, 0, d_bytes);
            }
        }
        return true;
    }

    pub fn finishRestorePrefixCheckpointWithSeedAt(self: *MtpMetalSession, slot: usize, restore_seed: bool) void {
        if (slot >= MTP_MAX_PREFIX_CHECKPOINTS) return;
        if (self.prefix_ckpts[slot]) |*c| {
            if (c.valid) {
                self.pos = c.saved_pos;
                self.has_saved_seed_hidden = restore_seed and c.has_seed_hidden and c.seed_hidden != null and self.saved_seed_hidden != null;
            }
        }
    }

    pub fn finishRestorePrefixCheckpointAt(self: *MtpMetalSession, slot: usize) void {
        self.finishRestorePrefixCheckpointWithSeedAt(slot, false);
    }

    pub fn savePrefixCheckpointAt(self: *MtpMetalSession, slot: usize) MetalError!bool {
        return self.savePrefixCheckpointWithSeedAt(slot, null);
    }

    pub fn savePrefixCheckpointWithSeedAt(self: *MtpMetalSession, slot: usize, seed_hidden_opt: ?BufferSlice) MetalError!bool {
        var cmd = try self.device.beginCommandBuffer();
        defer cmd.deinit();
        var blit = try cmd.beginBlitEncoder();
        errdefer blit.end();
        const ok = try self.encodeSavePrefixCheckpointWithSeedAt(slot, &blit, seed_hidden_opt);
        blit.end();
        if (!ok) return false;
        _ = try cmd.commitAndWait(null, "qwen38_mtp_save_prefix_ckpt");
        self.finishSavePrefixCheckpointAt(slot);
        return true;
    }

    pub fn restorePrefixCheckpointAt(self: *MtpMetalSession, slot: usize) MetalError!bool {
        return self.restorePrefixCheckpointWithSeedAt(slot, false);
    }

    pub fn restorePrefixCheckpointWithSeedAt(self: *MtpMetalSession, slot: usize, restore_seed: bool) MetalError!bool {
        var cmd = try self.device.beginCommandBuffer();
        defer cmd.deinit();
        var blit = try cmd.beginBlitEncoder();
        errdefer blit.end();
        const ok = try self.encodeRestorePrefixCheckpointWithSeedAt(slot, &blit, restore_seed);
        blit.end();
        if (!ok) return false;
        _ = try cmd.commitAndWait(null, "qwen38_mtp_restore_prefix_ckpt");
        self.finishRestorePrefixCheckpointWithSeedAt(slot, restore_seed);
        return true;
    }

    fn encodeKvOnlyBatchOnEncoder(
        self: *const MtpMetalSession,
        ps: *const MtpPrefillScratch,
        enc: *metal.ComputeEncoder,
        tok_slice: BufferSlice,
        prev_hiddens: BufferSlice,
        n_tok: usize,
        kv_pos: usize,
        rope_pos: usize,
        q4_opt: ?*const MtpQ4Body,
    ) MetalRuntimeError!void {
        if (n_tok == 0) return;
        const cfg = &self.target_weights.config;
        const d = cfg.hidden_size;
        const n_kv = cfg.num_key_value_heads;
        const hd = cfg.head_dim;
        const rdim = cfg.rotaryDim();
        const kv_dim = cfg.kvDim();
        const mw = self.mtp_weights;
        const w = &mw.layer0;
        const has_nax_f16 = (self.int8_kernels != null and self.int8_kernels.?.hasNaxF16());
        const use_nax = has_nax_f16 and n_tok >= Int8KernelLib.nax_f16_min_m;
        const use_fast_kv = (self.fast_kernels != null);

        // 1. Fused embed + RMSNorm(e) + RMSNorm(h) + concat([e, h]) -> ps.concat_buf [n_tok, 2D]
        try self.qwen38_kernels.encodeMtpPrepCombine(
            enc,
            tok_slice,
            BufferSlice.whole(&self.target_weights.embed_tokens),
            self.target_weights.embed_is_f16,
            prev_hiddens,
            BufferSlice.whole(&mw.pre_fc_norm_embedding),
            BufferSlice.whole(&mw.pre_fc_norm_hidden),
            BufferSlice.whole(&ps.concat_buf),
            n_tok,
            cfg.vocab_size,
            d,
            cfg.rms_norm_eps,
        );
        enc.memoryBarrier();

        // 2. mtp.fc + input_layernorm + k_proj + v_proj (uses 4-bit Q4-G64 batch for <=8 tokens!)
        if (q4_opt != null and n_tok <= 8) {
            const qb = q4_opt.?;
            try self.qwen38_kernels.encodeGemvQ4G64Batch(enc, BufferSlice.whole(&ps.concat_buf), BufferSlice.whole(&qb.fc.w), BufferSlice.whole(&qb.fc.sb), null, BufferSlice.whole(&ps.hidden), n_tok, d, 2 * d);
            enc.memoryBarrier();
            try self.photon_kernels.encodeRmsNorm(enc, BufferSlice.whole(&ps.hidden), BufferSlice.whole(&w.input_layernorm), BufferSlice.whole(&ps.normed), n_tok, d, cfg.rms_norm_eps);
            enc.memoryBarrier();
            try self.qwen38_kernels.encodeGemvQ4G64Batch(enc, BufferSlice.whole(&ps.normed), BufferSlice.whole(&qb.k_proj.w), BufferSlice.whole(&qb.k_proj.sb), null, BufferSlice.whole(&ps.k_buf), n_tok, kv_dim, d);
            try self.qwen38_kernels.encodeGemvQ4G64Batch(enc, BufferSlice.whole(&ps.normed), BufferSlice.whole(&qb.v_proj.w), BufferSlice.whole(&qb.v_proj.sb), null, BufferSlice.whole(&ps.v_buf), n_tok, kv_dim, d);
            enc.memoryBarrier();
        } else {
            var fc_f16: ?BufferSlice = null;
            if (use_nax and mw.fc == .i8 and !mw.fc.i8.is_hint8) {
                try self.int8_kernels.?.encodeCastF32ToF16(enc, BufferSlice.whole(&ps.concat_buf), BufferSlice.whole(&ps.x_f16), n_tok * 2 * d);
                enc.memoryBarrier();
                fc_f16 = BufferSlice.whole(&ps.x_f16);
            }
            try gdn_metal.encodeLinearDispatch(self.photon_kernels, self.qwen38_kernels, self.int8_kernels, enc, BufferSlice.whole(&ps.concat_buf), fc_f16, &mw.fc, BufferSlice.whole(&ps.hidden), n_tok, d, 2 * d);
            enc.memoryBarrier();

            var kv_f16: ?BufferSlice = null;
            if (use_nax and w.k_proj == .i8 and !w.k_proj.i8.is_hint8) {
                try self.photon_kernels.encodeRmsNormToF16(enc, BufferSlice.whole(&ps.hidden), BufferSlice.whole(&w.input_layernorm), BufferSlice.whole(&ps.x_f16), n_tok, d, cfg.rms_norm_eps);
                kv_f16 = BufferSlice.whole(&ps.x_f16);
            } else {
                try self.photon_kernels.encodeRmsNorm(enc, BufferSlice.whole(&ps.hidden), BufferSlice.whole(&w.input_layernorm), BufferSlice.whole(&ps.normed), n_tok, d, cfg.rms_norm_eps);
            }
            enc.memoryBarrier();

            try gdn_metal.encodeLinearDispatch(self.photon_kernels, self.qwen38_kernels, self.int8_kernels, enc, BufferSlice.whole(&ps.normed), kv_f16, &w.k_proj, BufferSlice.whole(&ps.k_buf), n_tok, kv_dim, d);
            try gdn_metal.encodeLinearDispatch(self.photon_kernels, self.qwen38_kernels, self.int8_kernels, enc, BufferSlice.whole(&ps.normed), kv_f16, &w.v_proj, BufferSlice.whole(&ps.v_buf), n_tok, kv_dim, d);
            enc.memoryBarrier();
        }

        // 3. k_norm + partial RoPE/YaRN + KV write
        if (use_fast_kv and self.kv.precision == .i8 and hd <= 256) {
            try self.qwen38_kernels.encodeFullKvPrepI8(
                enc,
                BufferSlice.whole(&ps.k_buf),
                BufferSlice.whole(&ps.v_buf),
                BufferSlice.whole(&w.k_norm),
                BufferSlice.whole(&self.kv.k_cache),
                BufferSlice.whole(&self.kv.v_cache),
                BufferSlice.whole(&self.kv.k_scales.?),
                BufferSlice.whole(&self.kv.v_scales.?),
                n_tok,
                n_kv,
                hd,
                rdim,
                kv_pos,
                rope_pos,
                self.kv.max_seq,
                cfg.rms_norm_eps,
                cfg.rope_theta,
                cfg.rope_yarn_factor,
                cfg.rope_yarn_orig_max_pos,
                cfg.rope_yarn_beta_fast,
                cfg.rope_yarn_beta_slow,
            );
        } else {
            try self.photon_kernels.encodeRmsNorm(enc, BufferSlice.whole(&ps.k_buf), BufferSlice.whole(&w.k_norm), BufferSlice.whole(&ps.k_buf), n_tok * n_kv, hd, cfg.rms_norm_eps);
            enc.memoryBarrier();
            try self.qwen38_kernels.encodePartialRopeYarnInPlace(
                enc,
                BufferSlice.whole(&ps.k_buf),
                n_tok,
                n_kv,
                hd,
                rdim,
                rope_pos,
                cfg.rope_theta,
                cfg.rope_yarn_factor,
                cfg.rope_yarn_orig_max_pos,
                cfg.rope_yarn_beta_fast,
                cfg.rope_yarn_beta_slow,
            );
            enc.memoryBarrier();
            if (use_fast_kv) {
                if (self.kv.precision == .i8) {
                    try self.qwen38_kernels.encodeKvWriteI8(enc, BufferSlice.whole(&ps.k_buf), BufferSlice.whole(&ps.v_buf), BufferSlice.whole(&self.kv.k_cache), BufferSlice.whole(&self.kv.v_cache), BufferSlice.whole(&self.kv.k_scales.?), BufferSlice.whole(&self.kv.v_scales.?), n_tok, n_kv, hd, kv_pos, self.kv.max_seq);
                } else {
                    try self.qwen38_kernels.encodeKvWriteF32(enc, BufferSlice.whole(&ps.k_buf), BufferSlice.whole(&ps.v_buf), BufferSlice.whole(&self.kv.k_cache), BufferSlice.whole(&self.kv.v_cache), n_tok, n_kv, hd, kv_pos, self.kv.max_seq);
                }
            } else if (self.kv.precision == .i8) {
                try self.photon_kernels.encodeKvCacheAppendI8(enc, BufferSlice.whole(&ps.k_buf), BufferSlice.whole(&ps.v_buf), BufferSlice.whole(&self.kv.k_cache), BufferSlice.whole(&self.kv.v_cache), BufferSlice.whole(&self.kv.k_scales.?), BufferSlice.whole(&self.kv.v_scales.?), n_tok, n_kv, hd, kv_pos, self.kv.max_seq);
            } else {
                try self.photon_kernels.encodeKvCacheAppend(enc, BufferSlice.whole(&ps.k_buf), BufferSlice.whole(&ps.v_buf), BufferSlice.whole(&self.kv.k_cache), BufferSlice.whole(&self.kv.v_cache), n_tok, n_kv, hd, kv_pos, self.kv.max_seq);
            }
        }
    }

    /// Synchronous exact KV-only batch ingestion (uses Q4-G64 batch for `<= 8` tokens).
    pub fn ingestKvOnlyBatch(
        self: *MtpMetalSession,
        tokens_shifted: []const u32,
        prev_hiddens: BufferSlice,
        base_rope_pos: usize,
    ) MetalRuntimeError!void {
        if (tokens_shifted.len == 0) return;
        const cfg = &self.target_weights.config;
        if (self.pos + tokens_shifted.len > self.max_seq) return error.ContextLengthExceeded;
        for (tokens_shifted) |t| {
            if (t >= cfg.vocab_size) return error.InvalidTokenId;
        }
        if (self.prefill_scratch == null) {
            self.prefill_scratch = try MtpPrefillScratch.init(self.device, cfg);
        }
        const ps = &self.prefill_scratch.?;
        const q4_opt = self.ensureQ4Body();
        const d = cfg.hidden_size;

        var off: usize = 0;
        while (off < tokens_shifted.len) {
            const take: usize = @min(MTP_PREFILL_CHUNK, tokens_shifted.len - off);
            @memcpy((try ps.tok_buf.asSliceMut(u32))[0..take], tokens_shifted[off .. off + take]);
            const prev_slice = BufferSlice.at(prev_hiddens.buffer, prev_hiddens.offset + @as(u64, @intCast(off * d * @sizeOf(f32))));

            var cmd = try self.device.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoderConcurrent();
            errdefer enc.end();
            try self.encodeKvOnlyBatchOnEncoder(ps, &enc, BufferSlice.whole(&ps.tok_buf), prev_slice, take, self.pos + off, base_rope_pos + off, q4_opt);
            enc.end();
            _ = try cmd.commitAndWait(null, "qwen38_mtp_kv_refresh");
            off += take;
        }
        self.pos += tokens_shifted.len;
    }

    /// Non-blocking exact KV-only batch ingestion (`1..MTP_PREFILL_CHUNK` tokens) submitted via
    /// `cmd.commit()` with zero CPU-GPU sync stall. Safe when immediately followed by a synchronous
    /// Target verify/decode CB on the shared Metal queue (FIFO GPU event ordered).
    pub fn ingestKvOnlyBatchAsync(
        self: *MtpMetalSession,
        tokens_shifted: []const u32,
        prev_hiddens: BufferSlice,
        base_rope_pos: usize,
    ) MetalRuntimeError!void {
        if (tokens_shifted.len == 0) return;
        if (tokens_shifted.len > MTP_PREFILL_CHUNK) {
            return self.ingestKvOnlyBatch(tokens_shifted, prev_hiddens, base_rope_pos);
        }
        const cfg = &self.target_weights.config;
        if (self.pos + tokens_shifted.len > self.max_seq) return error.ContextLengthExceeded;
        for (tokens_shifted) |t| {
            if (t >= cfg.vocab_size) return error.InvalidTokenId;
        }
        if (self.prefill_scratch == null) {
            self.prefill_scratch = try MtpPrefillScratch.init(self.device, cfg);
        }
        const ps = &self.prefill_scratch.?;
        const q4_opt = self.ensureQ4Body();
        const take = tokens_shifted.len;
        @memcpy((try ps.tok_buf.asSliceMut(u32))[0..take], tokens_shifted[0..take]);

        var cmd = try self.device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoderConcurrent();
        errdefer enc.end();
        try self.encodeKvOnlyBatchOnEncoder(ps, &enc, BufferSlice.whole(&ps.tok_buf), prev_hiddens, take, self.pos, base_rope_pos, q4_opt);
        enc.end();
        try cmd.commit();
        self.pos += take;
    }

    /// Non-blocking 1-token KV-only update (`fc + k_proj + v_proj + k_norm + RoPE + KV write` only!).
    /// Uses dedicated `tok_buf[2]` and submits asynchronously on the shared Metal queue (`cmd.commit()`),
    /// ordering strictly before the immediately following Target verify/decode CB with zero CPU stall.
    pub fn stepKvOnlyAsync(
        self: *MtpMetalSession,
        token_id: u32,
        prev_hidden: BufferSlice,
        rope_pos: usize,
    ) MetalRuntimeError!void {
        const cfg = &self.target_weights.config;
        if (token_id >= cfg.vocab_size) return error.InvalidTokenId;
        if (self.pos >= self.max_seq) return error.ContextLengthExceeded;

        (try self.tok_buf.asSliceMut(u32))[2] = token_id;
        const tok_slice = BufferSlice.at(&self.tok_buf, 2 * @sizeOf(u32));
        const q4_opt = self.ensureQ4Body();
        const d = cfg.hidden_size;
        const n_kv = cfg.num_key_value_heads;
        const hd = cfg.head_dim;
        const rdim = cfg.rotaryDim();
        const kv_dim = cfg.kvDim();
        const mw = self.mtp_weights;
        const w = &mw.layer0;
        const use_fast_kv = (self.fast_kernels != null);

        var cmd = try self.device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoderConcurrent();
        errdefer enc.end();

        try self.qwen38_kernels.encodeMtpPrepCombine(
            &enc,
            tok_slice,
            BufferSlice.whole(&self.target_weights.embed_tokens),
            self.target_weights.embed_is_f16,
            prev_hidden,
            BufferSlice.whole(&mw.pre_fc_norm_embedding),
            BufferSlice.whole(&mw.pre_fc_norm_hidden),
            BufferSlice.whole(&self.concat_buf),
            1,
            cfg.vocab_size,
            d,
            cfg.rms_norm_eps,
        );
        enc.memoryBarrier();

        if (q4_opt) |qb| {
            try self.qwen38_kernels.encodeGemvQ4G64(&enc, BufferSlice.whole(&self.concat_buf), BufferSlice.whole(&qb.fc.w), BufferSlice.whole(&qb.fc.sb), null, BufferSlice.whole(&self.hidden_a), d, 2 * d);
            enc.memoryBarrier();
            try self.photon_kernels.encodeRmsNorm(&enc, BufferSlice.whole(&self.hidden_a), BufferSlice.whole(&w.input_layernorm), BufferSlice.whole(&self.normed), 1, d, cfg.rms_norm_eps);
            enc.memoryBarrier();
            try self.qwen38_kernels.encodeGemvQ4G64(&enc, BufferSlice.whole(&self.normed), BufferSlice.whole(&qb.k_proj.w), BufferSlice.whole(&qb.k_proj.sb), null, BufferSlice.whole(&self.k_buf), kv_dim, d);
            try self.qwen38_kernels.encodeGemvQ4G64(&enc, BufferSlice.whole(&self.normed), BufferSlice.whole(&qb.v_proj.w), BufferSlice.whole(&qb.v_proj.sb), null, BufferSlice.whole(&self.v_buf), kv_dim, d);
            enc.memoryBarrier();
        } else {
            try gdn_metal.encodeLinearDispatch(self.photon_kernels, self.qwen38_kernels, self.int8_kernels, &enc, BufferSlice.whole(&self.concat_buf), null, &mw.fc, BufferSlice.whole(&self.hidden_a), 1, d, 2 * d);
            enc.memoryBarrier();
            try self.photon_kernels.encodeRmsNorm(&enc, BufferSlice.whole(&self.hidden_a), BufferSlice.whole(&w.input_layernorm), BufferSlice.whole(&self.normed), 1, d, cfg.rms_norm_eps);
            enc.memoryBarrier();
            try gdn_metal.encodeLinearDispatch(self.photon_kernels, self.qwen38_kernels, self.int8_kernels, &enc, BufferSlice.whole(&self.normed), null, &w.k_proj, BufferSlice.whole(&self.k_buf), 1, kv_dim, d);
            try gdn_metal.encodeLinearDispatch(self.photon_kernels, self.qwen38_kernels, self.int8_kernels, &enc, BufferSlice.whole(&self.normed), null, &w.v_proj, BufferSlice.whole(&self.v_buf), 1, kv_dim, d);
            enc.memoryBarrier();
        }

        if (use_fast_kv and self.kv.precision == .i8 and hd <= 256) {
            try self.qwen38_kernels.encodeFullKvPrepI8(
                &enc,
                BufferSlice.whole(&self.k_buf),
                BufferSlice.whole(&self.v_buf),
                BufferSlice.whole(&w.k_norm),
                BufferSlice.whole(&self.kv.k_cache),
                BufferSlice.whole(&self.kv.v_cache),
                BufferSlice.whole(&self.kv.k_scales.?),
                BufferSlice.whole(&self.kv.v_scales.?),
                1,
                n_kv,
                hd,
                rdim,
                self.pos,
                rope_pos,
                self.kv.max_seq,
                cfg.rms_norm_eps,
                cfg.rope_theta,
                cfg.rope_yarn_factor,
                cfg.rope_yarn_orig_max_pos,
                cfg.rope_yarn_beta_fast,
                cfg.rope_yarn_beta_slow,
            );
        } else {
            try self.photon_kernels.encodeRmsNorm(&enc, BufferSlice.whole(&self.k_buf), BufferSlice.whole(&w.k_norm), BufferSlice.whole(&self.k_buf), n_kv, hd, cfg.rms_norm_eps);
            enc.memoryBarrier();
            try self.qwen38_kernels.encodePartialRopeYarnInPlace(
                &enc,
                BufferSlice.whole(&self.k_buf),
                1,
                n_kv,
                hd,
                rdim,
                rope_pos,
                cfg.rope_theta,
                cfg.rope_yarn_factor,
                cfg.rope_yarn_orig_max_pos,
                cfg.rope_yarn_beta_fast,
                cfg.rope_yarn_beta_slow,
            );
            enc.memoryBarrier();
            if (use_fast_kv) {
                if (self.kv.precision == .i8) {
                    try self.qwen38_kernels.encodeKvWriteI8(&enc, BufferSlice.whole(&self.k_buf), BufferSlice.whole(&self.v_buf), BufferSlice.whole(&self.kv.k_cache), BufferSlice.whole(&self.kv.v_cache), BufferSlice.whole(&self.kv.k_scales.?), BufferSlice.whole(&self.kv.v_scales.?), 1, n_kv, hd, self.pos, self.kv.max_seq);
                } else {
                    try self.qwen38_kernels.encodeKvWriteF32(&enc, BufferSlice.whole(&self.k_buf), BufferSlice.whole(&self.v_buf), BufferSlice.whole(&self.kv.k_cache), BufferSlice.whole(&self.kv.v_cache), 1, n_kv, hd, self.pos, self.kv.max_seq);
                }
            } else if (self.kv.precision == .i8) {
                try self.photon_kernels.encodeKvCacheAppendI8(&enc, BufferSlice.whole(&self.k_buf), BufferSlice.whole(&self.v_buf), BufferSlice.whole(&self.kv.k_cache), BufferSlice.whole(&self.kv.v_cache), BufferSlice.whole(&self.kv.k_scales.?), BufferSlice.whole(&self.kv.v_scales.?), 1, n_kv, hd, self.pos, self.kv.max_seq);
            } else {
                try self.photon_kernels.encodeKvCacheAppend(&enc, BufferSlice.whole(&self.k_buf), BufferSlice.whole(&self.v_buf), BufferSlice.whole(&self.kv.k_cache), BufferSlice.whole(&self.kv.v_cache), 1, n_kv, hd, self.pos, self.kv.max_seq);
            }
        }
        enc.end();
        try cmd.commit();
        self.pos += 1;
    }

    /// Exact KV-only batched MTP prompt prefill (`fc + k_proj + v_proj + k_norm + RoPE + KV write` only!).
    /// Populates `mtp.layers.0`'s KV cache for `tokens_shifted[t] = prompt[base + t + 1]` paired with
    /// `prev_hiddens[t] = final_norm(target_hidden[base + t])` at `rope_pos = base_rope_pos + t`.
    /// Because MTP has only 1 layer, K/V at prompt positions depend strictly on `fc + input_layernorm + k/v_proj`
    /// -> 100% bit-exact with 7x less compute (< 1.5 ms per 1024 tokens)!
    pub fn prefillChunkGpu(
        self: *MtpMetalSession,
        tokens_shifted: []const u32,
        prev_hiddens: BufferSlice,
        base_rope_pos: usize,
    ) MetalRuntimeError!void {
        if (tokens_shifted.len == 0) return;
        const cfg = &self.target_weights.config;
        if (self.pos + tokens_shifted.len > self.max_seq) return error.ContextLengthExceeded;
        for (tokens_shifted) |t| {
            if (t >= cfg.vocab_size) return error.InvalidTokenId;
        }
        if (self.prefill_scratch == null) {
            self.prefill_scratch = try MtpPrefillScratch.init(self.device, cfg);
        }
        const ps = &self.prefill_scratch.?;
        const d = cfg.hidden_size;
        const n_kv = cfg.num_key_value_heads;
        const hd = cfg.head_dim;
        const rdim = cfg.rotaryDim();
        const kv_dim = cfg.kvDim();
        const mw = self.mtp_weights;
        const w = &mw.layer0;
        const has_nax_f16 = (self.int8_kernels != null and self.int8_kernels.?.hasNaxF16());
        const use_fast_kv = (self.fast_kernels != null);

        var off: usize = 0;
        while (off < tokens_shifted.len) {
            const take: usize = @min(MTP_PREFILL_CHUNK, tokens_shifted.len - off);
            @memcpy((try ps.tok_buf.asSliceMut(u32))[0..take], tokens_shifted[off .. off + take]);
            const prev_slice = BufferSlice.at(prev_hiddens.buffer, prev_hiddens.offset + @as(u64, @intCast(off * d * @sizeOf(f32))));
            const use_nax = has_nax_f16 and take >= Int8KernelLib.nax_f16_min_m;

            var cmd = try self.device.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoderConcurrent();
            errdefer enc.end();

            // 1. Fused embed + RMSNorm(e) + RMSNorm(h) + concat([e, h]) -> ps.concat_buf [take, 2D]
            try self.qwen38_kernels.encodeMtpPrepCombine(
                &enc,
                BufferSlice.whole(&ps.tok_buf),
                BufferSlice.whole(&self.target_weights.embed_tokens),
                self.target_weights.embed_is_f16,
                prev_slice,
                BufferSlice.whole(&mw.pre_fc_norm_embedding),
                BufferSlice.whole(&mw.pre_fc_norm_hidden),
                BufferSlice.whole(&ps.concat_buf),
                take,
                cfg.vocab_size,
                d,
                cfg.rms_norm_eps,
            );
            enc.memoryBarrier();

            // 2. mtp.fc: [take, 2D] -> ps.hidden [take, D]
            var fc_f16: ?BufferSlice = null;
            if (use_nax and mw.fc == .i8 and !mw.fc.i8.is_hint8) {
                try self.int8_kernels.?.encodeCastF32ToF16(&enc, BufferSlice.whole(&ps.concat_buf), BufferSlice.whole(&ps.x_f16), take * 2 * d);
                enc.memoryBarrier();
                fc_f16 = BufferSlice.whole(&ps.x_f16);
            }
            try gdn_metal.encodeLinearDispatch(self.photon_kernels, self.qwen38_kernels, self.int8_kernels, &enc, BufferSlice.whole(&ps.concat_buf), fc_f16, &mw.fc, BufferSlice.whole(&ps.hidden), take, d, 2 * d);
            enc.memoryBarrier();

            // 3. layer0.input_layernorm -> ps.normed (+ optional f16) -> k_proj, v_proj
            var kv_f16: ?BufferSlice = null;
            if (use_nax and w.k_proj == .i8 and !w.k_proj.i8.is_hint8) {
                try self.photon_kernels.encodeRmsNormToF16(&enc, BufferSlice.whole(&ps.hidden), BufferSlice.whole(&w.input_layernorm), BufferSlice.whole(&ps.x_f16), take, d, cfg.rms_norm_eps);
                kv_f16 = BufferSlice.whole(&ps.x_f16);
            } else {
                try self.photon_kernels.encodeRmsNorm(&enc, BufferSlice.whole(&ps.hidden), BufferSlice.whole(&w.input_layernorm), BufferSlice.whole(&ps.normed), take, d, cfg.rms_norm_eps);
            }
            enc.memoryBarrier();

            try gdn_metal.encodeLinearDispatch(self.photon_kernels, self.qwen38_kernels, self.int8_kernels, &enc, BufferSlice.whole(&ps.normed), kv_f16, &w.k_proj, BufferSlice.whole(&ps.k_buf), take, kv_dim, d);
            try gdn_metal.encodeLinearDispatch(self.photon_kernels, self.qwen38_kernels, self.int8_kernels, &enc, BufferSlice.whole(&ps.normed), kv_f16, &w.v_proj, BufferSlice.whole(&ps.v_buf), take, kv_dim, d);
            enc.memoryBarrier();

            // 4. k_norm + partial RoPE/YaRN + KV write
            const kv_pos = self.pos + off;
            const rope_pos = base_rope_pos + off;
            if (use_fast_kv and self.kv.precision == .i8 and hd <= 256) {
                try self.qwen38_kernels.encodeFullKvPrepI8(
                    &enc,
                    BufferSlice.whole(&ps.k_buf),
                    BufferSlice.whole(&ps.v_buf),
                    BufferSlice.whole(&w.k_norm),
                    BufferSlice.whole(&self.kv.k_cache),
                    BufferSlice.whole(&self.kv.v_cache),
                    BufferSlice.whole(&self.kv.k_scales.?),
                    BufferSlice.whole(&self.kv.v_scales.?),
                    take,
                    n_kv,
                    hd,
                    rdim,
                    kv_pos,
                    rope_pos,
                    self.kv.max_seq,
                    cfg.rms_norm_eps,
                    cfg.rope_theta,
                    cfg.rope_yarn_factor,
                    cfg.rope_yarn_orig_max_pos,
                    cfg.rope_yarn_beta_fast,
                    cfg.rope_yarn_beta_slow,
                );
            } else {
                try self.photon_kernels.encodeRmsNorm(&enc, BufferSlice.whole(&ps.k_buf), BufferSlice.whole(&w.k_norm), BufferSlice.whole(&ps.k_buf), take * n_kv, hd, cfg.rms_norm_eps);
                enc.memoryBarrier();
                try self.qwen38_kernels.encodePartialRopeYarnInPlace(
                    &enc,
                    BufferSlice.whole(&ps.k_buf),
                    take,
                    n_kv,
                    hd,
                    rdim,
                    rope_pos,
                    cfg.rope_theta,
                    cfg.rope_yarn_factor,
                    cfg.rope_yarn_orig_max_pos,
                    cfg.rope_yarn_beta_fast,
                    cfg.rope_yarn_beta_slow,
                );
                enc.memoryBarrier();
                if (use_fast_kv) {
                    if (self.kv.precision == .i8) {
                        try self.qwen38_kernels.encodeKvWriteI8(&enc, BufferSlice.whole(&ps.k_buf), BufferSlice.whole(&ps.v_buf), BufferSlice.whole(&self.kv.k_cache), BufferSlice.whole(&self.kv.v_cache), BufferSlice.whole(&self.kv.k_scales.?), BufferSlice.whole(&self.kv.v_scales.?), take, n_kv, hd, kv_pos, self.kv.max_seq);
                    } else {
                        try self.qwen38_kernels.encodeKvWriteF32(&enc, BufferSlice.whole(&ps.k_buf), BufferSlice.whole(&ps.v_buf), BufferSlice.whole(&self.kv.k_cache), BufferSlice.whole(&self.kv.v_cache), take, n_kv, hd, kv_pos, self.kv.max_seq);
                    }
                } else if (self.kv.precision == .i8) {
                    try self.photon_kernels.encodeKvCacheAppendI8(&enc, BufferSlice.whole(&ps.k_buf), BufferSlice.whole(&ps.v_buf), BufferSlice.whole(&self.kv.k_cache), BufferSlice.whole(&self.kv.v_cache), BufferSlice.whole(&self.kv.k_scales.?), BufferSlice.whole(&self.kv.v_scales.?), take, n_kv, hd, kv_pos, self.kv.max_seq);
                } else {
                    try self.photon_kernels.encodeKvCacheAppend(&enc, BufferSlice.whole(&ps.k_buf), BufferSlice.whole(&ps.v_buf), BufferSlice.whole(&self.kv.k_cache), BufferSlice.whole(&self.kv.v_cache), take, n_kv, hd, kv_pos, self.kv.max_seq);
                }
            }

            enc.end();
            _ = try cmd.commitAndWait(null, "qwen38_mtp_prefill_kv");
            off += take;
        }
        self.pos += tokens_shifted.len;
    }

    fn ensureBatchSlot(self: *MtpMetalSession, slot_idx: usize) MetalError!*MtpBatchSlot {
        if (slot_idx >= MTP_MAX_BATCH_SLOTS) return error.InvalidBufferBinding;
        if (self.batch_state == null) {
            self.batch_state = try MtpBatchState.init(self.device, &self.target_weights.config);
        }
        const bs = &self.batch_state.?;
        if (bs.slots[slot_idx] == null) {
            bs.slots[slot_idx] = try MtpBatchSlot.init(self.device, &self.target_weights.config, self.max_seq, self.kv.precision);
        }
        return &bs.slots[slot_idx].?;
    }

    pub fn resetBatchSlot(self: *MtpMetalSession, slot_idx: usize) MetalError!void {
        const sl = try self.ensureBatchSlot(slot_idx);
        sl.pos = 0;
    }

    pub fn releaseBatchSlot(self: *MtpMetalSession, slot_idx: usize) void {
        if (slot_idx >= MTP_MAX_BATCH_SLOTS) return;
        if (self.batch_state) |*bs| {
            if (bs.slots[slot_idx]) |*sl| {
                sl.pos = 0;
                if (slot_idx != 0) {
                    sl.deinit();
                    bs.slots[slot_idx] = null;
                }
            }
        }
    }

    pub fn batchSlotPos(self: *const MtpMetalSession, slot_idx: usize) usize {
        if (slot_idx >= MTP_MAX_BATCH_SLOTS) return 0;
        if (self.batch_state) |*bs| {
            if (bs.slots[slot_idx]) |*sl| return sl.pos;
        }
        return 0;
    }

    pub fn rollbackBatchSlotTo(self: *MtpMetalSession, slot_idx: usize, new_pos: usize) void {
        if (slot_idx >= MTP_MAX_BATCH_SLOTS) return;
        if (self.batch_state) |*bs| {
            if (bs.slots[slot_idx]) |*sl| {
                sl.pos = @min(sl.pos, new_pos);
            }
        }
    }

    pub fn encodeRestorePrefixCheckpointToBatchSlot(
        self: *MtpMetalSession,
        ckpt_slot: usize,
        batch_slot: usize,
        blit: *metal.BlitEncoder,
    ) MetalError!bool {
        if (ckpt_slot >= MTP_MAX_PREFIX_CHECKPOINTS or batch_slot >= MTP_MAX_BATCH_SLOTS) return false;
        const ck = &(self.prefix_ckpts[ckpt_slot] orelse return false);
        if (!ck.valid or ck.saved_pos == 0 or ck.saved_pos > self.max_seq) return false;
        if (ck.precision != self.kv.precision or ck.fast_layout != (self.fast_kernels != null)) return false;

        const sl = try self.ensureBatchSlot(batch_slot);
        const cfg = &self.target_weights.config;
        const elem_bytes: usize = if (self.kv.precision == .i8) @sizeOf(i8) else @sizeOf(f32);
        if (ck.fast_layout) {
            const n_kv = cfg.num_key_value_heads;
            const rb = cfg.head_dim * elem_bytes;
            const kv_copy: u64 = @intCast(ck.saved_pos * rb);
            const sc_copy: u64 = @intCast(ck.saved_pos * @sizeOf(f32));
            for (0..n_kv) |h| {
                try blit.copy(&ck.k_cache, @intCast(h * ck.saved_pos * rb), &sl.kv.k_cache, @intCast(h * sl.kv.max_seq * rb), kv_copy);
                try blit.copy(&ck.v_cache, @intCast(h * ck.saved_pos * rb), &sl.kv.v_cache, @intCast(h * sl.kv.max_seq * rb), kv_copy);
                if (self.kv.precision == .i8) {
                    try blit.copy(&ck.k_scales.?, @intCast(h * ck.saved_pos * @sizeOf(f32)), &sl.kv.k_scales.?, @intCast(h * sl.kv.max_seq * @sizeOf(f32)), sc_copy);
                    try blit.copy(&ck.v_scales.?, @intCast(h * ck.saved_pos * @sizeOf(f32)), &sl.kv.v_scales.?, @intCast(h * sl.kv.max_seq * @sizeOf(f32)), sc_copy);
                }
            }
        } else {
            const kv_copy: u64 = @intCast(ck.saved_pos * cfg.kvDim() * elem_bytes);
            try blit.copy(&ck.k_cache, 0, &sl.kv.k_cache, 0, kv_copy);
            try blit.copy(&ck.v_cache, 0, &sl.kv.v_cache, 0, kv_copy);
            if (self.kv.precision == .i8) {
                const sc_copy: u64 = @intCast(ck.saved_pos * cfg.num_key_value_heads * @sizeOf(f32));
                try blit.copy(&ck.k_scales.?, 0, &sl.kv.k_scales.?, 0, sc_copy);
                try blit.copy(&ck.v_scales.?, 0, &sl.kv.v_scales.?, 0, sc_copy);
            }
        }
        if (ck.has_seed_hidden) {
            if (ck.seed_hidden) |*sh| {
                const d_bytes: u64 = @intCast(cfg.hidden_size * @sizeOf(f32));
                try blit.copy(sh, 0, &sl.seed_hidden, 0, d_bytes);
            }
        }
        return true;
    }

    pub fn finishRestorePrefixCheckpointToBatchSlot(self: *MtpMetalSession, ckpt_slot: usize, batch_slot: usize) void {
        if (ckpt_slot >= MTP_MAX_PREFIX_CHECKPOINTS or batch_slot >= MTP_MAX_BATCH_SLOTS) return;
        const ck = &(self.prefix_ckpts[ckpt_slot] orelse return);
        if (!ck.valid) return;
        if (self.batch_state) |*bs| {
            if (bs.slots[batch_slot]) |*sl| sl.pos = ck.saved_pos;
        }
    }

    pub fn restorePrefixCheckpointToBatchSlot(self: *MtpMetalSession, ckpt_slot: usize, batch_slot: usize) MetalError!bool {
        var cmd = try self.device.beginCommandBuffer();
        defer cmd.deinit();
        var blit = try cmd.beginBlitEncoder();
        errdefer blit.end();
        const ok = try self.encodeRestorePrefixCheckpointToBatchSlot(ckpt_slot, batch_slot, &blit);
        blit.end();
        if (!ok) return false;
        _ = try cmd.commitAndWait(null, "qwen38_mtp_restore_ckpt_to_batch");
        self.finishRestorePrefixCheckpointToBatchSlot(ckpt_slot, batch_slot);
        return true;
    }

    pub fn encodeSavePrefixCheckpointFromBatchSlot(
        self: *MtpMetalSession,
        batch_slot: usize,
        ckpt_slot: usize,
        blit: *metal.BlitEncoder,
        save_seed: bool,
    ) MetalError!bool {
        if (ckpt_slot >= MTP_MAX_PREFIX_CHECKPOINTS or batch_slot >= MTP_MAX_BATCH_SLOTS) return false;
        const bs = &(self.batch_state orelse return false);
        const sl = &(bs.slots[batch_slot] orelse return false);
        if (sl.pos == 0) return false;
        if (self.prefix_ckpts[ckpt_slot]) |*old| {
            old.deinit();
            self.prefix_ckpts[ckpt_slot] = null;
        }
        const cfg = &self.target_weights.config;
        const fast_layout = (self.fast_kernels != null);
        var ckpt = try MtpPrefixKvCheckpoint.init(self.device, cfg, sl.pos, self.kv.precision, fast_layout, save_seed);
        errdefer ckpt.deinit();

        const elem_bytes: usize = if (self.kv.precision == .i8) @sizeOf(i8) else @sizeOf(f32);
        if (fast_layout) {
            const n_kv = cfg.num_key_value_heads;
            const rb = cfg.head_dim * elem_bytes;
            const kv_copy: u64 = @intCast(sl.pos * rb);
            const sc_copy: u64 = @intCast(sl.pos * @sizeOf(f32));
            for (0..n_kv) |h| {
                try blit.copy(&sl.kv.k_cache, @intCast(h * sl.kv.max_seq * rb), &ckpt.k_cache, @intCast(h * sl.pos * rb), kv_copy);
                try blit.copy(&sl.kv.v_cache, @intCast(h * sl.kv.max_seq * rb), &ckpt.v_cache, @intCast(h * sl.pos * rb), kv_copy);
                if (self.kv.precision == .i8) {
                    try blit.copy(&sl.kv.k_scales.?, @intCast(h * sl.kv.max_seq * @sizeOf(f32)), &ckpt.k_scales.?, @intCast(h * sl.pos * @sizeOf(f32)), sc_copy);
                    try blit.copy(&sl.kv.v_scales.?, @intCast(h * sl.kv.max_seq * @sizeOf(f32)), &ckpt.v_scales.?, @intCast(h * sl.pos * @sizeOf(f32)), sc_copy);
                }
            }
        } else {
            const kv_copy: u64 = @intCast(sl.pos * cfg.kvDim() * elem_bytes);
            try blit.copy(&sl.kv.k_cache, 0, &ckpt.k_cache, 0, kv_copy);
            try blit.copy(&sl.kv.v_cache, 0, &ckpt.v_cache, 0, kv_copy);
            if (self.kv.precision == .i8) {
                const sc_copy: u64 = @intCast(sl.pos * cfg.num_key_value_heads * @sizeOf(f32));
                try blit.copy(&sl.kv.k_scales.?, 0, &ckpt.k_scales.?, 0, sc_copy);
                try blit.copy(&sl.kv.v_scales.?, 0, &ckpt.v_scales.?, 0, sc_copy);
            }
        }
        if (save_seed) {
            const d_bytes: u64 = @intCast(cfg.hidden_size * @sizeOf(f32));
            try blit.copy(&sl.seed_hidden, 0, &ckpt.seed_hidden.?, 0, d_bytes);
            ckpt.has_seed_hidden = true;
        }
        self.prefix_ckpts[ckpt_slot] = ckpt;
        return true;
    }

    pub fn finishSavePrefixCheckpointFromBatchSlot(self: *MtpMetalSession, ckpt_slot: usize) void {
        if (ckpt_slot >= MTP_MAX_PREFIX_CHECKPOINTS) return;
        if (self.prefix_ckpts[ckpt_slot]) |*c| {
            c.valid = true;
        }
    }

    pub fn savePrefixCheckpointFromBatchSlot(self: *MtpMetalSession, batch_slot: usize, ckpt_slot: usize) MetalError!bool {
        var cmd = try self.device.beginCommandBuffer();
        defer cmd.deinit();
        var blit = try cmd.beginBlitEncoder();
        errdefer blit.end();
        const ok = try self.encodeSavePrefixCheckpointFromBatchSlot(batch_slot, ckpt_slot, &blit, true);
        blit.end();
        if (!ok) return false;
        _ = try cmd.commitAndWait(null, "qwen38_mtp_save_ckpt_from_batch");
        self.finishSavePrefixCheckpointFromBatchSlot(ckpt_slot);
        return true;
    }

    pub fn encodeHandoverMainToBatchSlot(
        self: *MtpMetalSession,
        batch_slot: usize,
        seed_hidden_src: BufferSlice,
        blit: *metal.BlitEncoder,
    ) MetalError!void {
        const sl = try self.ensureBatchSlot(batch_slot);
        const cfg = &self.target_weights.config;
        const d_bytes: u64 = @intCast(cfg.hidden_size * @sizeOf(f32));
        const fast_layout = (self.fast_kernels != null);
        const elem_bytes: usize = if (self.kv.precision == .i8) @sizeOf(i8) else @sizeOf(f32);

        try blit.copy(seed_hidden_src.buffer, seed_hidden_src.offset, &sl.seed_hidden, 0, d_bytes);
        if (self.pos > 0) {
            if (fast_layout) {
                const n_kv = cfg.num_key_value_heads;
                const rb = cfg.head_dim * elem_bytes;
                const kv_copy: u64 = @intCast(self.pos * rb);
                const sc_copy: u64 = @intCast(self.pos * @sizeOf(f32));
                for (0..n_kv) |h| {
                    try blit.copy(&self.kv.k_cache, @intCast(h * self.kv.max_seq * rb), &sl.kv.k_cache, @intCast(h * sl.kv.max_seq * rb), kv_copy);
                    try blit.copy(&self.kv.v_cache, @intCast(h * self.kv.max_seq * rb), &sl.kv.v_cache, @intCast(h * sl.kv.max_seq * rb), kv_copy);
                    if (self.kv.precision == .i8) {
                        try blit.copy(&self.kv.k_scales.?, @intCast(h * self.kv.max_seq * @sizeOf(f32)), &sl.kv.k_scales.?, @intCast(h * sl.kv.max_seq * @sizeOf(f32)), sc_copy);
                        try blit.copy(&self.kv.v_scales.?, @intCast(h * self.kv.max_seq * @sizeOf(f32)), &sl.kv.v_scales.?, @intCast(h * sl.kv.max_seq * @sizeOf(f32)), sc_copy);
                    }
                }
            } else {
                const kv_copy: u64 = @intCast(self.pos * cfg.kvDim() * elem_bytes);
                try blit.copy(&self.kv.k_cache, 0, &sl.kv.k_cache, 0, kv_copy);
                try blit.copy(&self.kv.v_cache, 0, &sl.kv.v_cache, 0, kv_copy);
                if (self.kv.precision == .i8) {
                    const sc_copy: u64 = @intCast(self.pos * cfg.num_key_value_heads * @sizeOf(f32));
                    try blit.copy(&self.kv.k_scales.?, 0, &sl.kv.k_scales.?, 0, sc_copy);
                    try blit.copy(&self.kv.v_scales.?, 0, &sl.kv.v_scales.?, 0, sc_copy);
                }
            }
        }
    }

    pub fn finishHandoverMainToBatchSlot(self: *MtpMetalSession, batch_slot: usize) void {
        if (batch_slot >= MTP_MAX_BATCH_SLOTS) return;
        if (self.batch_state) |*bs| {
            if (bs.slots[batch_slot]) |*sl| sl.pos = self.pos;
        }
    }

    pub fn handoverMainToBatchSlot(self: *MtpMetalSession, batch_slot: usize, seed_hidden_src: BufferSlice) MetalError!void {
        var cmd = try self.device.beginCommandBuffer();
        defer cmd.deinit();
        var blit = try cmd.beginBlitEncoder();
        errdefer blit.end();
        try self.encodeHandoverMainToBatchSlot(batch_slot, seed_hidden_src, &blit);
        blit.end();
        _ = try cmd.commitAndWait(null, "qwen38_mtp_handover_to_batch");
        self.finishHandoverMainToBatchSlot(batch_slot);
    }

    pub fn saveBatchSlotSeedHiddens(
        self: *MtpMetalSession,
        src_buf: *const Buffer,
        seed_slots: []const usize,
        seed_src_rows: []const usize,
        bridge_slots: []const usize,
        bridge_src_rows: []const usize,
    ) MetalError!void {
        if (seed_slots.len == 0 and bridge_slots.len == 0) return;
        const d_bytes: u64 = @intCast(self.target_weights.config.hidden_size * @sizeOf(f32));
        for (seed_slots) |si| _ = try self.ensureBatchSlot(si);
        for (bridge_slots) |si| _ = try self.ensureBatchSlot(si);
        const bs = &self.batch_state.?;

        var cmd = try self.device.beginCommandBuffer();
        defer cmd.deinit();
        var blit = try cmd.beginBlitEncoder();
        errdefer blit.end();
        for (seed_slots, 0..) |si, i| {
            const sl = &bs.slots[si].?;
            try blit.copy(src_buf, @as(u64, @intCast(seed_src_rows[i])) * d_bytes, &sl.seed_hidden, 0, d_bytes);
        }
        for (bridge_slots, 0..) |si, i| {
            const sl = &bs.slots[si].?;
            try blit.copy(src_buf, @as(u64, @intCast(bridge_src_rows[i])) * d_bytes, &sl.bridge_hidden, 0, d_bytes);
        }
        blit.end();
        _ = try cmd.commitAndWait(null, "qwen38_mtp_save_batch_seeds");
    }

    /// Packed KV-only batched MTP prompt prefill across multiple batch slots + seed hidden capture.
    /// Runs `fc + k_proj + v_proj` ONCE across all packed prompt rows, then per-slot `FullKvPrepI8`.
    pub fn prefillBatchSlotsKv(
        self: *MtpMetalSession,
        slot_ids: []const usize,
        shifted_tokens: []const []const u32,
        src_hiddens: *const Buffer,
        src_row_offs: []const usize,
        base_rope_poses: []const usize,
        save_seed_slots: []const usize,
        save_seed_src_rows: []const usize,
    ) MetalRuntimeError!void {
        const cfg = &self.target_weights.config;
        const d = cfg.hidden_size;
        const d_bytes: u64 = @intCast(d * @sizeOf(f32));
        const n_kv = cfg.num_key_value_heads;
        const hd = cfg.head_dim;
        const rdim = cfg.rotaryDim();
        const kv_dim = cfg.kvDim();
        const mw = self.mtp_weights;
        const w = &mw.layer0;
        const has_nax_f16 = (self.int8_kernels != null and self.int8_kernels.?.hasNaxF16());
        const use_fast_kv = (self.fast_kernels != null);

        for (slot_ids) |si| _ = try self.ensureBatchSlot(si);
        for (save_seed_slots) |si| _ = try self.ensureBatchSlot(si);
        const bs = &self.batch_state.?;

        var total_kv_toks: usize = 0;
        for (slot_ids, 0..) |si, bi| {
            const sl = &bs.slots[si].?;
            const toks = shifted_tokens[bi];
            if (sl.pos + toks.len > self.max_seq) return error.ContextLengthExceeded;
            for (toks) |t| {
                if (t >= cfg.vocab_size) return error.InvalidTokenId;
            }
            total_kv_toks += toks.len;
        }

        if (total_kv_toks == 0) {
            if (save_seed_slots.len > 0) {
                try self.saveBatchSlotSeedHiddens(src_hiddens, save_seed_slots, save_seed_src_rows, &.{}, &.{});
            }
            return;
        }

        if (self.prefill_scratch == null) {
            self.prefill_scratch = try MtpPrefillScratch.init(self.device, cfg);
        }
        const ps = &self.prefill_scratch.?;

        // Fast packed path when all slots fit in one `MTP_PREFILL_CHUNK` (always true for <=1024-tok prefill chunks!)
        if (total_kv_toks <= MTP_PREFILL_CHUNK and use_fast_kv and self.kv.precision == .i8 and hd <= 256) {
            const tok_dst = try ps.tok_buf.asSliceMut(u32);
            var pack_off: usize = 0;
            var slot_pack_off: [MTP_MAX_BATCH_SLOTS]usize = undefined;
            for (0..slot_ids.len) |bi| {
                slot_pack_off[bi] = pack_off;
                const toks = shifted_tokens[bi];
                if (toks.len > 0) {
                    @memcpy(tok_dst[pack_off .. pack_off + toks.len], toks);
                    pack_off += toks.len;
                }
            }
            const use_nax = has_nax_f16 and total_kv_toks >= Int8KernelLib.nax_f16_min_m;

            var cmd = try self.device.beginCommandBuffer();
            defer cmd.deinit();

            // 1. Blit seed hiddens + pack non-contiguous source hiddens into `ps.normed` (reused as packed prev_hid)
            {
                var blit = try cmd.beginBlitEncoder();
                errdefer blit.end();
                for (save_seed_slots, 0..) |si, i| {
                    const sl = &bs.slots[si].?;
                    try blit.copy(src_hiddens, @as(u64, @intCast(save_seed_src_rows[i])) * d_bytes, &sl.seed_hidden, 0, d_bytes);
                }
                for (0..slot_ids.len) |bi| {
                    const n_tok = shifted_tokens[bi].len;
                    if (n_tok == 0) continue;
                    try blit.copy(
                        src_hiddens,
                        @as(u64, @intCast(src_row_offs[bi])) * d_bytes,
                        &ps.normed,
                        @as(u64, @intCast(slot_pack_off[bi])) * d_bytes,
                        @as(u64, @intCast(n_tok)) * d_bytes,
                    );
                }
                blit.end();
            }

            // 2. Packed `fc + k_proj + v_proj` ONCE across all slots, then concurrent per-slot `FullKvPrepI8`!
            var enc = try cmd.beginComputeEncoderConcurrent();
            errdefer enc.end();

            try self.qwen38_kernels.encodeMtpPrepCombine(
                &enc,
                BufferSlice.whole(&ps.tok_buf),
                BufferSlice.whole(&self.target_weights.embed_tokens),
                self.target_weights.embed_is_f16,
                BufferSlice.whole(&ps.normed),
                BufferSlice.whole(&mw.pre_fc_norm_embedding),
                BufferSlice.whole(&mw.pre_fc_norm_hidden),
                BufferSlice.whole(&ps.concat_buf),
                total_kv_toks,
                cfg.vocab_size,
                d,
                cfg.rms_norm_eps,
            );
            enc.memoryBarrier();

            var fc_f16: ?BufferSlice = null;
            if (use_nax and mw.fc == .i8 and !mw.fc.i8.is_hint8) {
                try self.int8_kernels.?.encodeCastF32ToF16(&enc, BufferSlice.whole(&ps.concat_buf), BufferSlice.whole(&ps.x_f16), total_kv_toks * 2 * d);
                enc.memoryBarrier();
                fc_f16 = BufferSlice.whole(&ps.x_f16);
            }
            try gdn_metal.encodeLinearDispatch(self.photon_kernels, self.qwen38_kernels, self.int8_kernels, &enc, BufferSlice.whole(&ps.concat_buf), fc_f16, &mw.fc, BufferSlice.whole(&ps.hidden), total_kv_toks, d, 2 * d);
            enc.memoryBarrier();

            var kv_f16: ?BufferSlice = null;
            if (use_nax and w.k_proj == .i8 and !w.k_proj.i8.is_hint8) {
                try self.photon_kernels.encodeRmsNormToF16(&enc, BufferSlice.whole(&ps.hidden), BufferSlice.whole(&w.input_layernorm), BufferSlice.whole(&ps.x_f16), total_kv_toks, d, cfg.rms_norm_eps);
                kv_f16 = BufferSlice.whole(&ps.x_f16);
            } else {
                try self.photon_kernels.encodeRmsNorm(&enc, BufferSlice.whole(&ps.hidden), BufferSlice.whole(&w.input_layernorm), BufferSlice.whole(&ps.normed), total_kv_toks, d, cfg.rms_norm_eps);
            }
            enc.memoryBarrier();

            try gdn_metal.encodeLinearDispatch(self.photon_kernels, self.qwen38_kernels, self.int8_kernels, &enc, BufferSlice.whole(&ps.normed), kv_f16, &w.k_proj, BufferSlice.whole(&ps.k_buf), total_kv_toks, kv_dim, d);
            try gdn_metal.encodeLinearDispatch(self.photon_kernels, self.qwen38_kernels, self.int8_kernels, &enc, BufferSlice.whole(&ps.normed), kv_f16, &w.v_proj, BufferSlice.whole(&ps.v_buf), total_kv_toks, kv_dim, d);
            enc.memoryBarrier();

            for (slot_ids, 0..) |si, bi| {
                const n_tok = shifted_tokens[bi].len;
                if (n_tok == 0) continue;
                const sl = &bs.slots[si].?;
                const kv_off: u64 = @intCast(slot_pack_off[bi] * kv_dim * @sizeOf(f32));
                try self.qwen38_kernels.encodeFullKvPrepI8(
                    &enc,
                    BufferSlice.at(&ps.k_buf, kv_off),
                    BufferSlice.at(&ps.v_buf, kv_off),
                    BufferSlice.whole(&w.k_norm),
                    BufferSlice.whole(&sl.kv.k_cache),
                    BufferSlice.whole(&sl.kv.v_cache),
                    BufferSlice.whole(&sl.kv.k_scales.?),
                    BufferSlice.whole(&sl.kv.v_scales.?),
                    n_tok,
                    n_kv,
                    hd,
                    rdim,
                    sl.pos,
                    base_rope_poses[bi],
                    sl.kv.max_seq,
                    cfg.rms_norm_eps,
                    cfg.rope_theta,
                    cfg.rope_yarn_factor,
                    cfg.rope_yarn_orig_max_pos,
                    cfg.rope_yarn_beta_fast,
                    cfg.rope_yarn_beta_slow,
                );
            }
            enc.end();
            _ = try cmd.commitAndWait(null, "qwen38_mtp_prefill_batch_kv");
            for (slot_ids, 0..) |si, bi| {
                bs.slots[si].?.pos += shifted_tokens[bi].len;
            }
            return;
        }

        // Generic chunked fallback for oversized batches
        if (save_seed_slots.len > 0) {
            try self.saveBatchSlotSeedHiddens(src_hiddens, save_seed_slots, save_seed_src_rows, &.{}, &.{});
        }
        for (slot_ids, 0..) |si, bi| {
            const toks = shifted_tokens[bi];
            if (toks.len == 0) continue;
            var off: usize = 0;
            while (off < toks.len) {
                const take = @min(MTP_PREFILL_CHUNK, toks.len - off);
                try self.prefillBatchSlotsKv(
                    &.{si},
                    &.{toks[off .. off + take]},
                    src_hiddens,
                    &.{src_row_offs[bi] + off},
                    &.{base_rope_poses[bi] + off},
                    &.{},
                    &.{},
                );
                off += take;
            }
        }
    }

    fn encodeBatchBodyOnEncoder(
        self: *const MtpMetalSession,
        bs: *const MtpBatchState,
        qb: *const MtpQ4Body,
        fk: *const Qwen38FastKernelLib,
        enc: *metal.ComputeEncoder,
        slot_ids: []const usize,
        tok_slice: BufferSlice,
        prev_hiddens: BufferSlice,
        rope_poses: []const usize,
        kv_poses: []const usize,
    ) MetalRuntimeError!void {
        const b_len = slot_ids.len;
        const cfg = &self.target_weights.config;
        const d = cfg.hidden_size;
        const ff = cfg.intermediate_size;
        const n_heads = cfg.num_attention_heads;
        const n_kv = cfg.num_key_value_heads;
        const hd = cfg.head_dim;
        const rdim = cfg.rotaryDim();
        const q_dim = cfg.qDim();
        const q_proj_out = cfg.qProjOutDim();
        const kv_dim = cfg.kvDim();
        const mw = self.mtp_weights;
        const w = &mw.layer0;
        const cur_in = BufferSlice.whole(&bs.hidden_a);
        const cur_out = BufferSlice.whole(&bs.hidden_b);

        // 1. Batched embed + pre_fc_norm + concat -> Q4-G64 `fc` (reads weights ONCE across B slots!)
        try self.qwen38_kernels.encodeMtpPrepCombine(
            enc,
            tok_slice,
            BufferSlice.whole(&self.target_weights.embed_tokens),
            self.target_weights.embed_is_f16,
            prev_hiddens,
            BufferSlice.whole(&mw.pre_fc_norm_embedding),
            BufferSlice.whole(&mw.pre_fc_norm_hidden),
            BufferSlice.whole(&bs.concat_buf),
            b_len,
            cfg.vocab_size,
            d,
            cfg.rms_norm_eps,
        );
        enc.memoryBarrier();
        try self.qwen38_kernels.encodeGemvQ4G64Batch(enc, BufferSlice.whole(&bs.concat_buf), BufferSlice.whole(&qb.fc.w), BufferSlice.whole(&qb.fc.sb), null, cur_in, b_len, d, 2 * d);
        enc.memoryBarrier();

        // 2. input_layernorm + batched Q4-G64 QKV (reads QKV weights ONCE across B slots!)
        try self.photon_kernels.encodeRmsNorm(enc, cur_in, BufferSlice.whole(&w.input_layernorm), BufferSlice.whole(&bs.normed), b_len, d, cfg.rms_norm_eps);
        enc.memoryBarrier();
        const q_dst = if (cfg.attn_output_gate) BufferSlice.whole(&bs.q_gate_buf) else BufferSlice.whole(&bs.q_buf);
        const q_n = if (cfg.attn_output_gate) q_proj_out else q_dim;
        try self.qwen38_kernels.encodeGemvQ4G64QkvBatch(
            enc,
            BufferSlice.whole(&bs.normed),
            BufferSlice.whole(&qb.q_proj.w),
            BufferSlice.whole(&qb.q_proj.sb),
            BufferSlice.whole(&qb.k_proj.w),
            BufferSlice.whole(&qb.k_proj.sb),
            BufferSlice.whole(&qb.v_proj.w),
            BufferSlice.whole(&qb.v_proj.sb),
            q_dst,
            BufferSlice.whole(&bs.k_buf),
            BufferSlice.whole(&bs.v_buf),
            b_len,
            q_n,
            kv_dim,
            d,
        );
        enc.memoryBarrier();

        // 3. Concurrent per-slot Q/K prep + KV write across all B slots!
        for (slot_ids, 0..) |si, bi| {
            const sl = &bs.slots[si].?;
            const q_src_b = if (cfg.attn_output_gate)
                BufferSlice.at(&bs.q_gate_buf, @intCast(bi * q_proj_out * @sizeOf(f32)))
            else
                BufferSlice.at(&bs.q_buf, @intCast(bi * q_dim * @sizeOf(f32)));
            const q_out_b = BufferSlice.at(&bs.q_buf, @intCast(bi * q_dim * @sizeOf(f32)));
            const gate_out_b = BufferSlice.at(&bs.gate_buf, @intCast(bi * q_dim * @sizeOf(f32)));
            const k_b = BufferSlice.at(&bs.k_buf, @intCast(bi * kv_dim * @sizeOf(f32)));
            const v_b = BufferSlice.at(&bs.v_buf, @intCast(bi * kv_dim * @sizeOf(f32)));

            try self.qwen38_kernels.encodeFullQPrep(
                enc,
                q_src_b,
                BufferSlice.whole(&w.q_norm),
                q_out_b,
                gate_out_b,
                1,
                n_heads,
                hd,
                rdim,
                rope_poses[bi],
                cfg.attn_output_gate,
                cfg.rms_norm_eps,
                cfg.rope_theta,
                cfg.rope_yarn_factor,
                cfg.rope_yarn_orig_max_pos,
                cfg.rope_yarn_beta_fast,
                cfg.rope_yarn_beta_slow,
            );
            try self.qwen38_kernels.encodeFullKvPrepI8(
                enc,
                k_b,
                v_b,
                BufferSlice.whole(&w.k_norm),
                BufferSlice.whole(&sl.kv.k_cache),
                BufferSlice.whole(&sl.kv.v_cache),
                BufferSlice.whole(&sl.kv.k_scales.?),
                BufferSlice.whole(&sl.kv.v_scales.?),
                1,
                n_kv,
                hd,
                rdim,
                kv_poses[bi],
                rope_poses[bi],
                sl.kv.max_seq,
                cfg.rms_norm_eps,
                cfg.rope_theta,
                cfg.rope_yarn_factor,
                cfg.rope_yarn_orig_max_pos,
                cfg.rope_yarn_beta_fast,
                cfg.rope_yarn_beta_slow,
            );
        }
        enc.memoryBarrier();

        // 4. Concurrent Split-K Stage 1 across all B slots -> ONE shared barrier -> Split-K Merge!
        const po_stride: u64 = @intCast(32 * n_heads * hd * @sizeOf(f32));
        const pml_stride: u64 = @intCast(32 * n_heads * 2 * @sizeOf(f32));
        var slot_splits: [MTP_MAX_BATCH_SLOTS]usize = undefined;
        var slot_needs_merge: [MTP_MAX_BATCH_SLOTS]bool = @splat(false);
        var any_merge = false;

        for (slot_ids, 0..) |si, bi| {
            const sl = &bs.slots[si].?;
            const kv_len = kv_poses[bi] + 1;
            const decode_splits: usize = if (kv_len < 384) 1 else @min(@as(usize, 32), @max(@as(usize, 2), kv_len / 128));
            slot_splits[bi] = decode_splits;
            const nm = try fk.encodeDenseSdpaDecodeSplitKI8Stage1(
                enc,
                BufferSlice.at(&bs.q_buf, @intCast(bi * q_dim * @sizeOf(f32))),
                BufferSlice.whole(&sl.kv.k_cache),
                BufferSlice.whole(&sl.kv.v_cache),
                BufferSlice.whole(&sl.kv.k_scales.?),
                BufferSlice.whole(&sl.kv.v_scales.?),
                BufferSlice.at(&bs.splitk_partial_out, @as(u64, @intCast(bi)) * po_stride),
                BufferSlice.at(&bs.splitk_partial_ml, @as(u64, @intCast(bi)) * pml_stride),
                BufferSlice.at(&bs.attn_out, @intCast(bi * q_dim * @sizeOf(f32))),
                1,
                kv_len,
                n_heads,
                n_kv,
                hd,
                kv_poses[bi],
                32,
                sl.kv.max_seq,
                decode_splits,
            );
            slot_needs_merge[bi] = nm;
            if (nm) any_merge = true;
        }
        enc.memoryBarrier();
        if (any_merge) {
            for (0..b_len) |bi| {
                if (!slot_needs_merge[bi]) continue;
                try fk.encodeSplitKMerge(
                    enc,
                    BufferSlice.at(&bs.splitk_partial_out, @as(u64, @intCast(bi)) * po_stride),
                    BufferSlice.at(&bs.splitk_partial_ml, @as(u64, @intCast(bi)) * pml_stride),
                    BufferSlice.at(&bs.attn_out, @intCast(bi * q_dim * @sizeOf(f32))),
                    1,
                    n_heads,
                    hd,
                    slot_splits[bi],
                );
            }
            enc.memoryBarrier();
        }

        if (cfg.attn_output_gate) {
            try self.qwen38_kernels.encodeApplySigmoidGate(enc, BufferSlice.whole(&bs.attn_out), BufferSlice.whole(&bs.gate_buf), b_len * q_dim);
            enc.memoryBarrier();
        }

        // 5. Batched Q4-G64 o_proj + res, RMSNorm, SwiGLU, mlp_down + res, final MTP norm!
        try self.qwen38_kernels.encodeGemvQ4G64Batch(enc, BufferSlice.whole(&bs.attn_out), BufferSlice.whole(&qb.o_proj.w), BufferSlice.whole(&qb.o_proj.sb), cur_in, cur_out, b_len, d, q_dim);
        enc.memoryBarrier();
        try self.photon_kernels.encodeRmsNorm(enc, cur_out, BufferSlice.whole(&w.post_attention_layernorm), BufferSlice.whole(&bs.normed), b_len, d, cfg.rms_norm_eps);
        enc.memoryBarrier();
        try self.qwen38_kernels.encodeGemvQ4G64SwiGluBatch(enc, BufferSlice.whole(&bs.normed), BufferSlice.whole(&qb.mlp_gate.w), BufferSlice.whole(&qb.mlp_gate.sb), BufferSlice.whole(&qb.mlp_up.w), BufferSlice.whole(&qb.mlp_up.sb), BufferSlice.whole(&bs.ffn_gate), b_len, ff, d);
        enc.memoryBarrier();
        try self.qwen38_kernels.encodeGemvQ4G64Batch(enc, BufferSlice.whole(&bs.ffn_gate), BufferSlice.whole(&qb.mlp_down.w), BufferSlice.whole(&qb.mlp_down.sb), cur_out, cur_in, b_len, d, ff);
        enc.memoryBarrier();
        try self.photon_kernels.encodeRmsNorm(enc, cur_in, BufferSlice.whole(&mw.norm), BufferSlice.whole(&bs.normed), b_len, d, cfg.rms_norm_eps);
        enc.memoryBarrier();
    }

    /// Single-CB Batched Q4-G64 + Windowed Coarse-2 MTP-N Chain across `B = 1..8` active batch slots!
    /// Reads all 239 MB Q4-G64 MTP body weights & windowed 2-bit Coarse-2 LM head ONCE across all B slots!
    /// Optionally fuses pending all-accepted KV bridges at step `-1` inside the SAME CommandBuffer.
    pub fn draftBatchChain(
        self: *MtpMetalSession,
        slot_ids: []const usize,
        anchor_tokens: []const u32,
        base_rope_poses: []const usize,
        k: usize,
        samplings: []const SamplingConfig,
        rngs: []const *SplitMix64,
        vocab_window: dflash2.DFlash2DraftVocabWindow,
        bridge_tokens: []const ?u32,
        bridge_rope_poses: []const usize,
        out_results: []MtpChainDraftResult,
    ) DrafterError!bool {
        const b_len = slot_ids.len;
        if (b_len == 0 or b_len > MTP_MAX_BATCH_SLOTS or k == 0 or k > MAX_MTP_CHAIN_K) return false;
        const fk = self.fast_kernels orelse return false;
        const cfg = &self.target_weights.config;
        if (self.kv.precision != .i8 or cfg.head_dim > 256) return false;
        const qb = self.ensureQ4Body() orelse return false;
        const c2 = self.ensureCoarse2() orelse return false;

        for (slot_ids) |si| _ = try self.ensureBatchSlot(si);
        const bs = &self.batch_state.?;
        const d = cfg.hidden_size;
        const d_bytes: u64 = @intCast(d * @sizeOf(f32));
        const lm = self.target_weights.lm_head.?.i8;
        var any_stochastic = false;
        for (samplings) |sc| {
            if (sc.mode != .greedy) {
                any_stochastic = true;
                break;
            }
        }
        const cand_k: usize = @min(if (any_stochastic) @as(usize, 64) else @as(usize, 32), cfg.vocab_size);

        var br_slots: [MTP_MAX_BATCH_SLOTS]usize = undefined;
        var br_ropes: [MTP_MAX_BATCH_SLOTS]usize = undefined;
        var br_kv_poses: [MTP_MAX_BATCH_SLOTS]usize = undefined;
        var br_count: usize = 0;
        var step_kv_base: [MTP_MAX_BATCH_SLOTS]usize = undefined;

        const tok_mem = try bs.tok_buf.asSliceMut(u32);
        const br_tok_mem = try bs.bridge_tok_buf.asSliceMut(u32);

        for (slot_ids, 0..) |si, bi| {
            const sl = &bs.slots[si].?;
            if (anchor_tokens[bi] >= cfg.vocab_size) return error.InvalidTokenId;
            tok_mem[bi] = anchor_tokens[bi];
            var br_extra: usize = 0;
            if (bridge_tokens[bi]) |bt| {
                if (bt >= cfg.vocab_size) return error.InvalidTokenId;
                br_tok_mem[br_count] = bt;
                br_slots[br_count] = si;
                br_ropes[br_count] = bridge_rope_poses[bi];
                br_kv_poses[br_count] = sl.pos;
                br_count += 1;
                br_extra = 1;
            }
            if (sl.pos + br_extra + k > self.max_seq) return error.ContextLengthExceeded;
            step_kv_base[bi] = sl.pos + br_extra;
        }

        // Pre-populate per-step per-slot sampling params (fresh RNG draws for stochastic slots)
        const sp_mem = try bs.sample_params.asSliceMut(gdn_metal.MtpBatchSlotSampleParam);
        for (0..k) |step| {
            for (0..b_len) |bi| {
                const sc = samplings[bi];
                const greedy = (sc.mode == .greedy);
                const out_tk: usize = if (greedy)
                    1
                else if (sc.top_k) |tk|
                    @max(@as(usize, 1), @min(tk, cand_k))
                else
                    cand_k;
                const inv_t: f32 = if (!greedy and sc.temperature > 0.0 and std.math.isFinite(sc.temperature))
                    1.0 / sc.temperature
                else
                    1.0;
                sp_mem[step * MTP_MAX_BATCH_SLOTS + bi] = .{
                    .is_stochastic = if (greedy) 0 else 1,
                    .top_k_out = @intCast(out_tk),
                    .inv_temp = inv_t,
                    .top_p = sc.top_p,
                    .min_p = sc.min_p,
                    .u_rand = if (greedy) 0.0 else @floatCast(rngs[bi].nextUnitF64()),
                };
            }
        }

        const win_prefix: usize = if (vocab_window.prefix_len == 0 or vocab_window.prefix_len >= cfg.vocab_size)
            cfg.vocab_size
        else
            vocab_window.prefix_len;
        const win_tail: usize = if (win_prefix >= cfg.vocab_size)
            cfg.vocab_size
        else if (vocab_window.tail_start <= win_prefix)
            win_prefix
        else
            @min(vocab_window.tail_start, cfg.vocab_size);

        var cmd = try self.device.beginCommandBuffer();
        defer cmd.deinit();

        // 1. Blit bridge + active seed hiddens into contiguous `bs.seed_h_buf`
        {
            var blit = try cmd.beginBlitEncoder();
            errdefer blit.end();
            for (0..br_count) |j| {
                const sl = &bs.slots[br_slots[j]].?;
                try blit.copy(&sl.bridge_hidden, 0, &bs.seed_h_buf, @as(u64, @intCast(j)) * d_bytes, d_bytes);
            }
            for (slot_ids, 0..) |si, bi| {
                const sl = &bs.slots[si].?;
                try blit.copy(&sl.seed_hidden, 0, &bs.seed_h_buf, @as(u64, @intCast(br_count + bi)) * d_bytes, d_bytes);
            }
            blit.end();
        }

        // 2. Single concurrent compute encoder: optional bridge + K chained MTP steps across all B slots!
        var enc = try cmd.beginComputeEncoderConcurrent();
        errdefer enc.end();

        if (br_count > 0) {
            try self.encodeBatchBodyOnEncoder(
                bs,
                qb,
                fk,
                &enc,
                br_slots[0..br_count],
                BufferSlice.whole(&bs.bridge_tok_buf),
                BufferSlice.whole(&bs.seed_h_buf),
                br_ropes[0..br_count],
                br_kv_poses[0..br_count],
            );
        }

        var cur_hid = BufferSlice.at(&bs.seed_h_buf, @as(u64, @intCast(br_count)) * d_bytes);
        var step_ropes: [MTP_MAX_BATCH_SLOTS]usize = undefined;
        var step_kvs: [MTP_MAX_BATCH_SLOTS]usize = undefined;
        for (0..k) |step| {
            for (0..b_len) |bi| {
                step_ropes[bi] = base_rope_poses[bi] + step;
                step_kvs[bi] = step_kv_base[bi] + step;
            }
            try self.encodeBatchBodyOnEncoder(
                bs,
                qb,
                fk,
                &enc,
                slot_ids,
                BufferSlice.whole(&bs.tok_buf),
                cur_hid,
                step_ropes[0..b_len],
                step_kvs[0..b_len],
            );
            const sp_slice = BufferSlice.at(&bs.sample_params, @intCast(step * MTP_MAX_BATCH_SLOTS * @sizeOf(gdn_metal.MtpBatchSlotSampleParam)));
            try self.qwen38_kernels.encodeCoarse2FusedRescoreAndSampleMtpBatch(
                &enc,
                BufferSlice.whole(&bs.normed),
                BufferSlice.whole(&c2.coarse_w),
                BufferSlice.whole(&c2.coarse_sb),
                lm.weightsSlice(),
                lm.scalesSlice(),
                BufferSlice.whole(&bs.part_ids),
                BufferSlice.whole(&bs.part_vals),
                BufferSlice.whole(&bs.cand_ids),
                BufferSlice.whole(&bs.rescored_vals),
                sp_slice,
                BufferSlice.whole(&bs.tok_buf),
                BufferSlice.whole(&bs.out_tokens),
                BufferSlice.whole(&bs.out_top1_probs),
                BufferSlice.whole(&bs.out_topk_ids),
                BufferSlice.whole(&bs.out_topk_probs),
                BufferSlice.whole(&bs.out_topk_lens),
                b_len,
                cfg.vocab_size,
                d,
                cand_k,
                win_prefix,
                win_tail,
                step,
            );
            if (step + 1 < k) {
                enc.memoryBarrier();
                cur_hid = BufferSlice.whole(&bs.normed);
            }
        }
        enc.end();
        _ = try cmd.commitAndWait(null, "qwen38_mtp_batch_chain");

        const gpu_toks = try bs.out_tokens.asSliceConst(u32);
        const gpu_p1 = try bs.out_top1_probs.asSliceConst(f32);
        const gpu_ids = try bs.out_topk_ids.asSliceConst(u32);
        const gpu_probs = try bs.out_topk_probs.asSliceConst(f32);
        const gpu_lens = try bs.out_topk_lens.asSliceConst(u32);

        for (slot_ids, 0..) |si, bi| {
            bs.slots[si].?.pos = step_kv_base[bi] + k;
            var res = MtpChainDraftResult{ .saved_pos = step_kv_base[bi], .len = k };
            for (0..k) |step| {
                const slot_idx_flat = bi * MAX_MTP_CHAIN_K + step;
                res.tokens[step] = gpu_toks[slot_idx_flat];
                res.top1_probs[step] = gpu_p1[slot_idx_flat];
                const n_k = @min(@as(usize, @intCast(gpu_lens[slot_idx_flat])), MTP_SPARSE_TOP_K);
                res.topk_lens[step] = n_k;
                const base = slot_idx_flat * MTP_SPARSE_TOP_K;
                @memcpy(res.topk_ids[step][0..n_k], gpu_ids[base .. base + n_k]);
                for (0..n_k) |ti| {
                    res.topk_probs[step][ti] = @floatCast(gpu_probs[base + ti]);
                }
            }
            out_results[bi] = res;
        }
        return true;
    }

    /// Packed KV-only refresh helper for multiple batch slots inside an already-open ComputeEncoder.
    /// `ps.tok_buf[0..total_toks]` and `ps.normed[0..total_toks]` must already be populated.
    fn encodeBatchSlotsKvRefreshOnEncoder(
        self: *const MtpMetalSession,
        bs: *const MtpBatchState,
        ps: *const MtpPrefillScratch,
        qb: ?*const MtpQ4Body,
        enc: *metal.ComputeEncoder,
        slot_ids: []const usize,
        slot_pack_off: []const usize,
        slot_counts: []const usize,
        slot_rope_bases: []const usize,
        total_kv_toks: usize,
    ) MetalRuntimeError!void {
        if (total_kv_toks == 0) return;
        const cfg = &self.target_weights.config;
        const d = cfg.hidden_size;
        const n_kv = cfg.num_key_value_heads;
        const hd = cfg.head_dim;
        const rdim = cfg.rotaryDim();
        const kv_dim = cfg.kvDim();
        const mw = self.mtp_weights;
        const w = &mw.layer0;
        const has_nax_f16 = (self.int8_kernels != null and self.int8_kernels.?.hasNaxF16());
        const use_nax = has_nax_f16 and total_kv_toks >= Int8KernelLib.nax_f16_min_m;

        try self.qwen38_kernels.encodeMtpPrepCombine(
            enc,
            BufferSlice.whole(&ps.tok_buf),
            BufferSlice.whole(&self.target_weights.embed_tokens),
            self.target_weights.embed_is_f16,
            BufferSlice.whole(&ps.normed),
            BufferSlice.whole(&mw.pre_fc_norm_embedding),
            BufferSlice.whole(&mw.pre_fc_norm_hidden),
            BufferSlice.whole(&ps.concat_buf),
            total_kv_toks,
            cfg.vocab_size,
            d,
            cfg.rms_norm_eps,
        );
        enc.memoryBarrier();

        if (qb != null and total_kv_toks <= 8) {
            const q4 = qb.?;
            try self.qwen38_kernels.encodeGemvQ4G64Batch(enc, BufferSlice.whole(&ps.concat_buf), BufferSlice.whole(&q4.fc.w), BufferSlice.whole(&q4.fc.sb), null, BufferSlice.whole(&ps.hidden), total_kv_toks, d, 2 * d);
            enc.memoryBarrier();
            try self.photon_kernels.encodeRmsNorm(enc, BufferSlice.whole(&ps.hidden), BufferSlice.whole(&w.input_layernorm), BufferSlice.whole(&ps.normed), total_kv_toks, d, cfg.rms_norm_eps);
            enc.memoryBarrier();
            try self.qwen38_kernels.encodeGemvQ4G64Batch(enc, BufferSlice.whole(&ps.normed), BufferSlice.whole(&q4.k_proj.w), BufferSlice.whole(&q4.k_proj.sb), null, BufferSlice.whole(&ps.k_buf), total_kv_toks, kv_dim, d);
            try self.qwen38_kernels.encodeGemvQ4G64Batch(enc, BufferSlice.whole(&ps.normed), BufferSlice.whole(&q4.v_proj.w), BufferSlice.whole(&q4.v_proj.sb), null, BufferSlice.whole(&ps.v_buf), total_kv_toks, kv_dim, d);
            enc.memoryBarrier();
        } else {
            var fc_f16: ?BufferSlice = null;
            if (use_nax and mw.fc == .i8 and !mw.fc.i8.is_hint8) {
                try self.int8_kernels.?.encodeCastF32ToF16(enc, BufferSlice.whole(&ps.concat_buf), BufferSlice.whole(&ps.x_f16), total_kv_toks * 2 * d);
                enc.memoryBarrier();
                fc_f16 = BufferSlice.whole(&ps.x_f16);
            }
            try gdn_metal.encodeLinearDispatch(self.photon_kernels, self.qwen38_kernels, self.int8_kernels, enc, BufferSlice.whole(&ps.concat_buf), fc_f16, &mw.fc, BufferSlice.whole(&ps.hidden), total_kv_toks, d, 2 * d);
            enc.memoryBarrier();

            var kv_f16: ?BufferSlice = null;
            if (use_nax and w.k_proj == .i8 and !w.k_proj.i8.is_hint8) {
                try self.photon_kernels.encodeRmsNormToF16(enc, BufferSlice.whole(&ps.hidden), BufferSlice.whole(&w.input_layernorm), BufferSlice.whole(&ps.x_f16), total_kv_toks, d, cfg.rms_norm_eps);
                kv_f16 = BufferSlice.whole(&ps.x_f16);
            } else {
                try self.photon_kernels.encodeRmsNorm(enc, BufferSlice.whole(&ps.hidden), BufferSlice.whole(&w.input_layernorm), BufferSlice.whole(&ps.normed), total_kv_toks, d, cfg.rms_norm_eps);
            }
            enc.memoryBarrier();

            try gdn_metal.encodeLinearDispatch(self.photon_kernels, self.qwen38_kernels, self.int8_kernels, enc, BufferSlice.whole(&ps.normed), kv_f16, &w.k_proj, BufferSlice.whole(&ps.k_buf), total_kv_toks, kv_dim, d);
            try gdn_metal.encodeLinearDispatch(self.photon_kernels, self.qwen38_kernels, self.int8_kernels, enc, BufferSlice.whole(&ps.normed), kv_f16, &w.v_proj, BufferSlice.whole(&ps.v_buf), total_kv_toks, kv_dim, d);
            enc.memoryBarrier();
        }

        for (slot_ids, 0..) |si, bi| {
            const n_tok = slot_counts[bi];
            if (n_tok == 0) continue;
            const sl = &bs.slots[si].?;
            const kv_off: u64 = @intCast(slot_pack_off[bi] * kv_dim * @sizeOf(f32));
            try self.qwen38_kernels.encodeFullKvPrepI8(
                enc,
                BufferSlice.at(&ps.k_buf, kv_off),
                BufferSlice.at(&ps.v_buf, kv_off),
                BufferSlice.whole(&w.k_norm),
                BufferSlice.whole(&sl.kv.k_cache),
                BufferSlice.whole(&sl.kv.v_cache),
                BufferSlice.whole(&sl.kv.k_scales.?),
                BufferSlice.whole(&sl.kv.v_scales.?),
                n_tok,
                n_kv,
                hd,
                rdim,
                sl.pos,
                slot_rope_bases[bi],
                sl.kv.max_seq,
                cfg.rms_norm_eps,
                cfg.rope_theta,
                cfg.rope_yarn_factor,
                cfg.rope_yarn_orig_max_pos,
                cfg.rope_yarn_beta_fast,
                cfg.rope_yarn_beta_slow,
            );
        }
    }

    /// Single-CB Zero-Drift Batched Q4-G64 + Windowed Coarse-2 MTP-N Chain across `B = 1..8` slots!
    /// Folds deferred `seed_hidden` blits (eliminating the post-verify `saveBatchSlotSeedHiddens` CB!)
    /// AND exact Target-hidden KV refresh of accepted draft tokens into the SAME CommandBuffer, and
    /// pins each slot's `sl.pos = step_kv_base[bi] + 1` (step 0 exact KV only -> zero drift!).
    pub fn draftBatchChainZeroDrift(
        self: *MtpMetalSession,
        slot_ids: []const usize,
        anchor_tokens: []const u32,
        base_rope_poses: []const usize,
        k: usize,
        samplings: []const SamplingConfig,
        rngs: []const *SplitMix64,
        vocab_window: dflash2.DFlash2DraftVocabWindow,
        deferred_src_buf: ?*const Buffer,
        deferred_seed_rows: []const ?usize,
        refreshes: []const MtpBatchPendingRefresh,
        out_results: []MtpChainDraftResult,
    ) DrafterError!bool {
        const b_len = slot_ids.len;
        if (b_len == 0 or b_len > MTP_MAX_BATCH_SLOTS or k == 0 or k > MAX_MTP_CHAIN_K) return false;
        const fk = self.fast_kernels orelse return false;
        const cfg = &self.target_weights.config;
        if (self.kv.precision != .i8 or cfg.head_dim > 256) return false;
        const qb = self.ensureQ4Body() orelse return false;
        const c2 = self.ensureCoarse2() orelse return false;

        for (slot_ids) |si| _ = try self.ensureBatchSlot(si);
        const bs = &self.batch_state.?;
        const d = cfg.hidden_size;
        const d_bytes: u64 = @intCast(d * @sizeOf(f32));
        const lm = self.target_weights.lm_head.?.i8;
        var any_stochastic = false;
        for (samplings) |sc| {
            if (sc.mode != .greedy) {
                any_stochastic = true;
                break;
            }
        }
        const cand_k: usize = @min(if (any_stochastic) @as(usize, 64) else @as(usize, 32), cfg.vocab_size);

        var total_refresh_toks: usize = 0;
        var slot_pack_off: [MTP_MAX_BATCH_SLOTS]usize = @splat(0);
        var slot_refresh_cnt: [MTP_MAX_BATCH_SLOTS]usize = @splat(0);
        var slot_refresh_rope: [MTP_MAX_BATCH_SLOTS]usize = @splat(0);
        var step_kv_base: [MTP_MAX_BATCH_SLOTS]usize = undefined;

        const tok_mem = try bs.tok_buf.asSliceMut(u32);
        for (slot_ids, 0..) |si, bi| {
            const sl = &bs.slots[si].?;
            if (anchor_tokens[bi] >= cfg.vocab_size) return error.InvalidTokenId;
            tok_mem[bi] = anchor_tokens[bi];
            const rc = refreshes[bi].count;
            if (rc > MAX_MTP_REFRESH_TOKENS) return error.InvalidConfig;
            for (0..rc) |ri| {
                if (refreshes[bi].tokens[ri] >= cfg.vocab_size) return error.InvalidTokenId;
            }
            if (sl.pos + rc + k > self.max_seq) return error.ContextLengthExceeded;
            slot_pack_off[bi] = total_refresh_toks;
            slot_refresh_cnt[bi] = rc;
            slot_refresh_rope[bi] = refreshes[bi].base_rope_pos;
            total_refresh_toks += rc;
            step_kv_base[bi] = sl.pos + rc;
        }

        if (total_refresh_toks > 0) {
            if (deferred_src_buf == null or total_refresh_toks > MTP_PREFILL_CHUNK) return error.InvalidConfig;
            if (self.prefill_scratch == null) {
                self.prefill_scratch = try MtpPrefillScratch.init(self.device, cfg);
            }
            const ps = &self.prefill_scratch.?;
            const rtok_dst = try ps.tok_buf.asSliceMut(u32);
            for (0..b_len) |bi| {
                const rc = slot_refresh_cnt[bi];
                if (rc > 0) {
                    @memcpy(rtok_dst[slot_pack_off[bi] .. slot_pack_off[bi] + rc], refreshes[bi].tokens[0..rc]);
                }
            }
        }

        const sp_mem = try bs.sample_params.asSliceMut(gdn_metal.MtpBatchSlotSampleParam);
        for (0..k) |step| {
            for (0..b_len) |bi| {
                const sc = samplings[bi];
                const greedy = (sc.mode == .greedy);
                const out_tk: usize = if (greedy)
                    1
                else if (sc.top_k) |tk|
                    @max(@as(usize, 1), @min(tk, cand_k))
                else
                    cand_k;
                const inv_t: f32 = if (!greedy and sc.temperature > 0.0 and std.math.isFinite(sc.temperature))
                    1.0 / sc.temperature
                else
                    1.0;
                sp_mem[step * MTP_MAX_BATCH_SLOTS + bi] = .{
                    .is_stochastic = if (greedy) 0 else 1,
                    .top_k_out = @intCast(out_tk),
                    .inv_temp = inv_t,
                    .top_p = sc.top_p,
                    .min_p = sc.min_p,
                    .u_rand = if (greedy) 0.0 else @floatCast(rngs[bi].nextUnitF64()),
                };
            }
        }

        const win_prefix: usize = if (vocab_window.prefix_len == 0 or vocab_window.prefix_len >= cfg.vocab_size)
            cfg.vocab_size
        else
            vocab_window.prefix_len;
        const win_tail: usize = if (win_prefix >= cfg.vocab_size)
            cfg.vocab_size
        else if (vocab_window.tail_start <= win_prefix)
            win_prefix
        else
            @min(vocab_window.tail_start, cfg.vocab_size);

        var cmd = try self.device.beginCommandBuffer();
        defer cmd.deinit();

        // 1. Single BlitEncoder: stage seed hiddens (directly from deferred_src_buf when available,
        //    also updating sl.seed_hidden) + pack exact refresh hiddens into `ps.normed`!
        {
            var blit = try cmd.beginBlitEncoder();
            errdefer blit.end();
            for (slot_ids, 0..) |si, bi| {
                const sl = &bs.slots[si].?;
                if (deferred_seed_rows[bi]) |srow| {
                    const src = deferred_src_buf orelse return error.InvalidConfig;
                    const src_off = @as(u64, @intCast(srow)) * d_bytes;
                    try blit.copy(src, src_off, &bs.seed_h_buf, @as(u64, @intCast(bi)) * d_bytes, d_bytes);
                    try blit.copy(src, src_off, &sl.seed_hidden, 0, d_bytes);
                } else {
                    try blit.copy(&sl.seed_hidden, 0, &bs.seed_h_buf, @as(u64, @intCast(bi)) * d_bytes, d_bytes);
                }
            }
            if (total_refresh_toks > 0) {
                const ps = &self.prefill_scratch.?;
                const src = deferred_src_buf.?;
                for (0..b_len) |bi| {
                    const rc = slot_refresh_cnt[bi];
                    if (rc == 0) continue;
                    try blit.copy(
                        src,
                        @as(u64, @intCast(refreshes[bi].src_row_off)) * d_bytes,
                        &ps.normed,
                        @as(u64, @intCast(slot_pack_off[bi])) * d_bytes,
                        @as(u64, @intCast(rc)) * d_bytes,
                    );
                }
            }
            blit.end();
        }

        // 2. Single ComputeEncoder: packed exact KV refresh -> K chained batched MTP steps!
        var enc = try cmd.beginComputeEncoderConcurrent();
        errdefer enc.end();

        if (total_refresh_toks > 0) {
            const ps = &self.prefill_scratch.?;
            try self.encodeBatchSlotsKvRefreshOnEncoder(
                bs,
                ps,
                qb,
                &enc,
                slot_ids,
                slot_pack_off[0..b_len],
                slot_refresh_cnt[0..b_len],
                slot_refresh_rope[0..b_len],
                total_refresh_toks,
            );
            enc.memoryBarrier();
        }

        var cur_hid = BufferSlice.whole(&bs.seed_h_buf);
        var step_ropes: [MTP_MAX_BATCH_SLOTS]usize = undefined;
        var step_kvs: [MTP_MAX_BATCH_SLOTS]usize = undefined;
        for (0..k) |step| {
            for (0..b_len) |bi| {
                step_ropes[bi] = base_rope_poses[bi] + step;
                step_kvs[bi] = step_kv_base[bi] + step;
            }
            try self.encodeBatchBodyOnEncoder(
                bs,
                qb,
                fk,
                &enc,
                slot_ids,
                BufferSlice.whole(&bs.tok_buf),
                cur_hid,
                step_ropes[0..b_len],
                step_kvs[0..b_len],
            );
            const sp_slice = BufferSlice.at(&bs.sample_params, @intCast(step * MTP_MAX_BATCH_SLOTS * @sizeOf(gdn_metal.MtpBatchSlotSampleParam)));
            try self.qwen38_kernels.encodeCoarse2FusedRescoreAndSampleMtpBatch(
                &enc,
                BufferSlice.whole(&bs.normed),
                BufferSlice.whole(&c2.coarse_w),
                BufferSlice.whole(&c2.coarse_sb),
                lm.weightsSlice(),
                lm.scalesSlice(),
                BufferSlice.whole(&bs.part_ids),
                BufferSlice.whole(&bs.part_vals),
                BufferSlice.whole(&bs.cand_ids),
                BufferSlice.whole(&bs.rescored_vals),
                sp_slice,
                BufferSlice.whole(&bs.tok_buf),
                BufferSlice.whole(&bs.out_tokens),
                BufferSlice.whole(&bs.out_top1_probs),
                BufferSlice.whole(&bs.out_topk_ids),
                BufferSlice.whole(&bs.out_topk_probs),
                BufferSlice.whole(&bs.out_topk_lens),
                b_len,
                cfg.vocab_size,
                d,
                cand_k,
                win_prefix,
                win_tail,
                step,
            );
            if (step + 1 < k) {
                enc.memoryBarrier();
                cur_hid = BufferSlice.whole(&bs.normed);
            }
        }
        enc.end();
        _ = try cmd.commitAndWait(null, "qwen38_mtp_batch_chain_zero_drift");

        const gpu_toks = try bs.out_tokens.asSliceConst(u32);
        const gpu_p1 = try bs.out_top1_probs.asSliceConst(f32);
        const gpu_ids = try bs.out_topk_ids.asSliceConst(u32);
        const gpu_probs = try bs.out_topk_probs.asSliceConst(f32);
        const gpu_lens = try bs.out_topk_lens.asSliceConst(u32);

        for (slot_ids, 0..) |si, bi| {
            // Pin sl.pos strictly to step 0 (exact Target-hidden KV entry only -> zero drift!).
            bs.slots[si].?.pos = step_kv_base[bi] + 1;
            var res = MtpChainDraftResult{ .saved_pos = step_kv_base[bi], .len = k };
            for (0..k) |step| {
                const slot_idx_flat = bi * MAX_MTP_CHAIN_K + step;
                res.tokens[step] = gpu_toks[slot_idx_flat];
                res.top1_probs[step] = gpu_p1[slot_idx_flat];
                const n_k = @min(@as(usize, @intCast(gpu_lens[slot_idx_flat])), MTP_SPARSE_TOP_K);
                res.topk_lens[step] = n_k;
                const base = slot_idx_flat * MTP_SPARSE_TOP_K;
                @memcpy(res.topk_ids[step][0..n_k], gpu_ids[base .. base + n_k]);
                for (0..n_k) |ti| {
                    res.topk_probs[step][ti] = @floatCast(gpu_probs[base + ti]);
                }
            }
            out_results[bi] = res;
        }
        return true;
    }

    /// Flushes deferred `seed_hidden` rows, exact KV refreshes, and optional 1-token SAM/M=1
    /// `(cur_tok, seed_hidden)` KV updates across batch slots in ONE CommandBuffer before
    /// `src_buf` is overwritten by prefill, think-close, save, or non-MTP verify.
    pub fn flushBatchSlotDeferredRefreshAndSeeds(
        self: *MtpMetalSession,
        src_buf: ?*const Buffer,
        slot_ids: []const usize,
        deferred_seed_rows: []const ?usize,
        refreshes: []const MtpBatchPendingRefresh,
        extra_step_tokens: []const ?u32,
        extra_step_ropes: []const usize,
    ) MetalRuntimeError!void {
        const b_len = slot_ids.len;
        if (b_len == 0) return;
        const cfg = &self.target_weights.config;
        const d = cfg.hidden_size;
        const d_bytes: u64 = @intCast(d * @sizeOf(f32));

        for (slot_ids) |si| _ = try self.ensureBatchSlot(si);
        const bs = &self.batch_state.?;

        var any_seed_copy = false;
        var total_kv_toks: usize = 0;
        var slot_pack_off: [MTP_MAX_BATCH_SLOTS]usize = @splat(0);
        var slot_counts: [MTP_MAX_BATCH_SLOTS]usize = @splat(0);
        var slot_rope_bases: [MTP_MAX_BATCH_SLOTS]usize = @splat(0);

        for (slot_ids, 0..) |si, bi| {
            const sl = &bs.slots[si].?;
            if (deferred_seed_rows[bi] != null) any_seed_copy = true;
            const rc = refreshes[bi].count;
            const ec: usize = if (extra_step_tokens[bi] != null) 1 else 0;
            const cnt = rc + ec;
            if (sl.pos + cnt > self.max_seq) return error.ContextLengthExceeded;
            for (0..rc) |ri| {
                if (refreshes[bi].tokens[ri] >= cfg.vocab_size) return error.InvalidTokenId;
            }
            if (extra_step_tokens[bi]) |et| {
                if (et >= cfg.vocab_size) return error.InvalidTokenId;
            }
            slot_pack_off[bi] = total_kv_toks;
            slot_counts[bi] = cnt;
            slot_rope_bases[bi] = if (rc > 0) refreshes[bi].base_rope_pos else extra_step_ropes[bi];
            total_kv_toks += cnt;
        }
        if (!any_seed_copy and total_kv_toks == 0) return;

        if (total_kv_toks > 0) {
            if (total_kv_toks > MTP_PREFILL_CHUNK) return error.InvalidConfig;
            if (self.prefill_scratch == null) {
                self.prefill_scratch = try MtpPrefillScratch.init(self.device, cfg);
            }
            const ps = &self.prefill_scratch.?;
            const tok_dst = try ps.tok_buf.asSliceMut(u32);
            for (0..b_len) |bi| {
                const rc = refreshes[bi].count;
                const off = slot_pack_off[bi];
                if (rc > 0) {
                    @memcpy(tok_dst[off .. off + rc], refreshes[bi].tokens[0..rc]);
                }
                if (extra_step_tokens[bi]) |et| {
                    tok_dst[off + rc] = et;
                }
            }
        }

        const qb = self.ensureQ4Body();
        var cmd = try self.device.beginCommandBuffer();
        defer cmd.deinit();
        {
            var blit = try cmd.beginBlitEncoder();
            errdefer blit.end();
            for (slot_ids, 0..) |si, bi| {
                const sl = &bs.slots[si].?;
                if (deferred_seed_rows[bi]) |srow| {
                    const src = src_buf orelse return error.InvalidConfig;
                    try blit.copy(src, @as(u64, @intCast(srow)) * d_bytes, &sl.seed_hidden, 0, d_bytes);
                }
                if (total_kv_toks > 0) {
                    const ps = &self.prefill_scratch.?;
                    const rc = refreshes[bi].count;
                    const off = slot_pack_off[bi];
                    if (rc > 0) {
                        const src = src_buf orelse return error.InvalidConfig;
                        try blit.copy(
                            src,
                            @as(u64, @intCast(refreshes[bi].src_row_off)) * d_bytes,
                            &ps.normed,
                            @as(u64, @intCast(off)) * d_bytes,
                            @as(u64, @intCast(rc)) * d_bytes,
                        );
                    }
                    if (extra_step_tokens[bi] != null) {
                        if (deferred_seed_rows[bi]) |srow| {
                            const src = src_buf orelse return error.InvalidConfig;
                            try blit.copy(src, @as(u64, @intCast(srow)) * d_bytes, &ps.normed, @as(u64, @intCast(off + rc)) * d_bytes, d_bytes);
                        } else {
                            try blit.copy(&sl.seed_hidden, 0, &ps.normed, @as(u64, @intCast(off + rc)) * d_bytes, d_bytes);
                        }
                    }
                }
            }
            blit.end();
        }

        if (total_kv_toks > 0) {
            if (self.fast_kernels != null and self.kv.precision == .i8 and cfg.head_dim <= 256) {
                var enc = try cmd.beginComputeEncoderConcurrent();
                errdefer enc.end();
                try self.encodeBatchSlotsKvRefreshOnEncoder(
                    bs,
                    &self.prefill_scratch.?,
                    qb,
                    &enc,
                    slot_ids,
                    slot_pack_off[0..b_len],
                    slot_counts[0..b_len],
                    slot_rope_bases[0..b_len],
                    total_kv_toks,
                );
                enc.end();
            }
        }
        _ = try cmd.commitAndWait(null, "qwen38_mtp_flush_batch_deferred");
        for (slot_ids, 0..) |si, bi| {
            bs.slots[si].?.pos += slot_counts[bi];
        }
    }
    /// O(1) zero-copy MTP KV cache rollback (never advances past written KV slots).
    pub fn rollbackTo(self: *MtpMetalSession, new_pos: usize) void {
        self.pos = @min(self.pos, new_pos);
    }

    pub fn stepFromHostHidden(self: *MtpMetalSession, token_id: u32, prev_hidden: []const f32, rope_pos: usize) MetalRuntimeError![]const f32 {
        const d = self.target_weights.config.hidden_size;
        @memcpy((try self.prev_hidden_host_stage.asSliceMut(f32))[0..d], prev_hidden[0..d]);
        _ = try self.stepFromGpuHidden(token_id, BufferSlice.whole(&self.prev_hidden_host_stage), rope_pos, false);
        return self.logits_buf.asSliceConst(f32);
    }

    pub fn canUseCoarse2LmHead(self: *const MtpMetalSession) bool {
        const cfg = &self.target_weights.config;
        if (cfg.hidden_size == 0 or (cfg.hidden_size % 64) != 0) return false;
        const lm = self.target_weights.lm_head orelse return false;
        return switch (lm) {
            .i8 => |qw| !qw.is_hint8 and qw.scheme == .per_row,
            else => false,
        };
    }

    fn ensureCoarse2(self: *MtpMetalSession) ?*MtpCoarse2State {
        if (self.coarse2) |*c2| return c2;
        if (self.coarse2_init_attempted or !self.canUseCoarse2LmHead()) return null;
        self.coarse2_init_attempted = true;
        const cfg = &self.target_weights.config;
        const lm = self.target_weights.lm_head.?.i8;
        self.coarse2 = MtpCoarse2State.init(
            self.device,
            self.qwen38_kernels,
            lm.weightsSlice(),
            lm.scalesSlice(),
            cfg.vocab_size,
            cfg.hidden_size,
        ) catch return null;
        return &self.coarse2.?;
    }

    fn ensureQ4Body(self: *MtpMetalSession) ?*const MtpQ4Body {
        if (!self.use_q4_body) return null;
        if (self.shared_q4_body) |sq| return sq;
        if (self.q4_body) |*qb| return qb;
        if (self.q4_body_init_attempted) return null;
        self.q4_body_init_attempted = true;
        if (!MtpQ4Body.canBuild(&self.target_weights.config, self.mtp_weights)) return null;
        self.q4_body = MtpQ4Body.init(self.device, self.qwen38_kernels, &self.target_weights.config, self.mtp_weights) catch return null;
        return &self.q4_body.?;
    }

    fn encodeBodyOnEncoder(
        self: *const MtpMetalSession,
        enc: *metal.ComputeEncoder,
        tok_slice: BufferSlice,
        prev_hidden: BufferSlice,
        rope_pos: usize,
        kv_pos: usize,
        q4_opt: ?*const MtpQ4Body,
    ) MetalRuntimeError!void {
        const cfg = &self.target_weights.config;
        const d = cfg.hidden_size;
        const ff = cfg.intermediate_size;
        const n_heads = cfg.num_attention_heads;
        const n_kv = cfg.num_key_value_heads;
        const hd = cfg.head_dim;
        const rdim = cfg.rotaryDim();
        const q_dim = cfg.qDim();
        const q_proj_out = cfg.qProjOutDim();
        const kv_dim = cfg.kvDim();
        const mw = self.mtp_weights;
        const w = &mw.layer0;
        const cur_in = BufferSlice.whole(&self.hidden_a);
        const cur_out = BufferSlice.whole(&self.hidden_b);

        // 1. Fused embed + RMSNorm(e) + RMSNorm(h) + concat([e, h]) -> mtp.fc -> hidden_a
        if (q4_opt) |qb| {
            try self.qwen38_kernels.encodeMtpPrepCombine(
                enc,
                tok_slice,
                BufferSlice.whole(&self.target_weights.embed_tokens),
                self.target_weights.embed_is_f16,
                prev_hidden,
                BufferSlice.whole(&mw.pre_fc_norm_embedding),
                BufferSlice.whole(&mw.pre_fc_norm_hidden),
                BufferSlice.whole(&self.concat_buf),
                1,
                cfg.vocab_size,
                d,
                cfg.rms_norm_eps,
            );
            enc.memoryBarrier();
            try self.qwen38_kernels.encodeGemvQ4G64(enc, BufferSlice.whole(&self.concat_buf), BufferSlice.whole(&qb.fc.w), BufferSlice.whole(&qb.fc.sb), null, cur_in, d, 2 * d);
            enc.memoryBarrier();

            // 2. mtp.layers.0 input_layernorm + fused Q4-G64 QKV
            try self.photon_kernels.encodeRmsNorm(enc, cur_in, BufferSlice.whole(&w.input_layernorm), BufferSlice.whole(&self.normed), 1, d, cfg.rms_norm_eps);
            enc.memoryBarrier();
            const q_dst = if (cfg.attn_output_gate) BufferSlice.whole(&self.q_gate_buf) else BufferSlice.whole(&self.q_buf);
            const q_n = if (cfg.attn_output_gate) q_proj_out else q_dim;
            try self.qwen38_kernels.encodeGemvQ4G64Qkv(
                enc,
                BufferSlice.whole(&self.normed),
                BufferSlice.whole(&qb.q_proj.w),
                BufferSlice.whole(&qb.q_proj.sb),
                BufferSlice.whole(&qb.k_proj.w),
                BufferSlice.whole(&qb.k_proj.sb),
                BufferSlice.whole(&qb.v_proj.w),
                BufferSlice.whole(&qb.v_proj.sb),
                q_dst,
                BufferSlice.whole(&self.k_buf),
                BufferSlice.whole(&self.v_buf),
                q_n,
                kv_dim,
                d,
            );
            enc.memoryBarrier();
        } else {
            try gdn_metal.encodeEmbedLookupAny(self.photon_kernels, self.qwen38_kernels, enc, tok_slice, self.target_weights, BufferSlice.whole(&self.emb_buf), 1);
            enc.memoryBarrier();
            try self.photon_kernels.encodeRmsNorm(enc, BufferSlice.whole(&self.emb_buf), BufferSlice.whole(&mw.pre_fc_norm_embedding), BufferSlice.whole(&self.emb_norm), 1, d, cfg.rms_norm_eps);
            try self.photon_kernels.encodeRmsNorm(enc, prev_hidden, BufferSlice.whole(&mw.pre_fc_norm_hidden), BufferSlice.whole(&self.hid_norm), 1, d, cfg.rms_norm_eps);
            enc.memoryBarrier();
            try self.qwen38_kernels.encodeConcat2d(enc, BufferSlice.whole(&self.emb_norm), BufferSlice.whole(&self.hid_norm), BufferSlice.whole(&self.concat_buf), 1, d, d);
            enc.memoryBarrier();
            try gdn_metal.encodeLinearDispatch(self.photon_kernels, self.qwen38_kernels, self.int8_kernels, enc, BufferSlice.whole(&self.concat_buf), null, &mw.fc, cur_in, 1, d, 2 * d);
            enc.memoryBarrier();

            try self.photon_kernels.encodeRmsNorm(enc, cur_in, BufferSlice.whole(&w.input_layernorm), BufferSlice.whole(&self.normed), 1, d, cfg.rms_norm_eps);
            enc.memoryBarrier();

            if (cfg.attn_output_gate) {
                try gdn_metal.encodeLinearDispatch(self.photon_kernels, self.qwen38_kernels, self.int8_kernels, enc, BufferSlice.whole(&self.normed), null, &w.q_proj, BufferSlice.whole(&self.q_gate_buf), 1, q_proj_out, d);
            } else {
                try gdn_metal.encodeLinearDispatch(self.photon_kernels, self.qwen38_kernels, self.int8_kernels, enc, BufferSlice.whole(&self.normed), null, &w.q_proj, BufferSlice.whole(&self.q_buf), 1, q_dim, d);
            }
            try gdn_metal.encodeLinearDispatch(self.photon_kernels, self.qwen38_kernels, self.int8_kernels, enc, BufferSlice.whole(&self.normed), null, &w.k_proj, BufferSlice.whole(&self.k_buf), 1, kv_dim, d);
            try gdn_metal.encodeLinearDispatch(self.photon_kernels, self.qwen38_kernels, self.int8_kernels, enc, BufferSlice.whole(&self.normed), null, &w.v_proj, BufferSlice.whole(&self.v_buf), 1, kv_dim, d);
            enc.memoryBarrier();
        }

        const kv_len = kv_pos + 1;
        if (self.fast_kernels) |fk| {
            // Fast per-KV-head layout + Split-K GQA-6 SDPA (3-5x faster at 4K-16K context!)
            const q_src = if (cfg.attn_output_gate) BufferSlice.whole(&self.q_gate_buf) else BufferSlice.whole(&self.q_buf);
            if (self.kv.precision == .i8 and hd <= 256) {
                try self.qwen38_kernels.encodeFullQPrep(
                    enc,
                    q_src,
                    BufferSlice.whole(&w.q_norm),
                    BufferSlice.whole(&self.q_buf),
                    BufferSlice.whole(&self.gate_buf),
                    1,
                    n_heads,
                    hd,
                    rdim,
                    rope_pos,
                    cfg.attn_output_gate,
                    cfg.rms_norm_eps,
                    cfg.rope_theta,
                    cfg.rope_yarn_factor,
                    cfg.rope_yarn_orig_max_pos,
                    cfg.rope_yarn_beta_fast,
                    cfg.rope_yarn_beta_slow,
                );
                try self.qwen38_kernels.encodeFullKvPrepI8(
                    enc,
                    BufferSlice.whole(&self.k_buf),
                    BufferSlice.whole(&self.v_buf),
                    BufferSlice.whole(&w.k_norm),
                    BufferSlice.whole(&self.kv.k_cache),
                    BufferSlice.whole(&self.kv.v_cache),
                    BufferSlice.whole(&self.kv.k_scales.?),
                    BufferSlice.whole(&self.kv.v_scales.?),
                    1,
                    n_kv,
                    hd,
                    rdim,
                    kv_pos,
                    rope_pos,
                    self.kv.max_seq,
                    cfg.rms_norm_eps,
                    cfg.rope_theta,
                    cfg.rope_yarn_factor,
                    cfg.rope_yarn_orig_max_pos,
                    cfg.rope_yarn_beta_fast,
                    cfg.rope_yarn_beta_slow,
                );
                enc.memoryBarrier();
                const decode_splits: usize = if (kv_len < 384) 1 else @min(@as(usize, 32), @max(@as(usize, 2), kv_len / 128));
                try fk.encodeDenseSdpaDecodeSplitKI8(
                    enc,
                    BufferSlice.whole(&self.q_buf),
                    BufferSlice.whole(&self.kv.k_cache),
                    BufferSlice.whole(&self.kv.v_cache),
                    BufferSlice.whole(&self.kv.k_scales.?),
                    BufferSlice.whole(&self.kv.v_scales.?),
                    BufferSlice.whole(&self.splitk_partial_out.?),
                    BufferSlice.whole(&self.splitk_partial_ml.?),
                    BufferSlice.whole(&self.attn_out),
                    1,
                    kv_len,
                    n_heads,
                    n_kv,
                    hd,
                    kv_pos,
                    32,
                    self.kv.max_seq,
                    decode_splits,
                );
                enc.memoryBarrier();
            } else {
                if (cfg.attn_output_gate) {
                    try self.qwen38_kernels.encodeSplitQGate(enc, BufferSlice.whole(&self.q_gate_buf), BufferSlice.whole(&self.q_buf), BufferSlice.whole(&self.gate_buf), 1, n_heads, hd);
                    enc.memoryBarrier();
                }
                try self.photon_kernels.encodeRmsNorm(enc, BufferSlice.whole(&self.q_buf), BufferSlice.whole(&w.q_norm), BufferSlice.whole(&self.q_buf), n_heads, hd, cfg.rms_norm_eps);
                try self.photon_kernels.encodeRmsNorm(enc, BufferSlice.whole(&self.k_buf), BufferSlice.whole(&w.k_norm), BufferSlice.whole(&self.k_buf), n_kv, hd, cfg.rms_norm_eps);
                enc.memoryBarrier();
                try self.qwen38_kernels.encodePartialRopeYarnInPlace(enc, BufferSlice.whole(&self.q_buf), 1, n_heads, hd, rdim, rope_pos, cfg.rope_theta, cfg.rope_yarn_factor, cfg.rope_yarn_orig_max_pos, cfg.rope_yarn_beta_fast, cfg.rope_yarn_beta_slow);
                try self.qwen38_kernels.encodePartialRopeYarnInPlace(enc, BufferSlice.whole(&self.k_buf), 1, n_kv, hd, rdim, rope_pos, cfg.rope_theta, cfg.rope_yarn_factor, cfg.rope_yarn_orig_max_pos, cfg.rope_yarn_beta_fast, cfg.rope_yarn_beta_slow);
                enc.memoryBarrier();
                const decode_splits: usize = if (kv_len < 384) 1 else @min(@as(usize, 32), @max(@as(usize, 2), kv_len / 128));
                if (self.kv.precision == .i8) {
                    try self.qwen38_kernels.encodeKvWriteI8(enc, BufferSlice.whole(&self.k_buf), BufferSlice.whole(&self.v_buf), BufferSlice.whole(&self.kv.k_cache), BufferSlice.whole(&self.kv.v_cache), BufferSlice.whole(&self.kv.k_scales.?), BufferSlice.whole(&self.kv.v_scales.?), 1, n_kv, hd, kv_pos, self.kv.max_seq);
                    enc.memoryBarrier();
                    try fk.encodeDenseSdpaDecodeSplitKI8(enc, BufferSlice.whole(&self.q_buf), BufferSlice.whole(&self.kv.k_cache), BufferSlice.whole(&self.kv.v_cache), BufferSlice.whole(&self.kv.k_scales.?), BufferSlice.whole(&self.kv.v_scales.?), BufferSlice.whole(&self.splitk_partial_out.?), BufferSlice.whole(&self.splitk_partial_ml.?), BufferSlice.whole(&self.attn_out), 1, kv_len, n_heads, n_kv, hd, kv_pos, 32, self.kv.max_seq, decode_splits);
                } else {
                    try self.qwen38_kernels.encodeKvWriteF32(enc, BufferSlice.whole(&self.k_buf), BufferSlice.whole(&self.v_buf), BufferSlice.whole(&self.kv.k_cache), BufferSlice.whole(&self.kv.v_cache), 1, n_kv, hd, kv_pos, self.kv.max_seq);
                    enc.memoryBarrier();
                    try fk.encodeDenseSdpaDecodeSplitKF32(enc, BufferSlice.whole(&self.q_buf), BufferSlice.whole(&self.kv.k_cache), BufferSlice.whole(&self.kv.v_cache), BufferSlice.whole(&self.splitk_partial_out.?), BufferSlice.whole(&self.splitk_partial_ml.?), BufferSlice.whole(&self.attn_out), 1, kv_len, n_heads, n_kv, hd, kv_pos, 32, self.kv.max_seq, decode_splits);
                }
                enc.memoryBarrier();
            }
        } else {
            if (hd <= 256) {
                const q_src = if (cfg.attn_output_gate) BufferSlice.whole(&self.q_gate_buf) else BufferSlice.whole(&self.q_buf);
                try self.qwen38_kernels.encodeFullQPrep(
                    enc,
                    q_src,
                    BufferSlice.whole(&w.q_norm),
                    BufferSlice.whole(&self.q_buf),
                    BufferSlice.whole(&self.gate_buf),
                    1,
                    n_heads,
                    hd,
                    rdim,
                    rope_pos,
                    cfg.attn_output_gate,
                    cfg.rms_norm_eps,
                    cfg.rope_theta,
                    cfg.rope_yarn_factor,
                    cfg.rope_yarn_orig_max_pos,
                    cfg.rope_yarn_beta_fast,
                    cfg.rope_yarn_beta_slow,
                );
                try self.photon_kernels.encodeRmsNorm(enc, BufferSlice.whole(&self.k_buf), BufferSlice.whole(&w.k_norm), BufferSlice.whole(&self.k_buf), n_kv, hd, cfg.rms_norm_eps);
                enc.memoryBarrier();
                try self.qwen38_kernels.encodePartialRopeInPlace(enc, BufferSlice.whole(&self.k_buf), 1, n_kv, hd, rdim, rope_pos, cfg.rope_theta);
                enc.memoryBarrier();
            } else {
                if (cfg.attn_output_gate) {
                    try self.qwen38_kernels.encodeSplitQGate(enc, BufferSlice.whole(&self.q_gate_buf), BufferSlice.whole(&self.q_buf), BufferSlice.whole(&self.gate_buf), 1, n_heads, hd);
                    enc.memoryBarrier();
                }
                try self.photon_kernels.encodeRmsNorm(enc, BufferSlice.whole(&self.q_buf), BufferSlice.whole(&w.q_norm), BufferSlice.whole(&self.q_buf), n_heads, hd, cfg.rms_norm_eps);
                try self.photon_kernels.encodeRmsNorm(enc, BufferSlice.whole(&self.k_buf), BufferSlice.whole(&w.k_norm), BufferSlice.whole(&self.k_buf), n_kv, hd, cfg.rms_norm_eps);
                enc.memoryBarrier();

                try self.qwen38_kernels.encodePartialRopeInPlace(enc, BufferSlice.whole(&self.q_buf), 1, n_heads, hd, rdim, rope_pos, cfg.rope_theta);
                try self.qwen38_kernels.encodePartialRopeInPlace(enc, BufferSlice.whole(&self.k_buf), 1, n_kv, hd, rdim, rope_pos, cfg.rope_theta);
                enc.memoryBarrier();
            }

            if (self.kv.precision == .i8) {
                try self.photon_kernels.encodeKvCacheAppendI8(enc, BufferSlice.whole(&self.k_buf), BufferSlice.whole(&self.v_buf), BufferSlice.whole(&self.kv.k_cache), BufferSlice.whole(&self.kv.v_cache), BufferSlice.whole(&self.kv.k_scales.?), BufferSlice.whole(&self.kv.v_scales.?), 1, n_kv, hd, kv_pos, self.kv.max_seq);
                enc.memoryBarrier();
                try self.photon_kernels.encodeCausalSdpaKvI8(enc, BufferSlice.whole(&self.q_buf), BufferSlice.whole(&self.kv.k_cache), BufferSlice.whole(&self.kv.v_cache), BufferSlice.whole(&self.kv.k_scales.?), BufferSlice.whole(&self.kv.v_scales.?), BufferSlice.whole(&self.attn_out), 1, kv_len, n_heads, n_kv, hd, kv_pos);
            } else {
                try self.photon_kernels.encodeKvCacheAppend(enc, BufferSlice.whole(&self.k_buf), BufferSlice.whole(&self.v_buf), BufferSlice.whole(&self.kv.k_cache), BufferSlice.whole(&self.kv.v_cache), 1, n_kv, hd, kv_pos, self.kv.max_seq);
                enc.memoryBarrier();
                try self.photon_kernels.encodeCausalSdpa(enc, BufferSlice.whole(&self.q_buf), BufferSlice.whole(&self.kv.k_cache), BufferSlice.whole(&self.kv.v_cache), BufferSlice.whole(&self.attn_out), 1, kv_len, n_heads, n_kv, hd, kv_pos);
            }
            enc.memoryBarrier();
        }

        if (cfg.attn_output_gate) {
            try self.qwen38_kernels.encodeApplySigmoidGate(enc, BufferSlice.whole(&self.attn_out), BufferSlice.whole(&self.gate_buf), q_dim);
            enc.memoryBarrier();
        }

        if (q4_opt) |qb| {
            try self.qwen38_kernels.encodeGemvQ4G64(enc, BufferSlice.whole(&self.attn_out), BufferSlice.whole(&qb.o_proj.w), BufferSlice.whole(&qb.o_proj.sb), cur_in, cur_out, d, q_dim);
            enc.memoryBarrier();
            try self.photon_kernels.encodeRmsNorm(enc, cur_out, BufferSlice.whole(&w.post_attention_layernorm), BufferSlice.whole(&self.normed), 1, d, cfg.rms_norm_eps);
            enc.memoryBarrier();
            try self.qwen38_kernels.encodeGemvQ4G64SwiGlu(enc, BufferSlice.whole(&self.normed), BufferSlice.whole(&qb.mlp_gate.w), BufferSlice.whole(&qb.mlp_gate.sb), BufferSlice.whole(&qb.mlp_up.w), BufferSlice.whole(&qb.mlp_up.sb), BufferSlice.whole(&self.ffn_gate), ff, d);
            enc.memoryBarrier();
            try self.qwen38_kernels.encodeGemvQ4G64(enc, BufferSlice.whole(&self.ffn_gate), BufferSlice.whole(&qb.mlp_down.w), BufferSlice.whole(&qb.mlp_down.sb), cur_out, cur_in, d, ff);
            enc.memoryBarrier();
        } else {
            try gdn_metal.encodeLinearAddResidualDispatch(self.photon_kernels, self.qwen38_kernels, self.int8_kernels, enc, BufferSlice.whole(&self.attn_out), null, &w.o_proj, cur_in, BufferSlice.whole(&self.sub_out), cur_out, 1, d, q_dim);
            enc.memoryBarrier();

            try self.photon_kernels.encodeRmsNorm(enc, cur_out, BufferSlice.whole(&w.post_attention_layernorm), BufferSlice.whole(&self.normed), 1, d, cfg.rms_norm_eps);
            enc.memoryBarrier();
            try gdn_metal.encodeSwiGluMlp(self.photon_kernels, self.qwen38_kernels, self.int8_kernels, enc, BufferSlice.whole(&self.normed), null, &w.mlp_gate, &w.mlp_up, &w.mlp_down, cur_out, BufferSlice.whole(&self.ffn_gate), BufferSlice.whole(&self.ffn_up), null, BufferSlice.whole(&self.sub_out), cur_in, 1, d, ff);
            enc.memoryBarrier();
        }

        // 3. Final MTP norm -> self.normed
        try self.photon_kernels.encodeRmsNorm(enc, cur_in, BufferSlice.whole(&mw.norm), BufferSlice.whole(&self.normed), 1, d, cfg.rms_norm_eps);
        enc.memoryBarrier();
    }

    fn encodeStepOnEncoder(
        self: *const MtpMetalSession,
        enc: *metal.ComputeEncoder,
        tok_slice: BufferSlice,
        prev_hidden: BufferSlice,
        rope_pos: usize,
        kv_pos: usize,
        run_argmax: bool,
        argmax_dst: BufferSlice,
        q4_opt: ?*const MtpQ4Body,
    ) MetalRuntimeError!void {
        const cfg = &self.target_weights.config;
        const d = cfg.hidden_size;
        try self.encodeBodyOnEncoder(enc, tok_slice, prev_hidden, rope_pos, kv_pos, q4_opt);

        // 4. Shared target lm_head (with optional frequent-vocab window) -> optional GPU argmax
        const eff_vocab: usize = if (run_argmax and self.draft_vocab_window > 0 and self.draft_vocab_window < cfg.vocab_size)
            self.draft_vocab_window
        else
            cfg.vocab_size;
        if (self.target_weights.lm_head) |*h| {
            try gdn_metal.encodeLinearDispatch(self.photon_kernels, self.qwen38_kernels, self.int8_kernels, enc, BufferSlice.whole(&self.normed), null, h, BufferSlice.whole(&self.logits_buf), 1, eff_vocab, d);
        } else {
            if (self.target_weights.embed_is_f16) return error.InvalidConfig;
            try self.photon_kernels.encodeLinear(enc, BufferSlice.whole(&self.normed), BufferSlice.whole(&self.target_weights.embed_tokens), null, BufferSlice.whole(&self.logits_buf), 1, eff_vocab, d);
        }
        if (run_argmax) {
            enc.memoryBarrier();
            try self.photon_kernels.encodeArgmax(enc, BufferSlice.whole(&self.logits_buf), BufferSlice.whole(&self.argmax_vals), BufferSlice.whole(&self.argmax_idxs), argmax_dst, eff_vocab);
        }
    }

    /// Single-CB Fused 2-Bit Coarse `lm_head` + Exact Top-32 Per-Row INT8 Rescore MTP-N Chain!
    pub fn draftCoarse2Chain(
        self: *MtpMetalSession,
        seed_token: u32,
        seed_hidden: BufferSlice,
        base_rope_pos: usize,
        k: usize,
        sampling_cfg: SamplingConfig,
        rng: *SplitMix64,
        min_top1_prob: f32,
        min_cum_prob: f32,
    ) DrafterError!?MtpChainDraftResult {
        return self.draftCoarse2ChainWindowed(
            seed_token,
            seed_hidden,
            base_rope_pos,
            k,
            sampling_cfg,
            rng,
            min_top1_prob,
            min_cum_prob,
            .full,
            null,
        );
    }

    /// Upgraded Single-CB Windowed Coarse-2 + Q4-G64 Body + Hardware Indirect Early-Exit + Fused Bridge MTP-N Chain!
    /// - Optionally runs an all-accepted KV bridge at step `-1` in the SAME CommandBuffer (0 extra sync!)
    /// - Scans `[0..prefix_len) U [tail_start..vocab)` on Coarse-2 `lm_head` (4-7x less DRAM!)
    /// - Uses hardware `setIndirectGate` on steps `1..k-1` so low-confidence chains terminate on GPU immediately!
    pub fn draftCoarse2ChainWindowed(
        self: *MtpMetalSession,
        seed_token: u32,
        seed_hidden: BufferSlice,
        base_rope_pos: usize,
        k: usize,
        sampling_cfg: SamplingConfig,
        rng: *SplitMix64,
        min_top1_prob: f32,
        min_cum_prob: f32,
        vocab_window: dflash2.DFlash2DraftVocabWindow,
        bridge_opt: ?MtpPendingBridge,
    ) DrafterError!?MtpChainDraftResult {
        return self.draftCoarse2ChainInternal(
            seed_token,
            seed_hidden,
            base_rope_pos,
            k,
            sampling_cfg,
            rng,
            min_top1_prob,
            min_cum_prob,
            vocab_window,
            null,
            bridge_opt,
            false,
            .{},
        );
    }

    /// Zero-Drift Single-CB Windowed Coarse-2 + Q4-G64 MTP-N Chain:
    /// - Re-ingests accepted draft tokens `[d_0..d_{a-1}]` paired with Target's exact verified hiddens
    ///   (`refresh_opt`) via fused KV-only batch at the start of the SAME CommandBuffer.
    /// - Pins `self.pos = step_kv_base + 1` (step 0 exact Target-hidden KV entry only -> zero drift!).
    pub fn draftCoarse2ChainZeroDrift(
        self: *MtpMetalSession,
        seed_token: u32,
        seed_hidden: BufferSlice,
        base_rope_pos: usize,
        k: usize,
        sampling_cfg: SamplingConfig,
        rng: *SplitMix64,
        min_top1_prob: f32,
        min_cum_prob: f32,
        vocab_window: dflash2.DFlash2DraftVocabWindow,
        refresh_opt: ?MtpPendingRefresh,
    ) DrafterError!?MtpChainDraftResult {
        return self.draftCoarse2ChainInternal(
            seed_token,
            seed_hidden,
            base_rope_pos,
            k,
            sampling_cfg,
            rng,
            min_top1_prob,
            min_cum_prob,
            vocab_window,
            refresh_opt,
            null,
            true,
            .{ .emp_step_acc = 0.72 },
        );
    }

    /// Zero-Drift MTP-N Chain with explicit Rate-Maximizing + Nucleus-Calibrated (`n_eff`) GPU Early-Exit Gate V2.
    pub fn draftCoarse2ChainZeroDriftGatedV2(
        self: *MtpMetalSession,
        seed_token: u32,
        seed_hidden: BufferSlice,
        base_rope_pos: usize,
        k: usize,
        sampling_cfg: SamplingConfig,
        rng: *SplitMix64,
        min_top1_prob: f32,
        min_cum_prob: f32,
        vocab_window: dflash2.DFlash2DraftVocabWindow,
        refresh_opt: ?MtpPendingRefresh,
        gate_v2: MtpGateV2Config,
    ) DrafterError!?MtpChainDraftResult {
        return self.draftCoarse2ChainInternal(
            seed_token,
            seed_hidden,
            base_rope_pos,
            k,
            sampling_cfg,
            rng,
            min_top1_prob,
            min_cum_prob,
            vocab_window,
            refresh_opt,
            null,
            true,
            gate_v2,
        );
    }

    fn draftCoarse2ChainInternal(
        self: *MtpMetalSession,
        seed_token: u32,
        seed_hidden: BufferSlice,
        base_rope_pos: usize,
        k: usize,
        sampling_cfg: SamplingConfig,
        rng: *SplitMix64,
        min_top1_prob: f32,
        min_cum_prob: f32,
        vocab_window: dflash2.DFlash2DraftVocabWindow,
        refresh_opt: ?MtpPendingRefresh,
        bridge_opt: ?MtpPendingBridge,
        pin_pos_to_step0: bool,
        gate_v2: MtpGateV2Config,
    ) DrafterError!?MtpChainDraftResult {
        const c2 = self.ensureCoarse2() orelse return null;
        if (k == 0 or k > MAX_MTP_CHAIN_K) return null;
        const cfg = &self.target_weights.config;
        if (seed_token >= cfg.vocab_size) return error.InvalidTokenId;
        const refresh_slots: usize = if (refresh_opt) |rf| rf.count else 0;
        if (refresh_slots > MAX_MTP_REFRESH_TOKENS) return error.InvalidConfig;
        if (refresh_opt) |rf| {
            for (0..rf.count) |ri| {
                if (rf.tokens[ri] >= cfg.vocab_size) return error.InvalidTokenId;
            }
        }
        const bridge_slots: usize = if (bridge_opt != null) 1 else 0;
        const pre_slots = refresh_slots + bridge_slots;
        if (self.pos + pre_slots >= self.max_seq or k > self.max_seq - (self.pos + pre_slots)) {
            return error.ContextLengthExceeded;
        }
        if (bridge_opt) |br| {
            if (br.token_id >= cfg.vocab_size) return error.InvalidTokenId;
        }

        if (refresh_slots > 0) {
            if (self.prefill_scratch == null) {
                self.prefill_scratch = try MtpPrefillScratch.init(self.device, cfg);
            }
            const ps = &self.prefill_scratch.?;
            @memcpy((try ps.tok_buf.asSliceMut(u32))[0..refresh_slots], refresh_opt.?.tokens[0..refresh_slots]);
        }

        const q4_opt = self.ensureQ4Body();
        const lm = self.target_weights.lm_head.?.i8;
        const greedy = (sampling_cfg.mode == .greedy);
        const step_kv_base = self.pos + pre_slots;
        const cand_k: usize = @min(if (greedy) @as(usize, 32) else @as(usize, 64), cfg.vocab_size);
        const out_top_k: usize = if (greedy)
            1
        else if (sampling_cfg.top_k) |tk|
            @max(@as(usize, 1), @min(tk, cand_k))
        else
            cand_k;
        const inv_temp: f32 = if (!greedy and sampling_cfg.temperature > 0.0 and std.math.isFinite(sampling_cfg.temperature))
            1.0 / sampling_cfg.temperature
        else
            1.0;

        // Window bounds: prefix_len == 0 or prefix_len >= tail_start -> full vocab.
        const win_prefix: usize = if (vocab_window.prefix_len == 0 or vocab_window.prefix_len >= cfg.vocab_size)
            cfg.vocab_size
        else
            vocab_window.prefix_len;
        const win_tail: usize = if (win_prefix >= cfg.vocab_size)
            cfg.vocab_size
        else if (vocab_window.tail_start <= win_prefix)
            win_prefix
        else
            @min(vocab_window.tail_start, cfg.vocab_size);

        const tok_mem = try self.tok_buf.asSliceMut(u32);
        if (bridge_opt) |br| tok_mem[0] = br.token_id;
        tok_mem[1] = seed_token;

        const ctrl_mem = try c2.ctrl_buf.asSliceMut(u32);
        ctrl_mem[0] = 0;
        ctrl_mem[1] = 0;
        ctrl_mem[2] = @bitCast(@as(f32, 1.0));
        ctrl_mem[3] = 0;
        ctrl_mem[4] = @bitCast(@as(f32, 0.0));
        ctrl_mem[5] = @bitCast(@as(f32, 1.0));
        ctrl_mem[6] = 0;
        ctrl_mem[7] = 0;

        const use_v2_gate = (gate_v2.emp_step_acc > 0.0);
        const use_indirect_gate = (k >= 2) and (min_top1_prob > 0.0 or min_cum_prob > 0.0 or use_v2_gate);

        var cmd = try self.device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoderConcurrent();
        errdefer enc.end();

        if (refresh_slots > 0) {
            const rf = refresh_opt.?;
            const ps = &self.prefill_scratch.?;
            try self.encodeKvOnlyBatchOnEncoder(ps, &enc, BufferSlice.whole(&ps.tok_buf), rf.hiddens, refresh_slots, self.pos, rf.base_rope_pos, q4_opt);
            enc.memoryBarrier();
        }

        if (bridge_opt) |br| {
            try self.encodeBodyOnEncoder(&enc, BufferSlice.at(&self.tok_buf, 0), br.hidden, br.rope_pos, self.pos + refresh_slots, q4_opt);
        }

        const tok_slice = BufferSlice.at(&self.tok_buf, @sizeOf(u32));
        var cur_hid = seed_hidden;
        for (0..k) |i| {
            if (use_indirect_gate and i > 0) {
                try enc.setIndirectGate(
                    &c2.indirect_args,
                    i * gdn_metal.MTP_INDIRECT_SLOTS_PER_STEP,
                    gdn_metal.MTP_INDIRECT_SLOTS_PER_STEP,
                );
            }
            try self.encodeBodyOnEncoder(&enc, tok_slice, cur_hid, base_rope_pos + i, step_kv_base + i, q4_opt);
            const u_rand: f32 = if (greedy) 0.0 else @floatCast(rng.nextUnitF64());
            if (use_v2_gate) {
                try self.qwen38_kernels.encodeCoarse2FusedRescoreAndSampleMtpGatedV2(
                    &enc,
                    BufferSlice.whole(&self.normed),
                    BufferSlice.whole(&c2.coarse_w),
                    BufferSlice.whole(&c2.coarse_sb),
                    lm.weightsSlice(),
                    lm.scalesSlice(),
                    BufferSlice.whole(&c2.part_ids),
                    BufferSlice.whole(&c2.part_vals),
                    BufferSlice.whole(&c2.cand_ids),
                    BufferSlice.whole(&c2.rescored_vals),
                    tok_slice,
                    BufferSlice.whole(&c2.out_tokens),
                    BufferSlice.whole(&c2.out_top1_probs),
                    BufferSlice.whole(&c2.out_topk_ids),
                    BufferSlice.whole(&c2.out_topk_probs),
                    BufferSlice.whole(&c2.out_topk_lens),
                    BufferSlice.whole(&c2.ctrl_buf),
                    BufferSlice.whole(&c2.indirect_args),
                    cfg.vocab_size,
                    cfg.hidden_size,
                    cand_k,
                    out_top_k,
                    win_prefix,
                    win_tail,
                    i,
                    k,
                    gdn_metal.MTP_INDIRECT_SLOTS_PER_STEP,
                    !greedy,
                    inv_temp,
                    sampling_cfg.top_p,
                    sampling_cfg.min_p,
                    u_rand,
                    if (use_indirect_gate) min_top1_prob else 0.0,
                    if (use_indirect_gate) min_cum_prob else 0.0,
                    if (use_indirect_gate) gate_v2.emp_step_acc else 0.0,
                    gate_v2.cur_verify_ms,
                    gate_v2.step_draft_ms,
                    gate_v2.next_verify_delta_ms,
                );
            } else {
                try self.qwen38_kernels.encodeCoarse2FusedRescoreAndSampleMtpGated(
                    &enc,
                    BufferSlice.whole(&self.normed),
                    BufferSlice.whole(&c2.coarse_w),
                    BufferSlice.whole(&c2.coarse_sb),
                    lm.weightsSlice(),
                    lm.scalesSlice(),
                    BufferSlice.whole(&c2.part_ids),
                    BufferSlice.whole(&c2.part_vals),
                    BufferSlice.whole(&c2.cand_ids),
                    BufferSlice.whole(&c2.rescored_vals),
                    tok_slice,
                    BufferSlice.whole(&c2.out_tokens),
                    BufferSlice.whole(&c2.out_top1_probs),
                    BufferSlice.whole(&c2.out_topk_ids),
                    BufferSlice.whole(&c2.out_topk_probs),
                    BufferSlice.whole(&c2.out_topk_lens),
                    BufferSlice.whole(&c2.ctrl_buf),
                    BufferSlice.whole(&c2.indirect_args),
                    cfg.vocab_size,
                    cfg.hidden_size,
                    cand_k,
                    out_top_k,
                    win_prefix,
                    win_tail,
                    i,
                    k,
                    gdn_metal.MTP_INDIRECT_SLOTS_PER_STEP,
                    !greedy,
                    inv_temp,
                    sampling_cfg.top_p,
                    sampling_cfg.min_p,
                    u_rand,
                    if (use_indirect_gate) min_top1_prob else 0.0,
                    if (use_indirect_gate) min_cum_prob else 0.0,
                );
            }
            if (use_indirect_gate and i > 0) {
                enc.clearIndirectGate();
            }
            if (i + 1 < k) {
                enc.memoryBarrier();
                cur_hid = BufferSlice.whole(&self.normed);
            }
        }
        enc.end();
        _ = try cmd.commitAndWait(null, "qwen38_mtp_coarse2_chain");

        const ctrl_out = try c2.ctrl_buf.asSliceConst(u32);
        const steps_done: usize = @max(@as(usize, 1), @min(@as(usize, @intCast(ctrl_out[1])), k));
        self.pos = if (pin_pos_to_step0) (step_kv_base + 1) else (step_kv_base + steps_done);

        const gpu_toks = try c2.out_tokens.asSliceConst(u32);
        const gpu_p1 = try c2.out_top1_probs.asSliceConst(f32);
        const gpu_ids = try c2.out_topk_ids.asSliceConst(u32);
        const gpu_probs = try c2.out_topk_probs.asSliceConst(f32);
        const gpu_lens = try c2.out_topk_lens.asSliceConst(u32);

        var res = MtpChainDraftResult{ .saved_pos = step_kv_base };
        var cum_p: f32 = 1.0;
        var kept: usize = 0;
        for (0..steps_done) |i| {
            const p1 = gpu_p1[i];
            if (!use_indirect_gate and i > 0 and ((min_top1_prob > 0.0 and p1 < min_top1_prob) or (min_cum_prob > 0.0 and cum_p * p1 < min_cum_prob))) {
                break;
            }
            res.tokens[i] = gpu_toks[i];
            res.top1_probs[i] = p1;
            const n_k = @min(@as(usize, @intCast(gpu_lens[i])), MTP_SPARSE_TOP_K);
            res.topk_lens[i] = n_k;
            const base = i * MTP_SPARSE_TOP_K;
            @memcpy(res.topk_ids[i][0..n_k], gpu_ids[base .. base + n_k]);
            for (0..n_k) |ti| {
                res.topk_probs[i][ti] = @floatCast(gpu_probs[base + ti]);
            }
            cum_p *= p1;
            kept += 1;
        }
        if (!pin_pos_to_step0 and kept < steps_done) {
            self.rollbackTo(step_kv_base + kept);
        }
        res.len = kept;
        return res;
    }

    /// Executes one native `Qwen3_5` MTP-1 step directly from a GPU `prev_hidden` slice (`~1.5 ms` in i8!).
    /// Returns GPU argmax token when `run_argmax == true` (zero CPU logit scan), else `0`.
    pub fn stepFromGpuHidden(
        self: *MtpMetalSession,
        token_id: u32,
        prev_hidden: BufferSlice,
        rope_pos: usize,
        run_argmax: bool,
    ) MetalRuntimeError!u32 {
        const cfg = &self.target_weights.config;
        if (token_id >= cfg.vocab_size) return error.InvalidTokenId;
        if (self.pos >= self.max_seq) return error.ContextLengthExceeded;

        (try self.tok_buf.asSliceMut(u32))[0] = token_id;
        const q4_opt = if (self.fast_kernels != null) self.ensureQ4Body() else null;

        var cmd = try self.device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoderConcurrent();
        errdefer enc.end();

        try self.encodeStepOnEncoder(
            &enc,
            BufferSlice.whole(&self.tok_buf),
            prev_hidden,
            rope_pos,
            self.pos,
            run_argmax,
            BufferSlice.whole(&self.argmax_out),
            q4_opt,
        );

        enc.end();
        _ = try cmd.commitAndWait(null, "qwen38_mtp_step");
        self.pos += 1;

        if (run_argmax) {
            return (try self.argmax_out.asSliceConst(u32))[0];
        }
        return 0;
    }

    /// Advances MTP KV cache by 1 token without computing `lm_head` (used on all-accepted bridge steps; ~7.5x faster!).
    pub fn stepKvOnlyFromGpuHidden(
        self: *MtpMetalSession,
        token_id: u32,
        prev_hidden: BufferSlice,
        rope_pos: usize,
    ) MetalRuntimeError!void {
        const cfg = &self.target_weights.config;
        if (token_id >= cfg.vocab_size) return error.InvalidTokenId;
        if (self.pos >= self.max_seq) return error.ContextLengthExceeded;

        (try self.tok_buf.asSliceMut(u32))[0] = token_id;
        const q4_opt = self.ensureQ4Body();

        var cmd = try self.device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoderConcurrent();
        errdefer enc.end();

        try self.encodeBodyOnEncoder(&enc, BufferSlice.whole(&self.tok_buf), prev_hidden, rope_pos, self.pos, q4_opt);

        enc.end();
        _ = try cmd.commitAndWait(null, "qwen38_mtp_kv_bridge");
        self.pos += 1;
    }

    /// Chains autoregressively for `k` draft tokens starting from `(seed_token, seed_hidden)`.
    /// Note: `self.hidden_a` carries the chained hidden state `y` between MTP steps (`k >= 2`).
    pub fn draftK(
        self: *MtpMetalSession,
        allocator: std.mem.Allocator,
        seed_token: u32,
        seed_hidden: BufferSlice,
        base_rope_pos: usize,
        k: usize,
        sampling_cfg: SamplingConfig,
        rng: *SplitMix64,
        out_tokens: []u32,
        out_logits: ?[]f32,
    ) DrafterError!usize {
        const vocab = self.target_weights.config.vocab_size;
        const greedy = (sampling_cfg.mode == .greedy);
        if (k > out_tokens.len) return error.InvalidConfig;
        if (self.pos >= self.max_seq or k > self.max_seq - self.pos) return error.ContextLengthExceeded;

        const probs_tmp: []f64 = if (!greedy) try allocator.alloc(f64, vocab) else &.{};
        defer if (!greedy) allocator.free(probs_tmp);
        return self.draftKWithScratch(allocator, seed_token, seed_hidden, base_rope_pos, k, sampling_cfg, rng, out_tokens, out_logits, probs_tmp);
    }

    pub fn draftKWithScratch(
        self: *MtpMetalSession,
        allocator: std.mem.Allocator,
        seed_token: u32,
        seed_hidden: BufferSlice,
        base_rope_pos: usize,
        k: usize,
        sampling_cfg: SamplingConfig,
        rng: *SplitMix64,
        out_tokens: []u32,
        out_logits: ?[]f32,
        probs_tmp: []f64,
    ) DrafterError!usize {
        const vocab = self.target_weights.config.vocab_size;
        const greedy = (sampling_cfg.mode == .greedy);
        const saved_pos = self.pos;
        if (k > out_tokens.len) return error.InvalidConfig;
        if (self.pos >= self.max_seq or k > self.max_seq - self.pos) return error.ContextLengthExceeded;
        if (!greedy and probs_tmp.len != vocab) return error.InvalidConfig;

        // Single-CB greedy MTP chaining: eliminates (k - 1) host/GPU sync round-trips.
        if (greedy and k > 0 and k <= 16) {
            if (seed_token >= vocab) return error.InvalidTokenId;
            (try self.tok_buf.asSliceMut(u32))[0] = seed_token;

            var cmd = try self.device.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoderConcurrent();
            errdefer enc.end();

            var cur_tok_slice = BufferSlice.whole(&self.tok_buf);
            var cur_hid = seed_hidden;
            const q4_opt = if (self.fast_kernels != null) self.ensureQ4Body() else null;
            for (0..k) |i| {
                const dst_tok = BufferSlice.at(&self.argmax_out, @intCast(i * @sizeOf(u32)));
                try self.encodeStepOnEncoder(
                    &enc,
                    cur_tok_slice,
                    cur_hid,
                    base_rope_pos + i,
                    self.pos + i,
                    true,
                    dst_tok,
                    q4_opt,
                );
                if (i + 1 < k) {
                    enc.memoryBarrier();
                    cur_tok_slice = dst_tok;
                    cur_hid = BufferSlice.whole(&self.normed);
                }
            }
            enc.end();
            _ = try cmd.commitAndWait(null, "qwen38_mtp_chain");
            self.pos += k;
            const out_gpu = try self.argmax_out.asSliceConst(u32);
            @memcpy(out_tokens[0..k], out_gpu[0..k]);
            return saved_pos;
        }

        var cur_tok = seed_token;
        var cur_hid = seed_hidden;

        for (0..k) |i| {
            const tok = if (greedy)
                try self.stepFromGpuHidden(cur_tok, cur_hid, base_rope_pos + i, true)
            else blk: {
                _ = try self.stepFromGpuHidden(cur_tok, cur_hid, base_rope_pos + i, false);
                const logits = try self.logits_buf.asSliceConst(f32);
                if (out_logits) |dst| @memcpy(dst[i * vocab .. (i + 1) * vocab], logits[0..vocab]);
                try speculative.computeFilteredProbs(allocator, logits[0..vocab], sampling_cfg, probs_tmp);
                break :blk sampleFromProbsLocal(probs_tmp, rng.nextUnitF64());
            };
            out_tokens[i] = tok;
            cur_tok = tok;
            // Chain MTP's post-norm hidden output (`self.normed` = mtp.norm(y), matching target's
            // post-final_norm distribution expected by `pre_fc_norm_hidden`) for step `i + 1`!
            cur_hid = BufferSlice.whole(&self.normed);
        }
        return saved_pos;
    }
};

// ============================================================================
// 3. Drafter Mode B — External Qwen3.5 / Qwen3.8 Model Speculative Drafter
//    (e.g., `Qwen/Qwen3.5-0.8B` at ~295 tok/s drafting for `Qwen/Qwen3.8-27B`!)
// ============================================================================

pub const ExternalQwen38Drafter = struct {
    session: *Qwen38MetalSession,
    saved_pos: usize = 0,

    pub fn init(session: *Qwen38MetalSession) ExternalQwen38Drafter {
        return .{ .session = session };
    }

    pub fn reset(self: *ExternalQwen38Drafter) void {
        self.session.reset();
        self.saved_pos = 0;
    }

    pub fn prefill(self: *ExternalQwen38Drafter, prompt: []const u32) MetalRuntimeError!void {
        _ = try self.session.prefillGreedy(prompt);
    }

    /// Snapshots drafter GDN/KV state and autoregressively drafts `k` tokens starting from `seed_token`.
    pub fn draftK(
        self: *ExternalQwen38Drafter,
        allocator: std.mem.Allocator,
        seed_token: u32,
        k: usize,
        sampling_cfg: SamplingConfig,
        rng: *SplitMix64,
        out_tokens: []u32,
        out_logits: ?[]f32,
    ) DrafterError!void {
        try self.session.snapshotState();
        self.saved_pos = self.session.pos;

        const vocab = self.session.weights.config.vocab_size;
        const greedy = (sampling_cfg.mode == .greedy);
        const probs_tmp: []f64 = if (!greedy) try allocator.alloc(f64, vocab) else &.{};
        defer if (!greedy) allocator.free(probs_tmp);

        var cur_tok = seed_token;
        for (0..k) |i| {
            const next_tok: u32 = if (greedy)
                try self.session.decodeGreedy(cur_tok)
            else blk: {
                const logits = try self.session.decodeStep(cur_tok);
                if (out_logits) |dst| @memcpy(dst[i * vocab .. (i + 1) * vocab], logits[0..vocab]);
                try speculative.computeFilteredProbs(allocator, logits[0..vocab], sampling_cfg, probs_tmp);
                break :blk sampleFromProbsLocal(probs_tmp, rng.nextUnitF64());
            };
            out_tokens[i] = next_tok;
            cur_tok = next_tok;
        }
    }

    /// Synchronizes external drafter's GDN + KV state bit-exactly to the committed tokens
    /// `[seed_token, d_0, ..., d_{a-1}]` (length `a + 1`).
    pub fn syncAccepted(
        self: *ExternalQwen38Drafter,
        committed_tokens: []const u32,
        all_accepted: bool,
        last_accepted_draft: u32,
    ) MetalRuntimeError!void {
        if (all_accepted) {
            // Drafter already ingested `[seed_token, d_0..d_{k-2}]`; ingest final accepted draft `d_{k-1}`.
            _ = try self.session.decodeGreedy(last_accepted_draft);
        } else {
            // Roll back to pre-draft snapshot (0.03 ms) and replay exact accepted tokens in ONE batched pass!
            try self.session.restoreStateTo(0);
            if (committed_tokens.len > 0) {
                _ = try self.session.prefillGreedy(committed_tokens);
            }
        }
    }
};

// ============================================================================
// 4. Unified Qwen3.8 Lossless Speculative Runner
//    Supports BOTH Target Modes (Vanilla | Hybrid PHOTON) x ALL 3 Draft Modes!
// ============================================================================

pub const Qwen38TargetSession = union(enum) {
    vanilla: *Qwen38MetalSession,
    hybrid: *Qwen38HybridPhotonSession,

    pub fn vocabSize(self: Qwen38TargetSession) usize {
        return switch (self) {
            .vanilla => |s| s.weights.config.vocab_size,
            .hybrid => |s| s.weights.config.vocab_size,
        };
    }

    pub fn pos(self: Qwen38TargetSession) usize {
        return switch (self) {
            .vanilla => |s| s.pos,
            .hybrid => |s| s.pos,
        };
    }

    pub fn effectiveRopePos(self: Qwen38TargetSession) usize {
        return switch (self) {
            .vanilla => |s| gdn_cpu.effectiveRopePos(s.pos, s.mrope_pos_offset),
            .hybrid => |s| gdn_cpu.effectiveRopePos(s.pos, s.mrope_pos_offset),
        };
    }

    pub fn mropePosOffset(self: Qwen38TargetSession) i64 {
        return switch (self) {
            .vanilla => |s| s.mrope_pos_offset,
            .hybrid => |s| s.mrope_pos_offset,
        };
    }

    pub fn prefillMultimodal(
        self: Qwen38TargetSession,
        expanded: *const gdn_cpu.ExpandedMultimodalPrompt,
        images: []const gdn_cpu.MultimodalImageSpan,
    ) MetalRuntimeError![]const f32 {
        return switch (self) {
            .vanilla => |s| s.prefillMultimodal(expanded, images),
            .hybrid => |s| s.prefillMultimodal(expanded, images),
        };
    }

    pub fn prefillMultimodalGreedy(
        self: Qwen38TargetSession,
        expanded: *const gdn_cpu.ExpandedMultimodalPrompt,
        images: []const gdn_cpu.MultimodalImageSpan,
    ) MetalRuntimeError!u32 {
        return switch (self) {
            .vanilla => |s| s.prefillMultimodalGreedy(expanded, images),
            .hybrid => |s| s.prefillMultimodalGreedy(expanded, images),
        };
    }

    pub fn prefillMultimodalRangeNoLogits(
        self: Qwen38TargetSession,
        expanded: *const gdn_cpu.ExpandedMultimodalPrompt,
        images: []const gdn_cpu.MultimodalImageSpan,
        start_token: usize,
        count: usize,
        base_rope_pos: usize,
    ) MetalRuntimeError!void {
        return switch (self) {
            .vanilla => |s| s.prefillMultimodalRange(expanded, images, start_token, count, base_rope_pos, false, false),
            .hybrid => |s| s.prefillMultimodalRange(expanded, images, start_token, count, base_rope_pos, false, false),
        };
    }

    pub fn prefillMultimodalRangeLogits(
        self: Qwen38TargetSession,
        expanded: *const gdn_cpu.ExpandedMultimodalPrompt,
        images: []const gdn_cpu.MultimodalImageSpan,
        start_token: usize,
        count: usize,
        base_rope_pos: usize,
    ) MetalRuntimeError![]const f32 {
        return switch (self) {
            .vanilla => |s| blk: {
                try s.prefillMultimodalRange(expanded, images, start_token, count, base_rope_pos, true, false);
                break :blk try s.logits_buf.asSliceConst(f32);
            },
            .hybrid => |s| blk: {
                try s.prefillMultimodalRange(expanded, images, start_token, count, base_rope_pos, true, false);
                break :blk try s.logits_buf.asSliceConst(f32);
            },
        };
    }

    pub fn prefillMultimodalRangeGreedy(
        self: Qwen38TargetSession,
        expanded: *const gdn_cpu.ExpandedMultimodalPrompt,
        images: []const gdn_cpu.MultimodalImageSpan,
        start_token: usize,
        count: usize,
        base_rope_pos: usize,
    ) MetalRuntimeError!u32 {
        return switch (self) {
            .vanilla => |s| blk: {
                try s.prefillMultimodalRange(expanded, images, start_token, count, base_rope_pos, true, true);
                break :blk (try s.argmax_out.asSliceConst(u32))[0];
            },
            .hybrid => |s| blk: {
                try s.prefillMultimodalRange(expanded, images, start_token, count, base_rope_pos, true, true);
                break :blk (try s.argmax_out.asSliceConst(u32))[0];
            },
        };
    }

    pub fn prefill(self: Qwen38TargetSession, tokens: []const u32) MetalRuntimeError![]const f32 {
        return switch (self) {
            .vanilla => |s| s.prefill(tokens),
            .hybrid => |s| s.prefill(tokens),
        };
    }

    pub fn prefillGreedy(self: Qwen38TargetSession, tokens: []const u32) MetalRuntimeError!u32 {
        return switch (self) {
            .vanilla => |s| s.prefillGreedy(tokens),
            .hybrid => |s| s.prefillGreedy(tokens),
        };
    }

    pub fn decodeStep(self: Qwen38TargetSession, token_id: u32) MetalRuntimeError![]const f32 {
        return switch (self) {
            .vanilla => |s| s.decodeStep(token_id),
            .hybrid => |s| s.decodeStep(token_id),
        };
    }

    pub fn decodeGreedy(self: Qwen38TargetSession, token_id: u32) MetalRuntimeError!u32 {
        return switch (self) {
            .vanilla => |s| s.decodeGreedy(token_id),
            .hybrid => |s| s.decodeGreedy(token_id),
        };
    }

    pub const has_gpu_decode_topk_stats = @hasDecl(Qwen38HybridPhotonSession, "decodeTopKWithSumExp");

    pub fn decodeTopKWithSumExp(
        self: Qwen38TargetSession,
        token_id: u32,
        top_k: usize,
        temperature: f32,
        penalty_opt: ?Qwen38HybridPhotonSession.VerifyPenaltySpec,
    ) MetalRuntimeError!?Qwen38HybridPhotonSession.VerifyTopKStatsResult {
        if (comptime !has_gpu_decode_topk_stats) return null;
        return switch (self) {
            .vanilla => null,
            .hybrid => |s| try s.decodeTopKWithSumExp(token_id, top_k, temperature, penalty_opt),
        };
    }

    pub fn prefillChunkAsync(self: Qwen38TargetSession, tokens: []const u32) MetalRuntimeError!void {
        switch (self) {
            .vanilla => |s| try s.prefillNoLogits(tokens),
            .hybrid => |s| try s.prefillChunkAsync(tokens),
        }
    }

    pub fn waitInFlightPrefill(self: Qwen38TargetSession) MetalRuntimeError!void {
        switch (self) {
            .vanilla => {},
            .hybrid => |s| try s.waitInFlightPrefill(),
        }
    }

    pub fn snapshotState(self: Qwen38TargetSession) MetalRuntimeError!void {
        return switch (self) {
            .vanilla => |s| s.snapshotState(),
            .hybrid => |s| s.snapshotState(),
        };
    }

    pub fn verifyDraftTokens(self: Qwen38TargetSession, tokens: []const u32) MetalRuntimeError![]const f32 {
        return switch (self) {
            .vanilla => |s| s.verifyDraftTokens(tokens),
            .hybrid => |s| s.verifyDraftTokens(tokens),
        };
    }

    pub fn verifyDraftTokensGreedy(self: Qwen38TargetSession, tokens: []const u32) MetalRuntimeError![]const u32 {
        return switch (self) {
            .vanilla => |s| s.verifyDraftTokensGreedy(tokens),
            .hybrid => |s| s.verifyDraftTokensGreedy(tokens),
        };
    }

    pub const has_gpu_topk_verify = @hasDecl(Qwen38HybridPhotonSession, "verifyDraftTokensTopK") and
        @hasDecl(Qwen38MetalSession, "verifyDraftTokensTopK");

    pub fn verifyDraftTokensTopK(
        self: Qwen38TargetSession,
        tokens: []const u32,
        top_k: usize,
        penalty_opt: anytype,
    ) !if (has_gpu_topk_verify) Qwen38HybridPhotonSession.VerifyTopKResult else noreturn {
        if (comptime !has_gpu_topk_verify) unreachable;
        return switch (self) {
            .vanilla => |s| s.verifyDraftTokensTopK(tokens, top_k, penalty_opt),
            .hybrid => |s| s.verifyDraftTokensTopK(tokens, top_k, penalty_opt),
        };
    }

    pub const has_gpu_topk_stats_verify = @hasDecl(Qwen38HybridPhotonSession, "verifyDraftTokensTopKWithSumExp") and
        @hasDecl(Qwen38MetalSession, "verifyDraftTokensTopKWithSumExp");

    pub fn verifyDraftTokensTopKWithSumExp(
        self: Qwen38TargetSession,
        tokens: []const u32,
        top_k: usize,
        temperature: f32,
        penalty_opt: anytype,
    ) !if (has_gpu_topk_stats_verify) Qwen38HybridPhotonSession.VerifyTopKStatsResult else noreturn {
        if (comptime !has_gpu_topk_stats_verify) unreachable;
        return switch (self) {
            .vanilla => |s| s.verifyDraftTokensTopKWithSumExp(tokens, top_k, temperature, penalty_opt),
            .hybrid => |s| s.verifyDraftTokensTopKWithSumExp(tokens, top_k, temperature, penalty_opt),
        };
    }

    pub const has_batched_ckpt_encode = @hasDecl(Qwen38HybridPhotonSession, "encodeRestorePrefixCheckpointAt") and
        @hasDecl(Qwen38MetalSession, "encodeRestorePrefixCheckpointAt") and
        @hasDecl(Qwen38HybridPhotonSession, "encodeSavePrefixCheckpointAt") and
        @hasDecl(Qwen38MetalSession, "encodeSavePrefixCheckpointAt");

    pub fn encodeSavePrefixCheckpointAt(self: Qwen38TargetSession, slot: usize, blit: *metal.BlitEncoder) MetalRuntimeError!bool {
        if (comptime !has_batched_ckpt_encode) return false;
        return switch (self) {
            .vanilla => |s| s.encodeSavePrefixCheckpointAt(slot, blit),
            .hybrid => |s| s.encodeSavePrefixCheckpointAt(slot, blit),
        };
    }

    pub fn finishSavePrefixCheckpointAt(self: Qwen38TargetSession, slot: usize) void {
        if (comptime !has_batched_ckpt_encode) return;
        switch (self) {
            .vanilla => |s| s.finishSavePrefixCheckpointAt(slot),
            .hybrid => |s| s.finishSavePrefixCheckpointAt(slot),
        }
    }

    pub fn encodeRestorePrefixCheckpointAt(self: Qwen38TargetSession, slot: usize, blit: *metal.BlitEncoder) MetalRuntimeError!void {
        if (comptime !has_batched_ckpt_encode) return error.InvalidConfig;
        return switch (self) {
            .vanilla => |s| s.encodeRestorePrefixCheckpointAt(slot, blit),
            .hybrid => |s| s.encodeRestorePrefixCheckpointAt(slot, blit),
        };
    }

    pub fn finishRestorePrefixCheckpointAt(self: Qwen38TargetSession, slot: usize) void {
        if (comptime !has_batched_ckpt_encode) return;
        switch (self) {
            .vanilla => |s| s.finishRestorePrefixCheckpointAt(slot),
            .hybrid => |s| s.finishRestorePrefixCheckpointAt(slot),
        }
    }

    pub fn restoreStateTo(self: Qwen38TargetSession, accepted_count: usize) MetalRuntimeError!void {
        return switch (self) {
            .vanilla => |s| s.restoreStateTo(accepted_count),
            .hybrid => |s| s.restoreStateTo(accepted_count),
        };
    }

    pub fn prefixCheckpointPos(self: Qwen38TargetSession) ?usize {
        return self.prefixCheckpointPosAt(0);
    }

    pub fn prefixCheckpointPosAt(self: Qwen38TargetSession, slot: usize) ?usize {
        return switch (self) {
            .vanilla => |s| s.prefixCheckpointPosAt(slot),
            .hybrid => |s| s.prefixCheckpointPosAt(slot),
        };
    }

    pub fn prefixCheckpointHasFullKv(self: Qwen38TargetSession, slot: usize) bool {
        return switch (self) {
            .vanilla => false,
            .hybrid => |s| s.prefixCheckpointHasFullKv(slot),
        };
    }

    pub fn canRestorePrefixCheckpointAt(self: Qwen38TargetSession, slot: usize) bool {
        return switch (self) {
            .vanilla => |s| if (s.prefixCheckpointPosAt(slot)) |p| (p > 0 and p <= s.pos and s.mrope_pos_offset == 0) else false,
            .hybrid => |s| s.canRestorePrefixCheckpointAt(slot),
        };
    }

    pub fn savePrefixCheckpoint(self: Qwen38TargetSession) MetalRuntimeError!bool {
        return self.savePrefixCheckpointAt(0);
    }

    pub fn savePrefixCheckpointAt(self: Qwen38TargetSession, slot: usize) MetalRuntimeError!bool {
        return switch (self) {
            .vanilla => |s| s.savePrefixCheckpointAt(slot),
            .hybrid => |s| s.savePrefixCheckpointAt(slot),
        };
    }

    pub fn restorePrefixCheckpoint(self: Qwen38TargetSession) MetalRuntimeError!void {
        return self.restorePrefixCheckpointAt(0);
    }

    pub fn restorePrefixCheckpointAt(self: Qwen38TargetSession, slot: usize) MetalRuntimeError!void {
        return switch (self) {
            .vanilla => |s| s.restorePrefixCheckpointAt(slot),
            .hybrid => |s| s.restorePrefixCheckpointAt(slot),
        };
    }

    pub fn prefillNoLogits(self: Qwen38TargetSession, tokens: []const u32) MetalRuntimeError!void {
        return switch (self) {
            .vanilla => |s| s.prefillNoLogits(tokens),
            .hybrid => |s| s.prefillNoLogits(tokens),
        };
    }

    pub fn maxPrefillChunk(self: Qwen38TargetSession) usize {
        return switch (self) {
            .vanilla => |s| s.options.max_prefill_chunk,
            .hybrid => |s| s.prefill_chunk_cap,
        };
    }

    pub fn maxVerifyTokens(self: Qwen38TargetSession) usize {
        return switch (self) {
            .vanilla => |s| @max(@as(usize, 1), @min(s.options.max_verify_tokens, s.options.max_prefill_chunk)),
            .hybrid => |s| s.max_verify_tokens,
        };
    }

    pub fn setHiddenTapLayers(self: Qwen38TargetSession, layer_indices: []const u16) MetalRuntimeError!void {
        return switch (self) {
            .vanilla => |s| s.setHiddenTapLayers(layer_indices),
            .hybrid => |s| s.setHiddenTapLayers(layer_indices),
        };
    }

    pub fn tappedHiddenRange(self: Qwen38TargetSession, count: usize) ?BufferSlice {
        return switch (self) {
            .vanilla => |s| s.tappedHiddenRange(count),
            .hybrid => |s| s.tappedHiddenRange(count),
        };
    }

    pub fn setCaptureMtpHiddens(self: Qwen38TargetSession, enabled: bool) MetalRuntimeError!void {
        switch (self) {
            .vanilla => {},
            .hybrid => |s| try s.setCaptureMtpHiddens(enabled),
        }
    }

    pub fn mtpPrefillNormedRange(self: Qwen38TargetSession, count: usize) ?BufferSlice {
        return switch (self) {
            .vanilla => null,
            .hybrid => |s| s.mtpPrefillNormedRange(count),
        };
    }

    pub fn sharedDFlash2Ref(self: Qwen38TargetSession) dflash2.TargetSharedRef {
        const w = switch (self) {
            .vanilla => |s| s.weights,
            .hybrid => |s| s.weights,
        };
        return .{
            .embed_tokens = if (w.embed_is_f16)
                .{ .f16 = BufferSlice.whole(&w.embed_tokens) }
            else
                .{ .f32 = BufferSlice.whole(&w.embed_tokens) },
            .lm_head = if (w.lm_head) |*h| h else null,
        };
    }

    pub fn lastHiddenSlice(self: Qwen38TargetSession, row: usize, normed: bool) BufferSlice {
        return switch (self) {
            .vanilla => |s| if (normed) s.lastNormedHiddenSlice(row) else s.lastRawHiddenSlice(row),
            .hybrid => |s| if (normed) s.lastNormedHiddenSlice(row) else s.lastRawHiddenSlice(row),
        };
    }

    pub fn lastLogitsSlice(self: Qwen38TargetSession) MetalRuntimeError![]const f32 {
        return switch (self) {
            .vanilla => |s| s.logits_buf.asSliceConst(f32),
            .hybrid => |s| s.logits_buf.asSliceConst(f32),
        };
    }
};

pub const DraftMode = enum {
    none,
    mtp,
    external,
    suffix,
    dflash2,
    cascade,

    pub fn name(self: DraftMode) []const u8 {
        return switch (self) {
            .none => "none",
            .mtp => "mtp",
            .external => "external",
            .suffix => "suffix",
            .dflash2 => "dflash2",
            .cascade => "cascade",
        };
    }
};

pub const CascadeDrafter = struct {
    suffix: *AdaptiveSuffixDrafter,
    dflash2: *dflash2.DFlash2MetalSession,
    min_suffix_draft: usize = 2,
};

pub const Qwen38Drafter = union(DraftMode) {
    none,
    mtp: *MtpMetalSession,
    external: *ExternalQwen38Drafter,
    suffix: *AdaptiveSuffixDrafter,
    dflash2: *dflash2.DFlash2MetalSession,
    cascade: CascadeDrafter,
};

pub const GenerateQwen38Options = struct {
    max_new_tokens: usize = 64,
    draft_k: usize = 4,
    eos_token_id: ?u32 = null,
    ignore_eos: bool = false,
    sampling: SamplingConfig = .{},
    draft_mode: ?DraftMode = null,
    dflash2_session: ?*dflash2.DFlash2MetalSession = null,
    suffix_drafter: ?*AdaptiveSuffixDrafter = null,
    multimodal_prompt: ?*const gdn_cpu.ExpandedMultimodalPrompt = null,
    multimodal_images: []const gdn_cpu.MultimodalImageSpan = &.{},
};

pub const Qwen38GenerateResult = struct {
    allocator: std.mem.Allocator,
    tokens: []u32,
    stats: SpeculativeStats,
    prefill_ns: u64,
    ttft_ns: u64,

    pub fn deinit(self: *Qwen38GenerateResult) void {
        self.allocator.free(self.tokens);
    }
};

fn sampleFromProbsLocal(probs: []const f64, u: f64) u32 {
    var cum: f64 = 0.0;
    var last_nz: usize = 0;
    for (probs, 0..) |p, i| {
        if (p > 0.0) {
            last_nz = i;
            cum += p;
            if (u < cum) return @intCast(i);
        }
    }
    return @intCast(last_nz);
}

fn resolveDrafter(drafter: Qwen38Drafter, opts: GenerateQwen38Options) DrafterError!Qwen38Drafter {
    if (drafter != .none) return drafter;
    if (opts.draft_mode) |mode| {
        return switch (mode) {
            .none => .none,
            .mtp, .external => error.InvalidConfig,
            .suffix => .{ .suffix = opts.suffix_drafter orelse return error.InvalidConfig },
            .dflash2 => .{ .dflash2 = opts.dflash2_session orelse return error.InvalidConfig },
            .cascade => .{ .cascade = .{
                .suffix = opts.suffix_drafter orelse return error.InvalidConfig,
                .dflash2 = opts.dflash2_session orelse return error.InvalidConfig,
            } },
        };
    }
    if (opts.suffix_drafter != null and opts.dflash2_session != null) {
        return .{ .cascade = .{
            .suffix = opts.suffix_drafter.?,
            .dflash2 = opts.dflash2_session.?,
        } };
    }
    if (opts.dflash2_session) |df| return .{ .dflash2 = df };
    if (opts.suffix_drafter) |sf| return .{ .suffix = sf };
    return .none;
}

/// Runs lossless generation on Vanilla or Hybrid PHOTON `Qwen3.8` / `Qwen3.5` with optional
/// Native MTP-1, External Model, Adaptive SuffixDecoding, DFlash-2, or Suffix->DFlash-2 Cascade drafting.
pub fn generateQwen38(
    allocator: std.mem.Allocator,
    target: Qwen38TargetSession,
    drafter_in: Qwen38Drafter,
    prompt: []const u32,
    opts: GenerateQwen38Options,
) DrafterError!Qwen38GenerateResult {
    const effective_prompt: []const u32 = if (opts.multimodal_prompt) |mm| mm.tokens else prompt;
    if (effective_prompt.len == 0) return error.EmptyPrompt;
    try opts.sampling.validate();

    const drafter = try resolveDrafter(drafter_in, opts);
    const df_opt: ?*dflash2.DFlash2MetalSession = switch (drafter) {
        .dflash2 => |d| d,
        .cascade => |c| c.dflash2,
        else => null,
    };
    const suf_opt: ?*AdaptiveSuffixDrafter = switch (drafter) {
        .suffix => |s| s,
        .cascade => |c| c.suffix,
        else => null,
    };

    const vocab = target.vocabSize();
    const greedy = (opts.sampling.mode == .greedy);
    const eos_opt: ?u32 = if (opts.ignore_eos) null else opts.eos_token_id;
    var rng = SplitMix64.init(opts.sampling.seed);

    var emitted: std.ArrayList(u32) = .empty;
    errdefer emitted.deinit(allocator);
    var stats = SpeculativeStats{};

    const t_start_ns = metal.profiler.hostTimeNs();
    const mtp_opt: ?*MtpMetalSession = switch (drafter) {
        .mtp => |m| m,
        else => null,
    };
    if (mtp_opt) |m| {
        if (m.fast_kernels == null) {
            switch (target) {
                .hybrid => |hs| {
                    m.reset();
                    try m.attachFastKernels(&hs.fast_kernels);
                },
                .vanilla => {},
            }
        }
        if (m.canUseCoarse2LmHead()) {
            m.warmupOptimizedWeights();
        }
    }
    const mtp_fast_coarse2: bool = if (mtp_opt) |m| m.canUseCoarse2LmHead() else false;
    var mtp_capture_enabled = false;
    if (mtp_fast_coarse2) {
        try target.setCaptureMtpHiddens(true);
        mtp_capture_enabled = true;
    }
    defer if (mtp_capture_enabled) {
        target.setCaptureMtpHiddens(false) catch {};
    };

    // Ensure hidden-state tapping is cleanly disabled when generation finishes.
    defer if (df_opt != null) {
        target.setHiddenTapLayers(&.{}) catch {};
    };

    // 1. Prefill target (+ DFlash-2 5-layer tap ingestion / MTP exact KV prefill / external drafter / suffix index)
    const base_rope_pos = target.effectiveRopePos();
    var cur_tok: u32 = undefined;
    var mtp_prefilled_kv = false;
    if (df_opt) |df| {
        df.reset();
        const raw_taps = df.weights.config.targetLayers();
        if (raw_taps.len == 0 or raw_taps.len > gdn_metal.Qwen38MetalSession.MAX_TAP_LAYERS) {
            return error.InvalidTapCount;
        }
        var tap_u16: [gdn_metal.Qwen38MetalSession.MAX_TAP_LAYERS]u16 = undefined;
        for (raw_taps, 0..) |lid, ti| {
            tap_u16[ti] = std.math.cast(u16, lid) orelse return error.InvalidConfig;
        }

        const chunk_sz = @max(@as(usize, 1), target.maxPrefillChunk());
        const win = df.ring_cap;
        // Align skipped prefix down to exact `chunk_sz` boundary so target prefill chunking is
        // 100% bit-identical to `target.prefill(prompt)` while skipping tap work older than `win`!
        const skip: usize = if (effective_prompt.len > win)
            ((effective_prompt.len - win) / chunk_sz) * chunk_sz
        else
            0;

        if (skip > 0) {
            try target.setHiddenTapLayers(&.{});
            if (opts.multimodal_prompt) |mm| {
                try target.prefillMultimodalRangeNoLogits(mm, opts.multimodal_images, 0, skip, base_rope_pos);
            } else {
                try target.prefillNoLogits(effective_prompt[0..skip]);
            }
            df.advanceContextLen(skip);
        }

        try target.setHiddenTapLayers(tap_u16[0..raw_taps.len]);
        var offset: usize = skip;
        while (offset < effective_prompt.len) {
            const take: usize = @min(chunk_sz, effective_prompt.len - offset);
            const is_last = (offset + take == effective_prompt.len);
            if (!is_last) {
                if (opts.multimodal_prompt) |mm| {
                    try target.prefillMultimodalRangeNoLogits(mm, opts.multimodal_images, offset, take, base_rope_pos);
                } else {
                    try target.prefillNoLogits(effective_prompt[offset .. offset + take]);
                }
            } else if (greedy) {
                cur_tok = if (opts.multimodal_prompt) |mm|
                    try target.prefillMultimodalRangeGreedy(mm, opts.multimodal_images, offset, take, base_rope_pos)
                else
                    try target.prefillGreedy(effective_prompt[offset .. offset + take]);
            } else {
                const logits = if (opts.multimodal_prompt) |mm|
                    try target.prefillMultimodalRangeLogits(mm, opts.multimodal_images, offset, take, base_rope_pos)
                else
                    try target.prefill(effective_prompt[offset .. offset + take]);
                const probs = try allocator.alloc(f64, vocab);
                defer allocator.free(probs);
                try speculative.computeFilteredProbs(allocator, logits[0..vocab], opts.sampling, probs);
                cur_tok = sampleFromProbsLocal(probs, rng.nextUnitF64());
            }
            const tap_range = target.tappedHiddenRange(take) orelse return error.InvalidConfig;
            try df.ingestTargetContextGpu(tap_range, take, false);
            offset += take;
        }
    } else if (mtp_fast_coarse2) {
        const m = mtp_opt.?;
        m.reset();
        const chunk_sz = @max(@as(usize, 1), target.maxPrefillChunk());
        var offset: usize = 0;
        while (offset < effective_prompt.len) {
            const take: usize = @min(chunk_sz, effective_prompt.len - offset);
            const is_last = (offset + take == effective_prompt.len);
            if (!is_last) {
                if (opts.multimodal_prompt) |mm| {
                    try target.prefillMultimodalRangeNoLogits(mm, opts.multimodal_images, offset, take, base_rope_pos);
                } else {
                    try target.prefillNoLogits(effective_prompt[offset .. offset + take]);
                }
            } else if (greedy) {
                cur_tok = if (opts.multimodal_prompt) |mm|
                    try target.prefillMultimodalRangeGreedy(mm, opts.multimodal_images, offset, take, base_rope_pos)
                else
                    try target.prefillGreedy(effective_prompt[offset .. offset + take]);
            } else {
                const logits = if (opts.multimodal_prompt) |mm|
                    try target.prefillMultimodalRangeLogits(mm, opts.multimodal_images, offset, take, base_rope_pos)
                else
                    try target.prefill(effective_prompt[offset .. offset + take]);
                const probs = try allocator.alloc(f64, vocab);
                defer allocator.free(probs);
                try speculative.computeFilteredProbs(allocator, logits[0..vocab], opts.sampling, probs);
                cur_tok = sampleFromProbsLocal(probs, rng.nextUnitF64());
            }
            const mtp_kv_count: usize = if (is_last) (take -| 1) else take;
            if (mtp_kv_count > 0) {
                if (target.mtpPrefillNormedRange(take)) |hiddens| {
                    try m.prefillChunkGpu(
                        effective_prompt[offset + 1 .. offset + 1 + mtp_kv_count],
                        hiddens,
                        base_rope_pos + offset,
                    );
                    mtp_prefilled_kv = true;
                }
            }
            offset += take;
        }
    } else if (opts.multimodal_prompt) |mm| {
        if (greedy) {
            cur_tok = try target.prefillMultimodalGreedy(mm, opts.multimodal_images);
        } else {
            const logits = try target.prefillMultimodal(mm, opts.multimodal_images);
            const probs = try allocator.alloc(f64, vocab);
            defer allocator.free(probs);
            try speculative.computeFilteredProbs(allocator, logits[0..vocab], opts.sampling, probs);
            cur_tok = sampleFromProbsLocal(probs, rng.nextUnitF64());
        }
    } else if (greedy) {
        cur_tok = try target.prefillGreedy(effective_prompt);
    } else {
        const logits = try target.prefill(effective_prompt);
        const probs = try allocator.alloc(f64, vocab);
        defer allocator.free(probs);
        try speculative.computeFilteredProbs(allocator, logits[0..vocab], opts.sampling, probs);
        cur_tok = sampleFromProbsLocal(probs, rng.nextUnitF64());
    }

    switch (drafter) {
        .none => {},
        .mtp => |m| if (!mtp_prefilled_kv) m.reset(),
        .external => |e| {
            e.reset();
            try e.prefill(effective_prompt);
        },
        .suffix => |s| {
            try s.startNewTurn();
            try s.appendTokens(effective_prompt);
        },
        .dflash2 => {},
        .cascade => |c| {
            try c.suffix.startNewTurn();
            try c.suffix.appendTokens(effective_prompt);
        },
    }

    const t_prefill_done_ns = metal.profiler.hostTimeNs();
    const prefill_ns = t_prefill_done_ns -| t_start_ns;
    const ttft_ns = prefill_ns;

    if (opts.max_new_tokens == 0) {
        return .{
            .allocator = allocator,
            .tokens = try emitted.toOwnedSlice(allocator),
            .stats = stats,
            .prefill_ns = prefill_ns,
            .ttft_ns = ttft_ns,
        };
    }

    try emitted.append(allocator, cur_tok);
    if (suf_opt) |s| try s.appendToken(cur_tok);
    stats.total_emitted += 1;
    if (eos_opt) |eos| {
        if (cur_tok == eos) {
            return .{
                .allocator = allocator,
                .tokens = try emitted.toOwnedSlice(allocator),
                .stats = stats,
                .prefill_ns = prefill_ns,
                .ttft_ns = ttft_ns,
            };
        }
    }

    const decode_start_ns = metal.profiler.hostTimeNs();
    const probs_single: []f64 = if (!greedy) try allocator.alloc(f64, vocab) else &.{};
    defer if (!greedy) allocator.free(probs_single);

    // Fast path: No drafter (pure target decode)
    if (drafter == .none) {
        while (emitted.items.len < opts.max_new_tokens) {
            const next_tok: u32 = if (greedy)
                try target.decodeGreedy(cur_tok)
            else blk: {
                const logits = try target.decodeStep(cur_tok);
                try speculative.computeFilteredProbs(allocator, logits[0..vocab], opts.sampling, probs_single);
                break :blk sampleFromProbsLocal(probs_single, rng.nextUnitF64());
            };
            stats.steps += 1;
            try emitted.append(allocator, next_tok);
            stats.total_emitted += 1;
            cur_tok = next_tok;
            if (eos_opt) |eos| {
                if (next_tok == eos) break;
            }
        }
        stats.total_decode_ns = metal.profiler.hostTimeNs() -| decode_start_ns;
        return .{
            .allocator = allocator,
            .tokens = try emitted.toOwnedSlice(allocator),
            .stats = stats,
            .prefill_ns = prefill_ns,
            .ttft_ns = ttft_ns,
        };
    }

    // Speculative decode path (MTP, External, Suffix, DFlash-2, or Suffix->DFlash-2 Cascade)
    const target_max_k: usize = if (target.maxVerifyTokens() > 1) target.maxVerifyTokens() - 1 else 0;
    const max_mtp_ext_k: usize = @max(@as(usize, 1), @min(opts.draft_k, @min(@as(usize, MAX_MTP_CHAIN_K), @max(@as(usize, 1), target_max_k))));
    var draft_toks: [generation.suffix_draft.MAX_SUFFIX_DRAFT]u32 = undefined;
    var verify_batch: [generation.suffix_draft.MAX_SUFFIX_DRAFT + 1]u32 = undefined;
    const needs_dense_draft_logits = (!greedy and (drafter == .external or (drafter == .mtp and !mtp_fast_coarse2)));
    const draft_logits_opt: ?[]f32 = if (needs_dense_draft_logits) try allocator.alloc(f32, max_mtp_ext_k * vocab) else null;
    defer if (draft_logits_opt) |b| allocator.free(b);

    const target_shared = target.sharedDFlash2Ref();

    var cli_specials: [1]u32 = undefined;
    const cli_specials_len: usize = if (eos_opt) |eos| blk: {
        cli_specials[0] = eos;
        break :blk 1;
    } else 0;
    var mtp_vocab_ctrl = dflash2.AdaptiveDraftVocabController.init(vocab, cli_specials[0..cli_specials_len]);
    mtp_vocab_ctrl.observePromptTail(effective_prompt);
    mtp_vocab_ctrl.observeToken(cur_tok);

    // Track row index in target's last hidden buffer for MTP seeding
    var seed_hidden_row: usize = 0;
    var seed_from_prefill = true;
    var pending_mtp_refresh: MtpPendingRefresh = .{};
    var mtp_ema_step_acc: f32 = 0.72;

    // Defer post-verify DFlash-2 context ingestion so the next DFlash-2 draft fuses
    // `ingest(commit_n)` + `draftStep()` into ONE GPU command buffer (1 fewer sync/step!).
    var pending_df_ingest_n: usize = 0;
    defer if (pending_df_ingest_n > 0) {
        if (df_opt) |df| {
            if (target.tappedHiddenRange(pending_df_ingest_n)) |tap_range| {
                df.ingestTargetContextGpu(tap_range, pending_df_ingest_n, false) catch {};
            }
        }
        pending_df_ingest_n = 0;
    };

    while (emitted.items.len < opts.max_new_tokens) {
        const remaining = opts.max_new_tokens - emitted.items.len;

        // If only 1 token remains (or target verification capacity < 2), step target directly.
        if (remaining == 1 or target_max_k == 0) {
            if (pending_df_ingest_n > 0) {
                const t_f0 = metal.profiler.hostTimeNs();
                if (df_opt) |df| {
                    const tap_range = target.tappedHiddenRange(pending_df_ingest_n) orelse return error.InvalidConfig;
                    try df.ingestTargetContextGpu(tap_range, pending_df_ingest_n, false);
                }
                pending_df_ingest_n = 0;
                stats.rollback_ns += metal.profiler.hostTimeNs() -| t_f0;
            }
            const next_tok: u32 = if (greedy)
                try target.decodeGreedy(cur_tok)
            else blk: {
                const logits = try target.decodeStep(cur_tok);
                try speculative.computeFilteredProbs(allocator, logits[0..vocab], opts.sampling, probs_single);
                break :blk sampleFromProbsLocal(probs_single, rng.nextUnitF64());
            };
            if (df_opt) |df| {
                const tap_range = target.tappedHiddenRange(1) orelse return error.InvalidConfig;
                try df.ingestTargetContextGpu(tap_range, 1, false);
            }
            if (suf_opt) |s| try s.appendToken(next_tok);
            stats.steps += 1;
            cur_tok = next_tok;
            try emitted.append(allocator, cur_tok);
            stats.total_emitted += 1;
            if (eos_opt) |eos| {
                if (cur_tok == eos) break;
            }
            continue;
        }

        // 1. Draft K tokens according to active drafter mode
        var k: usize = 0;
        var mtp_saved_pos: usize = 0;
        var mtp_rope_base: usize = 0;
        var step_used_suffix = false;
        var step_df_res: dflash2.DFlash2DraftResult = .{};
        var step_has_df_sparse = false;
        var step_mtp_res: MtpChainDraftResult = .{};
        var step_used_mtp_coarse2 = false;
        var step_has_mtp_sparse = false;

        const t_d0 = metal.profiler.hostTimeNs();
        switch (drafter) {
            .none => unreachable,
            .mtp => |m| {
                k = @min(max_mtp_ext_k, remaining);
                const avail_mtp_seq = m.max_seq -| (m.pos + pending_mtp_refresh.count);
                if (avail_mtp_seq == 0) return error.ContextLengthExceeded;
                k = @min(k, avail_mtp_seq);
                const hid_row: usize = if (seed_from_prefill)
                    switch (target) {
                        .vanilla => |s| if (s.last_chunk_len > 0) s.last_chunk_len - 1 else 0,
                        .hybrid => |s| if (s.last_chunk_len > 0) s.last_chunk_len - 1 else 0,
                    }
                else
                    seed_hidden_row;
                const seed_hid = target.lastHiddenSlice(hid_row, m.use_normed_target_hidden);
                const eff_pos = target.effectiveRopePos();
                mtp_rope_base = if (eff_pos > 0) eff_pos - 1 else 0;
                if (mtp_fast_coarse2) {
                    const rf_opt: ?MtpPendingRefresh = if (pending_mtp_refresh.count > 0) pending_mtp_refresh else null;
                    const ctx_ms: f32 = @min(@as(f32, 16.0), (@as(f32, @floatFromInt(target.pos())) / 1024.0) * 0.45);
                    if (try m.draftCoarse2ChainZeroDriftGatedV2(
                        cur_tok,
                        seed_hid,
                        mtp_rope_base,
                        k,
                        opts.sampling,
                        &rng,
                        if (greedy) 0.15 else 0.08,
                        if (greedy) 0.06 else 0.03,
                        mtp_vocab_ctrl.currentWindow(),
                        rf_opt,
                        .{
                            .emp_step_acc = std.math.clamp(mtp_ema_step_acc, 0.35, 0.94),
                            .cur_verify_ms = 58.0 + ctx_ms,
                            .step_draft_ms = 1.9,
                            .next_verify_delta_ms = 0.35,
                        },
                    )) |c2_res| {
                        pending_mtp_refresh.count = 0;
                        step_mtp_res = c2_res;
                        k = c2_res.len;
                        mtp_saved_pos = c2_res.saved_pos;
                        @memcpy(draft_toks[0..k], c2_res.tokens[0..k]);
                        step_used_mtp_coarse2 = true;
                        step_has_mtp_sparse = !greedy;
                    }
                }
                if (!step_used_mtp_coarse2) {
                    if (pending_mtp_refresh.count > 0) {
                        try m.ingestKvOnlyBatch(
                            pending_mtp_refresh.tokens[0..pending_mtp_refresh.count],
                            pending_mtp_refresh.hiddens,
                            pending_mtp_refresh.base_rope_pos,
                        );
                        pending_mtp_refresh.count = 0;
                    }
                    mtp_saved_pos = try m.draftK(
                        allocator,
                        cur_tok,
                        seed_hid,
                        mtp_rope_base,
                        k,
                        opts.sampling,
                        &rng,
                        draft_toks[0..k],
                        draft_logits_opt,
                    );
                }
            },
            .external => |e| {
                k = @min(max_mtp_ext_k, remaining);
                try e.draftK(
                    allocator,
                    cur_tok,
                    k,
                    opts.sampling,
                    &rng,
                    draft_toks[0..k],
                    draft_logits_opt,
                );
            },
            .suffix => |s| {
                const suf_cap = @min(remaining, @min(target_max_k, s.config.max_draft));
                const prop = if (suf_cap >= s.config.min_draft)
                    s.propose(suf_cap)
                else
                    generation.SuffixProposal{};
                if (prop.shouldUse()) {
                    k = prop.len;
                    @memcpy(draft_toks[0..k], prop.slice());
                    step_used_suffix = true;
                    stats.suffix_hits += 1;
                    stats.suffix_proposed += k;
                }
            },
            .dflash2 => |df| {
                if (pending_df_ingest_n > 0) {
                    const tap_range = target.tappedHiddenRange(pending_df_ingest_n) orelse return error.InvalidConfig;
                    const df_ctx_before = df.ctx_len;
                    errdefer if (df.ctx_len != df_ctx_before) {
                        pending_df_ingest_n = 0;
                    };
                    step_df_res = try df.ingestAndDraftStep(
                        tap_range,
                        pending_df_ingest_n,
                        cur_tok,
                        target_shared,
                        if (greedy) null else opts.sampling,
                        if (greedy) null else &rng,
                    );
                    pending_df_ingest_n = 0;
                } else {
                    step_df_res = try df.draftStep(
                        cur_tok,
                        target_shared,
                        if (greedy) null else opts.sampling,
                        if (greedy) null else &rng,
                    );
                }
                k = @min(step_df_res.len, @min(remaining, target_max_k));
                @memcpy(draft_toks[0..k], step_df_res.slice()[0..k]);
                step_has_df_sparse = (!greedy and step_df_res.top_k > 0);
                stats.dflash2_calls += 1;
                stats.dflash2_proposed += k;
            },
            .cascade => |c| {
                const suf_cap = @min(remaining, @min(target_max_k, c.suffix.config.max_draft));
                const min_suf = @max(c.min_suffix_draft, c.suffix.config.min_draft);
                const prop = if (suf_cap >= min_suf)
                    c.suffix.propose(suf_cap)
                else
                    generation.SuffixProposal{};
                if (prop.shouldUse() and prop.len >= c.min_suffix_draft) {
                    k = prop.len;
                    @memcpy(draft_toks[0..k], prop.slice());
                    step_used_suffix = true;
                    stats.suffix_hits += 1;
                    stats.suffix_proposed += k;
                } else {
                    if (pending_df_ingest_n > 0) {
                        const tap_range = target.tappedHiddenRange(pending_df_ingest_n) orelse return error.InvalidConfig;
                        const df_ctx_before = c.dflash2.ctx_len;
                        errdefer if (c.dflash2.ctx_len != df_ctx_before) {
                            pending_df_ingest_n = 0;
                        };
                        step_df_res = try c.dflash2.ingestAndDraftStep(
                            tap_range,
                            pending_df_ingest_n,
                            cur_tok,
                            target_shared,
                            if (greedy) null else opts.sampling,
                            if (greedy) null else &rng,
                        );
                        pending_df_ingest_n = 0;
                    } else {
                        step_df_res = try c.dflash2.draftStep(
                            cur_tok,
                            target_shared,
                            if (greedy) null else opts.sampling,
                            if (greedy) null else &rng,
                        );
                    }
                    k = @min(step_df_res.len, @min(remaining, target_max_k));
                    @memcpy(draft_toks[0..k], step_df_res.slice()[0..k]);
                    step_has_df_sparse = (!greedy and step_df_res.top_k > 0);
                    stats.dflash2_calls += 1;
                    stats.dflash2_proposed += k;
                }
            },
        }
        stats.draft_ns += metal.profiler.hostTimeNs() -| t_d0;

        // If suffix drafted or drafter deferred, flush pending DFlash-2 taps BEFORE target overwrites them!
        if (pending_df_ingest_n > 0) {
            const t_f0 = metal.profiler.hostTimeNs();
            if (df_opt) |df| {
                const tap_range = target.tappedHiddenRange(pending_df_ingest_n) orelse return error.InvalidConfig;
                try df.ingestTargetContextGpu(tap_range, pending_df_ingest_n, false);
            }
            pending_df_ingest_n = 0;
            stats.rollback_ns += metal.profiler.hostTimeNs() -| t_f0;
        }

        // Suffix-only defer: step target 1 token directly with zero verify overhead!
        if (k == 0) {
            const t_v0 = metal.profiler.hostTimeNs();
            const next_tok: u32 = if (greedy)
                try target.decodeGreedy(cur_tok)
            else blk: {
                const logits = try target.decodeStep(cur_tok);
                try speculative.computeFilteredProbs(allocator, logits[0..vocab], opts.sampling, probs_single);
                break :blk sampleFromProbsLocal(probs_single, rng.nextUnitF64());
            };
            stats.verify_ns += metal.profiler.hostTimeNs() -| t_v0;
            if (suf_opt) |s| try s.appendToken(next_tok);
            stats.steps += 1;
            cur_tok = next_tok;
            try emitted.append(allocator, cur_tok);
            stats.total_emitted += 1;
            seed_hidden_row = 0;
            seed_from_prefill = false;
            if (eos_opt) |eos| {
                if (cur_tok == eos) break;
            }
            continue;
        }

        // 2. Verify `[cur_tok, d_0, ..., d_{k-1}]` in ONE batched forward pass on Target!
        verify_batch[0] = cur_tok;
        @memcpy(verify_batch[1 .. 1 + k], draft_toks[0..k]);
        const step_needs_dense_draft = (!greedy and (drafter == .external or (drafter == .mtp and !step_has_mtp_sparse)));
        var step_sparse_dists: [dflash2.MAX_DFLASH2_BLOCK]speculative.SparseDraftDist = undefined;
        const step_sparse_opt: ?[]const speculative.SparseDraftDist = if (step_has_df_sparse) sblk: {
            for (0..k) |j| {
                step_sparse_dists[j] = .{
                    .ids = step_df_res.topk_ids[j][0..step_df_res.top_k],
                    .probs = step_df_res.topk_probs[j][0..step_df_res.top_k],
                };
            }
            break :sblk step_sparse_dists[0..k];
        } else if (step_has_mtp_sparse) mblk: {
            for (0..k) |j| {
                const n_k = step_mtp_res.topk_lens[j];
                step_sparse_dists[j] = .{
                    .ids = step_mtp_res.topk_ids[j][0..n_k],
                    .probs = step_mtp_res.topk_probs[j][0..n_k],
                };
            }
            break :mblk step_sparse_dists[0..k];
        } else null;

        const t_v0 = metal.profiler.hostTimeNs();
        try target.snapshotState();
        const outcome: speculative.VerifyOutcome = if (greedy) gblk: {
            const argmax_toks = try target.verifyDraftTokensGreedy(verify_batch[0 .. 1 + k]);
            var acc: usize = 0;
            while (acc < k) : (acc += 1) {
                if (argmax_toks[acc] == 0xFFFFFFFF) return error.NonFiniteLogits;
                if (argmax_toks[acc] != draft_toks[acc]) {
                    break :gblk .{
                        .accepted_count = acc,
                        .next_token = argmax_toks[acc],
                        .all_accepted = false,
                    };
                }
            }
            if (argmax_toks[k] == 0xFFFFFFFF) return error.NonFiniteLogits;
            break :gblk .{
                .accepted_count = k,
                .next_token = argmax_toks[k],
                .all_accepted = true,
            };
        } else if (!step_needs_dense_draft and comptime Qwen38TargetSession.has_gpu_topk_verify) tkvblk: {
            const Hyb = Qwen38HybridPhotonSession;
            const explicit_topk: usize = opts.sampling.top_k orelse 0;
            const want_sumexp: bool = opts.sampling.top_k == null and
                (opts.sampling.top_p < 1.0 or opts.sampling.min_p > 0.0) and
                std.math.isFinite(opts.sampling.temperature) and opts.sampling.temperature > 0.0 and
                Qwen38TargetSession.has_gpu_topk_stats_verify;
            const gpu_topk_k: usize = if (explicit_topk >= 2 and explicit_topk <= Hyb.TOPK_SPLITV_MAX_K)
                explicit_topk
            else if (want_sumexp)
                Hyb.TOPK_SPLITV_MAX_K
            else
                0;
            if (gpu_topk_k >= 2) {
                if (want_sumexp) {
                    const tks = try target.verifyDraftTokensTopKWithSumExp(verify_batch[0 .. 1 + k], gpu_topk_k, opts.sampling.temperature, null);
                    break :tkvblk try speculative.verifySparseStochasticFromTopKWithSumExp(
                        allocator,
                        draft_toks[0..k],
                        step_sparse_opt,
                        tks.ids,
                        tks.vals,
                        tks.flags,
                        tks.sum_exp,
                        tks.top_k,
                        tks.logits,
                        vocab,
                        opts.sampling,
                        &rng,
                    );
                } else {
                    const tk_res = try target.verifyDraftTokensTopK(verify_batch[0 .. 1 + k], gpu_topk_k, null);
                    break :tkvblk try speculative.verifySparseStochasticFromTopK(
                        allocator,
                        draft_toks[0..k],
                        step_sparse_opt,
                        tk_res.ids,
                        tk_res.vals,
                        tk_res.flags,
                        tk_res.top_k,
                        tk_res.logits,
                        vocab,
                        opts.sampling,
                        &rng,
                    );
                }
            }
            const target_logits = try target.verifyDraftTokens(verify_batch[0 .. 1 + k]);
            break :tkvblk try speculative.verifySparseStochastic(
                allocator,
                draft_toks[0..k],
                step_sparse_opt,
                target_logits,
                vocab,
                opts.sampling,
                &rng,
            );
        } else blk: {
            const target_logits = try target.verifyDraftTokens(verify_batch[0 .. 1 + k]);
            break :blk if (step_needs_dense_draft)
                try speculative.verifyStochastic(
                    allocator,
                    draft_toks[0..k],
                    draft_logits_opt.?[0 .. k * vocab],
                    target_logits,
                    vocab,
                    opts.sampling,
                    &rng,
                )
            else
                try speculative.verifySparseStochastic(
                    allocator,
                    draft_toks[0..k],
                    step_sparse_opt,
                    target_logits,
                    vocab,
                    opts.sampling,
                    &rng,
                );
        };
        stats.verify_ns += metal.profiler.hostTimeNs() -| t_v0;

        stats.steps += 1;
        stats.draft_proposed += k;
        stats.draft_accepted += outcome.accepted_count;
        if (step_used_suffix) {
            if (suf_opt) |s| s.recordOutcome(k, outcome.accepted_count);
            stats.suffix_accepted += outcome.accepted_count;
        } else if (df_opt != null) {
            stats.dflash2_accepted += outcome.accepted_count;
        }

        // 3. Roll back Target & synchronize Drafter state to exact committed `saved_pos + a + 1`
        const t_r0 = metal.profiler.hostTimeNs();
        try target.restoreStateTo(outcome.accepted_count + 1);
        switch (drafter) {
            .none => unreachable,
            .mtp => |m| {
                if (step_used_mtp_coarse2) {
                    const step_acc = @as(f32, @floatFromInt(outcome.accepted_count)) / @as(f32, @floatFromInt(@min(k, outcome.accepted_count + 1)));
                    mtp_ema_step_acc = 0.75 * mtp_ema_step_acc + 0.25 * step_acc;
                    pending_mtp_refresh.count = outcome.accepted_count;
                    if (outcome.accepted_count > 0) {
                        @memcpy(pending_mtp_refresh.tokens[0..outcome.accepted_count], draft_toks[0..outcome.accepted_count]);
                        pending_mtp_refresh.hiddens = target.lastHiddenSlice(0, m.use_normed_target_hidden);
                        pending_mtp_refresh.base_rope_pos = mtp_rope_base + 1;
                    }
                } else if (outcome.all_accepted) {
                    var will_stop = (emitted.items.len + outcome.accepted_count + 1) >= opts.max_new_tokens;
                    if (!will_stop) {
                        if (eos_opt) |eos| {
                            for (draft_toks[0..outcome.accepted_count]) |tok| {
                                if (tok == eos) {
                                    will_stop = true;
                                    break;
                                }
                            }
                            if (outcome.next_token == eos) will_stop = true;
                        }
                    }
                    if (!will_stop) {
                        const bridge_hid = target.lastHiddenSlice(k - 1, m.use_normed_target_hidden);
                        _ = try m.stepFromGpuHidden(draft_toks[k - 1], bridge_hid, mtp_rope_base + k, false);
                    }
                } else {
                    m.rollbackTo(mtp_saved_pos + outcome.accepted_count + 1);
                }
            },
            .external => |e| {
                try e.syncAccepted(
                    verify_batch[0 .. outcome.accepted_count + 1],
                    outcome.all_accepted,
                    draft_toks[k - 1],
                );
            },
            .suffix => {},
            .dflash2, .cascade => {
                // Keep DFlash-2's KV ring 100% synchronized EVEN on steps where Suffix drafted;
                // fuses with the next DFlash-2 draft step or flushes before target overwrites taps!
                pending_df_ingest_n = outcome.accepted_count + 1;
            },
        }
        stats.rollback_ns += metal.profiler.hostTimeNs() -| t_r0;

        // 4. Emit accepted draft tokens + next (corrected or bonus) token
        var hit_eos = false;
        for (0..outcome.accepted_count) |i| {
            const tok = draft_toks[i];
            try emitted.append(allocator, tok);
            mtp_vocab_ctrl.observeToken(tok);
            if (suf_opt) |s| try s.appendToken(tok);
            stats.total_emitted += 1;
            if (eos_opt) |eos| {
                if (tok == eos) {
                    hit_eos = true;
                    break;
                }
            }
            if (emitted.items.len >= opts.max_new_tokens) break;
        }
        if (hit_eos or emitted.items.len >= opts.max_new_tokens) break;

        cur_tok = outcome.next_token;
        try emitted.append(allocator, cur_tok);
        mtp_vocab_ctrl.observeToken(cur_tok);
        if (suf_opt) |s| try s.appendToken(cur_tok);
        stats.total_emitted += 1;
        seed_hidden_row = outcome.accepted_count;
        seed_from_prefill = false;

        if (eos_opt) |eos| {
            if (cur_tok == eos) break;
        }
    }

    if (pending_df_ingest_n > 0) {
        const t_f0 = metal.profiler.hostTimeNs();
        if (df_opt) |df| {
            const tap_range = target.tappedHiddenRange(pending_df_ingest_n) orelse return error.InvalidConfig;
            try df.ingestTargetContextGpu(tap_range, pending_df_ingest_n, false);
        }
        pending_df_ingest_n = 0;
        stats.rollback_ns += metal.profiler.hostTimeNs() -| t_f0;
    }

    stats.total_decode_ns = metal.profiler.hostTimeNs() -| decode_start_ns;
    return .{
        .allocator = allocator,
        .tokens = try emitted.toOwnedSlice(allocator),
        .stats = stats,
        .prefill_ns = prefill_ns,
        .ttft_ns = ttft_ns,
    };
}
