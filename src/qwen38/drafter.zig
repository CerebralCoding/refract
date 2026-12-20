const std = @import("std");
const core = @import("../core/mod.zig");
const metal = @import("../metal/mod.zig");
const generation = @import("../generation/mod.zig");
const config_mod = @import("config.zig");
const gdn_cpu = @import("gdn_cpu.zig");
const gdn_metal = @import("gdn_metal.zig");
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
pub const MTP_SPARSE_TOP_K: usize = 32;

pub const MtpChainDraftResult = struct {
    tokens: [MAX_MTP_CHAIN_K]u32 = @splat(0),
    top1_probs: [MAX_MTP_CHAIN_K]f32 = @splat(0.0),
    topk_ids: [MAX_MTP_CHAIN_K][MTP_SPARSE_TOP_K]u32 = @splat(@splat(0)),
    topk_probs: [MAX_MTP_CHAIN_K][MTP_SPARSE_TOP_K]f64 = @splat(@splat(0.0)),
    topk_lens: [MAX_MTP_CHAIN_K]usize = @splat(0),
    len: usize = 0,
    saved_pos: usize = 0,
};

const MtpCoarse2State = struct {
    coarse_w: Buffer, // [V, D/4] u8
    coarse_sb: Buffer, // [V, D/64] half2
    part_ids: Buffer, // [2048] u32
    part_vals: Buffer, // [2048] f32
    cand_ids: Buffer, // [32] u32
    rescored_vals: Buffer, // [32] f32
    out_tokens: Buffer, // [8] u32 shared
    out_top1_probs: Buffer, // [8] f32 shared
    out_topk_ids: Buffer, // [8 * 32] u32 shared
    out_topk_probs: Buffer, // [8 * 32] f32 shared
    out_topk_lens: Buffer, // [8] u32 shared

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

        var cmd = try device.beginCommandBuffer();
        defer cmd.deinit();
        {
            var enc = try cmd.beginComputeEncoderConcurrent();
            errdefer enc.end();
            try qwen38_kernels.encodeI8ToCoarse2G64(
                &enc,
                lm_w,
                lm_s,
                BufferSlice.whole(&coarse_w),
                BufferSlice.whole(&coarse_sb),
                vocab_size,
                d,
            );
            enc.end();
        }
        _ = try cmd.commitAndWait(null, "qwen38_mtp_build_coarse2");

        return .{
            .coarse_w = coarse_w,
            .coarse_sb = coarse_sb,
            .part_ids = part_ids,
            .part_vals = part_vals,
            .cand_ids = cand_ids,
            .rescored_vals = rescored_vals,
            .out_tokens = out_tokens,
            .out_top1_probs = out_top1_probs,
            .out_topk_ids = out_topk_ids,
            .out_topk_probs = out_topk_probs,
            .out_topk_lens = out_topk_lens,
        };
    }

    fn deinit(self: *MtpCoarse2State) void {
        self.out_topk_lens.deinit();
        self.out_topk_probs.deinit();
        self.out_topk_ids.deinit();
        self.out_top1_probs.deinit();
        self.out_tokens.deinit();
        self.rescored_vals.deinit();
        self.cand_ids.deinit();
        self.part_vals.deinit();
        self.part_ids.deinit();
        self.coarse_sb.deinit();
        self.coarse_w.deinit();
    }
};

pub const MtpMetalSession = struct {
    device: *Device,
    photon_kernels: *const PhotonKernelLib,
    qwen38_kernels: *const Qwen38KernelLib,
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

    kv: MetalFullKvState,

    // Single-token GPU scratch
    tok_buf: Buffer, // [1] u32 shared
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

        var tok_buf = try device.allocShared(@sizeOf(u32));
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
        if (self.coarse2) |*c2| c2.deinit();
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

    pub fn reset(self: *MtpMetalSession) void {
        self.pos = 0;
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

    fn encodeBodyOnEncoder(
        self: *const MtpMetalSession,
        enc: *metal.ComputeEncoder,
        tok_slice: BufferSlice,
        prev_hidden: BufferSlice,
        rope_pos: usize,
        kv_pos: usize,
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

        // 1. Lookup embed(token_id) -> emb_buf; RMSNorm embed & prev_hidden -> concat [e, h] -> mtp.fc -> hidden_a
        try gdn_metal.encodeEmbedLookupAny(self.photon_kernels, self.qwen38_kernels, enc, tok_slice, self.target_weights, BufferSlice.whole(&self.emb_buf), 1);
        enc.memoryBarrier();
        try self.photon_kernels.encodeRmsNorm(enc, BufferSlice.whole(&self.emb_buf), BufferSlice.whole(&mw.pre_fc_norm_embedding), BufferSlice.whole(&self.emb_norm), 1, d, cfg.rms_norm_eps);
        try self.photon_kernels.encodeRmsNorm(enc, prev_hidden, BufferSlice.whole(&mw.pre_fc_norm_hidden), BufferSlice.whole(&self.hid_norm), 1, d, cfg.rms_norm_eps);
        enc.memoryBarrier();
        try self.qwen38_kernels.encodeConcat2d(enc, BufferSlice.whole(&self.emb_norm), BufferSlice.whole(&self.hid_norm), BufferSlice.whole(&self.concat_buf), 1, d, d);
        enc.memoryBarrier();
        try gdn_metal.encodeLinearDispatch(self.photon_kernels, self.qwen38_kernels, self.int8_kernels, enc, BufferSlice.whole(&self.concat_buf), null, &mw.fc, BufferSlice.whole(&self.hidden_a), 1, d, 2 * d);
        enc.memoryBarrier();

        // 2. mtp.layers.0 (standard Qwen3_5 full_attention + SwiGLU MLP)
        const cur_in = BufferSlice.whole(&self.hidden_a);
        const cur_out = BufferSlice.whole(&self.hidden_b);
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

        const kv_len = kv_pos + 1;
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

        if (cfg.attn_output_gate) {
            try self.qwen38_kernels.encodeApplySigmoidGate(enc, BufferSlice.whole(&self.attn_out), BufferSlice.whole(&self.gate_buf), q_dim);
            enc.memoryBarrier();
        }
        try gdn_metal.encodeLinearAddResidualDispatch(self.photon_kernels, self.qwen38_kernels, self.int8_kernels, enc, BufferSlice.whole(&self.attn_out), null, &w.o_proj, cur_in, BufferSlice.whole(&self.sub_out), cur_out, 1, d, q_dim);
        enc.memoryBarrier();

        try self.photon_kernels.encodeRmsNorm(enc, cur_out, BufferSlice.whole(&w.post_attention_layernorm), BufferSlice.whole(&self.normed), 1, d, cfg.rms_norm_eps);
        enc.memoryBarrier();
        try gdn_metal.encodeSwiGluMlp(self.photon_kernels, self.qwen38_kernels, self.int8_kernels, enc, BufferSlice.whole(&self.normed), null, &w.mlp_gate, &w.mlp_up, &w.mlp_down, cur_out, BufferSlice.whole(&self.ffn_gate), BufferSlice.whole(&self.ffn_up), null, BufferSlice.whole(&self.sub_out), cur_in, 1, d, ff);
        enc.memoryBarrier();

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
    ) MetalRuntimeError!void {
        const cfg = &self.target_weights.config;
        const d = cfg.hidden_size;
        try self.encodeBodyOnEncoder(enc, tok_slice, prev_hidden, rope_pos, kv_pos);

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
    /// Runs ALL `k <= 8` greedy or lossless stochastic draft steps in ONE GPU CommandBuffer:
    /// - 3.2x less `lm_head` DRAM per step (397 MiB coarse-2 vs 1.27 GiB INT8)
    /// - Zero `logits_buf` DRAM write & zero 248K CPU logit scan
    /// - Emits exact sparse Top-K draft distributions so stochastic verify stays on GPU Split-V Top-K!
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
        const c2 = self.ensureCoarse2() orelse return null;
        if (k == 0 or k > MAX_MTP_CHAIN_K) return null;
        const cfg = &self.target_weights.config;
        if (seed_token >= cfg.vocab_size) return error.InvalidTokenId;
        if (self.pos >= self.max_seq or k > self.max_seq - self.pos) return error.ContextLengthExceeded;

        const lm = self.target_weights.lm_head.?.i8;
        const greedy = (sampling_cfg.mode == .greedy);
        const saved_pos = self.pos;
        const cand_k: usize = @min(@as(usize, MTP_SPARSE_TOP_K), cfg.vocab_size);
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

        (try self.tok_buf.asSliceMut(u32))[0] = seed_token;

        var cmd = try self.device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoderConcurrent();
        errdefer enc.end();

        const tok_slice = BufferSlice.whole(&self.tok_buf);
        var cur_hid = seed_hidden;
        for (0..k) |i| {
            try self.encodeBodyOnEncoder(&enc, tok_slice, cur_hid, base_rope_pos + i, self.pos + i);
            const u_rand: f32 = if (greedy) 0.0 else @floatCast(rng.nextUnitF64());
            try self.qwen38_kernels.encodeCoarse2FusedRescoreAndSampleMtp(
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
                cfg.vocab_size,
                cfg.hidden_size,
                cand_k,
                out_top_k,
                i,
                !greedy,
                inv_temp,
                sampling_cfg.top_p,
                sampling_cfg.min_p,
                u_rand,
            );
            if (i + 1 < k) {
                enc.memoryBarrier();
                cur_hid = BufferSlice.whole(&self.normed);
            }
        }
        enc.end();
        _ = try cmd.commitAndWait(null, "qwen38_mtp_coarse2_chain");
        self.pos += k;

        const gpu_toks = try c2.out_tokens.asSliceConst(u32);
        const gpu_p1 = try c2.out_top1_probs.asSliceConst(f32);
        const gpu_ids = try c2.out_topk_ids.asSliceConst(u32);
        const gpu_probs = try c2.out_topk_probs.asSliceConst(f32);
        const gpu_lens = try c2.out_topk_lens.asSliceConst(u32);

        var res = MtpChainDraftResult{ .saved_pos = saved_pos };
        var cum_p: f32 = 1.0;
        var kept: usize = 0;
        for (0..k) |i| {
            const p1 = gpu_p1[i];
            if (i > 0 and ((min_top1_prob > 0.0 and p1 < min_top1_prob) or (min_cum_prob > 0.0 and cum_p * p1 < min_cum_prob))) {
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
        if (kept < k) {
            self.rollbackTo(saved_pos + kept);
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

        var cmd = try self.device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoderConcurrent();
        errdefer enc.end();

        try self.encodeBodyOnEncoder(&enc, BufferSlice.whole(&self.tok_buf), prev_hidden, rope_pos, self.pos);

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
            .hybrid => |s| s.max_batch_chunk,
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

    // Ensure hidden-state tapping is cleanly disabled when generation finishes.
    if (df_opt != null) {
        // Defer clear so subsequent non-DFlash2 runs incur zero tap overhead.
    }
    defer if (df_opt != null) {
        target.setHiddenTapLayers(&.{}) catch {};
    };

    // 1. Prefill target (+ DFlash-2 5-layer tap ingestion / external drafter / suffix index)
    const base_rope_pos = target.effectiveRopePos();
    var cur_tok: u32 = undefined;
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
        .mtp => |m| m.reset(),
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
    const max_mtp_ext_k: usize = @max(@as(usize, 1), @min(opts.draft_k, @min(@as(usize, 7), @max(@as(usize, 1), target_max_k))));
    var draft_toks: [generation.suffix_draft.MAX_SUFFIX_DRAFT]u32 = undefined;
    var verify_batch: [generation.suffix_draft.MAX_SUFFIX_DRAFT + 1]u32 = undefined;
    const needs_dense_draft_logits = (!greedy and (drafter == .mtp or drafter == .external));
    const draft_logits_opt: ?[]f32 = if (needs_dense_draft_logits) try allocator.alloc(f32, max_mtp_ext_k * vocab) else null;
    defer if (draft_logits_opt) |b| allocator.free(b);

    const target_shared = target.sharedDFlash2Ref();

    // Track row index in target's last hidden buffer for MTP seeding
    var seed_hidden_row: usize = 0;
    var seed_from_prefill = true;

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

        const t_d0 = metal.profiler.hostTimeNs();
        switch (drafter) {
            .none => unreachable,
            .mtp => |m| {
                k = @min(max_mtp_ext_k, remaining);
                if (m.pos >= m.max_seq) return error.ContextLengthExceeded;
                k = @min(k, m.max_seq - m.pos);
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

        const t_v0 = metal.profiler.hostTimeNs();
        try target.snapshotState();
        const target_logits = try target.verifyDraftTokens(verify_batch[0 .. 1 + k]);
        const outcome = if (greedy)
            try speculative.verifyGreedy(draft_toks[0..k], target_logits, vocab)
        else if (needs_dense_draft_logits)
            try speculative.verifyStochastic(
                allocator,
                draft_toks[0..k],
                draft_logits_opt.?[0 .. k * vocab],
                target_logits,
                vocab,
                opts.sampling,
                &rng,
            )
        else if (step_has_df_sparse) blk: {
            var sparse_dists: [dflash2.MAX_DFLASH2_BLOCK]speculative.SparseDraftDist = undefined;
            for (0..k) |j| {
                sparse_dists[j] = .{
                    .ids = step_df_res.topk_ids[j][0..step_df_res.top_k],
                    .probs = step_df_res.topk_probs[j][0..step_df_res.top_k],
                };
            }
            break :blk try speculative.verifySparseStochastic(
                allocator,
                draft_toks[0..k],
                sparse_dists[0..k],
                target_logits,
                vocab,
                opts.sampling,
                &rng,
            );
        } else try speculative.verifySparseStochastic(
            allocator,
            draft_toks[0..k],
            null,
            target_logits,
            vocab,
            opts.sampling,
            &rng,
        );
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
                if (outcome.all_accepted) {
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
