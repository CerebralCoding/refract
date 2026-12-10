const std = @import("std");
const core = @import("../core/mod.zig");
const metal = @import("../metal/mod.zig");
const generation = @import("../generation/mod.zig");
const config_mod = @import("config.zig");
const gdn_cpu = @import("gdn_cpu.zig");
const gdn_metal = @import("gdn_metal.zig");
const hybrid_photon = @import("hybrid_photon.zig");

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
const speculative = generation.speculative;
const SpeculativeStats = speculative.SpeculativeStats;

pub const DrafterError = MetalRuntimeError || speculative.SpeculativeError;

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
        const argmax_out = try device.allocShared(@sizeOf(u32));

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

        var cmd = try self.device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoder();
        errdefer enc.end();

        // 1. Lookup embed(token_id) -> emb_buf; RMSNorm embed & prev_hidden -> concat [e, h] -> mtp.fc -> hidden_a
        try gdn_metal.encodeEmbedLookupAny(self.photon_kernels, self.qwen38_kernels, &enc, BufferSlice.whole(&self.tok_buf), self.target_weights, BufferSlice.whole(&self.emb_buf), 1);
        enc.memoryBarrier();
        try self.photon_kernels.encodeRmsNorm(&enc, BufferSlice.whole(&self.emb_buf), BufferSlice.whole(&mw.pre_fc_norm_embedding), BufferSlice.whole(&self.emb_norm), 1, d, cfg.rms_norm_eps);
        try self.photon_kernels.encodeRmsNorm(&enc, prev_hidden, BufferSlice.whole(&mw.pre_fc_norm_hidden), BufferSlice.whole(&self.hid_norm), 1, d, cfg.rms_norm_eps);
        enc.memoryBarrier();
        try self.qwen38_kernels.encodeConcat2d(&enc, BufferSlice.whole(&self.emb_norm), BufferSlice.whole(&self.hid_norm), BufferSlice.whole(&self.concat_buf), 1, d, d);
        enc.memoryBarrier();
        try gdn_metal.encodeLinearDispatch(self.photon_kernels, self.qwen38_kernels, self.int8_kernels, &enc, BufferSlice.whole(&self.concat_buf), null, &mw.fc, BufferSlice.whole(&self.hidden_a), 1, d, 2 * d);
        enc.memoryBarrier();

        // 2. mtp.layers.0 (standard Qwen3_5 full_attention + SwiGLU MLP)
        const cur_in = BufferSlice.whole(&self.hidden_a);
        const cur_out = BufferSlice.whole(&self.hidden_b);
        try self.photon_kernels.encodeRmsNorm(&enc, cur_in, BufferSlice.whole(&w.input_layernorm), BufferSlice.whole(&self.normed), 1, d, cfg.rms_norm_eps);
        enc.memoryBarrier();

        if (cfg.attn_output_gate) {
            try gdn_metal.encodeLinearDispatch(self.photon_kernels, self.qwen38_kernels, self.int8_kernels, &enc, BufferSlice.whole(&self.normed), null, &w.q_proj, BufferSlice.whole(&self.q_gate_buf), 1, q_proj_out, d);
        } else {
            try gdn_metal.encodeLinearDispatch(self.photon_kernels, self.qwen38_kernels, self.int8_kernels, &enc, BufferSlice.whole(&self.normed), null, &w.q_proj, BufferSlice.whole(&self.q_buf), 1, q_dim, d);
        }
        try gdn_metal.encodeLinearDispatch(self.photon_kernels, self.qwen38_kernels, self.int8_kernels, &enc, BufferSlice.whole(&self.normed), null, &w.k_proj, BufferSlice.whole(&self.k_buf), 1, kv_dim, d);
        try gdn_metal.encodeLinearDispatch(self.photon_kernels, self.qwen38_kernels, self.int8_kernels, &enc, BufferSlice.whole(&self.normed), null, &w.v_proj, BufferSlice.whole(&self.v_buf), 1, kv_dim, d);
        enc.memoryBarrier();

        if (cfg.attn_output_gate) {
            try self.qwen38_kernels.encodeSplitQGate(&enc, BufferSlice.whole(&self.q_gate_buf), BufferSlice.whole(&self.q_buf), BufferSlice.whole(&self.gate_buf), 1, n_heads, hd);
            enc.memoryBarrier();
        }
        try self.photon_kernels.encodeRmsNorm(&enc, BufferSlice.whole(&self.q_buf), BufferSlice.whole(&w.q_norm), BufferSlice.whole(&self.q_buf), n_heads, hd, cfg.rms_norm_eps);
        try self.photon_kernels.encodeRmsNorm(&enc, BufferSlice.whole(&self.k_buf), BufferSlice.whole(&w.k_norm), BufferSlice.whole(&self.k_buf), n_kv, hd, cfg.rms_norm_eps);
        enc.memoryBarrier();

        try self.qwen38_kernels.encodePartialRopeInPlace(&enc, BufferSlice.whole(&self.q_buf), 1, n_heads, hd, rdim, rope_pos, cfg.rope_theta);
        try self.qwen38_kernels.encodePartialRopeInPlace(&enc, BufferSlice.whole(&self.k_buf), 1, n_kv, hd, rdim, rope_pos, cfg.rope_theta);
        enc.memoryBarrier();

        const kv_len = self.pos + 1;
        if (self.kv.precision == .i8) {
            try self.photon_kernels.encodeKvCacheAppendI8(&enc, BufferSlice.whole(&self.k_buf), BufferSlice.whole(&self.v_buf), BufferSlice.whole(&self.kv.k_cache), BufferSlice.whole(&self.kv.v_cache), BufferSlice.whole(&self.kv.k_scales.?), BufferSlice.whole(&self.kv.v_scales.?), 1, n_kv, hd, self.pos, self.kv.max_seq);
            enc.memoryBarrier();
            try self.photon_kernels.encodeCausalSdpaKvI8(&enc, BufferSlice.whole(&self.q_buf), BufferSlice.whole(&self.kv.k_cache), BufferSlice.whole(&self.kv.v_cache), BufferSlice.whole(&self.kv.k_scales.?), BufferSlice.whole(&self.kv.v_scales.?), BufferSlice.whole(&self.attn_out), 1, kv_len, n_heads, n_kv, hd, self.pos);
        } else {
            try self.photon_kernels.encodeKvCacheAppend(&enc, BufferSlice.whole(&self.k_buf), BufferSlice.whole(&self.v_buf), BufferSlice.whole(&self.kv.k_cache), BufferSlice.whole(&self.kv.v_cache), 1, n_kv, hd, self.pos, self.kv.max_seq);
            enc.memoryBarrier();
            try self.photon_kernels.encodeCausalSdpa(&enc, BufferSlice.whole(&self.q_buf), BufferSlice.whole(&self.kv.k_cache), BufferSlice.whole(&self.kv.v_cache), BufferSlice.whole(&self.attn_out), 1, kv_len, n_heads, n_kv, hd, self.pos);
        }
        enc.memoryBarrier();

        if (cfg.attn_output_gate) {
            try self.qwen38_kernels.encodeApplySigmoidGate(&enc, BufferSlice.whole(&self.attn_out), BufferSlice.whole(&self.gate_buf), q_dim);
            enc.memoryBarrier();
        }
        try gdn_metal.encodeLinearAddResidualDispatch(self.photon_kernels, self.qwen38_kernels, self.int8_kernels, &enc, BufferSlice.whole(&self.attn_out), null, &w.o_proj, cur_in, BufferSlice.whole(&self.sub_out), cur_out, 1, d, q_dim);
        enc.memoryBarrier();

        try self.photon_kernels.encodeRmsNorm(&enc, cur_out, BufferSlice.whole(&w.post_attention_layernorm), BufferSlice.whole(&self.normed), 1, d, cfg.rms_norm_eps);
        enc.memoryBarrier();
        try gdn_metal.encodeSwiGluMlp(self.photon_kernels, self.qwen38_kernels, self.int8_kernels, &enc, BufferSlice.whole(&self.normed), null, &w.mlp_gate, &w.mlp_up, &w.mlp_down, cur_out, BufferSlice.whole(&self.ffn_gate), BufferSlice.whole(&self.ffn_up), null, BufferSlice.whole(&self.sub_out), cur_in, 1, d, ff);
        enc.memoryBarrier();

        // 3. Final MTP norm -> shared target lm_head -> optional GPU argmax
        try self.photon_kernels.encodeRmsNorm(&enc, cur_in, BufferSlice.whole(&mw.norm), BufferSlice.whole(&self.normed), 1, d, cfg.rms_norm_eps);
        enc.memoryBarrier();
        if (self.target_weights.lm_head) |*h| {
            try gdn_metal.encodeLinearDispatch(self.photon_kernels, self.qwen38_kernels, self.int8_kernels, &enc, BufferSlice.whole(&self.normed), null, h, BufferSlice.whole(&self.logits_buf), 1, cfg.vocab_size, d);
        } else {
            if (self.target_weights.embed_is_f16) return error.InvalidConfig;
            try self.photon_kernels.encodeLinear(&enc, BufferSlice.whole(&self.normed), BufferSlice.whole(&self.target_weights.embed_tokens), null, BufferSlice.whole(&self.logits_buf), 1, cfg.vocab_size, d);
        }
        if (run_argmax) {
            enc.memoryBarrier();
            try self.photon_kernels.encodeArgmax(&enc, BufferSlice.whole(&self.logits_buf), BufferSlice.whole(&self.argmax_vals), BufferSlice.whole(&self.argmax_idxs), BufferSlice.whole(&self.argmax_out), cfg.vocab_size);
        }

        enc.end();
        _ = try cmd.commitAndWait(null, "qwen38_mtp_step");
        self.pos += 1;

        if (run_argmax) {
            return (try self.argmax_out.asSliceConst(u32))[0];
        }
        return 0;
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
        const saved_pos = self.pos;
        if (k > out_tokens.len) return error.InvalidConfig;
        if (self.pos >= self.max_seq or k > self.max_seq - self.pos) return error.ContextLengthExceeded;

        const probs_tmp: []f64 = if (!greedy) try allocator.alloc(f64, vocab) else &.{};
        defer if (!greedy) allocator.free(probs_tmp);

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

    pub fn restoreStateTo(self: Qwen38TargetSession, accepted_count: usize) MetalRuntimeError!void {
        return switch (self) {
            .vanilla => |s| s.restoreStateTo(accepted_count),
            .hybrid => |s| s.restoreStateTo(accepted_count),
        };
    }

    pub fn lastHiddenSlice(self: Qwen38TargetSession, row: usize, normed: bool) BufferSlice {
        return switch (self) {
            .vanilla => |s| if (normed) s.lastNormedHiddenSlice(row) else s.lastRawHiddenSlice(row),
            .hybrid => |s| if (normed) s.lastNormedHiddenSlice(row) else s.lastRawHiddenSlice(row),
        };
    }
};

pub const Qwen38Drafter = union(enum) {
    none,
    mtp: *MtpMetalSession,
    external: *ExternalQwen38Drafter,
};

pub const GenerateQwen38Options = struct {
    max_new_tokens: usize = 64,
    draft_k: usize = 4,
    eos_token_id: ?u32 = null,
    ignore_eos: bool = false,
    sampling: SamplingConfig = .{},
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

/// Runs lossless generation on Vanilla or Hybrid PHOTON `Qwen3.8` / `Qwen3.5` with optional
/// Native MTP-1 or External Model speculative drafting.
pub fn generateQwen38(
    allocator: std.mem.Allocator,
    target: Qwen38TargetSession,
    drafter: Qwen38Drafter,
    prompt: []const u32,
    opts: GenerateQwen38Options,
) DrafterError!Qwen38GenerateResult {
    if (prompt.len == 0) return error.EmptyPrompt;
    try opts.sampling.validate();

    const vocab = target.vocabSize();
    const greedy = (opts.sampling.mode == .greedy);
    const eos_opt: ?u32 = if (opts.ignore_eos) null else opts.eos_token_id;
    var rng = SplitMix64.init(opts.sampling.seed);

    var emitted: std.ArrayList(u32) = .empty;
    errdefer emitted.deinit(allocator);
    var stats = SpeculativeStats{};

    const t_start_ns = metal.profiler.hostTimeNs();

    // 1. Prefill target (+ external drafter if enabled)
    var cur_tok: u32 = undefined;
    if (greedy) {
        cur_tok = try target.prefillGreedy(prompt);
    } else {
        const logits = try target.prefill(prompt);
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
            try e.prefill(prompt);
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

    // Fast path: No drafter (pure target decode)
    if (drafter == .none) {
        const probs: []f64 = if (!greedy) try allocator.alloc(f64, vocab) else &.{};
        defer if (!greedy) allocator.free(probs);

        while (emitted.items.len < opts.max_new_tokens) {
            const next_tok: u32 = if (greedy)
                try target.decodeGreedy(cur_tok)
            else blk: {
                const logits = try target.decodeStep(cur_tok);
                try speculative.computeFilteredProbs(allocator, logits[0..vocab], opts.sampling, probs);
                break :blk sampleFromProbsLocal(probs, rng.nextUnitF64());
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

    // Speculative decode path (MTP or External drafter)
    const max_k: usize = @max(@as(usize, 1), @min(opts.draft_k, @as(usize, 7)));
    var draft_toks: [8]u32 = undefined;
    var verify_batch: [9]u32 = undefined;
    const draft_logits_opt: ?[]f32 = if (!greedy) try allocator.alloc(f32, max_k * vocab) else null;
    defer if (draft_logits_opt) |b| allocator.free(b);

    // Track row index in target's last hidden buffer for MTP seeding
    var seed_hidden_row: usize = if (prompt.len > 0) 0 else 0;
    var seed_from_prefill = true;

    while (emitted.items.len < opts.max_new_tokens) {
        const remaining = opts.max_new_tokens - emitted.items.len;
        var k: usize = @min(max_k, remaining);

        // Hybrid PHOTON `rem_in_chunk` boundary capping: avoid splitting a 27B verify forward
        // pass into TWO full passes across a coarse chunk boundary `B`!
        if (target == .hybrid) {
            const hs = target.hybrid;
            const rem_in_chunk = hs.hcfg.coarse_chunk_size - (hs.pos % hs.hcfg.coarse_chunk_size);
            if (rem_in_chunk == 1) {
                // Advance MTP before target overwrites hidden_a/normed, then step single token cleanly.
                if (drafter == .mtp) {
                    const m = drafter.mtp;
                    const hid_row: usize = if (seed_from_prefill)
                        (if (hs.last_chunk_len > 0) hs.last_chunk_len - 1 else 0)
                    else
                        seed_hidden_row;
                    const seed_hid = target.lastHiddenSlice(hid_row, m.use_normed_target_hidden);
                    _ = try m.stepFromGpuHidden(cur_tok, seed_hid, if (target.pos() > 0) target.pos() - 1 else 0, false);
                }
                const next_tok: u32 = if (greedy)
                    try target.decodeGreedy(cur_tok)
                else blk: {
                    const logits = try target.decodeStep(cur_tok);
                    const p = try allocator.alloc(f64, vocab);
                    defer allocator.free(p);
                    try speculative.computeFilteredProbs(allocator, logits[0..vocab], opts.sampling, p);
                    break :blk sampleFromProbsLocal(p, rng.nextUnitF64());
                };
                if (drafter == .external) {
                    _ = try drafter.external.session.decodeGreedy(cur_tok);
                }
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
            k = @min(k, rem_in_chunk - 1);
        }

        // Cap `k` to remaining MTP KV capacity so `draftK` never overflows `max_seq`.
        if (drafter == .mtp) {
            const m = drafter.mtp;
            if (m.pos >= m.max_seq) return error.ContextLengthExceeded;
            k = @min(k, m.max_seq - m.pos);
        }

        // 1. Draft K tokens
        const t_d0 = metal.profiler.hostTimeNs();
        var mtp_saved_pos: usize = 0;
        var mtp_rope_base: usize = 0;
        switch (drafter) {
            .none => unreachable,
            .mtp => |m| {
                const hid_row: usize = if (seed_from_prefill)
                    switch (target) {
                        .vanilla => |s| if (s.last_chunk_len > 0) s.last_chunk_len - 1 else 0,
                        .hybrid => |s| if (s.last_chunk_len > 0) s.last_chunk_len - 1 else 0,
                    }
                else
                    seed_hidden_row;
                const seed_hid = target.lastHiddenSlice(hid_row, m.use_normed_target_hidden);
                mtp_rope_base = if (target.pos() > 0) target.pos() - 1 else 0;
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
        }
        stats.draft_ns += metal.profiler.hostTimeNs() -| t_d0;

        // 2. Verify `[cur_tok, d_0, ..., d_{k-1}]` in ONE batched forward pass on Target!
        verify_batch[0] = cur_tok;
        @memcpy(verify_batch[1 .. 1 + k], draft_toks[0..k]);

        const t_v0 = metal.profiler.hostTimeNs();
        try target.snapshotState();
        const target_logits = try target.verifyDraftTokens(verify_batch[0 .. 1 + k]);
        const outcome = if (greedy)
            try speculative.verifyGreedy(draft_toks[0..k], target_logits, vocab)
        else
            try speculative.verifyStochastic(
                allocator,
                draft_toks[0..k],
                draft_logits_opt.?[0 .. k * vocab],
                target_logits,
                vocab,
                opts.sampling,
                &rng,
            );
        stats.verify_ns += metal.profiler.hostTimeNs() -| t_v0;

        stats.steps += 1;
        stats.draft_proposed += k;
        stats.draft_accepted += outcome.accepted_count;

        // 3. Roll back Target & Drafter to exact committed position `saved_pos + outcome.accepted_count + 1`
        const t_r0 = metal.profiler.hostTimeNs();
        try target.restoreStateTo(outcome.accepted_count + 1);
        switch (drafter) {
            .none => unreachable,
            .mtp => |m| {
                if (outcome.all_accepted) {
                    // `draftK` wrote MTP KV slots `[mtp_saved_pos .. mtp_saved_pos + k)` for `[cur_tok, d_0..d_{k-2}]`.
                    // Populate slot `mtp_saved_pos + k` with `(d_{k-1}, target_h_{T+k-1})` when generation continues
                    // so `m.pos` never advances past written KV slots.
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
                    // For `a < k`, `a + 1 <= k`, so slots `[mtp_saved_pos .. mtp_saved_pos + a]` were all written by `draftK`.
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
        }
        stats.rollback_ns += metal.profiler.hostTimeNs() -| t_r0;

        // 4. Emit accepted draft tokens + next (corrected or bonus) token
        var hit_eos = false;
        for (0..outcome.accepted_count) |i| {
            const tok = draft_toks[i];
            try emitted.append(allocator, tok);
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
        stats.total_emitted += 1;
        seed_hidden_row = outcome.accepted_count;
        seed_from_prefill = false;

        if (eos_opt) |eos| {
            if (cur_tok == eos) break;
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
