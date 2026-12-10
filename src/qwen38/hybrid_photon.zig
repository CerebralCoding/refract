const std = @import("std");
const core = @import("../core/mod.zig");
const metal = @import("../metal/mod.zig");
const config_mod = @import("config.zig");
const cpu_mod = @import("gdn_cpu.zig");
const metal_mod = @import("gdn_metal.zig");

const MetalError = core.MetalError;
const Device = metal.Device;
const Buffer = metal.Buffer;
const StorageMode = metal.StorageMode;
const BufferSlice = metal.BufferSlice;
const PhotonKernelLib = metal.PhotonKernelLib;
const Int8KernelLib = metal.int8_kernels.Int8KernelLib;
const KvPrecision = metal.KvPrecision;

const Qwen38Config = config_mod.Qwen38Config;
const Qwen38HostWeights = config_mod.Qwen38HostWeights;
const Qwen38Error = config_mod.Qwen38Error;
const MetalRuntimeError = metal_mod.MetalRuntimeError;
const Qwen38KernelLib = metal_mod.Qwen38KernelLib;
const Qwen38MetalWeights = metal_mod.Qwen38MetalWeights;
const MetalGdnLayerState = metal_mod.MetalGdnLayerState;
const MetalLinearWeight = metal_mod.MetalLinearWeight;
const WeightPrecision = metal_mod.WeightPrecision;

/// Asymmetric Hybrid PHOTON configuration for Qwen3.8 / Qwen3.5:
/// - Keeps ALL `N_lin` Gated DeltaNet layers intact & strictly O(1) inside `dec[1]`.
/// - Converts ONLY the `N_full` full-attention layers to Split-Region SWA (`W`) +
///   `R_1` coarse prefix from a compact `enc[2]` (`B=16`, `N_enc` layers, INT8 KV) +
///   Lightning-Indexer top-`K` sparse recall.
pub const Qwen38HybridPhotonConfig = struct {
    swa_window: usize = 128,
    coarse_chunk_size: usize = 16,
    prefix_len: usize = 2,
    coarse_enc_layers: usize = 4,
    sparse_recall_top_k: usize = 4,
    indexer_dim: usize = 64,
    indexer_heads: usize = 4,
    coarse_kv_precision: KvPrecision = .i8,

    pub fn swaRingCap(self: Qwen38HybridPhotonConfig) usize {
        return self.swa_window + 1;
    }

    pub fn recallTokenCapacity(self: Qwen38HybridPhotonConfig) usize {
        return self.sparse_recall_top_k * self.coarse_chunk_size;
    }

    pub fn fixedFullAttnSlots(self: Qwen38HybridPhotonConfig) usize {
        return self.swaRingCap() + self.prefix_len + self.recallTokenCapacity();
    }
};

/// Exact analytic memory & concurrency comparison between Vanilla Qwen3.5/Qwen3.8
/// (BF16 / INT8 KV) and Refract's Asymmetric Hybrid PHOTON (`enc[2]` + SWA + Lightning Indexer).
pub const Qwen38MemoryComparison = struct {
    context_len: usize,
    budget_bytes: u64,

    // Weight footprints (i8-nax16 linears + BF16 embeddings + FP32 norms/SSM)
    vanilla_lm_i8_bytes: u64,
    hybrid_photon_lm_i8_bytes: u64,

    // Per-session state breakdown
    gdn_state_bytes: u64,
    vanilla_bf16_kv_bytes: u64,
    vanilla_i8_kv_bytes: u64,
    hybrid_swa_prefix_recall_kv_bytes: u64,
    hybrid_coarse_enc_kv_bytes: u64,

    // Per-session totals (GDN + KV)
    vanilla_bf16_session_bytes: u64,
    vanilla_i8_session_bytes: u64,
    hybrid_photon_session_bytes: u64,

    // Ratios
    compression_vs_bf16: f64,
    compression_vs_i8: f64,

    // Multi-session concurrency on `budget_bytes` (e.g., 86 GiB on 128 GiB M5 Max)
    vanilla_bf16_total_c16: u64,
    vanilla_i8_total_c16: u64,
    hybrid_photon_total_c16: u64,
    vanilla_bf16_total_c32: u64,
    vanilla_i8_total_c32: u64,
    hybrid_photon_total_c32: u64,
    vanilla_bf16_max_c: usize,
    vanilla_i8_max_c: usize,
    hybrid_photon_max_c: usize,

    pub fn compute(
        cfg: *const Qwen38Config,
        hcfg: Qwen38HybridPhotonConfig,
        context_len: usize,
        budget_bytes: u64,
    ) Qwen38MemoryComparison {
        const n_lin: u64 = @intCast(cfg.numLinearLayers());
        const n_full: u64 = @intCast(cfg.numFullLayers());
        const hv: u64 = @intCast(cfg.linear_num_value_heads);
        const dk: u64 = @intCast(cfg.linear_key_head_dim);
        const dv: u64 = @intCast(cfg.linear_value_head_dim);
        const conv_dim: u64 = @intCast(cfg.convDim());
        const ck: u64 = @intCast(cfg.linear_conv_kernel_dim);
        const h_kv: u64 = @intCast(cfg.num_key_value_heads);
        const hd: u64 = @intCast(cfg.head_dim);
        const ctx: u64 = @intCast(context_len);

        // 1. GDN recurrent + conv1d state (strictly O(1) FP32 across all N_lin layers)
        const per_lin_state: u64 = hv * dk * dv * 4 + conv_dim * ck * 4;
        const gdn_state_bytes: u64 = n_lin * per_lin_state;

        // 2. Vanilla full-attention KV cache
        const vanilla_bf16_kv_bytes: u64 = n_full * ctx * 2 * h_kv * hd * 2;
        const vanilla_i8_kv_bytes: u64 = n_full * ctx * 2 * h_kv * (hd + 4);

        // 3. Asymmetric Hybrid PHOTON per-session KV:
        //    - Fixed O(1) SWA + prefix + top-K recall FP32 KV across N_full layers
        //    - Compact coarse enc[2] INT8 KV over ceil(context_len / B) coarse chunks
        const fixed_slots: u64 = @intCast(hcfg.fixedFullAttnSlots());
        const hybrid_swa_kv_bytes: u64 = n_full * fixed_slots * 2 * h_kv * hd * 4;
        const coarse_chunks: u64 = @intCast((context_len + hcfg.coarse_chunk_size - 1) / hcfg.coarse_chunk_size);
        const n_enc: u64 = @intCast(hcfg.coarse_enc_layers);
        const coarse_elem_bytes: u64 = if (hcfg.coarse_kv_precision == .i8) (hd + 4) else (hd * 4);
        const hybrid_coarse_kv_bytes: u64 = n_enc * coarse_chunks * 2 * h_kv * coarse_elem_bytes;

        const van_bf16_sess = gdn_state_bytes + vanilla_bf16_kv_bytes;
        const van_i8_sess = gdn_state_bytes + vanilla_i8_kv_bytes;
        const hyb_sess = gdn_state_bytes + hybrid_swa_kv_bytes + hybrid_coarse_kv_bytes;

        // 4. Weight footprint (i8-nax16 linears + BF16 embed + FP32 small tensors)
        const acc = cfg.parameterAccounting();
        const non_embed_lm_params = acc.lm_total_params - acc.embed_params;
        // Per-row scales add ~0.1% overhead; BF16 embed = 2 bytes/param.
        const vanilla_lm_i8_bytes: u64 = non_embed_lm_params + (acc.embed_params * 2);
        const per_full_layer_i8 = acc.per_full_layer_params;
        const converter_and_idx_bytes: u64 = @as(u64, @intCast(hcfg.prefix_len)) *
            @as(u64, @intCast(cfg.hidden_size)) * @as(u64, @intCast(cfg.hidden_size)) +
            2 * @as(u64, @intCast(cfg.hidden_size)) * @as(u64, @intCast(hcfg.indexer_heads * hcfg.indexer_dim));
        const hybrid_lm_i8_bytes: u64 = vanilla_lm_i8_bytes + n_enc * per_full_layer_i8 + converter_and_idx_bytes;

        return .{
            .context_len = context_len,
            .budget_bytes = budget_bytes,
            .vanilla_lm_i8_bytes = vanilla_lm_i8_bytes,
            .hybrid_photon_lm_i8_bytes = hybrid_lm_i8_bytes,
            .gdn_state_bytes = gdn_state_bytes,
            .vanilla_bf16_kv_bytes = vanilla_bf16_kv_bytes,
            .vanilla_i8_kv_bytes = vanilla_i8_kv_bytes,
            .hybrid_swa_prefix_recall_kv_bytes = hybrid_swa_kv_bytes,
            .hybrid_coarse_enc_kv_bytes = hybrid_coarse_kv_bytes,
            .vanilla_bf16_session_bytes = van_bf16_sess,
            .vanilla_i8_session_bytes = van_i8_sess,
            .hybrid_photon_session_bytes = hyb_sess,
            .compression_vs_bf16 = @as(f64, @floatFromInt(van_bf16_sess)) / @as(f64, @floatFromInt(hyb_sess)),
            .compression_vs_i8 = @as(f64, @floatFromInt(van_i8_sess)) / @as(f64, @floatFromInt(hyb_sess)),
            .vanilla_bf16_total_c16 = vanilla_lm_i8_bytes + 16 * van_bf16_sess,
            .vanilla_i8_total_c16 = vanilla_lm_i8_bytes + 16 * van_i8_sess,
            .hybrid_photon_total_c16 = hybrid_lm_i8_bytes + 16 * hyb_sess,
            .vanilla_bf16_total_c32 = vanilla_lm_i8_bytes + 32 * van_bf16_sess,
            .vanilla_i8_total_c32 = vanilla_lm_i8_bytes + 32 * van_i8_sess,
            .hybrid_photon_total_c32 = hybrid_lm_i8_bytes + 32 * hyb_sess,
            .vanilla_bf16_max_c = if (budget_bytes > vanilla_lm_i8_bytes) @intCast((budget_bytes - vanilla_lm_i8_bytes) / van_bf16_sess) else 0,
            .vanilla_i8_max_c = if (budget_bytes > vanilla_lm_i8_bytes) @intCast((budget_bytes - vanilla_lm_i8_bytes) / van_i8_sess) else 0,
            .hybrid_photon_max_c = if (budget_bytes > hybrid_lm_i8_bytes) @intCast((budget_bytes - hybrid_lm_i8_bytes) / hyb_sess) else 0,
        };
    }
};

// ============================================================================
// Compact Coarse Tower (`enc[2]`) + Context Converter + Lightning Indexer Weights
// ============================================================================

pub const HybridCoarseHostWeights = struct {
    allocator: std.mem.Allocator,
    d_model: usize,
    prefix_len: usize,
    indexer_heads: usize,
    indexer_dim: usize,
    /// Context Converter `U`: `[prefix_len * d_model, d_model]` + bias `[prefix_len * d_model]`.
    converter_w: []f32,
    converter_b: []f32,
    /// Compact `enc[2]` coarse projection `W_enc`: `[d_model, d_model]` (residual gated latent update).
    enc_norm: []f32,
    enc_proj: []f32,
    /// Lightning Indexer projections `W_q`, `W_k`: `[indexer_heads * indexer_dim, d_model]`, `w_head`: `[indexer_heads]`.
    idx_w_q: []f32,
    idx_w_k: []f32,
    idx_w_head: []f32,

    pub fn initDeterministic(
        allocator: std.mem.Allocator,
        d_model: usize,
        hcfg: Qwen38HybridPhotonConfig,
        seed: u64,
    ) std.mem.Allocator.Error!HybridCoarseHostWeights {
        var prng = std.Random.DefaultPrng.init(seed);
        const rand = prng.random();
        const exp_dim = hcfg.prefix_len * d_model;
        const idx_total = hcfg.indexer_heads * hcfg.indexer_dim;
        const scale_d: f32 = 0.15 / @sqrt(@as(f32, @floatFromInt(d_model)));

        const converter_w = try allocRandSlice(allocator, rand, exp_dim * d_model, scale_d);
        errdefer allocator.free(converter_w);
        const converter_b = try allocRandSlice(allocator, rand, exp_dim, 0.02);
        errdefer allocator.free(converter_b);
        const enc_norm = try allocator.alloc(f32, d_model);
        errdefer allocator.free(enc_norm);
        @memset(enc_norm, 1.0);
        const enc_proj = try allocRandSlice(allocator, rand, d_model * d_model, scale_d);
        errdefer allocator.free(enc_proj);
        const idx_w_q = try allocRandSlice(allocator, rand, idx_total * d_model, scale_d);
        errdefer allocator.free(idx_w_q);
        const idx_w_k = try allocRandSlice(allocator, rand, idx_total * d_model, scale_d);
        errdefer allocator.free(idx_w_k);
        const idx_w_head = try allocator.alloc(f32, hcfg.indexer_heads);
        for (idx_w_head) |*v| v.* = 1.0 / @as(f32, @floatFromInt(hcfg.indexer_heads));

        return .{
            .allocator = allocator,
            .d_model = d_model,
            .prefix_len = hcfg.prefix_len,
            .indexer_heads = hcfg.indexer_heads,
            .indexer_dim = hcfg.indexer_dim,
            .converter_w = converter_w,
            .converter_b = converter_b,
            .enc_norm = enc_norm,
            .enc_proj = enc_proj,
            .idx_w_q = idx_w_q,
            .idx_w_k = idx_w_k,
            .idx_w_head = idx_w_head,
        };
    }

    pub fn deinit(self: *HybridCoarseHostWeights) void {
        self.allocator.free(self.idx_w_head);
        self.allocator.free(self.idx_w_k);
        self.allocator.free(self.idx_w_q);
        self.allocator.free(self.enc_proj);
        self.allocator.free(self.enc_norm);
        self.allocator.free(self.converter_b);
        self.allocator.free(self.converter_w);
    }
};

fn allocRandSlice(allocator: std.mem.Allocator, rand: std.Random, n: usize, scale: f32) std.mem.Allocator.Error![]f32 {
    const out = try allocator.alloc(f32, n);
    for (out) |*v| v.* = (rand.float(f32) * 2.0 - 1.0) * scale;
    return out;
}

pub const HybridCoarseMetalWeights = struct {
    converter_w: Buffer,
    converter_b: Buffer,
    enc_norm: Buffer,
    enc_proj: Buffer,
    idx_w_q: Buffer,
    idx_w_k: Buffer,
    idx_w_head: Buffer,

    pub fn upload(device: *Device, host: *const HybridCoarseHostWeights, mode: StorageMode) MetalRuntimeError!HybridCoarseMetalWeights {
        var converter_w = try metal_mod.uploadF32Buffer(device, host.converter_w, mode);
        errdefer converter_w.deinit();
        var converter_b = try metal_mod.uploadF32Buffer(device, host.converter_b, mode);
        errdefer converter_b.deinit();
        var enc_norm = try metal_mod.uploadF32Buffer(device, host.enc_norm, mode);
        errdefer enc_norm.deinit();
        var enc_proj = try metal_mod.uploadF32Buffer(device, host.enc_proj, mode);
        errdefer enc_proj.deinit();
        var idx_w_q = try metal_mod.uploadF32Buffer(device, host.idx_w_q, mode);
        errdefer idx_w_q.deinit();
        var idx_w_k = try metal_mod.uploadF32Buffer(device, host.idx_w_k, mode);
        errdefer idx_w_k.deinit();
        const idx_w_head = try metal_mod.uploadF32Buffer(device, host.idx_w_head, mode);

        return .{
            .converter_w = converter_w,
            .converter_b = converter_b,
            .enc_norm = enc_norm,
            .enc_proj = enc_proj,
            .idx_w_q = idx_w_q,
            .idx_w_k = idx_w_k,
            .idx_w_head = idx_w_head,
        };
    }

    pub fn deinit(self: *HybridCoarseMetalWeights) void {
        self.idx_w_head.deinit();
        self.idx_w_k.deinit();
        self.idx_w_q.deinit();
        self.enc_proj.deinit();
        self.enc_norm.deinit();
        self.converter_b.deinit();
        self.converter_w.deinit();
    }
};

// ============================================================================
// Asymmetric Hybrid PHOTON CPU Reference (exact parity oracle for Hybrid Metal)
// ============================================================================

const CpuSwaFullState = struct {
    k_pref: []f32, // [R_1, H_kv, head_dim]
    v_pref: []f32, // [R_1, H_kv, head_dim]
    k_ring: []f32, // [W+1, H_kv, head_dim]
    v_ring: []f32, // [W+1, H_kv, head_dim]
    ring_cap: usize,

    fn init(allocator: std.mem.Allocator, cfg: *const Qwen38Config, hcfg: Qwen38HybridPhotonConfig) std.mem.Allocator.Error!CpuSwaFullState {
        const kv_dim = cfg.kvDim();
        const r_cap = hcfg.swaRingCap();
        const k_pref = try allocator.alloc(f32, hcfg.prefix_len * kv_dim);
        errdefer allocator.free(k_pref);
        @memset(k_pref, 0.0);
        const v_pref = try allocator.alloc(f32, hcfg.prefix_len * kv_dim);
        errdefer allocator.free(v_pref);
        @memset(v_pref, 0.0);
        const k_ring = try allocator.alloc(f32, r_cap * kv_dim);
        errdefer allocator.free(k_ring);
        @memset(k_ring, 0.0);
        const v_ring = try allocator.alloc(f32, r_cap * kv_dim);
        @memset(v_ring, 0.0);
        return .{ .k_pref = k_pref, .v_pref = v_pref, .k_ring = k_ring, .v_ring = v_ring, .ring_cap = r_cap };
    }

    fn deinit(self: *CpuSwaFullState, allocator: std.mem.Allocator) void {
        allocator.free(self.v_ring);
        allocator.free(self.k_ring);
        allocator.free(self.v_pref);
        allocator.free(self.k_pref);
    }
};

const CpuHybridLayerState = union(config_mod.LayerType) {
    linear_attention: struct {
        conv_state: []f32,
        ssm_state: []f32,
    },
    full_attention: CpuSwaFullState,

    fn deinit(self: *CpuHybridLayerState, allocator: std.mem.Allocator) void {
        switch (self.*) {
            .linear_attention => |*g| {
                allocator.free(g.ssm_state);
                allocator.free(g.conv_state);
            },
            .full_attention => |*f| f.deinit(allocator),
        }
    }
};

/// CPU reference oracle for Asymmetric Hybrid PHOTON (`dec[1]` GDN O(1) + Split-Region SWA +
/// `enc[2]` coarse prefix). Used to verify exact `<= 1e-4` CPU-vs-Metal parity.
pub const Qwen38HybridPhotonCpu = struct {
    allocator: std.mem.Allocator,
    weights: *const Qwen38HostWeights,
    coarse: *const HybridCoarseHostWeights,
    hcfg: Qwen38HybridPhotonConfig,
    pos: usize = 0,
    layer_states: []CpuHybridLayerState,
    chunk_accum: []f32, // [D] running mean of current coarse chunk
    chunk_fill: usize = 0,
    active_chunk_idx: usize = 0,
    prefix_latents: []f32, // [R_1, D]

    // Scratch
    hidden: []f32,
    normed: []f32,
    sub_out: []f32,
    qkv_buf: []f32,
    qkv_conv_buf: []f32,
    z_buf: []f32,
    a_buf: []f32,
    b_buf: []f32,
    gdn_out: []f32,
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
        coarse: *const HybridCoarseHostWeights,
        hcfg: Qwen38HybridPhotonConfig,
    ) Qwen38Error!Qwen38HybridPhotonCpu {
        const cfg = &weights.config;
        const d = cfg.hidden_size;
        const ff = cfg.intermediate_size;
        const layer_states = try allocator.alloc(CpuHybridLayerState, cfg.num_hidden_layers);
        var built: usize = 0;
        errdefer {
            for (layer_states[0..built]) |*s| s.deinit(allocator);
            allocator.free(layer_states);
        }
        for (0..cfg.num_hidden_layers) |li| {
            layer_states[li] = switch (cfg.layer_types[li]) {
                .linear_attention => blk: {
                    const cs = try allocator.alloc(f32, cfg.convDim() * cfg.linear_conv_kernel_dim);
                    errdefer allocator.free(cs);
                    @memset(cs, 0.0);
                    const ss = try allocator.alloc(f32, cfg.linear_num_value_heads * cfg.linear_key_head_dim * cfg.linear_value_head_dim);
                    @memset(ss, 0.0);
                    break :blk .{ .linear_attention = .{ .conv_state = cs, .ssm_state = ss } };
                },
                .full_attention => .{ .full_attention = try CpuSwaFullState.init(allocator, cfg, hcfg) },
            };
            built += 1;
        }

        const chunk_accum = try allocator.alloc(f32, d);
        errdefer allocator.free(chunk_accum);
        @memset(chunk_accum, 0.0);
        const prefix_latents = try allocator.alloc(f32, hcfg.prefix_len * d);
        errdefer allocator.free(prefix_latents);
        @memset(prefix_latents, 0.0);

        const hidden = try allocator.alloc(f32, d);
        errdefer allocator.free(hidden);
        const normed = try allocator.alloc(f32, d);
        errdefer allocator.free(normed);
        const sub_out = try allocator.alloc(f32, d);
        errdefer allocator.free(sub_out);
        const qkv_buf = try allocator.alloc(f32, cfg.convDim());
        errdefer allocator.free(qkv_buf);
        const qkv_conv_buf = try allocator.alloc(f32, cfg.convDim());
        errdefer allocator.free(qkv_conv_buf);
        const z_buf = try allocator.alloc(f32, cfg.valueDim());
        errdefer allocator.free(z_buf);
        const a_buf = try allocator.alloc(f32, cfg.linear_num_value_heads);
        errdefer allocator.free(a_buf);
        const b_buf = try allocator.alloc(f32, cfg.linear_num_value_heads);
        errdefer allocator.free(b_buf);
        const gdn_out = try allocator.alloc(f32, cfg.valueDim());
        errdefer allocator.free(gdn_out);
        const q_gate_buf = try allocator.alloc(f32, cfg.qProjOutDim());
        errdefer allocator.free(q_gate_buf);
        const q_buf = try allocator.alloc(f32, cfg.qDim());
        errdefer allocator.free(q_buf);
        const gate_buf = try allocator.alloc(f32, cfg.qDim());
        errdefer allocator.free(gate_buf);
        const k_buf = try allocator.alloc(f32, cfg.kvDim());
        errdefer allocator.free(k_buf);
        const v_buf = try allocator.alloc(f32, cfg.kvDim());
        errdefer allocator.free(v_buf);
        const attn_out = try allocator.alloc(f32, cfg.qDim());
        errdefer allocator.free(attn_out);
        const ffn_gate = try allocator.alloc(f32, ff);
        errdefer allocator.free(ffn_gate);
        const ffn_up = try allocator.alloc(f32, ff);
        errdefer allocator.free(ffn_up);
        const logits = try allocator.alloc(f32, cfg.vocab_size);

        var sess = Qwen38HybridPhotonCpu{
            .allocator = allocator,
            .weights = weights,
            .coarse = coarse,
            .hcfg = hcfg,
            .layer_states = layer_states,
            .chunk_accum = chunk_accum,
            .prefix_latents = prefix_latents,
            .hidden = hidden,
            .normed = normed,
            .sub_out = sub_out,
            .qkv_buf = qkv_buf,
            .qkv_conv_buf = qkv_conv_buf,
            .z_buf = z_buf,
            .a_buf = a_buf,
            .b_buf = b_buf,
            .gdn_out = gdn_out,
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
        // Seed chunk 0 prefix from zero start latent (exact PHOTON RecGen semantics).
        sess.refreshCoarsePrefix(0);
        return sess;
    }

    pub fn deinit(self: *Qwen38HybridPhotonCpu) void {
        self.allocator.free(self.logits);
        self.allocator.free(self.ffn_up);
        self.allocator.free(self.ffn_gate);
        self.allocator.free(self.attn_out);
        self.allocator.free(self.v_buf);
        self.allocator.free(self.k_buf);
        self.allocator.free(self.gate_buf);
        self.allocator.free(self.q_buf);
        self.allocator.free(self.q_gate_buf);
        self.allocator.free(self.gdn_out);
        self.allocator.free(self.b_buf);
        self.allocator.free(self.a_buf);
        self.allocator.free(self.z_buf);
        self.allocator.free(self.qkv_conv_buf);
        self.allocator.free(self.qkv_buf);
        self.allocator.free(self.sub_out);
        self.allocator.free(self.normed);
        self.allocator.free(self.hidden);
        self.allocator.free(self.prefix_latents);
        self.allocator.free(self.chunk_accum);
        for (self.layer_states) |*s| s.deinit(self.allocator);
        self.allocator.free(self.layer_states);
    }

    fn refreshCoarsePrefix(self: *Qwen38HybridPhotonCpu, chunk_idx: usize) void {
        const cfg = &self.weights.config;
        const d = cfg.hidden_size;
        const r1 = self.hcfg.prefix_len;
        const n_kv = cfg.num_key_value_heads;
        const hd = cfg.head_dim;
        const rdim = cfg.rotaryDim();
        const kv_dim = cfg.kvDim();

        // Compact enc[2] step on mean-pooled chunk summary: z = mean + W_enc(RMSNorm(mean))
        var mean_vec: [8192]f32 = undefined;
        const denom: f32 = if (self.chunk_fill > 0) @floatFromInt(self.chunk_fill) else 1.0;
        for (0..d) |i| mean_vec[i] = self.chunk_accum[i] / denom;
        cpu_mod.rmsNormF64(mean_vec[0..d], self.coarse.enc_norm, self.normed, cfg.rms_norm_eps);
        cpu_mod.matvecF64(self.normed, self.coarse.enc_proj, self.sub_out, d, d);
        for (0..d) |i| mean_vec[i] += self.sub_out[i];

        // Context Converter U: [D] -> [R_1, D] + bias
        cpu_mod.matvecF64(mean_vec[0..d], self.coarse.converter_w, self.prefix_latents, r1 * d, d);
        for (0..r1 * d) |i| self.prefix_latents[i] += self.coarse.converter_b[i];

        // Project ephemeral prefix K/V for each full-attention layer with chunk-aligned partial RoPE!
        for (0..cfg.num_hidden_layers) |li| {
            if (self.weights.layers[li] == .full_attention) {
                const lw = &self.weights.layers[li].full_attention;
                const st = &self.layer_states[li].full_attention;
                for (0..r1) |r| {
                    const p_in = self.prefix_latents[r * d ..][0..d];
                    cpu_mod.rmsNormF64(p_in, lw.input_layernorm, self.normed, cfg.rms_norm_eps);
                    const k_dst = st.k_pref[r * kv_dim ..][0..kv_dim];
                    const v_dst = st.v_pref[r * kv_dim ..][0..kv_dim];
                    cpu_mod.matvecF64(self.normed, lw.k_proj, k_dst, kv_dim, d);
                    cpu_mod.matvecF64(self.normed, lw.v_proj, v_dst, kv_dim, d);
                    for (0..n_kv) |h| {
                        const ks = k_dst[h * hd ..][0..hd];
                        cpu_mod.rmsNormF64(ks, lw.k_norm, ks, cfg.rms_norm_eps);
                    }
                    const rope_pos = chunk_idx * self.hcfg.coarse_chunk_size + r;
                    cpu_mod.applyPartialRopeInPlace(k_dst, n_kv, hd, rdim, rope_pos, cfg.rope_theta);
                }
            }
        }
        self.active_chunk_idx = chunk_idx;
        @memset(self.chunk_accum, 0.0);
        self.chunk_fill = 0;
    }

    pub fn prefill(self: *Qwen38HybridPhotonCpu, tokens: []const u32) Qwen38Error![]const f32 {
        if (tokens.len == 0) return error.EmptyPrompt;
        for (tokens[0 .. tokens.len - 1]) |tok| {
            try self.stepHiddenOnly(tok);
        }
        return self.decodeStep(tokens[tokens.len - 1]);
    }

    pub fn decodeStep(self: *Qwen38HybridPhotonCpu, token_id: u32) Qwen38Error![]const f32 {
        try self.stepHiddenOnly(token_id);
        const cfg = &self.weights.config;
        cpu_mod.rmsNormF64(self.hidden, self.weights.final_norm, self.normed, cfg.rms_norm_eps);
        cpu_mod.matvecF64(self.normed, self.weights.lmHeadWeights(), self.logits, cfg.vocab_size, cfg.hidden_size);
        return self.logits;
    }

    fn stepHiddenOnly(self: *Qwen38HybridPhotonCpu, token_id: u32) Qwen38Error!void {
        const cfg = &self.weights.config;
        if (token_id >= cfg.vocab_size) return error.InvalidTokenId;
        const d = cfg.hidden_size;

        // Refresh coarse prefix at every new chunk boundary (pos > 0 and pos % B == 0)
        if (self.pos > 0 and (self.pos % self.hcfg.coarse_chunk_size) == 0) {
            self.refreshCoarsePrefix(self.pos / self.hcfg.coarse_chunk_size);
        }

        const emb_off = @as(usize, token_id) * d;
        const emb = self.weights.embed_tokens[emb_off .. emb_off + d];
        @memcpy(self.hidden, emb);
        for (0..d) |i| self.chunk_accum[i] += emb[i];
        self.chunk_fill += 1;

        for (0..cfg.num_hidden_layers) |li| {
            switch (self.weights.layers[li]) {
                .linear_attention => |*lw| self.runGdnLayer(lw, li),
                .full_attention => |*lw| self.runSwaFullAttnLayer(lw, li),
            }
        }
        self.pos += 1;
    }

    fn runGdnLayer(self: *Qwen38HybridPhotonCpu, w: *const config_mod.GdnLayerWeights, li: usize) void {
        const cfg = &self.weights.config;
        const d = cfg.hidden_size;
        const ff = cfg.intermediate_size;
        const conv_dim = cfg.convDim();
        const key_dim = cfg.keyDim();
        const val_dim = cfg.valueDim();
        const hk_count = cfg.linear_num_key_heads;
        const hv_count = cfg.linear_num_value_heads;
        const d_k = cfg.linear_key_head_dim;
        const d_v = cfg.linear_value_head_dim;
        const ck = cfg.linear_conv_kernel_dim;
        const gva_ratio = hv_count / hk_count;
        const st = &self.layer_states[li].linear_attention;

        cpu_mod.rmsNormF64(self.hidden, w.input_layernorm, self.normed, cfg.rms_norm_eps);
        cpu_mod.matvecF64(self.normed, w.in_proj_qkv, self.qkv_buf, conv_dim, d);
        cpu_mod.matvecF64(self.normed, w.in_proj_z, self.z_buf, val_dim, d);
        cpu_mod.matvecF64(self.normed, w.in_proj_a, self.a_buf, hv_count, d);
        cpu_mod.matvecF64(self.normed, w.in_proj_b, self.b_buf, hv_count, d);

        const hist_len = ck - 1;
        for (0..conv_dim) |c| {
            const base = c * ck;
            var acc: f64 = 0.0;
            for (0..hist_len) |j| acc += @as(f64, w.conv1d[base + j]) * @as(f64, st.conv_state[base + j]);
            const x_cur = self.qkv_buf[c];
            acc += @as(f64, w.conv1d[base + hist_len]) * @as(f64, x_cur);
            self.qkv_conv_buf[c] = @floatCast(cpu_mod.siluF64(acc));
            if (hist_len > 0) {
                for (0..hist_len - 1) |j| st.conv_state[base + j] = st.conv_state[base + j + 1];
                st.conv_state[base + hist_len - 1] = x_cur;
            }
        }

        const q_scale: f64 = 1.0 / @sqrt(@as(f64, @floatFromInt(d_k)));
        var q_normed: [256]f64 = undefined;
        var k_normed: [256]f64 = undefined;
        var o_head: [256]f64 = undefined;

        for (0..hv_count) |hv| {
            const hk = hv / gva_ratio;
            const q_raw = self.qkv_conv_buf[hk * d_k ..][0..d_k];
            const k_raw = self.qkv_conv_buf[key_dim + hk * d_k ..][0..d_k];
            const v_raw = self.qkv_conv_buf[2 * key_dim + hv * d_v ..][0..d_v];
            const z_raw = self.z_buf[hv * d_v ..][0..d_v];
            const S_h = st.ssm_state[hv * d_k * d_v ..][0 .. d_k * d_v];

            var q_sq: f64 = 0.0;
            var k_sq: f64 = 0.0;
            for (0..d_k) |i| {
                const qv: f64 = q_raw[i];
                const kv: f64 = k_raw[i];
                q_sq += qv * qv;
                k_sq += kv * kv;
            }
            const inv_q = q_scale / @sqrt(q_sq + 1e-6);
            const inv_k = 1.0 / @sqrt(k_sq + 1e-6);
            for (0..d_k) |i| {
                q_normed[i] = @as(f64, q_raw[i]) * inv_q;
                k_normed[i] = @as(f64, k_raw[i]) * inv_k;
            }

            const beta: f64 = 1.0 / (1.0 + @exp(-@as(f64, self.b_buf[hv])));
            const x_a: f64 = @as(f64, self.a_buf[hv]) + @as(f64, w.dt_bias[hv]);
            const sp: f64 = if (x_a > 20.0) x_a else std.math.log1p(@exp(x_a));
            const decay: f64 = @exp(-@exp(@as(f64, w.a_log[hv])) * sp);

            var o_sq: f64 = 0.0;
            for (0..d_v) |j| {
                var kv_mem: f64 = 0.0;
                for (0..d_k) |i| kv_mem += (@as(f64, S_h[i * d_v + j]) * decay) * k_normed[i];
                const delta_j = (@as(f64, v_raw[j]) - kv_mem) * beta;
                var o_j: f64 = 0.0;
                for (0..d_k) |i| {
                    const s_new = @as(f64, S_h[i * d_v + j]) * decay + k_normed[i] * delta_j;
                    S_h[i * d_v + j] = @floatCast(s_new);
                    o_j += s_new * q_normed[i];
                }
                o_head[j] = o_j;
                o_sq += o_j * o_j;
            }

            const inv_rms = 1.0 / @sqrt(o_sq / @as(f64, @floatFromInt(d_v)) + @as(f64, cfg.rms_norm_eps));
            const out_h = self.gdn_out[hv * d_v ..][0..d_v];
            for (0..d_v) |j| {
                out_h[j] = @floatCast((o_head[j] * inv_rms * @as(f64, w.norm_weight[j])) * cpu_mod.siluF64(@as(f64, z_raw[j])));
            }
        }

        cpu_mod.matvecF64(self.gdn_out, w.out_proj, self.sub_out, d, val_dim);
        for (0..d) |i| self.hidden[i] += self.sub_out[i];
        self.runMlp(w.post_attention_layernorm, w.mlp_gate, w.mlp_up, w.mlp_down, d, ff);
    }

    fn runSwaFullAttnLayer(self: *Qwen38HybridPhotonCpu, w: *const config_mod.FullAttnLayerWeights, li: usize) void {
        const cfg = &self.weights.config;
        const d = cfg.hidden_size;
        const ff = cfg.intermediate_size;
        const n_heads = cfg.num_attention_heads;
        const n_kv = cfg.num_key_value_heads;
        const hd = cfg.head_dim;
        const rdim = cfg.rotaryDim();
        const q_dim = cfg.qDim();
        const kv_dim = cfg.kvDim();
        const st = &self.layer_states[li].full_attention;
        const r1 = self.hcfg.prefix_len;

        cpu_mod.rmsNormF64(self.hidden, w.input_layernorm, self.normed, cfg.rms_norm_eps);
        if (cfg.attn_output_gate) {
            cpu_mod.matvecF64(self.normed, w.q_proj, self.q_gate_buf, cfg.qProjOutDim(), d);
            for (0..n_heads) |h| {
                const src = self.q_gate_buf[h * 2 * hd ..];
                @memcpy(self.q_buf[h * hd ..][0..hd], src[0..hd]);
                @memcpy(self.gate_buf[h * hd ..][0..hd], src[hd .. 2 * hd]);
            }
        } else {
            cpu_mod.matvecF64(self.normed, w.q_proj, self.q_buf, q_dim, d);
        }
        cpu_mod.matvecF64(self.normed, w.k_proj, self.k_buf, kv_dim, d);
        cpu_mod.matvecF64(self.normed, w.v_proj, self.v_buf, kv_dim, d);

        for (0..n_heads) |h| cpu_mod.rmsNormF64(self.q_buf[h * hd ..][0..hd], w.q_norm, self.q_buf[h * hd ..][0..hd], cfg.rms_norm_eps);
        for (0..n_kv) |h| cpu_mod.rmsNormF64(self.k_buf[h * hd ..][0..hd], w.k_norm, self.k_buf[h * hd ..][0..hd], cfg.rms_norm_eps);

        // Split-region RoPE offset: pos + prefix_len (exact match to `causal_sdpa_swa_f32`!)
        const rope_pos = self.pos + r1;
        cpu_mod.applyPartialRopeInPlace(self.q_buf, n_heads, hd, rdim, rope_pos, cfg.rope_theta);
        cpu_mod.applyPartialRopeInPlace(self.k_buf, n_kv, hd, rdim, rope_pos, cfg.rope_theta);

        // Append K, V into O(1) SWA ring slot `pos % ring_cap`
        const slot = self.pos % st.ring_cap;
        @memcpy(st.k_ring[slot * kv_dim ..][0..kv_dim], self.k_buf);
        @memcpy(st.v_ring[slot * kv_dim ..][0..kv_dim], self.v_buf);

        // Split-Region SWA SDPA over [k_pref (R_1), k_ring (window [lo..pos])]
        const win_lo: usize = if (self.pos > self.hcfg.swa_window) self.pos - self.hcfg.swa_window else 0;
        const gqa = n_heads / n_kv;
        const scale: f64 = 1.0 / @sqrt(@as(f64, @floatFromInt(hd)));

        for (0..n_heads) |h| {
            const kvh = h / gqa;
            const q_h = self.q_buf[h * hd ..][0..hd];
            const out_h = self.attn_out[h * hd ..][0..hd];

            var max_score: f64 = -std.math.inf(f64);
            var sum_exp: f64 = 0.0;
            var acc: [256]f64 = undefined;
            @memset(acc[0..hd], 0.0);

            // Region 1: R_1 coarse prefix tokens
            for (0..r1) |r| {
                const k_r = st.k_pref[(r * n_kv + kvh) * hd ..][0..hd];
                const v_r = st.v_pref[(r * n_kv + kvh) * hd ..][0..hd];
                var dot: f64 = 0.0;
                for (0..hd) |i| dot += @as(f64, q_h[i]) * @as(f64, k_r[i]);
                const score = dot * scale;
                if (score > max_score) {
                    const corr = if (std.math.isFinite(max_score)) @exp(max_score - score) else 0.0;
                    sum_exp = sum_exp * corr + 1.0;
                    for (0..hd) |i| acc[i] = acc[i] * corr + @as(f64, v_r[i]);
                    max_score = score;
                } else {
                    const wt = @exp(score - max_score);
                    sum_exp += wt;
                    for (0..hd) |i| acc[i] += wt * @as(f64, v_r[i]);
                }
            }

            // Region 2: Sliding window [win_lo .. self.pos] inside ring buffer
            for (win_lo..self.pos + 1) |tp| {
                const r_slot = tp % st.ring_cap;
                const k_t = st.k_ring[(r_slot * n_kv + kvh) * hd ..][0..hd];
                const v_t = st.v_ring[(r_slot * n_kv + kvh) * hd ..][0..hd];
                var dot: f64 = 0.0;
                for (0..hd) |i| dot += @as(f64, q_h[i]) * @as(f64, k_t[i]);
                const score = dot * scale;
                if (score > max_score) {
                    const corr = if (std.math.isFinite(max_score)) @exp(max_score - score) else 0.0;
                    sum_exp = sum_exp * corr + 1.0;
                    for (0..hd) |i| acc[i] = acc[i] * corr + @as(f64, v_t[i]);
                    max_score = score;
                } else {
                    const wt = @exp(score - max_score);
                    sum_exp += wt;
                    for (0..hd) |i| acc[i] += wt * @as(f64, v_t[i]);
                }
            }

            const inv_sum = 1.0 / sum_exp;
            for (0..hd) |i| out_h[i] = @floatCast(acc[i] * inv_sum);
        }

        if (cfg.attn_output_gate) {
            for (0..q_dim) |i| {
                const sig: f64 = 1.0 / (1.0 + @exp(-@as(f64, self.gate_buf[i])));
                self.attn_out[i] = @floatCast(@as(f64, self.attn_out[i]) * sig);
            }
        }

        cpu_mod.matvecF64(self.attn_out, w.o_proj, self.sub_out, d, q_dim);
        for (0..d) |i| self.hidden[i] += self.sub_out[i];
        self.runMlp(w.post_attention_layernorm, w.mlp_gate, w.mlp_up, w.mlp_down, d, ff);
    }

    fn runMlp(self: *Qwen38HybridPhotonCpu, post_norm: []const f32, wg: []const f32, wu: []const f32, wd: []const f32, d: usize, ff: usize) void {
        cpu_mod.rmsNormF64(self.hidden, post_norm, self.normed, self.weights.config.rms_norm_eps);
        cpu_mod.matvecF64(self.normed, wg, self.ffn_gate, ff, d);
        cpu_mod.matvecF64(self.normed, wu, self.ffn_up, ff, d);
        for (0..ff) |i| self.ffn_gate[i] = @floatCast(cpu_mod.siluF64(@as(f64, self.ffn_gate[i])) * @as(f64, self.ffn_up[i]));
        cpu_mod.matvecF64(self.ffn_gate, wd, self.sub_out, d, ff);
        for (0..d) |i| self.hidden[i] += self.sub_out[i];
    }
};

// ============================================================================
// Metal 4 Asymmetric Hybrid PHOTON Runtime Session (O(1) SWA + enc[2] + RecGen Release)
// ============================================================================

const MetalSwaFullState = struct {
    k_pref: Buffer, // [R_1, H_kv, head_dim] FP32
    v_pref: Buffer, // [R_1, H_kv, head_dim] FP32
    k_ring: Buffer, // [W+1, H_kv, head_dim] FP32
    v_ring: Buffer, // [W+1, H_kv, head_dim] FP32
    ring_cap: usize,

    fn init(device: *Device, cfg: *const Qwen38Config, hcfg: Qwen38HybridPhotonConfig) MetalError!MetalSwaFullState {
        const kv_dim = cfg.kvDim();
        const r_cap = hcfg.swaRingCap();
        var k_pref = try device.allocPrivate(hcfg.prefix_len * kv_dim * @sizeOf(f32));
        errdefer k_pref.deinit();
        var v_pref = try device.allocPrivate(hcfg.prefix_len * kv_dim * @sizeOf(f32));
        errdefer v_pref.deinit();
        var k_ring = try device.allocPrivate(r_cap * kv_dim * @sizeOf(f32));
        errdefer k_ring.deinit();
        const v_ring = try device.allocPrivate(r_cap * kv_dim * @sizeOf(f32));
        return .{ .k_pref = k_pref, .v_pref = v_pref, .k_ring = k_ring, .v_ring = v_ring, .ring_cap = r_cap };
    }

    fn deinit(self: *MetalSwaFullState) void {
        self.v_ring.deinit();
        self.k_ring.deinit();
        self.v_pref.deinit();
        self.k_pref.deinit();
    }

    fn byteLen(self: *const MetalSwaFullState) usize {
        return @intCast(self.k_pref.logical_bytes + self.v_pref.logical_bytes + self.k_ring.logical_bytes + self.v_ring.logical_bytes);
    }
};

const MetalHybridLayerState = union(config_mod.LayerType) {
    linear_attention: MetalGdnLayerState,
    full_attention: MetalSwaFullState,

    fn deinit(self: *MetalHybridLayerState) void {
        switch (self.*) {
            .linear_attention => |*g| g.deinit(),
            .full_attention => |*f| f.deinit(),
        }
    }
};

/// Physical `RecGen` lower-encoder staging buffer group (released post-prefill).
const LowerEncoderStaging = struct {
    chunk_input_buf: Buffer, // [max_coarse_chunks, B, D] FP32
    idx_k_history: Buffer, // [max_coarse_chunks, idx_heads * idx_dim] FP32
    idx_q_buf: Buffer, // [1, idx_heads * idx_dim] FP32
    idx_scores: Buffer, // [max_coarse_chunks] FP32 (shared)

    fn init(device: *Device, d: usize, hcfg: Qwen38HybridPhotonConfig, max_chunks: usize) MetalError!LowerEncoderStaging {
        const chunks = @max(@as(usize, 1), max_chunks);
        const idx_dim = hcfg.indexer_heads * hcfg.indexer_dim;
        var chunk_input_buf = try device.allocPrivate(chunks * hcfg.coarse_chunk_size * d * @sizeOf(f32));
        errdefer chunk_input_buf.deinit();
        var idx_k_history = try device.allocPrivate(chunks * idx_dim * @sizeOf(f32));
        errdefer idx_k_history.deinit();
        var idx_q_buf = try device.allocPrivate(idx_dim * @sizeOf(f32));
        errdefer idx_q_buf.deinit();
        const idx_scores = try device.allocShared(chunks * @sizeOf(f32));
        return .{
            .chunk_input_buf = chunk_input_buf,
            .idx_k_history = idx_k_history,
            .idx_q_buf = idx_q_buf,
            .idx_scores = idx_scores,
        };
    }

    fn deinit(self: *LowerEncoderStaging) void {
        self.idx_scores.deinit();
        self.idx_q_buf.deinit();
        self.idx_k_history.deinit();
        self.chunk_input_buf.deinit();
    }

    fn byteLen(self: *const LowerEncoderStaging) usize {
        return @intCast(self.chunk_input_buf.logical_bytes + self.idx_k_history.logical_bytes + self.idx_q_buf.logical_bytes + self.idx_scores.logical_bytes);
    }
};

pub const HybridReleaseReport = struct {
    before_gpu_bytes: u64,
    after_gpu_bytes: u64,
    released_bytes: u64,
};

pub const HybridSessionMemoryReport = struct {
    gdn_state_bytes: usize,
    swa_prefix_kv_bytes: usize,
    coarse_enc_kv_bytes: usize,
    lower_encoder_staging_bytes: usize,
    total_steady_state_bytes: usize,
};

/// Executable Metal 4 Asymmetric Hybrid PHOTON session for Qwen3.5 / Qwen3.8:
/// - All `N_lin` Gated DeltaNet layers remain intact & O(1) inside `dec[1]`.
/// - All `N_full` full-attention layers run Split-Region SWA (`causal_sdpa_swa_f32`) with
///   O(1) ring buffer (`W+1`) + `R_1` coarse prefix from compact `enc[2]` (`B=16`, INT8 KV).
/// - Supports physical `RecGen` lower-encoder staging release (`releaseLowerEncoder()`).
pub const Qwen38HybridPhotonSession = struct {
    allocator: std.mem.Allocator,
    device: *Device,
    photon_kernels: *const PhotonKernelLib,
    qwen38_kernels: *const Qwen38KernelLib,
    int8_kernels: ?*const Int8KernelLib,
    weights: *const Qwen38MetalWeights,
    coarse_weights: *const HybridCoarseMetalWeights,
    hcfg: Qwen38HybridPhotonConfig,
    max_seq: usize,
    pos: usize = 0,

    layer_states: []MetalHybridLayerState,
    /// Compact `enc[2]` coarse INT8 KV cache (`[N_enc, max_chunks, H_kv, head_dim]`)
    coarse_k_cache: Buffer,
    coarse_v_cache: Buffer,
    coarse_k_scales: Buffer,
    coarse_v_scales: Buffer,
    /// Optional physical lower-encoder staging group (released post-prefill by `releaseLowerEncoder`)
    lower_staging: ?LowerEncoderStaging,

    // Running chunk mean accumulator (CPU-side tiny [D] slice matching exact GPU embedding rows)
    host_embed_ref: []const f32,
    chunk_accum: []f32,
    chunk_fill: usize = 0,
    active_chunk_idx: usize = 0,

    // Single-token GPU scratch
    tok_buf: Buffer,
    hidden_a: Buffer,
    hidden_b: Buffer,
    normed: Buffer,
    sub_out: Buffer,
    qkv_buf: Buffer,
    qkv_conv_buf: Buffer,
    z_buf: Buffer,
    a_buf: Buffer,
    b_buf: Buffer,
    gdn_out: Buffer,
    q_gate_buf: Buffer,
    q_buf: Buffer,
    gate_buf: Buffer,
    k_buf: Buffer,
    v_buf: Buffer,
    attn_out: Buffer,
    ffn_gate: Buffer,
    ffn_up: Buffer,
    chunk_mean_buf: Buffer, // [D] shared
    prefix_latents_buf: Buffer, // [R_1, D] private
    logits_buf: Buffer, // [vocab_size] shared
    argmax_vals: Buffer,
    argmax_idxs: Buffer,
    argmax_out: Buffer,

    pub fn init(
        allocator: std.mem.Allocator,
        device: *Device,
        photon_kernels: *const PhotonKernelLib,
        qwen38_kernels: *const Qwen38KernelLib,
        int8_kernels: ?*const Int8KernelLib,
        weights: *const Qwen38MetalWeights,
        coarse_weights: *const HybridCoarseMetalWeights,
        host_embed_ref: []const f32,
        hcfg: Qwen38HybridPhotonConfig,
        max_seq: usize,
    ) MetalRuntimeError!Qwen38HybridPhotonSession {
        const cfg = &weights.config;
        const d = cfg.hidden_size;
        const ff = cfg.intermediate_size;
        const max_chunks = @max(@as(usize, 1), (max_seq + hcfg.coarse_chunk_size - 1) / hcfg.coarse_chunk_size);

        const layer_states = try allocator.alloc(MetalHybridLayerState, cfg.num_hidden_layers);
        var built: usize = 0;
        errdefer {
            for (layer_states[0..built]) |*s| s.deinit();
            allocator.free(layer_states);
        }
        for (0..cfg.num_hidden_layers) |li| {
            layer_states[li] = switch (cfg.layer_types[li]) {
                .linear_attention => .{ .linear_attention = try MetalGdnLayerState.init(device, cfg) },
                .full_attention => .{ .full_attention = try MetalSwaFullState.init(device, cfg, hcfg) },
            };
            built += 1;
        }

        // Compact coarse enc[2] INT8 KV allocation (N_enc * max_chunks * H_kv * head_dim)
        const coarse_kv_elems = @max(@as(usize, 1), hcfg.coarse_enc_layers) * max_chunks * cfg.kvDim();
        const coarse_scale_elems = @max(@as(usize, 1), hcfg.coarse_enc_layers) * max_chunks * cfg.num_key_value_heads;
        var coarse_k_cache = try device.allocPrivate(coarse_kv_elems * @sizeOf(i8));
        errdefer coarse_k_cache.deinit();
        var coarse_v_cache = try device.allocPrivate(coarse_kv_elems * @sizeOf(i8));
        errdefer coarse_v_cache.deinit();
        var coarse_k_scales = try device.allocPrivate(coarse_scale_elems * @sizeOf(f32));
        errdefer coarse_k_scales.deinit();
        var coarse_v_scales = try device.allocPrivate(coarse_scale_elems * @sizeOf(f32));
        errdefer coarse_v_scales.deinit();

        var lower_staging = try LowerEncoderStaging.init(device, d, hcfg, @min(max_chunks, @as(usize, 64)));
        errdefer lower_staging.deinit();

        const chunk_accum = try allocator.alloc(f32, d);
        errdefer allocator.free(chunk_accum);
        @memset(chunk_accum, 0.0);

        var tok_buf = try device.allocShared(@sizeOf(u32));
        errdefer tok_buf.deinit();
        var hidden_a = try device.allocPrivate(d * @sizeOf(f32));
        errdefer hidden_a.deinit();
        var hidden_b = try device.allocPrivate(d * @sizeOf(f32));
        errdefer hidden_b.deinit();
        var normed = try device.allocPrivate(hcfg.prefix_len * d * @sizeOf(f32));
        errdefer normed.deinit();
        var sub_out = try device.allocPrivate(d * @sizeOf(f32));
        errdefer sub_out.deinit();
        var qkv_buf = try device.allocPrivate(cfg.convDim() * @sizeOf(f32));
        errdefer qkv_buf.deinit();
        var qkv_conv_buf = try device.allocPrivate(cfg.convDim() * @sizeOf(f32));
        errdefer qkv_conv_buf.deinit();
        var z_buf = try device.allocPrivate(cfg.valueDim() * @sizeOf(f32));
        errdefer z_buf.deinit();
        var a_buf = try device.allocPrivate(cfg.linear_num_value_heads * @sizeOf(f32));
        errdefer a_buf.deinit();
        var b_buf = try device.allocPrivate(cfg.linear_num_value_heads * @sizeOf(f32));
        errdefer b_buf.deinit();
        var gdn_out = try device.allocPrivate(cfg.valueDim() * @sizeOf(f32));
        errdefer gdn_out.deinit();
        var q_gate_buf = try device.allocPrivate(cfg.qProjOutDim() * @sizeOf(f32));
        errdefer q_gate_buf.deinit();
        var q_buf = try device.allocPrivate(cfg.qDim() * @sizeOf(f32));
        errdefer q_buf.deinit();
        var gate_buf = try device.allocPrivate(cfg.qDim() * @sizeOf(f32));
        errdefer gate_buf.deinit();
        var k_buf = try device.allocPrivate(hcfg.prefix_len * cfg.kvDim() * @sizeOf(f32));
        errdefer k_buf.deinit();
        var v_buf = try device.allocPrivate(hcfg.prefix_len * cfg.kvDim() * @sizeOf(f32));
        errdefer v_buf.deinit();
        var attn_out = try device.allocPrivate(cfg.qDim() * @sizeOf(f32));
        errdefer attn_out.deinit();
        var ffn_gate = try device.allocPrivate(ff * @sizeOf(f32));
        errdefer ffn_gate.deinit();
        var ffn_up = try device.allocPrivate(ff * @sizeOf(f32));
        errdefer ffn_up.deinit();
        var chunk_mean_buf = try device.allocShared(d * @sizeOf(f32));
        errdefer chunk_mean_buf.deinit();
        var prefix_latents_buf = try device.allocPrivate(hcfg.prefix_len * d * @sizeOf(f32));
        errdefer prefix_latents_buf.deinit();
        var logits_buf = try device.allocShared(cfg.vocab_size * @sizeOf(f32));
        errdefer logits_buf.deinit();
        var argmax_vals = try device.allocPrivate(metal.photon_kernels.ARGMAX_MAX_BLOCKS * @sizeOf(f32));
        errdefer argmax_vals.deinit();
        var argmax_idxs = try device.allocPrivate(metal.photon_kernels.ARGMAX_MAX_BLOCKS * @sizeOf(u32));
        errdefer argmax_idxs.deinit();
        var argmax_out = try device.allocShared(@sizeOf(u32));
        errdefer argmax_out.deinit();

        var sess = Qwen38HybridPhotonSession{
            .allocator = allocator,
            .device = device,
            .photon_kernels = photon_kernels,
            .qwen38_kernels = qwen38_kernels,
            .int8_kernels = int8_kernels,
            .weights = weights,
            .coarse_weights = coarse_weights,
            .hcfg = hcfg,
            .max_seq = max_seq,
            .layer_states = layer_states,
            .coarse_k_cache = coarse_k_cache,
            .coarse_v_cache = coarse_v_cache,
            .coarse_k_scales = coarse_k_scales,
            .coarse_v_scales = coarse_v_scales,
            .lower_staging = lower_staging,
            .host_embed_ref = host_embed_ref,
            .chunk_accum = chunk_accum,
            .tok_buf = tok_buf,
            .hidden_a = hidden_a,
            .hidden_b = hidden_b,
            .normed = normed,
            .sub_out = sub_out,
            .qkv_buf = qkv_buf,
            .qkv_conv_buf = qkv_conv_buf,
            .z_buf = z_buf,
            .a_buf = a_buf,
            .b_buf = b_buf,
            .gdn_out = gdn_out,
            .q_gate_buf = q_gate_buf,
            .q_buf = q_buf,
            .gate_buf = gate_buf,
            .k_buf = k_buf,
            .v_buf = v_buf,
            .attn_out = attn_out,
            .ffn_gate = ffn_gate,
            .ffn_up = ffn_up,
            .chunk_mean_buf = chunk_mean_buf,
            .prefix_latents_buf = prefix_latents_buf,
            .logits_buf = logits_buf,
            .argmax_vals = argmax_vals,
            .argmax_idxs = argmax_idxs,
            .argmax_out = argmax_out,
        };
        try sess.refreshCoarsePrefixGpu(0);
        return sess;
    }

    pub fn deinit(self: *Qwen38HybridPhotonSession) void {
        self.argmax_out.deinit();
        self.argmax_idxs.deinit();
        self.argmax_vals.deinit();
        self.logits_buf.deinit();
        self.prefix_latents_buf.deinit();
        self.chunk_mean_buf.deinit();
        self.ffn_up.deinit();
        self.ffn_gate.deinit();
        self.attn_out.deinit();
        self.v_buf.deinit();
        self.k_buf.deinit();
        self.gate_buf.deinit();
        self.q_buf.deinit();
        self.q_gate_buf.deinit();
        self.gdn_out.deinit();
        self.b_buf.deinit();
        self.a_buf.deinit();
        self.z_buf.deinit();
        self.qkv_conv_buf.deinit();
        self.qkv_buf.deinit();
        self.sub_out.deinit();
        self.normed.deinit();
        self.hidden_b.deinit();
        self.hidden_a.deinit();
        self.tok_buf.deinit();
        self.allocator.free(self.chunk_accum);
        if (self.lower_staging) |*ls| ls.deinit();
        self.coarse_v_scales.deinit();
        self.coarse_k_scales.deinit();
        self.coarse_v_cache.deinit();
        self.coarse_k_cache.deinit();
        for (self.layer_states) |*s| s.deinit();
        self.allocator.free(self.layer_states);
    }

    /// Physically releases lower-encoder prefill staging buffers after prefill (`RecGen`),
    /// returning exact device memory accounting before and after release.
    pub fn releaseLowerEncoder(self: *Qwen38HybridPhotonSession) HybridReleaseReport {
        const before = self.device.accounting.totalAllocatedBytes();
        if (self.lower_staging) |*ls| {
            ls.deinit();
            self.lower_staging = null;
        }
        const after = self.device.accounting.totalAllocatedBytes();
        return .{
            .before_gpu_bytes = before,
            .after_gpu_bytes = after,
            .released_bytes = if (before > after) before - after else 0,
        };
    }

    pub fn memoryReport(self: *const Qwen38HybridPhotonSession) HybridSessionMemoryReport {
        var gdn_bytes: usize = 0;
        var swa_bytes: usize = 0;
        for (self.layer_states) |*s| {
            switch (s.*) {
                .linear_attention => |*g| gdn_bytes += g.byteLen(),
                .full_attention => |*f| swa_bytes += f.byteLen(),
            }
        }
        const coarse_kv_bytes: usize = @intCast(self.coarse_k_cache.logical_bytes + self.coarse_v_cache.logical_bytes +
            self.coarse_k_scales.logical_bytes + self.coarse_v_scales.logical_bytes);
        const staging_bytes = if (self.lower_staging) |*ls| ls.byteLen() else 0;
        return .{
            .gdn_state_bytes = gdn_bytes,
            .swa_prefix_kv_bytes = swa_bytes,
            .coarse_enc_kv_bytes = coarse_kv_bytes,
            .lower_encoder_staging_bytes = staging_bytes,
            .total_steady_state_bytes = gdn_bytes + swa_bytes + coarse_kv_bytes,
        };
    }

    fn refreshCoarsePrefixGpu(self: *Qwen38HybridPhotonSession, chunk_idx: usize) MetalRuntimeError!void {
        const cfg = &self.weights.config;
        const d = cfg.hidden_size;
        const r1 = self.hcfg.prefix_len;
        const n_kv = cfg.num_key_value_heads;
        const hd = cfg.head_dim;
        const rdim = cfg.rotaryDim();
        const kv_dim = cfg.kvDim();

        const denom: f32 = if (self.chunk_fill > 0) @floatFromInt(self.chunk_fill) else 1.0;
        const dst = try self.chunk_mean_buf.asSliceMut(f32);
        for (0..d) |i| dst[i] = self.chunk_accum[i] / denom;

        var cmd = try self.device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoder();
        errdefer enc.end();

        // Compact enc[2] step on mean-pooled chunk summary: z = mean + W_enc(RMSNorm(mean))
        try self.photon_kernels.encodeRmsNorm(&enc, BufferSlice.whole(&self.chunk_mean_buf), BufferSlice.whole(&self.coarse_weights.enc_norm), BufferSlice.whole(&self.normed), 1, d, cfg.rms_norm_eps);
        enc.memoryBarrier();
        try self.photon_kernels.encodeLinear(&enc, BufferSlice.whole(&self.normed), BufferSlice.whole(&self.coarse_weights.enc_proj), null, BufferSlice.whole(&self.sub_out), 1, d, d);
        enc.memoryBarrier();
        try self.photon_kernels.encodeResidualAdd(&enc, BufferSlice.whole(&self.chunk_mean_buf), BufferSlice.whole(&self.sub_out), BufferSlice.whole(&self.hidden_b), d);
        enc.memoryBarrier();

        // Context Converter U: [1, D] -> [R_1, D]
        try self.photon_kernels.encodeConverterProj(
            &enc,
            BufferSlice.whole(&self.hidden_b),
            BufferSlice.whole(&self.coarse_weights.converter_w),
            BufferSlice.whole(&self.coarse_weights.converter_b),
            BufferSlice.whole(&self.prefix_latents_buf),
            1,
            d,
            r1,
            d,
        );
        enc.memoryBarrier();

        // Project ephemeral R_1 prefix K/V for every full-attention layer with chunk-aligned partial RoPE!
        for (0..cfg.num_hidden_layers) |li| {
            if (self.weights.layers[li] == .full_attention) {
                const lw = &self.weights.layers[li].full_attention;
                const st = &self.layer_states[li].full_attention;
                try self.photon_kernels.encodeRmsNorm(&enc, BufferSlice.whole(&self.prefix_latents_buf), BufferSlice.whole(&lw.input_layernorm), BufferSlice.whole(&self.normed), r1, d, cfg.rms_norm_eps);
                enc.memoryBarrier();
                try metal_mod.encodeLinearDispatch(self.photon_kernels, self.int8_kernels, &enc, BufferSlice.whole(&self.normed), null, &lw.k_proj, BufferSlice.whole(&st.k_pref), r1, kv_dim, d);
                try metal_mod.encodeLinearDispatch(self.photon_kernels, self.int8_kernels, &enc, BufferSlice.whole(&self.normed), null, &lw.v_proj, BufferSlice.whole(&st.v_pref), r1, kv_dim, d);
                enc.memoryBarrier();
                try self.photon_kernels.encodeRmsNorm(&enc, BufferSlice.whole(&st.k_pref), BufferSlice.whole(&lw.k_norm), BufferSlice.whole(&st.k_pref), r1 * n_kv, hd, cfg.rms_norm_eps);
                enc.memoryBarrier();
                try self.qwen38_kernels.encodePartialRopeChunkedPrefixInPlace(
                    &enc,
                    BufferSlice.whole(&st.k_pref),
                    1,
                    r1,
                    self.hcfg.coarse_chunk_size,
                    n_kv,
                    hd,
                    rdim,
                    chunk_idx,
                    cfg.rope_theta,
                );
                enc.memoryBarrier();
            }
        }

        enc.end();
        _ = try cmd.commitAndWait(null, "qwen38_hybrid_prefix");

        self.active_chunk_idx = chunk_idx;
        @memset(self.chunk_accum, 0.0);
        self.chunk_fill = 0;
    }

    pub fn prefill(self: *Qwen38HybridPhotonSession, tokens: []const u32) MetalRuntimeError![]const f32 {
        if (tokens.len == 0) return error.EmptyPrompt;
        for (tokens[0 .. tokens.len - 1]) |tok| {
            try self.runStep(tok, false, false);
        }
        try self.runStep(tokens[tokens.len - 1], true, false);
        return self.logits_buf.asSliceConst(f32);
    }

    pub fn decodeStep(self: *Qwen38HybridPhotonSession, token_id: u32) MetalRuntimeError![]const f32 {
        try self.runStep(token_id, true, false);
        return self.logits_buf.asSliceConst(f32);
    }

    pub fn decodeGreedy(self: *Qwen38HybridPhotonSession, token_id: u32) MetalRuntimeError!u32 {
        try self.runStep(token_id, true, true);
        return (try self.argmax_out.asSliceConst(u32))[0];
    }

    fn runStep(self: *Qwen38HybridPhotonSession, token_id: u32, compute_logits: bool, run_argmax: bool) MetalRuntimeError!void {
        const cfg = &self.weights.config;
        if (token_id >= cfg.vocab_size) return error.InvalidTokenId;
        const d = cfg.hidden_size;

        if (self.pos > 0 and (self.pos % self.hcfg.coarse_chunk_size) == 0) {
            try self.refreshCoarsePrefixGpu(self.pos / self.hcfg.coarse_chunk_size);
        }

        const emb_off = @as(usize, token_id) * d;
        const emb = self.host_embed_ref[emb_off .. emb_off + d];
        for (0..d) |i| self.chunk_accum[i] += emb[i];
        self.chunk_fill += 1;

        (try self.tok_buf.asSliceMut(u32))[0] = token_id;

        const ff = cfg.intermediate_size;
        const conv_dim = cfg.convDim();
        const val_dim = cfg.valueDim();
        const hv = cfg.linear_num_value_heads;
        const hk = cfg.linear_num_key_heads;
        const d_k = cfg.linear_key_head_dim;
        const d_v = cfg.linear_value_head_dim;
        const ck = cfg.linear_conv_kernel_dim;
        const n_heads = cfg.num_attention_heads;
        const n_kv = cfg.num_key_value_heads;
        const hd = cfg.head_dim;
        const rdim = cfg.rotaryDim();
        const q_dim = cfg.qDim();
        const q_proj_out = cfg.qProjOutDim();
        const kv_dim = cfg.kvDim();
        const r1 = self.hcfg.prefix_len;

        var cmd = try self.device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoder();
        errdefer enc.end();

        try self.photon_kernels.encodeEmbedLookup(
            &enc,
            BufferSlice.whole(&self.tok_buf),
            BufferSlice.whole(&self.weights.embed_tokens),
            BufferSlice.whole(&self.hidden_a),
            1,
            cfg.vocab_size,
            d,
        );
        enc.memoryBarrier();

        const cur_in = BufferSlice.whole(&self.hidden_a);
        const cur_out = BufferSlice.whole(&self.hidden_b);

        for (0..cfg.num_hidden_layers) |li| {
            switch (self.weights.layers[li]) {
                .linear_attention => |*w| {
                    const st = &self.layer_states[li].linear_attention;
                    try self.photon_kernels.encodeRmsNorm(&enc, cur_in, BufferSlice.whole(&w.input_layernorm), BufferSlice.whole(&self.normed), 1, d, cfg.rms_norm_eps);
                    enc.memoryBarrier();
                    try metal_mod.encodeLinearDispatch(self.photon_kernels, self.int8_kernels, &enc, BufferSlice.whole(&self.normed), null, &w.in_proj_qkv, BufferSlice.whole(&self.qkv_buf), 1, conv_dim, d);
                    try metal_mod.encodeLinearDispatch(self.photon_kernels, self.int8_kernels, &enc, BufferSlice.whole(&self.normed), null, &w.in_proj_z, BufferSlice.whole(&self.z_buf), 1, val_dim, d);
                    try metal_mod.encodeLinearDispatch(self.photon_kernels, self.int8_kernels, &enc, BufferSlice.whole(&self.normed), null, &w.in_proj_a, BufferSlice.whole(&self.a_buf), 1, hv, d);
                    try metal_mod.encodeLinearDispatch(self.photon_kernels, self.int8_kernels, &enc, BufferSlice.whole(&self.normed), null, &w.in_proj_b, BufferSlice.whole(&self.b_buf), 1, hv, d);
                    enc.memoryBarrier();

                    try self.qwen38_kernels.encodeGdnConv1dSilu(&enc, BufferSlice.whole(&self.qkv_buf), BufferSlice.whole(&w.conv1d), BufferSlice.whole(&st.conv_state), BufferSlice.whole(&self.qkv_conv_buf), 1, conv_dim, ck);
                    enc.memoryBarrier();

                    try self.qwen38_kernels.encodeGdnStepOrPrefill(&enc, BufferSlice.whole(&self.qkv_conv_buf), BufferSlice.whole(&self.z_buf), BufferSlice.whole(&self.a_buf), BufferSlice.whole(&self.b_buf), BufferSlice.whole(&w.a_log), BufferSlice.whole(&w.dt_bias), BufferSlice.whole(&w.norm_weight), BufferSlice.whole(&st.ssm_state), BufferSlice.whole(&self.gdn_out), 1, hk, hv, d_k, d_v, cfg.rms_norm_eps, false);
                    enc.memoryBarrier();

                    try metal_mod.encodeLinearAddResidualDispatch(self.photon_kernels, self.int8_kernels, &enc, BufferSlice.whole(&self.gdn_out), null, &w.out_proj, cur_in, BufferSlice.whole(&self.sub_out), cur_out, 1, d, val_dim);
                    enc.memoryBarrier();

                    try self.photon_kernels.encodeRmsNorm(&enc, cur_out, BufferSlice.whole(&w.post_attention_layernorm), BufferSlice.whole(&self.normed), 1, d, cfg.rms_norm_eps);
                    enc.memoryBarrier();
                    try metal_mod.encodeSwiGluMlp(self.photon_kernels, self.int8_kernels, &enc, BufferSlice.whole(&self.normed), null, &w.mlp_gate, &w.mlp_up, &w.mlp_down, cur_out, BufferSlice.whole(&self.ffn_gate), BufferSlice.whole(&self.ffn_up), null, BufferSlice.whole(&self.sub_out), cur_in, 1, d, ff);
                    enc.memoryBarrier();
                },
                .full_attention => |*w| {
                    const st = &self.layer_states[li].full_attention;
                    try self.photon_kernels.encodeRmsNorm(&enc, cur_in, BufferSlice.whole(&w.input_layernorm), BufferSlice.whole(&self.normed), 1, d, cfg.rms_norm_eps);
                    enc.memoryBarrier();

                    if (cfg.attn_output_gate) {
                        try metal_mod.encodeLinearDispatch(self.photon_kernels, self.int8_kernels, &enc, BufferSlice.whole(&self.normed), null, &w.q_proj, BufferSlice.whole(&self.q_gate_buf), 1, q_proj_out, d);
                    } else {
                        try metal_mod.encodeLinearDispatch(self.photon_kernels, self.int8_kernels, &enc, BufferSlice.whole(&self.normed), null, &w.q_proj, BufferSlice.whole(&self.q_buf), 1, q_dim, d);
                    }
                    try metal_mod.encodeLinearDispatch(self.photon_kernels, self.int8_kernels, &enc, BufferSlice.whole(&self.normed), null, &w.k_proj, BufferSlice.whole(&self.k_buf), 1, kv_dim, d);
                    try metal_mod.encodeLinearDispatch(self.photon_kernels, self.int8_kernels, &enc, BufferSlice.whole(&self.normed), null, &w.v_proj, BufferSlice.whole(&self.v_buf), 1, kv_dim, d);
                    enc.memoryBarrier();

                    if (cfg.attn_output_gate) {
                        try self.qwen38_kernels.encodeSplitQGate(&enc, BufferSlice.whole(&self.q_gate_buf), BufferSlice.whole(&self.q_buf), BufferSlice.whole(&self.gate_buf), 1, n_heads, hd);
                        enc.memoryBarrier();
                    }

                    try self.photon_kernels.encodeRmsNorm(&enc, BufferSlice.whole(&self.q_buf), BufferSlice.whole(&w.q_norm), BufferSlice.whole(&self.q_buf), n_heads, hd, cfg.rms_norm_eps);
                    try self.photon_kernels.encodeRmsNorm(&enc, BufferSlice.whole(&self.k_buf), BufferSlice.whole(&w.k_norm), BufferSlice.whole(&self.k_buf), n_kv, hd, cfg.rms_norm_eps);
                    enc.memoryBarrier();

                    // Partial RoPE at split-region position `pos + R_1`
                    try self.qwen38_kernels.encodePartialRopeInPlace(&enc, BufferSlice.whole(&self.q_buf), 1, n_heads, hd, rdim, self.pos + r1, cfg.rope_theta);
                    try self.qwen38_kernels.encodePartialRopeInPlace(&enc, BufferSlice.whole(&self.k_buf), 1, n_kv, hd, rdim, self.pos + r1, cfg.rope_theta);
                    enc.memoryBarrier();

                    // O(1) SWA Ring KV append
                    try self.photon_kernels.encodeKvRingAppend(&enc, BufferSlice.whole(&self.k_buf), BufferSlice.whole(&self.v_buf), BufferSlice.whole(&st.k_ring), BufferSlice.whole(&st.v_ring), 1, n_kv, hd, self.pos, st.ring_cap);
                    enc.memoryBarrier();

                    // Split-Region SWA SDPA over [k_pref (R_1), k_ring (W+1)]
                    try self.photon_kernels.encodeCausalSdpaSwa(
                        &enc,
                        BufferSlice.whole(&self.q_buf),
                        BufferSlice.whole(&st.k_pref),
                        BufferSlice.whole(&st.v_pref),
                        BufferSlice.whole(&st.k_ring),
                        BufferSlice.whole(&st.v_ring),
                        BufferSlice.whole(&self.attn_out),
                        1,
                        r1,
                        self.hcfg.coarse_chunk_size,
                        self.hcfg.swa_window,
                        self.pos,
                        st.ring_cap,
                        n_heads,
                        n_kv,
                        hd,
                    );
                    enc.memoryBarrier();

                    if (cfg.attn_output_gate) {
                        try self.qwen38_kernels.encodeApplySigmoidGate(&enc, BufferSlice.whole(&self.attn_out), BufferSlice.whole(&self.gate_buf), q_dim);
                        enc.memoryBarrier();
                    }

                    try metal_mod.encodeLinearAddResidualDispatch(self.photon_kernels, self.int8_kernels, &enc, BufferSlice.whole(&self.attn_out), null, &w.o_proj, cur_in, BufferSlice.whole(&self.sub_out), cur_out, 1, d, q_dim);
                    enc.memoryBarrier();

                    try self.photon_kernels.encodeRmsNorm(&enc, cur_out, BufferSlice.whole(&w.post_attention_layernorm), BufferSlice.whole(&self.normed), 1, d, cfg.rms_norm_eps);
                    enc.memoryBarrier();
                    try metal_mod.encodeSwiGluMlp(self.photon_kernels, self.int8_kernels, &enc, BufferSlice.whole(&self.normed), null, &w.mlp_gate, &w.mlp_up, &w.mlp_down, cur_out, BufferSlice.whole(&self.ffn_gate), BufferSlice.whole(&self.ffn_up), null, BufferSlice.whole(&self.sub_out), cur_in, 1, d, ff);
                    enc.memoryBarrier();
                },
            }
        }

        if (compute_logits) {
            try self.photon_kernels.encodeRmsNorm(&enc, cur_in, BufferSlice.whole(&self.weights.final_norm), BufferSlice.whole(&self.normed), 1, d, cfg.rms_norm_eps);
            enc.memoryBarrier();
            if (self.weights.lm_head) |*h| {
                try metal_mod.encodeLinearDispatch(self.photon_kernels, self.int8_kernels, &enc, BufferSlice.whole(&self.normed), null, h, BufferSlice.whole(&self.logits_buf), 1, cfg.vocab_size, d);
            } else {
                try self.photon_kernels.encodeLinear(&enc, BufferSlice.whole(&self.normed), BufferSlice.whole(&self.weights.embed_tokens), null, BufferSlice.whole(&self.logits_buf), 1, cfg.vocab_size, d);
            }
            if (run_argmax) {
                enc.memoryBarrier();
                try self.photon_kernels.encodeArgmax(
                    &enc,
                    BufferSlice.whole(&self.logits_buf),
                    BufferSlice.whole(&self.argmax_vals),
                    BufferSlice.whole(&self.argmax_idxs),
                    BufferSlice.whole(&self.argmax_out),
                    cfg.vocab_size,
                );
            }
        }

        enc.end();
        _ = try cmd.commitAndWait(null, "qwen38_hybrid_step");
        self.pos += 1;
    }
};
