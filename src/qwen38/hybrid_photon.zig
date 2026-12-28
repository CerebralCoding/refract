const std = @import("std");
const core = @import("../core/mod.zig");
const metal = @import("../metal/mod.zig");
const config_mod = @import("config.zig");
const cpu_mod = @import("gdn_cpu.zig");
const metal_mod = @import("gdn_metal.zig");
const fast_mod = @import("gdn_fast_dispatch.zig");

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
const Qwen38FastKernelLib = fast_mod.Qwen38FastKernelLib;
const Qwen38MetalWeights = metal_mod.Qwen38MetalWeights;
const MetalGdnLayerState = metal_mod.MetalGdnLayerState;
const MetalLinearWeight = metal_mod.MetalLinearWeight;
const WeightPrecision = metal_mod.WeightPrecision;

/// Recall engine mode for Hybrid PHOTON full-attention layers:
/// - `.exact`: Quest bounding-box (`k_min`/`k_max`, B=64) coarse-to-fine sparse block recall
///   over paged Fine KV (`q4`/`i8`/`f32`) with always-on BOS sink + local window -> Vanilla-grade
///   correctness across full 256K-1M context with O(N) flat prefill & constant decode latency!
/// - `.coarse`: Ultra-compact O(1) SWA ring + `enc[2]` coarse prefix (`~306 MiB` at 256K).
pub const RecallMode = enum(u8) {
    exact = 0,
    coarse = 1,

    pub fn name(self: RecallMode) []const u8 {
        return switch (self) {
            .exact => "exact",
            .coarse => "coarse",
        };
    }
};

/// Paged Fine KV storage format for `.exact` sparse block recall:
/// - `.q4`: Asymmetric group-32 4-bit (`20 B / 32 floats` = `5.00 GiB` at 256K on 27B!)
/// - `.i8`: Symmetric per-head 8-bit (`8.27 GiB` at 256K on 27B)
/// - `.f32`: Exact FP32 (for CPU/Metal/Vanilla unit parity tests)
pub const FineKvFormat = enum(u8) {
    f32 = 0,
    i8 = 1,
    q4 = 2,

    pub fn name(self: FineKvFormat) []const u8 {
        return switch (self) {
            .f32 => "f32",
            .i8 => "i8",
            .q4 => "q4",
        };
    }
};

pub const RECALL_BLOCK_SIZE: usize = 32;
pub const RECALL_LOCAL_BLOCKS: usize = 8;
pub const DEFAULT_RECALL_TOP_K: usize = 64;
/// Default context ceiling for 100% lossless dense NAX FlashAttention-2 in `.exact` recall mode
/// when `recall_top_k >= DEFAULT_RECALL_TOP_K` (prevents long-context attention starvation on 27B
/// hybrid GDN+Full models where only 16/64 layers carry full-context attention).
pub const DEFAULT_EXACT_DENSE_MAX_TOKENS: usize = 262_144;
pub const Q4_GROUP_SIZE: usize = 32;
pub const Q4_GROUP_BYTES: usize = 20;
pub const MAX_RECALL_TOP_K: usize = 64;
pub const MAX_SELECTED_BLOCKS: usize = 96;

/// Asymmetric group-32 Q4 block matching `Q4Group32` in `kernels/qwen38_gdn.metal` (`20 B`).
pub const Q4Group32 = extern struct {
    scale: f16,
    min_val: f16,
    qs: [16]u8,
};

comptime {
    std.debug.assert(@sizeOf(Q4Group32) == Q4_GROUP_BYTES);
}

/// CPU reference asymmetric group-32 Q4 quantizer matching `qwen38_kv_write_q4`.
pub fn quantizeQ4Group32Cpu(src: []const f32, dst: []Q4Group32) void {
    const num_groups = (src.len + Q4_GROUP_SIZE - 1) / Q4_GROUP_SIZE;
    std.debug.assert(dst.len >= num_groups);
    for (0..num_groups) |g| {
        const base = g * Q4_GROUP_SIZE;
        const end = @min(src.len, base + Q4_GROUP_SIZE);
        var gmin: f32 = std.math.inf(f32);
        var gmax: f32 = -std.math.inf(f32);
        for (base..end) |d| {
            const v = src[d];
            if (v < gmin) gmin = v;
            if (v > gmax) gmax = v;
        }
        if (end == base) {
            gmin = 0.0;
            gmax = 0.0;
        }
        const min_h: f16 = @floatCast(gmin);
        const min_f: f32 = @floatCast(min_h);
        const span: f32 = @max(@as(f32, 0.0), gmax - min_f);
        const scale_h: f16 = @floatCast(span / 15.0);
        const scale_f: f32 = @floatCast(scale_h);
        const inv_s: f32 = if (scale_f > 0.0) (1.0 / scale_f) else 0.0;

        var qs: [16]u8 = @splat(0);
        for (0..16) |lane| {
            const d_lo = base + lane;
            const d_hi = base + lane + 16;
            const q_lo: u8 = if (d_lo < src.len)
                @intFromFloat(std.math.clamp(@round((src[d_lo] - min_f) * inv_s), 0.0, 15.0))
            else
                0;
            const q_hi: u8 = if (d_hi < src.len)
                @intFromFloat(std.math.clamp(@round((src[d_hi] - min_f) * inv_s), 0.0, 15.0))
            else
                0;
            qs[lane] = q_lo | (q_hi << 4);
        }
        dst[g] = .{
            .scale = scale_h,
            .min_val = min_h,
            .qs = qs,
        };
    }
}

/// CPU reference asymmetric group-32 Q4 dequantizer matching `dequant_q4_elem`.
pub fn dequantizeQ4Group32Cpu(src: []const Q4Group32, dst: []f32) void {
    const num_groups = (dst.len + Q4_GROUP_SIZE - 1) / Q4_GROUP_SIZE;
    std.debug.assert(src.len >= num_groups);
    for (0..num_groups) |g| {
        const grp = src[g];
        const sc: f32 = @floatCast(grp.scale);
        const mn: f32 = @floatCast(grp.min_val);
        const base = g * Q4_GROUP_SIZE;
        for (0..16) |lane| {
            const byte = grp.qs[lane];
            if (base + lane < dst.len) {
                dst[base + lane] = mn + @as(f32, @floatFromInt(byte & 0x0F)) * sc;
            }
            if (base + lane + 16 < dst.len) {
                dst[base + lane + 16] = mn + @as(f32, @floatFromInt((byte >> 4) & 0x0F)) * sc;
            }
        }
    }
}

fn halfRoundDownCpu(x: f32) f16 {
    if (x <= -65504.0) return @as(f16, -65504.0);
    if (x >= 65504.0) return @as(f16, 65504.0);
    var h: f16 = @floatCast(x);
    if (@as(f32, @floatCast(h)) > x and std.math.isFinite(h)) {
        var bits: u16 = @bitCast(h);
        bits = if (bits == 0) 0x8001 else if ((bits & 0x8000) != 0) (bits + 1) else (bits - 1);
        h = @bitCast(bits);
    }
    return h;
}

fn halfRoundUpCpu(x: f32) f16 {
    if (x <= -65504.0) return @as(f16, -65504.0);
    if (x >= 65504.0) return @as(f16, 65504.0);
    var h: f16 = @floatCast(x);
    if (@as(f32, @floatCast(h)) < x and std.math.isFinite(h)) {
        var bits: u16 = @bitCast(h);
        bits = if (bits == 0x8000) 0x0001 else if ((bits & 0x8000) != 0) (bits - 1) else (bits + 1);
        h = @bitCast(bits);
    }
    return h;
}

/// CPU reference per-query-head Quest bounding-box block selector matching
/// `qwen38_block_sparse_score_{decode,prefill}` + `qwen38_block_sparse_radix_topk`.
/// `q_tile` has shape `[q_tile_len, n_heads, head_dim]`, `k_min`/`k_max` have shape
/// `[num_blocks_total, head_dim]` for the KV head paired with query `head`.
/// Writes strictly ascending selected block indices into `out_blocks` and returns count.
pub fn blockSparseSelectCpu(
    q_tile: []const f32,
    q_tile_len: usize,
    n_heads: usize,
    head: usize,
    head_dim: usize,
    first_pos: usize,
    block_size: usize,
    local_blocks: usize,
    top_k: usize,
    k_min: []const f32,
    k_max: []const f32,
    out_blocks: []u32,
) usize {
    const last_pos = first_pos + q_tile_len - 1;
    const first_blk = first_pos / block_size;
    const last_blk = last_pos / block_size;
    const local_start: usize = if (first_blk > local_blocks) first_blk - local_blocks else 0;
    const num_cand: usize = if (local_start > 1) local_start - 1 else 0;
    const eff_top_k: usize = @min(top_k, MAX_RECALL_TOP_K);

    if (num_cand <= eff_top_k) {
        const total = @min(last_blk + 1, out_blocks.len);
        for (0..total) |b| out_blocks[b] = @intCast(b);
        return total;
    }

    var top_scores: [MAX_RECALL_TOP_K]f32 = @splat(-std.math.inf(f32));
    var top_idxs: [MAX_RECALL_TOP_K]u32 = @splat(0xFFFFFFFF);
    var filled: usize = 0;
    var min_val: f32 = std.math.inf(f32);
    var min_slot: usize = 0;

    if (eff_top_k > 0) {
        for (1..local_start) |b| {
            const kmin_b = k_min[b * head_dim ..][0..head_dim];
            const kmax_b = k_max[b * head_dim ..][0..head_dim];
            var best_score: f32 = -std.math.inf(f32);
            for (0..q_tile_len) |r| {
                const q_row = q_tile[(r * n_heads + head) * head_dim ..][0..head_dim];
                var score: f32 = 0.0;
                for (0..head_dim) |d| {
                    const qv = q_row[d];
                    score += @max(qv * kmin_b[d], qv * kmax_b[d]);
                }
                if (score > best_score) best_score = score;
            }

            const b_u32: u32 = @intCast(b);
            if (filled < eff_top_k) {
                top_scores[filled] = best_score;
                top_idxs[filled] = b_u32;
                filled += 1;
                if (filled == eff_top_k) {
                    min_val = top_scores[0];
                    min_slot = 0;
                    for (1..eff_top_k) |m| {
                        if (top_scores[m] < min_val or (top_scores[m] == min_val and top_idxs[m] > top_idxs[min_slot])) {
                            min_val = top_scores[m];
                            min_slot = m;
                        }
                    }
                }
            } else if (best_score > min_val or (best_score == min_val and b_u32 < top_idxs[min_slot])) {
                top_scores[min_slot] = best_score;
                top_idxs[min_slot] = b_u32;
                min_val = top_scores[0];
                min_slot = 0;
                for (1..eff_top_k) |m| {
                    if (top_scores[m] < min_val or (top_scores[m] == min_val and top_idxs[m] > top_idxs[min_slot])) {
                        min_val = top_scores[m];
                        min_slot = m;
                    }
                }
            }
        }
        // Sort ascending
        for (1..filled) |a| {
            const key = top_idxs[a];
            var j = a;
            while (j > 0 and top_idxs[j - 1] > key) : (j -= 1) {
                top_idxs[j] = top_idxs[j - 1];
            }
            top_idxs[j] = key;
        }
    }

    var out_n: usize = 0;
    if (out_n < out_blocks.len) {
        out_blocks[out_n] = 0;
        out_n += 1;
    }
    for (0..filled) |a| {
        if (out_n < out_blocks.len) {
            out_blocks[out_n] = top_idxs[a];
            out_n += 1;
        }
    }
    for (local_start..last_blk + 1) |lb| {
        if (lb == 0) continue;
        if (out_n < out_blocks.len) {
            out_blocks[out_n] = @intCast(lb);
            out_n += 1;
        }
    }
    return out_n;
}

/// CPU FP64-accumulated reference oracle for Block-Sparse SDPA over `selected_blocks`.
/// `k_head` / `v_head` have shape `[kv_len, head_dim]` for the target `kv_head`.
pub fn blockSparseSdpaCpu(
    q_h: []const f32,
    k_head: []const f32,
    v_head: []const f32,
    head_dim: usize,
    q_pos: usize,
    kv_len: usize,
    block_size: usize,
    selected_blocks: []const u32,
    out_h: []f32,
) void {
    const valid_kv = @min(kv_len, q_pos + 1);
    const scale: f64 = 1.0 / @sqrt(@as(f64, @floatFromInt(head_dim)));
    var max_score: f64 = -std.math.inf(f64);
    var sum_exp: f64 = 0.0;
    var acc: [256]f64 = @splat(0.0);

    for (selected_blocks) |blk_u32| {
        const blk_start = @as(usize, blk_u32) * block_size;
        if (blk_start >= valid_kv) continue;
        const blk_end = @min(blk_start + block_size, valid_kv);
        for (blk_start..blk_end) |t| {
            const k_t = k_head[t * head_dim ..][0..head_dim];
            const v_t = v_head[t * head_dim ..][0..head_dim];
            var dot: f64 = 0.0;
            for (0..head_dim) |d| dot += @as(f64, q_h[d]) * @as(f64, k_t[d]);
            const score = dot * scale;
            if (score > max_score) {
                const corr = if (std.math.isFinite(max_score)) @exp(max_score - score) else 0.0;
                sum_exp = sum_exp * corr + 1.0;
                for (0..head_dim) |d| acc[d] = acc[d] * corr + @as(f64, v_t[d]);
                max_score = score;
            } else {
                const wt = @exp(score - max_score);
                sum_exp += wt;
                for (0..head_dim) |d| acc[d] += wt * @as(f64, v_t[d]);
            }
        }
    }

    const inv_sum = if (sum_exp > 0.0) (1.0 / sum_exp) else 0.0;
    for (0..head_dim) |d| out_h[d] = @floatCast(acc[d] * inv_sum);
}

/// Asymmetric Hybrid PHOTON configuration for Qwen3.8 / Qwen3.5:
/// - Keeps ALL `N_lin` Gated DeltaNet layers intact & strictly O(1) inside `dec[1]`.
/// - In `.exact` mode (default): uses Quest bounding-box (`B=64`) coarse-to-fine sparse block
///   recall over paged Fine KV (`q4`/`i8`/`f32`) with BOS sink + local window for Vanilla-grade
///   correctness across full `256K-1M` context!
/// - In `.coarse` mode: uses ultra-compact O(1) Split-Region SWA (`W`) + `R_1` coarse prefix.
pub const Qwen38HybridPhotonConfig = struct {
    swa_window: usize = 128,
    coarse_chunk_size: usize = 16,
    prefix_len: usize = 2,
    coarse_enc_layers: usize = 4,
    sparse_recall_top_k: usize = 4,
    indexer_dim: usize = 64,
    indexer_heads: usize = 4,
    coarse_kv_precision: KvPrecision = .i8,

    // Track J1 Exact Coarse-to-Fine Sparse Block Recall settings
    recall_mode: RecallMode = .exact,
    recall_block_size: usize = RECALL_BLOCK_SIZE,
    recall_local_blocks: usize = RECALL_LOCAL_BLOCKS,
    recall_top_k: usize = DEFAULT_RECALL_TOP_K,
    /// Context ceiling up to which `.exact` recall runs 100% lossless dense NAX FlashAttention-2
    /// when `recall_top_k >= DEFAULT_RECALL_TOP_K` (`0` forces Quest block-sparse selection always).
    exact_dense_max_tokens: usize = DEFAULT_EXACT_DENSE_MAX_TOKENS,
    /// `null` = auto (`.f32` when weights are `.f32` for exact parity; `.i8` when weights are `.i8`).
    fine_kv_format: ?FineKvFormat = null,

    pub fn effectiveFineKvFormat(self: Qwen38HybridPhotonConfig, weight_precision: WeightPrecision) FineKvFormat {
        if (self.fine_kv_format) |fmt| return fmt;
        return if (weight_precision == .f32) .f32 else .i8;
    }

    pub fn effectiveBlockSize(self: Qwen38HybridPhotonConfig) usize {
        return if (self.recall_block_size == 0) RECALL_BLOCK_SIZE else self.recall_block_size;
    }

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
    allocator: ?std.mem.Allocator = null,
    converter_w: MetalLinearWeight,
    converter_b: Buffer,
    enc_norm: Buffer,
    enc_proj: MetalLinearWeight,
    idx_w_q: Buffer,
    idx_w_k: Buffer,
    idx_w_head: Buffer,
    /// Optional compact `enc[2]` coarse encoder layers (`N_enc` layers selected from top retrieval layers).
    coarse_enc_layers: []metal_mod.MetalFullAttnLayerWeights = &.{},

    pub fn upload(device: *Device, host: *const HybridCoarseHostWeights, mode: StorageMode) MetalRuntimeError!HybridCoarseMetalWeights {
        var converter_w = MetalLinearWeight{ .f32 = try metal_mod.uploadF32Buffer(device, host.converter_w, mode) };
        errdefer converter_w.deinit();
        var converter_b = try metal_mod.uploadF32Buffer(device, host.converter_b, mode);
        errdefer converter_b.deinit();
        var enc_norm = try metal_mod.uploadF32Buffer(device, host.enc_norm, mode);
        errdefer enc_norm.deinit();
        var enc_proj = MetalLinearWeight{ .f32 = try metal_mod.uploadF32Buffer(device, host.enc_proj, mode) };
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
        if (self.allocator) |alloc| {
            for (self.coarse_enc_layers) |*l| l.deinit();
            if (self.coarse_enc_layers.len > 0) alloc.free(self.coarse_enc_layers);
        }
        self.idx_w_head.deinit();
        self.idx_w_k.deinit();
        self.idx_w_q.deinit();
        self.enc_proj.deinit();
        self.enc_norm.deinit();
        self.converter_b.deinit();
        self.converter_w.deinit();
    }

    pub fn totalWeightBytes(self: *const HybridCoarseMetalWeights) usize {
        var total: usize = self.converter_w.byteLen() +
            self.enc_proj.byteLen() +
            @as(usize, @intCast(self.converter_b.logical_bytes +
                self.enc_norm.logical_bytes +
                self.idx_w_q.logical_bytes +
                self.idx_w_k.logical_bytes +
                self.idx_w_head.logical_bytes));
        for (self.coarse_enc_layers) |*l| total += l.byteLen();
        return total;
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

const CpuExactFullState = struct {
    k_cache: []f32, // [H_kv, cap, head_dim]
    v_cache: []f32, // [H_kv, cap, head_dim]
    k_min: []f32, // [H_kv, max_blocks, head_dim]
    k_max: []f32, // [H_kv, max_blocks, head_dim]
    cap: usize,
    max_blocks: usize,
    block_size: usize,
    n_kv: usize,
    head_dim: usize,

    fn init(allocator: std.mem.Allocator, cfg: *const Qwen38Config, hcfg: Qwen38HybridPhotonConfig) std.mem.Allocator.Error!CpuExactFullState {
        const block_size = hcfg.effectiveBlockSize();
        const init_blocks: usize = 32; // 2048 tokens initial cap; grows dynamically if needed
        const cap = init_blocks * block_size;
        const n_kv = cfg.num_key_value_heads;
        const hd = cfg.head_dim;

        const k_cache = try allocator.alloc(f32, n_kv * cap * hd);
        errdefer allocator.free(k_cache);
        @memset(k_cache, 0.0);
        const v_cache = try allocator.alloc(f32, n_kv * cap * hd);
        errdefer allocator.free(v_cache);
        @memset(v_cache, 0.0);
        const k_min = try allocator.alloc(f32, n_kv * init_blocks * hd);
        errdefer allocator.free(k_min);
        @memset(k_min, 0.0);
        const k_max = try allocator.alloc(f32, n_kv * init_blocks * hd);
        @memset(k_max, 0.0);

        return .{
            .k_cache = k_cache,
            .v_cache = v_cache,
            .k_min = k_min,
            .k_max = k_max,
            .cap = cap,
            .max_blocks = init_blocks,
            .block_size = block_size,
            .n_kv = n_kv,
            .head_dim = hd,
        };
    }

    fn ensurePos(self: *CpuExactFullState, allocator: std.mem.Allocator, pos: usize) std.mem.Allocator.Error!void {
        if (pos < self.cap) return;
        var new_blocks = self.max_blocks * 2;
        while (new_blocks * self.block_size <= pos) new_blocks *= 2;
        const new_cap = new_blocks * self.block_size;

        const new_k = try allocator.alloc(f32, self.n_kv * new_cap * self.head_dim);
        errdefer allocator.free(new_k);
        @memset(new_k, 0.0);
        const new_v = try allocator.alloc(f32, self.n_kv * new_cap * self.head_dim);
        errdefer allocator.free(new_v);
        @memset(new_v, 0.0);
        const new_kmin = try allocator.alloc(f32, self.n_kv * new_blocks * self.head_dim);
        errdefer allocator.free(new_kmin);
        @memset(new_kmin, 0.0);
        const new_kmax = try allocator.alloc(f32, self.n_kv * new_blocks * self.head_dim);
        @memset(new_kmax, 0.0);

        for (0..self.n_kv) |h| {
            const old_tok_len = self.cap * self.head_dim;
            @memcpy(new_k[h * new_cap * self.head_dim ..][0..old_tok_len], self.k_cache[h * old_tok_len ..][0..old_tok_len]);
            @memcpy(new_v[h * new_cap * self.head_dim ..][0..old_tok_len], self.v_cache[h * old_tok_len ..][0..old_tok_len]);
            const old_blk_len = self.max_blocks * self.head_dim;
            @memcpy(new_kmin[h * new_blocks * self.head_dim ..][0..old_blk_len], self.k_min[h * old_blk_len ..][0..old_blk_len]);
            @memcpy(new_kmax[h * new_blocks * self.head_dim ..][0..old_blk_len], self.k_max[h * old_blk_len ..][0..old_blk_len]);
        }
        allocator.free(self.k_max);
        allocator.free(self.k_min);
        allocator.free(self.v_cache);
        allocator.free(self.k_cache);
        self.k_cache = new_k;
        self.v_cache = new_v;
        self.k_min = new_kmin;
        self.k_max = new_kmax;
        self.cap = new_cap;
        self.max_blocks = new_blocks;
    }

    fn deinit(self: *CpuExactFullState, allocator: std.mem.Allocator) void {
        allocator.free(self.k_max);
        allocator.free(self.k_min);
        allocator.free(self.v_cache);
        allocator.free(self.k_cache);
    }
};

const CpuHybridFullState = union(RecallMode) {
    exact: CpuExactFullState,
    coarse: CpuSwaFullState,

    fn deinit(self: *CpuHybridFullState, allocator: std.mem.Allocator) void {
        switch (self.*) {
            .exact => |*e| e.deinit(allocator),
            .coarse => |*c| c.deinit(allocator),
        }
    }
};

const CpuHybridLayerState = union(config_mod.LayerType) {
    linear_attention: struct {
        conv_state: []f32,
        ssm_state: []f32,
    },
    full_attention: CpuHybridFullState,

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
    mrope_pos_offset: i64 = 0,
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
                .full_attention => .{ .full_attention = switch (hcfg.recall_mode) {
                    .exact => .{ .exact = try CpuExactFullState.init(allocator, cfg, hcfg) },
                    .coarse => .{ .coarse = try CpuSwaFullState.init(allocator, cfg, hcfg) },
                } },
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
        // Seed chunk 0 prefix from zero start latent when running coarse RecGen mode.
        if (hcfg.recall_mode == .coarse) {
            sess.refreshCoarsePrefix(0);
        }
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

    pub fn reset(self: *Qwen38HybridPhotonCpu) void {
        self.pos = 0;
        self.mrope_pos_offset = 0;
        self.chunk_fill = 0;
        self.active_chunk_idx = 0;
        @memset(self.chunk_accum, 0.0);
        @memset(self.prefix_latents, 0.0);
        for (self.layer_states) |*s| {
            switch (s.*) {
                .linear_attention => |*g| {
                    @memset(g.conv_state, 0.0);
                    @memset(g.ssm_state, 0.0);
                },
                .full_attention => |*f| switch (f.*) {
                    .exact => |*e| {
                        @memset(e.k_cache, 0.0);
                        @memset(e.v_cache, 0.0);
                        @memset(e.k_min, 0.0);
                        @memset(e.k_max, 0.0);
                    },
                    .coarse => |*c| {
                        @memset(c.k_pref, 0.0);
                        @memset(c.v_pref, 0.0);
                        @memset(c.k_ring, 0.0);
                        @memset(c.v_ring, 0.0);
                    },
                },
            }
        }
        if (self.hcfg.recall_mode == .coarse) {
            self.refreshCoarsePrefix(0);
        }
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
                const st = &self.layer_states[li].full_attention.coarse;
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

    /// Prefills an expanded multimodal prompt with visual embeddings & interleaved 3D M-RoPE,
    /// updating `mrope_pos_offset` for subsequent 1D decode steps, and returns final token logits.
    pub fn prefillMultimodal(
        self: *Qwen38HybridPhotonCpu,
        expanded: *const cpu_mod.ExpandedMultimodalPrompt,
        images: []const cpu_mod.MultimodalImageSpan,
    ) Qwen38Error![]const f32 {
        const cfg = &self.weights.config;
        const d = cfg.hidden_size;
        try cpu_mod.validateMultimodalPrompt(expanded, images, d, cfg.vocab_size);

        const base_rope_pos = cpu_mod.effectiveRopePos(self.pos, self.mrope_pos_offset);
        var span_idx: usize = 0;
        for (expanded.tokens, 0..) |tok, ti| {
            while (span_idx < expanded.image_spans.len and
                ti >= expanded.image_spans[span_idx].start_token + expanded.image_spans[span_idx].num_tokens)
            {
                span_idx += 1;
            }
            const emb: []const f32 = if (span_idx < expanded.image_spans.len and
                ti >= expanded.image_spans[span_idx].start_token and
                ti < expanded.image_spans[span_idx].start_token + expanded.image_spans[span_idx].num_tokens)
            blk: {
                const span = expanded.image_spans[span_idx];
                const img_row = ti - span.start_token;
                break :blk images[span.image_index].embeddings[img_row * d ..][0..d];
            } else blk: {
                const emb_off = @as(usize, tok) * d;
                break :blk self.weights.embed_tokens[emb_off .. emb_off + d];
            };

            const pos_thw = [3]usize{
                base_rope_pos + @as(usize, expanded.pos_thw[ti * 3 + 0]),
                base_rope_pos + @as(usize, expanded.pos_thw[ti * 3 + 1]),
                base_rope_pos + @as(usize, expanded.pos_thw[ti * 3 + 2]),
            };
            try self.stepEmbeddingWithPos(emb, pos_thw);
        }

        self.mrope_pos_offset += expanded.mropePositionDelta();
        cpu_mod.rmsNormF64(self.hidden, self.weights.final_norm, self.normed, cfg.rms_norm_eps);
        cpu_mod.matvecF64(self.normed, self.weights.lmHeadWeights(), self.logits, cfg.vocab_size, cfg.hidden_size);
        return self.logits;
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
        const emb_off = @as(usize, token_id) * d;
        return self.stepEmbeddingWithPos(self.weights.embed_tokens[emb_off .. emb_off + d], null);
    }

    fn stepEmbeddingWithPos(self: *Qwen38HybridPhotonCpu, emb: []const f32, pos_thw: ?[3]usize) Qwen38Error!void {
        const cfg = &self.weights.config;
        const d = cfg.hidden_size;

        // Refresh coarse prefix at every new chunk boundary (coarse mode only)
        if (self.hcfg.recall_mode == .coarse and self.pos > 0 and (self.pos % self.hcfg.coarse_chunk_size) == 0) {
            self.refreshCoarsePrefix(self.pos / self.hcfg.coarse_chunk_size);
        }

        @memcpy(self.hidden, emb);
        if (self.hcfg.recall_mode == .coarse) {
            for (0..d) |i| self.chunk_accum[i] += emb[i];
            self.chunk_fill += 1;
        }

        for (0..cfg.num_hidden_layers) |li| {
            switch (self.weights.layers[li]) {
                .linear_attention => |*lw| self.runGdnLayer(lw, li),
                .full_attention => |*lw| switch (self.hcfg.recall_mode) {
                    .exact => try self.runExactFullAttnLayer(lw, li, pos_thw),
                    .coarse => self.runSwaFullAttnLayer(lw, li, pos_thw),
                },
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

    fn runExactFullAttnLayer(self: *Qwen38HybridPhotonCpu, w: *const config_mod.FullAttnLayerWeights, li: usize, pos_thw: ?[3]usize) Qwen38Error!void {
        const cfg = &self.weights.config;
        const d = cfg.hidden_size;
        const ff = cfg.intermediate_size;
        const n_heads = cfg.num_attention_heads;
        const n_kv = cfg.num_key_value_heads;
        const hd = cfg.head_dim;
        const rdim = cfg.rotaryDim();
        const q_dim = cfg.qDim();
        const kv_dim = cfg.kvDim();
        const st = &self.layer_states[li].full_attention.exact;

        try st.ensurePos(self.allocator, self.pos);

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

        if (pos_thw) |thw| {
            cpu_mod.applyPartialMropeYarnInPlace(
                self.q_buf,
                n_heads,
                hd,
                rdim,
                thw,
                cfg.rope_theta,
                cfg.rope_yarn_factor,
                cfg.rope_yarn_orig_max_pos,
                cfg.rope_yarn_beta_fast,
                cfg.rope_yarn_beta_slow,
                cfg.mrope_section,
                cfg.mrope_interleaved,
            );
            cpu_mod.applyPartialMropeYarnInPlace(
                self.k_buf,
                n_kv,
                hd,
                rdim,
                thw,
                cfg.rope_theta,
                cfg.rope_yarn_factor,
                cfg.rope_yarn_orig_max_pos,
                cfg.rope_yarn_beta_fast,
                cfg.rope_yarn_beta_slow,
                cfg.mrope_section,
                cfg.mrope_interleaved,
            );
        } else {
            const rope_pos = cpu_mod.effectiveRopePos(self.pos, self.mrope_pos_offset);
            cpu_mod.applyPartialRopeYarnInPlace(
                self.q_buf,
                n_heads,
                hd,
                rdim,
                rope_pos,
                cfg.rope_theta,
                cfg.rope_yarn_factor,
                cfg.rope_yarn_orig_max_pos,
                cfg.rope_yarn_beta_fast,
                cfg.rope_yarn_beta_slow,
            );
            cpu_mod.applyPartialRopeYarnInPlace(
                self.k_buf,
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
        }

        // Append K, V into [H_kv, cap, hd]
        for (0..n_kv) |kvh| {
            const dst_off = (kvh * st.cap + self.pos) * hd;
            @memcpy(st.k_cache[dst_off .. dst_off + hd], self.k_buf[kvh * hd ..][0..hd]);
            @memcpy(st.v_cache[dst_off .. dst_off + hd], self.v_buf[kvh * hd ..][0..hd]);
        }

        // Update block k_min/k_max when a block completes
        if (((self.pos + 1) % st.block_size) == 0) {
            const blk = self.pos / st.block_size;
            const tok_start = blk * st.block_size;
            for (0..n_kv) |kvh| {
                const k_head = st.k_cache[kvh * st.cap * hd ..];
                const b_off = (kvh * st.max_blocks + blk) * hd;
                for (0..hd) |dim| {
                    var kmin: f32 = std.math.inf(f32);
                    var kmax: f32 = -std.math.inf(f32);
                    for (0..st.block_size) |t| {
                        const kv = k_head[(tok_start + t) * hd + dim];
                        if (kv < kmin) kmin = kv;
                        if (kv > kmax) kmax = kv;
                    }
                    st.k_min[b_off + dim] = @floatCast(halfRoundDownCpu(kmin));
                    st.k_max[b_off + dim] = @floatCast(halfRoundUpCpu(kmax));
                }
            }
        }

        const gqa = n_heads / n_kv;
        const kv_len = self.pos + 1;
        var sel_buf: [MAX_SELECTED_BLOCKS]u32 = undefined;
        for (0..n_kv) |kvh| {
            const kmin_head = st.k_min[kvh * st.max_blocks * hd ..];
            const kmax_head = st.k_max[kvh * st.max_blocks * hd ..];
            const k_head = st.k_cache[kvh * st.cap * hd ..];
            const v_head = st.v_cache[kvh * st.cap * hd ..];
            for (0..gqa) |g| {
                const h = kvh * gqa + g;
                const n_sel = blockSparseSelectCpu(
                    self.q_buf,
                    1,
                    n_heads,
                    h,
                    hd,
                    self.pos,
                    st.block_size,
                    self.hcfg.recall_local_blocks,
                    self.hcfg.recall_top_k,
                    kmin_head,
                    kmax_head,
                    &sel_buf,
                );
                blockSparseSdpaCpu(
                    self.q_buf[h * hd ..][0..hd],
                    k_head,
                    v_head,
                    hd,
                    self.pos,
                    kv_len,
                    st.block_size,
                    sel_buf[0..n_sel],
                    self.attn_out[h * hd ..][0..hd],
                );
            }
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

    fn runSwaFullAttnLayer(self: *Qwen38HybridPhotonCpu, w: *const config_mod.FullAttnLayerWeights, li: usize, pos_thw: ?[3]usize) void {
        const cfg = &self.weights.config;
        const d = cfg.hidden_size;
        const ff = cfg.intermediate_size;
        const n_heads = cfg.num_attention_heads;
        const n_kv = cfg.num_key_value_heads;
        const hd = cfg.head_dim;
        const rdim = cfg.rotaryDim();
        const q_dim = cfg.qDim();
        const kv_dim = cfg.kvDim();
        const st = &self.layer_states[li].full_attention.coarse;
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
        if (pos_thw) |thw| {
            const shifted = [3]usize{ thw[0] + r1, thw[1] + r1, thw[2] + r1 };
            cpu_mod.applyPartialMropeYarnInPlace(
                self.q_buf,
                n_heads,
                hd,
                rdim,
                shifted,
                cfg.rope_theta,
                cfg.rope_yarn_factor,
                cfg.rope_yarn_orig_max_pos,
                cfg.rope_yarn_beta_fast,
                cfg.rope_yarn_beta_slow,
                cfg.mrope_section,
                cfg.mrope_interleaved,
            );
            cpu_mod.applyPartialMropeYarnInPlace(
                self.k_buf,
                n_kv,
                hd,
                rdim,
                shifted,
                cfg.rope_theta,
                cfg.rope_yarn_factor,
                cfg.rope_yarn_orig_max_pos,
                cfg.rope_yarn_beta_fast,
                cfg.rope_yarn_beta_slow,
                cfg.mrope_section,
                cfg.mrope_interleaved,
            );
        } else {
            const rope_pos = cpu_mod.effectiveRopePos(self.pos, self.mrope_pos_offset) + r1;
            cpu_mod.applyPartialRopeYarnInPlace(
                self.q_buf,
                n_heads,
                hd,
                rdim,
                rope_pos,
                cfg.rope_theta,
                cfg.rope_yarn_factor,
                cfg.rope_yarn_orig_max_pos,
                cfg.rope_yarn_beta_fast,
                cfg.rope_yarn_beta_slow,
            );
            cpu_mod.applyPartialRopeYarnInPlace(
                self.k_buf,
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
        }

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
    k_ring: Buffer, // [ring_cap, H_kv, head_dim] FP32
    v_ring: Buffer, // [ring_cap, H_kv, head_dim] FP32
    ring_cap: usize,

    fn init(device: *Device, cfg: *const Qwen38Config, hcfg: Qwen38HybridPhotonConfig, extra_batch_slots: usize) MetalError!MetalSwaFullState {
        const kv_dim = cfg.kvDim();
        // Keep >= W + extra_batch_slots so chunked prefill & speculative verify+rollback never clobber W+1 history!
        const r_cap = hcfg.swa_window + @max(@as(usize, 1), extra_batch_slots);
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

const MetalExactRecallFullState = struct {
    k_fine: Buffer, // [H_kv, padded_seq, hd/groups] f32 | i8 | Q4Group32
    v_fine: Buffer, // [H_kv, padded_seq, hd/groups] f32 | i8 | Q4Group32
    k_scales: ?Buffer = null, // [H_kv, padded_seq] f32 (i8 only)
    v_scales: ?Buffer = null, // [H_kv, padded_seq] f32 (i8 only)
    k_bounds: Buffer, // [H_kv, max_blocks, hd] half2 (4 bytes/elem)
    padded_seq: usize,
    max_blocks: usize,
    block_size: usize,
    format: FineKvFormat,

    fn init(
        device: *Device,
        cfg: *const Qwen38Config,
        max_seq: usize,
        block_size: usize,
        format: FineKvFormat,
    ) MetalError!MetalExactRecallFullState {
        const blk_sz = if (block_size == 0) RECALL_BLOCK_SIZE else block_size;
        const max_blocks = @max(@as(usize, 1), (max_seq + blk_sz - 1) / blk_sz);
        const padded_seq = max_blocks * blk_sz;
        const n_kv = cfg.num_key_value_heads;
        const hd = cfg.head_dim;

        const kv_bytes: usize = switch (format) {
            .f32 => n_kv * padded_seq * hd * @sizeOf(f32),
            .i8 => n_kv * padded_seq * hd * @sizeOf(i8),
            .q4 => n_kv * padded_seq * ((hd + Q4_GROUP_SIZE - 1) / Q4_GROUP_SIZE) * Q4_GROUP_BYTES,
        };
        var k_fine = try device.allocPrivate(kv_bytes);
        errdefer k_fine.deinit();
        var v_fine = try device.allocPrivate(kv_bytes);
        errdefer v_fine.deinit();

        var k_scales: ?Buffer = null;
        errdefer if (k_scales) |*b| b.deinit();
        var v_scales: ?Buffer = null;
        errdefer if (v_scales) |*b| b.deinit();
        if (format == .i8) {
            const scale_bytes = n_kv * padded_seq * @sizeOf(f32);
            k_scales = try device.allocPrivate(scale_bytes);
            v_scales = try device.allocPrivate(scale_bytes);
        }

        // half2 = 4 bytes per (kv_head, block, head_dim)
        const bounds_bytes = n_kv * max_blocks * hd * 4;
        const k_bounds = try device.allocPrivate(bounds_bytes);

        return .{
            .k_fine = k_fine,
            .v_fine = v_fine,
            .k_scales = k_scales,
            .v_scales = v_scales,
            .k_bounds = k_bounds,
            .padded_seq = padded_seq,
            .max_blocks = max_blocks,
            .block_size = blk_sz,
            .format = format,
        };
    }

    fn deinit(self: *MetalExactRecallFullState) void {
        self.k_bounds.deinit();
        if (self.v_scales) |*b| b.deinit();
        if (self.k_scales) |*b| b.deinit();
        self.v_fine.deinit();
        self.k_fine.deinit();
    }

    fn byteLen(self: *const MetalExactRecallFullState) usize {
        var total: u64 = self.k_fine.logical_bytes + self.v_fine.logical_bytes + self.k_bounds.logical_bytes;
        if (self.k_scales) |*b| total += b.logical_bytes;
        if (self.v_scales) |*b| total += b.logical_bytes;
        return @intCast(total);
    }
};

const ExactFullKvSnapshot = struct {
    saved_pos: usize,
    done_blocks: usize,
    block_size: usize,
    format: FineKvFormat,
    k_fine: Buffer,
    v_fine: Buffer,
    k_scales: ?Buffer = null,
    v_scales: ?Buffer = null,
    k_bounds: ?Buffer = null,
    total_bytes: u64,

    fn rowBytes(format: FineKvFormat, hd: usize) usize {
        return switch (format) {
            .f32 => hd * @sizeOf(f32),
            .i8 => hd * @sizeOf(i8),
            .q4 => ((hd + Q4_GROUP_SIZE - 1) / Q4_GROUP_SIZE) * Q4_GROUP_BYTES,
        };
    }

    fn byteCost(cfg: *const Qwen38Config, pos: usize, block_size: usize, format: FineKvFormat) u64 {
        if (pos == 0) return 0;
        const blk_sz = if (block_size == 0) RECALL_BLOCK_SIZE else block_size;
        const n_kv: u64 = @intCast(cfg.num_key_value_heads);
        const hd: u64 = @intCast(cfg.head_dim);
        const pos_u64: u64 = @intCast(pos);
        const rb: u64 = @intCast(rowBytes(format, cfg.head_dim));
        var total: u64 = 2 * n_kv * pos_u64 * rb;
        if (format == .i8) {
            total += 2 * n_kv * pos_u64 * @sizeOf(f32);
        }
        const done_blocks: u64 = pos_u64 / @as(u64, @intCast(blk_sz));
        if (done_blocks > 0) {
            total += n_kv * done_blocks * hd * 4;
        }
        return total;
    }

    fn init(
        device: *Device,
        cfg: *const Qwen38Config,
        pos: usize,
        block_size: usize,
        format: FineKvFormat,
    ) MetalError!ExactFullKvSnapshot {
        const blk_sz = if (block_size == 0) RECALL_BLOCK_SIZE else block_size;
        const n_kv = cfg.num_key_value_heads;
        const hd = cfg.head_dim;
        const rb = rowBytes(format, hd);
        const kv_bytes = n_kv * pos * rb;

        var k_fine = try device.allocPrivateTransient(kv_bytes);
        errdefer k_fine.deinit();
        var v_fine = try device.allocPrivateTransient(kv_bytes);
        errdefer v_fine.deinit();

        var k_scales: ?Buffer = null;
        errdefer if (k_scales) |*b| b.deinit();
        var v_scales: ?Buffer = null;
        errdefer if (v_scales) |*b| b.deinit();
        if (format == .i8) {
            const scale_bytes = n_kv * pos * @sizeOf(f32);
            k_scales = try device.allocPrivateTransient(scale_bytes);
            v_scales = try device.allocPrivateTransient(scale_bytes);
        }

        const done_blocks = pos / blk_sz;
        var k_bounds: ?Buffer = null;
        errdefer if (k_bounds) |*b| b.deinit();
        if (done_blocks > 0) {
            const bounds_bytes = n_kv * done_blocks * hd * 4;
            k_bounds = try device.allocPrivateTransient(bounds_bytes);
        }

        return .{
            .saved_pos = pos,
            .done_blocks = done_blocks,
            .block_size = blk_sz,
            .format = format,
            .k_fine = k_fine,
            .v_fine = v_fine,
            .k_scales = k_scales,
            .v_scales = v_scales,
            .k_bounds = k_bounds,
            .total_bytes = byteCost(cfg, pos, blk_sz, format),
        };
    }

    fn deinit(self: *ExactFullKvSnapshot) void {
        if (self.k_bounds) |*b| b.deinit();
        if (self.v_scales) |*b| b.deinit();
        if (self.k_scales) |*b| b.deinit();
        self.v_fine.deinit();
        self.k_fine.deinit();
    }

    fn encodeCopyFromExactState(
        self: *const ExactFullKvSnapshot,
        blit: *metal.BlitEncoder,
        src: *const MetalExactRecallFullState,
        n_kv: usize,
        hd: usize,
    ) MetalError!void {
        if (self.saved_pos == 0) return;
        const rb = rowBytes(self.format, hd);
        const kv_copy_bytes: u64 = @intCast(self.saved_pos * rb);
        const scale_copy_bytes: u64 = @intCast(self.saved_pos * @sizeOf(f32));
        const bounds_copy_bytes: u64 = @intCast(self.done_blocks * hd * 4);

        for (0..n_kv) |h| {
            const src_kv_off: u64 = @intCast(h * src.padded_seq * rb);
            const dst_kv_off: u64 = @intCast(h * self.saved_pos * rb);
            try blit.copy(&src.k_fine, src_kv_off, &self.k_fine, dst_kv_off, kv_copy_bytes);
            try blit.copy(&src.v_fine, src_kv_off, &self.v_fine, dst_kv_off, kv_copy_bytes);
            if (self.format == .i8) {
                const src_sc_off: u64 = @intCast(h * src.padded_seq * @sizeOf(f32));
                const dst_sc_off: u64 = @intCast(h * self.saved_pos * @sizeOf(f32));
                try blit.copy(&src.k_scales.?, src_sc_off, &self.k_scales.?, dst_sc_off, scale_copy_bytes);
                try blit.copy(&src.v_scales.?, src_sc_off, &self.v_scales.?, dst_sc_off, scale_copy_bytes);
            }
            if (self.done_blocks > 0) {
                const src_b_off: u64 = @intCast(h * src.max_blocks * hd * 4);
                const dst_b_off: u64 = @intCast(h * self.done_blocks * hd * 4);
                try blit.copy(&src.k_bounds, src_b_off, &self.k_bounds.?, dst_b_off, bounds_copy_bytes);
            }
        }
    }

    fn encodeCopyToExactState(
        self: *const ExactFullKvSnapshot,
        blit: *metal.BlitEncoder,
        dst: *const MetalExactRecallFullState,
        n_kv: usize,
        hd: usize,
    ) MetalError!void {
        if (self.saved_pos == 0) return;
        const rb = rowBytes(self.format, hd);
        const kv_copy_bytes: u64 = @intCast(self.saved_pos * rb);
        const scale_copy_bytes: u64 = @intCast(self.saved_pos * @sizeOf(f32));
        const bounds_copy_bytes: u64 = @intCast(self.done_blocks * hd * 4);

        for (0..n_kv) |h| {
            const src_kv_off: u64 = @intCast(h * self.saved_pos * rb);
            const dst_kv_off: u64 = @intCast(h * dst.padded_seq * rb);
            try blit.copy(&self.k_fine, src_kv_off, &dst.k_fine, dst_kv_off, kv_copy_bytes);
            try blit.copy(&self.v_fine, src_kv_off, &dst.v_fine, dst_kv_off, kv_copy_bytes);
            if (self.format == .i8) {
                const src_sc_off: u64 = @intCast(h * self.saved_pos * @sizeOf(f32));
                const dst_sc_off: u64 = @intCast(h * dst.padded_seq * @sizeOf(f32));
                try blit.copy(&self.k_scales.?, src_sc_off, &dst.k_scales.?, dst_sc_off, scale_copy_bytes);
                try blit.copy(&self.v_scales.?, src_sc_off, &dst.v_scales.?, dst_sc_off, scale_copy_bytes);
            }
            if (self.done_blocks > 0) {
                const src_b_off: u64 = @intCast(h * self.done_blocks * hd * 4);
                const dst_b_off: u64 = @intCast(h * dst.max_blocks * hd * 4);
                try blit.copy(&self.k_bounds.?, src_b_off, &dst.k_bounds, dst_b_off, bounds_copy_bytes);
            }
        }
    }
};

const MetalHybridFullState = union(RecallMode) {
    exact: MetalExactRecallFullState,
    coarse: MetalSwaFullState,

    fn deinit(self: *MetalHybridFullState) void {
        switch (self.*) {
            .exact => |*e| e.deinit(),
            .coarse => |*c| c.deinit(),
        }
    }

    fn byteLen(self: *const MetalHybridFullState) usize {
        return switch (self.*) {
            .exact => |*e| e.byteLen(),
            .coarse => |*c| c.byteLen(),
        };
    }
};

const MetalHybridLayerState = union(config_mod.LayerType) {
    linear_attention: MetalGdnLayerState,
    full_attention: MetalHybridFullState,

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

const HybridVerifySnapshot = struct {
    allocator: std.mem.Allocator,
    gdn: metal_mod.GdnVerifySnapshot,
    recall_mode: RecallMode,
    num_full_layers: usize,
    layer_to_full_idx: []?usize,
    saved_k_pref: []Buffer,
    saved_v_pref: []Buffer,
    saved_chunk_accum: ?Buffer = null, // [D] f32 private (coarse mode only)
    saved_pos: usize = 0,
    saved_chunk_fill: usize = 0,
    saved_active_chunk_idx: usize = 0,
    verify_tokens: [17]u32 = @splat(0),
    last_verify_m: usize = 0,
    valid: bool = false,

    fn init(
        allocator: std.mem.Allocator,
        device: *Device,
        cfg: *const Qwen38Config,
        hcfg: Qwen38HybridPhotonConfig,
        max_verify_m: usize,
    ) MetalRuntimeError!HybridVerifySnapshot {
        var gdn = try metal_mod.GdnVerifySnapshot.init(allocator, device, cfg, max_verify_m);
        errdefer gdn.deinit();

        if (hcfg.recall_mode == .exact) {
            return .{
                .allocator = allocator,
                .gdn = gdn,
                .recall_mode = .exact,
                .num_full_layers = 0,
                .layer_to_full_idx = &.{},
                .saved_k_pref = &.{},
                .saved_v_pref = &.{},
                .saved_chunk_accum = null,
            };
        }

        const layer_to_full_idx = try allocator.alloc(?usize, cfg.num_hidden_layers);
        errdefer allocator.free(layer_to_full_idx);

        var num_full: usize = 0;
        for (cfg.layer_types, 0..) |lt, li| {
            if (lt == .full_attention) {
                layer_to_full_idx[li] = num_full;
                num_full += 1;
            } else {
                layer_to_full_idx[li] = null;
            }
        }

        const saved_k_pref = try allocator.alloc(Buffer, num_full);
        errdefer allocator.free(saved_k_pref);
        const saved_v_pref = try allocator.alloc(Buffer, num_full);
        errdefer allocator.free(saved_v_pref);

        const pref_bytes = hcfg.prefix_len * cfg.kvDim() * @sizeOf(f32);
        var built: usize = 0;
        errdefer {
            for (0..built) |i| {
                saved_v_pref[i].deinit();
                saved_k_pref[i].deinit();
            }
        }
        for (0..num_full) |i| {
            saved_k_pref[i] = try device.allocPrivate(pref_bytes);
            errdefer saved_k_pref[i].deinit();
            saved_v_pref[i] = try device.allocPrivate(pref_bytes);
            built += 1;
        }

        const saved_chunk_accum = try device.allocPrivate(cfg.hidden_size * @sizeOf(f32));

        return .{
            .allocator = allocator,
            .gdn = gdn,
            .recall_mode = .coarse,
            .num_full_layers = num_full,
            .layer_to_full_idx = layer_to_full_idx,
            .saved_k_pref = saved_k_pref,
            .saved_v_pref = saved_v_pref,
            .saved_chunk_accum = saved_chunk_accum,
        };
    }

    fn deinit(self: *HybridVerifySnapshot) void {
        if (self.saved_chunk_accum) |*b| b.deinit();
        for (0..self.num_full_layers) |i| {
            self.saved_v_pref[i].deinit();
            self.saved_k_pref[i].deinit();
        }
        if (self.saved_v_pref.len > 0) self.allocator.free(self.saved_v_pref);
        if (self.saved_k_pref.len > 0) self.allocator.free(self.saved_k_pref);
        if (self.layer_to_full_idx.len > 0) self.allocator.free(self.layer_to_full_idx);
        self.gdn.deinit();
    }
};

/// Executable Metal 4 Asymmetric Hybrid PHOTON session for Qwen3.5 / Qwen3.8:
/// - All `N_lin` Gated DeltaNet layers remain intact & O(1) inside `dec[1]`.
/// - All `N_full` full-attention layers run Split-Region SWA (`causal_sdpa_swa_f32`) with
///   O(1) ring buffer (`W + B`) + `R_1` coarse prefix from compact `enc[2]` (`B=16`, INT8 KV).
/// - Supports chunked multi-token prefill, physical `RecGen` lower-encoder staging release
///   (`releaseLowerEncoder()`), and batched speculative verify + exact GPU rollback!
pub const Qwen38HybridPhotonSession = struct {
    pub const PREFILL_CHUNK_TOKENS: usize = 1024;
    pub const MAX_TAP_LAYERS: usize = 8;
    pub const MAX_PREFIX_CHECKPOINTS: usize = 8;
    pub const MAX_BATCH_SLOTS: usize = 8;
    pub const MAX_BATCH_VERIFY_M: usize = 17;
    pub const MAIN_INIT_KV: usize = 4096;
    pub const BATCH_SLOT_INIT_KV: usize = 2048;
    pub const TOPK_SPLITV_SPLITS: usize = metal_mod.TOPK_SPLITV_SPLITS;
    pub const TOPK_SPLITV_MAX_K: usize = metal_mod.TOPK_SPLITV_MAX_K;
    pub const MAX_GPU_PENALTY_BASE: usize = metal_mod.MAX_GPU_PENALTY_BASE;
    pub const MAX_GPU_PENALTY_DRAFT: usize = metal_mod.MAX_GPU_PENALTY_DRAFT;
    pub const PenEntry = metal_mod.PenEntry;
    pub const DraftPenEntry = metal_mod.DraftPenEntry;
    pub const VerifyPenaltySpec = metal_mod.VerifyPenaltySpec;
    pub const VerifyTopKResult = metal_mod.VerifyTopKResult;
    pub const VerifyTopKStatsResult = metal_mod.VerifyTopKStatsResult;
    pub const PREFIX_FULL_KV_BUDGET_BYTES: u64 = 4 * 1024 * 1024 * 1024;

    const BatchSlotState = struct {
        active: bool = false,
        pos: usize = 0,
        kv_cap: usize = 0,
        pending_gdn_zero: bool = true,
        pending_gdn_replay_count: usize = 0,
        pending_gdn_replay_compact: bool = false,
        gdn_cap_slot: u1 = 0,
        last_verify_dvsplit: bool = false,
        last_verify_ping_pong: bool = false,
        last_verify_m: usize = 0,
        gdn_pool: metal_mod.GdnStatePool,
        gdn_verify: ?metal_mod.GdnVerifySnapshot = null,
        full_kv: []MetalExactRecallFullState,

        fn deinit(self: *BatchSlotState, allocator: std.mem.Allocator) void {
            for (self.full_kv) |*kv| kv.deinit();
            if (self.full_kv.len > 0) allocator.free(self.full_kv);
            if (self.gdn_verify) |*gv| gv.deinit();
            self.gdn_pool.deinit();
        }
    };

    allocator: std.mem.Allocator,
    device: *Device,
    photon_kernels: *const PhotonKernelLib,
    qwen38_kernels: *const Qwen38KernelLib,
    fast_kernels: Qwen38FastKernelLib,
    int8_kernels: ?*const Int8KernelLib,
    weights: *const Qwen38MetalWeights,
    coarse_weights: *const HybridCoarseMetalWeights,
    hcfg: Qwen38HybridPhotonConfig,
    max_seq: usize,
    main_kv_cap: usize,
    max_batch_chunk: usize,
    prefill_chunk_cap: usize,
    pos: usize = 0,
    mrope_pos_offset: i64 = 0,

    layer_states: []MetalHybridLayerState,
    gdn_pool: metal_mod.GdnStatePool,
    pending_gdn_zero: bool = true,
    /// Compact `enc[2]` coarse INT8 KV cache (`coarse` mode only)
    coarse_k_cache: ?Buffer = null,
    coarse_v_cache: ?Buffer = null,
    coarse_k_scales: ?Buffer = null,
    coarse_v_scales: ?Buffer = null,
    /// Block-sparse selection scratch (`exact` mode only, per query head!)
    block_scores_buf: ?Buffer = null, // [max_score_slots, H_q, max_blocks] f32
    selected_blocks_buf: ?Buffer = null, // [max_batch, H_q, max_selected] u32
    num_selected_buf: ?Buffer = null,
    splitk_partial_out: ?Buffer = null, // [H_q, SPLIT_KV_DECODE_SPLITS, head_dim] f32
    splitk_partial_ml: ?Buffer = null, // [H_q, SPLIT_KV_DECODE_SPLITS, 2] f32
    exact_max_selected: usize = MAX_SELECTED_BLOCKS,
    exact_fine_format: FineKvFormat = .i8,
    /// Optional physical lower-encoder staging group (released post-prefill by `releaseLowerEncoder`)
    lower_staging: ?LowerEncoderStaging,

    // GPU-resident running chunk embedding accumulator (zero CPU embed copy required!)
    chunk_accum_gpu: Buffer, // [D] f32 private
    chunk_fill: usize = 0,
    active_chunk_idx: usize = 0,

    // Reusable GPU scratch sized for up to `max_batch_chunk` tokens
    tok_buf: Buffer, // [max_batch] u32 shared
    tok_buf_alt: Buffer, // [max_batch] u32 shared (double-buffered for 2-deep async prefill!)
    tok_buf_idx: u1 = 0,
    in_flight_prefill_cmd: ?metal.CommandBuffer = null,
    hidden_a: Buffer, // [max_batch, D] f32
    hidden_b: Buffer, // [max_batch, D] f32
    normed: Buffer, // [max(max_batch, R_1), D] f32
    normed_f16: Buffer, // [max_batch, D] f16
    sub_out: Buffer, // [max_batch, D] f32
    qkv_buf: Buffer, // [max_batch, conv_dim] f32
    qkv_conv_buf: Buffer, // [max_batch, conv_dim] f32
    z_buf: Buffer, // [max_batch, val_dim] f32
    a_buf: Buffer, // [max_batch, H_v] f32
    b_buf: Buffer, // [max_batch, H_v] f32
    gdn_out: Buffer, // [max_batch, val_dim] f32
    gdn_out_f16: Buffer, // [max_batch, val_dim] f16
    q_gate_buf: Buffer, // [max_batch, q_proj_out] f32
    q_buf: Buffer, // [max_batch, q_dim] f32
    gate_buf: Buffer, // [max_batch, q_dim] f32
    k_buf: Buffer, // [max(max_batch, R_1), kv_dim] f32
    v_buf: Buffer, // [max(max_batch, R_1), kv_dim] f32
    attn_out: Buffer, // [max_batch, q_dim] f32
    attn_out_f16: Buffer, // [max_batch, q_dim] f16
    ffn_gate: Buffer, // [max_batch, d_ff] f32
    ffn_up: Buffer, // [max_batch, d_ff] f32
    ffn_f16: Buffer, // [max_batch, d_ff] f16
    chunk_mean_buf: Buffer, // [D] f32 private
    prefix_latents_buf: Buffer, // [R_1, D] f32 private
    macro_chunk_means_buf: Buffer, // [max_active_chunks, D] f32 private
    macro_prefix_latents_buf: Buffer, // [max_active_chunks * R_1, D] f32 private
    macro_k_pref: Buffer, // [max_active_chunks * R_1, kv_dim] f32 private
    macro_v_pref: Buffer, // [max_active_chunks * R_1, kv_dim] f32 private
    max_active_chunks: usize,
    logits_buf: Buffer, // [vocab_size] f32 shared
    argmax_vals: Buffer,
    argmax_idxs: Buffer,
    argmax_out: Buffer,

    // Lazy speculative-verification buffers (zero overhead when speculative decoding is unused)
    hybrid_snapshot: ?HybridVerifySnapshot = null,
    pending_snapshot_capture: bool = false,
    pending_gdn_replay_count: usize = 0,
    pending_gdn_replay_compact: bool = false,
    gdn_cap_slot: u1 = 0,
    last_verify_dvsplit: bool = false,
    last_verify_ping_pong: bool = false,
    // Separate lazy prompt-boundary checkpoints (`.exact` mode only, isolated from `hybrid_snapshot`).
    // Budgeted self-contained Full-Attn KV snapshots (`prefix_full_kv`) allow O(1) GPU-blit restore
    // directly into continuous-batch slots AND non-destructive branching across any checkpoint depth.
    prefix_checkpoints: [MAX_PREFIX_CHECKPOINTS]?metal_mod.GdnPrefixCheckpoint = @splat(null),
    prefix_full_kv: [MAX_PREFIX_CHECKPOINTS]?[]ExactFullKvSnapshot = @splat(null),
    prefix_full_kv_bytes: [MAX_PREFIX_CHECKPOINTS]u64 = @splat(0),
    prefix_full_kv_lru: [MAX_PREFIX_CHECKPOINTS]u64 = @splat(0),
    prefix_lru_clock: u64 = 0,
    prefix_kv_budget_bytes: u64 = PREFIX_FULL_KV_BUDGET_BYTES,
    verify_logits_buf: ?Buffer = null, // [max_verify, vocab_size] shared
    verify_topk_bufs: ?metal_mod.VerifyTopKBuffers = null,
    verify_raw_hidden_buf: ?Buffer = null, // [max_verify, D] private
    verify_normed_hidden_buf: ?Buffer = null, // [max_verify, D] private
    max_verify_tokens: usize = 8,
    use_nax_verify: bool = false,
    last_chunk_len: usize = 0,
    last_all_logits: bool = false,

    // Lazy multi-layer hidden-state tap buffer for DFlash-2 (zero overhead when unset)
    tap_layers: [MAX_TAP_LAYERS]u16 = @splat(0),
    num_tap_layers: usize = 0,
    tap_hidden_buf: ?Buffer = null, // [max_batch, num_taps * D] f32 private
    tap_buf_num_taps: usize = 0,
    tap_last_rows: usize = 0,

    // Lazy prefill post-final_norm hidden-state capture for MTP prompt KV prefill
    capture_mtp_hiddens: bool = false,
    mtp_prefill_normed_buf: ?Buffer = null, // [max_batch, D] f32 private
    mtp_prefill_rows: usize = 0,

    // Optional unified HINT8 / W8A8 Block-Hadamard scratch (allocated only when weights.w8a8_prefill != null)
    w8a8_x_i8: ?Buffer = null,
    w8a8_x_scales: ?Buffer = null,
    w8a8_part_amax: ?Buffer = null,
    hint8_x_rot: ?Buffer = null,

    // Lazy multimodal staging buffers (allocated only on first `prefillMultimodal*` call)
    mrope_pos_buf: ?Buffer = null, // [max_batch * 3] u32 shared
    mm_embed_staging: ?Buffer = null, // [max_batch * D] f32 shared

    // Lazy continuous-batch slot pool (`MAX_BATCH_SLOTS = 8`, `.exact` recall mode only).
    // Zero VRAM and 0.000 ms overhead for single-stream serving.
    batch_slots: [MAX_BATCH_SLOTS]?BatchSlotState = @splat(null),
    layer_to_full_idx: []?usize = &.{},
    layer_to_lin_idx: []?usize = &.{},
    num_full_layers: usize = 0,
    batch_logits_buf: ?Buffer = null, // [batch_logits_cap, vocab_size] f32 shared
    batch_logits_cap: usize = 0,
    batch_argmax_vals: ?Buffer = null,
    batch_argmax_idxs: ?Buffer = null,
    batch_argmax_out: ?Buffer = null,
    batch_argmax_cap: usize = 0,
    batch_splitk_partial_out: ?Buffer = null, // [MAX_BATCH_SLOTS, batch_splitk_slot_q_splits, H_q, head_dim] f32
    batch_splitk_partial_ml: ?Buffer = null, // [MAX_BATCH_SLOTS, batch_splitk_slot_q_splits, H_q, 2] f32
    batch_splitk_slot_q_splits: usize = 0,

    fn exactSplitKTotalQSplits(max_verify: usize) usize {
        const q_cap = @max(max_verify, @as(usize, 7));
        return @max(q_cap * @as(usize, 16), @as(usize, 256));
    }

    fn isTapLayer(self: *const Qwen38HybridPhotonSession, li: usize) bool {
        if (self.num_tap_layers == 0 or self.tap_hidden_buf == null) return false;
        for (0..self.num_tap_layers) |ti| {
            if (self.tap_layers[ti] == li) return true;
        }
        return false;
    }

    /// Direct-to-GPU initializer requiring zero CPU embedding table copy (ideal for 27B!).
    /// Defaults to `PREFILL_CHUNK_TOKENS = 256` macro-chunk prefill (`16` coarse chunks at once!).
    pub fn initDirect(
        allocator: std.mem.Allocator,
        device: *Device,
        photon_kernels: *const PhotonKernelLib,
        qwen38_kernels: *const Qwen38KernelLib,
        int8_kernels: ?*const Int8KernelLib,
        weights: *const Qwen38MetalWeights,
        coarse_weights: *const HybridCoarseMetalWeights,
        hcfg: Qwen38HybridPhotonConfig,
        max_seq: usize,
        max_verify_tokens: usize,
    ) MetalRuntimeError!Qwen38HybridPhotonSession {
        return initDirectWithPrefillChunk(
            allocator,
            device,
            photon_kernels,
            qwen38_kernels,
            int8_kernels,
            weights,
            coarse_weights,
            hcfg,
            max_seq,
            max_verify_tokens,
            PREFILL_CHUNK_TOKENS,
        );
    }

    /// Direct-to-GPU initializer with configurable prefill macro-chunk width (e.g. 256 for peak TTFT,
    /// or 32 for compact scratch on 32x concurrent multi-session serving).
    pub fn initDirectWithPrefillChunk(
        allocator: std.mem.Allocator,
        device: *Device,
        photon_kernels: *const PhotonKernelLib,
        qwen38_kernels: *const Qwen38KernelLib,
        int8_kernels: ?*const Int8KernelLib,
        weights: *const Qwen38MetalWeights,
        coarse_weights: *const HybridCoarseMetalWeights,
        hcfg: Qwen38HybridPhotonConfig,
        max_seq: usize,
        max_verify_tokens: usize,
        max_prefill_chunk: usize,
    ) MetalRuntimeError!Qwen38HybridPhotonSession {
        const cfg = &weights.config;
        const d = cfg.hidden_size;
        const ff = cfg.intermediate_size;
        const max_chunks = @max(@as(usize, 1), (max_seq + hcfg.coarse_chunk_size - 1) / hcfg.coarse_chunk_size);
        const clamped_verify: usize = @max(@as(usize, 1), @min(max_verify_tokens, @as(usize, 17)));
        const min_batch: usize = @max(@max(hcfg.coarse_chunk_size, clamped_verify), @as(usize, 16));
        const capped_req: usize = @min(@max(max_prefill_chunk, min_batch), @max(max_seq, min_batch));
        const max_batch: usize = @max(min_batch, capped_req);
        const prefill_chunk_cap: usize = @min(max_batch, @max(@as(usize, 1), max_prefill_chunk));
        const max_active_chunks: usize = (max_batch / hcfg.coarse_chunk_size) + 2;
        const max_pref_rows: usize = max_active_chunks * hcfg.prefix_len;
        const norm_rows: usize = @max(max_batch, max_pref_rows);

        const is_exact = (hcfg.recall_mode == .exact);
        const fine_fmt = hcfg.effectiveFineKvFormat(weights.precision);
        const eff_blk_size = hcfg.effectiveBlockSize();
        const eff_top_k: usize = @min(hcfg.recall_top_k, MAX_RECALL_TOP_K);
        const eff_max_selected = @max(MAX_SELECTED_BLOCKS, 1 + eff_top_k + hcfg.recall_local_blocks + 4);

        var gdn_pool = try metal_mod.GdnStatePool.init(device, cfg);
        errdefer gdn_pool.deinit();

        const layer_states = try allocator.alloc(MetalHybridLayerState, cfg.num_hidden_layers);
        var built: usize = 0;
        errdefer {
            for (layer_states[0..built]) |*s| s.deinit();
            allocator.free(layer_states);
        }
        const layer_to_full_idx = try allocator.alloc(?usize, cfg.num_hidden_layers);
        errdefer allocator.free(layer_to_full_idx);
        const layer_to_lin_idx = try allocator.alloc(?usize, cfg.num_hidden_layers);
        errdefer allocator.free(layer_to_lin_idx);

        const init_main_kv = @max(eff_blk_size, @min(max_seq, MAIN_INIT_KV));
        var lin_idx: usize = 0;
        var full_idx: usize = 0;
        var main_kv_cap: usize = max_seq;
        for (0..cfg.num_hidden_layers) |li| {
            layer_states[li] = switch (cfg.layer_types[li]) {
                .linear_attention => blk: {
                    const idx = lin_idx;
                    lin_idx += 1;
                    layer_to_lin_idx[li] = idx;
                    layer_to_full_idx[li] = null;
                    break :blk .{ .linear_attention = MetalGdnLayerState.initIndexed(idx, cfg) };
                },
                .full_attention => blk: {
                    const fidx = full_idx;
                    full_idx += 1;
                    layer_to_full_idx[li] = fidx;
                    layer_to_lin_idx[li] = null;
                    break :blk .{ .full_attention = switch (hcfg.recall_mode) {
                        .exact => eblk: {
                            const ex = try MetalExactRecallFullState.init(device, cfg, init_main_kv, eff_blk_size, fine_fmt);
                            main_kv_cap = ex.padded_seq;
                            break :eblk .{ .exact = ex };
                        },
                        .coarse => .{ .coarse = try MetalSwaFullState.init(device, cfg, hcfg, clamped_verify) },
                    } };
                },
            };
            built += 1;
        }

        // Compact coarse enc[2] INT8 KV allocation (coarse mode only)
        var coarse_k_cache: ?Buffer = null;
        errdefer if (coarse_k_cache) |*b| b.deinit();
        var coarse_v_cache: ?Buffer = null;
        errdefer if (coarse_v_cache) |*b| b.deinit();
        var coarse_k_scales: ?Buffer = null;
        errdefer if (coarse_k_scales) |*b| b.deinit();
        var coarse_v_scales: ?Buffer = null;
        errdefer if (coarse_v_scales) |*b| b.deinit();

        var block_scores_buf: ?Buffer = null;
        errdefer if (block_scores_buf) |*b| b.deinit();
        var selected_blocks_buf: ?Buffer = null;
        errdefer if (selected_blocks_buf) |*b| b.deinit();
        var num_selected_buf: ?Buffer = null;
        errdefer if (num_selected_buf) |*b| b.deinit();
        var splitk_partial_out: ?Buffer = null;
        errdefer if (splitk_partial_out) |*b| b.deinit();
        var splitk_partial_ml: ?Buffer = null;
        errdefer if (splitk_partial_ml) |*b| b.deinit();

        if (is_exact) {
            const max_blocks_exact: usize = @max(@as(usize, 1), (max_seq + eff_blk_size - 1) / eff_blk_size);
            const max_score_slots: usize = @max(@max(clamped_verify, @as(usize, 7)), (max_batch + 15) / 16);
            block_scores_buf = try device.allocPrivate(max_score_slots * cfg.num_attention_heads * max_blocks_exact * @sizeOf(f32));
            selected_blocks_buf = try device.allocPrivate(max_batch * cfg.num_attention_heads * eff_max_selected * @sizeOf(u32));
            num_selected_buf = try device.allocPrivate(max_batch * cfg.num_attention_heads * @sizeOf(u32));
            const splitk_total_q_splits: usize = exactSplitKTotalQSplits(clamped_verify);
            splitk_partial_out = try device.allocPrivate(splitk_total_q_splits * cfg.num_attention_heads * cfg.head_dim * @sizeOf(f32));
            splitk_partial_ml = try device.allocPrivate(splitk_total_q_splits * cfg.num_attention_heads * 2 * @sizeOf(f32));
        } else {
            const coarse_kv_elems = @max(@as(usize, 1), hcfg.coarse_enc_layers) * max_chunks * cfg.kvDim();
            const coarse_scale_elems = @max(@as(usize, 1), hcfg.coarse_enc_layers) * max_chunks * cfg.num_key_value_heads;
            coarse_k_cache = try device.allocPrivate(coarse_kv_elems * @sizeOf(i8));
            coarse_v_cache = try device.allocPrivate(coarse_kv_elems * @sizeOf(i8));
            coarse_k_scales = try device.allocPrivate(coarse_scale_elems * @sizeOf(f32));
            coarse_v_scales = try device.allocPrivate(coarse_scale_elems * @sizeOf(f32));
        }

        const staging_chunks: usize = if (is_exact) 1 else @min(max_chunks, @as(usize, 64));
        var lower_staging = try LowerEncoderStaging.init(device, d, hcfg, staging_chunks);
        errdefer lower_staging.deinit();

        // Zero-initialized GPU chunk accumulator
        var chunk_accum_gpu = try device.allocShared(d * @sizeOf(f32));
        errdefer chunk_accum_gpu.deinit();
        @memset(try chunk_accum_gpu.asBytesMut(), 0);

        var tok_buf = try device.allocShared(max_batch * @sizeOf(u32));
        errdefer tok_buf.deinit();
        var tok_buf_alt = try device.allocShared(max_batch * @sizeOf(u32));
        errdefer tok_buf_alt.deinit();
        var hidden_a = try device.allocPrivate(max_batch * d * @sizeOf(f32));
        errdefer hidden_a.deinit();
        var hidden_b = try device.allocPrivate(max_batch * d * @sizeOf(f32));
        errdefer hidden_b.deinit();
        var normed = try device.allocPrivate(norm_rows * d * @sizeOf(f32));
        errdefer normed.deinit();
        const normed_f16_rows = std.mem.alignForward(usize, norm_rows, 16);
        var normed_f16 = try device.allocPrivate(normed_f16_rows * d * @sizeOf(u16));
        errdefer normed_f16.deinit();
        var sub_out = try device.allocPrivate(max_batch * d * @sizeOf(f32));
        errdefer sub_out.deinit();
        var qkv_buf = try device.allocPrivate(max_batch * cfg.convDim() * @sizeOf(f32));
        errdefer qkv_buf.deinit();
        var qkv_conv_buf = try device.allocPrivate(max_batch * cfg.convDim() * @sizeOf(f32));
        errdefer qkv_conv_buf.deinit();
        var z_buf = try device.allocPrivate(max_batch * cfg.valueDim() * @sizeOf(f32));
        errdefer z_buf.deinit();
        var a_buf = try device.allocPrivate(max_batch * cfg.linear_num_value_heads * @sizeOf(f32));
        errdefer a_buf.deinit();
        var b_buf = try device.allocPrivate(max_batch * cfg.linear_num_value_heads * @sizeOf(f32));
        errdefer b_buf.deinit();
        var gdn_out = try device.allocPrivate(max_batch * cfg.valueDim() * @sizeOf(f32));
        errdefer gdn_out.deinit();
        var gdn_out_f16 = try device.allocPrivate(max_batch * cfg.valueDim() * @sizeOf(u16));
        errdefer gdn_out_f16.deinit();
        var q_gate_buf = try device.allocPrivate(max_batch * cfg.qProjOutDim() * @sizeOf(f32));
        errdefer q_gate_buf.deinit();
        var q_buf = try device.allocPrivate(max_batch * cfg.qDim() * @sizeOf(f32));
        errdefer q_buf.deinit();
        var gate_buf = try device.allocPrivate(max_batch * cfg.qDim() * @sizeOf(f32));
        errdefer gate_buf.deinit();
        var k_buf = try device.allocPrivate(norm_rows * cfg.kvDim() * @sizeOf(f32));
        errdefer k_buf.deinit();
        var v_buf = try device.allocPrivate(norm_rows * cfg.kvDim() * @sizeOf(f32));
        errdefer v_buf.deinit();
        var attn_out = try device.allocPrivate(max_batch * cfg.qDim() * @sizeOf(f32));
        errdefer attn_out.deinit();
        var attn_out_f16 = try device.allocPrivate(max_batch * cfg.qDim() * @sizeOf(u16));
        errdefer attn_out_f16.deinit();
        var ffn_gate = try device.allocPrivate(max_batch * ff * @sizeOf(f32));
        errdefer ffn_gate.deinit();
        var ffn_up = try device.allocPrivate(max_batch * ff * @sizeOf(f32));
        errdefer ffn_up.deinit();
        const dual_max_k = @max(@max(d, ff), @max(cfg.valueDim(), cfg.qDim()));
        var ffn_f16 = try device.allocPrivate(@max(max_batch, @as(usize, 16)) * dual_max_k * @sizeOf(u16));
        errdefer ffn_f16.deinit();
        var chunk_mean_buf = try device.allocPrivate(d * @sizeOf(f32));
        errdefer chunk_mean_buf.deinit();
        var prefix_latents_buf = try device.allocPrivate(hcfg.prefix_len * d * @sizeOf(f32));
        errdefer prefix_latents_buf.deinit();
        var macro_chunk_means_buf = try device.allocPrivate(max_active_chunks * d * @sizeOf(f32));
        errdefer macro_chunk_means_buf.deinit();
        var macro_prefix_latents_buf = try device.allocPrivate(max_pref_rows * d * @sizeOf(f32));
        errdefer macro_prefix_latents_buf.deinit();
        var macro_k_pref = try device.allocPrivate(max_pref_rows * cfg.kvDim() * @sizeOf(f32));
        errdefer macro_k_pref.deinit();
        var macro_v_pref = try device.allocPrivate(max_pref_rows * cfg.kvDim() * @sizeOf(f32));
        errdefer macro_v_pref.deinit();
        var logits_buf = try device.allocShared(cfg.vocab_size * @sizeOf(f32));
        errdefer logits_buf.deinit();
        const argmax_blocks = @max(metal.photon_kernels.ARGMAX_MAX_BLOCKS, fast_mod.LM_HEAD_ARGMAX_MAX_BLOCKS);
        var argmax_vals = try device.allocPrivate(clamped_verify * argmax_blocks * @sizeOf(f32));
        errdefer argmax_vals.deinit();
        var argmax_idxs = try device.allocPrivate(clamped_verify * argmax_blocks * @sizeOf(u32));
        errdefer argmax_idxs.deinit();
        var argmax_out = try device.allocShared(clamped_verify * @sizeOf(u32));
        errdefer argmax_out.deinit();

        var w8a8_x_i8: ?Buffer = null;
        errdefer if (w8a8_x_i8) |*b| b.deinit();
        var w8a8_x_scales: ?Buffer = null;
        errdefer if (w8a8_x_scales) |*b| b.deinit();
        var w8a8_part_amax: ?Buffer = null;
        errdefer if (w8a8_part_amax) |*b| b.deinit();
        var hint8_x_rot: ?Buffer = null;
        errdefer if (hint8_x_rot) |*b| b.deinit();
        if (weights.w8a8_prefill != null) {
            const max_k = @max(@max(d, ff), @max(cfg.valueDim(), cfg.qDim()));
            const max_blocks = (max_k + metal.int8_kernels.w8a8_hadamard_block_size - 1) / metal.int8_kernels.w8a8_hadamard_block_size;
            const w8_max_rows = @max(@max(max_batch, clamped_verify), 16);
            w8a8_x_i8 = try device.allocPrivate(w8_max_rows * max_k * @sizeOf(i8));
            w8a8_x_scales = try device.allocPrivate(w8_max_rows * max_blocks * @sizeOf(f32));
            w8a8_part_amax = try device.allocPrivate(w8_max_rows * max_blocks * @sizeOf(f32));
            hint8_x_rot = try device.allocPrivate(@max(Int8KernelLib.hint8_small_m_max, @as(usize, 16)) * max_k * @sizeOf(f32));
        }

        var fast_kernels = try Qwen38FastKernelLib.init(device);
        errdefer fast_kernels.deinit();

        var sess = Qwen38HybridPhotonSession{
            .allocator = allocator,
            .device = device,
            .photon_kernels = photon_kernels,
            .qwen38_kernels = qwen38_kernels,
            .fast_kernels = fast_kernels,
            .int8_kernels = int8_kernels,
            .weights = weights,
            .coarse_weights = coarse_weights,
            .hcfg = hcfg,
            .max_seq = max_seq,
            .main_kv_cap = main_kv_cap,
            .max_batch_chunk = max_batch,
            .prefill_chunk_cap = prefill_chunk_cap,
            .layer_states = layer_states,
            .gdn_pool = gdn_pool,
            .pending_gdn_zero = true,
            .coarse_k_cache = coarse_k_cache,
            .coarse_v_cache = coarse_v_cache,
            .coarse_k_scales = coarse_k_scales,
            .coarse_v_scales = coarse_v_scales,
            .block_scores_buf = block_scores_buf,
            .selected_blocks_buf = selected_blocks_buf,
            .num_selected_buf = num_selected_buf,
            .splitk_partial_out = splitk_partial_out,
            .splitk_partial_ml = splitk_partial_ml,
            .exact_max_selected = eff_max_selected,
            .exact_fine_format = fine_fmt,
            .lower_staging = lower_staging,
            .chunk_accum_gpu = chunk_accum_gpu,
            .tok_buf = tok_buf,
            .tok_buf_alt = tok_buf_alt,
            .hidden_a = hidden_a,
            .hidden_b = hidden_b,
            .normed = normed,
            .normed_f16 = normed_f16,
            .sub_out = sub_out,
            .qkv_buf = qkv_buf,
            .qkv_conv_buf = qkv_conv_buf,
            .z_buf = z_buf,
            .a_buf = a_buf,
            .b_buf = b_buf,
            .gdn_out = gdn_out,
            .gdn_out_f16 = gdn_out_f16,
            .q_gate_buf = q_gate_buf,
            .q_buf = q_buf,
            .gate_buf = gate_buf,
            .k_buf = k_buf,
            .v_buf = v_buf,
            .attn_out = attn_out,
            .attn_out_f16 = attn_out_f16,
            .ffn_gate = ffn_gate,
            .ffn_up = ffn_up,
            .ffn_f16 = ffn_f16,
            .chunk_mean_buf = chunk_mean_buf,
            .prefix_latents_buf = prefix_latents_buf,
            .macro_chunk_means_buf = macro_chunk_means_buf,
            .macro_prefix_latents_buf = macro_prefix_latents_buf,
            .macro_k_pref = macro_k_pref,
            .macro_v_pref = macro_v_pref,
            .max_active_chunks = max_active_chunks,
            .logits_buf = logits_buf,
            .argmax_vals = argmax_vals,
            .argmax_idxs = argmax_idxs,
            .argmax_out = argmax_out,
            .max_verify_tokens = clamped_verify,
            .w8a8_x_i8 = w8a8_x_i8,
            .w8a8_x_scales = w8a8_x_scales,
            .w8a8_part_amax = w8a8_part_amax,
            .hint8_x_rot = hint8_x_rot,
            .layer_to_full_idx = layer_to_full_idx,
            .layer_to_lin_idx = layer_to_lin_idx,
            .num_full_layers = full_idx,
        };
        if (!is_exact) {
            try sess.refreshCoarsePrefixGpu(0);
        }
        return sess;
    }

    pub fn deinit(self: *Qwen38HybridPhotonSession) void {
        self.waitInFlightPrefill() catch {};
        if (self.batch_splitk_partial_ml) |*b| b.deinit();
        if (self.batch_splitk_partial_out) |*b| b.deinit();
        if (self.batch_argmax_out) |*b| b.deinit();
        if (self.batch_argmax_idxs) |*b| b.deinit();
        if (self.batch_argmax_vals) |*b| b.deinit();
        if (self.batch_logits_buf) |*b| b.deinit();
        for (&self.batch_slots) |*slot| {
            if (slot.*) |*sl| sl.deinit(self.allocator);
            slot.* = null;
        }
        if (self.layer_to_lin_idx.len > 0) self.allocator.free(self.layer_to_lin_idx);
        if (self.layer_to_full_idx.len > 0) self.allocator.free(self.layer_to_full_idx);
        if (self.mm_embed_staging) |*b| b.deinit();
        if (self.mrope_pos_buf) |*b| b.deinit();
        if (self.hint8_x_rot) |*b| b.deinit();
        if (self.w8a8_part_amax) |*b| b.deinit();
        if (self.w8a8_x_scales) |*b| b.deinit();
        if (self.w8a8_x_i8) |*b| b.deinit();
        if (self.mtp_prefill_normed_buf) |*b| b.deinit();
        if (self.tap_hidden_buf) |*b| b.deinit();
        if (self.verify_normed_hidden_buf) |*b| b.deinit();
        if (self.verify_raw_hidden_buf) |*b| b.deinit();
        if (self.verify_topk_bufs) |*tb| tb.deinit();
        if (self.verify_logits_buf) |*b| b.deinit();
        for (0..MAX_PREFIX_CHECKPOINTS) |si| {
            self.freePrefixFullKvAt(si);
            if (self.prefix_checkpoints[si]) |*p| p.deinit();
        }
        if (self.hybrid_snapshot) |*s| s.deinit();
        self.argmax_out.deinit();
        self.argmax_idxs.deinit();
        self.argmax_vals.deinit();
        self.logits_buf.deinit();
        self.macro_v_pref.deinit();
        self.macro_k_pref.deinit();
        self.macro_prefix_latents_buf.deinit();
        self.macro_chunk_means_buf.deinit();
        self.prefix_latents_buf.deinit();
        self.chunk_mean_buf.deinit();
        self.ffn_f16.deinit();
        self.ffn_up.deinit();
        self.ffn_gate.deinit();
        self.attn_out_f16.deinit();
        self.attn_out.deinit();
        self.v_buf.deinit();
        self.k_buf.deinit();
        self.gate_buf.deinit();
        self.q_buf.deinit();
        self.q_gate_buf.deinit();
        self.gdn_out_f16.deinit();
        self.gdn_out.deinit();
        self.b_buf.deinit();
        self.a_buf.deinit();
        self.z_buf.deinit();
        self.qkv_conv_buf.deinit();
        self.qkv_buf.deinit();
        self.sub_out.deinit();
        self.normed_f16.deinit();
        self.normed.deinit();
        self.hidden_b.deinit();
        self.hidden_a.deinit();
        self.tok_buf_alt.deinit();
        self.tok_buf.deinit();
        self.chunk_accum_gpu.deinit();
        if (self.lower_staging) |*ls| ls.deinit();
        if (self.splitk_partial_ml) |*b| b.deinit();
        if (self.splitk_partial_out) |*b| b.deinit();
        if (self.num_selected_buf) |*b| b.deinit();
        if (self.selected_blocks_buf) |*b| b.deinit();
        if (self.block_scores_buf) |*b| b.deinit();
        if (self.coarse_v_scales) |*b| b.deinit();
        if (self.coarse_k_scales) |*b| b.deinit();
        if (self.coarse_v_cache) |*b| b.deinit();
        if (self.coarse_k_cache) |*b| b.deinit();
        for (self.layer_states) |*s| s.deinit();
        self.allocator.free(self.layer_states);
        self.gdn_pool.deinit();
        self.fast_kernels.deinit();
    }

    inline fn curTokBuf(self: *Qwen38HybridPhotonSession) *Buffer {
        return if (self.tok_buf_idx == 0) &self.tok_buf else &self.tok_buf_alt;
    }

    /// Waits for any asynchronously submitted prefill command buffer (`prefillChunkAsync`) to complete.
    pub fn waitInFlightPrefill(self: *Qwen38HybridPhotonSession) MetalError!void {
        if (self.in_flight_prefill_cmd) |*prev| {
            defer {
                prev.deinit();
                self.in_flight_prefill_cmd = null;
            }
            _ = try prev.wait(null, "qwen38_prefill_async");
        }
    }

    pub fn reset(self: *Qwen38HybridPhotonSession) MetalRuntimeError!void {
        try self.waitInFlightPrefill();
        self.tok_buf_idx = 0;
        self.pos = 0;
        self.mrope_pos_offset = 0;
        self.chunk_fill = 0;
        self.active_chunk_idx = 0;
        self.last_chunk_len = 0;
        self.last_all_logits = false;
        self.tap_last_rows = 0;
        self.mtp_prefill_rows = 0;
        self.pending_snapshot_capture = false;
        self.pending_gdn_replay_count = 0;
        self.pending_gdn_replay_compact = false;
        self.gdn_cap_slot = 0;
        self.last_verify_dvsplit = false;
        self.last_verify_ping_pong = false;
        self.pending_gdn_zero = true;
        @memset(try self.chunk_accum_gpu.asBytesMut(), 0);
        if (self.hybrid_snapshot) |*s| {
            s.valid = false;
            s.last_verify_m = 0;
        }
        for (0..MAX_PREFIX_CHECKPOINTS) |si| {
            self.freePrefixFullKvAt(si);
            if (self.prefix_checkpoints[si]) |*p| {
                p.valid = false;
                p.saved_pos = 0;
            }
        }
        if (self.hcfg.recall_mode == .coarse) {
            try self.refreshCoarsePrefixGpu(0);
        } else if (self.num_full_layers > 0) {
            const eff_blk = self.hcfg.effectiveBlockSize();
            const init_cap = @max(eff_blk, @min(self.max_seq, MAIN_INIT_KV));
            if (self.main_kv_cap > init_cap *| 4) {
                self.shrinkMainKvToInitial(init_cap);
            }
        }
    }

    fn shrinkMainKvToInitial(self: *Qwen38HybridPhotonSession, target: usize) void {
        if (self.hcfg.recall_mode != .exact or self.num_full_layers == 0 or self.main_kv_cap <= target) return;
        const cfg = &self.weights.config;
        const eff_blk = self.hcfg.effectiveBlockSize();
        const new_kv = self.allocator.alloc(MetalExactRecallFullState, self.num_full_layers) catch return;
        defer self.allocator.free(new_kv);
        var built: usize = 0;
        for (0..self.num_full_layers) |fi| {
            new_kv[fi] = MetalExactRecallFullState.init(
                self.device,
                cfg,
                target,
                eff_blk,
                self.exact_fine_format,
            ) catch {
                for (new_kv[0..built]) |*kv| kv.deinit();
                return;
            };
            built += 1;
        }
        for (self.layer_to_full_idx, 0..) |fi_opt, li| {
            if (fi_opt) |fi| {
                self.layer_states[li].full_attention.exact.deinit();
                self.layer_states[li].full_attention.exact = new_kv[fi];
            }
        }
        self.main_kv_cap = new_kv[0].padded_seq;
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
        var coarse_kv_bytes: usize = 0;
        if (self.coarse_k_cache) |*b| coarse_kv_bytes += @intCast(b.logical_bytes);
        if (self.coarse_v_cache) |*b| coarse_kv_bytes += @intCast(b.logical_bytes);
        if (self.coarse_k_scales) |*b| coarse_kv_bytes += @intCast(b.logical_bytes);
        if (self.coarse_v_scales) |*b| coarse_kv_bytes += @intCast(b.logical_bytes);
        const staging_bytes = if (self.lower_staging) |*ls| ls.byteLen() else 0;
        return .{
            .gdn_state_bytes = gdn_bytes,
            .swa_prefix_kv_bytes = swa_bytes,
            .coarse_enc_kv_bytes = coarse_kv_bytes,
            .lower_encoder_staging_bytes = staging_bytes,
            .total_steady_state_bytes = gdn_bytes + swa_bytes + coarse_kv_bytes,
        };
    }

    fn ensureSpeculativeBuffers(self: *Qwen38HybridPhotonSession) MetalRuntimeError!void {
        const m_cap = self.max_verify_tokens;
        const cfg = &self.weights.config;
        if (self.hybrid_snapshot == null) {
            self.hybrid_snapshot = try HybridVerifySnapshot.init(self.allocator, self.device, cfg, self.hcfg, m_cap);
        }
        if (self.verify_logits_buf == null) {
            self.verify_logits_buf = try self.device.allocShared(m_cap * cfg.vocab_size * @sizeOf(f32));
        }
        if (self.verify_raw_hidden_buf == null) {
            self.verify_raw_hidden_buf = try self.device.allocPrivate(m_cap * cfg.hidden_size * @sizeOf(f32));
        }
        if (self.verify_normed_hidden_buf == null) {
            self.verify_normed_hidden_buf = try self.device.allocPrivate(m_cap * cfg.hidden_size * @sizeOf(f32));
        }
    }

    fn commitPendingPingPongSwap(self: *Qwen38HybridPhotonSession) void {
        if (!self.last_verify_ping_pong) return;
        self.last_verify_ping_pong = false;
        if (self.hybrid_snapshot) |*snap| {
            self.gdn_pool.swapWith(&snap.gdn.pool);
        }
    }

    fn flushPendingGdnReplay(self: *Qwen38HybridPhotonSession) MetalRuntimeError!void {
        try self.waitInFlightPrefill();
        if (self.pending_gdn_replay_count == 0) return;
        const snap = &(self.hybrid_snapshot orelse {
            self.pending_gdn_replay_count = 0;
            self.pending_gdn_replay_compact = false;
            return;
        });
        var cmd = try self.device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoderConcurrent();
        errdefer enc.end();
        if (self.pending_gdn_replay_compact) {
            try snap.gdn.encodeCommitCompactReplayInPlace(
                &enc,
                self.qwen38_kernels,
                self.weights,
                &self.gdn_pool,
                self.pending_gdn_replay_count,
                self.gdn_cap_slot,
            );
        } else {
            try snap.gdn.encodeReplayPendingInPlace(
                &enc,
                self.qwen38_kernels,
                self.weights,
                &self.gdn_pool,
                self.pending_gdn_replay_count,
            );
        }
        enc.end();
        _ = try cmd.commitAndWait(null, "qwen38_gdn_flush_replay");
        self.pending_gdn_replay_count = 0;
        self.pending_gdn_replay_compact = false;
    }

    /// Defers the GPU-to-GPU blit snapshot of all GDN states (and coarse prefix K/V + chunk accumulator
    /// in coarse mode) so it is fused at the start of the next forward/verify command buffer with zero extra sync!
    pub fn snapshotState(self: *Qwen38HybridPhotonSession) MetalRuntimeError!void {
        try self.waitInFlightPrefill();
        self.commitPendingPingPongSwap();
        try self.ensureSpeculativeBuffers();
        const snap = &self.hybrid_snapshot.?;
        snap.saved_pos = self.pos;
        snap.saved_chunk_fill = self.chunk_fill;
        snap.saved_active_chunk_idx = self.active_chunk_idx;
        snap.gdn.saved_pos = self.pos;
        snap.gdn.last_verify_m = 0;
        snap.gdn.valid = true;
        snap.last_verify_m = 0;
        snap.valid = true;
        self.pending_snapshot_capture = true;
    }

    /// Runs batched forward verification over `tokens` (`M = K + 1 <= max_verify_tokens`),
    /// automatically splitting across coarse chunk boundaries if needed, returning FP32 logits `[M * V]`.
    pub fn verifyDraftTokens(self: *Qwen38HybridPhotonSession, tokens: []const u32) MetalRuntimeError![]const f32 {
        if (tokens.len == 0) return error.EmptyPrompt;
        if (tokens.len > self.max_verify_tokens) return error.ContextLengthExceeded;
        if (self.pos + tokens.len > self.max_seq) return error.ContextLengthExceeded;

        try self.ensureSpeculativeBuffers();
        const snap = &self.hybrid_snapshot.?;
        if (!snap.valid or snap.saved_pos != self.pos) {
            try self.snapshotState();
        }
        @memcpy(snap.verify_tokens[0..tokens.len], tokens);

        // Multi-chunk SWA + batched prefix refresh handles any crossed coarse chunk boundary
        // inside ONE single 64-layer forward pass (no double weight reads on M=4..8 verify!).
        try self.runChunkInternal(tokens, true, .none, true, false, 0, &snap.gdn, null, false);

        snap.last_verify_m = tokens.len;
        snap.gdn.last_verify_m = tokens.len;
        self.last_chunk_len = tokens.len;
        self.last_all_logits = true;
        const total = tokens.len * self.weights.config.vocab_size;
        return (try self.verify_logits_buf.?.asSliceConst(f32))[0..total];
    }

    fn ensureVerifyTopKBuffers(self: *Qwen38HybridPhotonSession) MetalRuntimeError!void {
        try self.ensureVerifyTopKBuffersFor(self.max_verify_tokens);
    }

    fn ensureVerifyTopKBuffersFor(self: *Qwen38HybridPhotonSession, min_rows: usize) MetalRuntimeError!void {
        const want = @max(self.max_verify_tokens, min_rows);
        if (self.verify_topk_bufs) |*tb| {
            if (tb.m_cap >= want) return;
            tb.deinit();
            self.verify_topk_bufs = null;
        }
        self.verify_topk_bufs = try metal_mod.VerifyTopKBuffers.init(self.device, want);
    }

    /// Fast greedy multi-token verification (`M = K + 1 <= max_verify_tokens`): fuses batched
    /// GPU argmax at the end of the verify command buffer so CPU reads `M * 4 <= 64` bytes
    /// instead of scanning up to `16 * 248320 * 4 ~= 16 MB` of FP32 logits!
    pub fn verifyDraftTokensGreedy(self: *Qwen38HybridPhotonSession, tokens: []const u32) MetalRuntimeError![]const u32 {
        if (tokens.len == 0) return error.EmptyPrompt;
        if (tokens.len > self.max_verify_tokens) return error.ContextLengthExceeded;
        if (self.pos + tokens.len > self.max_seq) return error.ContextLengthExceeded;

        try self.ensureSpeculativeBuffers();
        const snap = &self.hybrid_snapshot.?;
        if (!snap.valid or snap.saved_pos != self.pos) {
            try self.snapshotState();
        }
        @memcpy(snap.verify_tokens[0..tokens.len], tokens);

        try self.runChunkInternal(tokens, true, .argmax, true, true, 0, &snap.gdn, null, false);

        snap.last_verify_m = tokens.len;
        snap.gdn.last_verify_m = tokens.len;
        self.last_chunk_len = tokens.len;
        self.last_all_logits = true;
        return (try self.argmax_out.asSliceConst(u32))[0..tokens.len];
    }

    /// Fast GPU-assisted stochastic multi-token verification (`M = 1..max_verify_tokens`, `top_k in 1..64`):
    /// optionally applies exact HF/OpenAI penalties in-place on GPU, then runs spill-free Split-V GPU Top-K
    /// so CPU reads `< 8 KB` instead of scanning up to 15.9 MB of FP32 logits!
    pub fn verifyDraftTokensTopK(
        self: *Qwen38HybridPhotonSession,
        tokens: []const u32,
        top_k: usize,
        penalty_opt: ?VerifyPenaltySpec,
    ) MetalRuntimeError!VerifyTopKResult {
        if (tokens.len == 0) return error.EmptyPrompt;
        if (top_k == 0 or top_k > TOPK_SPLITV_MAX_K) return error.InvalidConfig;
        if (tokens.len > self.max_verify_tokens) return error.ContextLengthExceeded;
        if (self.pos + tokens.len > self.max_seq) return error.ContextLengthExceeded;

        try self.ensureSpeculativeBuffers();
        try self.ensureVerifyTopKBuffers();
        const snap = &self.hybrid_snapshot.?;
        if (!snap.valid or snap.saved_pos != self.pos) {
            try self.snapshotState();
        }
        @memcpy(snap.verify_tokens[0..tokens.len], tokens);

        const tb = &self.verify_topk_bufs.?;
        var post_op: metal_mod.PostVerifyOp = .{ .topk = .{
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
                const dst = try tb.pen_base.asSliceMut(PenEntry);
                @memcpy(dst[0..pen.base_entries.len], pen.base_entries);
            }
            if (pen.draft_entries.len > 0) {
                const dst = try tb.pen_draft.asSliceMut(DraftPenEntry);
                @memcpy(dst[0..pen.draft_entries.len], pen.draft_entries);
            }
            post_op.topk.apply_penalties = (pen.base_entries.len > 0 or pen.draft_entries.len > 0);
            post_op.topk.num_base_pen = pen.base_entries.len;
            post_op.topk.num_draft_pen = pen.draft_entries.len;
            post_op.topk.rep_penalty = pen.rep_penalty;
            post_op.topk.pres_penalty = pen.pres_penalty;
            post_op.topk.freq_penalty = pen.freq_penalty;
        }

        try self.runChunkInternal(tokens, true, post_op, true, false, 0, &snap.gdn, null, false);

        snap.last_verify_m = tokens.len;
        snap.gdn.last_verify_m = tokens.len;
        self.last_chunk_len = tokens.len;
        self.last_all_logits = true;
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

    /// Fast GPU-assisted stochastic verification with full-vocab `sum_exp` (`top_p < 1.0` / `min_p > 0.0`).
    /// Eliminates up to 15.9 MB/step CPU FP32 logit scans on OpenAI default `top_p=0.95` requests!
    pub fn verifyDraftTokensTopKWithSumExp(
        self: *Qwen38HybridPhotonSession,
        tokens: []const u32,
        top_k: usize,
        temperature: f32,
        penalty_opt: ?VerifyPenaltySpec,
    ) MetalRuntimeError!VerifyTopKStatsResult {
        if (tokens.len == 0) return error.EmptyPrompt;
        if (top_k == 0 or top_k > TOPK_SPLITV_MAX_K) return error.InvalidConfig;
        if (!std.math.isFinite(temperature) or temperature <= 0.0) return error.InvalidConfig;
        if (tokens.len > self.max_verify_tokens) return error.ContextLengthExceeded;
        if (self.pos + tokens.len > self.max_seq) return error.ContextLengthExceeded;

        try self.ensureSpeculativeBuffers();
        try self.ensureVerifyTopKBuffers();
        const snap = &self.hybrid_snapshot.?;
        if (!snap.valid or snap.saved_pos != self.pos) {
            try self.snapshotState();
        }
        @memcpy(snap.verify_tokens[0..tokens.len], tokens);

        const tb = &self.verify_topk_bufs.?;
        var post_op: metal_mod.PostVerifyOp = .{ .topk_stats = .{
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
                const dst = try tb.pen_base.asSliceMut(PenEntry);
                @memcpy(dst[0..pen.base_entries.len], pen.base_entries);
            }
            if (pen.draft_entries.len > 0) {
                const dst = try tb.pen_draft.asSliceMut(DraftPenEntry);
                @memcpy(dst[0..pen.draft_entries.len], pen.draft_entries);
            }
            post_op.topk_stats.apply_penalties = (pen.base_entries.len > 0 or pen.draft_entries.len > 0);
            post_op.topk_stats.num_base_pen = pen.base_entries.len;
            post_op.topk_stats.num_draft_pen = pen.draft_entries.len;
            post_op.topk_stats.rep_penalty = pen.rep_penalty;
            post_op.topk_stats.pres_penalty = pen.pres_penalty;
            post_op.topk_stats.freq_penalty = pen.freq_penalty;
        }

        try self.runChunkInternal(tokens, true, post_op, true, false, 0, &snap.gdn, null, false);

        snap.last_verify_m = tokens.len;
        snap.gdn.last_verify_m = tokens.len;
        self.last_chunk_len = tokens.len;
        self.last_all_logits = true;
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

    /// Restores GDN states, SWA position, coarse prefix K/V, and chunk accumulator to `saved_pos + accepted_count`.
    pub fn restoreStateTo(self: *Qwen38HybridPhotonSession, accepted_count: usize) MetalRuntimeError!void {
        try self.waitInFlightPrefill();
        const snap = &(self.hybrid_snapshot orelse return error.InvalidConfig);
        if (!snap.valid) return error.InvalidConfig;
        if (accepted_count > snap.last_verify_m) return error.ContextLengthExceeded;

        if (self.pending_snapshot_capture) {
            self.pending_snapshot_capture = false;
            self.pos = snap.saved_pos;
            self.chunk_fill = snap.saved_chunk_fill;
            self.active_chunk_idx = snap.saved_active_chunk_idx;
            snap.valid = false;
            snap.gdn.valid = false;
            return;
        }

        if (self.last_verify_ping_pong) {
            snap.valid = false;
            snap.gdn.valid = false;
            if (accepted_count == snap.last_verify_m and snap.last_verify_m > 0) {
                self.commitPendingPingPongSwap();
                self.last_verify_dvsplit = false;
                return;
            }
            self.last_verify_ping_pong = false;
            if (accepted_count == 0) {
                self.pos = snap.saved_pos;
                self.last_verify_dvsplit = false;
                return;
            }
            self.pending_gdn_replay_count = accepted_count;
            self.pending_gdn_replay_compact = self.last_verify_dvsplit;
            self.pos = snap.saved_pos + accepted_count;
            return;
        }

        if (accepted_count == snap.last_verify_m and snap.last_verify_m > 0) {
            snap.valid = false;
            snap.gdn.valid = false;
            return;
        }

        // 1. Exact GDN state rollback + state-only replay
        try snap.gdn.restoreAndReplay(
            self.device,
            self.qwen38_kernels,
            self.weights,
            &self.gdn_pool,
            &self.qkv_conv_buf,
            accepted_count,
        );

        // In exact block-sparse recall mode, completed blocks < new_pos / B are immutable and
        // any incomplete boundary block >= new_pos / B will recompute its k_bounds when filled!
        if (self.hcfg.recall_mode == .exact) {
            self.pos = snap.saved_pos + accepted_count;
            snap.valid = false;
            snap.gdn.valid = false;
            return;
        }

        // 2. Restore coarse prefix K/V & chunk accumulator to saved_pos
        {
            var cmd = try self.device.beginCommandBuffer();
            defer cmd.deinit();
            {
                var blit = try cmd.beginBlitEncoder();
                errdefer blit.end();
                for (self.layer_states, 0..) |*ls, li| {
                    if (snap.layer_to_full_idx[li]) |fi| {
                        const st = &ls.full_attention.coarse;
                        try blit.copy(&snap.saved_k_pref[fi], 0, &st.k_pref, 0, st.k_pref.logical_bytes);
                        try blit.copy(&snap.saved_v_pref[fi], 0, &st.v_pref, 0, st.v_pref.logical_bytes);
                    }
                }
                if (snap.saved_chunk_accum) |*sca| {
                    try blit.copy(sca, 0, &self.chunk_accum_gpu, 0, self.chunk_accum_gpu.logical_bytes);
                }
                blit.end();
            }
            _ = try cmd.commitAndWait(null, "qwen38_hybrid_restore_prefix");
        }
        self.pos = snap.saved_pos;
        self.chunk_fill = snap.saved_chunk_fill;
        self.active_chunk_idx = snap.saved_active_chunk_idx;

        // 3. Replay only the `accepted_count` embeddings into chunk_accum_gpu (and prefix refresh if boundary crossed)
        if (accepted_count > 0) {
            const d = self.weights.config.hidden_size;
            var off: usize = 0;
            while (off < accepted_count) {
                if (self.pos > 0 and (self.pos % self.hcfg.coarse_chunk_size) == 0) {
                    try self.refreshCoarsePrefixGpu(self.pos / self.hcfg.coarse_chunk_size);
                }
                const rem_in_chunk = self.hcfg.coarse_chunk_size - (self.pos % self.hcfg.coarse_chunk_size);
                const take: usize = @min(accepted_count - off, rem_in_chunk);
                @memcpy((try self.tok_buf.asSliceMut(u32))[0..take], snap.verify_tokens[off .. off + take]);

                var cmd = try self.device.beginCommandBuffer();
                defer cmd.deinit();
                var enc = try cmd.beginComputeEncoder();
                errdefer enc.end();
                try metal_mod.encodeEmbedLookupAny(
                    self.photon_kernels,
                    self.qwen38_kernels,
                    &enc,
                    BufferSlice.whole(&self.tok_buf),
                    self.weights,
                    BufferSlice.whole(&self.hidden_b),
                    take,
                );
                enc.memoryBarrier();
                try self.qwen38_kernels.encodeChunkAccumAdd(&enc, BufferSlice.whole(&self.hidden_b), BufferSlice.whole(&self.chunk_accum_gpu), take, d, false);
                enc.end();
                _ = try cmd.commitAndWait(null, "qwen38_hybrid_replay_accum");

                self.chunk_fill += take;
                self.pos += take;
                off += take;
            }
        }

        snap.valid = false;
        snap.gdn.valid = false;
    }

    fn freePrefixFullKvAt(self: *Qwen38HybridPhotonSession, slot: usize) void {
        if (slot >= MAX_PREFIX_CHECKPOINTS) return;
        if (self.prefix_full_kv[slot]) |snaps| {
            for (snaps) |*s| s.deinit();
            self.allocator.free(snaps);
            self.prefix_full_kv[slot] = null;
        }
        self.prefix_full_kv_bytes[slot] = 0;
        self.prefix_full_kv_lru[slot] = 0;
    }

    fn evictLruPrefixFullKvExcept(self: *Qwen38HybridPhotonSession, exclude_slot: usize) bool {
        var victim: ?usize = null;
        var oldest: u64 = std.math.maxInt(u64);
        for (0..MAX_PREFIX_CHECKPOINTS) |si| {
            if (si == exclude_slot or self.prefix_full_kv[si] == null) continue;
            if (self.prefix_full_kv_lru[si] < oldest) {
                oldest = self.prefix_full_kv_lru[si];
                victim = si;
            }
        }
        const v = victim orelse return false;
        self.freePrefixFullKvAt(v);
        return true;
    }

    fn prefixKvBytesUsed(self: *const Qwen38HybridPhotonSession) u64 {
        var total: u64 = 0;
        for (self.prefix_full_kv_bytes) |b| total += b;
        return total;
    }

    pub fn prefixCheckpointHasFullKv(self: *const Qwen38HybridPhotonSession, slot: usize) bool {
        if (self.hcfg.recall_mode != .exact or slot >= MAX_PREFIX_CHECKPOINTS) return false;
        const ckpt = &(self.prefix_checkpoints[slot] orelse return false);
        if (!ckpt.valid or ckpt.saved_pos == 0) return false;
        if (self.num_full_layers == 0) return true;
        return self.prefix_full_kv[slot] != null;
    }

    pub fn canRestorePrefixCheckpointAt(self: *const Qwen38HybridPhotonSession, slot: usize) bool {
        if (self.hcfg.recall_mode != .exact or slot >= MAX_PREFIX_CHECKPOINTS) return false;
        const ckpt = &(self.prefix_checkpoints[slot] orelse return false);
        if (!ckpt.valid or ckpt.saved_pos == 0 or ckpt.saved_pos > self.max_seq or self.mrope_pos_offset != 0) {
            return false;
        }
        if (self.prefixCheckpointHasFullKv(slot)) return true;
        return ckpt.saved_pos <= self.pos;
    }

    pub fn prefixCheckpointPos(self: *const Qwen38HybridPhotonSession) ?usize {
        return self.prefixCheckpointPosAt(0);
    }

    pub fn prefixCheckpointPosAt(self: *const Qwen38HybridPhotonSession, slot: usize) ?usize {
        if (self.hcfg.recall_mode != .exact or slot >= MAX_PREFIX_CHECKPOINTS) return null;
        if (self.prefix_checkpoints[slot]) |*ckpt| {
            if (ckpt.valid) return ckpt.saved_pos;
        }
        return null;
    }

    pub fn savePrefixCheckpoint(self: *Qwen38HybridPhotonSession) MetalRuntimeError!bool {
        return self.savePrefixCheckpointAt(0);
    }

    pub fn encodeSavePrefixCheckpointAt(
        self: *Qwen38HybridPhotonSession,
        slot: usize,
        blit: *metal.BlitEncoder,
    ) MetalRuntimeError!bool {
        if (slot >= MAX_PREFIX_CHECKPOINTS) return false;
        if (self.hcfg.recall_mode != .exact or self.pos == 0 or self.mrope_pos_offset != 0) {
            self.freePrefixFullKvAt(slot);
            if (self.prefix_checkpoints[slot]) |*ckpt| ckpt.valid = false;
            return false;
        }
        if (self.prefix_checkpoints[slot] == null) {
            self.prefix_checkpoints[slot] = try metal_mod.GdnPrefixCheckpoint.init(self.allocator, self.device, &self.weights.config);
        }
        try self.waitInFlightPrefill();
        self.commitPendingPingPongSwap();
        try self.flushPendingGdnReplay();
        self.freePrefixFullKvAt(slot);

        const cfg = &self.weights.config;
        const eff_blk = self.hcfg.effectiveBlockSize();
        if (self.num_full_layers > 0) {
            const per_layer_bytes = ExactFullKvSnapshot.byteCost(cfg, self.pos, eff_blk, self.exact_fine_format);
            const needed_bytes = per_layer_bytes * @as(u64, @intCast(self.num_full_layers));
            if (needed_bytes <= self.prefix_kv_budget_bytes) {
                while (self.prefixKvBytesUsed() +| needed_bytes > self.prefix_kv_budget_bytes) {
                    if (!self.evictLruPrefixFullKvExcept(slot)) break;
                }
            }
            if (self.prefixKvBytesUsed() +| needed_bytes <= self.prefix_kv_budget_bytes) {
                const snaps = try self.allocator.alloc(ExactFullKvSnapshot, self.num_full_layers);
                var built: usize = 0;
                errdefer {
                    for (snaps[0..built]) |*s| s.deinit();
                    self.allocator.free(snaps);
                }
                for (0..self.num_full_layers) |fi| {
                    snaps[fi] = try ExactFullKvSnapshot.init(self.device, cfg, self.pos, eff_blk, self.exact_fine_format);
                    built += 1;
                }
                for (self.layer_to_full_idx, 0..) |fi_opt, li| {
                    if (fi_opt) |fi| {
                        try snaps[fi].encodeCopyFromExactState(
                            blit,
                            &self.layer_states[li].full_attention.exact,
                            cfg.num_key_value_heads,
                            cfg.head_dim,
                        );
                    }
                }
                self.prefix_full_kv[slot] = snaps;
                self.prefix_full_kv_bytes[slot] = needed_bytes;
                self.prefix_lru_clock +%= 1;
                self.prefix_full_kv_lru[slot] = self.prefix_lru_clock;
            }
        }

        const ckpt = &self.prefix_checkpoints[slot].?;
        if (ckpt.num_lin_layers > 0) {
            try ckpt.encodeCaptureBlitsInto(blit, &self.gdn_pool);
        }
        return true;
    }

    pub fn finishSavePrefixCheckpointAt(self: *Qwen38HybridPhotonSession, slot: usize) void {
        if (slot >= MAX_PREFIX_CHECKPOINTS) return;
        if (self.prefix_checkpoints[slot]) |*ckpt| {
            ckpt.saved_pos = self.pos;
            ckpt.valid = true;
        }
    }

    /// Captures a persistent prompt-boundary GPU blit checkpoint of all GDN recurrent states
    /// (plus budgeted self-contained Full-Attn KV snapshots when within `prefix_kv_budget_bytes`)
    /// into `slot` (`.exact` recall mode only).
    pub fn savePrefixCheckpointAt(self: *Qwen38HybridPhotonSession, slot: usize) MetalRuntimeError!bool {
        if (slot >= MAX_PREFIX_CHECKPOINTS) return false;
        if (self.hcfg.recall_mode != .exact or self.pos == 0 or self.mrope_pos_offset != 0) {
            self.freePrefixFullKvAt(slot);
            if (self.prefix_checkpoints[slot]) |*ckpt| ckpt.valid = false;
            return false;
        }
        var cmd = try self.device.beginCommandBuffer();
        defer cmd.deinit();
        var blit = try cmd.beginBlitEncoder();
        errdefer blit.end();
        const ok = try self.encodeSavePrefixCheckpointAt(slot, &blit);
        blit.end();
        if (!ok) return false;
        _ = try cmd.commitAndWait(null, "qwen38_hybrid_save_prefix_ckpt");
        self.finishSavePrefixCheckpointAt(slot);
        return true;
    }

    pub fn restorePrefixCheckpoint(self: *Qwen38HybridPhotonSession) MetalRuntimeError!void {
        return self.restorePrefixCheckpointAt(0);
    }

    fn ensureMainKvCapacity(
        self: *Qwen38HybridPhotonSession,
        needed_pos: usize,
        preserve_existing: bool,
    ) MetalRuntimeError!void {
        if (self.hcfg.recall_mode != .exact or self.num_full_layers == 0) return;
        if (needed_pos > self.max_seq) return error.ContextLengthExceeded;
        if (needed_pos <= self.main_kv_cap) return;
        try self.waitInFlightPrefill();

        const cfg = &self.weights.config;
        const eff_blk = self.hcfg.effectiveBlockSize();
        const doubled = @min(self.max_seq, self.main_kv_cap * 2);
        const new_target = @min(self.max_seq, @max(needed_pos, doubled));

        const new_kv = try self.allocator.alloc(MetalExactRecallFullState, self.num_full_layers);
        defer self.allocator.free(new_kv);
        var built: usize = 0;
        errdefer {
            for (new_kv[0..built]) |*kv| kv.deinit();
        }
        for (0..self.num_full_layers) |fi| {
            new_kv[fi] = try MetalExactRecallFullState.init(
                self.device,
                cfg,
                new_target,
                eff_blk,
                self.exact_fine_format,
            );
            built += 1;
        }

        if (preserve_existing and self.pos > 0) {
            var cmd = try self.device.beginCommandBuffer();
            defer cmd.deinit();
            {
                var blit = try cmd.beginBlitEncoder();
                errdefer blit.end();
                for (self.layer_to_full_idx, 0..) |fi_opt, li| {
                    if (fi_opt) |fi| {
                        try encodeCopyExactFullKv(
                            &blit,
                            &self.layer_states[li].full_attention.exact,
                            &new_kv[fi],
                            cfg.num_key_value_heads,
                            cfg.head_dim,
                            self.pos,
                        );
                    }
                }
                blit.end();
            }
            _ = try cmd.commitAndWait(null, "qwen38_main_kv_grow");
        }

        for (self.layer_to_full_idx, 0..) |fi_opt, li| {
            if (fi_opt) |fi| {
                self.layer_states[li].full_attention.exact.deinit();
                self.layer_states[li].full_attention.exact = new_kv[fi];
            }
        }
        self.main_kv_cap = new_kv[0].padded_seq;
    }

    pub fn encodeRestorePrefixCheckpointAt(
        self: *Qwen38HybridPhotonSession,
        slot: usize,
        blit: *metal.BlitEncoder,
    ) MetalRuntimeError!void {
        try self.waitInFlightPrefill();
        if (!self.canRestorePrefixCheckpointAt(slot)) return error.InvalidConfig;
        const ckpt = &(self.prefix_checkpoints[slot] orelse return error.InvalidConfig);
        if (self.prefix_full_kv[slot] != null) {
            try self.ensureMainKvCapacity(ckpt.saved_pos, false);
        }
        if (ckpt.num_lin_layers > 0) {
            try ckpt.encodeRestoreBlitsInto(blit, &self.gdn_pool);
        }
        if (self.prefix_full_kv[slot]) |snaps| {
            const cfg = &self.weights.config;
            for (self.layer_to_full_idx, 0..) |fi_opt, li| {
                if (fi_opt) |fi| {
                    try snaps[fi].encodeCopyToExactState(
                        blit,
                        &self.layer_states[li].full_attention.exact,
                        cfg.num_key_value_heads,
                        cfg.head_dim,
                    );
                }
            }
        }
    }

    pub fn finishRestorePrefixCheckpointAt(self: *Qwen38HybridPhotonSession, slot: usize) void {
        if (slot >= MAX_PREFIX_CHECKPOINTS) return;
        const ckpt = &(self.prefix_checkpoints[slot] orelse return);
        const target_pos = ckpt.saved_pos;
        self.pos = target_pos;
        self.mrope_pos_offset = 0;
        self.last_chunk_len = 0;
        self.last_all_logits = false;
        self.tap_last_rows = 0;
        self.mtp_prefill_rows = 0;
        self.pending_snapshot_capture = false;
        self.pending_gdn_replay_count = 0;
        self.pending_gdn_replay_compact = false;
        self.gdn_cap_slot = 0;
        self.last_verify_dvsplit = false;
        self.last_verify_ping_pong = false;
        self.pending_gdn_zero = false;
        if (self.hybrid_snapshot) |*s| {
            s.valid = false;
            s.last_verify_m = 0;
            s.gdn.valid = false;
            s.gdn.last_verify_m = 0;
        }
        for (&self.prefix_checkpoints, 0..) |*other_opt, idx| {
            if (idx == slot) continue;
            if (other_opt.*) |*other| {
                if (other.valid and other.saved_pos > target_pos and !self.prefixCheckpointHasFullKv(idx)) {
                    other.valid = false;
                    other.saved_pos = 0;
                }
            }
        }
    }

    /// Restores GDN recurrent states and `.exact` Full-Attn KV (from self-contained snapshot when
    /// available, or in-place prefix position otherwise) to the saved checkpoint in `slot`.
    pub fn restorePrefixCheckpointAt(self: *Qwen38HybridPhotonSession, slot: usize) MetalRuntimeError!void {
        if (!self.canRestorePrefixCheckpointAt(slot)) return error.InvalidConfig;
        var cmd = try self.device.beginCommandBuffer();
        defer cmd.deinit();
        {
            var blit = try cmd.beginBlitEncoder();
            errdefer blit.end();
            try self.encodeRestorePrefixCheckpointAt(slot, &blit);
            blit.end();
        }
        _ = try cmd.commitAndWait(null, "qwen38_hybrid_restore_prefix_ckpt");
        self.finishRestorePrefixCheckpointAt(slot);
    }

    pub fn lastRawHiddenSlice(self: *const Qwen38HybridPhotonSession, row: usize) BufferSlice {
        const d = self.weights.config.hidden_size;
        const r = @min(row, if (self.last_chunk_len > 0) self.last_chunk_len - 1 else 0);
        return BufferSlice.at(&self.hidden_a, @as(u64, @intCast(r * d * @sizeOf(f32))));
    }

    pub fn lastNormedHiddenSlice(self: *const Qwen38HybridPhotonSession, row: usize) BufferSlice {
        const d = self.weights.config.hidden_size;
        if (self.last_all_logits) {
            if (self.verify_normed_hidden_buf) |*b| {
                const r = @min(row, if (self.last_chunk_len > 0) self.last_chunk_len - 1 else 0);
                return BufferSlice.at(b, @as(u64, @intCast(r * d * @sizeOf(f32))));
            }
        } else if (self.capture_mtp_hiddens and self.mtp_prefill_rows > 0) {
            if (self.mtp_prefill_normed_buf) |*b| {
                const r = @min(row, self.mtp_prefill_rows - 1);
                return BufferSlice.at(b, @as(u64, @intCast(r * d * @sizeOf(f32))));
            }
        }
        return BufferSlice.whole(&self.normed);
    }

    pub fn setCaptureMtpHiddens(self: *Qwen38HybridPhotonSession, enabled: bool) MetalRuntimeError!void {
        if (enabled and self.mtp_prefill_normed_buf == null) {
            self.mtp_prefill_normed_buf = try self.device.allocPrivate(self.max_batch_chunk * self.weights.config.hidden_size * @sizeOf(f32));
        }
        self.capture_mtp_hiddens = enabled;
        if (!enabled) self.mtp_prefill_rows = 0;
    }

    pub fn mtpPrefillNormedRange(self: *const Qwen38HybridPhotonSession, count: usize) ?BufferSlice {
        if (!self.capture_mtp_hiddens or count == 0 or count > self.mtp_prefill_rows) return null;
        const buf = &(self.mtp_prefill_normed_buf orelse return null);
        return BufferSlice.whole(buf);
    }

    pub fn batchVerifyNormedBuffer(self: *const Qwen38HybridPhotonSession) *const Buffer {
        return &self.normed;
    }

    fn encodeDualFp16Hint8PcMlp(
        self: *const Qwen38HybridPhotonSession,
        ik: *const Int8KernelLib,
        enc: *metal.ComputeEncoder,
        cur_out: BufferSlice,
        post_attn_norm: BufferSlice,
        gate_up_bank: *const metal_mod.StackedHint8Bank,
        mlp_down: *const metal.int8_kernels.MetalW8A8HadamardMatrix,
        cur_in: BufferSlice,
        m: usize,
        d: usize,
        ff: usize,
        eps: f32,
        seed: u32,
    ) MetalError!void {
        const x_dual = BufferSlice.whole(&self.ffn_f16);
        try ik.encodeRmsNormRotateHint8DualFp16(enc, cur_out, post_attn_norm, x_dual, m, d, eps, seed);
        enc.memoryBarrier();
        try ik.encodeMatmulI8DualFp16PcStacked4(
            enc,
            x_dual,
            BufferSlice.whole(&gate_up_bank.weights),
            BufferSlice.whole(&gate_up_bank.scales),
            BufferSlice.whole(&self.ffn_gate),
            BufferSlice.whole(&self.ffn_up),
            null,
            null,
            m,
            d,
            2,
            gate_up_bank.slice_rows,
            gate_up_bank.scale_elem_offsets,
            false,
        );
        enc.memoryBarrier();
        try ik.encodeSiluMulRotateHint8DualFp16(enc, BufferSlice.whole(&self.ffn_gate), BufferSlice.whole(&self.ffn_up), x_dual, m, ff, seed);
        enc.memoryBarrier();
        try ik.encodeMatmulI8DualFp16PcAddResidual(enc, x_dual, mlp_down.weightsSlice(), mlp_down.scalesSlice(), null, cur_out, cur_in, m, d, ff);
        enc.memoryBarrier();
    }

    inline fn useSingleReadW8A8Pc(self: *const Qwen38HybridPhotonSession, m: usize, n: usize, k: usize) bool {
        _ = n;
        return m >= 17 and m <= 64 and (k % 128) == 0 and self.fast_kernels.hasW8A8PcSingleRead();
    }

    fn encodeW8A8PcMatmulOrSingleRead(
        self: *const Qwen38HybridPhotonSession,
        ik: *const Int8KernelLib,
        enc: *metal.ComputeEncoder,
        x_i8: BufferSlice,
        x_sc: BufferSlice,
        w_i8: BufferSlice,
        w_sc: BufferSlice,
        residual: ?BufferSlice,
        out: BufferSlice,
        m: usize,
        n: usize,
        k: usize,
    ) MetalError!bool {
        if (self.useSingleReadW8A8Pc(m, n, k)) {
            try self.fast_kernels.encodeMatmulI8W8A8PcSingleRead(enc, x_i8, x_sc, w_i8, w_sc, residual, out, m, n, k);
            return true;
        }
        if (residual) |res| {
            if (m < 48 and ik.hasW8A8PcNarrowAddResidual()) {
                try ik.encodeMatmulI8W8A8PcNarrowAddResidual(enc, x_i8, x_sc, w_i8, w_sc, null, res, out, m, n, k);
                return true;
            }
            return false;
        }
        try ik.encodeMatmulI8W8A8Pc(enc, x_i8, x_sc, w_i8, w_sc, null, out, m, n, k);
        return true;
    }

    fn encodeW8A8PcStacked4OrSingleRead(
        self: *const Qwen38HybridPhotonSession,
        ik: *const Int8KernelLib,
        enc: *metal.ComputeEncoder,
        x_i8: BufferSlice,
        x_sc: BufferSlice,
        bank: *const metal_mod.StackedHint8Bank,
        out0: BufferSlice,
        out1: ?BufferSlice,
        out2: ?BufferSlice,
        out3: ?BufferSlice,
        m: usize,
    ) MetalError!void {
        var bank_total_rows: usize = 0;
        for (0..bank.num_slices) |si| bank_total_rows += bank.slice_rows[si];
        if (bank.is_per_channel and self.useSingleReadW8A8Pc(m, bank_total_rows, bank.cols)) {
            try self.fast_kernels.encodeMatmulI8W8A8PcStacked4SingleRead(
                enc,
                x_i8,
                x_sc,
                BufferSlice.whole(&bank.weights),
                BufferSlice.whole(&bank.scales),
                out0,
                out1,
                out2,
                out3,
                m,
                bank.cols,
                bank.num_slices,
                bank.slice_rows,
                bank.scale_elem_offsets,
            );
            return;
        }
        if (bank.is_per_channel) {
            try ik.encodeMatmulI8W8A8PcStacked4(
                enc,
                x_i8,
                x_sc,
                BufferSlice.whole(&bank.weights),
                BufferSlice.whole(&bank.scales),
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
            return;
        }
        try ik.encodeMatmulI8W8A8HadamardB256Stacked4(
            enc,
            x_i8,
            x_sc,
            BufferSlice.whole(&bank.weights),
            BufferSlice.whole(&bank.scales),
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

    /// Configures optional post-layer hidden-state tapping (e.g. 5 layers for DFlash-2).
    /// Lazily allocates private `tap_hidden_buf: [max_batch_chunk, num_taps * D] f32`
    /// with zero overhead when `layer_indices.len == 0`.
    pub fn setHiddenTapLayers(self: *Qwen38HybridPhotonSession, layer_indices: []const u16) MetalRuntimeError!void {
        if (layer_indices.len > MAX_TAP_LAYERS) return error.InvalidConfig;
        const num_layers = self.weights.config.num_hidden_layers;
        for (layer_indices) |li| {
            if (li >= num_layers) return error.InvalidConfig;
        }
        const needed_taps = layer_indices.len;
        if (needed_taps > 0 and (self.tap_hidden_buf == null or self.tap_buf_num_taps < needed_taps)) {
            const bytes = self.max_batch_chunk * needed_taps * self.weights.config.hidden_size * @sizeOf(f32);
            const new_buf = try self.device.allocPrivate(bytes);
            if (self.tap_hidden_buf) |*old| old.deinit();
            self.tap_hidden_buf = new_buf;
            self.tap_buf_num_taps = needed_taps;
        }
        if (needed_taps > 0) {
            @memcpy(self.tap_layers[0..needed_taps], layer_indices);
        }
        self.num_tap_layers = needed_taps;
        self.tap_last_rows = 0;
    }

    /// Returns a GPU `BufferSlice` to the concatenated `[num_taps * D]` FP32 tapped hidden states
    /// for `token_idx` in the most recent forward/verify batch, or `null` if tapping is disabled.
    pub fn tappedHiddenSlice(self: *const Qwen38HybridPhotonSession, token_idx: usize) ?BufferSlice {
        if (self.num_tap_layers == 0 or token_idx >= self.tap_last_rows) return null;
        const buf = &(self.tap_hidden_buf orelse return null);
        const row_stride = self.num_tap_layers * self.weights.config.hidden_size * @sizeOf(f32);
        return BufferSlice.at(buf, @as(u64, @intCast(token_idx * row_stride)));
    }

    /// Returns a GPU `BufferSlice` covering `[count, num_taps * D]` FP32 tapped hidden states
    /// from the most recent forward/verify batch, or `null` if tapping is disabled or `count` is out of range.
    pub fn tappedHiddenRange(self: *const Qwen38HybridPhotonSession, count: usize) ?BufferSlice {
        if (self.num_tap_layers == 0 or count == 0 or count > self.tap_last_rows) return null;
        const buf = &(self.tap_hidden_buf orelse return null);
        return BufferSlice.whole(buf);
    }

    fn refreshCoarsePrefixGpu(self: *Qwen38HybridPhotonSession, chunk_idx: usize) MetalRuntimeError!void {
        const cfg = &self.weights.config;
        const d = cfg.hidden_size;
        const r1 = self.hcfg.prefix_len;
        const n_kv = cfg.num_key_value_heads;
        const hd = cfg.head_dim;
        const rdim = cfg.rotaryDim();
        const kv_dim = cfg.kvDim();
        const inv_denom: f32 = if (self.chunk_fill > 0) 1.0 / @as(f32, @floatFromInt(self.chunk_fill)) else 1.0;

        var cmd = try self.device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoder();
        errdefer enc.end();

        // Scale GPU chunk_accum -> chunk_mean_buf, then clear chunk_accum_gpu
        try self.qwen38_kernels.encodeScaleVec(&enc, BufferSlice.whole(&self.chunk_accum_gpu), BufferSlice.whole(&self.chunk_mean_buf), d, inv_denom);
        enc.memoryBarrier();
        try self.qwen38_kernels.encodeChunkAccumAdd(&enc, BufferSlice.whole(&self.chunk_mean_buf), BufferSlice.whole(&self.chunk_accum_gpu), 0, d, true);
        enc.memoryBarrier();

        // Compact enc[2] step on mean-pooled chunk summary: z = mean + W_enc(RMSNorm(mean))
        try self.photon_kernels.encodeRmsNorm(&enc, BufferSlice.whole(&self.chunk_mean_buf), BufferSlice.whole(&self.coarse_weights.enc_norm), BufferSlice.whole(&self.normed), 1, d, cfg.rms_norm_eps);
        enc.memoryBarrier();
        try metal_mod.encodeLinearDispatch(self.photon_kernels, self.qwen38_kernels, self.int8_kernels, &enc, BufferSlice.whole(&self.normed), null, &self.coarse_weights.enc_proj, BufferSlice.whole(&self.sub_out), 1, d, d);
        enc.memoryBarrier();
        try self.photon_kernels.encodeResidualAdd(&enc, BufferSlice.whole(&self.chunk_mean_buf), BufferSlice.whole(&self.sub_out), BufferSlice.whole(&self.hidden_b), d);
        enc.memoryBarrier();

        // Context Converter U: [1, D] -> [R_1, D] + bias (supports both FP32 and I8 converter!)
        switch (self.coarse_weights.converter_w) {
            .f32 => |*buf| {
                try self.photon_kernels.encodeConverterProj(
                    &enc,
                    BufferSlice.whole(&self.hidden_b),
                    BufferSlice.whole(buf),
                    BufferSlice.whole(&self.coarse_weights.converter_b),
                    BufferSlice.whole(&self.prefix_latents_buf),
                    1,
                    d,
                    r1,
                    d,
                );
            },
            .i8 => |*qw| {
                const ik = self.int8_kernels orelse return error.Metal4Unavailable;
                try ik.encodeMatvecPerRow(
                    &enc,
                    BufferSlice.whole(&self.hidden_b),
                    qw.weightsSlice(),
                    qw.scalesSlice(),
                    BufferSlice.whole(&self.coarse_weights.converter_b),
                    BufferSlice.whole(&self.prefix_latents_buf),
                    1,
                    r1 * d,
                    d,
                );
            },
        }
        enc.memoryBarrier();

        // Project ephemeral R_1 prefix K/V for every full-attention layer with chunk-aligned partial RoPE!
        for (0..cfg.num_hidden_layers) |li| {
            if (self.weights.layers[li] == .full_attention) {
                const lw = &self.weights.layers[li].full_attention;
                const st = &self.layer_states[li].full_attention.coarse;
                try self.photon_kernels.encodeRmsNorm(&enc, BufferSlice.whole(&self.prefix_latents_buf), BufferSlice.whole(&lw.input_layernorm), BufferSlice.whole(&self.normed), r1, d, cfg.rms_norm_eps);
                enc.memoryBarrier();
                const x_rot_opt: ?BufferSlice = if (self.hint8_x_rot) |*b| BufferSlice.whole(b) else null;
                const x_i8_opt: ?BufferSlice = if (self.w8a8_x_i8) |*b| BufferSlice.whole(b) else null;
                const x_sc_opt: ?BufferSlice = if (self.w8a8_x_scales) |*b| BufferSlice.whole(b) else null;
                try metal_mod.encodeLinearAny(self.photon_kernels, self.qwen38_kernels, self.int8_kernels, &enc, BufferSlice.whole(&self.normed), null, x_rot_opt, x_i8_opt, x_sc_opt, &lw.k_proj, BufferSlice.whole(&st.k_pref), r1, kv_dim, d);
                try metal_mod.encodeLinearAny(self.photon_kernels, self.qwen38_kernels, self.int8_kernels, &enc, BufferSlice.whole(&self.normed), null, x_rot_opt, x_i8_opt, x_sc_opt, &lw.v_proj, BufferSlice.whole(&st.v_pref), r1, kv_dim, d);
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
        self.chunk_fill = 0;
    }

    /// Submits a single non-final, non-tapped prefill chunk asynchronously (2-deep double-buffered
    /// command buffer pipeline) so CPU encoding overlaps with GPU execution and consecutive chunks
    /// execute back-to-back with zero CPU-GPU sync bubbles. Call `waitInFlightPrefill()` (or any
    /// synchronous decode/prefill/checkpoint method) before inspecting GPU outputs.
    pub fn prefillChunkAsync(self: *Qwen38HybridPhotonSession, tokens: []const u32) MetalRuntimeError!void {
        if (tokens.len == 0) return error.EmptyPrompt;
        if (tokens.len > self.max_batch_chunk) return error.ContextLengthExceeded;
        if (self.pos + tokens.len > self.max_seq) return error.ContextLengthExceeded;
        const can_async = (self.hcfg.recall_mode == .exact and self.num_tap_layers == 0 and !self.capture_mtp_hiddens);
        try self.runChunkInternal(tokens, false, .none, false, false, 0, null, null, can_async);
    }

    /// Macro-chunked multi-token prefill without running `lm_head` (for streaming prompt chunks
    /// with hidden-state tap ingestion). Uses 2-deep async CB overlap on non-final `.exact` chunks.
    pub fn prefillNoLogits(self: *Qwen38HybridPhotonSession, tokens: []const u32) MetalRuntimeError!void {
        if (tokens.len == 0) return error.EmptyPrompt;
        if (self.pos + tokens.len > self.max_seq) return error.ContextLengthExceeded;
        if (self.hcfg.recall_mode == .exact) {
            try self.ensureMainKvCapacity(self.pos + tokens.len, true);
        }
        errdefer self.waitInFlightPrefill() catch {};

        const can_async = (self.hcfg.recall_mode == .exact and self.num_tap_layers == 0 and !self.capture_mtp_hiddens);
        var offset: usize = 0;
        while (offset < tokens.len) {
            const take: usize = @min(self.prefill_chunk_cap, tokens.len - offset);
            const is_last = (offset + take == tokens.len);
            try self.runChunkInternal(tokens[offset .. offset + take], false, .none, false, false, 0, null, null, !is_last and can_async);
            offset += take;
        }
    }

    /// Macro-chunked multi-token prefill (up to `max_batch_chunk = 1024` tokens per pass using
    /// 2-deep double-buffered async CB submission on non-final `.exact` chunks).
    /// Returns borrowed FP32 logits `[vocab_size]` for the final prompt token.
    pub fn prefill(self: *Qwen38HybridPhotonSession, tokens: []const u32) MetalRuntimeError![]const f32 {
        if (tokens.len == 0) return error.EmptyPrompt;
        if (self.pos + tokens.len > self.max_seq) return error.ContextLengthExceeded;
        if (self.hcfg.recall_mode == .exact) {
            try self.ensureMainKvCapacity(self.pos + tokens.len, true);
        }
        errdefer self.waitInFlightPrefill() catch {};

        const can_async = (self.hcfg.recall_mode == .exact and self.num_tap_layers == 0 and !self.capture_mtp_hiddens);
        var offset: usize = 0;
        while (offset < tokens.len) {
            const take: usize = @min(self.prefill_chunk_cap, tokens.len - offset);
            const is_last = (offset + take == tokens.len);
            try self.runChunkInternal(tokens[offset .. offset + take], is_last, .none, false, false, 0, null, null, !is_last and can_async);
            offset += take;
        }
        return self.logits_buf.asSliceConst(f32);
    }

    pub fn prefillGreedy(self: *Qwen38HybridPhotonSession, tokens: []const u32) MetalRuntimeError!u32 {
        if (tokens.len == 0) return error.EmptyPrompt;
        if (self.pos + tokens.len > self.max_seq) return error.ContextLengthExceeded;
        if (self.hcfg.recall_mode == .exact) {
            try self.ensureMainKvCapacity(self.pos + tokens.len, true);
        }
        errdefer self.waitInFlightPrefill() catch {};

        const can_async = (self.hcfg.recall_mode == .exact and self.num_tap_layers == 0 and !self.capture_mtp_hiddens);
        var offset: usize = 0;
        while (offset < tokens.len) {
            const take: usize = @min(self.prefill_chunk_cap, tokens.len - offset);
            const is_last = (offset + take == tokens.len);
            try self.runChunkInternal(tokens[offset .. offset + take], is_last, if (is_last) .argmax else .none, false, false, 0, null, null, !is_last and can_async);
            offset += take;
        }
        return (try self.argmax_out.asSliceConst(u32))[0];
    }

    fn ensureMultimodalBuffers(self: *Qwen38HybridPhotonSession) MetalError!void {
        const max_batch = self.max_batch_chunk;
        const d = self.weights.config.hidden_size;
        if (self.mrope_pos_buf == null) {
            self.mrope_pos_buf = try self.device.allocShared(max_batch * 3 * @sizeOf(u32));
        }
        if (self.mm_embed_staging == null) {
            self.mm_embed_staging = try self.device.allocShared(max_batch * d * @sizeOf(f32));
        }
    }

    /// Prefills a sub-range `[start_token .. start_token + count)` of an expanded multimodal prompt
    /// in `max_batch_chunk` chunks (compatible with W8A8 NAX, WY-64, exact block-sparse recall,
    /// coarse SWA, and DFlash-2 tap ingestion). When `start_token + count` reaches
    /// `expanded.tokens.len`, updates `self.mrope_pos_offset` for subsequent 1D decode steps.
    pub fn prefillMultimodalRange(
        self: *Qwen38HybridPhotonSession,
        expanded: *const cpu_mod.ExpandedMultimodalPrompt,
        images: []const cpu_mod.MultimodalImageSpan,
        start_token: usize,
        count: usize,
        base_rope_pos: usize,
        compute_logits: bool,
        run_argmax: bool,
    ) MetalRuntimeError!void {
        const cfg = &self.weights.config;
        try cpu_mod.validateMultimodalPrompt(expanded, images, cfg.hidden_size, cfg.vocab_size);
        if (count == 0) return error.EmptyPrompt;
        if (start_token + count > expanded.tokens.len) return error.InvalidConfig;
        if (self.pos + count > self.max_seq) return error.ContextLengthExceeded;
        try self.ensureMultimodalBuffers();

        var offset: usize = 0;
        while (offset < count) {
            const take: usize = @min(self.prefill_chunk_cap, count - offset);
            const is_last = (offset + take == count);
            const chunk_start = start_token + offset;
            try self.runChunkInternal(
                expanded.tokens[chunk_start .. chunk_start + take],
                compute_logits and is_last,
                if (run_argmax and is_last) .argmax else .none,
                false,
                false,
                0,
                null,
                .{
                    .expanded = expanded,
                    .images = images,
                    .chunk_start = chunk_start,
                    .base_rope_pos = base_rope_pos,
                },
                false,
            );
            offset += take;
        }
        if (start_token + count == expanded.tokens.len) {
            self.mrope_pos_offset += expanded.mropePositionDelta();
        }
    }

    /// Macro-chunked multimodal prefill without running `lm_head`.
    pub fn prefillMultimodalNoLogits(
        self: *Qwen38HybridPhotonSession,
        expanded: *const cpu_mod.ExpandedMultimodalPrompt,
        images: []const cpu_mod.MultimodalImageSpan,
    ) MetalRuntimeError!void {
        const base_rope_pos = cpu_mod.effectiveRopePos(self.pos, self.mrope_pos_offset);
        try self.prefillMultimodalRange(expanded, images, 0, expanded.tokens.len, base_rope_pos, false, false);
    }

    /// Macro-chunked multimodal prefill with visual embeddings & interleaved 3D M-RoPE,
    /// returning borrowed FP32 logits `[vocab_size]` for the final prompt token.
    pub fn prefillMultimodal(
        self: *Qwen38HybridPhotonSession,
        expanded: *const cpu_mod.ExpandedMultimodalPrompt,
        images: []const cpu_mod.MultimodalImageSpan,
    ) MetalRuntimeError![]const f32 {
        const base_rope_pos = cpu_mod.effectiveRopePos(self.pos, self.mrope_pos_offset);
        try self.prefillMultimodalRange(expanded, images, 0, expanded.tokens.len, base_rope_pos, true, false);
        return self.logits_buf.asSliceConst(f32);
    }

    /// Macro-chunked multimodal prefill returning greedy argmax token ID from GPU.
    pub fn prefillMultimodalGreedy(
        self: *Qwen38HybridPhotonSession,
        expanded: *const cpu_mod.ExpandedMultimodalPrompt,
        images: []const cpu_mod.MultimodalImageSpan,
    ) MetalRuntimeError!u32 {
        const base_rope_pos = cpu_mod.effectiveRopePos(self.pos, self.mrope_pos_offset);
        try self.prefillMultimodalRange(expanded, images, 0, expanded.tokens.len, base_rope_pos, true, true);
        return (try self.argmax_out.asSliceConst(u32))[0];
    }

    pub fn decodeStep(self: *Qwen38HybridPhotonSession, token_id: u32) MetalRuntimeError![]const f32 {
        if (self.pos >= self.max_seq) return error.ContextLengthExceeded;
        const toks = [1]u32{token_id};
        try self.runChunkInternal(&toks, true, .none, false, false, 0, null, null, false);
        return self.logits_buf.asSliceConst(f32);
    }

    pub fn decodeGreedy(self: *Qwen38HybridPhotonSession, token_id: u32) MetalRuntimeError!u32 {
        if (self.pos >= self.max_seq) return error.ContextLengthExceeded;
        const toks = [1]u32{token_id};
        try self.runChunkInternal(&toks, true, .argmax, false, true, 0, null, null, false);
        return (try self.argmax_out.asSliceConst(u32))[0];
    }

    /// Single-token decode with GPU Bitonic Split-V Top-K + full-vocab `sum_exp` (and optional GPU penalties).
    /// Eliminates ~1 MB/step CPU FP32 logit scans on non-greedy single-stream decode!
    pub fn decodeTopKWithSumExp(
        self: *Qwen38HybridPhotonSession,
        token_id: u32,
        top_k: usize,
        temperature: f32,
        penalty_opt: ?VerifyPenaltySpec,
    ) MetalRuntimeError!VerifyTopKStatsResult {
        if (top_k == 0 or top_k > TOPK_SPLITV_MAX_K) return error.InvalidConfig;
        if (!std.math.isFinite(temperature) or temperature <= 0.0) return error.InvalidConfig;
        if (self.pos >= self.max_seq) return error.ContextLengthExceeded;

        try self.ensureVerifyTopKBuffersFor(1);
        const tb = &self.verify_topk_bufs.?;
        var post_op: metal_mod.PostVerifyOp = .{ .topk_stats = .{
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
                const dst = try tb.pen_base.asSliceMut(PenEntry);
                @memcpy(dst[0..pen.base_entries.len], pen.base_entries);
            }
            if (pen.draft_entries.len > 0) {
                const dst = try tb.pen_draft.asSliceMut(DraftPenEntry);
                @memcpy(dst[0..pen.draft_entries.len], pen.draft_entries);
            }
            post_op.topk_stats.apply_penalties = (pen.base_entries.len > 0 or pen.draft_entries.len > 0);
            post_op.topk_stats.num_base_pen = pen.base_entries.len;
            post_op.topk_stats.num_draft_pen = pen.draft_entries.len;
            post_op.topk_stats.rep_penalty = pen.rep_penalty;
            post_op.topk_stats.pres_penalty = pen.pres_penalty;
            post_op.topk_stats.freq_penalty = pen.freq_penalty;
        }

        const toks = [1]u32{token_id};
        try self.runChunkInternal(&toks, true, post_op, false, false, 0, null, null, false);
        return .{
            .ids = (try tb.out_ids.asSliceConst(u32))[0..top_k],
            .vals = (try tb.out_vals.asSliceConst(f32))[0..top_k],
            .flags = (try tb.out_flags.asSliceConst(u32))[0..1],
            .sum_exp = (try tb.out_sum_exp.asSliceConst(f32))[0..1],
            .logits = try self.logits_buf.asSliceConst(f32),
            .top_k = top_k,
        };
    }

    fn runChunkInternal(
        self: *Qwen38HybridPhotonSession,
        tokens: []const u32,
        compute_logits: bool,
        post_op: metal_mod.PostVerifyOp,
        all_logits: bool,
        allow_fused_argmax: bool,
        verify_row_offset: usize,
        save_gdn_inputs: ?*const metal_mod.GdnVerifySnapshot,
        mm_input: ?metal_mod.MultimodalChunkInput,
        async_submit: bool,
    ) MetalRuntimeError!void {
        const cfg = &self.weights.config;
        const seq_len = tokens.len;
        const d = cfg.hidden_size;
        if (mm_input != null) {
            try self.waitInFlightPrefill();
        }
        const tok_buf = self.curTokBuf();
        var total_ov_rows: usize = 0;
        if (mm_input) |mm| {
            total_ov_rows = try metal_mod.prepareMultimodalChunkHost(
                try tok_buf.asSliceMut(u32),
                try self.mrope_pos_buf.?.asSliceMut(u32),
                try self.mm_embed_staging.?.asSliceMut(f32),
                mm,
                seq_len,
                d,
                cfg.vocab_size,
            );
        } else {
            for (tokens) |t| {
                if (t >= cfg.vocab_size) return error.InvalidTokenId;
            }
            @memcpy((try tok_buf.asSliceMut(u32))[0..seq_len], tokens);
        }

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
        const b_chunk = self.hcfg.coarse_chunk_size;

        const is_exact = (self.hcfg.recall_mode == .exact);
        if (is_exact) {
            try self.ensureMainKvCapacity(self.pos + seq_len, true);
        }
        const first_chunk = self.pos / b_chunk;
        const last_chunk = (self.pos + seq_len - 1) / b_chunk;
        const num_active_chunks = last_chunk - first_chunk + 1;
        const refresh_first_chunk = (!is_exact and self.pos > 0 and (self.pos % b_chunk) == 0);
        const num_refresh: usize = if (is_exact) 0 else if (refresh_first_chunk) num_active_chunks else (num_active_chunks - 1);
        const first_refresh_chunk_idx: usize = if (refresh_first_chunk) first_chunk else (first_chunk + 1);
        const prefix_dst_offset_chunks: usize = if (refresh_first_chunk) 0 else 1;
        const use_macro_swa = (!is_exact and (num_active_chunks > 1 or seq_len > 1));

        const has_unified_hint8 = (self.weights.w8a8_prefill != null and self.int8_kernels != null);
        const has_w8a8_nax = (has_unified_hint8 and self.w8a8_x_i8 != null and self.int8_kernels.?.hasW8A8Nax());
        const has_pc_hint8 = if (self.weights.w8a8_prefill) |*w8p|
            (w8p.banks.len > 0 and switch (w8p.banks[0]) {
                .linear_attention => |*b| b.in_proj_bank.is_per_channel,
                .full_attention => |*b| b.qkv_bank.is_per_channel,
            })
        else
            false;
        const use_dual_fp16 = has_unified_hint8 and has_pc_hint8 and self.hint8_x_rot != null and
            seq_len >= 3 and seq_len <= Int8KernelLib.dual_fp16_max_m and
            self.int8_kernels.?.hasDualFp16Nax() and
            self.int8_kernels.?.hasDualFp16NaxAddResidual() and
            self.int8_kernels.?.hasDualFp16NaxStacked4() and
            (d % 256) == 0 and (val_dim % 256) == 0 and (q_dim % 256) == 0 and (ff % 256) == 0;
        const can_hint8_f16in_dims = has_pc_hint8 and
            ff >= @max(d, @max(val_dim, q_dim)) and (d % 16) == 0 and (val_dim % 16) == 0 and (q_dim % 16) == 0 and (ff % 16) == 0;
        const hint8_small_m_limit: usize = if (all_logits and can_hint8_f16in_dims and self.fast_kernels.hasGemvHint8PcF16InNax())
            16
        else if (has_w8a8_nax and !has_pc_hint8)
            Int8KernelLib.hint8_small_m_route_max
        else
            Int8KernelLib.hint8_small_m_max;
        const use_hint8_decode = (!use_dual_fp16 and has_unified_hint8 and self.hint8_x_rot != null and
            ((seq_len == 1 and self.int8_kernels.?.hasHint8Decode()) or
                (seq_len >= 2 and seq_len <= hint8_small_m_limit and self.int8_kernels.?.hasHint8SmallM())));
        const use_hint8_f16in = use_hint8_decode and can_hint8_f16in_dims and
            seq_len >= 2 and seq_len <= (if (self.fast_kernels.hasGemvHint8PcF16InNax()) @as(usize, 16) else @as(usize, 8));
        const use_w8a8 = (!use_dual_fp16 and !use_hint8_decode and seq_len >= 2 and has_w8a8_nax);
        const has_nax_f16 = (self.weights.precision == .i8 and self.int8_kernels != null and self.int8_kernels.?.hasNaxF16());
        const auto_nax_verify = all_logits and ((self.use_nax_verify and seq_len >= Int8KernelLib.nax_f16_min_m) or (seq_len >= 5 and d >= 512));
        const use_nax_f16 = !use_dual_fp16 and !use_w8a8 and !use_hint8_decode and has_nax_f16 and
            ((!all_logits and seq_len >= Int8KernelLib.nax_f16_min_m) or auto_nax_verify);
        const use_wy = (seq_len >= 5);
        const w8_seed = metal.int8_kernels.default_hadamard_seed;

        // If a previous ping-pong verify was accepted implicitly without calling `restoreStateTo`,
        // swap its committed alt state into `layer_states` before proceeding.
        self.commitPendingPingPongSwap();

        const use_gdn_ping_pong = (save_gdn_inputs != null and is_exact and d_k <= 128 and d_v <= 128 and seq_len <= 17 and !use_nax_f16);
        const use_dvsplit_pingpong = (use_gdn_ping_pong and d_k == 128 and d_v == 128 and ck == 4 and seq_len >= 2 and seq_len <= 17 and verify_row_offset == 0 and save_gdn_inputs.?.hasCompactReplay());
        const use_dvsplit_inplace = (!use_gdn_ping_pong and d_k == 128 and d_v == 128 and ck == 4 and (seq_len == 1 or (seq_len <= 17 and !use_nax_f16)));
        const use_dvsplit_gdn = use_dvsplit_pingpong or use_dvsplit_inplace;

        const capture_pending = self.pending_snapshot_capture;
        if (capture_pending and !use_gdn_ping_pong and self.pending_gdn_replay_count > 0) {
            try self.flushPendingGdnReplay();
        }

        const read_cap_slot: u1 = self.gdn_cap_slot;
        const write_cap_slot: u1 = read_cap_slot ^ 1;
        const fused_replay_acc: usize = if (self.pending_gdn_replay_count > 0 and
            self.pending_gdn_replay_compact and
            self.pending_gdn_replay_count <= 16 and
            use_dvsplit_gdn and
            self.hybrid_snapshot != null and
            self.hybrid_snapshot.?.gdn.hasCompactReplay())
            self.pending_gdn_replay_count
        else
            0;

        var cmd = try self.device.beginCommandBuffer();
        var cmd_owned = true;
        defer if (cmd_owned) cmd.deinit();
        if (capture_pending and !use_gdn_ping_pong and self.pending_gdn_zero) {
            var zenc = try cmd.beginComputeEncoderConcurrent();
            errdefer zenc.end();
            try self.gdn_pool.encodeZero(&zenc, self.qwen38_kernels);
            zenc.end();
            self.pending_gdn_zero = false;
        }
        if (capture_pending and !use_gdn_ping_pong) {
            if (self.hybrid_snapshot) |*snap| {
                var blit = try cmd.beginBlitEncoder();
                errdefer blit.end();
                try snap.gdn.encodeCaptureBlitsInto(&blit, &self.gdn_pool);
                if (self.hcfg.recall_mode == .coarse) {
                    for (self.layer_states, 0..) |*ls, li| {
                        if (snap.layer_to_full_idx[li]) |fi| {
                            const st = &ls.full_attention.coarse;
                            try blit.copy(&st.k_pref, 0, &snap.saved_k_pref[fi], 0, st.k_pref.logical_bytes);
                            try blit.copy(&st.v_pref, 0, &snap.saved_v_pref[fi], 0, st.v_pref.logical_bytes);
                        }
                    }
                    if (snap.saved_chunk_accum) |*sca| {
                        try blit.copy(&self.chunk_accum_gpu, 0, sca, 0, self.chunk_accum_gpu.logical_bytes);
                    }
                }
                blit.end();
            }
        }
        var enc = try cmd.beginComputeEncoderConcurrent();
        errdefer enc.end();

        if (self.pending_gdn_zero) {
            try self.gdn_pool.encodeZero(&enc, self.qwen38_kernels);
            enc.memoryBarrier();
            self.pending_gdn_zero = false;
        }

        if (self.pending_gdn_replay_count > 0) {
            if (self.hybrid_snapshot) |*snap| {
                if (fused_replay_acc > 0) {
                    // Only commit conv_state before layer 0; SSM replay fuses in-register inside dv-split GDN!
                    try snap.gdn.encodeConvCommitReplayInPlace(
                        &enc,
                        self.qwen38_kernels,
                        self.weights,
                        &self.gdn_pool,
                        fused_replay_acc,
                    );
                } else if (self.pending_gdn_replay_compact) {
                    try snap.gdn.encodeCommitCompactReplayInPlace(
                        &enc,
                        self.qwen38_kernels,
                        self.weights,
                        &self.gdn_pool,
                        self.pending_gdn_replay_count,
                        read_cap_slot,
                    );
                } else {
                    try snap.gdn.encodeReplayPendingInPlace(
                        &enc,
                        self.qwen38_kernels,
                        self.weights,
                        &self.gdn_pool,
                        self.pending_gdn_replay_count,
                    );
                }
            }
        }

        // 1. Embedding lookup (+ visual embedding injection) + batched GPU coarse chunk means + trailing accumulator update
        if (mm_input) |mm| {
            try metal_mod.encodeMultimodalChunkEmbeddings(
                self.photon_kernels,
                self.qwen38_kernels,
                &enc,
                tok_buf,
                self.weights,
                &self.mm_embed_staging.?,
                &self.hidden_a,
                mm,
                seq_len,
                total_ov_rows,
            );
        } else {
            try metal_mod.encodeEmbedLookupAny(
                self.photon_kernels,
                self.qwen38_kernels,
                &enc,
                BufferSlice.whole(tok_buf),
                self.weights,
                BufferSlice.whole(&self.hidden_a),
                seq_len,
            );
            enc.memoryBarrier();
        }

        if (!is_exact) {
            if (num_refresh == 0) {
                try self.qwen38_kernels.encodeChunkAccumAdd(&enc, BufferSlice.whole(&self.hidden_a), BufferSlice.whole(&self.chunk_accum_gpu), seq_len, d, false);
                enc.memoryBarrier();
            } else {
                try self.qwen38_kernels.encodeChunkMeansBatch(
                    &enc,
                    BufferSlice.whole(&self.hidden_a),
                    BufferSlice.whole(&self.chunk_accum_gpu),
                    BufferSlice.whole(&self.macro_chunk_means_buf),
                    seq_len,
                    d,
                    b_chunk,
                    self.pos,
                    self.chunk_fill,
                    num_refresh,
                    refresh_first_chunk,
                );
                enc.memoryBarrier();

                // 2. Run compact enc[2] + Context Converter U on ALL `num_refresh` coarse chunks in ONE batched pass!
                const enc_use_nax = use_nax_f16 and num_refresh >= Int8KernelLib.nax_f16_min_m and self.coarse_weights.enc_proj == .i8;
                if (enc_use_nax) {
                    try self.photon_kernels.encodeRmsNormToF16(&enc, BufferSlice.whole(&self.macro_chunk_means_buf), BufferSlice.whole(&self.coarse_weights.enc_norm), BufferSlice.whole(&self.normed_f16), num_refresh, d, cfg.rms_norm_eps);
                } else {
                    try self.photon_kernels.encodeRmsNorm(&enc, BufferSlice.whole(&self.macro_chunk_means_buf), BufferSlice.whole(&self.coarse_weights.enc_norm), BufferSlice.whole(&self.normed), num_refresh, d, cfg.rms_norm_eps);
                }
                enc.memoryBarrier();
                const enc_nf16: ?BufferSlice = if (enc_use_nax) BufferSlice.whole(&self.normed_f16) else null;
                try metal_mod.encodeLinearDispatch(
                    self.photon_kernels,
                    self.qwen38_kernels,
                    self.int8_kernels,
                    &enc,
                    BufferSlice.whole(&self.normed),
                    enc_nf16,
                    &self.coarse_weights.enc_proj,
                    BufferSlice.whole(&self.sub_out),
                    num_refresh,
                    d,
                    d,
                );
                enc.memoryBarrier();
                try self.photon_kernels.encodeResidualAdd(&enc, BufferSlice.whole(&self.macro_chunk_means_buf), BufferSlice.whole(&self.sub_out), BufferSlice.whole(&self.hidden_b), num_refresh * d);
                enc.memoryBarrier();

                switch (self.coarse_weights.converter_w) {
                    .f32 => |*buf| {
                        try self.photon_kernels.encodeConverterProj(
                            &enc,
                            BufferSlice.whole(&self.hidden_b),
                            BufferSlice.whole(buf),
                            BufferSlice.whole(&self.coarse_weights.converter_b),
                            BufferSlice.whole(&self.macro_prefix_latents_buf),
                            num_refresh,
                            d,
                            r1,
                            d,
                        );
                    },
                    .i8 => |*qw| {
                        const ik = self.int8_kernels orelse return error.Metal4Unavailable;
                        if (use_nax_f16 and num_refresh >= Int8KernelLib.nax_f16_min_m) {
                            try ik.encodeCastF32ToF16(&enc, BufferSlice.whole(&self.hidden_b), BufferSlice.whole(&self.normed_f16), num_refresh * d);
                            enc.memoryBarrier();
                            try ik.encodeMatmulNaxPerRowF16(
                                &enc,
                                BufferSlice.whole(&self.normed_f16),
                                qw.weightsSlice(),
                                qw.scalesSlice(),
                                BufferSlice.whole(&self.coarse_weights.converter_b),
                                BufferSlice.whole(&self.macro_prefix_latents_buf),
                                num_refresh,
                                r1 * d,
                                d,
                            );
                        } else {
                            try ik.encodeLinearPerRow(
                                &enc,
                                BufferSlice.whole(&self.hidden_b),
                                qw.weightsSlice(),
                                qw.scalesSlice(),
                                BufferSlice.whole(&self.coarse_weights.converter_b),
                                BufferSlice.whole(&self.macro_prefix_latents_buf),
                                num_refresh,
                                r1 * d,
                                d,
                            );
                        }
                    },
                }
                enc.memoryBarrier();
            }
        }

        const cur_in = BufferSlice.whole(&self.hidden_a);
        const cur_out = BufferSlice.whole(&self.hidden_b);
        var deferred_mlp_res: bool = false;

        for (0..cfg.num_hidden_layers) |li| {
            const defer_next_mlp_res = (use_w8a8 and is_exact and seq_len >= 64 and
                li + 1 < cfg.num_hidden_layers and !self.isTapLayer(li));
            switch (self.weights.layers[li]) {
                .linear_attention => |*w| {
                    const st = &self.layer_states[li].linear_attention;
                    const qkv_dst = if (save_gdn_inputs) |sn|
                        BufferSlice.at(&sn.saved_qkv[sn.layer_to_lin_idx[li].?], @as(u64, @intCast(verify_row_offset * conv_dim * @sizeOf(f32))))
                    else
                        BufferSlice.whole(&self.qkv_buf);
                    const a_dst = if (save_gdn_inputs) |sn|
                        BufferSlice.at(&sn.saved_a[sn.layer_to_lin_idx[li].?], @as(u64, @intCast(verify_row_offset * hv * @sizeOf(f32))))
                    else
                        BufferSlice.whole(&self.a_buf);
                    const b_dst = if (save_gdn_inputs) |sn|
                        BufferSlice.at(&sn.saved_b[sn.layer_to_lin_idx[li].?], @as(u64, @intCast(verify_row_offset * hv * @sizeOf(f32))))
                    else
                        BufferSlice.whole(&self.b_buf);

                    const nf16: ?BufferSlice = if (use_nax_f16) BufferSlice.whole(&self.normed_f16) else null;
                    if (use_dual_fp16) {
                        const ik = self.int8_kernels.?;
                        const bank = &self.weights.w8a8_prefill.?.banks[li].linear_attention;
                        const x_dual = BufferSlice.whole(&self.ffn_f16);
                        try ik.encodeRmsNormRotateHint8DualFp16(&enc, cur_in, BufferSlice.whole(&w.input_layernorm), x_dual, seq_len, d, cfg.rms_norm_eps, w8_seed);
                        enc.memoryBarrier();
                        try ik.encodeMatmulI8DualFp16PcStacked4(&enc, x_dual, BufferSlice.whole(&bank.in_proj_bank.weights), BufferSlice.whole(&bank.in_proj_bank.scales), qkv_dst, BufferSlice.whole(&self.z_buf), a_dst, b_dst, seq_len, d, bank.in_proj_bank.num_slices, bank.in_proj_bank.slice_rows, bank.in_proj_bank.scale_elem_offsets, false);
                    } else if (use_hint8_decode) {
                        const ik = self.int8_kernels.?;
                        const bank = &self.weights.w8a8_prefill.?.banks[li].linear_attention;
                        const x_rot = BufferSlice.whole(&self.hint8_x_rot.?);
                        try ik.encodeRmsNormRotateHint8B256(&enc, cur_in, BufferSlice.whole(&w.input_layernorm), x_rot, seq_len, d, cfg.rms_norm_eps, w8_seed);
                        enc.memoryBarrier();
                        if (use_hint8_f16in and bank.in_proj_bank.is_per_channel) {
                            const x_f16 = BufferSlice.whole(&self.ffn_f16);
                            try ik.encodeCastF32ToF16(&enc, x_rot, x_f16, seq_len * d);
                            enc.memoryBarrier();
                            try self.fast_kernels.encodeGemvHint8PcF16InStacked4(&enc, x_f16, BufferSlice.whole(&bank.in_proj_bank.weights), BufferSlice.whole(&bank.in_proj_bank.scales), qkv_dst, BufferSlice.whole(&self.z_buf), a_dst, b_dst, seq_len, d, bank.in_proj_bank.num_slices, bank.in_proj_bank.slice_rows, bank.in_proj_bank.scale_elem_offsets);
                        } else {
                            try metal_mod.encodeGdnInStacked(ik, &enc, x_rot, &bank.in_proj_bank, qkv_dst, BufferSlice.whole(&self.z_buf), a_dst, b_dst, seq_len);
                        }
                    } else if (use_w8a8) {
                        const ik = self.int8_kernels.?;
                        const w8 = &self.weights.w8a8_prefill.?.layers[li].linear_attention;
                        const bank = &self.weights.w8a8_prefill.?.banks[li].linear_attention;
                        const x_i8 = BufferSlice.whole(&self.w8a8_x_i8.?);
                        const x_sc = BufferSlice.whole(&self.w8a8_x_scales.?);
                        if (deferred_mlp_res) {
                            if (bank.in_proj_bank.is_per_channel) {
                                try ik.encodeResidualAddRmsNormFwhtI8Pc(&enc, cur_out, BufferSlice.whole(&self.sub_out), BufferSlice.whole(&w.input_layernorm), cur_in, x_i8, x_sc, seq_len, d, cfg.rms_norm_eps, w8_seed);
                            } else {
                                try ik.encodeResidualAddRmsNormFwhtI8B256(&enc, cur_out, BufferSlice.whole(&self.sub_out), BufferSlice.whole(&w.input_layernorm), cur_in, x_i8, x_sc, seq_len, d, cfg.rms_norm_eps, w8_seed);
                            }
                            deferred_mlp_res = false;
                        } else if (bank.in_proj_bank.is_per_channel) {
                            try ik.encodeRmsNormFwhtQuantizeI8Pc(&enc, cur_in, BufferSlice.whole(&w.input_layernorm), x_i8, x_sc, seq_len, d, cfg.rms_norm_eps, w8_seed);
                        } else {
                            try ik.encodeRmsNormFwhtQuantizeI8B256(&enc, cur_in, BufferSlice.whole(&w.input_layernorm), x_i8, x_sc, seq_len, d, cfg.rms_norm_eps, w8_seed);
                        }
                        enc.memoryBarrier();
                        if (ik.hasW8A8Stacked()) {
                            try self.encodeW8A8PcStacked4OrSingleRead(ik, &enc, x_i8, x_sc, &bank.in_proj_bank, qkv_dst, BufferSlice.whole(&self.z_buf), a_dst, b_dst, seq_len);
                        } else if (bank.in_proj_bank.is_per_channel) {
                            try ik.encodeMatmulI8W8A8Pc(&enc, x_i8, x_sc, w8.in_proj_qkv.weightsSlice(), w8.in_proj_qkv.scalesSlice(), null, qkv_dst, seq_len, conv_dim, d);
                            try ik.encodeMatmulI8W8A8Pc(&enc, x_i8, x_sc, w8.in_proj_z.weightsSlice(), w8.in_proj_z.scalesSlice(), null, BufferSlice.whole(&self.z_buf), seq_len, val_dim, d);
                            try ik.encodeMatmulI8W8A8Pc(&enc, x_i8, x_sc, w8.in_proj_a.weightsSlice(), w8.in_proj_a.scalesSlice(), null, a_dst, seq_len, hv, d);
                            try ik.encodeMatmulI8W8A8Pc(&enc, x_i8, x_sc, w8.in_proj_b.weightsSlice(), w8.in_proj_b.scalesSlice(), null, b_dst, seq_len, hv, d);
                        } else {
                            try ik.encodeMatmulI8W8A8HadamardB256(&enc, x_i8, x_sc, w8.in_proj_qkv.weightsSlice(), w8.in_proj_qkv.scalesSlice(), null, qkv_dst, seq_len, conv_dim, d);
                            try ik.encodeMatmulI8W8A8HadamardB256(&enc, x_i8, x_sc, w8.in_proj_z.weightsSlice(), w8.in_proj_z.scalesSlice(), null, BufferSlice.whole(&self.z_buf), seq_len, val_dim, d);
                            try ik.encodeMatmulI8W8A8HadamardB256(&enc, x_i8, x_sc, w8.in_proj_a.weightsSlice(), w8.in_proj_a.scalesSlice(), null, a_dst, seq_len, hv, d);
                            try ik.encodeMatmulI8W8A8HadamardB256(&enc, x_i8, x_sc, w8.in_proj_b.weightsSlice(), w8.in_proj_b.scalesSlice(), null, b_dst, seq_len, hv, d);
                        }
                    } else {
                        if (use_nax_f16) {
                            try self.photon_kernels.encodeRmsNormToF16(&enc, cur_in, BufferSlice.whole(&w.input_layernorm), BufferSlice.whole(&self.normed_f16), seq_len, d, cfg.rms_norm_eps);
                        } else {
                            try self.photon_kernels.encodeRmsNorm(&enc, cur_in, BufferSlice.whole(&w.input_layernorm), BufferSlice.whole(&self.normed), seq_len, d, cfg.rms_norm_eps);
                        }
                        enc.memoryBarrier();
                        try metal_mod.encodeLinearDispatch(self.photon_kernels, self.qwen38_kernels, self.int8_kernels, &enc, BufferSlice.whole(&self.normed), nf16, &w.in_proj_qkv, qkv_dst, seq_len, conv_dim, d);
                        try metal_mod.encodeLinearDispatch(self.photon_kernels, self.qwen38_kernels, self.int8_kernels, &enc, BufferSlice.whole(&self.normed), nf16, &w.in_proj_z, BufferSlice.whole(&self.z_buf), seq_len, val_dim, d);
                        try metal_mod.encodeLinearDispatch(self.photon_kernels, self.qwen38_kernels, self.int8_kernels, &enc, BufferSlice.whole(&self.normed), nf16, &w.in_proj_a, a_dst, seq_len, hv, d);
                        try metal_mod.encodeLinearDispatch(self.photon_kernels, self.qwen38_kernels, self.int8_kernels, &enc, BufferSlice.whole(&self.normed), nf16, &w.in_proj_b, b_dst, seq_len, hv, d);
                    }
                    enc.memoryBarrier();

                    var gdn_f16: ?BufferSlice = null;
                    var gdn_fused_rot: bool = false;
                    var gdn_fused_i8: bool = false;
                    if (use_dvsplit_gdn) {
                        const conv_base = self.gdn_pool.convSlice(st.lin_idx);
                        const ssm_base = self.gdn_pool.ssmSlice(st.lin_idx);
                        const rep_sk = if (fused_replay_acc > 0) self.hybrid_snapshot.?.gdn.capSkSlice(read_cap_slot, st.lin_idx) else qkv_dst;
                        const rep_delta = if (fused_replay_acc > 0) self.hybrid_snapshot.?.gdn.capDeltaSlice(read_cap_slot, st.lin_idx) else qkv_dst;
                        const rep_decay = if (fused_replay_acc > 0) self.hybrid_snapshot.?.gdn.capDecaySlice(read_cap_slot, st.lin_idx) else qkv_dst;

                        if (use_dvsplit_pingpong) {
                            const sn = save_gdn_inputs.?;
                            const lin_k = sn.layer_to_lin_idx[li].?;
                            try self.qwen38_kernels.encodeGdnConvStepMultiPingPongHd128DvSplit(
                                &enc,
                                qkv_dst,
                                BufferSlice.whole(&w.conv1d),
                                conv_base,
                                sn.pool.convSlice(lin_k),
                                a_dst,
                                b_dst,
                                BufferSlice.whole(&w.a_log),
                                BufferSlice.whole(&w.dt_bias),
                                ssm_base,
                                sn.pool.ssmSlice(lin_k),
                                BufferSlice.whole(&self.gdn_out),
                                qkv_dst,
                                sn.capSkSlice(write_cap_slot, lin_k),
                                sn.capDeltaSlice(write_cap_slot, lin_k),
                                sn.capDecaySlice(write_cap_slot, lin_k),
                                rep_sk,
                                rep_delta,
                                rep_decay,
                                seq_len,
                                hk,
                                hv,
                                fused_replay_acc,
                                1 | 2 | 4, // write_qk_conv | capture_replay | is_pingpong (qkv_dst is already sn.saved_qkv)
                            );
                        } else if (seq_len == 1) {
                            try self.qwen38_kernels.encodeGdnConvStepM1Hd128DvSplit(
                                &enc,
                                qkv_dst,
                                BufferSlice.whole(&w.conv1d),
                                conv_base,
                                conv_base,
                                a_dst,
                                b_dst,
                                BufferSlice.whole(&w.a_log),
                                BufferSlice.whole(&w.dt_bias),
                                ssm_base,
                                BufferSlice.whole(&self.gdn_out),
                                rep_sk,
                                rep_delta,
                                rep_decay,
                                hk,
                                hv,
                                fused_replay_acc,
                                false, // update q/k conv_state concurrently after barrier (zero race!)
                            );
                        } else {
                            try self.qwen38_kernels.encodeGdnConvStepMultiPingPongHd128DvSplit(
                                &enc,
                                qkv_dst,
                                BufferSlice.whole(&w.conv1d),
                                conv_base,
                                conv_base,
                                a_dst,
                                b_dst,
                                BufferSlice.whole(&w.a_log),
                                BufferSlice.whole(&w.dt_bias),
                                ssm_base,
                                ssm_base,
                                BufferSlice.whole(&self.gdn_out),
                                qkv_dst,
                                qkv_dst,
                                qkv_dst,
                                qkv_dst,
                                rep_sk,
                                rep_delta,
                                rep_decay,
                                seq_len,
                                hk,
                                hv,
                                fused_replay_acc,
                                0, // in-place: q/k conv_state committed concurrently after barrier
                            );
                        }
                        enc.memoryBarrier();

                        if (use_dvsplit_inplace) {
                            try self.qwen38_kernels.encodeGdnConvCommitReplay(&enc, qkv_dst, conv_base, conv_base, seq_len, conv_dim, ck, 2 * hk * 128);
                        }
                        if ((use_hint8_decode or use_dual_fp16) and (val_dim % 256) == 0) {
                            try self.qwen38_kernels.encodeGdnNormGateFwhtF32(
                                &enc,
                                BufferSlice.whole(&self.gdn_out),
                                BufferSlice.whole(&self.z_buf),
                                BufferSlice.whole(&w.norm_weight),
                                BufferSlice.whole(&self.hint8_x_rot.?),
                                seq_len,
                                hv,
                                cfg.rms_norm_eps,
                                w8_seed,
                                0,
                            );
                            gdn_fused_rot = true;
                        } else if (use_w8a8 and self.weights.w8a8_prefill.?.layers[li].linear_attention.out_proj.is_per_channel and (val_dim % 256) == 0 and (val_dim / 256) <= 32) {
                            const w8_o_seed = self.weights.w8a8_prefill.?.layers[li].linear_attention.out_proj.seed;
                            try self.qwen38_kernels.encodeGdnNormGateFwhtI8Pc(
                                &enc,
                                BufferSlice.whole(&self.gdn_out),
                                BufferSlice.whole(&self.z_buf),
                                BufferSlice.whole(&w.norm_weight),
                                BufferSlice.whole(&self.w8a8_x_i8.?),
                                BufferSlice.whole(&self.w8a8_x_scales.?),
                                seq_len,
                                hv,
                                cfg.rms_norm_eps,
                                w8_o_seed,
                                0,
                            );
                            gdn_fused_i8 = true;
                        } else {
                            try self.qwen38_kernels.encodeGdnNormGateF32(
                                &enc,
                                BufferSlice.whole(&self.gdn_out),
                                BufferSlice.whole(&self.z_buf),
                                BufferSlice.whole(&w.norm_weight),
                                BufferSlice.whole(&self.gdn_out),
                                seq_len,
                                hv,
                                cfg.rms_norm_eps,
                                0,
                            );
                        }
                        enc.memoryBarrier();
                        if (use_nax_f16 and !gdn_fused_rot and !gdn_fused_i8) {
                            try self.int8_kernels.?.encodeCastF32ToF16(&enc, BufferSlice.whole(&self.gdn_out), BufferSlice.whole(&self.gdn_out_f16), seq_len * val_dim);
                            enc.memoryBarrier();
                            gdn_f16 = BufferSlice.whole(&self.gdn_out_f16);
                        }
                    } else if (use_gdn_ping_pong) {
                        const sn = save_gdn_inputs.?;
                        const lin_k = sn.layer_to_lin_idx[li].?;
                        try self.qwen38_kernels.encodeGdnConv1dSiluOut(&enc, qkv_dst, BufferSlice.whole(&w.conv1d), self.gdn_pool.convSlice(st.lin_idx), sn.pool.convSlice(lin_k), BufferSlice.whole(&self.qkv_conv_buf), seq_len, conv_dim, ck);
                        enc.memoryBarrier();
                        try self.qwen38_kernels.encodeGdnPrefillWyPingPong(&enc, BufferSlice.whole(&self.qkv_conv_buf), BufferSlice.whole(&self.z_buf), a_dst, b_dst, BufferSlice.whole(&w.a_log), BufferSlice.whole(&w.dt_bias), BufferSlice.whole(&w.norm_weight), self.gdn_pool.ssmSlice(st.lin_idx), sn.pool.ssmSlice(lin_k), BufferSlice.whole(&self.gdn_out), seq_len, hk, hv, d_k, d_v, cfg.rms_norm_eps);
                        enc.memoryBarrier();
                    } else {
                        try self.qwen38_kernels.encodeGdnConv1dSilu(&enc, qkv_dst, BufferSlice.whole(&w.conv1d), self.gdn_pool.convSlice(st.lin_idx), BufferSlice.whole(&self.qkv_conv_buf), seq_len, conv_dim, ck);
                        enc.memoryBarrier();

                        // Gated DeltaNet WY-64 (seq_len >= 64, d_k=d_v=128) / WY-16 / recurrent step + fused FP16 out!
                        const use_wy64 = (use_wy and seq_len >= 64 and d_k == 128 and d_v == 128);
                        if (use_wy64 and use_nax_f16) {
                            try self.fast_kernels.encodeGdnPrefillWy64Hd128F16Out(&enc, BufferSlice.whole(&self.qkv_conv_buf), BufferSlice.whole(&self.z_buf), a_dst, b_dst, BufferSlice.whole(&w.a_log), BufferSlice.whole(&w.dt_bias), BufferSlice.whole(&w.norm_weight), self.gdn_pool.ssmSlice(st.lin_idx), BufferSlice.whole(&self.gdn_out_f16), seq_len, hk, hv, cfg.rms_norm_eps);
                            enc.memoryBarrier();
                            gdn_f16 = BufferSlice.whole(&self.gdn_out_f16);
                        } else if (use_wy64) {
                            try self.fast_kernels.encodeGdnPrefillWy64Hd128F32(&enc, BufferSlice.whole(&self.qkv_conv_buf), BufferSlice.whole(&self.z_buf), a_dst, b_dst, BufferSlice.whole(&w.a_log), BufferSlice.whole(&w.dt_bias), BufferSlice.whole(&w.norm_weight), self.gdn_pool.ssmSlice(st.lin_idx), BufferSlice.whole(&self.gdn_out), seq_len, hk, hv, cfg.rms_norm_eps);
                            enc.memoryBarrier();
                        } else if (use_nax_f16 and use_wy and seq_len > 1 and d_k <= 128 and d_v <= 128) {
                            try self.qwen38_kernels.encodeGdnPrefillWyToF16(&enc, BufferSlice.whole(&self.qkv_conv_buf), BufferSlice.whole(&self.z_buf), a_dst, b_dst, BufferSlice.whole(&w.a_log), BufferSlice.whole(&w.dt_bias), BufferSlice.whole(&w.norm_weight), self.gdn_pool.ssmSlice(st.lin_idx), BufferSlice.whole(&self.gdn_out_f16), seq_len, hk, hv, d_k, d_v, cfg.rms_norm_eps);
                            enc.memoryBarrier();
                            gdn_f16 = BufferSlice.whole(&self.gdn_out_f16);
                        } else {
                            try self.qwen38_kernels.encodeGdnStepOrPrefill(&enc, BufferSlice.whole(&self.qkv_conv_buf), BufferSlice.whole(&self.z_buf), a_dst, b_dst, BufferSlice.whole(&w.a_log), BufferSlice.whole(&w.dt_bias), BufferSlice.whole(&w.norm_weight), self.gdn_pool.ssmSlice(st.lin_idx), BufferSlice.whole(&self.gdn_out), seq_len, hk, hv, d_k, d_v, cfg.rms_norm_eps, use_wy);
                            enc.memoryBarrier();
                            if (use_nax_f16) {
                                try self.int8_kernels.?.encodeCastF32ToF16(&enc, BufferSlice.whole(&self.gdn_out), BufferSlice.whole(&self.gdn_out_f16), seq_len * val_dim);
                                enc.memoryBarrier();
                                gdn_f16 = BufferSlice.whole(&self.gdn_out_f16);
                            }
                        }
                    }

                    if (use_dual_fp16) {
                        const ik = self.int8_kernels.?;
                        const bank = &self.weights.w8a8_prefill.?.banks[li].linear_attention;
                        const x_dual = BufferSlice.whole(&self.ffn_f16);
                        if (gdn_fused_rot) {
                            try ik.encodePackDualFp16(&enc, BufferSlice.whole(&self.hint8_x_rot.?), x_dual, seq_len, val_dim);
                        } else {
                            try ik.encodeRotateHint8DualFp16(&enc, BufferSlice.whole(&self.gdn_out), x_dual, seq_len, val_dim, w8_seed);
                        }
                        enc.memoryBarrier();
                        try ik.encodeMatmulI8DualFp16PcAddResidual(&enc, x_dual, bank.out_proj.weightsSlice(), bank.out_proj.scalesSlice(), null, cur_in, cur_out, seq_len, d, val_dim);
                        enc.memoryBarrier();
                        try self.encodeDualFp16Hint8PcMlp(ik, &enc, cur_out, BufferSlice.whole(&w.post_attention_layernorm), &bank.mlp_gate_up_bank, &bank.mlp_down, cur_in, seq_len, d, ff, cfg.rms_norm_eps, w8_seed);
                    } else if (use_hint8_decode) {
                        const ik = self.int8_kernels.?;
                        const bank = &self.weights.w8a8_prefill.?.banks[li].linear_attention;
                        const x_rot = BufferSlice.whole(&self.hint8_x_rot.?);
                        if (!gdn_fused_rot) {
                            try ik.encodeRotateHint8B256(&enc, BufferSlice.whole(&self.gdn_out), x_rot, seq_len, val_dim, w8_seed);
                            enc.memoryBarrier();
                        }
                        if (use_hint8_f16in and bank.out_proj.is_per_channel) {
                            const x_f16 = BufferSlice.whole(&self.ffn_f16);
                            try ik.encodeCastF32ToF16(&enc, x_rot, x_f16, seq_len * val_dim);
                            enc.memoryBarrier();
                            try self.fast_kernels.encodeGemvHint8PcF16InAddResidual(&enc, x_f16, bank.out_proj.weightsSlice(), bank.out_proj.scalesSlice(), cur_in, cur_out, seq_len, d, val_dim);
                        } else if (bank.out_proj.is_per_channel) {
                            try ik.encodeGemvHint8PcPreRotatedAddResidual(&enc, x_rot, bank.out_proj.weightsSlice(), bank.out_proj.scalesSlice(), null, cur_in, cur_out, seq_len, d, val_dim);
                        } else {
                            try ik.encodeGemvHint8PreRotatedAddResidual(&enc, x_rot, bank.out_proj.weightsSlice(), bank.out_proj.scalesSlice(), null, cur_in, cur_out, seq_len, d, val_dim);
                        }
                        enc.memoryBarrier();
                        try ik.encodeRmsNormRotateHint8B256(&enc, cur_out, BufferSlice.whole(&w.post_attention_layernorm), x_rot, seq_len, d, cfg.rms_norm_eps, w8_seed);
                        enc.memoryBarrier();
                        if (use_hint8_f16in and bank.mlp_gate_up_bank.is_per_channel) {
                            const x_f16 = BufferSlice.whole(&self.ffn_f16);
                            try ik.encodeCastF32ToF16(&enc, x_rot, x_f16, seq_len * d);
                            enc.memoryBarrier();
                            try self.fast_kernels.encodeGemvHint8PcF16InSwiGluStacked(&enc, x_f16, BufferSlice.whole(&bank.mlp_gate_up_bank.weights), BufferSlice.whole(&bank.mlp_gate_up_bank.scales), BufferSlice.whole(&self.ffn_gate), seq_len, d, ff, bank.mlp_gate_up_bank.scale_elem_offsets[0], bank.mlp_gate_up_bank.scale_elem_offsets[1]);
                        } else {
                            try metal_mod.encodeGateUpSwiGluStacked(ik, &enc, x_rot, &bank.mlp_gate_up_bank, BufferSlice.whole(&self.ffn_gate), seq_len);
                        }
                        enc.memoryBarrier();
                        try ik.encodeRotateHint8B256(&enc, BufferSlice.whole(&self.ffn_gate), x_rot, seq_len, ff, w8_seed);
                        enc.memoryBarrier();
                        if (use_hint8_f16in and bank.mlp_down.is_per_channel) {
                            const x_f16 = BufferSlice.whole(&self.ffn_f16);
                            try ik.encodeCastF32ToF16(&enc, x_rot, x_f16, seq_len * ff);
                            enc.memoryBarrier();
                            try self.fast_kernels.encodeGemvHint8PcF16InAddResidual(&enc, x_f16, bank.mlp_down.weightsSlice(), bank.mlp_down.scalesSlice(), cur_out, cur_in, seq_len, d, ff);
                        } else if (bank.mlp_down.is_per_channel) {
                            try ik.encodeGemvHint8PcPreRotatedAddResidual(&enc, x_rot, bank.mlp_down.weightsSlice(), bank.mlp_down.scalesSlice(), null, cur_out, cur_in, seq_len, d, ff);
                        } else {
                            try ik.encodeGemvHint8PreRotatedAddResidual(&enc, x_rot, bank.mlp_down.weightsSlice(), bank.mlp_down.scalesSlice(), null, cur_out, cur_in, seq_len, d, ff);
                        }
                        enc.memoryBarrier();
                    } else if (use_w8a8) {
                        const ik = self.int8_kernels.?;
                        const w8 = &self.weights.w8a8_prefill.?.layers[li].linear_attention;
                        const bank = &self.weights.w8a8_prefill.?.banks[li].linear_attention;
                        const x_i8 = BufferSlice.whole(&self.w8a8_x_i8.?);
                        const x_sc = BufferSlice.whole(&self.w8a8_x_scales.?);
                        if (gdn_fused_i8) {
                            _ = try self.encodeW8A8PcMatmulOrSingleRead(ik, &enc, x_i8, x_sc, w8.out_proj.weightsSlice(), w8.out_proj.scalesSlice(), null, BufferSlice.whole(&self.sub_out), seq_len, d, val_dim);
                        } else if (w8.out_proj.is_per_channel and self.useSingleReadW8A8Pc(seq_len, d, val_dim)) {
                            try ik.encodeFwhtQuantizeI8Pc(&enc, BufferSlice.whole(&self.gdn_out), x_i8, x_sc, seq_len, val_dim, w8.out_proj.seed);
                            enc.memoryBarrier();
                            try self.fast_kernels.encodeMatmulI8W8A8PcSingleRead(&enc, x_i8, x_sc, w8.out_proj.weightsSlice(), w8.out_proj.scalesSlice(), null, BufferSlice.whole(&self.sub_out), seq_len, d, val_dim);
                        } else {
                            try ik.dispatchMatmulI8W8A8Hadamard(&enc, BufferSlice.whole(&self.gdn_out), x_i8, x_sc, &w8.out_proj, null, BufferSlice.whole(&self.sub_out), seq_len);
                        }
                        enc.memoryBarrier();
                        if (bank.mlp_gate_up_bank.is_per_channel) {
                            try ik.encodeResidualAddRmsNormFwhtI8Pc(&enc, cur_in, BufferSlice.whole(&self.sub_out), BufferSlice.whole(&w.post_attention_layernorm), cur_out, x_i8, x_sc, seq_len, d, cfg.rms_norm_eps, w8_seed);
                        } else {
                            try ik.encodeResidualAddRmsNormFwhtI8B256(&enc, cur_in, BufferSlice.whole(&self.sub_out), BufferSlice.whole(&w.post_attention_layernorm), cur_out, x_i8, x_sc, seq_len, d, cfg.rms_norm_eps, w8_seed);
                        }
                        enc.memoryBarrier();
                        if (ik.hasW8A8Stacked()) {
                            try self.encodeW8A8PcStacked4OrSingleRead(ik, &enc, x_i8, x_sc, &bank.mlp_gate_up_bank, BufferSlice.whole(&self.ffn_gate), BufferSlice.whole(&self.ffn_up), null, null, seq_len);
                        } else if (bank.mlp_gate_up_bank.is_per_channel) {
                            _ = try self.encodeW8A8PcMatmulOrSingleRead(ik, &enc, x_i8, x_sc, w8.mlp_gate.weightsSlice(), w8.mlp_gate.scalesSlice(), null, BufferSlice.whole(&self.ffn_gate), seq_len, ff, d);
                            _ = try self.encodeW8A8PcMatmulOrSingleRead(ik, &enc, x_i8, x_sc, w8.mlp_up.weightsSlice(), w8.mlp_up.scalesSlice(), null, BufferSlice.whole(&self.ffn_up), seq_len, ff, d);
                        } else {
                            try ik.encodeMatmulI8W8A8HadamardB256(&enc, x_i8, x_sc, w8.mlp_gate.weightsSlice(), w8.mlp_gate.scalesSlice(), null, BufferSlice.whole(&self.ffn_gate), seq_len, ff, d);
                            try ik.encodeMatmulI8W8A8HadamardB256(&enc, x_i8, x_sc, w8.mlp_up.weightsSlice(), w8.mlp_up.scalesSlice(), null, BufferSlice.whole(&self.ffn_up), seq_len, ff, d);
                        }
                        enc.memoryBarrier();
                        if (w8.mlp_down.is_per_channel) {
                            if (seq_len <= 16 and ff >= 8192 and self.w8a8_part_amax != null) {
                                try ik.encodeSiluMulFwhtI8PcSplit(&enc, BufferSlice.whole(&self.ffn_gate), BufferSlice.whole(&self.ffn_up), BufferSlice.whole(&self.ffn_gate), BufferSlice.whole(&self.w8a8_part_amax.?), x_i8, x_sc, seq_len, ff, w8_seed);
                            } else {
                                try ik.encodeSiluMulFwhtI8Pc(&enc, BufferSlice.whole(&self.ffn_gate), BufferSlice.whole(&self.ffn_up), x_i8, x_sc, seq_len, ff, w8_seed);
                            }
                            enc.memoryBarrier();
                            if (try self.encodeW8A8PcMatmulOrSingleRead(ik, &enc, x_i8, x_sc, w8.mlp_down.weightsSlice(), w8.mlp_down.scalesSlice(), cur_out, cur_in, seq_len, d, ff)) {
                                enc.memoryBarrier();
                            } else {
                                try ik.encodeMatmulI8W8A8Pc(&enc, x_i8, x_sc, w8.mlp_down.weightsSlice(), w8.mlp_down.scalesSlice(), null, BufferSlice.whole(&self.sub_out), seq_len, d, ff);
                                enc.memoryBarrier();
                                if (defer_next_mlp_res) {
                                    deferred_mlp_res = true;
                                } else {
                                    try self.photon_kernels.encodeResidualAdd(&enc, cur_out, BufferSlice.whole(&self.sub_out), cur_in, seq_len * d);
                                    enc.memoryBarrier();
                                }
                            }
                        } else {
                            try ik.encodeSiluMulFwhtI8B256(&enc, BufferSlice.whole(&self.ffn_gate), BufferSlice.whole(&self.ffn_up), x_i8, x_sc, seq_len, ff, w8_seed);
                            enc.memoryBarrier();
                            if (seq_len < 64 and ik.hasW8A8NarrowAddResidual()) {
                                try ik.encodeMatmulI8W8A8HadamardB256NarrowAddResidual(&enc, x_i8, x_sc, w8.mlp_down.weightsSlice(), w8.mlp_down.scalesSlice(), null, cur_out, cur_in, seq_len, d, ff);
                                enc.memoryBarrier();
                            } else {
                                try ik.encodeMatmulI8W8A8HadamardB256(&enc, x_i8, x_sc, w8.mlp_down.weightsSlice(), w8.mlp_down.scalesSlice(), null, BufferSlice.whole(&self.sub_out), seq_len, d, ff);
                                enc.memoryBarrier();
                                if (defer_next_mlp_res) {
                                    deferred_mlp_res = true;
                                } else {
                                    try self.photon_kernels.encodeResidualAdd(&enc, cur_out, BufferSlice.whole(&self.sub_out), cur_in, seq_len * d);
                                    enc.memoryBarrier();
                                }
                            }
                        }
                    } else {
                        if (seq_len == 1 and w.out_proj == .i8) {
                            try metal_mod.encodeLinearAddResidualDispatch(self.photon_kernels, self.qwen38_kernels, self.int8_kernels, &enc, BufferSlice.whole(&self.gdn_out), gdn_f16, &w.out_proj, cur_in, BufferSlice.whole(&self.sub_out), cur_out, seq_len, d, val_dim);
                            enc.memoryBarrier();
                            try self.photon_kernels.encodeRmsNorm(&enc, cur_out, BufferSlice.whole(&w.post_attention_layernorm), BufferSlice.whole(&self.normed), seq_len, d, cfg.rms_norm_eps);
                            enc.memoryBarrier();
                        } else {
                            try metal_mod.encodeLinearDispatch(self.photon_kernels, self.qwen38_kernels, self.int8_kernels, &enc, BufferSlice.whole(&self.gdn_out), gdn_f16, &w.out_proj, BufferSlice.whole(&self.sub_out), seq_len, d, val_dim);
                            enc.memoryBarrier();
                            if (use_nax_f16) {
                                try self.photon_kernels.encodeResidualAddRmsNormToF16(&enc, cur_in, BufferSlice.whole(&self.sub_out), BufferSlice.whole(&w.post_attention_layernorm), cur_out, BufferSlice.whole(&self.normed_f16), seq_len, d, cfg.rms_norm_eps);
                            } else {
                                try self.photon_kernels.encodeResidualAddRmsNorm(&enc, cur_in, BufferSlice.whole(&self.sub_out), BufferSlice.whole(&w.post_attention_layernorm), cur_out, BufferSlice.whole(&self.normed), seq_len, d, cfg.rms_norm_eps);
                            }
                            enc.memoryBarrier();
                        }

                        try metal_mod.encodeSwiGluMlp(self.photon_kernels, self.qwen38_kernels, self.int8_kernels, &enc, BufferSlice.whole(&self.normed), nf16, &w.mlp_gate, &w.mlp_up, &w.mlp_down, cur_out, BufferSlice.whole(&self.ffn_gate), BufferSlice.whole(&self.ffn_up), if (use_nax_f16) BufferSlice.whole(&self.ffn_f16) else null, BufferSlice.whole(&self.sub_out), cur_in, seq_len, d, ff);
                        enc.memoryBarrier();
                    }
                },
                .full_attention => |*w| {
                    var pref_k_slice: BufferSlice = undefined;
                    var pref_v_slice: BufferSlice = undefined;

                    if (!is_exact) {
                        const st = &self.layer_states[li].full_attention.coarse;
                        // Batched coarse prefix K/V projection for all `num_refresh` chunks inside this layer!
                        pref_k_slice = if (num_refresh == 0)
                            BufferSlice.whole(&st.k_pref)
                        else blk: {
                            const pref_rows = num_refresh * r1;
                            const pref_use_nax = use_nax_f16 and pref_rows >= Int8KernelLib.nax_f16_min_m;
                            if (prefix_dst_offset_chunks > 0) {
                                try self.qwen38_kernels.encodeCopyF32(&enc, BufferSlice.whole(&st.k_pref), BufferSlice.whole(&self.macro_k_pref), r1 * kv_dim);
                                try self.qwen38_kernels.encodeCopyF32(&enc, BufferSlice.whole(&st.v_pref), BufferSlice.whole(&self.macro_v_pref), r1 * kv_dim);
                            }
                            if (pref_use_nax) {
                                try self.photon_kernels.encodeRmsNormToF16(&enc, BufferSlice.whole(&self.macro_prefix_latents_buf), BufferSlice.whole(&w.input_layernorm), BufferSlice.whole(&self.normed_f16), pref_rows, d, cfg.rms_norm_eps);
                            } else {
                                try self.photon_kernels.encodeRmsNorm(&enc, BufferSlice.whole(&self.macro_prefix_latents_buf), BufferSlice.whole(&w.input_layernorm), BufferSlice.whole(&self.normed), pref_rows, d, cfg.rms_norm_eps);
                            }
                            enc.memoryBarrier();

                            const dst_off_bytes: u64 = @intCast(prefix_dst_offset_chunks * r1 * kv_dim * @sizeOf(f32));
                            const k_pref_dst = BufferSlice.at(&self.macro_k_pref, dst_off_bytes);
                            const v_pref_dst = BufferSlice.at(&self.macro_v_pref, dst_off_bytes);
                            const p_nf16: ?BufferSlice = if (pref_use_nax) BufferSlice.whole(&self.normed_f16) else null;
                            const x_rot_opt: ?BufferSlice = if (self.hint8_x_rot) |*b| BufferSlice.whole(b) else null;
                            const x_i8_opt: ?BufferSlice = if (self.w8a8_x_i8) |*b| BufferSlice.whole(b) else null;
                            const x_sc_opt: ?BufferSlice = if (self.w8a8_x_scales) |*b| BufferSlice.whole(b) else null;
                            try metal_mod.encodeLinearAny(self.photon_kernels, self.qwen38_kernels, self.int8_kernels, &enc, BufferSlice.whole(&self.normed), p_nf16, x_rot_opt, x_i8_opt, x_sc_opt, &w.k_proj, k_pref_dst, pref_rows, kv_dim, d);
                            enc.memoryBarrier();
                            try metal_mod.encodeLinearAny(self.photon_kernels, self.qwen38_kernels, self.int8_kernels, &enc, BufferSlice.whole(&self.normed), p_nf16, x_rot_opt, x_i8_opt, x_sc_opt, &w.v_proj, v_pref_dst, pref_rows, kv_dim, d);
                            enc.memoryBarrier();

                            try self.photon_kernels.encodeRmsNorm(&enc, k_pref_dst, BufferSlice.whole(&w.k_norm), k_pref_dst, pref_rows * n_kv, hd, cfg.rms_norm_eps);
                            enc.memoryBarrier();
                            try self.qwen38_kernels.encodePartialRopeChunkedPrefixInPlace(
                                &enc,
                                k_pref_dst,
                                num_refresh,
                                r1,
                                b_chunk,
                                n_kv,
                                hd,
                                rdim,
                                first_refresh_chunk_idx,
                                cfg.rope_theta,
                            );
                            enc.memoryBarrier();

                            // Persist the LAST active chunk's prefix K/V into `st.k_pref`/`st.v_pref`!
                            const last_pref_off: u64 = @intCast((num_active_chunks - 1) * r1 * kv_dim * @sizeOf(f32));
                            try self.qwen38_kernels.encodeCopyF32(&enc, BufferSlice.at(&self.macro_k_pref, last_pref_off), BufferSlice.whole(&st.k_pref), r1 * kv_dim);
                            try self.qwen38_kernels.encodeCopyF32(&enc, BufferSlice.at(&self.macro_v_pref, last_pref_off), BufferSlice.whole(&st.v_pref), r1 * kv_dim);
                            enc.memoryBarrier();
                            break :blk BufferSlice.whole(&self.macro_k_pref);
                        };
                        pref_v_slice = if (num_refresh == 0) BufferSlice.whole(&st.v_pref) else BufferSlice.whole(&self.macro_v_pref);
                    }

                    const nf16: ?BufferSlice = if (use_nax_f16) BufferSlice.whole(&self.normed_f16) else null;
                    if (use_dual_fp16) {
                        const ik = self.int8_kernels.?;
                        const bank = &self.weights.w8a8_prefill.?.banks[li].full_attention;
                        const x_dual = BufferSlice.whole(&self.ffn_f16);
                        try ik.encodeRmsNormRotateHint8DualFp16(&enc, cur_in, BufferSlice.whole(&w.input_layernorm), x_dual, seq_len, d, cfg.rms_norm_eps, w8_seed);
                        enc.memoryBarrier();
                        const q_dst = if (cfg.attn_output_gate) BufferSlice.whole(&self.q_gate_buf) else BufferSlice.whole(&self.q_buf);
                        try ik.encodeMatmulI8DualFp16PcStacked4(&enc, x_dual, BufferSlice.whole(&bank.qkv_bank.weights), BufferSlice.whole(&bank.qkv_bank.scales), q_dst, BufferSlice.whole(&self.k_buf), BufferSlice.whole(&self.v_buf), null, seq_len, d, bank.qkv_bank.num_slices, bank.qkv_bank.slice_rows, bank.qkv_bank.scale_elem_offsets, false);
                    } else if (use_hint8_decode) {
                        const ik = self.int8_kernels.?;
                        const bank = &self.weights.w8a8_prefill.?.banks[li].full_attention;
                        const x_rot = BufferSlice.whole(&self.hint8_x_rot.?);
                        try ik.encodeRmsNormRotateHint8B256(&enc, cur_in, BufferSlice.whole(&w.input_layernorm), x_rot, seq_len, d, cfg.rms_norm_eps, w8_seed);
                        enc.memoryBarrier();
                        const q_dst = if (cfg.attn_output_gate) BufferSlice.whole(&self.q_gate_buf) else BufferSlice.whole(&self.q_buf);
                        if (use_hint8_f16in and bank.qkv_bank.is_per_channel) {
                            const x_f16 = BufferSlice.whole(&self.ffn_f16);
                            try ik.encodeCastF32ToF16(&enc, x_rot, x_f16, seq_len * d);
                            enc.memoryBarrier();
                            try self.fast_kernels.encodeGemvHint8PcF16InStacked4(&enc, x_f16, BufferSlice.whole(&bank.qkv_bank.weights), BufferSlice.whole(&bank.qkv_bank.scales), q_dst, BufferSlice.whole(&self.k_buf), BufferSlice.whole(&self.v_buf), null, seq_len, d, bank.qkv_bank.num_slices, bank.qkv_bank.slice_rows, bank.qkv_bank.scale_elem_offsets);
                        } else {
                            try metal_mod.encodeQkvStacked(ik, &enc, x_rot, &bank.qkv_bank, q_dst, BufferSlice.whole(&self.k_buf), BufferSlice.whole(&self.v_buf), seq_len);
                        }
                    } else if (use_w8a8) {
                        const ik = self.int8_kernels.?;
                        const w8 = &self.weights.w8a8_prefill.?.layers[li].full_attention;
                        const bank = &self.weights.w8a8_prefill.?.banks[li].full_attention;
                        const x_i8 = BufferSlice.whole(&self.w8a8_x_i8.?);
                        const x_sc = BufferSlice.whole(&self.w8a8_x_scales.?);
                        if (deferred_mlp_res) {
                            if (bank.qkv_bank.is_per_channel) {
                                try ik.encodeResidualAddRmsNormFwhtI8Pc(&enc, cur_out, BufferSlice.whole(&self.sub_out), BufferSlice.whole(&w.input_layernorm), cur_in, x_i8, x_sc, seq_len, d, cfg.rms_norm_eps, w8_seed);
                            } else {
                                try ik.encodeResidualAddRmsNormFwhtI8B256(&enc, cur_out, BufferSlice.whole(&self.sub_out), BufferSlice.whole(&w.input_layernorm), cur_in, x_i8, x_sc, seq_len, d, cfg.rms_norm_eps, w8_seed);
                            }
                            deferred_mlp_res = false;
                        } else if (bank.qkv_bank.is_per_channel) {
                            try ik.encodeRmsNormFwhtQuantizeI8Pc(&enc, cur_in, BufferSlice.whole(&w.input_layernorm), x_i8, x_sc, seq_len, d, cfg.rms_norm_eps, w8_seed);
                        } else {
                            try ik.encodeRmsNormFwhtQuantizeI8B256(&enc, cur_in, BufferSlice.whole(&w.input_layernorm), x_i8, x_sc, seq_len, d, cfg.rms_norm_eps, w8_seed);
                        }
                        enc.memoryBarrier();
                        const q_dst = if (cfg.attn_output_gate) BufferSlice.whole(&self.q_gate_buf) else BufferSlice.whole(&self.q_buf);
                        if (ik.hasW8A8Stacked()) {
                            try self.encodeW8A8PcStacked4OrSingleRead(ik, &enc, x_i8, x_sc, &bank.qkv_bank, q_dst, BufferSlice.whole(&self.k_buf), BufferSlice.whole(&self.v_buf), null, seq_len);
                        } else if (bank.qkv_bank.is_per_channel) {
                            const q_out_dim = if (cfg.attn_output_gate) q_proj_out else q_dim;
                            try ik.encodeMatmulI8W8A8Pc(&enc, x_i8, x_sc, w8.q_proj.weightsSlice(), w8.q_proj.scalesSlice(), null, q_dst, seq_len, q_out_dim, d);
                            try ik.encodeMatmulI8W8A8Pc(&enc, x_i8, x_sc, w8.k_proj.weightsSlice(), w8.k_proj.scalesSlice(), null, BufferSlice.whole(&self.k_buf), seq_len, kv_dim, d);
                            try ik.encodeMatmulI8W8A8Pc(&enc, x_i8, x_sc, w8.v_proj.weightsSlice(), w8.v_proj.scalesSlice(), null, BufferSlice.whole(&self.v_buf), seq_len, kv_dim, d);
                        } else {
                            const q_out_dim = if (cfg.attn_output_gate) q_proj_out else q_dim;
                            try ik.encodeMatmulI8W8A8HadamardB256(&enc, x_i8, x_sc, w8.q_proj.weightsSlice(), w8.q_proj.scalesSlice(), null, q_dst, seq_len, q_out_dim, d);
                            try ik.encodeMatmulI8W8A8HadamardB256(&enc, x_i8, x_sc, w8.k_proj.weightsSlice(), w8.k_proj.scalesSlice(), null, BufferSlice.whole(&self.k_buf), seq_len, kv_dim, d);
                            try ik.encodeMatmulI8W8A8HadamardB256(&enc, x_i8, x_sc, w8.v_proj.weightsSlice(), w8.v_proj.scalesSlice(), null, BufferSlice.whole(&self.v_buf), seq_len, kv_dim, d);
                        }
                    } else {
                        if (use_nax_f16) {
                            try self.photon_kernels.encodeRmsNormToF16(&enc, cur_in, BufferSlice.whole(&w.input_layernorm), BufferSlice.whole(&self.normed_f16), seq_len, d, cfg.rms_norm_eps);
                        } else {
                            try self.photon_kernels.encodeRmsNorm(&enc, cur_in, BufferSlice.whole(&w.input_layernorm), BufferSlice.whole(&self.normed), seq_len, d, cfg.rms_norm_eps);
                        }
                        enc.memoryBarrier();
                        if (cfg.attn_output_gate) {
                            try metal_mod.encodeLinearDispatch(self.photon_kernels, self.qwen38_kernels, self.int8_kernels, &enc, BufferSlice.whole(&self.normed), nf16, &w.q_proj, BufferSlice.whole(&self.q_gate_buf), seq_len, q_proj_out, d);
                        } else {
                            try metal_mod.encodeLinearDispatch(self.photon_kernels, self.qwen38_kernels, self.int8_kernels, &enc, BufferSlice.whole(&self.normed), nf16, &w.q_proj, BufferSlice.whole(&self.q_buf), seq_len, q_dim, d);
                        }
                        try metal_mod.encodeLinearDispatch(self.photon_kernels, self.qwen38_kernels, self.int8_kernels, &enc, BufferSlice.whole(&self.normed), nf16, &w.k_proj, BufferSlice.whole(&self.k_buf), seq_len, kv_dim, d);
                        try metal_mod.encodeLinearDispatch(self.photon_kernels, self.qwen38_kernels, self.int8_kernels, &enc, BufferSlice.whole(&self.normed), nf16, &w.v_proj, BufferSlice.whole(&self.v_buf), seq_len, kv_dim, d);
                    }
                    enc.memoryBarrier();

                    const fused_exact_i8_prep = (mm_input == null and is_exact and hd <= 256 and self.layer_states[li].full_attention.exact.format == .i8);
                    const kv_len_pre = self.pos + seq_len;
                    const use_prefill_sdpa_pre = (seq_len >= 8) or (all_logits and seq_len >= 4 and kv_len_pre > 256);
                    const dense_exact_pre = is_exact and (self.hcfg.recall_top_k >= DEFAULT_RECALL_TOP_K) and
                        (self.hcfg.exact_dense_max_tokens > 0) and
                        (kv_len_pre <= self.hcfg.exact_dense_max_tokens);
                    const gqa_f = if (n_kv > 0) n_heads / n_kv else 0;
                    const qf16_padded_rows = if (gqa_f > 0) std.mem.alignForward(usize, seq_len * gqa_f, 64) else 0;
                    const qf16_fits = (n_kv * qf16_padded_rows * hd <= self.max_batch_chunk * q_dim);
                    const can_bn32_nax_i8 = fused_exact_i8_prep and dense_exact_pre and hd == 256 and gqa_f > 0 and (n_heads % n_kv) == 0 and qf16_fits and self.fast_kernels.hasDenseSdpaHd256Bn32NaxI8();
                    const use_bn32_m1_nax_i8 = can_bn32_nax_i8 and seq_len == 1 and gqa_f <= 16 and kv_len_pre >= 1024;
                    const use_bn32_multi_nax_i8 = false;
                    const use_gqa_f16_nax_i8 = use_bn32_m1_nax_i8 or use_bn32_multi_nax_i8;
                    _ = use_prefill_sdpa_pre;

                    if (fused_exact_i8_prep) {
                        const st = &self.layer_states[li].full_attention.exact;
                        const base_pos = cpu_mod.effectiveRopePos(self.pos, self.mrope_pos_offset);
                        const q_src = if (cfg.attn_output_gate) BufferSlice.whole(&self.q_gate_buf) else BufferSlice.whole(&self.q_buf);
                        if (use_gqa_f16_nax_i8) {
                            try self.qwen38_kernels.encodeFullQPrepGqaF16(
                                &enc,
                                q_src,
                                BufferSlice.whole(&w.q_norm),
                                BufferSlice.whole(&self.attn_out_f16),
                                BufferSlice.whole(&self.gate_buf),
                                seq_len,
                                n_heads,
                                n_kv,
                                hd,
                                rdim,
                                base_pos,
                                cfg.attn_output_gate,
                                cfg.rms_norm_eps,
                                cfg.rope_theta,
                                cfg.rope_yarn_factor,
                                cfg.rope_yarn_orig_max_pos,
                                cfg.rope_yarn_beta_fast,
                                cfg.rope_yarn_beta_slow,
                            );
                        } else {
                            try self.qwen38_kernels.encodeFullQPrep(
                                &enc,
                                q_src,
                                BufferSlice.whole(&w.q_norm),
                                BufferSlice.whole(&self.q_buf),
                                BufferSlice.whole(&self.gate_buf),
                                seq_len,
                                n_heads,
                                hd,
                                rdim,
                                base_pos,
                                cfg.attn_output_gate,
                                cfg.rms_norm_eps,
                                cfg.rope_theta,
                                cfg.rope_yarn_factor,
                                cfg.rope_yarn_orig_max_pos,
                                cfg.rope_yarn_beta_fast,
                                cfg.rope_yarn_beta_slow,
                            );
                        }
                        try self.qwen38_kernels.encodeFullKvPrepI8(
                            &enc,
                            BufferSlice.whole(&self.k_buf),
                            BufferSlice.whole(&self.v_buf),
                            BufferSlice.whole(&w.k_norm),
                            BufferSlice.whole(&st.k_fine),
                            BufferSlice.whole(&st.v_fine),
                            BufferSlice.whole(&st.k_scales.?),
                            BufferSlice.whole(&st.v_scales.?),
                            seq_len,
                            n_kv,
                            hd,
                            rdim,
                            self.pos,
                            base_pos,
                            st.padded_seq,
                            cfg.rms_norm_eps,
                            cfg.rope_theta,
                            cfg.rope_yarn_factor,
                            cfg.rope_yarn_orig_max_pos,
                            cfg.rope_yarn_beta_fast,
                            cfg.rope_yarn_beta_slow,
                        );
                        enc.memoryBarrier();
                    } else {
                        if (mm_input == null and hd <= 256) {
                            const base_pos = cpu_mod.effectiveRopePos(self.pos, self.mrope_pos_offset);
                            const rope_pos_off: usize = if (is_exact) base_pos else (base_pos + r1);
                            const q_src = if (cfg.attn_output_gate) BufferSlice.whole(&self.q_gate_buf) else BufferSlice.whole(&self.q_buf);
                            try self.qwen38_kernels.encodeFullQPrep(
                                &enc,
                                q_src,
                                BufferSlice.whole(&w.q_norm),
                                BufferSlice.whole(&self.q_buf),
                                BufferSlice.whole(&self.gate_buf),
                                seq_len,
                                n_heads,
                                hd,
                                rdim,
                                rope_pos_off,
                                cfg.attn_output_gate,
                                cfg.rms_norm_eps,
                                cfg.rope_theta,
                                cfg.rope_yarn_factor,
                                cfg.rope_yarn_orig_max_pos,
                                cfg.rope_yarn_beta_fast,
                                cfg.rope_yarn_beta_slow,
                            );
                            try self.photon_kernels.encodeRmsNorm(&enc, BufferSlice.whole(&self.k_buf), BufferSlice.whole(&w.k_norm), BufferSlice.whole(&self.k_buf), seq_len * n_kv, hd, cfg.rms_norm_eps);
                            enc.memoryBarrier();
                            try self.qwen38_kernels.encodePartialRopeYarnInPlace(
                                &enc,
                                BufferSlice.whole(&self.k_buf),
                                seq_len,
                                n_kv,
                                hd,
                                rdim,
                                rope_pos_off,
                                cfg.rope_theta,
                                cfg.rope_yarn_factor,
                                cfg.rope_yarn_orig_max_pos,
                                cfg.rope_yarn_beta_fast,
                                cfg.rope_yarn_beta_slow,
                            );
                            enc.memoryBarrier();
                        } else {
                            if (cfg.attn_output_gate) {
                                try self.qwen38_kernels.encodeSplitQGate(&enc, BufferSlice.whole(&self.q_gate_buf), BufferSlice.whole(&self.q_buf), BufferSlice.whole(&self.gate_buf), seq_len, n_heads, hd);
                                enc.memoryBarrier();
                            }

                            try self.photon_kernels.encodeRmsNorm(&enc, BufferSlice.whole(&self.q_buf), BufferSlice.whole(&w.q_norm), BufferSlice.whole(&self.q_buf), seq_len * n_heads, hd, cfg.rms_norm_eps);
                            try self.photon_kernels.encodeRmsNorm(&enc, BufferSlice.whole(&self.k_buf), BufferSlice.whole(&w.k_norm), BufferSlice.whole(&self.k_buf), seq_len * n_kv, hd, cfg.rms_norm_eps);
                            enc.memoryBarrier();

                            if (mm_input) |mm| {
                                const pos_add: usize = mm.base_rope_pos + (if (is_exact) @as(usize, 0) else r1);
                                try self.qwen38_kernels.encodeRopePartialMrope(
                                    &enc,
                                    BufferSlice.whole(&self.q_buf),
                                    BufferSlice.whole(&self.mrope_pos_buf.?),
                                    seq_len,
                                    n_heads,
                                    hd,
                                    rdim,
                                    pos_add,
                                    cfg.rope_theta,
                                    cfg.rope_yarn_factor,
                                    cfg.rope_yarn_orig_max_pos,
                                    cfg.rope_yarn_beta_fast,
                                    cfg.rope_yarn_beta_slow,
                                    cfg.mrope_section,
                                    cfg.mrope_interleaved,
                                );
                                try self.qwen38_kernels.encodeRopePartialMrope(
                                    &enc,
                                    BufferSlice.whole(&self.k_buf),
                                    BufferSlice.whole(&self.mrope_pos_buf.?),
                                    seq_len,
                                    n_kv,
                                    hd,
                                    rdim,
                                    pos_add,
                                    cfg.rope_theta,
                                    cfg.rope_yarn_factor,
                                    cfg.rope_yarn_orig_max_pos,
                                    cfg.rope_yarn_beta_fast,
                                    cfg.rope_yarn_beta_slow,
                                    cfg.mrope_section,
                                    cfg.mrope_interleaved,
                                );
                            } else {
                                const base_pos = cpu_mod.effectiveRopePos(self.pos, self.mrope_pos_offset);
                                const rope_pos_off: usize = if (is_exact) base_pos else (base_pos + r1);
                                try self.qwen38_kernels.encodePartialRopeYarnInPlace(
                                    &enc,
                                    BufferSlice.whole(&self.q_buf),
                                    seq_len,
                                    n_heads,
                                    hd,
                                    rdim,
                                    rope_pos_off,
                                    cfg.rope_theta,
                                    cfg.rope_yarn_factor,
                                    cfg.rope_yarn_orig_max_pos,
                                    cfg.rope_yarn_beta_fast,
                                    cfg.rope_yarn_beta_slow,
                                );
                                try self.qwen38_kernels.encodePartialRopeYarnInPlace(
                                    &enc,
                                    BufferSlice.whole(&self.k_buf),
                                    seq_len,
                                    n_kv,
                                    hd,
                                    rdim,
                                    rope_pos_off,
                                    cfg.rope_theta,
                                    cfg.rope_yarn_factor,
                                    cfg.rope_yarn_orig_max_pos,
                                    cfg.rope_yarn_beta_fast,
                                    cfg.rope_yarn_beta_slow,
                                );
                            }
                            enc.memoryBarrier();
                        }
                    }

                    var sdpa_fused_rot_outer = false;
                    var sdpa_fused_i8_outer = false;
                    if (is_exact) {
                        const st = &self.layer_states[li].full_attention.exact;
                        const kv_len = self.pos + seq_len;

                        // 1. Write new K/V into contiguous per-KV-head Fine KV bank (`f32`/`i8`/`q4`)
                        if (!fused_exact_i8_prep) {
                            switch (st.format) {
                                .f32 => try self.qwen38_kernels.encodeKvWriteF32(
                                    &enc,
                                    BufferSlice.whole(&self.k_buf),
                                    BufferSlice.whole(&self.v_buf),
                                    BufferSlice.whole(&st.k_fine),
                                    BufferSlice.whole(&st.v_fine),
                                    seq_len,
                                    n_kv,
                                    hd,
                                    self.pos,
                                    st.padded_seq,
                                ),
                                .i8 => try self.qwen38_kernels.encodeKvWriteI8(
                                    &enc,
                                    BufferSlice.whole(&self.k_buf),
                                    BufferSlice.whole(&self.v_buf),
                                    BufferSlice.whole(&st.k_fine),
                                    BufferSlice.whole(&st.v_fine),
                                    BufferSlice.whole(&st.k_scales.?),
                                    BufferSlice.whole(&st.v_scales.?),
                                    seq_len,
                                    n_kv,
                                    hd,
                                    self.pos,
                                    st.padded_seq,
                                ),
                                .q4 => try self.qwen38_kernels.encodeKvWriteQ4(
                                    &enc,
                                    BufferSlice.whole(&self.k_buf),
                                    BufferSlice.whole(&self.v_buf),
                                    BufferSlice.whole(&st.k_fine),
                                    BufferSlice.whole(&st.v_fine),
                                    seq_len,
                                    n_kv,
                                    hd,
                                    self.pos,
                                    st.padded_seq,
                                ),
                            }
                            enc.memoryBarrier();
                        }

                        const dense_exact_enabled = (self.hcfg.recall_top_k >= DEFAULT_RECALL_TOP_K) and
                            (self.hcfg.exact_dense_max_tokens > 0) and
                            (kv_len <= self.hcfg.exact_dense_max_tokens);
                        const use_prefill_sdpa = (seq_len >= 8) or (all_logits and seq_len >= 4 and kv_len > 256) or
                            (dense_exact_enabled and st.format == .i8 and seq_len >= 2 and kv_len >= 1024);
                        // Keep small `.f32` prefill (`kv_len <= 2048`) on pure-FP32 SDPA for strict 1e-4 FP32 parity tests;
                        // `.i8`/`.q4` prefill/verify, long `.f32` prefill, and all decode paths use 100% exact dense SDPA.
                        const use_dense_exact = dense_exact_enabled and (st.format != .f32 or !use_prefill_sdpa or kv_len > 2048);
                        const skip_bounds_update = (st.format != .f32) and
                            (self.hcfg.recall_top_k >= DEFAULT_RECALL_TOP_K) and
                            (self.hcfg.exact_dense_max_tokens >= self.max_seq);

                        // 2. Update outward-rounded FP16 `k_min / k_max` bounds when sparse recall may run
                        if (!skip_bounds_update) {
                            const first_blk = self.pos / st.block_size;
                            const end_blk = kv_len / st.block_size;
                            if (end_blk > first_blk) {
                                const num_completed = end_blk - first_blk;
                                switch (st.format) {
                                    .f32 => try self.qwen38_kernels.encodeUpdateBlockBoundsF32(
                                        &enc,
                                        BufferSlice.whole(&st.k_fine),
                                        BufferSlice.whole(&st.k_bounds),
                                        first_blk,
                                        num_completed,
                                        st.block_size,
                                        n_kv,
                                        hd,
                                        st.padded_seq,
                                        st.max_blocks,
                                    ),
                                    .i8 => try self.qwen38_kernels.encodeUpdateBlockBoundsI8(
                                        &enc,
                                        BufferSlice.whole(&st.k_fine),
                                        BufferSlice.whole(&st.k_scales.?),
                                        BufferSlice.whole(&st.k_bounds),
                                        first_blk,
                                        num_completed,
                                        st.block_size,
                                        n_kv,
                                        hd,
                                        st.padded_seq,
                                        st.max_blocks,
                                    ),
                                    .q4 => try self.qwen38_kernels.encodeUpdateBlockBoundsQ4(
                                        &enc,
                                        BufferSlice.whole(&st.k_fine),
                                        BufferSlice.whole(&st.k_bounds),
                                        first_blk,
                                        num_completed,
                                        st.block_size,
                                        n_kv,
                                        hd,
                                        st.padded_seq,
                                        st.max_blocks,
                                    ),
                                }
                                enc.memoryBarrier();
                            }
                        }

                        // 3. Exact Dense NAX FlashAttention-2 (lossless) OR Quest Block-Sparse SDPA
                        const splitk_q_cap: usize = @max(self.max_verify_tokens, @as(usize, 7));
                        const splitk_total_q_splits: usize = exactSplitKTotalQSplits(self.max_verify_tokens);
                        const can_fuse_merge_hint8 = ((use_hint8_decode or use_dual_fp16) and (q_dim % 256) == 0 and hd == 256);
                        const can_fuse_merge_w8a8_pc = (use_w8a8 and self.weights.w8a8_prefill.?.layers[li].full_attention.o_proj.is_per_channel and (q_dim % 256) == 0 and (q_dim / 256) <= 32 and hd == 256);
                        if (use_dense_exact) {
                            const total_blks = (kv_len + st.block_size - 1) / st.block_size;
                            if (use_bn32_m1_nax_i8) {
                                const max_decode_splits: usize = @max(@as(usize, 1), @min(@as(usize, 64), splitk_total_q_splits));
                                const decode_splits: usize = @min(max_decode_splits, @max(@as(usize, 2), kv_len / 128));
                                const part_out = BufferSlice.whole(&self.splitk_partial_out.?);
                                const part_ml = BufferSlice.whole(&self.splitk_partial_ml.?);
                                try self.fast_kernels.encodeDenseSdpaM1Hd256NaxSplitKI8Stage1(
                                    &enc,
                                    BufferSlice.whole(&self.attn_out_f16),
                                    BufferSlice.whole(&st.k_fine),
                                    BufferSlice.whole(&st.v_fine),
                                    BufferSlice.whole(&st.k_scales.?),
                                    BufferSlice.whole(&st.v_scales.?),
                                    part_out,
                                    part_ml,
                                    kv_len,
                                    n_heads,
                                    n_kv,
                                    hd,
                                    self.pos,
                                    st.block_size,
                                    st.padded_seq,
                                    decode_splits,
                                );
                                enc.memoryBarrier();
                                if (can_fuse_merge_hint8) {
                                    try self.fast_kernels.encodeSdpaSplitKMergeGateFwhtF32(
                                        &enc,
                                        part_out,
                                        part_ml,
                                        BufferSlice.whole(&self.gate_buf),
                                        BufferSlice.whole(&self.hint8_x_rot.?),
                                        1,
                                        n_heads,
                                        hd,
                                        decode_splits,
                                        w8_seed,
                                        cfg.attn_output_gate,
                                    );
                                    sdpa_fused_rot_outer = true;
                                } else if (can_fuse_merge_w8a8_pc) {
                                    const w8_o_seed = self.weights.w8a8_prefill.?.layers[li].full_attention.o_proj.seed;
                                    try self.fast_kernels.encodeSdpaSplitKMergeGateFwhtI8Pc(
                                        &enc,
                                        part_out,
                                        part_ml,
                                        BufferSlice.whole(&self.gate_buf),
                                        BufferSlice.whole(&self.w8a8_x_i8.?),
                                        BufferSlice.whole(&self.w8a8_x_scales.?),
                                        1,
                                        n_heads,
                                        hd,
                                        decode_splits,
                                        w8_o_seed,
                                        cfg.attn_output_gate,
                                    );
                                    sdpa_fused_i8_outer = true;
                                } else {
                                    try self.fast_kernels.encodeSplitKMerge(&enc, part_out, part_ml, BufferSlice.whole(&self.attn_out), 1, n_heads, hd, decode_splits);
                                }
                                enc.memoryBarrier();
                            } else if (use_bn32_multi_nax_i8) {
                                const part_out = BufferSlice.whole(&self.splitk_partial_out.?);
                                const part_ml = BufferSlice.whole(&self.splitk_partial_ml.?);
                                if (seq_len <= 17 and seq_len <= splitk_q_cap) {
                                    const max_splits: usize = @max(@as(usize, 1), @min(@as(usize, 32), splitk_total_q_splits / seq_len));
                                    const splits: usize = if (kv_len < 384) 1 else @min(max_splits, @max(@as(usize, 2), kv_len / 256));
                                    try self.fast_kernels.encodeDenseSdpaHd256Bm64Bn32SplitKNaxI8Stage1(
                                        &enc,
                                        BufferSlice.whole(&self.attn_out_f16),
                                        BufferSlice.whole(&st.k_fine),
                                        BufferSlice.whole(&st.v_fine),
                                        BufferSlice.whole(&st.k_scales.?),
                                        BufferSlice.whole(&st.v_scales.?),
                                        part_out,
                                        part_ml,
                                        seq_len,
                                        kv_len,
                                        n_heads,
                                        n_kv,
                                        hd,
                                        self.pos,
                                        st.block_size,
                                        st.padded_seq,
                                        splits,
                                    );
                                    enc.memoryBarrier();
                                    if (can_fuse_merge_hint8) {
                                        try self.fast_kernels.encodeSdpaSplitKMergeGateFwhtF32(
                                            &enc,
                                            part_out,
                                            part_ml,
                                            BufferSlice.whole(&self.gate_buf),
                                            BufferSlice.whole(&self.hint8_x_rot.?),
                                            seq_len,
                                            n_heads,
                                            hd,
                                            splits,
                                            w8_seed,
                                            cfg.attn_output_gate,
                                        );
                                        sdpa_fused_rot_outer = true;
                                    } else if (can_fuse_merge_w8a8_pc) {
                                        const w8_o_seed = self.weights.w8a8_prefill.?.layers[li].full_attention.o_proj.seed;
                                        try self.fast_kernels.encodeSdpaSplitKMergeGateFwhtI8Pc(
                                            &enc,
                                            part_out,
                                            part_ml,
                                            BufferSlice.whole(&self.gate_buf),
                                            BufferSlice.whole(&self.w8a8_x_i8.?),
                                            BufferSlice.whole(&self.w8a8_x_scales.?),
                                            seq_len,
                                            n_heads,
                                            hd,
                                            splits,
                                            w8_o_seed,
                                            cfg.attn_output_gate,
                                        );
                                        sdpa_fused_i8_outer = true;
                                    } else {
                                        try self.fast_kernels.encodeSplitKMerge(&enc, part_out, part_ml, BufferSlice.whole(&self.attn_out), seq_len, n_heads, hd, splits);
                                    }
                                    enc.memoryBarrier();
                                } else {
                                    try self.fast_kernels.encodeDenseSdpaHd256Bm32Bn32PrefillNaxI8(
                                        &enc,
                                        BufferSlice.whole(&self.attn_out_f16),
                                        BufferSlice.whole(&st.k_fine),
                                        BufferSlice.whole(&st.v_fine),
                                        BufferSlice.whole(&st.k_scales.?),
                                        BufferSlice.whole(&st.v_scales.?),
                                        BufferSlice.whole(&self.attn_out),
                                        seq_len,
                                        kv_len,
                                        n_heads,
                                        n_kv,
                                        hd,
                                        self.pos,
                                        st.block_size,
                                        st.padded_seq,
                                    );
                                    enc.memoryBarrier();
                                }
                            } else if (use_prefill_sdpa) {
                                const use_prefill_splitk = (seq_len <= 17 and seq_len <= splitk_q_cap and total_blks >= fast_mod.SPLIT_KV_MIN_SELECTED_BLOCKS);
                                const verify_max_splits: usize = @max(@as(usize, 1), @min(@as(usize, 32), splitk_total_q_splits / seq_len));
                                const verify_splits: usize = @min(verify_max_splits, @max(fast_mod.SPLIT_KV_PREFILL_SPLITS, kv_len / 256));
                                switch (st.format) {
                                    .f32 => if (use_prefill_splitk) try self.fast_kernels.encodeDenseSdpaPrefillFastSplitKF32(
                                        &enc,
                                        BufferSlice.whole(&self.q_buf),
                                        BufferSlice.whole(&st.k_fine),
                                        BufferSlice.whole(&st.v_fine),
                                        BufferSlice.whole(&self.splitk_partial_out.?),
                                        BufferSlice.whole(&self.splitk_partial_ml.?),
                                        BufferSlice.whole(&self.attn_out),
                                        seq_len,
                                        kv_len,
                                        n_heads,
                                        n_kv,
                                        hd,
                                        self.pos,
                                        st.block_size,
                                        st.padded_seq,
                                        verify_splits,
                                    ) else try self.fast_kernels.encodeDenseSdpaPrefillFastF32(
                                        &enc,
                                        BufferSlice.whole(&self.q_buf),
                                        BufferSlice.whole(&st.k_fine),
                                        BufferSlice.whole(&st.v_fine),
                                        BufferSlice.whole(&self.attn_out),
                                        seq_len,
                                        kv_len,
                                        n_heads,
                                        n_kv,
                                        hd,
                                        self.pos,
                                        st.block_size,
                                        st.padded_seq,
                                    ),
                                    .i8 => if (use_prefill_splitk) {
                                        const part_out = BufferSlice.whole(&self.splitk_partial_out.?);
                                        const part_ml = BufferSlice.whole(&self.splitk_partial_ml.?);
                                        try self.fast_kernels.encodeDenseSdpaPrefillFastSplitKI8Stage1(
                                            &enc,
                                            BufferSlice.whole(&self.q_buf),
                                            BufferSlice.whole(&st.k_fine),
                                            BufferSlice.whole(&st.v_fine),
                                            BufferSlice.whole(&st.k_scales.?),
                                            BufferSlice.whole(&st.v_scales.?),
                                            part_out,
                                            part_ml,
                                            seq_len,
                                            kv_len,
                                            n_heads,
                                            n_kv,
                                            hd,
                                            self.pos,
                                            st.block_size,
                                            st.padded_seq,
                                            verify_splits,
                                        );
                                        enc.memoryBarrier();
                                        if (can_fuse_merge_hint8) {
                                            try self.fast_kernels.encodeSdpaSplitKMergeGateFwhtF32(
                                                &enc,
                                                part_out,
                                                part_ml,
                                                BufferSlice.whole(&self.gate_buf),
                                                BufferSlice.whole(&self.hint8_x_rot.?),
                                                seq_len,
                                                n_heads,
                                                hd,
                                                verify_splits,
                                                w8_seed,
                                                cfg.attn_output_gate,
                                            );
                                            sdpa_fused_rot_outer = true;
                                        } else if (can_fuse_merge_w8a8_pc) {
                                            const w8_o_seed = self.weights.w8a8_prefill.?.layers[li].full_attention.o_proj.seed;
                                            try self.fast_kernels.encodeSdpaSplitKMergeGateFwhtI8Pc(
                                                &enc,
                                                part_out,
                                                part_ml,
                                                BufferSlice.whole(&self.gate_buf),
                                                BufferSlice.whole(&self.w8a8_x_i8.?),
                                                BufferSlice.whole(&self.w8a8_x_scales.?),
                                                seq_len,
                                                n_heads,
                                                hd,
                                                verify_splits,
                                                w8_o_seed,
                                                cfg.attn_output_gate,
                                            );
                                            sdpa_fused_i8_outer = true;
                                        } else {
                                            try self.fast_kernels.encodeSplitKMerge(&enc, part_out, part_ml, BufferSlice.whole(&self.attn_out), seq_len, n_heads, hd, verify_splits);
                                        }
                                    } else try self.fast_kernels.encodeDenseSdpaPrefillFastI8(
                                        &enc,
                                        BufferSlice.whole(&self.q_buf),
                                        BufferSlice.whole(&st.k_fine),
                                        BufferSlice.whole(&st.v_fine),
                                        BufferSlice.whole(&st.k_scales.?),
                                        BufferSlice.whole(&st.v_scales.?),
                                        BufferSlice.whole(&self.attn_out),
                                        seq_len,
                                        kv_len,
                                        n_heads,
                                        n_kv,
                                        hd,
                                        self.pos,
                                        st.block_size,
                                        st.padded_seq,
                                    ),
                                    .q4 => if (use_prefill_splitk) try self.fast_kernels.encodeDenseSdpaPrefillFastSplitKQ4(
                                        &enc,
                                        BufferSlice.whole(&self.q_buf),
                                        BufferSlice.whole(&st.k_fine),
                                        BufferSlice.whole(&st.v_fine),
                                        BufferSlice.whole(&self.splitk_partial_out.?),
                                        BufferSlice.whole(&self.splitk_partial_ml.?),
                                        BufferSlice.whole(&self.attn_out),
                                        seq_len,
                                        kv_len,
                                        n_heads,
                                        n_kv,
                                        hd,
                                        self.pos,
                                        st.block_size,
                                        st.padded_seq,
                                        verify_splits,
                                    ) else try self.fast_kernels.encodeDenseSdpaPrefillFastQ4(
                                        &enc,
                                        BufferSlice.whole(&self.q_buf),
                                        BufferSlice.whole(&st.k_fine),
                                        BufferSlice.whole(&st.v_fine),
                                        BufferSlice.whole(&self.attn_out),
                                        seq_len,
                                        kv_len,
                                        n_heads,
                                        n_kv,
                                        hd,
                                        self.pos,
                                        st.block_size,
                                        st.padded_seq,
                                    ),
                                }
                                enc.memoryBarrier();
                            } else {
                                const max_decode_splits: usize = @max(@as(usize, 1), @min(@as(usize, 64), splitk_total_q_splits / seq_len));
                                const decode_splits: usize = if (kv_len < 384)
                                    1
                                else if (seq_len == 1)
                                    @min(max_decode_splits, @max(@as(usize, 2), kv_len / 128))
                                else
                                    @min(max_decode_splits, @max(@as(usize, 2), kv_len / 256));
                                const part_out = BufferSlice.whole(&self.splitk_partial_out.?);
                                const part_ml = BufferSlice.whole(&self.splitk_partial_ml.?);
                                switch (st.format) {
                                    .f32 => try self.fast_kernels.encodeDenseSdpaDecodeSplitKF32(
                                        &enc,
                                        BufferSlice.whole(&self.q_buf),
                                        BufferSlice.whole(&st.k_fine),
                                        BufferSlice.whole(&st.v_fine),
                                        part_out,
                                        part_ml,
                                        BufferSlice.whole(&self.attn_out),
                                        seq_len,
                                        kv_len,
                                        n_heads,
                                        n_kv,
                                        hd,
                                        self.pos,
                                        st.block_size,
                                        st.padded_seq,
                                        decode_splits,
                                    ),
                                    .i8 => {
                                        const needs_merge = try self.fast_kernels.encodeDenseSdpaDecodeSplitKI8Stage1(
                                            &enc,
                                            BufferSlice.whole(&self.q_buf),
                                            BufferSlice.whole(&st.k_fine),
                                            BufferSlice.whole(&st.v_fine),
                                            BufferSlice.whole(&st.k_scales.?),
                                            BufferSlice.whole(&st.v_scales.?),
                                            part_out,
                                            part_ml,
                                            BufferSlice.whole(&self.attn_out),
                                            seq_len,
                                            kv_len,
                                            n_heads,
                                            n_kv,
                                            hd,
                                            self.pos,
                                            st.block_size,
                                            st.padded_seq,
                                            decode_splits,
                                        );
                                        if (needs_merge) {
                                            enc.memoryBarrier();
                                            if (can_fuse_merge_hint8) {
                                                try self.fast_kernels.encodeSdpaSplitKMergeGateFwhtF32(
                                                    &enc,
                                                    part_out,
                                                    part_ml,
                                                    BufferSlice.whole(&self.gate_buf),
                                                    BufferSlice.whole(&self.hint8_x_rot.?),
                                                    seq_len,
                                                    n_heads,
                                                    hd,
                                                    decode_splits,
                                                    w8_seed,
                                                    cfg.attn_output_gate,
                                                );
                                                sdpa_fused_rot_outer = true;
                                            } else if (can_fuse_merge_w8a8_pc) {
                                                const w8_o_seed = self.weights.w8a8_prefill.?.layers[li].full_attention.o_proj.seed;
                                                try self.fast_kernels.encodeSdpaSplitKMergeGateFwhtI8Pc(
                                                    &enc,
                                                    part_out,
                                                    part_ml,
                                                    BufferSlice.whole(&self.gate_buf),
                                                    BufferSlice.whole(&self.w8a8_x_i8.?),
                                                    BufferSlice.whole(&self.w8a8_x_scales.?),
                                                    seq_len,
                                                    n_heads,
                                                    hd,
                                                    decode_splits,
                                                    w8_o_seed,
                                                    cfg.attn_output_gate,
                                                );
                                                sdpa_fused_i8_outer = true;
                                            } else {
                                                try self.fast_kernels.encodeSplitKMerge(&enc, part_out, part_ml, BufferSlice.whole(&self.attn_out), seq_len, n_heads, hd, decode_splits);
                                            }
                                        }
                                    },
                                    .q4 => try self.fast_kernels.encodeDenseSdpaDecodeSplitKQ4(
                                        &enc,
                                        BufferSlice.whole(&self.q_buf),
                                        BufferSlice.whole(&st.k_fine),
                                        BufferSlice.whole(&st.v_fine),
                                        part_out,
                                        part_ml,
                                        BufferSlice.whole(&self.attn_out),
                                        seq_len,
                                        kv_len,
                                        n_heads,
                                        n_kv,
                                        hd,
                                        self.pos,
                                        st.block_size,
                                        st.padded_seq,
                                        decode_splits,
                                    ),
                                }
                                enc.memoryBarrier();
                            }
                        } else {
                            const score_buf = BufferSlice.whole(&self.block_scores_buf.?);
                            const sel_buf = BufferSlice.whole(&self.selected_blocks_buf.?);
                            const cnt_buf = BufferSlice.whole(&self.num_selected_buf.?);

                            if (use_prefill_sdpa) {
                                try self.fast_kernels.encodeBlockSparseSelectPrefillRadix(
                                    &enc,
                                    BufferSlice.whole(&self.q_buf),
                                    BufferSlice.whole(&st.k_bounds),
                                    score_buf,
                                    sel_buf,
                                    cnt_buf,
                                    seq_len,
                                    n_heads,
                                    n_kv,
                                    hd,
                                    self.pos,
                                    st.block_size,
                                    self.hcfg.recall_local_blocks,
                                    self.hcfg.recall_top_k,
                                    st.max_blocks,
                                    self.exact_max_selected,
                                );
                                enc.memoryBarrier();
                                const total_blks_p = (self.pos / st.block_size) + 1;
                                const expected_sel_p: usize = @min(total_blks_p, 1 + @as(usize, @min(self.hcfg.recall_top_k, MAX_RECALL_TOP_K)) + self.hcfg.recall_local_blocks + 1);
                                const use_prefill_splitk = (seq_len <= 16 and seq_len <= self.max_verify_tokens and expected_sel_p >= fast_mod.SPLIT_KV_MIN_SELECTED_BLOCKS);
                                switch (st.format) {
                                    .f32 => try self.qwen38_kernels.encodeBlockSparseSdpaPrefillF32(
                                        &enc,
                                        BufferSlice.whole(&self.q_buf),
                                        BufferSlice.whole(&st.k_fine),
                                        BufferSlice.whole(&st.v_fine),
                                        sel_buf,
                                        cnt_buf,
                                        BufferSlice.whole(&self.attn_out),
                                        seq_len,
                                        kv_len,
                                        n_heads,
                                        n_kv,
                                        hd,
                                        self.pos,
                                        st.block_size,
                                        st.padded_seq,
                                        self.exact_max_selected,
                                    ),
                                    .i8 => if (use_prefill_splitk) try self.fast_kernels.encodeBlockSparseSdpaPrefillFastSplitKI8(
                                        &enc,
                                        BufferSlice.whole(&self.q_buf),
                                        BufferSlice.whole(&st.k_fine),
                                        BufferSlice.whole(&st.v_fine),
                                        BufferSlice.whole(&st.k_scales.?),
                                        BufferSlice.whole(&st.v_scales.?),
                                        sel_buf,
                                        cnt_buf,
                                        BufferSlice.whole(&self.splitk_partial_out.?),
                                        BufferSlice.whole(&self.splitk_partial_ml.?),
                                        BufferSlice.whole(&self.attn_out),
                                        seq_len,
                                        kv_len,
                                        n_heads,
                                        n_kv,
                                        hd,
                                        self.pos,
                                        st.block_size,
                                        st.padded_seq,
                                        self.exact_max_selected,
                                        fast_mod.SPLIT_KV_PREFILL_SPLITS,
                                    ) else try self.fast_kernels.encodeBlockSparseSdpaPrefillFastI8(
                                        &enc,
                                        BufferSlice.whole(&self.q_buf),
                                        BufferSlice.whole(&st.k_fine),
                                        BufferSlice.whole(&st.v_fine),
                                        BufferSlice.whole(&st.k_scales.?),
                                        BufferSlice.whole(&st.v_scales.?),
                                        sel_buf,
                                        cnt_buf,
                                        BufferSlice.whole(&self.attn_out),
                                        seq_len,
                                        kv_len,
                                        n_heads,
                                        n_kv,
                                        hd,
                                        self.pos,
                                        st.block_size,
                                        st.padded_seq,
                                        self.exact_max_selected,
                                    ),
                                    .q4 => if (use_prefill_splitk) try self.fast_kernels.encodeBlockSparseSdpaPrefillFastSplitKQ4(
                                        &enc,
                                        BufferSlice.whole(&self.q_buf),
                                        BufferSlice.whole(&st.k_fine),
                                        BufferSlice.whole(&st.v_fine),
                                        sel_buf,
                                        cnt_buf,
                                        BufferSlice.whole(&self.splitk_partial_out.?),
                                        BufferSlice.whole(&self.splitk_partial_ml.?),
                                        BufferSlice.whole(&self.attn_out),
                                        seq_len,
                                        kv_len,
                                        n_heads,
                                        n_kv,
                                        hd,
                                        self.pos,
                                        st.block_size,
                                        st.padded_seq,
                                        self.exact_max_selected,
                                        fast_mod.SPLIT_KV_PREFILL_SPLITS,
                                    ) else try self.fast_kernels.encodeBlockSparseSdpaPrefillFastQ4(
                                        &enc,
                                        BufferSlice.whole(&self.q_buf),
                                        BufferSlice.whole(&st.k_fine),
                                        BufferSlice.whole(&st.v_fine),
                                        sel_buf,
                                        cnt_buf,
                                        BufferSlice.whole(&self.attn_out),
                                        seq_len,
                                        kv_len,
                                        n_heads,
                                        n_kv,
                                        hd,
                                        self.pos,
                                        st.block_size,
                                        st.padded_seq,
                                        self.exact_max_selected,
                                    ),
                                }
                                enc.memoryBarrier();
                            } else {
                                try self.fast_kernels.encodeBlockSparseSelectDecodeRadix(
                                    &enc,
                                    BufferSlice.whole(&self.q_buf),
                                    BufferSlice.whole(&st.k_bounds),
                                    score_buf,
                                    sel_buf,
                                    cnt_buf,
                                    seq_len,
                                    n_heads,
                                    n_kv,
                                    hd,
                                    self.pos,
                                    st.block_size,
                                    self.hcfg.recall_local_blocks,
                                    self.hcfg.recall_top_k,
                                    st.max_blocks,
                                    self.exact_max_selected,
                                );
                                enc.memoryBarrier();
                                const total_blks = (self.pos / st.block_size) + 1;
                                const expected_sel: usize = @min(total_blks, 1 + @as(usize, @min(self.hcfg.recall_top_k, MAX_RECALL_TOP_K)) + self.hcfg.recall_local_blocks + 1);
                                const use_splitk_decode = (seq_len == 1 and expected_sel >= fast_mod.SPLIT_KV_MIN_SELECTED_BLOCKS);
                                if (use_splitk_decode) {
                                    const part_out = BufferSlice.whole(&self.splitk_partial_out.?);
                                    const part_ml = BufferSlice.whole(&self.splitk_partial_ml.?);
                                    switch (st.format) {
                                        .f32 => try self.fast_kernels.encodeBlockSparseSdpaDecodeSplitKF32(
                                            &enc,
                                            BufferSlice.whole(&self.q_buf),
                                            BufferSlice.whole(&st.k_fine),
                                            BufferSlice.whole(&st.v_fine),
                                            sel_buf,
                                            cnt_buf,
                                            part_out,
                                            part_ml,
                                            BufferSlice.whole(&self.attn_out),
                                            seq_len,
                                            kv_len,
                                            n_heads,
                                            n_kv,
                                            hd,
                                            self.pos,
                                            st.block_size,
                                            st.padded_seq,
                                            self.exact_max_selected,
                                            fast_mod.SPLIT_KV_DECODE_SPLITS,
                                        ),
                                        .i8 => try self.fast_kernels.encodeBlockSparseSdpaDecodeSplitKI8(
                                            &enc,
                                            BufferSlice.whole(&self.q_buf),
                                            BufferSlice.whole(&st.k_fine),
                                            BufferSlice.whole(&st.v_fine),
                                            BufferSlice.whole(&st.k_scales.?),
                                            BufferSlice.whole(&st.v_scales.?),
                                            sel_buf,
                                            cnt_buf,
                                            part_out,
                                            part_ml,
                                            BufferSlice.whole(&self.attn_out),
                                            seq_len,
                                            kv_len,
                                            n_heads,
                                            n_kv,
                                            hd,
                                            self.pos,
                                            st.block_size,
                                            st.padded_seq,
                                            self.exact_max_selected,
                                            fast_mod.SPLIT_KV_DECODE_SPLITS,
                                        ),
                                        .q4 => try self.fast_kernels.encodeBlockSparseSdpaDecodeSplitKQ4(
                                            &enc,
                                            BufferSlice.whole(&self.q_buf),
                                            BufferSlice.whole(&st.k_fine),
                                            BufferSlice.whole(&st.v_fine),
                                            sel_buf,
                                            cnt_buf,
                                            part_out,
                                            part_ml,
                                            BufferSlice.whole(&self.attn_out),
                                            seq_len,
                                            kv_len,
                                            n_heads,
                                            n_kv,
                                            hd,
                                            self.pos,
                                            st.block_size,
                                            st.padded_seq,
                                            self.exact_max_selected,
                                            fast_mod.SPLIT_KV_DECODE_SPLITS,
                                        ),
                                    }
                                } else {
                                    switch (st.format) {
                                        .f32 => try self.qwen38_kernels.encodeBlockSparseSdpaDecodeF32(
                                            &enc,
                                            BufferSlice.whole(&self.q_buf),
                                            BufferSlice.whole(&st.k_fine),
                                            BufferSlice.whole(&st.v_fine),
                                            sel_buf,
                                            cnt_buf,
                                            BufferSlice.whole(&self.attn_out),
                                            seq_len,
                                            kv_len,
                                            n_heads,
                                            n_kv,
                                            hd,
                                            self.pos,
                                            st.block_size,
                                            st.padded_seq,
                                            self.exact_max_selected,
                                        ),
                                        .i8 => try self.qwen38_kernels.encodeBlockSparseSdpaDecodeI8(
                                            &enc,
                                            BufferSlice.whole(&self.q_buf),
                                            BufferSlice.whole(&st.k_fine),
                                            BufferSlice.whole(&st.v_fine),
                                            BufferSlice.whole(&st.k_scales.?),
                                            BufferSlice.whole(&st.v_scales.?),
                                            sel_buf,
                                            cnt_buf,
                                            BufferSlice.whole(&self.attn_out),
                                            seq_len,
                                            kv_len,
                                            n_heads,
                                            n_kv,
                                            hd,
                                            self.pos,
                                            st.block_size,
                                            st.padded_seq,
                                            self.exact_max_selected,
                                        ),
                                        .q4 => try self.qwen38_kernels.encodeBlockSparseSdpaDecodeQ4(
                                            &enc,
                                            BufferSlice.whole(&self.q_buf),
                                            BufferSlice.whole(&st.k_fine),
                                            BufferSlice.whole(&st.v_fine),
                                            sel_buf,
                                            cnt_buf,
                                            BufferSlice.whole(&self.attn_out),
                                            seq_len,
                                            kv_len,
                                            n_heads,
                                            n_kv,
                                            hd,
                                            self.pos,
                                            st.block_size,
                                            st.padded_seq,
                                            self.exact_max_selected,
                                        ),
                                    }
                                }
                                enc.memoryBarrier();
                            }
                        }
                    } else if (use_macro_swa) {
                        const st = &self.layer_states[li].full_attention.coarse;
                        // Fast O(M * (W + R_1)) multi-chunk Split-Region SWA prefill over [pref_k, st.k_ring, k_buf]!
                        try self.qwen38_kernels.encodeSwaPrefill(
                            &enc,
                            BufferSlice.whole(&self.q_buf),
                            pref_k_slice,
                            pref_v_slice,
                            BufferSlice.whole(&st.k_ring),
                            BufferSlice.whole(&st.v_ring),
                            BufferSlice.whole(&self.k_buf),
                            BufferSlice.whole(&self.v_buf),
                            BufferSlice.whole(&self.attn_out),
                            seq_len,
                            r1,
                            b_chunk,
                            self.hcfg.swa_window,
                            self.pos,
                            st.ring_cap,
                            n_heads,
                            n_kv,
                            hd,
                        );
                        enc.memoryBarrier();

                        // Persist only the final `min(seq_len, ring_cap)` tokens into compact O(1) SWA ring!
                        const keep: usize = @min(seq_len, st.ring_cap);
                        const tail_start: usize = seq_len - keep;
                        const tail_off_bytes: u64 = @intCast(tail_start * kv_dim * @sizeOf(f32));
                        try self.photon_kernels.encodeKvRingAppend(
                            &enc,
                            BufferSlice.at(&self.k_buf, tail_off_bytes),
                            BufferSlice.at(&self.v_buf, tail_off_bytes),
                            BufferSlice.whole(&st.k_ring),
                            BufferSlice.whole(&st.v_ring),
                            keep,
                            n_kv,
                            hd,
                            self.pos + tail_start,
                            st.ring_cap,
                        );
                        enc.memoryBarrier();
                    } else {
                        const st = &self.layer_states[li].full_attention.coarse;
                        // Single-token decode hot path: O(1) ring append + causal_sdpa_swa_f32
                        try self.photon_kernels.encodeKvRingAppend(&enc, BufferSlice.whole(&self.k_buf), BufferSlice.whole(&self.v_buf), BufferSlice.whole(&st.k_ring), BufferSlice.whole(&st.v_ring), seq_len, n_kv, hd, self.pos, st.ring_cap);
                        enc.memoryBarrier();
                        try self.photon_kernels.encodeCausalSdpaSwa(
                            &enc,
                            BufferSlice.whole(&self.q_buf),
                            pref_k_slice,
                            pref_v_slice,
                            BufferSlice.whole(&st.k_ring),
                            BufferSlice.whole(&st.v_ring),
                            BufferSlice.whole(&self.attn_out),
                            seq_len,
                            r1,
                            b_chunk,
                            self.hcfg.swa_window,
                            self.pos,
                            st.ring_cap,
                            n_heads,
                            n_kv,
                            hd,
                        );
                        enc.memoryBarrier();
                    }

                    // Attention output sigmoid gate (fused directly into Split-K merge / Dual-FP16 / HINT8 rotate / W8A8-PC quantize / FP16!)
                    var attn_f16: ?BufferSlice = null;
                    const fuse_gate_hint8 = (cfg.attn_output_gate and (use_hint8_decode or use_dual_fp16) and self.int8_kernels.?.hasSigmoidGateRotateHint8());
                    const fuse_gate_w8a8_pc = (cfg.attn_output_gate and use_w8a8 and self.weights.w8a8_prefill.?.layers[li].full_attention.o_proj.is_per_channel and self.int8_kernels.?.hasSigmoidGateFwhtPc());
                    if (!sdpa_fused_rot_outer and !sdpa_fused_i8_outer) {
                        if (cfg.attn_output_gate and !fuse_gate_hint8 and !fuse_gate_w8a8_pc) {
                            if (use_nax_f16) {
                                try self.qwen38_kernels.encodeApplySigmoidGateToF16(&enc, BufferSlice.whole(&self.attn_out), BufferSlice.whole(&self.gate_buf), BufferSlice.whole(&self.attn_out_f16), seq_len * q_dim);
                                enc.memoryBarrier();
                                attn_f16 = BufferSlice.whole(&self.attn_out_f16);
                            } else {
                                try self.qwen38_kernels.encodeApplySigmoidGate(&enc, BufferSlice.whole(&self.attn_out), BufferSlice.whole(&self.gate_buf), seq_len * q_dim);
                                enc.memoryBarrier();
                            }
                        } else if (!cfg.attn_output_gate and use_nax_f16) {
                            try self.int8_kernels.?.encodeCastF32ToF16(&enc, BufferSlice.whole(&self.attn_out), BufferSlice.whole(&self.attn_out_f16), seq_len * q_dim);
                            enc.memoryBarrier();
                            attn_f16 = BufferSlice.whole(&self.attn_out_f16);
                        }
                    }

                    if (use_dual_fp16) {
                        const ik = self.int8_kernels.?;
                        const bank = &self.weights.w8a8_prefill.?.banks[li].full_attention;
                        const x_dual = BufferSlice.whole(&self.ffn_f16);
                        if (sdpa_fused_rot_outer) {
                            try ik.encodePackDualFp16(&enc, BufferSlice.whole(&self.hint8_x_rot.?), x_dual, seq_len, q_dim);
                        } else if (fuse_gate_hint8) {
                            try ik.encodeSigmoidGateRotateHint8DualFp16(&enc, BufferSlice.whole(&self.attn_out), BufferSlice.whole(&self.gate_buf), x_dual, seq_len, q_dim, w8_seed);
                        } else {
                            try ik.encodeRotateHint8DualFp16(&enc, BufferSlice.whole(&self.attn_out), x_dual, seq_len, q_dim, w8_seed);
                        }
                        enc.memoryBarrier();
                        try ik.encodeMatmulI8DualFp16PcAddResidual(&enc, x_dual, bank.o_proj.weightsSlice(), bank.o_proj.scalesSlice(), null, cur_in, cur_out, seq_len, d, q_dim);
                        enc.memoryBarrier();
                        try self.encodeDualFp16Hint8PcMlp(ik, &enc, cur_out, BufferSlice.whole(&w.post_attention_layernorm), &bank.mlp_gate_up_bank, &bank.mlp_down, cur_in, seq_len, d, ff, cfg.rms_norm_eps, w8_seed);
                    } else if (use_hint8_decode) {
                        const ik = self.int8_kernels.?;
                        const bank = &self.weights.w8a8_prefill.?.banks[li].full_attention;
                        const x_rot = BufferSlice.whole(&self.hint8_x_rot.?);
                        if (!sdpa_fused_rot_outer) {
                            if (fuse_gate_hint8) {
                                try ik.encodeSigmoidGateRotateHint8B256(&enc, BufferSlice.whole(&self.attn_out), BufferSlice.whole(&self.gate_buf), x_rot, seq_len, q_dim, w8_seed);
                            } else {
                                try ik.encodeRotateHint8B256(&enc, BufferSlice.whole(&self.attn_out), x_rot, seq_len, q_dim, w8_seed);
                            }
                            enc.memoryBarrier();
                        }
                        if (use_hint8_f16in and bank.o_proj.is_per_channel) {
                            const x_f16 = BufferSlice.whole(&self.ffn_f16);
                            try ik.encodeCastF32ToF16(&enc, x_rot, x_f16, seq_len * q_dim);
                            enc.memoryBarrier();
                            try self.fast_kernels.encodeGemvHint8PcF16InAddResidual(&enc, x_f16, bank.o_proj.weightsSlice(), bank.o_proj.scalesSlice(), cur_in, cur_out, seq_len, d, q_dim);
                        } else if (bank.o_proj.is_per_channel) {
                            try ik.encodeGemvHint8PcPreRotatedAddResidual(&enc, x_rot, bank.o_proj.weightsSlice(), bank.o_proj.scalesSlice(), null, cur_in, cur_out, seq_len, d, q_dim);
                        } else {
                            try ik.encodeGemvHint8PreRotatedAddResidual(&enc, x_rot, bank.o_proj.weightsSlice(), bank.o_proj.scalesSlice(), null, cur_in, cur_out, seq_len, d, q_dim);
                        }
                        enc.memoryBarrier();
                        try ik.encodeRmsNormRotateHint8B256(&enc, cur_out, BufferSlice.whole(&w.post_attention_layernorm), x_rot, seq_len, d, cfg.rms_norm_eps, w8_seed);
                        enc.memoryBarrier();
                        if (use_hint8_f16in and bank.mlp_gate_up_bank.is_per_channel) {
                            const x_f16 = BufferSlice.whole(&self.ffn_f16);
                            try ik.encodeCastF32ToF16(&enc, x_rot, x_f16, seq_len * d);
                            enc.memoryBarrier();
                            try self.fast_kernels.encodeGemvHint8PcF16InSwiGluStacked(&enc, x_f16, BufferSlice.whole(&bank.mlp_gate_up_bank.weights), BufferSlice.whole(&bank.mlp_gate_up_bank.scales), BufferSlice.whole(&self.ffn_gate), seq_len, d, ff, bank.mlp_gate_up_bank.scale_elem_offsets[0], bank.mlp_gate_up_bank.scale_elem_offsets[1]);
                        } else {
                            try metal_mod.encodeGateUpSwiGluStacked(ik, &enc, x_rot, &bank.mlp_gate_up_bank, BufferSlice.whole(&self.ffn_gate), seq_len);
                        }
                        enc.memoryBarrier();
                        try ik.encodeRotateHint8B256(&enc, BufferSlice.whole(&self.ffn_gate), x_rot, seq_len, ff, w8_seed);
                        enc.memoryBarrier();
                        if (use_hint8_f16in and bank.mlp_down.is_per_channel) {
                            const x_f16 = BufferSlice.whole(&self.ffn_f16);
                            try ik.encodeCastF32ToF16(&enc, x_rot, x_f16, seq_len * ff);
                            enc.memoryBarrier();
                            try self.fast_kernels.encodeGemvHint8PcF16InAddResidual(&enc, x_f16, bank.mlp_down.weightsSlice(), bank.mlp_down.scalesSlice(), cur_out, cur_in, seq_len, d, ff);
                        } else if (bank.mlp_down.is_per_channel) {
                            try ik.encodeGemvHint8PcPreRotatedAddResidual(&enc, x_rot, bank.mlp_down.weightsSlice(), bank.mlp_down.scalesSlice(), null, cur_out, cur_in, seq_len, d, ff);
                        } else {
                            try ik.encodeGemvHint8PreRotatedAddResidual(&enc, x_rot, bank.mlp_down.weightsSlice(), bank.mlp_down.scalesSlice(), null, cur_out, cur_in, seq_len, d, ff);
                        }
                        enc.memoryBarrier();
                    } else if (use_w8a8) {
                        const ik = self.int8_kernels.?;
                        const w8 = &self.weights.w8a8_prefill.?.layers[li].full_attention;
                        const bank = &self.weights.w8a8_prefill.?.banks[li].full_attention;
                        const x_i8 = BufferSlice.whole(&self.w8a8_x_i8.?);
                        const x_sc = BufferSlice.whole(&self.w8a8_x_scales.?);
                        if (sdpa_fused_i8_outer) {
                            _ = try self.encodeW8A8PcMatmulOrSingleRead(ik, &enc, x_i8, x_sc, w8.o_proj.weightsSlice(), w8.o_proj.scalesSlice(), null, BufferSlice.whole(&self.sub_out), seq_len, d, q_dim);
                        } else if (fuse_gate_w8a8_pc) {
                            try ik.encodeSigmoidGateFwhtQuantizeI8Pc(&enc, BufferSlice.whole(&self.attn_out), BufferSlice.whole(&self.gate_buf), x_i8, x_sc, seq_len, q_dim, w8.o_proj.seed);
                            enc.memoryBarrier();
                            _ = try self.encodeW8A8PcMatmulOrSingleRead(ik, &enc, x_i8, x_sc, w8.o_proj.weightsSlice(), w8.o_proj.scalesSlice(), null, BufferSlice.whole(&self.sub_out), seq_len, d, q_dim);
                        } else if (w8.o_proj.is_per_channel and self.useSingleReadW8A8Pc(seq_len, d, q_dim)) {
                            try ik.encodeFwhtQuantizeI8Pc(&enc, BufferSlice.whole(&self.attn_out), x_i8, x_sc, seq_len, q_dim, w8.o_proj.seed);
                            enc.memoryBarrier();
                            try self.fast_kernels.encodeMatmulI8W8A8PcSingleRead(&enc, x_i8, x_sc, w8.o_proj.weightsSlice(), w8.o_proj.scalesSlice(), null, BufferSlice.whole(&self.sub_out), seq_len, d, q_dim);
                        } else {
                            try ik.dispatchMatmulI8W8A8Hadamard(&enc, BufferSlice.whole(&self.attn_out), x_i8, x_sc, &w8.o_proj, null, BufferSlice.whole(&self.sub_out), seq_len);
                        }
                        enc.memoryBarrier();
                        if (bank.mlp_gate_up_bank.is_per_channel) {
                            try ik.encodeResidualAddRmsNormFwhtI8Pc(&enc, cur_in, BufferSlice.whole(&self.sub_out), BufferSlice.whole(&w.post_attention_layernorm), cur_out, x_i8, x_sc, seq_len, d, cfg.rms_norm_eps, w8_seed);
                        } else {
                            try ik.encodeResidualAddRmsNormFwhtI8B256(&enc, cur_in, BufferSlice.whole(&self.sub_out), BufferSlice.whole(&w.post_attention_layernorm), cur_out, x_i8, x_sc, seq_len, d, cfg.rms_norm_eps, w8_seed);
                        }
                        enc.memoryBarrier();
                        if (ik.hasW8A8Stacked()) {
                            try self.encodeW8A8PcStacked4OrSingleRead(ik, &enc, x_i8, x_sc, &bank.mlp_gate_up_bank, BufferSlice.whole(&self.ffn_gate), BufferSlice.whole(&self.ffn_up), null, null, seq_len);
                        } else if (bank.mlp_gate_up_bank.is_per_channel) {
                            _ = try self.encodeW8A8PcMatmulOrSingleRead(ik, &enc, x_i8, x_sc, w8.mlp_gate.weightsSlice(), w8.mlp_gate.scalesSlice(), null, BufferSlice.whole(&self.ffn_gate), seq_len, ff, d);
                            _ = try self.encodeW8A8PcMatmulOrSingleRead(ik, &enc, x_i8, x_sc, w8.mlp_up.weightsSlice(), w8.mlp_up.scalesSlice(), null, BufferSlice.whole(&self.ffn_up), seq_len, ff, d);
                        } else {
                            try ik.encodeMatmulI8W8A8HadamardB256(&enc, x_i8, x_sc, w8.mlp_gate.weightsSlice(), w8.mlp_gate.scalesSlice(), null, BufferSlice.whole(&self.ffn_gate), seq_len, ff, d);
                            try ik.encodeMatmulI8W8A8HadamardB256(&enc, x_i8, x_sc, w8.mlp_up.weightsSlice(), w8.mlp_up.scalesSlice(), null, BufferSlice.whole(&self.ffn_up), seq_len, ff, d);
                        }
                        enc.memoryBarrier();
                        if (w8.mlp_down.is_per_channel) {
                            if (seq_len <= 16 and ff >= 8192 and self.w8a8_part_amax != null) {
                                try ik.encodeSiluMulFwhtI8PcSplit(&enc, BufferSlice.whole(&self.ffn_gate), BufferSlice.whole(&self.ffn_up), BufferSlice.whole(&self.ffn_gate), BufferSlice.whole(&self.w8a8_part_amax.?), x_i8, x_sc, seq_len, ff, w8_seed);
                            } else {
                                try ik.encodeSiluMulFwhtI8Pc(&enc, BufferSlice.whole(&self.ffn_gate), BufferSlice.whole(&self.ffn_up), x_i8, x_sc, seq_len, ff, w8_seed);
                            }
                            enc.memoryBarrier();
                            if (try self.encodeW8A8PcMatmulOrSingleRead(ik, &enc, x_i8, x_sc, w8.mlp_down.weightsSlice(), w8.mlp_down.scalesSlice(), cur_out, cur_in, seq_len, d, ff)) {
                                enc.memoryBarrier();
                            } else {
                                try ik.encodeMatmulI8W8A8Pc(&enc, x_i8, x_sc, w8.mlp_down.weightsSlice(), w8.mlp_down.scalesSlice(), null, BufferSlice.whole(&self.sub_out), seq_len, d, ff);
                                enc.memoryBarrier();
                                if (defer_next_mlp_res) {
                                    deferred_mlp_res = true;
                                } else {
                                    try self.photon_kernels.encodeResidualAdd(&enc, cur_out, BufferSlice.whole(&self.sub_out), cur_in, seq_len * d);
                                    enc.memoryBarrier();
                                }
                            }
                        } else {
                            try ik.encodeSiluMulFwhtI8B256(&enc, BufferSlice.whole(&self.ffn_gate), BufferSlice.whole(&self.ffn_up), x_i8, x_sc, seq_len, ff, w8_seed);
                            enc.memoryBarrier();
                            if (seq_len < 64 and ik.hasW8A8NarrowAddResidual()) {
                                try ik.encodeMatmulI8W8A8HadamardB256NarrowAddResidual(&enc, x_i8, x_sc, w8.mlp_down.weightsSlice(), w8.mlp_down.scalesSlice(), null, cur_out, cur_in, seq_len, d, ff);
                                enc.memoryBarrier();
                            } else {
                                try ik.encodeMatmulI8W8A8HadamardB256(&enc, x_i8, x_sc, w8.mlp_down.weightsSlice(), w8.mlp_down.scalesSlice(), null, BufferSlice.whole(&self.sub_out), seq_len, d, ff);
                                enc.memoryBarrier();
                                if (defer_next_mlp_res) {
                                    deferred_mlp_res = true;
                                } else {
                                    try self.photon_kernels.encodeResidualAdd(&enc, cur_out, BufferSlice.whole(&self.sub_out), cur_in, seq_len * d);
                                    enc.memoryBarrier();
                                }
                            }
                        }
                    } else {
                        if (seq_len == 1 and w.o_proj == .i8) {
                            try metal_mod.encodeLinearAddResidualDispatch(self.photon_kernels, self.qwen38_kernels, self.int8_kernels, &enc, BufferSlice.whole(&self.attn_out), attn_f16, &w.o_proj, cur_in, BufferSlice.whole(&self.sub_out), cur_out, seq_len, d, q_dim);
                            enc.memoryBarrier();
                            try self.photon_kernels.encodeRmsNorm(&enc, cur_out, BufferSlice.whole(&w.post_attention_layernorm), BufferSlice.whole(&self.normed), seq_len, d, cfg.rms_norm_eps);
                            enc.memoryBarrier();
                        } else {
                            try metal_mod.encodeLinearDispatch(self.photon_kernels, self.qwen38_kernels, self.int8_kernels, &enc, BufferSlice.whole(&self.attn_out), attn_f16, &w.o_proj, BufferSlice.whole(&self.sub_out), seq_len, d, q_dim);
                            enc.memoryBarrier();
                            if (use_nax_f16) {
                                try self.photon_kernels.encodeResidualAddRmsNormToF16(&enc, cur_in, BufferSlice.whole(&self.sub_out), BufferSlice.whole(&w.post_attention_layernorm), cur_out, BufferSlice.whole(&self.normed_f16), seq_len, d, cfg.rms_norm_eps);
                            } else {
                                try self.photon_kernels.encodeResidualAddRmsNorm(&enc, cur_in, BufferSlice.whole(&self.sub_out), BufferSlice.whole(&w.post_attention_layernorm), cur_out, BufferSlice.whole(&self.normed), seq_len, d, cfg.rms_norm_eps);
                            }
                            enc.memoryBarrier();
                        }

                        try metal_mod.encodeSwiGluMlp(self.photon_kernels, self.qwen38_kernels, self.int8_kernels, &enc, BufferSlice.whole(&self.normed), nf16, &w.mlp_gate, &w.mlp_up, &w.mlp_down, cur_out, BufferSlice.whole(&self.ffn_gate), BufferSlice.whole(&self.ffn_up), if (use_nax_f16) BufferSlice.whole(&self.ffn_f16) else null, BufferSlice.whole(&self.sub_out), cur_in, seq_len, d, ff);
                        enc.memoryBarrier();
                    }
                },
            }

            if (self.num_tap_layers > 0) {
                if (self.tap_hidden_buf) |*tb| {
                    var tapped = false;
                    for (0..self.num_tap_layers) |ti| {
                        if (self.tap_layers[ti] == li) {
                            try self.qwen38_kernels.encodeTapHiddenCopy(
                                &enc,
                                cur_in,
                                BufferSlice.whole(tb),
                                seq_len,
                                d,
                                self.num_tap_layers,
                                ti,
                                verify_row_offset,
                            );
                            tapped = true;
                        }
                    }
                    if (tapped) enc.memoryBarrier();
                }
            }
        }

        if (self.capture_mtp_hiddens and !all_logits) {
            try self.photon_kernels.encodeRmsNorm(
                &enc,
                BufferSlice.whole(&self.hidden_a),
                BufferSlice.whole(&self.weights.final_norm),
                BufferSlice.whole(&self.mtp_prefill_normed_buf.?),
                seq_len,
                d,
                cfg.rms_norm_eps,
            );
            enc.memoryBarrier();
        }

        if (compute_logits) {
            if (all_logits) {
                const norm_dst = BufferSlice.at(&self.verify_normed_hidden_buf.?, @as(u64, @intCast(verify_row_offset * d * @sizeOf(f32))));
                try self.photon_kernels.encodeRmsNorm(&enc, BufferSlice.whole(&self.hidden_a), BufferSlice.whole(&self.weights.final_norm), norm_dst, seq_len, d, cfg.rms_norm_eps);
                enc.memoryBarrier();

                const use_dual_lm_head = self.weights.lm_head != null and self.weights.lm_head.? == .i8 and
                    self.weights.lm_head.?.i8.scheme == .per_row and
                    seq_len >= 5 and seq_len <= Int8KernelLib.dual_fp16_max_m and
                    self.int8_kernels != null and self.int8_kernels.?.hasDualFp16Nax() and
                    (!self.weights.lm_head.?.i8.is_hint8 or (d % 256) == 0);
                const can_fused_argmax_all = allow_fused_argmax and post_op == .argmax and
                    !use_dual_lm_head and
                    self.weights.lm_head != null and self.weights.lm_head.? == .i8 and
                    !self.weights.lm_head.?.i8.is_hint8 and self.weights.lm_head.?.i8.scheme == .per_row and
                    ((seq_len >= 5 and self.fast_kernels.hasLmHeadArgmaxNaxF16() and self.int8_kernels != null and (d % 64) == 0) or
                        (seq_len <= 4 and (d % 16) == 0));

                if (can_fused_argmax_all) {
                    const lm_i8 = &self.weights.lm_head.?.i8;
                    if (seq_len >= 5) {
                        try self.int8_kernels.?.encodeCastF32ToF16(&enc, norm_dst, BufferSlice.whole(&self.normed_f16), seq_len * d);
                        enc.memoryBarrier();
                        try self.fast_kernels.encodeLmHeadArgmaxNaxF16(
                            &enc,
                            BufferSlice.whole(&self.normed_f16),
                            lm_i8.weightsSlice(),
                            lm_i8.scalesSlice(),
                            BufferSlice.whole(&self.argmax_vals),
                            BufferSlice.whole(&self.argmax_idxs),
                            BufferSlice.whole(&self.argmax_out),
                            seq_len,
                            cfg.vocab_size,
                            d,
                        );
                    } else {
                        try self.fast_kernels.encodeLmHeadArgmaxSmallMF32(
                            &enc,
                            norm_dst,
                            lm_i8.weightsSlice(),
                            lm_i8.scalesSlice(),
                            BufferSlice.whole(&self.argmax_vals),
                            BufferSlice.whole(&self.argmax_idxs),
                            BufferSlice.whole(&self.argmax_out),
                            seq_len,
                            cfg.vocab_size,
                            d,
                        );
                    }
                } else {
                    const logits_dst = BufferSlice.at(&self.verify_logits_buf.?, @as(u64, @intCast(verify_row_offset * cfg.vocab_size * @sizeOf(f32))));
                    if (use_dual_lm_head) {
                        const ik = self.int8_kernels.?;
                        const lm_i8 = &self.weights.lm_head.?.i8;
                        const x_dual = BufferSlice.whole(&self.normed_f16);
                        if (lm_i8.is_hint8) {
                            try ik.encodeRotateHint8DualFp16(&enc, norm_dst, x_dual, seq_len, d, lm_i8.hint8_seed);
                        } else {
                            try ik.encodePackDualFp16(&enc, norm_dst, x_dual, seq_len, d);
                        }
                        enc.memoryBarrier();
                        try ik.encodeMatmulI8DualFp16Pc(&enc, x_dual, lm_i8.weightsSlice(), lm_i8.scalesSlice(), null, logits_dst, seq_len, cfg.vocab_size, d);
                    } else if (self.weights.lm_head) |*h| {
                        var lm_f16: ?BufferSlice = null;
                        // Empirically tuned on M5 Max (248320x5120): M=2..4 scalar small_m hits 581 GB/s,
                        // while M>=5 NAX FP16 (522 GB/s) beats small_m8 by 1.15x-1.89x.
                        if ((use_dual_fp16 or use_nax_f16 or use_w8a8 or use_hint8_decode) and h.* == .i8 and !h.i8.is_hint8 and seq_len >= 5 and has_nax_f16) {
                            try self.int8_kernels.?.encodeCastF32ToF16(&enc, norm_dst, BufferSlice.whole(&self.normed_f16), seq_len * d);
                            enc.memoryBarrier();
                            lm_f16 = BufferSlice.whole(&self.normed_f16);
                        }
                        try metal_mod.encodeLinearDispatch(self.photon_kernels, self.qwen38_kernels, self.int8_kernels, &enc, norm_dst, lm_f16, h, logits_dst, seq_len, cfg.vocab_size, d);
                    } else {
                        try self.photon_kernels.encodeLinear(&enc, norm_dst, BufferSlice.whole(&self.weights.embed_tokens), null, logits_dst, seq_len, cfg.vocab_size, d);
                    }
                    switch (post_op) {
                        .none => {},
                        .argmax => {
                            enc.memoryBarrier();
                            try self.photon_kernels.encodeArgmaxBatched(
                                &enc,
                                logits_dst,
                                BufferSlice.whole(&self.argmax_vals),
                                BufferSlice.whole(&self.argmax_idxs),
                                BufferSlice.whole(&self.argmax_out),
                                seq_len,
                                cfg.vocab_size,
                            );
                        },
                        .topk => |tk| {
                            const tb = &self.verify_topk_bufs.?;
                            enc.memoryBarrier();
                            if (tk.apply_penalties) {
                                try self.qwen38_kernels.encodeApplyPenaltiesVerifyF32(
                                    &enc,
                                    logits_dst,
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
                            try self.qwen38_kernels.encodeTopkSplitVF32(
                                &enc,
                                logits_dst,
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
                        .topk_stats => |tks| {
                            const tb = &self.verify_topk_bufs.?;
                            enc.memoryBarrier();
                            if (tks.apply_penalties) {
                                try self.qwen38_kernels.encodeApplyPenaltiesVerifyF32(
                                    &enc,
                                    logits_dst,
                                    BufferSlice.whole(&tb.pen_base),
                                    BufferSlice.whole(&tb.pen_draft),
                                    seq_len,
                                    cfg.vocab_size,
                                    tks.num_base_pen,
                                    tks.num_draft_pen,
                                    tks.rep_penalty,
                                    tks.pres_penalty,
                                    tks.freq_penalty,
                                );
                                enc.memoryBarrier();
                            }
                            try self.qwen38_kernels.encodeTopkSplitVStatsF32(
                                &enc,
                                logits_dst,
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
                                tks.top_k,
                                tks.inv_temp,
                            );
                        },
                    }
                }
            } else {
                const last_row_off: u64 = @intCast((seq_len - 1) * d * @sizeOf(f32));
                const last_normed = if (self.capture_mtp_hiddens)
                    BufferSlice.at(&self.mtp_prefill_normed_buf.?, last_row_off)
                else blk: {
                    const last_hidden = BufferSlice.at(&self.hidden_a, last_row_off);
                    try self.photon_kernels.encodeRmsNorm(&enc, last_hidden, BufferSlice.whole(&self.weights.final_norm), BufferSlice.whole(&self.normed), 1, d, cfg.rms_norm_eps);
                    enc.memoryBarrier();
                    break :blk BufferSlice.whole(&self.normed);
                };
                const can_fused_argmax_single = allow_fused_argmax and post_op == .argmax and
                    self.weights.lm_head != null and self.weights.lm_head.? == .i8 and
                    !self.weights.lm_head.?.i8.is_hint8 and self.weights.lm_head.?.i8.scheme == .per_row and
                    (d % 16) == 0;
                if (can_fused_argmax_single) {
                    const lm_i8 = &self.weights.lm_head.?.i8;
                    try self.fast_kernels.encodeLmHeadArgmaxSmallMF32(
                        &enc,
                        last_normed,
                        lm_i8.weightsSlice(),
                        lm_i8.scalesSlice(),
                        BufferSlice.whole(&self.argmax_vals),
                        BufferSlice.whole(&self.argmax_idxs),
                        BufferSlice.whole(&self.argmax_out),
                        1,
                        cfg.vocab_size,
                        d,
                    );
                } else {
                    if (self.weights.lm_head) |*h| {
                        try metal_mod.encodeLinearDispatch(self.photon_kernels, self.qwen38_kernels, self.int8_kernels, &enc, last_normed, null, h, BufferSlice.whole(&self.logits_buf), 1, cfg.vocab_size, d);
                    } else {
                        try self.photon_kernels.encodeLinear(&enc, last_normed, BufferSlice.whole(&self.weights.embed_tokens), null, BufferSlice.whole(&self.logits_buf), 1, cfg.vocab_size, d);
                    }
                    switch (post_op) {
                        .none => {},
                        .argmax => {
                            enc.memoryBarrier();
                            try self.photon_kernels.encodeArgmax(
                                &enc,
                                BufferSlice.whole(&self.logits_buf),
                                BufferSlice.whole(&self.argmax_vals),
                                BufferSlice.whole(&self.argmax_idxs),
                                BufferSlice.whole(&self.argmax_out),
                                cfg.vocab_size,
                            );
                        },
                        .topk => |tk| {
                            const tb = &self.verify_topk_bufs.?;
                            enc.memoryBarrier();
                            if (tk.apply_penalties) {
                                try self.qwen38_kernels.encodeApplyPenaltiesVerifyF32(
                                    &enc,
                                    BufferSlice.whole(&self.logits_buf),
                                    BufferSlice.whole(&tb.pen_base),
                                    BufferSlice.whole(&tb.pen_draft),
                                    1,
                                    cfg.vocab_size,
                                    tk.num_base_pen,
                                    tk.num_draft_pen,
                                    tk.rep_penalty,
                                    tk.pres_penalty,
                                    tk.freq_penalty,
                                );
                                enc.memoryBarrier();
                            }
                            try self.qwen38_kernels.encodeTopkSplitVF32(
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
                                tk.top_k,
                            );
                        },
                        .topk_stats => |tks| {
                            const tb = &self.verify_topk_bufs.?;
                            enc.memoryBarrier();
                            if (tks.apply_penalties) {
                                try self.qwen38_kernels.encodeApplyPenaltiesVerifyF32(
                                    &enc,
                                    BufferSlice.whole(&self.logits_buf),
                                    BufferSlice.whole(&tb.pen_base),
                                    BufferSlice.whole(&tb.pen_draft),
                                    1,
                                    cfg.vocab_size,
                                    tks.num_base_pen,
                                    tks.num_draft_pen,
                                    tks.rep_penalty,
                                    tks.pres_penalty,
                                    tks.freq_penalty,
                                );
                                enc.memoryBarrier();
                            }
                            try self.qwen38_kernels.encodeTopkSplitVStatsF32(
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
                                1,
                                cfg.vocab_size,
                                tks.top_k,
                                tks.inv_temp,
                            );
                        },
                    }
                }
            }
        }

        enc.end();
        if (all_logits and verify_row_offset != 0) {
            // Only needed if a multi-chunk verify ever writes at non-zero row offset;
            // single-chunk verify leaves rows intact in `hidden_a` (`lastRawHiddenSlice`).
            try cmd.encodeBlitCopy(
                &self.hidden_a,
                0,
                &self.verify_raw_hidden_buf.?,
                @as(u64, @intCast(verify_row_offset * d * @sizeOf(f32))),
                @as(u64, @intCast(seq_len * d * @sizeOf(f32))),
            );
        }
        if (async_submit and !compute_logits and !all_logits and mm_input == null and is_exact and self.num_tap_layers == 0 and !self.capture_mtp_hiddens) {
            try cmd.commit();
            try self.waitInFlightPrefill();
            self.in_flight_prefill_cmd = cmd;
            cmd_owned = false;
            self.tok_buf_idx ^= 1;
        } else {
            try cmd.commit();
            try self.waitInFlightPrefill();
            _ = try cmd.wait(null, "qwen38_hybrid_step");
        }
        self.pending_gdn_replay_count = 0;
        self.pending_gdn_replay_compact = false;
        self.last_verify_ping_pong = use_gdn_ping_pong;
        if (use_dvsplit_pingpong) {
            self.gdn_cap_slot = write_cap_slot;
            self.last_verify_dvsplit = true;
        } else {
            self.last_verify_dvsplit = false;
        }
        if (capture_pending) {
            self.pending_snapshot_capture = false;
        }
        if (!is_exact) {
            if (num_refresh == 0) {
                self.chunk_fill += seq_len;
            } else {
                self.chunk_fill = ((self.pos + seq_len - 1) % b_chunk) + 1;
                self.active_chunk_idx = last_chunk;
            }
        }
        self.pos += seq_len;
        self.last_chunk_len = seq_len;
        self.last_all_logits = all_logits;
        self.tap_last_rows = if (self.num_tap_layers > 0) (verify_row_offset + seq_len) else 0;
        self.mtp_prefill_rows = if (self.capture_mtp_hiddens and !all_logits) seq_len else 0;
    }

    // =========================================================================
    // Continuous Batching: Lazy Slot Pool, Packed Prefill & Speculative Verify
    // =========================================================================

    pub fn supportsBatchSlots(self: *const Qwen38HybridPhotonSession) bool {
        return self.hcfg.recall_mode == .exact;
    }

    pub fn batchSlotPos(self: *const Qwen38HybridPhotonSession, slot_idx: usize) usize {
        if (slot_idx >= MAX_BATCH_SLOTS) return 0;
        if (self.batch_slots[slot_idx]) |*sl| return sl.pos;
        return 0;
    }

    pub fn ensureBatchSlot(self: *Qwen38HybridPhotonSession, slot_idx: usize) MetalRuntimeError!void {
        if (!self.supportsBatchSlots() or slot_idx >= MAX_BATCH_SLOTS) return error.InvalidConfig;
        if (self.batch_slots[slot_idx] != null) return;

        const cfg = &self.weights.config;
        const eff_blk = self.hcfg.effectiveBlockSize();
        const init_kv = @max(eff_blk, @min(self.max_seq, BATCH_SLOT_INIT_KV));

        var gdn_pool = try metal_mod.GdnStatePool.init(self.device, cfg);
        errdefer gdn_pool.deinit();

        const full_kv = try self.allocator.alloc(MetalExactRecallFullState, self.num_full_layers);
        var built: usize = 0;
        errdefer {
            for (full_kv[0..built]) |*kv| kv.deinit();
            self.allocator.free(full_kv);
        }
        for (0..self.num_full_layers) |fi| {
            full_kv[fi] = try MetalExactRecallFullState.init(
                self.device,
                cfg,
                init_kv,
                eff_blk,
                self.exact_fine_format,
            );
            built += 1;
        }
        const kv_cap = if (self.num_full_layers > 0) full_kv[0].padded_seq else self.max_seq;

        self.batch_slots[slot_idx] = .{
            .active = false,
            .pos = 0,
            .kv_cap = kv_cap,
            .pending_gdn_zero = true,
            .pending_gdn_replay_count = 0,
            .last_verify_ping_pong = false,
            .last_verify_m = 0,
            .gdn_pool = gdn_pool,
            .gdn_verify = null,
            .full_kv = full_kv,
        };
    }

    pub fn resetBatchSlot(self: *Qwen38HybridPhotonSession, slot_idx: usize) MetalRuntimeError!void {
        try self.ensureBatchSlot(slot_idx);
        const sl = &self.batch_slots[slot_idx].?;
        sl.active = true;
        sl.pos = 0;
        sl.pending_gdn_zero = true;
        sl.pending_gdn_replay_count = 0;
        sl.pending_gdn_replay_compact = false;
        sl.gdn_cap_slot = 0;
        sl.last_verify_dvsplit = false;
        sl.last_verify_ping_pong = false;
        sl.last_verify_m = 0;
    }

    pub fn releaseBatchSlot(self: *Qwen38HybridPhotonSession, slot_idx: usize) void {
        if (slot_idx >= MAX_BATCH_SLOTS) return;
        if (self.batch_slots[slot_idx]) |*sl| {
            sl.active = false;
            sl.pos = 0;
            sl.pending_gdn_zero = true;
            sl.pending_gdn_replay_count = 0;
            sl.pending_gdn_replay_compact = false;
            sl.gdn_cap_slot = 0;
            sl.last_verify_dvsplit = false;
            sl.last_verify_ping_pong = false;
            sl.last_verify_m = 0;
            const eff_blk = self.hcfg.effectiveBlockSize();
            const init_slot_cap = @max(eff_blk, @min(self.max_seq, BATCH_SLOT_INIT_KV));
            if (slot_idx != 0 or sl.kv_cap > init_slot_cap) {
                sl.deinit(self.allocator);
                self.batch_slots[slot_idx] = null;
            }
        }
    }

    fn ensureBatchSlotVerifySnapshot(self: *Qwen38HybridPhotonSession, sl: *BatchSlotState) MetalRuntimeError!void {
        if (sl.gdn_verify == null) {
            sl.gdn_verify = try metal_mod.GdnVerifySnapshot.init(
                self.allocator,
                self.device,
                &self.weights.config,
                MAX_BATCH_VERIFY_M,
            );
        }
    }

    fn commitPendingSlotPingPongSwap(sl: *BatchSlotState) void {
        if (!sl.last_verify_ping_pong) return;
        if (sl.gdn_verify) |*gv| {
            sl.gdn_pool.swapWith(&gv.pool);
        }
        sl.last_verify_ping_pong = false;
    }

    fn exactKvRowBytes(format: FineKvFormat, hd: usize) usize {
        return switch (format) {
            .f32 => hd * @sizeOf(f32),
            .i8 => hd * @sizeOf(i8),
            .q4 => ((hd + Q4_GROUP_SIZE - 1) / Q4_GROUP_SIZE) * Q4_GROUP_BYTES,
        };
    }

    fn encodeCopyExactFullKv(
        blit: *metal.BlitEncoder,
        src: *const MetalExactRecallFullState,
        dst: *const MetalExactRecallFullState,
        n_kv: usize,
        hd: usize,
        copy_pos: usize,
    ) MetalError!void {
        if (copy_pos == 0) return;
        const row_bytes = exactKvRowBytes(src.format, hd);
        const kv_copy_bytes: u64 = @intCast(copy_pos * row_bytes);
        const scale_copy_bytes: u64 = @intCast(copy_pos * @sizeOf(f32));
        const done_blocks = copy_pos / src.block_size;
        const bounds_copy_bytes: u64 = @intCast(done_blocks * hd * 4);

        for (0..n_kv) |h| {
            const src_kv_off: u64 = @intCast(h * src.padded_seq * row_bytes);
            const dst_kv_off: u64 = @intCast(h * dst.padded_seq * row_bytes);
            try blit.copy(&src.k_fine, src_kv_off, &dst.k_fine, dst_kv_off, kv_copy_bytes);
            try blit.copy(&src.v_fine, src_kv_off, &dst.v_fine, dst_kv_off, kv_copy_bytes);
            if (src.format == .i8) {
                const src_sc_off: u64 = @intCast(h * src.padded_seq * @sizeOf(f32));
                const dst_sc_off: u64 = @intCast(h * dst.padded_seq * @sizeOf(f32));
                try blit.copy(&src.k_scales.?, src_sc_off, &dst.k_scales.?, dst_sc_off, scale_copy_bytes);
                try blit.copy(&src.v_scales.?, src_sc_off, &dst.v_scales.?, dst_sc_off, scale_copy_bytes);
            }
            if (done_blocks > 0) {
                const src_b_off: u64 = @intCast(h * src.max_blocks * hd * 4);
                const dst_b_off: u64 = @intCast(h * dst.max_blocks * hd * 4);
                try blit.copy(&src.k_bounds, src_b_off, &dst.k_bounds, dst_b_off, bounds_copy_bytes);
            }
        }
    }

    fn ensureSlotKvCapacity(self: *Qwen38HybridPhotonSession, slot_idx: usize, needed_pos: usize) MetalRuntimeError!void {
        if (needed_pos > self.max_seq) return error.ContextLengthExceeded;
        const sl = &(self.batch_slots[slot_idx] orelse return error.InvalidConfig);
        if (needed_pos <= sl.kv_cap or self.num_full_layers == 0) return;

        const cfg = &self.weights.config;
        const eff_blk = self.hcfg.effectiveBlockSize();
        const doubled = @min(self.max_seq, sl.kv_cap * 2);
        const new_target = @min(self.max_seq, @max(needed_pos, doubled));

        const new_kv = try self.allocator.alloc(MetalExactRecallFullState, self.num_full_layers);
        var built: usize = 0;
        errdefer {
            for (new_kv[0..built]) |*kv| kv.deinit();
            self.allocator.free(new_kv);
        }
        for (0..self.num_full_layers) |fi| {
            new_kv[fi] = try MetalExactRecallFullState.init(
                self.device,
                cfg,
                new_target,
                eff_blk,
                self.exact_fine_format,
            );
            built += 1;
        }

        if (sl.pos > 0) {
            var cmd = try self.device.beginCommandBuffer();
            defer cmd.deinit();
            {
                var blit = try cmd.beginBlitEncoder();
                errdefer blit.end();
                for (0..self.num_full_layers) |fi| {
                    try encodeCopyExactFullKv(&blit, &sl.full_kv[fi], &new_kv[fi], cfg.num_key_value_heads, cfg.head_dim, sl.pos);
                }
                blit.end();
            }
            _ = try cmd.commitAndWait(null, "qwen38_batch_kv_grow");
        }

        for (sl.full_kv) |*old| old.deinit();
        self.allocator.free(sl.full_kv);
        sl.full_kv = new_kv;
        sl.kv_cap = new_kv[0].padded_seq;
    }

    fn ensureBatchLogitsBuffer(self: *Qwen38HybridPhotonSession, rows: usize) MetalRuntimeError!void {
        if (rows <= self.batch_logits_cap and self.batch_logits_buf != null) return;
        const cap = @max(rows, @max(self.batch_logits_cap * 2, @as(usize, 8)));
        const new_buf = try self.device.allocShared(cap * self.weights.config.vocab_size * @sizeOf(f32));
        if (self.batch_logits_buf) |*old| old.deinit();
        self.batch_logits_buf = new_buf;
        self.batch_logits_cap = cap;
    }

    fn ensureBatchArgmaxBuffers(self: *Qwen38HybridPhotonSession, rows: usize) MetalRuntimeError!void {
        if (rows <= self.batch_argmax_cap and self.batch_argmax_out != null) return;
        const cap = @max(rows, @max(self.batch_argmax_cap * 2, @as(usize, 16)));
        const argmax_blocks = @max(metal.photon_kernels.ARGMAX_MAX_BLOCKS, fast_mod.LM_HEAD_ARGMAX_MAX_BLOCKS);
        var vals = try self.device.allocPrivate(cap * argmax_blocks * @sizeOf(f32));
        errdefer vals.deinit();
        var idxs = try self.device.allocPrivate(cap * argmax_blocks * @sizeOf(u32));
        errdefer idxs.deinit();
        const out = try self.device.allocShared(cap * @sizeOf(u32));

        if (self.batch_argmax_out) |*old| old.deinit();
        if (self.batch_argmax_idxs) |*old| old.deinit();
        if (self.batch_argmax_vals) |*old| old.deinit();
        self.batch_argmax_vals = vals;
        self.batch_argmax_idxs = idxs;
        self.batch_argmax_out = out;
        self.batch_argmax_cap = cap;
    }

    fn ensureBatchSplitKBuffers(self: *Qwen38HybridPhotonSession) MetalRuntimeError!void {
        if (self.batch_splitk_partial_out != null) return;
        const cfg = &self.weights.config;
        const slot_q_splits: usize = 128;
        const total_q_splits = MAX_BATCH_SLOTS * slot_q_splits;
        var po = try self.device.allocPrivate(total_q_splits * cfg.num_attention_heads * cfg.head_dim * @sizeOf(f32));
        errdefer po.deinit();
        const pml = try self.device.allocPrivate(total_q_splits * cfg.num_attention_heads * 2 * @sizeOf(f32));
        self.batch_splitk_partial_out = po;
        self.batch_splitk_partial_ml = pml;
        self.batch_splitk_slot_q_splits = slot_q_splits;
    }

    /// Encodes main-session GDN + Exact KV handover blits into an already-open `BlitEncoder`
    /// so target, DFlash-2, and MTP handovers fuse into ONE GPU CommandBuffer + ONE wait.
    pub fn encodeHandoverMainToBatchSlot(
        self: *Qwen38HybridPhotonSession,
        slot_idx: usize,
        blit: *metal.BlitEncoder,
    ) MetalRuntimeError!void {
        if (!self.supportsBatchSlots() or slot_idx >= MAX_BATCH_SLOTS) return error.InvalidConfig;
        try self.waitInFlightPrefill();
        self.commitPendingPingPongSwap();
        if (self.pending_gdn_replay_count > 0) {
            try self.flushPendingGdnReplay();
        }
        try self.resetBatchSlot(slot_idx);
        try self.ensureSlotKvCapacity(slot_idx, self.pos);

        const sl = &self.batch_slots[slot_idx].?;
        const cfg = &self.weights.config;
        if (!self.pending_gdn_zero) {
            try self.gdn_pool.encodeCopyTo(blit, &sl.gdn_pool);
            for (self.layer_to_full_idx, 0..) |fi_opt, li| {
                if (fi_opt) |fi| {
                    try encodeCopyExactFullKv(
                        blit,
                        &self.layer_states[li].full_attention.exact,
                        &sl.full_kv[fi],
                        cfg.num_key_value_heads,
                        cfg.head_dim,
                        self.pos,
                    );
                }
            }
        }
    }

    pub fn finishHandoverMainToBatchSlot(self: *Qwen38HybridPhotonSession, slot_idx: usize) void {
        if (slot_idx >= MAX_BATCH_SLOTS) return;
        const sl = &(self.batch_slots[slot_idx] orelse return);
        sl.pos = self.pos;
        sl.active = true;
        sl.pending_gdn_zero = self.pending_gdn_zero;
        sl.pending_gdn_replay_count = 0;
        sl.pending_gdn_replay_compact = false;
        sl.gdn_cap_slot = 0;
        sl.last_verify_dvsplit = false;
        sl.last_verify_ping_pong = false;
        sl.last_verify_m = 0;
    }

    /// Copies the main single-stream session's live GDN + Exact KV state into `batch_slots[slot_idx]`
    /// so an in-progress single-stream request can seamlessly join a continuous batch on peer arrival.
    pub fn handoverMainToBatchSlot(self: *Qwen38HybridPhotonSession, slot_idx: usize) MetalRuntimeError!void {
        var cmd = try self.device.beginCommandBuffer();
        defer cmd.deinit();
        var blit = try cmd.beginBlitEncoder();
        errdefer blit.end();
        try self.encodeHandoverMainToBatchSlot(slot_idx, &blit);
        blit.end();
        _ = try cmd.commitAndWait(null, "qwen38_handover_to_batch");
        self.finishHandoverMainToBatchSlot(slot_idx);
    }

    pub fn encodeRestorePrefixCheckpointToBatchSlot(
        self: *Qwen38HybridPhotonSession,
        slot_idx: usize,
        ckpt_slot: usize,
        blit: *metal.BlitEncoder,
    ) MetalRuntimeError!void {
        if (!self.supportsBatchSlots() or slot_idx >= MAX_BATCH_SLOTS or ckpt_slot >= MAX_PREFIX_CHECKPOINTS) {
            return error.InvalidConfig;
        }
        if (!self.prefixCheckpointHasFullKv(ckpt_slot)) return error.InvalidConfig;
        const ckpt = &(self.prefix_checkpoints[ckpt_slot] orelse return error.InvalidConfig);
        if (ckpt.saved_pos == 0 or ckpt.saved_pos > self.max_seq) return error.InvalidConfig;

        try self.resetBatchSlot(slot_idx);
        try self.ensureSlotKvCapacity(slot_idx, ckpt.saved_pos);

        const sl = &self.batch_slots[slot_idx].?;
        const cfg = &self.weights.config;
        if (ckpt.num_lin_layers > 0) {
            try ckpt.encodeRestoreBlitsInto(blit, &sl.gdn_pool);
        }
        if (self.prefix_full_kv[ckpt_slot]) |snaps| {
            for (0..self.num_full_layers) |fi| {
                try snaps[fi].encodeCopyToExactState(blit, &sl.full_kv[fi], cfg.num_key_value_heads, cfg.head_dim);
            }
        }
    }

    pub fn finishRestorePrefixCheckpointToBatchSlot(
        self: *Qwen38HybridPhotonSession,
        slot_idx: usize,
        ckpt_slot: usize,
    ) void {
        if (slot_idx >= MAX_BATCH_SLOTS or ckpt_slot >= MAX_PREFIX_CHECKPOINTS) return;
        const ckpt = &(self.prefix_checkpoints[ckpt_slot] orelse return);
        const sl = &(self.batch_slots[slot_idx] orelse return);
        sl.pos = ckpt.saved_pos;
        sl.active = true;
        sl.pending_gdn_zero = false;
        sl.pending_gdn_replay_count = 0;
        sl.pending_gdn_replay_compact = false;
        sl.gdn_cap_slot = 0;
        sl.last_verify_dvsplit = false;
        sl.last_verify_ping_pong = false;
        sl.last_verify_m = 0;
    }

    /// Restores a self-contained prefix checkpoint (`ckpt_slot`) directly into `batch_slots[slot_idx]`
    /// via ONE GPU BlitEncoder, leaving the main single-stream session and all prefix checkpoints intact!
    pub fn restorePrefixCheckpointToBatchSlot(
        self: *Qwen38HybridPhotonSession,
        slot_idx: usize,
        ckpt_slot: usize,
    ) MetalRuntimeError!void {
        var cmd = try self.device.beginCommandBuffer();
        defer cmd.deinit();
        var blit = try cmd.beginBlitEncoder();
        errdefer blit.end();
        try self.encodeRestorePrefixCheckpointToBatchSlot(slot_idx, ckpt_slot, &blit);
        blit.end();
        _ = try cmd.commitAndWait(null, "qwen38_restore_prefix_to_batch");
        self.finishRestorePrefixCheckpointToBatchSlot(slot_idx, ckpt_slot);
    }

    pub fn encodeSavePrefixCheckpointFromBatchSlot(
        self: *Qwen38HybridPhotonSession,
        batch_slot: usize,
        ckpt_slot: usize,
        blit: *metal.BlitEncoder,
    ) MetalRuntimeError!bool {
        if (!self.supportsBatchSlots() or batch_slot >= MAX_BATCH_SLOTS or ckpt_slot >= MAX_PREFIX_CHECKPOINTS) {
            return false;
        }
        const sl = &(self.batch_slots[batch_slot] orelse return false);
        if (!sl.active or sl.pos == 0 or sl.pending_gdn_zero) return false;

        commitPendingSlotPingPongSwap(sl);
        if (sl.pending_gdn_replay_count > 0) {
            if (sl.gdn_verify) |*gv| {
                var replay_cmd = try self.device.beginCommandBuffer();
                defer replay_cmd.deinit();
                var enc = try replay_cmd.beginComputeEncoderConcurrent();
                errdefer enc.end();
                if (sl.pending_gdn_replay_compact) {
                    try gv.encodeCommitCompactReplayInPlace(
                        &enc,
                        self.qwen38_kernels,
                        self.weights,
                        &sl.gdn_pool,
                        sl.pending_gdn_replay_count,
                        sl.gdn_cap_slot,
                    );
                } else {
                    try gv.encodeReplayPendingInPlace(
                        &enc,
                        self.qwen38_kernels,
                        self.weights,
                        &sl.gdn_pool,
                        sl.pending_gdn_replay_count,
                    );
                }
                enc.end();
                _ = try replay_cmd.commitAndWait(null, "qwen38_batch_slot_flush_replay");
            }
            sl.pending_gdn_replay_count = 0;
            sl.pending_gdn_replay_compact = false;
        }

        if (self.prefix_checkpoints[ckpt_slot] == null) {
            self.prefix_checkpoints[ckpt_slot] = try metal_mod.GdnPrefixCheckpoint.init(self.allocator, self.device, &self.weights.config);
        }
        const ckpt = &self.prefix_checkpoints[ckpt_slot].?;
        self.freePrefixFullKvAt(ckpt_slot);
        ckpt.valid = false;
        ckpt.saved_pos = 0;

        const cfg = &self.weights.config;
        const eff_blk = self.hcfg.effectiveBlockSize();
        var snaps_opt: ?[]ExactFullKvSnapshot = null;
        var needed_bytes: u64 = 0;
        if (self.num_full_layers > 0) {
            const per_layer_bytes = ExactFullKvSnapshot.byteCost(cfg, sl.pos, eff_blk, self.exact_fine_format);
            needed_bytes = per_layer_bytes * @as(u64, @intCast(self.num_full_layers));
            if (self.prefixKvBytesUsed() +| needed_bytes > self.prefix_kv_budget_bytes) {
                return false;
            }
            const snaps = try self.allocator.alloc(ExactFullKvSnapshot, self.num_full_layers);
            var built: usize = 0;
            errdefer {
                for (snaps[0..built]) |*s| s.deinit();
                self.allocator.free(snaps);
            }
            for (0..self.num_full_layers) |fi| {
                snaps[fi] = try ExactFullKvSnapshot.init(self.device, cfg, sl.pos, eff_blk, self.exact_fine_format);
                built += 1;
            }
            snaps_opt = snaps;
        }
        errdefer if (snaps_opt) |snaps| {
            for (snaps) |*s| s.deinit();
            self.allocator.free(snaps);
        };

        if (ckpt.num_lin_layers > 0) {
            try ckpt.encodeCaptureBlitsInto(blit, &sl.gdn_pool);
        }
        if (snaps_opt) |snaps| {
            for (0..self.num_full_layers) |fi| {
                try snaps[fi].encodeCopyFromExactState(blit, &sl.full_kv[fi], cfg.num_key_value_heads, cfg.head_dim);
            }
        }
        self.prefix_full_kv[ckpt_slot] = snaps_opt;
        self.prefix_full_kv_bytes[ckpt_slot] = needed_bytes;
        ckpt.saved_pos = sl.pos;
        return true;
    }

    pub fn finishSavePrefixCheckpointFromBatchSlot(self: *Qwen38HybridPhotonSession, ckpt_slot: usize) void {
        if (ckpt_slot >= MAX_PREFIX_CHECKPOINTS) return;
        if (self.prefix_checkpoints[ckpt_slot]) |*ckpt| {
            ckpt.valid = true;
        }
    }

    /// Captures a self-contained GDN + Full-Attn KV prefix checkpoint from `batch_slots[batch_slot]`
    /// into `prefix_checkpoints[ckpt_slot]` without disturbing the main session. Returns `false` if
    /// the slot is inactive/empty or exceeds `prefix_kv_budget_bytes`.
    pub fn savePrefixCheckpointFromBatchSlot(
        self: *Qwen38HybridPhotonSession,
        batch_slot: usize,
        ckpt_slot: usize,
    ) MetalRuntimeError!bool {
        var cmd = try self.device.beginCommandBuffer();
        defer cmd.deinit();
        var blit = try cmd.beginBlitEncoder();
        errdefer blit.end();
        const ok = try self.encodeSavePrefixCheckpointFromBatchSlot(batch_slot, ckpt_slot, &blit);
        blit.end();
        if (!ok) return false;
        _ = try cmd.commitAndWait(null, "qwen38_save_prefix_from_batch");
        self.finishSavePrefixCheckpointFromBatchSlot(ckpt_slot);
        return true;
    }

    /// Commits `accepted_count` verified tokens for batch slot `slot_idx` after `verifyBatchSlots*`:
    /// - All tokens accepted (`accepted_count == last_verify_m`): zero-blit O(1) ping-pong pool swap!
    /// - Partial acceptance (`accepted_count < last_verify_m`): defers in-place GDN state replay
    ///   to the start of the next batch forward (zero extra sync or blit!).
    pub fn commitBatchSlotVerify(
        self: *Qwen38HybridPhotonSession,
        slot_idx: usize,
        accepted_count: usize,
    ) MetalRuntimeError!void {
        if (slot_idx >= MAX_BATCH_SLOTS) return error.InvalidConfig;
        const sl = &(self.batch_slots[slot_idx] orelse return error.InvalidConfig);
        if (!sl.active) return error.InvalidConfig;
        if (accepted_count > sl.last_verify_m) return error.ContextLengthExceeded;

        if (sl.last_verify_ping_pong) {
            if (accepted_count == sl.last_verify_m and sl.last_verify_m > 0) {
                commitPendingSlotPingPongSwap(sl);
                sl.last_verify_dvsplit = false;
                sl.last_verify_m = 0;
                return;
            }
            sl.last_verify_ping_pong = false;
            const saved_pos = sl.pos - sl.last_verify_m;
            sl.pending_gdn_replay_count = accepted_count;
            sl.pending_gdn_replay_compact = sl.last_verify_dvsplit and accepted_count > 0;
            sl.pos = saved_pos + accepted_count;
            sl.last_verify_m = 0;
            return;
        }
        if (accepted_count < sl.last_verify_m) {
            const saved_pos = sl.pos - sl.last_verify_m;
            sl.pos = saved_pos + accepted_count;
        }
        sl.last_verify_m = 0;
    }

    /// Packed multi-slot prefill (`B in 1..MAX_BATCH_SLOTS`, `sum(tokens_list[b].len) <= max_batch_chunk`):
    /// Concatenates `B` independent prompt chunks into ONE dense 64-layer pass reading ALL weights
    /// ONCE while running per-slot GDN & Exact Full-Attention concurrently! Returns `[n_logits * vocab_size]`
    /// FP32 logits in order of slots with `compute_logits[b] == true`.
    pub fn prefillBatchSlots(
        self: *Qwen38HybridPhotonSession,
        slot_indices: []const usize,
        tokens_list: []const []const u32,
        compute_logits: []const bool,
    ) MetalRuntimeError![]const f32 {
        const res = try self.forwardBatchSlotsInternal(slot_indices, tokens_list, compute_logits, false, .none, false);
        if (res.n_logits == 0) return &.{};
        return (try self.batch_logits_buf.?.asSliceConst(f32))[0 .. res.n_logits * self.weights.config.vocab_size];
    }

    /// Advances one prompt chunk on a single batch slot.
    pub fn prefillSlotChunk(
        self: *Qwen38HybridPhotonSession,
        slot_idx: usize,
        tokens: []const u32,
        compute_logits: bool,
    ) MetalRuntimeError!?[]const f32 {
        const slots = [_]usize{slot_idx};
        const toks = [_][]const u32{tokens};
        const cl = [_]bool{compute_logits};
        const out = try self.prefillBatchSlots(&slots, &toks, &cl);
        return if (compute_logits) out else null;
    }

    /// Batched continuous speculative verification (greedy, GPU argmax):
    /// Each slot `b` submits `1 + k_b` tokens (`lens[b] in 1..16`, `sum(lens) <= max_batch_chunk`).
    /// Returns `[total_m]` argmax token IDs packed in slot order (`row_off[b] .. row_off[b] + lens[b]`).
    /// Caller MUST call `commitBatchSlotVerify(slot_indices[b], accepted_b)` for each slot with `lens[b] >= 2`.
    pub fn verifyBatchSlotsGreedy(
        self: *Qwen38HybridPhotonSession,
        slot_indices: []const usize,
        tokens_list: []const []const u32,
    ) MetalRuntimeError![]const u32 {
        const res = try self.forwardBatchSlotsInternal(slot_indices, tokens_list, null, true, .argmax, true);
        return (try self.batch_argmax_out.?.asSliceConst(u32))[0..res.total_m];
    }

    /// Batched continuous speculative verification (full FP32 logits for stochastic / penalized / masked sampling):
    /// Returns `[total_m * vocab_size]` FP32 logits packed in slot order.
    pub fn verifyBatchSlots(
        self: *Qwen38HybridPhotonSession,
        slot_indices: []const usize,
        tokens_list: []const []const u32,
    ) MetalRuntimeError![]const f32 {
        const res = try self.forwardBatchSlotsInternal(slot_indices, tokens_list, null, true, .none, true);
        return (try self.batch_logits_buf.?.asSliceConst(f32))[0 .. res.total_m * self.weights.config.vocab_size];
    }

    /// Batched GPU Split-V Top-K speculative verification (`top_k in 1..64`, zero penalties):
    /// eliminates up to `63.6 MB/step` of CPU FP32 logit scans during concurrent stochastic decode!
    pub fn verifyBatchSlotsTopK(
        self: *Qwen38HybridPhotonSession,
        slot_indices: []const usize,
        tokens_list: []const []const u32,
        top_k: usize,
    ) MetalRuntimeError!VerifyTopKResult {
        if (top_k == 0 or top_k > TOPK_SPLITV_MAX_K) return error.InvalidConfig;
        var sum_m: usize = 0;
        for (tokens_list) |ts| sum_m += ts.len;
        try self.ensureVerifyTopKBuffersFor(@max(@as(usize, 1), sum_m));
        const tb = &self.verify_topk_bufs.?;
        const res = try self.forwardBatchSlotsInternal(slot_indices, tokens_list, null, true, .{ .topk = .{
            .top_k = top_k,
            .apply_penalties = false,
            .num_base_pen = 0,
            .num_draft_pen = 0,
            .rep_penalty = 1.0,
            .pres_penalty = 0.0,
            .freq_penalty = 0.0,
        } }, true);
        return .{
            .ids = (try tb.out_ids.asSliceConst(u32))[0 .. res.total_m * top_k],
            .vals = (try tb.out_vals.asSliceConst(f32))[0 .. res.total_m * top_k],
            .flags = (try tb.out_flags.asSliceConst(u32))[0..res.total_m],
            .logits = (try self.batch_logits_buf.?.asSliceConst(f32))[0 .. res.total_m * self.weights.config.vocab_size],
            .top_k = top_k,
        };
    }

    /// Batched GPU Split-V Top-K + full-vocab `sum_exp` speculative verification (`top_p < 1.0` / `min_p > 0.0`):
    /// eliminates full-vocab CPU logit scans for concurrent creative / OpenAI default `top_p=0.95` batches!
    pub fn verifyBatchSlotsTopKWithSumExp(
        self: *Qwen38HybridPhotonSession,
        slot_indices: []const usize,
        tokens_list: []const []const u32,
        top_k: usize,
        temperature: f32,
    ) MetalRuntimeError!VerifyTopKStatsResult {
        if (top_k == 0 or top_k > TOPK_SPLITV_MAX_K) return error.InvalidConfig;
        if (!std.math.isFinite(temperature) or temperature <= 0.0) return error.InvalidConfig;
        var sum_m: usize = 0;
        for (tokens_list) |ts| sum_m += ts.len;
        try self.ensureVerifyTopKBuffersFor(@max(@as(usize, 1), sum_m));
        const tb = &self.verify_topk_bufs.?;
        const res = try self.forwardBatchSlotsInternal(slot_indices, tokens_list, null, true, .{ .topk_stats = .{
            .top_k = top_k,
            .inv_temp = 1.0 / temperature,
            .apply_penalties = false,
            .num_base_pen = 0,
            .num_draft_pen = 0,
            .rep_penalty = 1.0,
            .pres_penalty = 0.0,
            .freq_penalty = 0.0,
        } }, true);
        return .{
            .ids = (try tb.out_ids.asSliceConst(u32))[0 .. res.total_m * top_k],
            .vals = (try tb.out_vals.asSliceConst(f32))[0 .. res.total_m * top_k],
            .flags = (try tb.out_flags.asSliceConst(u32))[0..res.total_m],
            .sum_exp = (try tb.out_sum_exp.asSliceConst(f32))[0..res.total_m],
            .logits = (try self.batch_logits_buf.?.asSliceConst(f32))[0 .. res.total_m * self.weights.config.vocab_size],
            .top_k = top_k,
        };
    }

    /// Plain continuous batched decode (`M = B` rows, 1 token per slot), GPU argmax.
    pub fn decodeBatchStepGreedy(
        self: *Qwen38HybridPhotonSession,
        slot_indices: []const usize,
        tokens: []const u32,
    ) MetalRuntimeError![]const u32 {
        if (tokens.len != slot_indices.len or tokens.len > MAX_BATCH_SLOTS) return error.InvalidConfig;
        var slices: [MAX_BATCH_SLOTS][]const u32 = undefined;
        for (0..tokens.len) |bi| slices[bi] = tokens[bi .. bi + 1];
        return self.verifyBatchSlotsGreedy(slot_indices, slices[0..tokens.len]);
    }

    /// Plain continuous batched decode (`M = B` rows, 1 token per slot), full FP32 logits.
    pub fn decodeBatchStep(
        self: *Qwen38HybridPhotonSession,
        slot_indices: []const usize,
        tokens: []const u32,
    ) MetalRuntimeError![]const f32 {
        if (tokens.len != slot_indices.len or tokens.len > MAX_BATCH_SLOTS) return error.InvalidConfig;
        var slices: [MAX_BATCH_SLOTS][]const u32 = undefined;
        for (0..tokens.len) |bi| slices[bi] = tokens[bi .. bi + 1];
        return self.verifyBatchSlots(slot_indices, slices[0..tokens.len]);
    }

    const BatchForwardCounts = struct {
        total_m: usize,
        n_logits: usize,
    };

    fn forwardBatchSlotsInternal(
        self: *Qwen38HybridPhotonSession,
        slot_indices: []const usize,
        tokens_list: []const []const u32,
        compute_logits_opt: ?[]const bool,
        all_logits: bool,
        post_op: metal_mod.PostVerifyOp,
        speculative_verify: bool,
    ) MetalRuntimeError!BatchForwardCounts {
        if (!self.supportsBatchSlots()) return error.InvalidConfig;
        try self.waitInFlightPrefill();
        const b_len = slot_indices.len;
        if (b_len == 0) return error.EmptyPrompt;
        if (b_len > MAX_BATCH_SLOTS or tokens_list.len != b_len) return error.InvalidConfig;
        if (compute_logits_opt) |cl| {
            if (cl.len != b_len) return error.InvalidConfig;
        }

        const cfg = &self.weights.config;
        const d = cfg.hidden_size;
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

        var slot_pos: [MAX_BATCH_SLOTS]usize = undefined;
        var row_off: [MAX_BATCH_SLOTS]usize = undefined;
        var lens: [MAX_BATCH_SLOTS]usize = undefined;
        var slot_ping_pong: [MAX_BATCH_SLOTS]bool = @splat(false);
        var total_m: usize = 0;
        var n_logits: usize = 0;

        for (slot_indices, 0..) |si, bi| {
            if (si >= MAX_BATCH_SLOTS) return error.InvalidConfig;
            for (slot_indices[0..bi]) |prev_si| {
                if (prev_si == si) return error.InvalidConfig;
            }
            const sl = &(self.batch_slots[si] orelse return error.InvalidConfig);
            if (!sl.active) return error.InvalidConfig;
            commitPendingSlotPingPongSwap(sl);

            const toks = tokens_list[bi];
            if (toks.len == 0) return error.EmptyPrompt;
            for (toks) |t| {
                if (t >= cfg.vocab_size) return error.InvalidTokenId;
            }
            if (sl.pos + toks.len > self.max_seq) return error.ContextLengthExceeded;
            try self.ensureSlotKvCapacity(si, sl.pos + toks.len);

            const use_pp = speculative_verify and toks.len >= 2 and d_k <= 128 and d_v <= 128;
            if (use_pp) {
                if (toks.len > MAX_BATCH_VERIFY_M) return error.ContextLengthExceeded;
                try self.ensureBatchSlotVerifySnapshot(sl);
            }

            slot_pos[bi] = sl.pos;
            row_off[bi] = total_m;
            lens[bi] = toks.len;
            slot_ping_pong[bi] = use_pp;
            total_m += toks.len;
            if (all_logits) {
                n_logits += toks.len;
            } else if (compute_logits_opt) |cl| {
                if (cl[bi]) n_logits += 1;
            }
        }
        if (total_m > self.max_batch_chunk) return error.ContextLengthExceeded;
        const use_dual_batch_lm_head = n_logits >= 5 and n_logits <= Int8KernelLib.dual_fp16_max_m and
            self.weights.lm_head != null and self.weights.lm_head.? == .i8 and
            self.weights.lm_head.?.i8.scheme == .per_row and
            self.int8_kernels != null and self.int8_kernels.?.hasDualFp16Nax() and
            (!self.weights.lm_head.?.i8.is_hint8 or (d % 256) == 0);
        const can_fused_batch_argmax = all_logits and post_op == .argmax and n_logits > 0 and
            !use_dual_batch_lm_head and
            self.weights.lm_head != null and self.weights.lm_head.? == .i8 and
            !self.weights.lm_head.?.i8.is_hint8 and self.weights.lm_head.?.i8.scheme == .per_row and
            ((n_logits >= 5 and self.fast_kernels.hasLmHeadArgmaxNaxF16() and self.int8_kernels != null and (d % 64) == 0) or
                (n_logits <= 4 and (d % 16) == 0));
        if (n_logits > 0 and !can_fused_batch_argmax) try self.ensureBatchLogitsBuffer(n_logits);
        if (post_op == .argmax and n_logits > 0) try self.ensureBatchArgmaxBuffers(n_logits);
        try self.ensureBatchSplitKBuffers();

        const tok_dst = try self.tok_buf.asSliceMut(u32);
        for (tokens_list, 0..) |toks, bi| {
            @memcpy(tok_dst[row_off[bi] .. row_off[bi] + toks.len], toks);
        }

        const has_unified_hint8 = (self.weights.w8a8_prefill != null and self.int8_kernels != null);
        const has_w8a8_nax = (has_unified_hint8 and self.w8a8_x_i8 != null and self.int8_kernels.?.hasW8A8Nax());
        const has_pc_hint8 = if (self.weights.w8a8_prefill) |*w8p|
            (w8p.banks.len > 0 and switch (w8p.banks[0]) {
                .linear_attention => |*b| b.in_proj_bank.is_per_channel,
                .full_attention => |*b| b.qkv_bank.is_per_channel,
            })
        else
            false;
        const use_dual_fp16 = has_unified_hint8 and has_pc_hint8 and self.hint8_x_rot != null and
            total_m >= 3 and total_m <= Int8KernelLib.dual_fp16_max_m and
            self.int8_kernels.?.hasDualFp16Nax() and
            self.int8_kernels.?.hasDualFp16NaxAddResidual() and
            self.int8_kernels.?.hasDualFp16NaxStacked4() and
            (d % 256) == 0 and (val_dim % 256) == 0 and (q_dim % 256) == 0 and (ff % 256) == 0;
        const hint8_small_m_limit: usize = if (has_w8a8_nax and !has_pc_hint8) Int8KernelLib.hint8_small_m_route_max else Int8KernelLib.hint8_small_m_max;
        const use_hint8_decode = (!use_dual_fp16 and has_unified_hint8 and self.hint8_x_rot != null and
            ((total_m == 1 and self.int8_kernels.?.hasHint8Decode()) or
                (total_m >= 2 and total_m <= hint8_small_m_limit and self.int8_kernels.?.hasHint8SmallM())));
        const use_hint8_f16in = use_hint8_decode and has_pc_hint8 and total_m >= 2 and total_m <= 8 and
            ff >= @max(d, @max(val_dim, q_dim)) and (d % 16) == 0 and (val_dim % 16) == 0 and (q_dim % 16) == 0 and (ff % 16) == 0;
        const use_w8a8 = (!use_dual_fp16 and !use_hint8_decode and total_m >= 2 and has_w8a8_nax);
        const has_nax_f16 = (self.weights.precision == .i8 and self.int8_kernels != null and self.int8_kernels.?.hasNaxF16());
        const use_nax_f16 = !use_dual_fp16 and !use_w8a8 and !use_hint8_decode and has_nax_f16 and (total_m >= Int8KernelLib.nax_f16_min_m);
        const w8_seed = metal.int8_kernels.default_hadamard_seed;

        var cmd = try self.device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoderConcurrent();
        errdefer enc.end();

        // Check if all slots can use single-dispatch 192-TG dv-split batched GDN!
        const can_batch_dvsplit_geom = (d_k == 128 and d_v == 128 and ck == 4 and !use_nax_f16);
        var all_batch_m1: bool = can_batch_dvsplit_geom;
        var all_batch_pp: bool = can_batch_dvsplit_geom;
        var max_batch_pp_m: usize = 0;
        for (slot_indices, 0..) |si, bi| {
            const sl = &self.batch_slots[si].?;
            if (lens[bi] != 1 or slot_ping_pong[bi]) all_batch_m1 = false;
            if (!slot_ping_pong[bi] or lens[bi] < 2 or lens[bi] > 17 or sl.gdn_verify == null or !sl.gdn_verify.?.hasCompactReplay()) {
                all_batch_pp = false;
            } else {
                max_batch_pp_m = @max(max_batch_pp_m, lens[bi]);
            }
        }
        const use_batch_dvsplit = all_batch_m1 or all_batch_pp;
        var slot_fused_replay: [MAX_BATCH_SLOTS]usize = @splat(0);

        // 0. Per-slot deferred GDN zero or deferred partial-accept replay (all in-encoder, zero extra sync)
        var did_prep = false;
        for (slot_indices, 0..) |si, bi| {
            const sl = &self.batch_slots[si].?;
            if (sl.pending_gdn_zero) {
                try sl.gdn_pool.encodeZero(&enc, self.qwen38_kernels);
                sl.pending_gdn_zero = false;
                did_prep = true;
            } else if (sl.pending_gdn_replay_count > 0) {
                if (sl.gdn_verify) |*gv| {
                    if (use_batch_dvsplit and sl.pending_gdn_replay_compact and sl.pending_gdn_replay_count <= 16 and gv.hasCompactReplay()) {
                        try gv.encodeConvCommitReplayInPlace(
                            &enc,
                            self.qwen38_kernels,
                            self.weights,
                            &sl.gdn_pool,
                            sl.pending_gdn_replay_count,
                        );
                        slot_fused_replay[bi] = sl.pending_gdn_replay_count;
                        did_prep = true;
                    } else if (sl.pending_gdn_replay_compact) {
                        try gv.encodeCommitCompactReplayInPlace(
                            &enc,
                            self.qwen38_kernels,
                            self.weights,
                            &sl.gdn_pool,
                            sl.pending_gdn_replay_count,
                            sl.gdn_cap_slot,
                        );
                        did_prep = true;
                    } else {
                        try gv.encodeReplayPendingInPlace(
                            &enc,
                            self.qwen38_kernels,
                            self.weights,
                            &sl.gdn_pool,
                            sl.pending_gdn_replay_count,
                        );
                        did_prep = true;
                    }
                }
            }
        }
        if (did_prep) enc.memoryBarrier();

        // 1. Batched embedding lookup across all `total_m` packed tokens
        try metal_mod.encodeEmbedLookupAny(
            self.photon_kernels,
            self.qwen38_kernels,
            &enc,
            BufferSlice.whole(&self.tok_buf),
            self.weights,
            BufferSlice.whole(&self.hidden_a),
            total_m,
        );
        enc.memoryBarrier();

        const cur_in = BufferSlice.whole(&self.hidden_a);
        const cur_out = BufferSlice.whole(&self.hidden_b);
        const splitk_q_cap: usize = @max(self.max_verify_tokens, @as(usize, 16));
        const splitk_total_q_splits: usize = self.batch_splitk_slot_q_splits;
        const slot_part_out_bytes: u64 = @intCast(splitk_total_q_splits * n_heads * hd * @sizeOf(f32));
        const slot_part_ml_bytes: u64 = @intCast(splitk_total_q_splits * n_heads * 2 * @sizeOf(f32));
        var deferred_mlp_res: bool = false;

        // 2. 64-layer trunk: dense weights read ONCE across all `total_m` rows; per-slot GDN & SDPA run concurrently!
        for (0..cfg.num_hidden_layers) |li| {
            const defer_next_mlp_res = (use_w8a8 and total_m >= 48 and
                li + 1 < cfg.num_hidden_layers and !self.isTapLayer(li));
            switch (self.weights.layers[li]) {
                .linear_attention => |*w| {
                    const lin_k = self.layer_to_lin_idx[li].?;
                    const qkv_all = BufferSlice.whole(&self.qkv_buf);
                    const a_all = BufferSlice.whole(&self.a_buf);
                    const b_all = BufferSlice.whole(&self.b_buf);
                    const nf16: ?BufferSlice = if (use_nax_f16) BufferSlice.whole(&self.normed_f16) else null;

                    if (use_dual_fp16) {
                        const ik = self.int8_kernels.?;
                        const bank = &self.weights.w8a8_prefill.?.banks[li].linear_attention;
                        const x_dual = BufferSlice.whole(&self.ffn_f16);
                        try ik.encodeRmsNormRotateHint8DualFp16(&enc, cur_in, BufferSlice.whole(&w.input_layernorm), x_dual, total_m, d, cfg.rms_norm_eps, w8_seed);
                        enc.memoryBarrier();
                        try ik.encodeMatmulI8DualFp16PcStacked4(&enc, x_dual, BufferSlice.whole(&bank.in_proj_bank.weights), BufferSlice.whole(&bank.in_proj_bank.scales), qkv_all, BufferSlice.whole(&self.z_buf), a_all, b_all, total_m, d, bank.in_proj_bank.num_slices, bank.in_proj_bank.slice_rows, bank.in_proj_bank.scale_elem_offsets, false);
                    } else if (use_hint8_decode) {
                        const ik = self.int8_kernels.?;
                        const bank = &self.weights.w8a8_prefill.?.banks[li].linear_attention;
                        const x_rot = BufferSlice.whole(&self.hint8_x_rot.?);
                        try ik.encodeRmsNormRotateHint8B256(&enc, cur_in, BufferSlice.whole(&w.input_layernorm), x_rot, total_m, d, cfg.rms_norm_eps, w8_seed);
                        enc.memoryBarrier();
                        if (use_hint8_f16in and bank.in_proj_bank.is_per_channel) {
                            const x_f16 = BufferSlice.whole(&self.ffn_f16);
                            try ik.encodeCastF32ToF16(&enc, x_rot, x_f16, total_m * d);
                            enc.memoryBarrier();
                            try self.fast_kernels.encodeGemvHint8PcF16InStacked4(&enc, x_f16, BufferSlice.whole(&bank.in_proj_bank.weights), BufferSlice.whole(&bank.in_proj_bank.scales), qkv_all, BufferSlice.whole(&self.z_buf), a_all, b_all, total_m, d, bank.in_proj_bank.num_slices, bank.in_proj_bank.slice_rows, bank.in_proj_bank.scale_elem_offsets);
                        } else {
                            try metal_mod.encodeGdnInStacked(ik, &enc, x_rot, &bank.in_proj_bank, qkv_all, BufferSlice.whole(&self.z_buf), a_all, b_all, total_m);
                        }
                    } else if (use_w8a8) {
                        const ik = self.int8_kernels.?;
                        const w8 = &self.weights.w8a8_prefill.?.layers[li].linear_attention;
                        const bank = &self.weights.w8a8_prefill.?.banks[li].linear_attention;
                        const x_i8 = BufferSlice.whole(&self.w8a8_x_i8.?);
                        const x_sc = BufferSlice.whole(&self.w8a8_x_scales.?);
                        if (deferred_mlp_res) {
                            if (bank.in_proj_bank.is_per_channel) {
                                try ik.encodeResidualAddRmsNormFwhtI8Pc(&enc, cur_out, BufferSlice.whole(&self.sub_out), BufferSlice.whole(&w.input_layernorm), cur_in, x_i8, x_sc, total_m, d, cfg.rms_norm_eps, w8_seed);
                            } else {
                                try ik.encodeResidualAddRmsNormFwhtI8B256(&enc, cur_out, BufferSlice.whole(&self.sub_out), BufferSlice.whole(&w.input_layernorm), cur_in, x_i8, x_sc, total_m, d, cfg.rms_norm_eps, w8_seed);
                            }
                            deferred_mlp_res = false;
                        } else if (bank.in_proj_bank.is_per_channel) {
                            try ik.encodeRmsNormFwhtQuantizeI8Pc(&enc, cur_in, BufferSlice.whole(&w.input_layernorm), x_i8, x_sc, total_m, d, cfg.rms_norm_eps, w8_seed);
                        } else {
                            try ik.encodeRmsNormFwhtQuantizeI8B256(&enc, cur_in, BufferSlice.whole(&w.input_layernorm), x_i8, x_sc, total_m, d, cfg.rms_norm_eps, w8_seed);
                        }
                        enc.memoryBarrier();
                        if (ik.hasW8A8Stacked()) {
                            try self.encodeW8A8PcStacked4OrSingleRead(ik, &enc, x_i8, x_sc, &bank.in_proj_bank, qkv_all, BufferSlice.whole(&self.z_buf), a_all, b_all, total_m);
                        } else if (bank.in_proj_bank.is_per_channel) {
                            try ik.encodeMatmulI8W8A8Pc(&enc, x_i8, x_sc, w8.in_proj_qkv.weightsSlice(), w8.in_proj_qkv.scalesSlice(), null, qkv_all, total_m, conv_dim, d);
                            try ik.encodeMatmulI8W8A8Pc(&enc, x_i8, x_sc, w8.in_proj_z.weightsSlice(), w8.in_proj_z.scalesSlice(), null, BufferSlice.whole(&self.z_buf), total_m, val_dim, d);
                            try ik.encodeMatmulI8W8A8Pc(&enc, x_i8, x_sc, w8.in_proj_a.weightsSlice(), w8.in_proj_a.scalesSlice(), null, a_all, total_m, hv, d);
                            try ik.encodeMatmulI8W8A8Pc(&enc, x_i8, x_sc, w8.in_proj_b.weightsSlice(), w8.in_proj_b.scalesSlice(), null, b_all, total_m, hv, d);
                        } else {
                            try ik.encodeMatmulI8W8A8HadamardB256(&enc, x_i8, x_sc, w8.in_proj_qkv.weightsSlice(), w8.in_proj_qkv.scalesSlice(), null, qkv_all, total_m, conv_dim, d);
                            try ik.encodeMatmulI8W8A8HadamardB256(&enc, x_i8, x_sc, w8.in_proj_z.weightsSlice(), w8.in_proj_z.scalesSlice(), null, BufferSlice.whole(&self.z_buf), total_m, val_dim, d);
                            try ik.encodeMatmulI8W8A8HadamardB256(&enc, x_i8, x_sc, w8.in_proj_a.weightsSlice(), w8.in_proj_a.scalesSlice(), null, a_all, total_m, hv, d);
                            try ik.encodeMatmulI8W8A8HadamardB256(&enc, x_i8, x_sc, w8.in_proj_b.weightsSlice(), w8.in_proj_b.scalesSlice(), null, b_all, total_m, hv, d);
                        }
                    } else {
                        if (use_nax_f16) {
                            try self.photon_kernels.encodeRmsNormToF16(&enc, cur_in, BufferSlice.whole(&w.input_layernorm), BufferSlice.whole(&self.normed_f16), total_m, d, cfg.rms_norm_eps);
                        } else {
                            try self.photon_kernels.encodeRmsNorm(&enc, cur_in, BufferSlice.whole(&w.input_layernorm), BufferSlice.whole(&self.normed), total_m, d, cfg.rms_norm_eps);
                        }
                        enc.memoryBarrier();
                        try metal_mod.encodeLinearDispatch(self.photon_kernels, self.qwen38_kernels, self.int8_kernels, &enc, BufferSlice.whole(&self.normed), nf16, &w.in_proj_qkv, qkv_all, total_m, conv_dim, d);
                        try metal_mod.encodeLinearDispatch(self.photon_kernels, self.qwen38_kernels, self.int8_kernels, &enc, BufferSlice.whole(&self.normed), nf16, &w.in_proj_z, BufferSlice.whole(&self.z_buf), total_m, val_dim, d);
                        try metal_mod.encodeLinearDispatch(self.photon_kernels, self.qwen38_kernels, self.int8_kernels, &enc, BufferSlice.whole(&self.normed), nf16, &w.in_proj_a, a_all, total_m, hv, d);
                        try metal_mod.encodeLinearDispatch(self.photon_kernels, self.qwen38_kernels, self.int8_kernels, &enc, BufferSlice.whole(&self.normed), nf16, &w.in_proj_b, b_all, total_m, hv, d);
                    }
                    enc.memoryBarrier();

                    var batch_gdn_fused_rot: bool = false;
                    var batch_gdn_fused_i8: bool = false;
                    if (use_batch_dvsplit) {
                        var slot_descs: [MAX_BATCH_SLOTS]metal_mod.GdnBatchSlotDesc = undefined;
                        for (slot_indices, 0..) |si, bi| {
                            const sl = &self.batch_slots[si].?;
                            const conv_base = sl.gdn_pool.convSlice(lin_k);
                            const ssm_base = sl.gdn_pool.ssmSlice(lin_k);
                            const rep_acc = slot_fused_replay[bi];
                            const r_slot: u1 = sl.gdn_cap_slot;
                            const w_slot: u1 = r_slot ^ 1;
                            const rep_sk_addr: u64 = if (rep_acc > 0) blk: {
                                const s = sl.gdn_verify.?.capSkSlice(r_slot, lin_k);
                                break :blk s.buffer.gpu_address + s.offset;
                            } else 0;
                            const rep_delta_addr: u64 = if (rep_acc > 0) blk: {
                                const s = sl.gdn_verify.?.capDeltaSlice(r_slot, lin_k);
                                break :blk s.buffer.gpu_address + s.offset;
                            } else 0;
                            const rep_decay_addr: u64 = if (rep_acc > 0) blk: {
                                const s = sl.gdn_verify.?.capDecaySlice(r_slot, lin_k);
                                break :blk s.buffer.gpu_address + s.offset;
                            } else 0;

                            if (all_batch_pp) {
                                const sn = &sl.gdn_verify.?;
                                const conv_alt = sn.pool.convSlice(lin_k);
                                const ssm_alt = sn.pool.ssmSlice(lin_k);
                                const csk = sn.capSkSlice(w_slot, lin_k);
                                const cdl = sn.capDeltaSlice(w_slot, lin_k);
                                const cdc = sn.capDecaySlice(w_slot, lin_k);
                                slot_descs[bi] = .{
                                    .conv_state_in = conv_base.buffer.gpu_address + conv_base.offset,
                                    .conv_state_out = conv_alt.buffer.gpu_address + conv_alt.offset,
                                    .ssm_state_base = ssm_base.buffer.gpu_address + ssm_base.offset,
                                    .ssm_state_alt = ssm_alt.buffer.gpu_address + ssm_alt.offset,
                                    .cap_qkv_in = sn.saved_qkv[lin_k].gpu_address,
                                    .cap_sk = csk.buffer.gpu_address + csk.offset,
                                    .cap_delta = cdl.buffer.gpu_address + cdl.offset,
                                    .cap_decay = cdc.buffer.gpu_address + cdc.offset,
                                    .rep_sk = rep_sk_addr,
                                    .rep_delta = rep_delta_addr,
                                    .rep_decay = rep_decay_addr,
                                    .row_off = @intCast(row_off[bi]),
                                    .seq_len = @intCast(lens[bi]),
                                    .replay_acc = @intCast(rep_acc),
                                    .flags = 1 | 2 | 4 | 8, // write_qk_conv | capture_replay | is_pingpong | write_cap_qkv
                                };
                            } else {
                                slot_descs[bi] = .{
                                    .conv_state_in = conv_base.buffer.gpu_address + conv_base.offset,
                                    .conv_state_out = conv_base.buffer.gpu_address + conv_base.offset,
                                    .ssm_state_base = ssm_base.buffer.gpu_address + ssm_base.offset,
                                    .ssm_state_alt = ssm_base.buffer.gpu_address + ssm_base.offset,
                                    .cap_qkv_in = 0,
                                    .cap_sk = 0,
                                    .cap_delta = 0,
                                    .cap_decay = 0,
                                    .rep_sk = rep_sk_addr,
                                    .rep_delta = rep_delta_addr,
                                    .rep_decay = rep_decay_addr,
                                    .row_off = @intCast(row_off[bi]),
                                    .seq_len = 1,
                                    .replay_acc = @intCast(rep_acc),
                                    .flags = 0, // q/k conv committed in 1 dispatch after barrier
                                };
                            }
                        }

                        if (all_batch_pp) {
                            try self.qwen38_kernels.encodeGdnConvStepBatchPingPongHd128DvSplit(
                                &enc,
                                qkv_all,
                                BufferSlice.whole(&w.conv1d),
                                a_all,
                                b_all,
                                BufferSlice.whole(&w.a_log),
                                BufferSlice.whole(&w.dt_bias),
                                BufferSlice.whole(&self.gdn_out),
                                slot_descs[0..b_len],
                                max_batch_pp_m,
                                hk,
                                hv,
                            );
                        } else {
                            try self.qwen38_kernels.encodeGdnConvStepBatchM1Hd128DvSplit(
                                &enc,
                                qkv_all,
                                BufferSlice.whole(&w.conv1d),
                                a_all,
                                b_all,
                                BufferSlice.whole(&w.a_log),
                                BufferSlice.whole(&w.dt_bias),
                                BufferSlice.whole(&self.gdn_out),
                                slot_descs[0..b_len],
                                hk,
                                hv,
                            );
                        }
                        enc.memoryBarrier();

                        if (all_batch_m1) {
                            try self.qwen38_kernels.encodeGdnConvCommitBatchM1(&enc, qkv_all, slot_descs[0..b_len], conv_dim, 2 * hk * 128);
                        }
                        if ((use_hint8_decode or use_dual_fp16) and (val_dim % 256) == 0) {
                            try self.qwen38_kernels.encodeGdnNormGateFwhtF32(
                                &enc,
                                BufferSlice.whole(&self.gdn_out),
                                BufferSlice.whole(&self.z_buf),
                                BufferSlice.whole(&w.norm_weight),
                                BufferSlice.whole(&self.hint8_x_rot.?),
                                total_m,
                                hv,
                                cfg.rms_norm_eps,
                                w8_seed,
                                0,
                            );
                            batch_gdn_fused_rot = true;
                        } else if (use_w8a8 and self.weights.w8a8_prefill.?.layers[li].linear_attention.out_proj.is_per_channel and (val_dim % 256) == 0 and (val_dim / 256) <= 32) {
                            const w8_o_seed = self.weights.w8a8_prefill.?.layers[li].linear_attention.out_proj.seed;
                            try self.qwen38_kernels.encodeGdnNormGateFwhtI8Pc(
                                &enc,
                                BufferSlice.whole(&self.gdn_out),
                                BufferSlice.whole(&self.z_buf),
                                BufferSlice.whole(&w.norm_weight),
                                BufferSlice.whole(&self.w8a8_x_i8.?),
                                BufferSlice.whole(&self.w8a8_x_scales.?),
                                total_m,
                                hv,
                                cfg.rms_norm_eps,
                                w8_o_seed,
                                0,
                            );
                            batch_gdn_fused_i8 = true;
                        } else {
                            try self.qwen38_kernels.encodeGdnNormGateF32(
                                &enc,
                                BufferSlice.whole(&self.gdn_out),
                                BufferSlice.whole(&self.z_buf),
                                BufferSlice.whole(&w.norm_weight),
                                BufferSlice.whole(&self.gdn_out),
                                total_m,
                                hv,
                                cfg.rms_norm_eps,
                                0,
                            );
                        }
                        enc.memoryBarrier();
                    } else {
                        // Per-slot conv1d + SiLU (and concurrent save of qkv/a/b for ping-pong verify slots)
                        for (slot_indices, 0..) |si, bi| {
                            const sl = &self.batch_slots[si].?;
                            const m_b = lens[bi];
                            const ro = row_off[bi];
                            const qkv_s = BufferSlice.at(&self.qkv_buf, @as(u64, @intCast(ro * conv_dim * @sizeOf(f32))));
                            const qkv_conv_s = BufferSlice.at(&self.qkv_conv_buf, @as(u64, @intCast(ro * conv_dim * @sizeOf(f32))));
                            if (slot_ping_pong[bi]) {
                                const sn = &sl.gdn_verify.?;
                                const a_s = BufferSlice.at(&self.a_buf, @as(u64, @intCast(ro * hv * @sizeOf(f32))));
                                const b_s = BufferSlice.at(&self.b_buf, @as(u64, @intCast(ro * hv * @sizeOf(f32))));
                                try self.qwen38_kernels.encodeCopyF32(&enc, qkv_s, BufferSlice.whole(&sn.saved_qkv[lin_k]), m_b * conv_dim);
                                try self.qwen38_kernels.encodeCopyF32(&enc, a_s, BufferSlice.whole(&sn.saved_a[lin_k]), m_b * hv);
                                try self.qwen38_kernels.encodeCopyF32(&enc, b_s, BufferSlice.whole(&sn.saved_b[lin_k]), m_b * hv);
                                try self.qwen38_kernels.encodeGdnConv1dSiluOut(
                                    &enc,
                                    qkv_s,
                                    BufferSlice.whole(&w.conv1d),
                                    sl.gdn_pool.convSlice(lin_k),
                                    sn.pool.convSlice(lin_k),
                                    qkv_conv_s,
                                    m_b,
                                    conv_dim,
                                    ck,
                                );
                            } else {
                                try self.qwen38_kernels.encodeGdnConv1dSilu(
                                    &enc,
                                    qkv_s,
                                    BufferSlice.whole(&w.conv1d),
                                    sl.gdn_pool.convSlice(lin_k),
                                    qkv_conv_s,
                                    m_b,
                                    conv_dim,
                                    ck,
                                );
                            }
                        }
                        enc.memoryBarrier();

                        // Per-slot GDN recurrence / WY-64 / WY-16 / Ping-Pong (concurrent across all B slots!)
                        for (slot_indices, 0..) |si, bi| {
                            const sl = &self.batch_slots[si].?;
                            const m_b = lens[bi];
                            const ro = row_off[bi];
                            const qkv_conv_s = BufferSlice.at(&self.qkv_conv_buf, @as(u64, @intCast(ro * conv_dim * @sizeOf(f32))));
                            const z_s = BufferSlice.at(&self.z_buf, @as(u64, @intCast(ro * val_dim * @sizeOf(f32))));
                            const a_s = BufferSlice.at(&self.a_buf, @as(u64, @intCast(ro * hv * @sizeOf(f32))));
                            const b_s = BufferSlice.at(&self.b_buf, @as(u64, @intCast(ro * hv * @sizeOf(f32))));
                            const gdn_out_s = BufferSlice.at(&self.gdn_out, @as(u64, @intCast(ro * val_dim * @sizeOf(f32))));

                            if (slot_ping_pong[bi]) {
                                const sn = &sl.gdn_verify.?;
                                try self.qwen38_kernels.encodeGdnPrefillWyPingPong(
                                    &enc,
                                    qkv_conv_s,
                                    z_s,
                                    a_s,
                                    b_s,
                                    BufferSlice.whole(&w.a_log),
                                    BufferSlice.whole(&w.dt_bias),
                                    BufferSlice.whole(&w.norm_weight),
                                    sl.gdn_pool.ssmSlice(lin_k),
                                    sn.pool.ssmSlice(lin_k),
                                    gdn_out_s,
                                    m_b,
                                    hk,
                                    hv,
                                    d_k,
                                    d_v,
                                    cfg.rms_norm_eps,
                                );
                            } else if (m_b >= 64 and d_k == 128 and d_v == 128) {
                                try self.fast_kernels.encodeGdnPrefillWy64Hd128F32(
                                    &enc,
                                    qkv_conv_s,
                                    z_s,
                                    a_s,
                                    b_s,
                                    BufferSlice.whole(&w.a_log),
                                    BufferSlice.whole(&w.dt_bias),
                                    BufferSlice.whole(&w.norm_weight),
                                    sl.gdn_pool.ssmSlice(lin_k),
                                    gdn_out_s,
                                    m_b,
                                    hk,
                                    hv,
                                    cfg.rms_norm_eps,
                                );
                            } else {
                                try self.qwen38_kernels.encodeGdnStepOrPrefill(
                                    &enc,
                                    qkv_conv_s,
                                    z_s,
                                    a_s,
                                    b_s,
                                    BufferSlice.whole(&w.a_log),
                                    BufferSlice.whole(&w.dt_bias),
                                    BufferSlice.whole(&w.norm_weight),
                                    sl.gdn_pool.ssmSlice(lin_k),
                                    gdn_out_s,
                                    m_b,
                                    hk,
                                    hv,
                                    d_k,
                                    d_v,
                                    cfg.rms_norm_eps,
                                    m_b >= 5,
                                );
                            }
                        }
                        enc.memoryBarrier();
                    }

                    var gdn_f16: ?BufferSlice = null;
                    if (use_nax_f16 and !batch_gdn_fused_rot and !batch_gdn_fused_i8) {
                        try self.int8_kernels.?.encodeCastF32ToF16(&enc, BufferSlice.whole(&self.gdn_out), BufferSlice.whole(&self.gdn_out_f16), total_m * val_dim);
                        enc.memoryBarrier();
                        gdn_f16 = BufferSlice.whole(&self.gdn_out_f16);
                    }

                    if (use_dual_fp16) {
                        const ik = self.int8_kernels.?;
                        const bank = &self.weights.w8a8_prefill.?.banks[li].linear_attention;
                        const x_dual = BufferSlice.whole(&self.ffn_f16);
                        if (batch_gdn_fused_rot) {
                            try ik.encodePackDualFp16(&enc, BufferSlice.whole(&self.hint8_x_rot.?), x_dual, total_m, val_dim);
                        } else {
                            try ik.encodeRotateHint8DualFp16(&enc, BufferSlice.whole(&self.gdn_out), x_dual, total_m, val_dim, w8_seed);
                        }
                        enc.memoryBarrier();
                        try ik.encodeMatmulI8DualFp16PcAddResidual(&enc, x_dual, bank.out_proj.weightsSlice(), bank.out_proj.scalesSlice(), null, cur_in, cur_out, total_m, d, val_dim);
                        enc.memoryBarrier();
                        try self.encodeDualFp16Hint8PcMlp(ik, &enc, cur_out, BufferSlice.whole(&w.post_attention_layernorm), &bank.mlp_gate_up_bank, &bank.mlp_down, cur_in, total_m, d, ff, cfg.rms_norm_eps, w8_seed);
                    } else if (use_hint8_decode) {
                        const ik = self.int8_kernels.?;
                        const bank = &self.weights.w8a8_prefill.?.banks[li].linear_attention;
                        const x_rot = BufferSlice.whole(&self.hint8_x_rot.?);
                        if (!batch_gdn_fused_rot) {
                            try ik.encodeRotateHint8B256(&enc, BufferSlice.whole(&self.gdn_out), x_rot, total_m, val_dim, w8_seed);
                            enc.memoryBarrier();
                        }
                        if (use_hint8_f16in and bank.out_proj.is_per_channel) {
                            const x_f16 = BufferSlice.whole(&self.ffn_f16);
                            try ik.encodeCastF32ToF16(&enc, x_rot, x_f16, total_m * val_dim);
                            enc.memoryBarrier();
                            try self.fast_kernels.encodeGemvHint8PcF16InAddResidual(&enc, x_f16, bank.out_proj.weightsSlice(), bank.out_proj.scalesSlice(), cur_in, cur_out, total_m, d, val_dim);
                        } else if (bank.out_proj.is_per_channel) {
                            try ik.encodeGemvHint8PcPreRotatedAddResidual(&enc, x_rot, bank.out_proj.weightsSlice(), bank.out_proj.scalesSlice(), null, cur_in, cur_out, total_m, d, val_dim);
                        } else {
                            try ik.encodeGemvHint8PreRotatedAddResidual(&enc, x_rot, bank.out_proj.weightsSlice(), bank.out_proj.scalesSlice(), null, cur_in, cur_out, total_m, d, val_dim);
                        }
                        enc.memoryBarrier();
                        try ik.encodeRmsNormRotateHint8B256(&enc, cur_out, BufferSlice.whole(&w.post_attention_layernorm), x_rot, total_m, d, cfg.rms_norm_eps, w8_seed);
                        enc.memoryBarrier();
                        if (use_hint8_f16in and bank.mlp_gate_up_bank.is_per_channel) {
                            const x_f16 = BufferSlice.whole(&self.ffn_f16);
                            try ik.encodeCastF32ToF16(&enc, x_rot, x_f16, total_m * d);
                            enc.memoryBarrier();
                            try self.fast_kernels.encodeGemvHint8PcF16InSwiGluStacked(&enc, x_f16, BufferSlice.whole(&bank.mlp_gate_up_bank.weights), BufferSlice.whole(&bank.mlp_gate_up_bank.scales), BufferSlice.whole(&self.ffn_gate), total_m, d, ff, bank.mlp_gate_up_bank.scale_elem_offsets[0], bank.mlp_gate_up_bank.scale_elem_offsets[1]);
                        } else {
                            try metal_mod.encodeGateUpSwiGluStacked(ik, &enc, x_rot, &bank.mlp_gate_up_bank, BufferSlice.whole(&self.ffn_gate), total_m);
                        }
                        enc.memoryBarrier();
                        try ik.encodeRotateHint8B256(&enc, BufferSlice.whole(&self.ffn_gate), x_rot, total_m, ff, w8_seed);
                        enc.memoryBarrier();
                        if (use_hint8_f16in and bank.mlp_down.is_per_channel) {
                            const x_f16 = BufferSlice.whole(&self.ffn_f16);
                            try ik.encodeCastF32ToF16(&enc, x_rot, x_f16, total_m * ff);
                            enc.memoryBarrier();
                            try self.fast_kernels.encodeGemvHint8PcF16InAddResidual(&enc, x_f16, bank.mlp_down.weightsSlice(), bank.mlp_down.scalesSlice(), cur_out, cur_in, total_m, d, ff);
                        } else if (bank.mlp_down.is_per_channel) {
                            try ik.encodeGemvHint8PcPreRotatedAddResidual(&enc, x_rot, bank.mlp_down.weightsSlice(), bank.mlp_down.scalesSlice(), null, cur_out, cur_in, total_m, d, ff);
                        } else {
                            try ik.encodeGemvHint8PreRotatedAddResidual(&enc, x_rot, bank.mlp_down.weightsSlice(), bank.mlp_down.scalesSlice(), null, cur_out, cur_in, total_m, d, ff);
                        }
                        enc.memoryBarrier();
                    } else if (use_w8a8) {
                        const ik = self.int8_kernels.?;
                        const w8 = &self.weights.w8a8_prefill.?.layers[li].linear_attention;
                        const bank = &self.weights.w8a8_prefill.?.banks[li].linear_attention;
                        const x_i8 = BufferSlice.whole(&self.w8a8_x_i8.?);
                        const x_sc = BufferSlice.whole(&self.w8a8_x_scales.?);
                        if (batch_gdn_fused_i8) {
                            _ = try self.encodeW8A8PcMatmulOrSingleRead(ik, &enc, x_i8, x_sc, w8.out_proj.weightsSlice(), w8.out_proj.scalesSlice(), null, BufferSlice.whole(&self.sub_out), total_m, d, val_dim);
                        } else if (w8.out_proj.is_per_channel and self.useSingleReadW8A8Pc(total_m, d, val_dim)) {
                            try ik.encodeFwhtQuantizeI8Pc(&enc, BufferSlice.whole(&self.gdn_out), x_i8, x_sc, total_m, val_dim, w8.out_proj.seed);
                            enc.memoryBarrier();
                            try self.fast_kernels.encodeMatmulI8W8A8PcSingleRead(&enc, x_i8, x_sc, w8.out_proj.weightsSlice(), w8.out_proj.scalesSlice(), null, BufferSlice.whole(&self.sub_out), total_m, d, val_dim);
                        } else {
                            try ik.dispatchMatmulI8W8A8Hadamard(&enc, BufferSlice.whole(&self.gdn_out), x_i8, x_sc, &w8.out_proj, null, BufferSlice.whole(&self.sub_out), total_m);
                        }
                        enc.memoryBarrier();
                        if (bank.mlp_gate_up_bank.is_per_channel) {
                            try ik.encodeResidualAddRmsNormFwhtI8Pc(&enc, cur_in, BufferSlice.whole(&self.sub_out), BufferSlice.whole(&w.post_attention_layernorm), cur_out, x_i8, x_sc, total_m, d, cfg.rms_norm_eps, w8_seed);
                        } else {
                            try ik.encodeResidualAddRmsNormFwhtI8B256(&enc, cur_in, BufferSlice.whole(&self.sub_out), BufferSlice.whole(&w.post_attention_layernorm), cur_out, x_i8, x_sc, total_m, d, cfg.rms_norm_eps, w8_seed);
                        }
                        enc.memoryBarrier();
                        if (ik.hasW8A8Stacked()) {
                            try self.encodeW8A8PcStacked4OrSingleRead(ik, &enc, x_i8, x_sc, &bank.mlp_gate_up_bank, BufferSlice.whole(&self.ffn_gate), BufferSlice.whole(&self.ffn_up), null, null, total_m);
                        } else if (bank.mlp_gate_up_bank.is_per_channel) {
                            _ = try self.encodeW8A8PcMatmulOrSingleRead(ik, &enc, x_i8, x_sc, w8.mlp_gate.weightsSlice(), w8.mlp_gate.scalesSlice(), null, BufferSlice.whole(&self.ffn_gate), total_m, ff, d);
                            _ = try self.encodeW8A8PcMatmulOrSingleRead(ik, &enc, x_i8, x_sc, w8.mlp_up.weightsSlice(), w8.mlp_up.scalesSlice(), null, BufferSlice.whole(&self.ffn_up), total_m, ff, d);
                        } else {
                            try ik.encodeMatmulI8W8A8HadamardB256(&enc, x_i8, x_sc, w8.mlp_gate.weightsSlice(), w8.mlp_gate.scalesSlice(), null, BufferSlice.whole(&self.ffn_gate), total_m, ff, d);
                            try ik.encodeMatmulI8W8A8HadamardB256(&enc, x_i8, x_sc, w8.mlp_up.weightsSlice(), w8.mlp_up.scalesSlice(), null, BufferSlice.whole(&self.ffn_up), total_m, ff, d);
                        }
                        enc.memoryBarrier();
                        if (w8.mlp_down.is_per_channel) {
                            if (total_m <= 16 and ff >= 8192 and self.w8a8_part_amax != null) {
                                try ik.encodeSiluMulFwhtI8PcSplit(&enc, BufferSlice.whole(&self.ffn_gate), BufferSlice.whole(&self.ffn_up), BufferSlice.whole(&self.ffn_gate), BufferSlice.whole(&self.w8a8_part_amax.?), x_i8, x_sc, total_m, ff, w8_seed);
                            } else {
                                try ik.encodeSiluMulFwhtI8Pc(&enc, BufferSlice.whole(&self.ffn_gate), BufferSlice.whole(&self.ffn_up), x_i8, x_sc, total_m, ff, w8_seed);
                            }
                            enc.memoryBarrier();
                            if (try self.encodeW8A8PcMatmulOrSingleRead(ik, &enc, x_i8, x_sc, w8.mlp_down.weightsSlice(), w8.mlp_down.scalesSlice(), cur_out, cur_in, total_m, d, ff)) {
                                enc.memoryBarrier();
                            } else {
                                try ik.encodeMatmulI8W8A8Pc(&enc, x_i8, x_sc, w8.mlp_down.weightsSlice(), w8.mlp_down.scalesSlice(), null, BufferSlice.whole(&self.sub_out), total_m, d, ff);
                                enc.memoryBarrier();
                                if (defer_next_mlp_res) {
                                    deferred_mlp_res = true;
                                } else {
                                    try self.photon_kernels.encodeResidualAdd(&enc, cur_out, BufferSlice.whole(&self.sub_out), cur_in, total_m * d);
                                    enc.memoryBarrier();
                                }
                            }
                        } else {
                            try ik.encodeSiluMulFwhtI8B256(&enc, BufferSlice.whole(&self.ffn_gate), BufferSlice.whole(&self.ffn_up), x_i8, x_sc, total_m, ff, w8_seed);
                            enc.memoryBarrier();
                            if (total_m < 48 and ik.hasW8A8NarrowAddResidual()) {
                                try ik.encodeMatmulI8W8A8HadamardB256NarrowAddResidual(&enc, x_i8, x_sc, w8.mlp_down.weightsSlice(), w8.mlp_down.scalesSlice(), null, cur_out, cur_in, total_m, d, ff);
                                enc.memoryBarrier();
                            } else {
                                try ik.encodeMatmulI8W8A8HadamardB256(&enc, x_i8, x_sc, w8.mlp_down.weightsSlice(), w8.mlp_down.scalesSlice(), null, BufferSlice.whole(&self.sub_out), total_m, d, ff);
                                enc.memoryBarrier();
                                if (defer_next_mlp_res) {
                                    deferred_mlp_res = true;
                                } else {
                                    try self.photon_kernels.encodeResidualAdd(&enc, cur_out, BufferSlice.whole(&self.sub_out), cur_in, total_m * d);
                                    enc.memoryBarrier();
                                }
                            }
                        }
                    } else {
                        try metal_mod.encodeLinearDispatch(self.photon_kernels, self.qwen38_kernels, self.int8_kernels, &enc, BufferSlice.whole(&self.gdn_out), gdn_f16, &w.out_proj, BufferSlice.whole(&self.sub_out), total_m, d, val_dim);
                        enc.memoryBarrier();
                        if (use_nax_f16) {
                            try self.photon_kernels.encodeResidualAddRmsNormToF16(&enc, cur_in, BufferSlice.whole(&self.sub_out), BufferSlice.whole(&w.post_attention_layernorm), cur_out, BufferSlice.whole(&self.normed_f16), total_m, d, cfg.rms_norm_eps);
                        } else {
                            try self.photon_kernels.encodeResidualAddRmsNorm(&enc, cur_in, BufferSlice.whole(&self.sub_out), BufferSlice.whole(&w.post_attention_layernorm), cur_out, BufferSlice.whole(&self.normed), total_m, d, cfg.rms_norm_eps);
                        }
                        enc.memoryBarrier();
                        try metal_mod.encodeSwiGluMlp(self.photon_kernels, self.qwen38_kernels, self.int8_kernels, &enc, BufferSlice.whole(&self.normed), nf16, &w.mlp_gate, &w.mlp_up, &w.mlp_down, cur_out, BufferSlice.whole(&self.ffn_gate), BufferSlice.whole(&self.ffn_up), if (use_nax_f16) BufferSlice.whole(&self.ffn_f16) else null, BufferSlice.whole(&self.sub_out), cur_in, total_m, d, ff);
                        enc.memoryBarrier();
                    }
                },
                .full_attention => |*w| {
                    const fi = self.layer_to_full_idx[li].?;
                    const nf16: ?BufferSlice = if (use_nax_f16) BufferSlice.whole(&self.normed_f16) else null;

                    if (use_dual_fp16) {
                        const ik = self.int8_kernels.?;
                        const bank = &self.weights.w8a8_prefill.?.banks[li].full_attention;
                        const x_dual = BufferSlice.whole(&self.ffn_f16);
                        try ik.encodeRmsNormRotateHint8DualFp16(&enc, cur_in, BufferSlice.whole(&w.input_layernorm), x_dual, total_m, d, cfg.rms_norm_eps, w8_seed);
                        enc.memoryBarrier();
                        const q_dst = if (cfg.attn_output_gate) BufferSlice.whole(&self.q_gate_buf) else BufferSlice.whole(&self.q_buf);
                        try ik.encodeMatmulI8DualFp16PcStacked4(&enc, x_dual, BufferSlice.whole(&bank.qkv_bank.weights), BufferSlice.whole(&bank.qkv_bank.scales), q_dst, BufferSlice.whole(&self.k_buf), BufferSlice.whole(&self.v_buf), null, total_m, d, bank.qkv_bank.num_slices, bank.qkv_bank.slice_rows, bank.qkv_bank.scale_elem_offsets, false);
                    } else if (use_hint8_decode) {
                        const ik = self.int8_kernels.?;
                        const bank = &self.weights.w8a8_prefill.?.banks[li].full_attention;
                        const x_rot = BufferSlice.whole(&self.hint8_x_rot.?);
                        try ik.encodeRmsNormRotateHint8B256(&enc, cur_in, BufferSlice.whole(&w.input_layernorm), x_rot, total_m, d, cfg.rms_norm_eps, w8_seed);
                        enc.memoryBarrier();
                        const q_dst = if (cfg.attn_output_gate) BufferSlice.whole(&self.q_gate_buf) else BufferSlice.whole(&self.q_buf);
                        if (use_hint8_f16in and bank.qkv_bank.is_per_channel) {
                            const x_f16 = BufferSlice.whole(&self.ffn_f16);
                            try ik.encodeCastF32ToF16(&enc, x_rot, x_f16, total_m * d);
                            enc.memoryBarrier();
                            try self.fast_kernels.encodeGemvHint8PcF16InStacked4(&enc, x_f16, BufferSlice.whole(&bank.qkv_bank.weights), BufferSlice.whole(&bank.qkv_bank.scales), q_dst, BufferSlice.whole(&self.k_buf), BufferSlice.whole(&self.v_buf), null, total_m, d, bank.qkv_bank.num_slices, bank.qkv_bank.slice_rows, bank.qkv_bank.scale_elem_offsets);
                        } else {
                            try metal_mod.encodeQkvStacked(ik, &enc, x_rot, &bank.qkv_bank, q_dst, BufferSlice.whole(&self.k_buf), BufferSlice.whole(&self.v_buf), total_m);
                        }
                    } else if (use_w8a8) {
                        const ik = self.int8_kernels.?;
                        const w8 = &self.weights.w8a8_prefill.?.layers[li].full_attention;
                        const bank = &self.weights.w8a8_prefill.?.banks[li].full_attention;
                        const x_i8 = BufferSlice.whole(&self.w8a8_x_i8.?);
                        const x_sc = BufferSlice.whole(&self.w8a8_x_scales.?);
                        if (deferred_mlp_res) {
                            if (bank.qkv_bank.is_per_channel) {
                                try ik.encodeResidualAddRmsNormFwhtI8Pc(&enc, cur_out, BufferSlice.whole(&self.sub_out), BufferSlice.whole(&w.input_layernorm), cur_in, x_i8, x_sc, total_m, d, cfg.rms_norm_eps, w8_seed);
                            } else {
                                try ik.encodeResidualAddRmsNormFwhtI8B256(&enc, cur_out, BufferSlice.whole(&self.sub_out), BufferSlice.whole(&w.input_layernorm), cur_in, x_i8, x_sc, total_m, d, cfg.rms_norm_eps, w8_seed);
                            }
                            deferred_mlp_res = false;
                        } else if (bank.qkv_bank.is_per_channel) {
                            try ik.encodeRmsNormFwhtQuantizeI8Pc(&enc, cur_in, BufferSlice.whole(&w.input_layernorm), x_i8, x_sc, total_m, d, cfg.rms_norm_eps, w8_seed);
                        } else {
                            try ik.encodeRmsNormFwhtQuantizeI8B256(&enc, cur_in, BufferSlice.whole(&w.input_layernorm), x_i8, x_sc, total_m, d, cfg.rms_norm_eps, w8_seed);
                        }
                        enc.memoryBarrier();
                        const q_dst = if (cfg.attn_output_gate) BufferSlice.whole(&self.q_gate_buf) else BufferSlice.whole(&self.q_buf);
                        if (ik.hasW8A8Stacked()) {
                            try self.encodeW8A8PcStacked4OrSingleRead(ik, &enc, x_i8, x_sc, &bank.qkv_bank, q_dst, BufferSlice.whole(&self.k_buf), BufferSlice.whole(&self.v_buf), null, total_m);
                        } else if (bank.qkv_bank.is_per_channel) {
                            const q_out_dim = if (cfg.attn_output_gate) q_proj_out else q_dim;
                            try ik.encodeMatmulI8W8A8Pc(&enc, x_i8, x_sc, w8.q_proj.weightsSlice(), w8.q_proj.scalesSlice(), null, q_dst, total_m, q_out_dim, d);
                            try ik.encodeMatmulI8W8A8Pc(&enc, x_i8, x_sc, w8.k_proj.weightsSlice(), w8.k_proj.scalesSlice(), null, BufferSlice.whole(&self.k_buf), total_m, kv_dim, d);
                            try ik.encodeMatmulI8W8A8Pc(&enc, x_i8, x_sc, w8.v_proj.weightsSlice(), w8.v_proj.scalesSlice(), null, BufferSlice.whole(&self.v_buf), total_m, kv_dim, d);
                        } else {
                            const q_out_dim = if (cfg.attn_output_gate) q_proj_out else q_dim;
                            try ik.encodeMatmulI8W8A8HadamardB256(&enc, x_i8, x_sc, w8.q_proj.weightsSlice(), w8.q_proj.scalesSlice(), null, q_dst, total_m, q_out_dim, d);
                            try ik.encodeMatmulI8W8A8HadamardB256(&enc, x_i8, x_sc, w8.k_proj.weightsSlice(), w8.k_proj.scalesSlice(), null, BufferSlice.whole(&self.k_buf), total_m, kv_dim, d);
                            try ik.encodeMatmulI8W8A8HadamardB256(&enc, x_i8, x_sc, w8.v_proj.weightsSlice(), w8.v_proj.scalesSlice(), null, BufferSlice.whole(&self.v_buf), total_m, kv_dim, d);
                        }
                    } else {
                        if (use_nax_f16) {
                            try self.photon_kernels.encodeRmsNormToF16(&enc, cur_in, BufferSlice.whole(&w.input_layernorm), BufferSlice.whole(&self.normed_f16), total_m, d, cfg.rms_norm_eps);
                        } else {
                            try self.photon_kernels.encodeRmsNorm(&enc, cur_in, BufferSlice.whole(&w.input_layernorm), BufferSlice.whole(&self.normed), total_m, d, cfg.rms_norm_eps);
                        }
                        enc.memoryBarrier();
                        if (cfg.attn_output_gate) {
                            try metal_mod.encodeLinearDispatch(self.photon_kernels, self.qwen38_kernels, self.int8_kernels, &enc, BufferSlice.whole(&self.normed), nf16, &w.q_proj, BufferSlice.whole(&self.q_gate_buf), total_m, q_proj_out, d);
                        } else {
                            try metal_mod.encodeLinearDispatch(self.photon_kernels, self.qwen38_kernels, self.int8_kernels, &enc, BufferSlice.whole(&self.normed), nf16, &w.q_proj, BufferSlice.whole(&self.q_buf), total_m, q_dim, d);
                        }
                        try metal_mod.encodeLinearDispatch(self.photon_kernels, self.qwen38_kernels, self.int8_kernels, &enc, BufferSlice.whole(&self.normed), nf16, &w.k_proj, BufferSlice.whole(&self.k_buf), total_m, kv_dim, d);
                        try metal_mod.encodeLinearDispatch(self.photon_kernels, self.qwen38_kernels, self.int8_kernels, &enc, BufferSlice.whole(&self.normed), nf16, &w.v_proj, BufferSlice.whole(&self.v_buf), total_m, kv_dim, d);
                    }
                    enc.memoryBarrier();

                    // Per-slot Q/K norm + RoPE + KV write (concurrent across all B slots!)
                    const fused_exact_i8_prep = (hd <= 256 and self.exact_fine_format == .i8);
                    const gqa_b = if (n_kv > 0) n_heads / n_kv else 0;
                    const q_f16_cap_elems = self.max_batch_chunk * q_dim;
                    const can_bn32_b = fused_exact_i8_prep and hd == 256 and gqa_b > 0 and (n_heads % n_kv) == 0 and self.fast_kernels.hasDenseSdpaHd256Bn32NaxI8();
                    var slot_use_bn32_m1: [MAX_BATCH_SLOTS]bool = @splat(false);
                    var slot_use_bn32_multi: [MAX_BATCH_SLOTS]bool = @splat(false);
                    var slot_qf16_off: [MAX_BATCH_SLOTS]u64 = @splat(0);
                    if (can_bn32_b) {
                        var qf16_cursor: usize = 0;
                        for (0..b_len) |bi| {
                            const m_b = lens[bi];
                            const kv_len_b = slot_pos[bi] + m_b;
                            const want_m1 = (m_b == 1 and gqa_b <= 16 and kv_len_b >= 1024);
                            const want_multi = false;
                            if (want_m1 or want_multi) {
                                const padded_rows = std.mem.alignForward(usize, m_b * gqa_b, 64);
                                const need_elems = n_kv * padded_rows * hd;
                                if (qf16_cursor + need_elems <= q_f16_cap_elems) {
                                    slot_qf16_off[bi] = @intCast(qf16_cursor * @sizeOf(u16));
                                    qf16_cursor += need_elems;
                                    slot_use_bn32_m1[bi] = want_m1;
                                    slot_use_bn32_multi[bi] = want_multi;
                                }
                            }
                        }
                    }

                    if (fused_exact_i8_prep) {
                        for (slot_indices, 0..) |si, bi| {
                            const sl = &self.batch_slots[si].?;
                            const st = &sl.full_kv[fi];
                            const m_b = lens[bi];
                            const ro = row_off[bi];
                            const q_src = if (cfg.attn_output_gate)
                                BufferSlice.at(&self.q_gate_buf, @as(u64, @intCast(ro * q_proj_out * @sizeOf(f32))))
                            else
                                BufferSlice.at(&self.q_buf, @as(u64, @intCast(ro * q_dim * @sizeOf(f32))));
                            const q_out_s = BufferSlice.at(&self.q_buf, @as(u64, @intCast(ro * q_dim * @sizeOf(f32))));
                            const gate_out_s = BufferSlice.at(&self.gate_buf, @as(u64, @intCast(ro * q_dim * @sizeOf(f32))));
                            const k_s = BufferSlice.at(&self.k_buf, @as(u64, @intCast(ro * kv_dim * @sizeOf(f32))));
                            const v_s = BufferSlice.at(&self.v_buf, @as(u64, @intCast(ro * kv_dim * @sizeOf(f32))));

                            if (slot_use_bn32_m1[bi] or slot_use_bn32_multi[bi]) {
                                try self.qwen38_kernels.encodeFullQPrepGqaF16(
                                    &enc,
                                    q_src,
                                    BufferSlice.whole(&w.q_norm),
                                    BufferSlice.at(&self.attn_out_f16, slot_qf16_off[bi]),
                                    gate_out_s,
                                    m_b,
                                    n_heads,
                                    n_kv,
                                    hd,
                                    rdim,
                                    slot_pos[bi],
                                    cfg.attn_output_gate,
                                    cfg.rms_norm_eps,
                                    cfg.rope_theta,
                                    cfg.rope_yarn_factor,
                                    cfg.rope_yarn_orig_max_pos,
                                    cfg.rope_yarn_beta_fast,
                                    cfg.rope_yarn_beta_slow,
                                );
                            } else {
                                try self.qwen38_kernels.encodeFullQPrep(
                                    &enc,
                                    q_src,
                                    BufferSlice.whole(&w.q_norm),
                                    q_out_s,
                                    gate_out_s,
                                    m_b,
                                    n_heads,
                                    hd,
                                    rdim,
                                    slot_pos[bi],
                                    cfg.attn_output_gate,
                                    cfg.rms_norm_eps,
                                    cfg.rope_theta,
                                    cfg.rope_yarn_factor,
                                    cfg.rope_yarn_orig_max_pos,
                                    cfg.rope_yarn_beta_fast,
                                    cfg.rope_yarn_beta_slow,
                                );
                            }
                            try self.qwen38_kernels.encodeFullKvPrepI8(
                                &enc,
                                k_s,
                                v_s,
                                BufferSlice.whole(&w.k_norm),
                                BufferSlice.whole(&st.k_fine),
                                BufferSlice.whole(&st.v_fine),
                                BufferSlice.whole(&st.k_scales.?),
                                BufferSlice.whole(&st.v_scales.?),
                                m_b,
                                n_kv,
                                hd,
                                rdim,
                                slot_pos[bi],
                                slot_pos[bi],
                                st.padded_seq,
                                cfg.rms_norm_eps,
                                cfg.rope_theta,
                                cfg.rope_yarn_factor,
                                cfg.rope_yarn_orig_max_pos,
                                cfg.rope_yarn_beta_fast,
                                cfg.rope_yarn_beta_slow,
                            );
                        }
                        enc.memoryBarrier();
                    } else {
                        if (cfg.attn_output_gate) {
                            try self.qwen38_kernels.encodeSplitQGate(&enc, BufferSlice.whole(&self.q_gate_buf), BufferSlice.whole(&self.q_buf), BufferSlice.whole(&self.gate_buf), total_m, n_heads, hd);
                            enc.memoryBarrier();
                        }
                        try self.photon_kernels.encodeRmsNorm(&enc, BufferSlice.whole(&self.q_buf), BufferSlice.whole(&w.q_norm), BufferSlice.whole(&self.q_buf), total_m * n_heads, hd, cfg.rms_norm_eps);
                        try self.photon_kernels.encodeRmsNorm(&enc, BufferSlice.whole(&self.k_buf), BufferSlice.whole(&w.k_norm), BufferSlice.whole(&self.k_buf), total_m * n_kv, hd, cfg.rms_norm_eps);
                        enc.memoryBarrier();

                        for (0..b_len) |bi| {
                            const m_b = lens[bi];
                            const ro = row_off[bi];
                            const q_s = BufferSlice.at(&self.q_buf, @as(u64, @intCast(ro * q_dim * @sizeOf(f32))));
                            const k_s = BufferSlice.at(&self.k_buf, @as(u64, @intCast(ro * kv_dim * @sizeOf(f32))));
                            try self.qwen38_kernels.encodePartialRopeYarnInPlace(
                                &enc,
                                q_s,
                                m_b,
                                n_heads,
                                hd,
                                rdim,
                                slot_pos[bi],
                                cfg.rope_theta,
                                cfg.rope_yarn_factor,
                                cfg.rope_yarn_orig_max_pos,
                                cfg.rope_yarn_beta_fast,
                                cfg.rope_yarn_beta_slow,
                            );
                            try self.qwen38_kernels.encodePartialRopeYarnInPlace(
                                &enc,
                                k_s,
                                m_b,
                                n_kv,
                                hd,
                                rdim,
                                slot_pos[bi],
                                cfg.rope_theta,
                                cfg.rope_yarn_factor,
                                cfg.rope_yarn_orig_max_pos,
                                cfg.rope_yarn_beta_fast,
                                cfg.rope_yarn_beta_slow,
                            );
                        }
                        enc.memoryBarrier();

                        for (slot_indices, 0..) |si, bi| {
                            const sl = &self.batch_slots[si].?;
                            const st = &sl.full_kv[fi];
                            const m_b = lens[bi];
                            const ro = row_off[bi];
                            const k_s = BufferSlice.at(&self.k_buf, @as(u64, @intCast(ro * kv_dim * @sizeOf(f32))));
                            const v_s = BufferSlice.at(&self.v_buf, @as(u64, @intCast(ro * kv_dim * @sizeOf(f32))));
                            switch (st.format) {
                                .f32 => try self.qwen38_kernels.encodeKvWriteF32(&enc, k_s, v_s, BufferSlice.whole(&st.k_fine), BufferSlice.whole(&st.v_fine), m_b, n_kv, hd, slot_pos[bi], st.padded_seq),
                                .i8 => try self.qwen38_kernels.encodeKvWriteI8(&enc, k_s, v_s, BufferSlice.whole(&st.k_fine), BufferSlice.whole(&st.v_fine), BufferSlice.whole(&st.k_scales.?), BufferSlice.whole(&st.v_scales.?), m_b, n_kv, hd, slot_pos[bi], st.padded_seq),
                                .q4 => try self.qwen38_kernels.encodeKvWriteQ4(&enc, k_s, v_s, BufferSlice.whole(&st.k_fine), BufferSlice.whole(&st.v_fine), m_b, n_kv, hd, slot_pos[bi], st.padded_seq),
                            }
                        }
                        enc.memoryBarrier();
                    }

                    // Per-slot Exact Dense SDPA: run Stage 1 across ALL B slots concurrently using
                    // per-slot Split-K slices (ZERO barriers inside the slot loop!), then ONE shared
                    // barrier + concurrent Stage 2 merge (or fused merge + sigmoid gate + FWHT)!
                    var slot_merge_splits: [MAX_BATCH_SLOTS]usize = @splat(0);
                    var any_slot_needs_merge = false;
                    var all_slots_need_merge = true;
                    for (slot_indices, 0..) |si, bi| {
                        const sl = &self.batch_slots[si].?;
                        const st = &sl.full_kv[fi];
                        const m_b = lens[bi];
                        const ro = row_off[bi];
                        const kv_len = slot_pos[bi] + m_b;
                        const q_s = BufferSlice.at(&self.q_buf, @as(u64, @intCast(ro * q_dim * @sizeOf(f32))));
                        const attn_s = BufferSlice.at(&self.attn_out, @as(u64, @intCast(ro * q_dim * @sizeOf(f32))));
                        const part_out_b = BufferSlice.at(&self.batch_splitk_partial_out.?, @as(u64, @intCast(bi)) * slot_part_out_bytes);
                        const part_ml_b = BufferSlice.at(&self.batch_splitk_partial_ml.?, @as(u64, @intCast(bi)) * slot_part_ml_bytes);
                        const total_blks = (kv_len + st.block_size - 1) / st.block_size;
                        const use_prefill_sdpa = (m_b >= 8) or (all_logits and m_b >= 4 and kv_len > 256) or
                            (st.format == .i8 and m_b >= 2 and kv_len >= 1024);

                        if (slot_use_bn32_m1[bi]) {
                            const max_decode_splits: usize = @max(@as(usize, 1), @min(@as(usize, 64), splitk_total_q_splits));
                            const decode_splits: usize = @min(max_decode_splits, @max(@as(usize, 2), kv_len / 128));
                            const qf16_s = BufferSlice.at(&self.attn_out_f16, slot_qf16_off[bi]);
                            try self.fast_kernels.encodeDenseSdpaM1Hd256NaxSplitKI8Stage1(
                                &enc,
                                qf16_s,
                                BufferSlice.whole(&st.k_fine),
                                BufferSlice.whole(&st.v_fine),
                                BufferSlice.whole(&st.k_scales.?),
                                BufferSlice.whole(&st.v_scales.?),
                                part_out_b,
                                part_ml_b,
                                kv_len,
                                n_heads,
                                n_kv,
                                hd,
                                slot_pos[bi],
                                st.block_size,
                                st.padded_seq,
                                decode_splits,
                            );
                            slot_merge_splits[bi] = decode_splits;
                            any_slot_needs_merge = true;
                        } else if (slot_use_bn32_multi[bi]) {
                            const qf16_s = BufferSlice.at(&self.attn_out_f16, slot_qf16_off[bi]);
                            if (m_b <= 17 and m_b <= splitk_q_cap) {
                                const max_splits: usize = @max(@as(usize, 1), @min(@as(usize, 32), splitk_total_q_splits / m_b));
                                const splits: usize = if (kv_len < 384) 1 else @min(max_splits, @max(@as(usize, 2), kv_len / 256));
                                try self.fast_kernels.encodeDenseSdpaHd256Bm64Bn32SplitKNaxI8Stage1(
                                    &enc,
                                    qf16_s,
                                    BufferSlice.whole(&st.k_fine),
                                    BufferSlice.whole(&st.v_fine),
                                    BufferSlice.whole(&st.k_scales.?),
                                    BufferSlice.whole(&st.v_scales.?),
                                    part_out_b,
                                    part_ml_b,
                                    m_b,
                                    kv_len,
                                    n_heads,
                                    n_kv,
                                    hd,
                                    slot_pos[bi],
                                    st.block_size,
                                    st.padded_seq,
                                    splits,
                                );
                                slot_merge_splits[bi] = splits;
                                any_slot_needs_merge = true;
                            } else {
                                try self.fast_kernels.encodeDenseSdpaHd256Bm32Bn32PrefillNaxI8(
                                    &enc,
                                    qf16_s,
                                    BufferSlice.whole(&st.k_fine),
                                    BufferSlice.whole(&st.v_fine),
                                    BufferSlice.whole(&st.k_scales.?),
                                    BufferSlice.whole(&st.v_scales.?),
                                    attn_s,
                                    m_b,
                                    kv_len,
                                    n_heads,
                                    n_kv,
                                    hd,
                                    slot_pos[bi],
                                    st.block_size,
                                    st.padded_seq,
                                );
                                all_slots_need_merge = false;
                            }
                        } else if (use_prefill_sdpa) {
                            const use_prefill_splitk = (m_b <= 17 and m_b <= splitk_q_cap and total_blks >= fast_mod.SPLIT_KV_MIN_SELECTED_BLOCKS);
                            const verify_max_splits: usize = @max(@as(usize, 1), @min(@as(usize, 32), splitk_total_q_splits / m_b));
                            const verify_splits: usize = @min(verify_max_splits, @max(fast_mod.SPLIT_KV_PREFILL_SPLITS, kv_len / 256));
                            switch (st.format) {
                                .f32 => if (use_prefill_splitk) {
                                    try self.fast_kernels.encodeDenseSdpaPrefillFastSplitKF32Stage1(
                                        &enc,
                                        q_s,
                                        BufferSlice.whole(&st.k_fine),
                                        BufferSlice.whole(&st.v_fine),
                                        part_out_b,
                                        part_ml_b,
                                        m_b,
                                        kv_len,
                                        n_heads,
                                        n_kv,
                                        hd,
                                        slot_pos[bi],
                                        st.block_size,
                                        st.padded_seq,
                                        verify_splits,
                                    );
                                    slot_merge_splits[bi] = verify_splits;
                                    any_slot_needs_merge = true;
                                } else {
                                    try self.fast_kernels.encodeDenseSdpaPrefillFastF32(
                                        &enc,
                                        q_s,
                                        BufferSlice.whole(&st.k_fine),
                                        BufferSlice.whole(&st.v_fine),
                                        attn_s,
                                        m_b,
                                        kv_len,
                                        n_heads,
                                        n_kv,
                                        hd,
                                        slot_pos[bi],
                                        st.block_size,
                                        st.padded_seq,
                                    );
                                    all_slots_need_merge = false;
                                },
                                .i8 => if (use_prefill_splitk) {
                                    try self.fast_kernels.encodeDenseSdpaPrefillFastSplitKI8Stage1(
                                        &enc,
                                        q_s,
                                        BufferSlice.whole(&st.k_fine),
                                        BufferSlice.whole(&st.v_fine),
                                        BufferSlice.whole(&st.k_scales.?),
                                        BufferSlice.whole(&st.v_scales.?),
                                        part_out_b,
                                        part_ml_b,
                                        m_b,
                                        kv_len,
                                        n_heads,
                                        n_kv,
                                        hd,
                                        slot_pos[bi],
                                        st.block_size,
                                        st.padded_seq,
                                        verify_splits,
                                    );
                                    slot_merge_splits[bi] = verify_splits;
                                    any_slot_needs_merge = true;
                                } else {
                                    try self.fast_kernels.encodeDenseSdpaPrefillFastI8(
                                        &enc,
                                        q_s,
                                        BufferSlice.whole(&st.k_fine),
                                        BufferSlice.whole(&st.v_fine),
                                        BufferSlice.whole(&st.k_scales.?),
                                        BufferSlice.whole(&st.v_scales.?),
                                        attn_s,
                                        m_b,
                                        kv_len,
                                        n_heads,
                                        n_kv,
                                        hd,
                                        slot_pos[bi],
                                        st.block_size,
                                        st.padded_seq,
                                    );
                                    all_slots_need_merge = false;
                                },
                                .q4 => if (use_prefill_splitk) {
                                    try self.fast_kernels.encodeDenseSdpaPrefillFastSplitKQ4Stage1(
                                        &enc,
                                        q_s,
                                        BufferSlice.whole(&st.k_fine),
                                        BufferSlice.whole(&st.v_fine),
                                        part_out_b,
                                        part_ml_b,
                                        m_b,
                                        kv_len,
                                        n_heads,
                                        n_kv,
                                        hd,
                                        slot_pos[bi],
                                        st.block_size,
                                        st.padded_seq,
                                        verify_splits,
                                    );
                                    slot_merge_splits[bi] = verify_splits;
                                    any_slot_needs_merge = true;
                                } else {
                                    try self.fast_kernels.encodeDenseSdpaPrefillFastQ4(
                                        &enc,
                                        q_s,
                                        BufferSlice.whole(&st.k_fine),
                                        BufferSlice.whole(&st.v_fine),
                                        attn_s,
                                        m_b,
                                        kv_len,
                                        n_heads,
                                        n_kv,
                                        hd,
                                        slot_pos[bi],
                                        st.block_size,
                                        st.padded_seq,
                                    );
                                    all_slots_need_merge = false;
                                },
                            }
                        } else {
                            const max_decode_splits: usize = @max(@as(usize, 1), @min(@as(usize, 64), splitk_total_q_splits / m_b));
                            const decode_splits: usize = if (kv_len < 384)
                                1
                            else if (m_b == 1)
                                @min(max_decode_splits, @max(@as(usize, 2), kv_len / 128))
                            else
                                @min(max_decode_splits, @max(@as(usize, 2), kv_len / 256));
                            switch (st.format) {
                                .f32 => {
                                    try self.fast_kernels.encodeDenseSdpaDecodeSplitKF32Stage1(&enc, q_s, BufferSlice.whole(&st.k_fine), BufferSlice.whole(&st.v_fine), part_out_b, part_ml_b, m_b, kv_len, n_heads, n_kv, hd, slot_pos[bi], st.block_size, st.padded_seq, decode_splits);
                                    slot_merge_splits[bi] = decode_splits;
                                    any_slot_needs_merge = true;
                                },
                                .i8 => {
                                    const needs_merge = try self.fast_kernels.encodeDenseSdpaDecodeSplitKI8Stage1(&enc, q_s, BufferSlice.whole(&st.k_fine), BufferSlice.whole(&st.v_fine), BufferSlice.whole(&st.k_scales.?), BufferSlice.whole(&st.v_scales.?), part_out_b, part_ml_b, attn_s, m_b, kv_len, n_heads, n_kv, hd, slot_pos[bi], st.block_size, st.padded_seq, decode_splits);
                                    if (needs_merge) {
                                        slot_merge_splits[bi] = decode_splits;
                                        any_slot_needs_merge = true;
                                    } else {
                                        all_slots_need_merge = false;
                                    }
                                },
                                .q4 => {
                                    try self.fast_kernels.encodeDenseSdpaDecodeSplitKQ4Stage1(&enc, q_s, BufferSlice.whole(&st.k_fine), BufferSlice.whole(&st.v_fine), part_out_b, part_ml_b, m_b, kv_len, n_heads, n_kv, hd, slot_pos[bi], st.block_size, st.padded_seq, decode_splits);
                                    slot_merge_splits[bi] = decode_splits;
                                    any_slot_needs_merge = true;
                                },
                            }
                        }
                    }

                    const can_fuse_batch_merge_hint8 = (all_slots_need_merge and any_slot_needs_merge and (use_hint8_decode or use_dual_fp16) and (q_dim % 256) == 0 and hd == 256);
                    const can_fuse_batch_merge_w8a8_pc = (all_slots_need_merge and any_slot_needs_merge and use_w8a8 and self.weights.w8a8_prefill.?.layers[li].full_attention.o_proj.is_per_channel and (q_dim % 256) == 0 and (q_dim / 256) <= 32 and hd == 256);
                    var batch_sdpa_fused_rot = false;
                    var batch_sdpa_fused_i8 = false;

                    if (any_slot_needs_merge) {
                        enc.memoryBarrier();
                        if (can_fuse_batch_merge_hint8) {
                            for (0..b_len) |bi| {
                                const ro = row_off[bi];
                                const gate_s = BufferSlice.at(&self.gate_buf, @as(u64, @intCast(ro * q_dim * @sizeOf(f32))));
                                const rot_s = BufferSlice.at(&self.hint8_x_rot.?, @as(u64, @intCast(ro * q_dim * @sizeOf(f32))));
                                const part_out_b = BufferSlice.at(&self.batch_splitk_partial_out.?, @as(u64, @intCast(bi)) * slot_part_out_bytes);
                                const part_ml_b = BufferSlice.at(&self.batch_splitk_partial_ml.?, @as(u64, @intCast(bi)) * slot_part_ml_bytes);
                                try self.fast_kernels.encodeSdpaSplitKMergeGateFwhtF32(&enc, part_out_b, part_ml_b, gate_s, rot_s, lens[bi], n_heads, hd, slot_merge_splits[bi], w8_seed, cfg.attn_output_gate);
                            }
                            batch_sdpa_fused_rot = true;
                        } else if (can_fuse_batch_merge_w8a8_pc) {
                            const w8_o_seed = self.weights.w8a8_prefill.?.layers[li].full_attention.o_proj.seed;
                            for (0..b_len) |bi| {
                                const ro = row_off[bi];
                                const gate_s = BufferSlice.at(&self.gate_buf, @as(u64, @intCast(ro * q_dim * @sizeOf(f32))));
                                const xi8_s = BufferSlice.at(&self.w8a8_x_i8.?, @as(u64, @intCast(ro * q_dim * @sizeOf(i8))));
                                const xsc_s = BufferSlice.at(&self.w8a8_x_scales.?, @as(u64, @intCast(ro * @sizeOf(f32))));
                                const part_out_b = BufferSlice.at(&self.batch_splitk_partial_out.?, @as(u64, @intCast(bi)) * slot_part_out_bytes);
                                const part_ml_b = BufferSlice.at(&self.batch_splitk_partial_ml.?, @as(u64, @intCast(bi)) * slot_part_ml_bytes);
                                try self.fast_kernels.encodeSdpaSplitKMergeGateFwhtI8Pc(&enc, part_out_b, part_ml_b, gate_s, xi8_s, xsc_s, lens[bi], n_heads, hd, slot_merge_splits[bi], w8_o_seed, cfg.attn_output_gate);
                            }
                            batch_sdpa_fused_i8 = true;
                        } else {
                            for (0..b_len) |bi| {
                                if (slot_merge_splits[bi] == 0) continue;
                                const ro = row_off[bi];
                                const attn_s = BufferSlice.at(&self.attn_out, @as(u64, @intCast(ro * q_dim * @sizeOf(f32))));
                                const part_out_b = BufferSlice.at(&self.batch_splitk_partial_out.?, @as(u64, @intCast(bi)) * slot_part_out_bytes);
                                const part_ml_b = BufferSlice.at(&self.batch_splitk_partial_ml.?, @as(u64, @intCast(bi)) * slot_part_ml_bytes);
                                try self.fast_kernels.encodeSplitKMerge(&enc, part_out_b, part_ml_b, attn_s, lens[bi], n_heads, hd, slot_merge_splits[bi]);
                            }
                        }
                    }
                    enc.memoryBarrier();

                    var attn_f16: ?BufferSlice = null;
                    const fuse_gate_hint8 = (cfg.attn_output_gate and (use_hint8_decode or use_dual_fp16) and self.int8_kernels.?.hasSigmoidGateRotateHint8());
                    const fuse_gate_w8a8_pc = (cfg.attn_output_gate and use_w8a8 and self.weights.w8a8_prefill.?.layers[li].full_attention.o_proj.is_per_channel and self.int8_kernels.?.hasSigmoidGateFwhtPc());
                    if (!batch_sdpa_fused_rot and !batch_sdpa_fused_i8) {
                        if (cfg.attn_output_gate and !fuse_gate_hint8 and !fuse_gate_w8a8_pc) {
                            if (use_nax_f16) {
                                try self.qwen38_kernels.encodeApplySigmoidGateToF16(&enc, BufferSlice.whole(&self.attn_out), BufferSlice.whole(&self.gate_buf), BufferSlice.whole(&self.attn_out_f16), total_m * q_dim);
                                enc.memoryBarrier();
                                attn_f16 = BufferSlice.whole(&self.attn_out_f16);
                            } else {
                                try self.qwen38_kernels.encodeApplySigmoidGate(&enc, BufferSlice.whole(&self.attn_out), BufferSlice.whole(&self.gate_buf), total_m * q_dim);
                                enc.memoryBarrier();
                            }
                        } else if (!cfg.attn_output_gate and use_nax_f16) {
                            try self.int8_kernels.?.encodeCastF32ToF16(&enc, BufferSlice.whole(&self.attn_out), BufferSlice.whole(&self.attn_out_f16), total_m * q_dim);
                            enc.memoryBarrier();
                            attn_f16 = BufferSlice.whole(&self.attn_out_f16);
                        }
                    }

                    if (use_dual_fp16) {
                        const ik = self.int8_kernels.?;
                        const bank = &self.weights.w8a8_prefill.?.banks[li].full_attention;
                        const x_dual = BufferSlice.whole(&self.ffn_f16);
                        if (batch_sdpa_fused_rot) {
                            try ik.encodePackDualFp16(&enc, BufferSlice.whole(&self.hint8_x_rot.?), x_dual, total_m, q_dim);
                        } else if (fuse_gate_hint8) {
                            try ik.encodeSigmoidGateRotateHint8DualFp16(&enc, BufferSlice.whole(&self.attn_out), BufferSlice.whole(&self.gate_buf), x_dual, total_m, q_dim, w8_seed);
                        } else {
                            try ik.encodeRotateHint8DualFp16(&enc, BufferSlice.whole(&self.attn_out), x_dual, total_m, q_dim, w8_seed);
                        }
                        enc.memoryBarrier();
                        try ik.encodeMatmulI8DualFp16PcAddResidual(&enc, x_dual, bank.o_proj.weightsSlice(), bank.o_proj.scalesSlice(), null, cur_in, cur_out, total_m, d, q_dim);
                        enc.memoryBarrier();
                        try self.encodeDualFp16Hint8PcMlp(ik, &enc, cur_out, BufferSlice.whole(&w.post_attention_layernorm), &bank.mlp_gate_up_bank, &bank.mlp_down, cur_in, total_m, d, ff, cfg.rms_norm_eps, w8_seed);
                    } else if (use_hint8_decode) {
                        const ik = self.int8_kernels.?;
                        const bank = &self.weights.w8a8_prefill.?.banks[li].full_attention;
                        const x_rot = BufferSlice.whole(&self.hint8_x_rot.?);
                        if (!batch_sdpa_fused_rot) {
                            if (fuse_gate_hint8) {
                                try ik.encodeSigmoidGateRotateHint8B256(&enc, BufferSlice.whole(&self.attn_out), BufferSlice.whole(&self.gate_buf), x_rot, total_m, q_dim, w8_seed);
                            } else {
                                try ik.encodeRotateHint8B256(&enc, BufferSlice.whole(&self.attn_out), x_rot, total_m, q_dim, w8_seed);
                            }
                            enc.memoryBarrier();
                        }
                        if (use_hint8_f16in and bank.o_proj.is_per_channel) {
                            const x_f16 = BufferSlice.whole(&self.ffn_f16);
                            try ik.encodeCastF32ToF16(&enc, x_rot, x_f16, total_m * q_dim);
                            enc.memoryBarrier();
                            try self.fast_kernels.encodeGemvHint8PcF16InAddResidual(&enc, x_f16, bank.o_proj.weightsSlice(), bank.o_proj.scalesSlice(), cur_in, cur_out, total_m, d, q_dim);
                        } else if (bank.o_proj.is_per_channel) {
                            try ik.encodeGemvHint8PcPreRotatedAddResidual(&enc, x_rot, bank.o_proj.weightsSlice(), bank.o_proj.scalesSlice(), null, cur_in, cur_out, total_m, d, q_dim);
                        } else {
                            try ik.encodeGemvHint8PreRotatedAddResidual(&enc, x_rot, bank.o_proj.weightsSlice(), bank.o_proj.scalesSlice(), null, cur_in, cur_out, total_m, d, q_dim);
                        }
                        enc.memoryBarrier();
                        try ik.encodeRmsNormRotateHint8B256(&enc, cur_out, BufferSlice.whole(&w.post_attention_layernorm), x_rot, total_m, d, cfg.rms_norm_eps, w8_seed);
                        enc.memoryBarrier();
                        if (use_hint8_f16in and bank.mlp_gate_up_bank.is_per_channel) {
                            const x_f16 = BufferSlice.whole(&self.ffn_f16);
                            try ik.encodeCastF32ToF16(&enc, x_rot, x_f16, total_m * d);
                            enc.memoryBarrier();
                            try self.fast_kernels.encodeGemvHint8PcF16InSwiGluStacked(&enc, x_f16, BufferSlice.whole(&bank.mlp_gate_up_bank.weights), BufferSlice.whole(&bank.mlp_gate_up_bank.scales), BufferSlice.whole(&self.ffn_gate), total_m, d, ff, bank.mlp_gate_up_bank.scale_elem_offsets[0], bank.mlp_gate_up_bank.scale_elem_offsets[1]);
                        } else {
                            try metal_mod.encodeGateUpSwiGluStacked(ik, &enc, x_rot, &bank.mlp_gate_up_bank, BufferSlice.whole(&self.ffn_gate), total_m);
                        }
                        enc.memoryBarrier();
                        try ik.encodeRotateHint8B256(&enc, BufferSlice.whole(&self.ffn_gate), x_rot, total_m, ff, w8_seed);
                        enc.memoryBarrier();
                        if (use_hint8_f16in and bank.mlp_down.is_per_channel) {
                            const x_f16 = BufferSlice.whole(&self.ffn_f16);
                            try ik.encodeCastF32ToF16(&enc, x_rot, x_f16, total_m * ff);
                            enc.memoryBarrier();
                            try self.fast_kernels.encodeGemvHint8PcF16InAddResidual(&enc, x_f16, bank.mlp_down.weightsSlice(), bank.mlp_down.scalesSlice(), cur_out, cur_in, total_m, d, ff);
                        } else if (bank.mlp_down.is_per_channel) {
                            try ik.encodeGemvHint8PcPreRotatedAddResidual(&enc, x_rot, bank.mlp_down.weightsSlice(), bank.mlp_down.scalesSlice(), null, cur_out, cur_in, total_m, d, ff);
                        } else {
                            try ik.encodeGemvHint8PreRotatedAddResidual(&enc, x_rot, bank.mlp_down.weightsSlice(), bank.mlp_down.scalesSlice(), null, cur_out, cur_in, total_m, d, ff);
                        }
                        enc.memoryBarrier();
                    } else if (use_w8a8) {
                        const ik = self.int8_kernels.?;
                        const w8 = &self.weights.w8a8_prefill.?.layers[li].full_attention;
                        const bank = &self.weights.w8a8_prefill.?.banks[li].full_attention;
                        const x_i8 = BufferSlice.whole(&self.w8a8_x_i8.?);
                        const x_sc = BufferSlice.whole(&self.w8a8_x_scales.?);
                        if (batch_sdpa_fused_i8) {
                            _ = try self.encodeW8A8PcMatmulOrSingleRead(ik, &enc, x_i8, x_sc, w8.o_proj.weightsSlice(), w8.o_proj.scalesSlice(), null, BufferSlice.whole(&self.sub_out), total_m, d, q_dim);
                        } else if (fuse_gate_w8a8_pc) {
                            try ik.encodeSigmoidGateFwhtQuantizeI8Pc(&enc, BufferSlice.whole(&self.attn_out), BufferSlice.whole(&self.gate_buf), x_i8, x_sc, total_m, q_dim, w8.o_proj.seed);
                            enc.memoryBarrier();
                            _ = try self.encodeW8A8PcMatmulOrSingleRead(ik, &enc, x_i8, x_sc, w8.o_proj.weightsSlice(), w8.o_proj.scalesSlice(), null, BufferSlice.whole(&self.sub_out), total_m, d, q_dim);
                        } else if (w8.o_proj.is_per_channel and self.useSingleReadW8A8Pc(total_m, d, q_dim)) {
                            try ik.encodeFwhtQuantizeI8Pc(&enc, BufferSlice.whole(&self.attn_out), x_i8, x_sc, total_m, q_dim, w8.o_proj.seed);
                            enc.memoryBarrier();
                            try self.fast_kernels.encodeMatmulI8W8A8PcSingleRead(&enc, x_i8, x_sc, w8.o_proj.weightsSlice(), w8.o_proj.scalesSlice(), null, BufferSlice.whole(&self.sub_out), total_m, d, q_dim);
                        } else {
                            try ik.dispatchMatmulI8W8A8Hadamard(&enc, BufferSlice.whole(&self.attn_out), x_i8, x_sc, &w8.o_proj, null, BufferSlice.whole(&self.sub_out), total_m);
                        }
                        enc.memoryBarrier();
                        if (bank.mlp_gate_up_bank.is_per_channel) {
                            try ik.encodeResidualAddRmsNormFwhtI8Pc(&enc, cur_in, BufferSlice.whole(&self.sub_out), BufferSlice.whole(&w.post_attention_layernorm), cur_out, x_i8, x_sc, total_m, d, cfg.rms_norm_eps, w8_seed);
                        } else {
                            try ik.encodeResidualAddRmsNormFwhtI8B256(&enc, cur_in, BufferSlice.whole(&self.sub_out), BufferSlice.whole(&w.post_attention_layernorm), cur_out, x_i8, x_sc, total_m, d, cfg.rms_norm_eps, w8_seed);
                        }
                        enc.memoryBarrier();
                        if (ik.hasW8A8Stacked()) {
                            try self.encodeW8A8PcStacked4OrSingleRead(ik, &enc, x_i8, x_sc, &bank.mlp_gate_up_bank, BufferSlice.whole(&self.ffn_gate), BufferSlice.whole(&self.ffn_up), null, null, total_m);
                        } else if (bank.mlp_gate_up_bank.is_per_channel) {
                            _ = try self.encodeW8A8PcMatmulOrSingleRead(ik, &enc, x_i8, x_sc, w8.mlp_gate.weightsSlice(), w8.mlp_gate.scalesSlice(), null, BufferSlice.whole(&self.ffn_gate), total_m, ff, d);
                            _ = try self.encodeW8A8PcMatmulOrSingleRead(ik, &enc, x_i8, x_sc, w8.mlp_up.weightsSlice(), w8.mlp_up.scalesSlice(), null, BufferSlice.whole(&self.ffn_up), total_m, ff, d);
                        } else {
                            try ik.encodeMatmulI8W8A8HadamardB256(&enc, x_i8, x_sc, w8.mlp_gate.weightsSlice(), w8.mlp_gate.scalesSlice(), null, BufferSlice.whole(&self.ffn_gate), total_m, ff, d);
                            try ik.encodeMatmulI8W8A8HadamardB256(&enc, x_i8, x_sc, w8.mlp_up.weightsSlice(), w8.mlp_up.scalesSlice(), null, BufferSlice.whole(&self.ffn_up), total_m, ff, d);
                        }
                        enc.memoryBarrier();
                        if (w8.mlp_down.is_per_channel) {
                            if (total_m <= 16 and ff >= 8192 and self.w8a8_part_amax != null) {
                                try ik.encodeSiluMulFwhtI8PcSplit(&enc, BufferSlice.whole(&self.ffn_gate), BufferSlice.whole(&self.ffn_up), BufferSlice.whole(&self.ffn_gate), BufferSlice.whole(&self.w8a8_part_amax.?), x_i8, x_sc, total_m, ff, w8_seed);
                            } else {
                                try ik.encodeSiluMulFwhtI8Pc(&enc, BufferSlice.whole(&self.ffn_gate), BufferSlice.whole(&self.ffn_up), x_i8, x_sc, total_m, ff, w8_seed);
                            }
                            enc.memoryBarrier();
                            if (try self.encodeW8A8PcMatmulOrSingleRead(ik, &enc, x_i8, x_sc, w8.mlp_down.weightsSlice(), w8.mlp_down.scalesSlice(), cur_out, cur_in, total_m, d, ff)) {
                                enc.memoryBarrier();
                            } else {
                                try ik.encodeMatmulI8W8A8Pc(&enc, x_i8, x_sc, w8.mlp_down.weightsSlice(), w8.mlp_down.scalesSlice(), null, BufferSlice.whole(&self.sub_out), total_m, d, ff);
                                enc.memoryBarrier();
                                if (defer_next_mlp_res) {
                                    deferred_mlp_res = true;
                                } else {
                                    try self.photon_kernels.encodeResidualAdd(&enc, cur_out, BufferSlice.whole(&self.sub_out), cur_in, total_m * d);
                                    enc.memoryBarrier();
                                }
                            }
                        } else {
                            try ik.encodeSiluMulFwhtI8B256(&enc, BufferSlice.whole(&self.ffn_gate), BufferSlice.whole(&self.ffn_up), x_i8, x_sc, total_m, ff, w8_seed);
                            enc.memoryBarrier();
                            if (total_m < 48 and ik.hasW8A8NarrowAddResidual()) {
                                try ik.encodeMatmulI8W8A8HadamardB256NarrowAddResidual(&enc, x_i8, x_sc, w8.mlp_down.weightsSlice(), w8.mlp_down.scalesSlice(), null, cur_out, cur_in, total_m, d, ff);
                                enc.memoryBarrier();
                            } else {
                                try ik.encodeMatmulI8W8A8HadamardB256(&enc, x_i8, x_sc, w8.mlp_down.weightsSlice(), w8.mlp_down.scalesSlice(), null, BufferSlice.whole(&self.sub_out), total_m, d, ff);
                                enc.memoryBarrier();
                                if (defer_next_mlp_res) {
                                    deferred_mlp_res = true;
                                } else {
                                    try self.photon_kernels.encodeResidualAdd(&enc, cur_out, BufferSlice.whole(&self.sub_out), cur_in, total_m * d);
                                    enc.memoryBarrier();
                                }
                            }
                        }
                    } else {
                        try metal_mod.encodeLinearDispatch(self.photon_kernels, self.qwen38_kernels, self.int8_kernels, &enc, BufferSlice.whole(&self.attn_out), attn_f16, &w.o_proj, BufferSlice.whole(&self.sub_out), total_m, d, q_dim);
                        enc.memoryBarrier();
                        if (use_nax_f16) {
                            try self.photon_kernels.encodeResidualAddRmsNormToF16(&enc, cur_in, BufferSlice.whole(&self.sub_out), BufferSlice.whole(&w.post_attention_layernorm), cur_out, BufferSlice.whole(&self.normed_f16), total_m, d, cfg.rms_norm_eps);
                        } else {
                            try self.photon_kernels.encodeResidualAddRmsNorm(&enc, cur_in, BufferSlice.whole(&self.sub_out), BufferSlice.whole(&w.post_attention_layernorm), cur_out, BufferSlice.whole(&self.normed), total_m, d, cfg.rms_norm_eps);
                        }
                        enc.memoryBarrier();
                        try metal_mod.encodeSwiGluMlp(self.photon_kernels, self.qwen38_kernels, self.int8_kernels, &enc, BufferSlice.whole(&self.normed), nf16, &w.mlp_gate, &w.mlp_up, &w.mlp_down, cur_out, BufferSlice.whole(&self.ffn_gate), BufferSlice.whole(&self.ffn_up), if (use_nax_f16) BufferSlice.whole(&self.ffn_f16) else null, BufferSlice.whole(&self.sub_out), cur_in, total_m, d, ff);
                        enc.memoryBarrier();
                    }
                },
            }

            if (self.num_tap_layers > 0) {
                if (self.tap_hidden_buf) |*tb| {
                    var tapped = false;
                    for (0..self.num_tap_layers) |ti| {
                        if (self.tap_layers[ti] == li) {
                            try self.qwen38_kernels.encodeTapHiddenCopy(
                                &enc,
                                cur_in,
                                BufferSlice.whole(tb),
                                total_m,
                                d,
                                self.num_tap_layers,
                                ti,
                                0,
                            );
                            tapped = true;
                        }
                    }
                    if (tapped) enc.memoryBarrier();
                }
            }
        }

        // Optional full-chunk post-final_norm hidden capture for batched MTP prompt KV prefill
        const captured_batch_mtp = (!all_logits and self.capture_mtp_hiddens and self.mtp_prefill_normed_buf != null and total_m <= self.max_batch_chunk);
        if (captured_batch_mtp) {
            try self.photon_kernels.encodeRmsNorm(
                &enc,
                cur_in,
                BufferSlice.whole(&self.weights.final_norm),
                BufferSlice.whole(&self.mtp_prefill_normed_buf.?),
                total_m,
                d,
                cfg.rms_norm_eps,
            );
            enc.memoryBarrier();
        }

        // 3. Final RMSNorm + batched `lm_head` (+ optional GPU batched argmax)
        if (n_logits > 0) {
            const norm_src = if (all_logits) cur_in else blk: {
                const cl = compute_logits_opt.?;
                var out_i: usize = 0;
                for (0..b_len) |bi| {
                    if (!cl[bi]) continue;
                    const src_row = row_off[bi] + lens[bi] - 1;
                    try self.qwen38_kernels.encodeCopyF32(
                        &enc,
                        BufferSlice.at(&self.hidden_a, @as(u64, @intCast(src_row * d * @sizeOf(f32)))),
                        BufferSlice.at(&self.sub_out, @as(u64, @intCast(out_i * d * @sizeOf(f32)))),
                        d,
                    );
                    out_i += 1;
                }
                enc.memoryBarrier();
                break :blk BufferSlice.whole(&self.sub_out);
            };
            const norm_dst = BufferSlice.whole(&self.normed);
            try self.photon_kernels.encodeRmsNorm(&enc, norm_src, BufferSlice.whole(&self.weights.final_norm), norm_dst, n_logits, d, cfg.rms_norm_eps);
            enc.memoryBarrier();

            if (can_fused_batch_argmax) {
                const lm_i8 = &self.weights.lm_head.?.i8;
                if (n_logits >= 5) {
                    try self.int8_kernels.?.encodeCastF32ToF16(&enc, norm_dst, BufferSlice.whole(&self.normed_f16), n_logits * d);
                    enc.memoryBarrier();
                    try self.fast_kernels.encodeLmHeadArgmaxNaxF16(
                        &enc,
                        BufferSlice.whole(&self.normed_f16),
                        lm_i8.weightsSlice(),
                        lm_i8.scalesSlice(),
                        BufferSlice.whole(&self.batch_argmax_vals.?),
                        BufferSlice.whole(&self.batch_argmax_idxs.?),
                        BufferSlice.whole(&self.batch_argmax_out.?),
                        n_logits,
                        cfg.vocab_size,
                        d,
                    );
                } else {
                    try self.fast_kernels.encodeLmHeadArgmaxSmallMF32(
                        &enc,
                        norm_dst,
                        lm_i8.weightsSlice(),
                        lm_i8.scalesSlice(),
                        BufferSlice.whole(&self.batch_argmax_vals.?),
                        BufferSlice.whole(&self.batch_argmax_idxs.?),
                        BufferSlice.whole(&self.batch_argmax_out.?),
                        n_logits,
                        cfg.vocab_size,
                        d,
                    );
                }
            } else {
                const logits_dst = BufferSlice.whole(&self.batch_logits_buf.?);
                if (use_dual_batch_lm_head) {
                    const ik = self.int8_kernels.?;
                    const lm_i8 = &self.weights.lm_head.?.i8;
                    const x_dual = BufferSlice.whole(&self.normed_f16);
                    if (lm_i8.is_hint8) {
                        try ik.encodeRotateHint8DualFp16(&enc, norm_dst, x_dual, n_logits, d, lm_i8.hint8_seed);
                    } else {
                        try ik.encodePackDualFp16(&enc, norm_dst, x_dual, n_logits, d);
                    }
                    enc.memoryBarrier();
                    try ik.encodeMatmulI8DualFp16Pc(&enc, x_dual, lm_i8.weightsSlice(), lm_i8.scalesSlice(), null, logits_dst, n_logits, cfg.vocab_size, d);
                } else if (self.weights.lm_head) |*h| {
                    var lm_f16: ?BufferSlice = null;
                    if ((use_dual_fp16 or use_nax_f16 or use_w8a8 or use_hint8_decode) and h.* == .i8 and !h.i8.is_hint8 and n_logits >= 5 and has_nax_f16) {
                        try self.int8_kernels.?.encodeCastF32ToF16(&enc, norm_dst, BufferSlice.whole(&self.normed_f16), n_logits * d);
                        enc.memoryBarrier();
                        lm_f16 = BufferSlice.whole(&self.normed_f16);
                    }
                    const x_rot_opt: ?BufferSlice = if (self.hint8_x_rot) |*b| BufferSlice.whole(b) else null;
                    const x_i8_opt: ?BufferSlice = if (self.w8a8_x_i8) |*b| BufferSlice.whole(b) else null;
                    const x_sc_opt: ?BufferSlice = if (self.w8a8_x_scales) |*b| BufferSlice.whole(b) else null;
                    try metal_mod.encodeLinearAny(
                        self.photon_kernels,
                        self.qwen38_kernels,
                        self.int8_kernels,
                        &enc,
                        norm_dst,
                        lm_f16,
                        x_rot_opt,
                        x_i8_opt,
                        x_sc_opt,
                        h,
                        logits_dst,
                        n_logits,
                        cfg.vocab_size,
                        d,
                    );
                } else {
                    try self.photon_kernels.encodeLinear(&enc, norm_dst, BufferSlice.whole(&self.weights.embed_tokens), null, logits_dst, n_logits, cfg.vocab_size, d);
                }
                switch (post_op) {
                    .none => {},
                    .argmax => {
                        enc.memoryBarrier();
                        try self.photon_kernels.encodeArgmaxBatched(
                            &enc,
                            logits_dst,
                            BufferSlice.whole(&self.batch_argmax_vals.?),
                            BufferSlice.whole(&self.batch_argmax_idxs.?),
                            BufferSlice.whole(&self.batch_argmax_out.?),
                            n_logits,
                            cfg.vocab_size,
                        );
                    },
                    .topk => |tk| {
                        const tb = &self.verify_topk_bufs.?;
                        enc.memoryBarrier();
                        try self.qwen38_kernels.encodeTopkSplitVF32(
                            &enc,
                            logits_dst,
                            BufferSlice.whole(&tb.part_ids),
                            BufferSlice.whole(&tb.part_vals),
                            BufferSlice.whole(&tb.part_flags),
                            BufferSlice.whole(&tb.out_ids),
                            BufferSlice.whole(&tb.out_vals),
                            BufferSlice.whole(&tb.out_flags),
                            n_logits,
                            cfg.vocab_size,
                            tk.top_k,
                        );
                    },
                    .topk_stats => |tks| {
                        const tb = &self.verify_topk_bufs.?;
                        enc.memoryBarrier();
                        try self.qwen38_kernels.encodeTopkSplitVStatsF32(
                            &enc,
                            logits_dst,
                            BufferSlice.whole(&tb.part_ids),
                            BufferSlice.whole(&tb.part_vals),
                            BufferSlice.whole(&tb.part_flags),
                            BufferSlice.whole(&tb.part_max),
                            BufferSlice.whole(&tb.part_sum_exp),
                            BufferSlice.whole(&tb.out_ids),
                            BufferSlice.whole(&tb.out_vals),
                            BufferSlice.whole(&tb.out_flags),
                            BufferSlice.whole(&tb.out_sum_exp),
                            n_logits,
                            cfg.vocab_size,
                            tks.top_k,
                            tks.inv_temp,
                        );
                    },
                }
            }
        }

        enc.end();
        _ = try cmd.commitAndWait(null, if (speculative_verify) "qwen38_verify_batch_slots" else "qwen38_prefill_batch_slots");

        for (slot_indices, 0..) |si, bi| {
            const sl = &self.batch_slots[si].?;
            sl.pos += lens[bi];
            sl.pending_gdn_replay_count = 0;
            sl.pending_gdn_replay_compact = false;
            sl.last_verify_ping_pong = slot_ping_pong[bi];
            sl.last_verify_m = if (speculative_verify) lens[bi] else 0;
            if (all_batch_pp) {
                sl.gdn_cap_slot ^= 1;
                sl.last_verify_dvsplit = true;
            } else {
                sl.last_verify_dvsplit = false;
            }
        }
        self.tap_last_rows = if (self.num_tap_layers > 0) total_m else 0;
        self.mtp_prefill_rows = if (captured_batch_mtp) total_m else 0;
        return .{ .total_m = total_m, .n_logits = n_logits };
    }
};

test "QWEN38-WAVE4: dv-split GDN (gva=3, M=1..17, in-reg replay, batch) + async prefill + decodeTopK128" {
    const allocator = std.testing.allocator;
    var device = Device.createDefault() catch |err| switch (err) {
        error.DeviceUnavailable => return error.SkipZigTest,
        else => return err,
    };
    defer device.deinit();

    var photon_k = try PhotonKernelLib.init(&device);
    defer photon_k.deinit();
    var q38_k = try Qwen38KernelLib.init(&device);
    defer q38_k.deinit();
    var int8_k = try Int8KernelLib.init(&device);
    defer int8_k.deinit();

    // Real Qwen3.8 geometry invariants: d_k=d_v=128, ck=4, odd gva=3 (hk=2, hv=6 -> val_dim=768), hd=256!
    const layer_types = try allocator.dupe(config_mod.LayerType, &[_]config_mod.LayerType{
        .linear_attention,
        .full_attention,
    });
    const cfg = Qwen38Config{
        .allocator = allocator,
        .vocab_size = 512,
        .hidden_size = 512,
        .intermediate_size = 512,
        .num_hidden_layers = 2,
        .rms_norm_eps = 1e-6,
        .tie_word_embeddings = false,
        .max_position_embeddings = 1024,
        .num_attention_heads = 4,
        .num_key_value_heads = 2,
        .head_dim = 256,
        .attn_output_gate = true,
        .rope_theta = 10_000_000.0,
        .partial_rotary_factor = 0.25,
        .linear_num_key_heads = 2,
        .linear_num_value_heads = 6,
        .linear_key_head_dim = 128,
        .linear_value_head_dim = 128,
        .linear_conv_kernel_dim = 4,
        .full_attention_interval = 2,
        .layer_types = layer_types,
    };
    var host_w = try Qwen38HostWeights.initSynthetic(allocator, cfg, 0x38_04_2026);
    defer host_w.deinit();

    var metal_w = try Qwen38MetalWeights.uploadFromHost(allocator, &device, &host_w, .i8, .private);
    defer metal_w.deinit();
    try metal_w.enableW8A8Prefill(&device, &q38_k, &int8_k);

    const hcfg = Qwen38HybridPhotonConfig{
        .recall_mode = .exact,
        .fine_kv_format = .i8,
        .recall_top_k = 64,
        .recall_local_blocks = 2,
    };
    var coarse_host = try HybridCoarseHostWeights.initDeterministic(allocator, cfg.hidden_size, hcfg, 0xC0A5E);
    defer coarse_host.deinit();
    var coarse_w = try HybridCoarseMetalWeights.upload(&device, &coarse_host, .private);
    defer coarse_w.deinit();

    // Session A: multi-chunk async prefill (chunk=16) + dv-split M=1/M=5/M=17 verify + in-register replay + batch!
    var sess_a = try Qwen38HybridPhotonSession.initDirectWithPrefillChunk(
        allocator,
        &device,
        &photon_k,
        &q38_k,
        &int8_k,
        &metal_w,
        &coarse_w,
        hcfg,
        512,
        17,
        16,
    );
    defer sess_a.deinit();

    // Session B: single-chunk sync reference (chunk=64)
    var sess_b = try Qwen38HybridPhotonSession.initDirectWithPrefillChunk(
        allocator,
        &device,
        &photon_k,
        &q38_k,
        &int8_k,
        &metal_w,
        &coarse_w,
        hcfg,
        512,
        17,
        64,
    );
    defer sess_b.deinit();

    // 1. Async multi-chunk prefill (3 chunks of 16 = 48 tokens) vs single-chunk sync prefill!
    var prompt: [48]u32 = undefined;
    for (&prompt, 0..) |*t, i| t.* = @intCast((i * 17 + 5) % cfg.vocab_size);
    const logits_async = try allocator.dupe(f32, try sess_a.prefill(&prompt));
    defer allocator.free(logits_async);
    const logits_sync = try allocator.dupe(f32, try sess_b.prefill(&prompt));
    defer allocator.free(logits_sync);

    var max_diff_prefill: f32 = 0.0;
    for (logits_async, logits_sync) |a, b| {
        max_diff_prefill = @max(max_diff_prefill, @abs(a - b));
    }
    try std.testing.expect(max_diff_prefill < 5e-2);

    // 1b. Explicit prefillChunkAsync + waitInFlightPrefill parity
    try sess_a.reset();
    try sess_a.prefillChunkAsync(prompt[0..16]);
    try sess_a.prefillChunkAsync(prompt[16..32]);
    try sess_a.waitInFlightPrefill();
    const logits_chunk_async = try sess_a.prefill(prompt[32..48]);
    var max_diff_ca: f32 = 0.0;
    for (logits_chunk_async, logits_async) |a, b| {
        max_diff_ca = @max(max_diff_ca, @abs(a - b));
    }
    try std.testing.expect(max_diff_ca < 1e-4);

    // 2. M=5 ping-pong dv-split verify -> partial accept (acc=3) -> in-register replay into M=17 verify -> acc=4 -> in-register replay into M=1 decode!
    const v5 = [_]u32{ 11, 22, 33, 44, 55 };
    try sess_a.snapshotState();
    _ = try sess_a.verifyDraftTokens(&v5);
    try sess_a.restoreStateTo(3);

    // Advance reference sess_b by exact accepted 3 tokens step-by-step (M=1 dv-split!)
    for (v5[0..3]) |t| _ = try sess_b.decodeStep(t);

    // Next: M=17 dv-split verify with fused in-register replay of acc=3!
    var v17: [17]u32 = undefined;
    for (&v17, 0..) |*t, i| t.* = @intCast((i * 23 + 7) % cfg.vocab_size);
    try sess_a.snapshotState();
    const v17_logits = try allocator.dupe(f32, try sess_a.verifyDraftTokens(&v17));
    defer allocator.free(v17_logits);
    try sess_a.restoreStateTo(4);

    // Verify first 4 rows of v17 match sess_b step-by-step decode!
    for (0..4) |r| {
        const ref_l = try sess_b.decodeStep(v17[r]);
        const got_l = v17_logits[r * cfg.vocab_size .. (r + 1) * cfg.vocab_size];
        var md: f32 = 0.0;
        for (got_l, ref_l) |a, b| md = @max(md, @abs(a - b));
        try std.testing.expect(md < 8e-2);
    }

    // Follow-up M=1 decode on sess_a triggers in-register replay of acc=4 into M=1 dv-split!
    const next_tok: u32 = 99;
    const dec_a = try allocator.dupe(f32, try sess_a.decodeStep(next_tok));
    defer allocator.free(dec_a);
    const dec_b = try allocator.dupe(f32, try sess_b.decodeStep(next_tok));
    defer allocator.free(dec_b);
    var md_m1: f32 = 0.0;
    for (dec_a, dec_b) |a, b| md_m1 = @max(md_m1, @abs(a - b));
    try std.testing.expect(md_m1 < 8e-2);

    // 3. Bitonic decodeTopKWithSumExp (K=128) parity against full FP32 decodeStep!
    const topk_tok: u32 = 123;
    const temp: f32 = 0.8;
    const tk_res = try sess_a.decodeTopKWithSumExp(topk_tok, 128, temp, null);
    const full_ref = try sess_b.decodeStep(topk_tok);
    try std.testing.expectEqual(@as(usize, 128), tk_res.top_k);
    try std.testing.expectEqual(@as(u32, 0), tk_res.flags[0]);
    for (1..128) |i| {
        try std.testing.expect(tk_res.vals[i - 1] >= tk_res.vals[i]);
    }
    var ref_max: f32 = -std.math.inf(f32);
    for (full_ref) |v| ref_max = @max(ref_max, v);
    var ref_se: f64 = 0.0;
    for (full_ref) |v| ref_se += @exp(@as(f64, (v - ref_max) / temp));
    const se_rel = @abs(@as(f64, tk_res.sum_exp[0]) - ref_se) / @max(ref_se, 1.0);
    try std.testing.expect(se_rel < 0.15);

    // 4. Batched multi-slot dv-split M=1 + M=4 ping-pong + partial-accept in-register replay!
    try sess_a.resetBatchSlot(0);
    try sess_a.resetBatchSlot(1);
    const p0 = [_]u32{ 1, 2, 3, 4, 5, 6 };
    const p1 = [_]u32{ 9, 8, 7, 6, 5, 4 };
    const batch_slots = [_]usize{ 0, 1 };
    const batch_toks_p = [_][]const u32{ &p0, &p1 };
    const batch_cl = [_]bool{ true, true };
    _ = try sess_a.prefillBatchSlots(&batch_slots, &batch_toks_p, &batch_cl);

    // Single-stream reference for slot 0
    try sess_b.reset();
    _ = try sess_b.prefill(&p0);

    // Batched M=1 decode (all_batch_m1 dv-split!)
    const bm1_out = try sess_a.decodeBatchStep(&batch_slots, &[_]u32{ 41, 42 });
    const ref_m1_s0 = try sess_b.decodeStep(41);
    var md_bm1: f32 = 0.0;
    for (bm1_out[0..cfg.vocab_size], ref_m1_s0) |a, b| md_bm1 = @max(md_bm1, @abs(a - b));
    try std.testing.expect(md_bm1 < 8e-2);

    // Batched M=4 ping-pong verify (all_batch_pp dv-split!) -> partial accept slot 0 (acc=2), full accept slot 1 (acc=4)
    const bv0 = [_]u32{ 51, 52, 53, 54 };
    const bv1 = [_]u32{ 61, 62, 63, 64 };
    const bv_toks = [_][]const u32{ &bv0, &bv1 };
    _ = try sess_a.verifyBatchSlots(&batch_slots, &bv_toks);
    try sess_a.commitBatchSlotVerify(0, 2);
    try sess_a.commitBatchSlotVerify(1, 4);

    for (bv0[0..2]) |t| _ = try sess_b.decodeStep(t);

    // Follow-up Batched M=1 decode triggers in-register replay of acc=2 on slot 0!
    const bm1_after = try sess_a.decodeBatchStep(&batch_slots, &[_]u32{ 77, 88 });
    const ref_after = try sess_b.decodeStep(77);
    var md_after: f32 = 0.0;
    for (bm1_after[0..cfg.vocab_size], ref_after) |a, b| md_after = @max(md_after, @abs(a - b));
    try std.testing.expect(md_after < 8e-2);
}
