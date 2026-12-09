const std = @import("std");
const config_mod = @import("config.zig");

const PhotonConfig = config_mod.PhotonConfig;
const PhotonError = config_mod.PhotonError;
const ChunkerType = config_mod.ChunkerType;
const MAX_LEVELS = config_mod.MAX_LEVELS;

pub const LevelParamCounts = struct {
    chunker: u64 = 0,
    encoder: u64 = 0,
    converter: u64 = 0,
    decoder: u64 = 0,

    pub fn subtotal(self: LevelParamCounts) PhotonError!u64 {
        var sum = try addChecked(self.chunker, self.encoder);
        sum = try addChecked(sum, self.converter);
        return addChecked(sum, self.decoder);
    }
};

pub const ParamBreakdown = struct {
    enc_embed: u64,
    dec_embed: u64,
    lm_head: u64,
    start_latent: u64,
    top_enc_loop: u64 = 0,
    mtp_heads: u64 = 0,
    lightning_indexer: u64 = 0,
    top_enc_moe_total: u64 = 0,
    top_enc_moe_active: u64 = 0,
    num_levels: usize,
    levels: [MAX_LEVELS]LevelParamCounts,
    total: u64,
    /// Active parameters evaluated per coarse step (excludes `(E - K_e)` inactive routed experts in `enc[L]`).
    active_per_coarse_step: u64 = 0,
    /// Active parameters evaluated per coarse step in `RecGen` (excluding releasable lower encoders).
    active_recgen_per_coarse_step: u64 = 0,
    /// Amortized active parameter reads per generated token in `RecGen` (`enc[L]` active params divided by `B = C_1 * ... * C_L`).
    amortized_active_per_token: f64 = 0.0,
    /// Parameter count excluding `start_latent` (matches P1 Tables 16-18 row totals).
    table_total_without_start_latent: u64,
};

fn mulChecked(a: u64, b: u64) PhotonError!u64 {
    return std.math.mul(u64, a, b) catch return error.ParamCountOverflow;
}

fn addChecked(a: u64, b: u64) PhotonError!u64 {
    return std.math.add(u64, a, b) catch return error.ParamCountOverflow;
}

/// Exact parameter count of an `N`-layer LLaMA pre-norm Transformer stack + final RMSNorm
/// (PHOTON_SPEC §3.1 & §8.1).
pub fn stackParamCount(
    d_model: usize,
    d_ff: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    n_layers: usize,
) PhotonError!u64 {
    const d: u64 = @intCast(d_model);
    const ff: u64 = @intCast(d_ff);
    const q_dim = try mulChecked(@intCast(n_heads), @intCast(head_dim));
    const kv_dim = try mulChecked(@intCast(n_kv_heads), @intCast(head_dim));
    const n: u64 = @intCast(n_layers);

    // Attention: W_q [q_dim, D] + W_o [D, q_dim] + W_k [kv_dim, D] + W_v [kv_dim, D]
    const w_qo = try mulChecked(2, try mulChecked(d, q_dim));
    const w_kv = try mulChecked(2, try mulChecked(d, kv_dim));
    // SwiGLU FFN: W_gate [d_ff, D] + W_up [d_ff, D] + W_down [D, d_ff]
    const w_ffn = try mulChecked(3, try mulChecked(d, ff));
    // Per-layer norms: attn_norm [D] + ffn_norm [D]
    const norms = try mulChecked(2, d);

    var per_layer = try addChecked(w_qo, w_kv);
    per_layer = try addChecked(per_layer, w_ffn);
    per_layer = try addChecked(per_layer, norms);

    const all_layers = try mulChecked(n, per_layer);
    // Final stack RMSNorm [D]
    return addChecked(all_layers, d);
}

/// Exact parameter count of an `N`-layer top-encoder stack with Asymmetric Coarse MoE FFN (ADR-0008).
pub fn moeStackParamCount(
    d_model: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    n_layers: usize,
    num_experts: usize,
    num_shared: usize,
    d_exp: usize,
) PhotonError!u64 {
    const d: u64 = @intCast(d_model);
    const q_dim = try mulChecked(@intCast(n_heads), @intCast(head_dim));
    const kv_dim = try mulChecked(@intCast(n_kv_heads), @intCast(head_dim));
    const n: u64 = @intCast(n_layers);
    const e_cnt: u64 = @intCast(num_experts);
    const s_cnt: u64 = @intCast(num_shared);
    const de: u64 = @intCast(d_exp);

    const w_qo = try mulChecked(2, try mulChecked(d, q_dim));
    const w_kv = try mulChecked(2, try mulChecked(d, kv_dim));
    const router = try mulChecked(e_cnt, d);
    const exp_total = try addChecked(e_cnt, s_cnt);
    const w_moe = try mulChecked(exp_total, try mulChecked(3, try mulChecked(d, de)));
    const norms = try mulChecked(2, d);

    var per_layer = try addChecked(w_qo, w_kv);
    per_layer = try addChecked(per_layer, router);
    per_layer = try addChecked(per_layer, w_moe);
    per_layer = try addChecked(per_layer, norms);

    const all_layers = try mulChecked(n, per_layer);
    return addChecked(all_layers, d);
}

/// Exact parameter count of a Context Chunker at level `l` (PHOTON_SPEC §3.3).
pub fn chunkerParamCount(
    chunker_type: ChunkerType,
    chunk_size: usize,
    d_in: usize,
    d_out: usize,
) PhotonError!u64 {
    const flat_in = try mulChecked(@intCast(chunk_size), @intCast(d_in));
    const out_d: u64 = @intCast(d_out);

    return switch (chunker_type) {
        .concat => 0,
        .rmsnorm_linear, .pos_linear => blk: {
            // norm/pos_emb [C_l * D_{l-1}] + proj.weight [D_l, C_l * D_{l-1}] + proj.bias [D_l]
            const proj_w = try mulChecked(out_d, flat_in);
            const with_norm = try addChecked(proj_w, flat_in);
            break :blk addChecked(with_norm, out_d);
        },
        .linear => blk: {
            // proj.weight [D_l, C_l * D_{l-1}] + proj.bias [D_l]
            const proj_w = try mulChecked(out_d, flat_in);
            break :blk addChecked(proj_w, out_d);
        },
    };
}

/// Exact parameter count of a Context Converter at level `l` (PHOTON_SPEC §3.4).
pub fn converterParamCount(d_in: usize, d_out: usize, prefix_len: usize) PhotonError!u64 {
    const r: u64 = @intCast(prefix_len);
    const in_d: u64 = @intCast(d_in);
    const out_d: u64 = @intCast(d_out);

    // weight: [R_l * D_out, D_in], bias: [R_l * D_out]
    const expanded = try mulChecked(r, out_d);
    const w = try mulChecked(expanded, in_d);
    return addChecked(w, expanded);
}

/// Computes the exact per-module and total parameter counts for any validated `PhotonConfig`
/// (PHOTON_SPEC §8.1-§8.3).
pub fn compute(cfg: *const PhotonConfig) PhotonError!ParamBreakdown {
    try cfg.validate();

    const vocab: u64 = @intCast(cfg.vocab_size);
    const enc_embed = try mulChecked(vocab, @intCast(cfg.d_0_enc));
    const dec_embed = try mulChecked(vocab, @intCast(cfg.d0Dec()));
    const lm_head = try mulChecked(vocab, @intCast(cfg.d0Dec()));
    const start_latent: u64 = switch (cfg.start_latent_mode) {
        .learned => @intCast(cfg.d_model),
        .zeros => 0,
    };

    const stack_params = try stackParamCount(
        cfg.d_model,
        cfg.d_ff,
        cfg.n_heads,
        cfg.n_kv_heads,
        cfg.head_dim,
        cfg.n_layers,
    );

    var levels: [MAX_LEVELS]LevelParamCounts = @splat(.{});
    var levels_sum: u64 = 0;
    var top_enc_moe_total: u64 = 0;
    var top_enc_moe_active: u64 = 0;
    var lower_encoder_params: u64 = if (cfg.num_levels > 1) enc_embed else 0;

    for (0..cfg.num_levels) |lvl| {
        const is_top_moe = (lvl + 1 == cfg.num_levels and cfg.moe_num_experts > 0);
        const ch = try chunkerParamCount(
            cfg.chunkerTypeAt(lvl),
            cfg.chunk_sizes[lvl],
            cfg.chunkerInputDim(lvl),
            cfg.d_model,
        );
        const enc_p = if (is_top_moe) blk: {
            const d_u64: u64 = @intCast(cfg.d_model);
            const de_u64: u64 = @intCast(cfg.moe_intermediate_size);
            const n_u64: u64 = @intCast(cfg.n_layers);
            const e_u64: u64 = @intCast(cfg.moe_num_experts);
            const k_u64: u64 = @intCast(cfg.moe_top_k);
            const s_u64: u64 = @intCast(cfg.moe_num_shared_experts);
            const router_all = try mulChecked(n_u64, try mulChecked(e_u64, d_u64));
            const per_exp = try mulChecked(3, try mulChecked(d_u64, de_u64));
            top_enc_moe_total = try addChecked(router_all, try mulChecked(n_u64, try mulChecked(try addChecked(e_u64, s_u64), per_exp)));
            top_enc_moe_active = try addChecked(router_all, try mulChecked(n_u64, try mulChecked(try addChecked(k_u64, s_u64), per_exp)));
            break :blk try moeStackParamCount(
                cfg.d_model,
                cfg.n_heads,
                cfg.n_kv_heads,
                cfg.head_dim,
                cfg.n_layers,
                cfg.moe_num_experts,
                cfg.moe_num_shared_experts,
                cfg.moe_intermediate_size,
            );
        } else stack_params;
        const cv = try converterParamCount(
            cfg.d_model,
            cfg.decoderDimAt(lvl),
            cfg.prefix_lens[lvl],
        );
        levels[lvl] = .{
            .chunker = ch,
            .encoder = enc_p,
            .converter = cv,
            .decoder = stack_params,
        };
        if (lvl + 1 < cfg.num_levels) {
            lower_encoder_params = try addChecked(lower_encoder_params, try addChecked(ch, enc_p));
        }
        levels_sum = try addChecked(levels_sum, try levels[lvl].subtotal());
    }

    const top_enc_loop: u64 = if (cfg.top_encoder_loops > 1) 2 else 0;
    const mtp_heads: u64 = if (cfg.mtp_num_heads > 0) blk: {
        const d_dec: u64 = @intCast(cfg.d0Dec());
        const proj_in = try mulChecked(2, d_dec);
        const per_head = try mulChecked(d_dec, proj_in);
        break :blk try mulChecked(@intCast(cfg.mtp_num_heads), per_head);
    } else 0;
    const lightning_indexer: u64 = if (cfg.lightning_indexer_dim > 0) blk: {
        const d_idx: u64 = @intCast(cfg.lightning_indexer_dim);
        const h_idx: u64 = @intCast(cfg.lightning_indexer_heads);
        const d_top: u64 = @intCast(cfg.d_model);
        const w_qk = try mulChecked(2, try mulChecked(d_idx, d_top));
        break :blk try addChecked(w_qk, h_idx);
    } else 0;

    var table_total = try addChecked(enc_embed, dec_embed);
    table_total = try addChecked(table_total, lm_head);
    table_total = try addChecked(table_total, levels_sum);
    table_total = try addChecked(table_total, top_enc_loop);
    table_total = try addChecked(table_total, mtp_heads);
    table_total = try addChecked(table_total, lightning_indexer);
    const total = try addChecked(table_total, start_latent);
    const inactive_moe = top_enc_moe_total - top_enc_moe_active;
    const active_per_coarse_step = total - inactive_moe;
    const active_recgen_per_coarse_step = active_per_coarse_step - lower_encoder_params;

    // Amortized active parameters per generated token in RecGen:
    // per-token dec_embed + lm_head + mtp + sum_l (dec[l] / C_{<=l-1} + conv[l] / C_{<=l}) + (top_chunker + active_enc[L] + indexer) / B
    var amortized: f64 = @floatFromInt(dec_embed + lm_head + mtp_heads);
    for (0..cfg.num_levels) |lvl| {
        const dec_stride: f64 = @floatFromInt(try cfg.cumStride(lvl));
        const conv_stride: f64 = @floatFromInt(try cfg.cumStride(lvl + 1));
        amortized += @as(f64, @floatFromInt(levels[lvl].decoder)) / dec_stride;
        amortized += @as(f64, @floatFromInt(levels[lvl].converter)) / conv_stride;
    }
    const top_lvl = cfg.num_levels - 1;
    const meta_stride: f64 = @floatFromInt(try cfg.metaContextSize());
    const top_enc_active = levels[top_lvl].encoder - inactive_moe;
    const coarse_active = levels[top_lvl].chunker + top_enc_active + lightning_indexer + top_enc_loop;
    amortized += @as(f64, @floatFromInt(coarse_active)) / meta_stride;

    return .{
        .enc_embed = enc_embed,
        .dec_embed = dec_embed,
        .lm_head = lm_head,
        .start_latent = start_latent,
        .top_enc_loop = top_enc_loop,
        .mtp_heads = mtp_heads,
        .lightning_indexer = lightning_indexer,
        .top_enc_moe_total = top_enc_moe_total,
        .top_enc_moe_active = top_enc_moe_active,
        .num_levels = cfg.num_levels,
        .levels = levels,
        .total = total,
        .active_per_coarse_step = active_per_coarse_step,
        .active_recgen_per_coarse_step = active_recgen_per_coarse_step,
        .amortized_active_per_token = amortized,
        .table_total_without_start_latent = table_total,
    };
}
