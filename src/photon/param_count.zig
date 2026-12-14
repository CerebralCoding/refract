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
    lightning_indexer: u64 = 0,
    num_levels: usize,
    levels: [MAX_LEVELS]LevelParamCounts,
    total: u64,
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
    return stackParamCountEx(d_model, d_ff, n_heads, n_kv_heads, head_dim, n_layers, false, false);
}

pub fn stackParamCountEx(
    d_model: usize,
    d_ff: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    n_layers: usize,
    has_qkv_bias: bool,
    has_qk_norm: bool,
) PhotonError!u64 {
    const d: u64 = @intCast(d_model);
    const ff: u64 = @intCast(d_ff);
    const q_dim = try mulChecked(@intCast(n_heads), @intCast(head_dim));
    const kv_dim = try mulChecked(@intCast(n_kv_heads), @intCast(head_dim));
    const hd: u64 = @intCast(head_dim);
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
    if (has_qkv_bias) {
        per_layer = try addChecked(per_layer, try addChecked(q_dim, try mulChecked(2, kv_dim)));
    }
    if (has_qk_norm) {
        per_layer = try addChecked(per_layer, try mulChecked(2, hd));
    }

    const all_layers = try mulChecked(n, per_layer);
    // Final stack RMSNorm [D]
    return addChecked(all_layers, d);
}

/// Exact parameter count of a single full-attention Transformer layer (with optional output gate, QKV bias, QK-RMSNorm).
pub fn fullAttnLayerParamCount(
    d_model: usize,
    d_ff: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    has_qkv_bias: bool,
    has_qk_norm: bool,
    has_attn_output_gate: bool,
) PhotonError!u64 {
    const d: u64 = @intCast(d_model);
    const ff: u64 = @intCast(d_ff);
    const q_dim = try mulChecked(@intCast(n_heads), @intCast(head_dim));
    const q_proj_out = if (has_attn_output_gate) try mulChecked(2, q_dim) else q_dim;
    const kv_dim = try mulChecked(@intCast(n_kv_heads), @intCast(head_dim));
    const hd: u64 = @intCast(head_dim);

    const w_q = try mulChecked(d, q_proj_out);
    const w_o = try mulChecked(d, q_dim);
    const w_kv = try mulChecked(2, try mulChecked(d, kv_dim));
    const w_ffn = try mulChecked(3, try mulChecked(d, ff));
    const norms = try mulChecked(2, d);

    var per_layer = try addChecked(w_q, w_o);
    per_layer = try addChecked(per_layer, w_kv);
    per_layer = try addChecked(per_layer, w_ffn);
    per_layer = try addChecked(per_layer, norms);
    if (has_qkv_bias) {
        per_layer = try addChecked(per_layer, try addChecked(q_proj_out, try mulChecked(2, kv_dim)));
    }
    if (has_qk_norm) {
        per_layer = try addChecked(per_layer, try mulChecked(2, hd));
    }
    return per_layer;
}

/// Exact parameter count of a single Gated DeltaNet (`linear_attention`) layer + SwiGLU FFN.
pub fn gdnLayerParamCount(
    d_model: usize,
    d_ff: usize,
    linear_num_key_heads: usize,
    linear_num_value_heads: usize,
    linear_key_head_dim: usize,
    linear_value_head_dim: usize,
    linear_conv_kernel_dim: usize,
) PhotonError!u64 {
    const d: u64 = @intCast(d_model);
    const ff: u64 = @intCast(d_ff);
    const key_dim = try mulChecked(@intCast(linear_num_key_heads), @intCast(linear_key_head_dim));
    const val_dim = try mulChecked(@intCast(linear_num_value_heads), @intCast(linear_value_head_dim));
    const conv_dim = try addChecked(try mulChecked(2, key_dim), val_dim);
    const hv: u64 = @intCast(linear_num_value_heads);
    const dv: u64 = @intCast(linear_value_head_dim);
    const ck: u64 = @intCast(linear_conv_kernel_dim);

    const norms = try mulChecked(2, d);
    const w_qkv = try mulChecked(conv_dim, d);
    const w_z = try mulChecked(val_dim, d);
    const w_ab = try mulChecked(2, try mulChecked(hv, d));
    const w_out = try mulChecked(d, val_dim);
    const w_conv = try mulChecked(conv_dim, ck);
    const gdn_vecs = try addChecked(try mulChecked(2, hv), dv);
    const w_ffn = try mulChecked(3, try mulChecked(d, ff));

    var sum = try addChecked(norms, w_qkv);
    sum = try addChecked(sum, w_z);
    sum = try addChecked(sum, w_ab);
    sum = try addChecked(sum, w_out);
    sum = try addChecked(sum, w_conv);
    sum = try addChecked(sum, gdn_vecs);
    return addChecked(sum, w_ffn);
}

/// Exact parameter count of a heterogeneous (full-attention + GDN) Transformer stack + final RMSNorm.
pub fn heterogeneousStackParamCount(
    cfg: *const PhotonConfig,
    n_layers: usize,
    gdn_mask: u64,
) PhotonError!u64 {
    const d: u64 = @intCast(cfg.d_model);
    var n_gdn: u64 = 0;
    if (cfg.has_gdn_layers) {
        for (0..n_layers) |i| {
            if (i < 64 and ((gdn_mask & (@as(u64, 1) << @intCast(i))) != 0)) {
                n_gdn += 1;
            }
        }
    }
    const n_full: u64 = @as(u64, @intCast(n_layers)) - n_gdn;

    var total: u64 = d; // final_norm
    if (n_full > 0) {
        const per_full = try fullAttnLayerParamCount(
            cfg.d_model,
            cfg.d_ff,
            cfg.n_heads,
            cfg.n_kv_heads,
            cfg.head_dim,
            cfg.has_qkv_bias,
            cfg.has_qk_norm,
            cfg.has_attn_output_gate,
        );
        total = try addChecked(total, try mulChecked(n_full, per_full));
    }
    if (n_gdn > 0) {
        const per_gdn = try gdnLayerParamCount(
            cfg.d_model,
            cfg.d_ff,
            cfg.linear_num_key_heads,
            cfg.linear_num_value_heads,
            cfg.linear_key_head_dim,
            cfg.linear_value_head_dim,
            cfg.linear_conv_kernel_dim,
        );
        total = try addChecked(total, try mulChecked(n_gdn, per_gdn));
    }
    return total;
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

    var levels: [MAX_LEVELS]LevelParamCounts = @splat(.{});
    var levels_sum: u64 = 0;

    for (0..cfg.num_levels) |lvl| {
        const ch = try chunkerParamCount(
            cfg.chunkerTypeAt(lvl),
            cfg.chunk_sizes[lvl],
            cfg.chunkerInputDim(lvl),
            cfg.d_model,
        );
        const enc_params = try heterogeneousStackParamCount(
            cfg,
            cfg.encLayersAt(lvl),
            cfg.enc_gdn_mask[lvl],
        );
        const cv = try converterParamCount(
            cfg.d_model,
            cfg.decoderDimAt(lvl),
            cfg.prefix_lens[lvl],
        );
        const dec_params = try heterogeneousStackParamCount(
            cfg,
            cfg.decLayersAt(lvl),
            cfg.dec_gdn_mask[lvl],
        );
        levels[lvl] = .{
            .chunker = ch,
            .encoder = enc_params,
            .converter = cv,
            .decoder = dec_params,
        };
        levels_sum = try addChecked(levels_sum, try levels[lvl].subtotal());
    }

    const lightning_indexer: u64 = blk: {
        const d_idx: u64 = @intCast(cfg.lightning_indexer_dim);
        const h_idx: u64 = @intCast(cfg.lightning_indexer_heads);
        const d_top: u64 = @intCast(cfg.d_model);
        const w_qk = try mulChecked(2, try mulChecked(d_idx, d_top));
        break :blk try addChecked(w_qk, h_idx);
    };

    var table_total = try addChecked(enc_embed, dec_embed);
    table_total = try addChecked(table_total, lm_head);
    table_total = try addChecked(table_total, levels_sum);
    table_total = try addChecked(table_total, lightning_indexer);
    const total = try addChecked(table_total, start_latent);

    return .{
        .enc_embed = enc_embed,
        .dec_embed = dec_embed,
        .lm_head = lm_head,
        .start_latent = start_latent,
        .lightning_indexer = lightning_indexer,
        .num_levels = cfg.num_levels,
        .levels = levels,
        .total = total,
        .table_total_without_start_latent = table_total,
    };
}
