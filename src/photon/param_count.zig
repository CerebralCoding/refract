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
        const enc_params = try stackParamCountEx(
            cfg.d_model,
            cfg.d_ff,
            cfg.n_heads,
            cfg.n_kv_heads,
            cfg.head_dim,
            cfg.encLayersAt(lvl),
            cfg.has_qkv_bias,
            cfg.has_qk_norm,
        );
        const cv = try converterParamCount(
            cfg.d_model,
            cfg.decoderDimAt(lvl),
            cfg.prefix_lens[lvl],
        );
        const dec_params = try stackParamCountEx(
            cfg.d_model,
            cfg.d_ff,
            cfg.n_heads,
            cfg.n_kv_heads,
            cfg.head_dim,
            cfg.decLayersAt(lvl),
            cfg.has_qkv_bias,
            cfg.has_qk_norm,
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
