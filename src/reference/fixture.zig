const std = @import("std");
const photon = @import("../photon/mod.zig");

const PhotonConfig = photon.PhotonConfig;
const PhotonWeights = photon.PhotonWeights;
const TransformerStackWeights = photon.TransformerStackWeights;
const Error = photon.Error;

/// Deterministic SplitMix64 PRNG for reproducible synthetic reference fixtures.
pub const DeterministicRng = struct {
    state: u64,

    pub fn init(seed: u64) DeterministicRng {
        return .{ .state = seed };
    }

    pub fn nextU64(self: *DeterministicRng) u64 {
        self.state +%= 0x9e3779b97f4a7c15;
        var z = self.state;
        z = (z ^ (z >> 30)) *% 0xbf58476d1ce4e5b9;
        z = (z ^ (z >> 27)) *% 0x94d049bb133111eb;
        return z ^ (z >> 31);
    }

    /// Uniform float in `(0, 1]`.
    pub fn nextUnitOpenZero(self: *DeterministicRng) f32 {
        const bits: u32 = @truncate(self.nextU64() >> 40); // 24 bits
        const u: f32 = (@as(f32, @floatFromInt(bits)) + 1.0) / 16777216.0;
        return u;
    }

    /// Uniform float in `[lo, hi]`.
    pub fn nextUniform(self: *DeterministicRng, lo: f32, hi: f32) f32 {
        const bits: u32 = @truncate(self.nextU64() >> 40);
        const u: f32 = @as(f32, @floatFromInt(bits)) / 16777215.0;
        return lo + (hi - lo) * u;
    }

    /// Standard Box-Muller Gaussian sample scaled by `std_dev`.
    pub fn nextNormal(self: *DeterministicRng, std_dev: f32) f32 {
        const u_a = self.nextUnitOpenZero();
        const u_b = self.nextUnitOpenZero();
        const r = @sqrt(-2.0 * @log(u_a));
        const theta = 2.0 * std.math.pi * u_b;
        return r * @cos(theta) * std_dev;
    }
};

fn fillNormal(slice: []f32, rng: *DeterministicRng, std_dev: f32) void {
    for (slice) |*v| {
        v.* = rng.nextNormal(std_dev);
    }
}

fn fillUniform(slice: []f32, rng: *DeterministicRng, lo: f32, hi: f32) void {
    for (slice) |*v| {
        v.* = rng.nextUniform(lo, hi);
    }
}

fn initStackRandom(stack: *TransformerStackWeights, cfg: *const PhotonConfig, rng: *DeterministicRng) Error!void {
    const scale_d: f32 = 0.5 / @sqrt(@as(f32, @floatFromInt(cfg.d_model)));
    const scale_q: f32 = 0.5 / @sqrt(@as(f32, @floatFromInt(cfg.n_heads * cfg.head_dim)));
    const scale_ff: f32 = 0.5 / @sqrt(@as(f32, @floatFromInt(cfg.d_ff)));

    for (stack.layers) |*layer| {
        fillUniform(try layer.attn_norm.asSliceMut(f32), rng, 0.85, 1.15);
        fillNormal(try layer.w_q.asSliceMut(f32), rng, scale_d);
        fillNormal(try layer.w_k.asSliceMut(f32), rng, scale_d);
        fillNormal(try layer.w_v.asSliceMut(f32), rng, scale_d);
        fillNormal(try layer.w_o.asSliceMut(f32), rng, scale_q);
        fillUniform(try layer.ffn_norm.asSliceMut(f32), rng, 0.85, 1.15);
        if (layer.moe) |*moe| {
            const scale_exp: f32 = 0.5 / @sqrt(@as(f32, @floatFromInt(cfg.moe_intermediate_size)));
            fillNormal(try moe.router.asSliceMut(f32), rng, scale_d);
            for (moe.experts) |*exp_w| {
                fillNormal(try exp_w.w_gate.asSliceMut(f32), rng, scale_d);
                fillNormal(try exp_w.w_up.asSliceMut(f32), rng, scale_d);
                fillNormal(try exp_w.w_down.asSliceMut(f32), rng, scale_exp);
            }
            for (moe.shared_experts) |*sh_w| {
                fillNormal(try sh_w.w_gate.asSliceMut(f32), rng, scale_d);
                fillNormal(try sh_w.w_up.asSliceMut(f32), rng, scale_d);
                fillNormal(try sh_w.w_down.asSliceMut(f32), rng, scale_exp);
            }
        } else {
            fillNormal(try layer.w_gate.asSliceMut(f32), rng, scale_d);
            fillNormal(try layer.w_up.asSliceMut(f32), rng, scale_d);
            fillNormal(try layer.w_down.asSliceMut(f32), rng, scale_ff);
        }
    }
    fillUniform(try stack.final_norm.asSliceMut(f32), rng, 0.85, 1.15);
}

/// Deterministic seeded synthetic FP32 weights for correctness and parity testing.
/// Explicitly tagged `is_synthetic_fixture = true` per Mandate §2.
pub fn initSyntheticWeights(
    allocator: std.mem.Allocator,
    cfg: PhotonConfig,
    seed: u64,
) Error!PhotonWeights {
    var w = try PhotonWeights.allocZeroed(allocator, cfg);
    errdefer w.deinit();
    w.is_synthetic_fixture = true;

    var rng = DeterministicRng.init(seed);

    fillNormal(try w.enc_embed.asSliceMut(f32), &rng, 0.25);
    fillNormal(try w.dec_embed.asSliceMut(f32), &rng, 0.25);
    fillNormal(try w.lm_head.asSliceMut(f32), &rng, 0.25);

    if (w.start_latent) |*sl| {
        // Non-zero initialization per PHOTON_SPEC §3.5 and FM-06.
        const sl_slice = try sl.asSliceMut(f32);
        fillNormal(sl_slice, &rng, 0.02);
        var norm_sq: f32 = 0.0;
        for (sl_slice) |v| norm_sq += v * v;
        if (norm_sq == 0.0) {
            sl_slice[0] = 0.02;
        }
    }

    for (w.levels, 0..) |*lvl_w, lvl| {
        const flat_in = cfg.chunk_sizes[lvl] * cfg.chunkerInputDim(lvl);
        const chunk_scale: f32 = 0.5 / @sqrt(@as(f32, @floatFromInt(flat_in)));
        switch (lvl_w.chunker) {
            .concat => {},
            .rmsnorm_linear => |*cw| {
                fillUniform(try cw.norm_weight.asSliceMut(f32), &rng, 0.85, 1.15);
                fillNormal(try cw.proj_weight.asSliceMut(f32), &rng, chunk_scale);
                fillNormal(try cw.proj_bias.asSliceMut(f32), &rng, 0.05);
            },
            .pos_linear => |*cw| {
                fillNormal(try cw.pos_emb.asSliceMut(f32), &rng, 0.05);
                fillNormal(try cw.proj_weight.asSliceMut(f32), &rng, chunk_scale);
                fillNormal(try cw.proj_bias.asSliceMut(f32), &rng, 0.05);
            },
            .linear => |*cw| {
                fillNormal(try cw.proj_weight.asSliceMut(f32), &rng, chunk_scale);
                fillNormal(try cw.proj_bias.asSliceMut(f32), &rng, 0.05);
            },
        }

        try initStackRandom(&lvl_w.encoder, &cfg, &rng);

        const conv_scale: f32 = 0.5 / @sqrt(@as(f32, @floatFromInt(cfg.d_model)));
        fillNormal(try lvl_w.converter.weight.asSliceMut(f32), &rng, conv_scale);
        fillNormal(try lvl_w.converter.bias.asSliceMut(f32), &rng, 0.05);

        try initStackRandom(&lvl_w.decoder, &cfg, &rng);
    }

    if (w.mtp_head_projs) |projs| {
        const mtp_scale: f32 = 0.5 / @sqrt(@as(f32, @floatFromInt(2 * cfg.d0Dec())));
        for (projs) |*p| {
            fillNormal(try p.asSliceMut(f32), &rng, mtp_scale);
        }
    }

    if (cfg.lightning_indexer_dim > 0) {
        const idx_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(cfg.d_model)));
        fillNormal(try w.indexer_w_q.?.asSliceMut(f32), &rng, idx_scale);
        fillNormal(try w.indexer_w_k.?.asSliceMut(f32), &rng, idx_scale);
        const h_val: f32 = 1.0 / @as(f32, @floatFromInt(cfg.lightning_indexer_heads));
        @memset(try w.indexer_w_head.?.asSliceMut(f32), h_val);
    }

    return w;
}

fn setIdentityFixedPointStack(stack: *TransformerStackWeights, norm_eps: f32) Error!void {
    for (stack.layers) |*layer| {
        @memset(try layer.w_o.asSliceMut(f32), 0.0);
        @memset(try layer.w_down.asSliceMut(f32), 0.0);
    }
    const fixed_gamma: f32 = @sqrt(1.0 + norm_eps);
    @memset(try stack.final_norm.asSliceMut(f32), fixed_gamma);
}

/// Exact-consistency algebraic fixed-point synthetic fixture (PHOTON_SPEC §8.4).
/// Constructs weights where `v_0 = ones(D)` is an exact fixed point of `enc[1..L-1]` and `dec[2..L]`
/// (`W_o = 0`, `W_down = 0`, `final_norm.weight = sqrt(1 + eps) * ones(D)`, `conv[l>=2].weight = 0`,
/// `conv[l>=2].bias = [v_0; ...]`), yielding `X_k^(l-1) == X_hat_k^(l-1) == v_0` to FP32 machine epsilon
/// while preserving rich seeded random weights on `conv[1]`, `dec_embed`, `dec[1]`, `lm_head`, and `enc[L]`.
pub fn initExactConsistencyFixture(
    allocator: std.mem.Allocator,
    cfg: PhotonConfig,
    seed: u64,
) Error!PhotonWeights {
    try cfg.validate();
    if (cfg.num_levels < 2) return error.ExactFixtureRequiresDepthAtLeast2;
    if (cfg.level1_chunker_type != .concat) return error.InvalidChunkerDimension;

    var w = try initSyntheticWeights(allocator, cfg, seed);
    errdefer w.deinit();

    // Every encoder token embedding is ones(D_0_enc) -> concat chunker[1] emits v_0 = ones(D).
    @memset(try w.enc_embed.asSliceMut(f32), 1.0);

    // For levels l = 1 .. L-1 (0-based lvl = 0 .. L-2): encoder preserves v_0.
    for (0..cfg.num_levels - 1) |lvl| {
        if (lvl >= 1) {
            // For L >= 3, intermediate chunkers also map constant v_0 chunks to v_0.
            switch (w.levels[lvl].chunker) {
                .concat => {},
                .rmsnorm_linear => |*cw| {
                    @memset(try cw.proj_weight.asSliceMut(f32), 0.0);
                    @memset(try cw.proj_bias.asSliceMut(f32), 1.0);
                },
                .pos_linear => |*cw| {
                    @memset(try cw.proj_weight.asSliceMut(f32), 0.0);
                    @memset(try cw.proj_bias.asSliceMut(f32), 1.0);
                },
                .linear => |*cw| {
                    @memset(try cw.proj_weight.asSliceMut(f32), 0.0);
                    @memset(try cw.proj_bias.asSliceMut(f32), 1.0);
                },
            }
        }
        try setIdentityFixedPointStack(&w.levels[lvl].encoder, cfg.norm_eps);
    }

    // For levels l = 2 .. L (0-based lvl = 1 .. L-1): converter emits [v_0; ...; v_0], decoder preserves v_0.
    for (1..cfg.num_levels) |lvl| {
        @memset(try w.levels[lvl].converter.weight.asSliceMut(f32), 0.0);
        @memset(try w.levels[lvl].converter.bias.asSliceMut(f32), 1.0);
        try setIdentityFixedPointStack(&w.levels[lvl].decoder, cfg.norm_eps);
    }

    w.is_synthetic_fixture = true;
    return w;
}

/// Generates a deterministic sequence of valid token IDs in `[0, vocab_size)`.
pub fn generateTokens(
    allocator: std.mem.Allocator,
    vocab_size: usize,
    seq_len: usize,
    seed: u64,
) Error![]u32 {
    if (vocab_size == 0) return error.InvalidVocabSize;
    const tokens = try allocator.alloc(u32, seq_len);
    var rng = DeterministicRng.init(seed);
    const v_u64: u64 = @intCast(vocab_size);
    for (tokens) |*t| {
        t.* = @intCast(rng.nextU64() % v_u64);
    }
    return tokens;
}
