const std = @import("std");
const core = @import("../core/mod.zig");
const model = @import("../model/mod.zig");
const photon = @import("../photon/mod.zig");
const generation = @import("../generation/mod.zig");
const reference = @import("../reference/mod.zig");
const teacher = @import("teacher.zig");

const HostTensor = core.HostTensor;
const PhotonConfig = photon.PhotonConfig;
const PhotonWeights = photon.PhotonWeights;
const TransformerLayerWeights = photon.TransformerLayerWeights;
const DeterministicRng = reference.DeterministicRng;
const TeacherConfig = teacher.TeacherConfig;
const TeacherWeights = teacher.TeacherWeights;

pub const InitError = error{
    InsufficientTeacherLayers,
    IncompatibleDimensions,
    InvalidChunkFactor,
    UnsupportedHierarchyDepth,
};

pub const Error = InitError ||
    teacher.Error ||
    generation.WeightsIoError ||
    model.ValidateError;

/// Exact `SmolPHOTON-L2-U7` parameter count verified in `research/CONVERSION_DESIGN.md` §1.3.
pub const SMOLPHOTON_L2_U7_EXACT_PARAMS: u64 = 165_485_952;
/// Exact `SmolPHOTON-L2-U7` Arm B frozen-backbone adapter trainable parameter count (`CONVERSION_DESIGN.md` §2.2).
pub const SMOLPHOTON_L2_U7_ADAPTER_PARAMS: u64 = 9_740_160;
/// Exact `SmolPHOTON-L2-U7` lower-encoder parameter count released in RecGen (`enc_embed` + `enc[1]`).
pub const SMOLPHOTON_L2_U7_LOWER_ENCODER_PARAMS: u64 = 31_859_136;

/// Exact zero-drop `SmolPHOTON-360M-L2-U8` parameter count (32 layers = 4 stacks x 8 layers, 0 dropped).
pub const SMOLPHOTON_360M_L2_U8_EXACT_PARAMS: u64 = 428_188_800;
/// Exact `SmolPHOTON-360M-L2-U8` Arm B frozen-backbone adapter trainable parameter count.
pub const SMOLPHOTON_360M_L2_U8_ADAPTER_PARAMS: u64 = 19_182_720;
/// Exact `SmolPHOTON-360M-L2-U8` lower-encoder parameter count released in RecGen (`enc_embed` + `enc[1]`).
pub const SMOLPHOTON_360M_L2_U8_LOWER_ENCODER_PARAMS: u64 = 90_456_000;

/// Canonical `SmolPHOTON-L2-U7` configuration (`L=2, C=[4,4], R=[2,2], D_0_enc=144, D=576, d_ff=1536, 9/3 GQA, n_layers=7`).
pub fn smolPhotonL2U7Config() PhotonConfig {
    return PhotonConfig.initLevels(&.{ 4, 4 }, &.{ 2, 2 }, .{
        .vocab_size = 49152,
        .d_0_enc = 144,
        .d_model = 576,
        .d_ff = 1536,
        .n_heads = 9,
        .n_kv_heads = 3,
        .head_dim = 64,
        .n_layers = 7,
        .rope_theta = 100000.0,
        .norm_eps = 1e-5,
        .level1_chunker_type = .concat,
        .chunker_type = .rmsnorm_linear,
        .start_latent_mode = .learned,
    }) catch unreachable;
}

/// Canonical zero-drop `SmolPHOTON-360M-L2-U8` configuration (`L=2, C=[4,4], R=[2,2], D_0_enc=240, D=960, d_ff=2560, 15/5 GQA, n_layers=8`).
pub fn smolPhoton360ML2U8Config() PhotonConfig {
    return PhotonConfig.initLevels(&.{ 4, 4 }, &.{ 2, 2 }, .{
        .vocab_size = 49152,
        .d_0_enc = 240,
        .d_model = 960,
        .d_ff = 2560,
        .n_heads = 15,
        .n_kv_heads = 5,
        .head_dim = 64,
        .n_layers = 8,
        .rope_theta = 100000.0,
        .norm_eps = 1e-5,
        .level1_chunker_type = .concat,
        .chunker_type = .rmsnorm_linear,
        .start_latent_mode = .learned,
    }) catch unreachable;
}

pub const ConversionPreset = enum {
    auto,
    smol135m,
    smol360m,

    pub fn parse(text: []const u8) ?ConversionPreset {
        if (std.mem.eql(u8, text, "auto")) return .auto;
        if (std.mem.eql(u8, text, "smol135m")) return .smol135m;
        if (std.mem.eql(u8, text, "smol360m")) return .smol360m;
        return null;
    }

    pub fn name(self: ConversionPreset) []const u8 {
        return switch (self) {
            .auto => "auto",
            .smol135m => "smol135m",
            .smol360m => "smol360m",
        };
    }
};

pub const TargetSpec = struct {
    resolved_preset: ConversionPreset,
    target_cfg: PhotonConfig,
    mapping: LayerMapping,
    dropped_layers: usize,
    top_enc_teacher_layer: usize,
    teacher_label: []const u8,
    target_label: []const u8,
    file_prefix: []const u8,
};

/// Resolves an `L=2` (`C=[4,4], R=[2,2]`) PHOTON conversion target from any `LlamaForCausalLM`
/// `TeacherConfig` and optional explicit `--preset <auto|smol135m|smol360m>`.
pub fn resolveTargetSpec(
    teacher_cfg: TeacherConfig,
    preset: ConversionPreset,
) (InitError || photon.PhotonError)!TargetSpec {
    switch (preset) {
        .smol135m => {
            if (!teacher_cfg.isSmolLm2_135M()) return error.IncompatibleDimensions;
            const target_cfg = smolPhotonL2U7Config();
            const mapping = try computeLayerMapping(teacher_cfg.n_layers, target_cfg.n_layers);
            return .{
                .resolved_preset = .smol135m,
                .target_cfg = target_cfg,
                .mapping = mapping,
                .dropped_layers = mapping.droppedLayers(teacher_cfg.n_layers),
                .top_enc_teacher_layer = mapping.topEncoderTeacherLayer(),
                .teacher_label = "SmolLM2-135M",
                .target_label = "SmolPHOTON-L2-U7",
                .file_prefix = "smolphoton-l2-u7",
            };
        },
        .smol360m => {
            if (!teacher_cfg.isSmolLm2_360M()) return error.IncompatibleDimensions;
            const target_cfg = smolPhoton360ML2U8Config();
            const mapping = try computeLayerMapping(teacher_cfg.n_layers, target_cfg.n_layers);
            return .{
                .resolved_preset = .smol360m,
                .target_cfg = target_cfg,
                .mapping = mapping,
                .dropped_layers = mapping.droppedLayers(teacher_cfg.n_layers),
                .top_enc_teacher_layer = mapping.topEncoderTeacherLayer(),
                .teacher_label = "SmolLM2-360M",
                .target_label = "SmolPHOTON-360M-L2-U8",
                .file_prefix = "smolphoton-360m-l2-u8",
            };
        },
        .auto => {
            if (teacher_cfg.isSmolLm2_135M()) {
                return resolveTargetSpec(teacher_cfg, .smol135m);
            }
            if (teacher_cfg.isSmolLm2_360M()) {
                return resolveTargetSpec(teacher_cfg, .smol360m);
            }
            const n_per_stack = teacher_cfg.n_layers / 4;
            const target_cfg = try buildL2TargetConfig(teacher_cfg, n_per_stack, 4, 4, 2, 2);
            const mapping = try computeLayerMapping(teacher_cfg.n_layers, n_per_stack);
            return .{
                .resolved_preset = .auto,
                .target_cfg = target_cfg,
                .mapping = mapping,
                .dropped_layers = mapping.droppedLayers(teacher_cfg.n_layers),
                .top_enc_teacher_layer = mapping.topEncoderTeacherLayer(),
                .teacher_label = "LlamaForCausalLM",
                .target_label = "PHOTON-L2",
                .file_prefix = "photon-l2",
            };
        },
    }
}

/// Constructs a validated `L=2` PHOTON target config derived from any dense `TeacherConfig`.
pub fn buildL2TargetConfig(
    teacher_cfg: TeacherConfig,
    n_layers_per_stack: usize,
    c1: usize,
    c2: usize,
    r1: usize,
    r2: usize,
) (InitError || photon.PhotonError)!PhotonConfig {
    if (c1 == 0 or c2 == 0 or r1 == 0 or r2 == 0) return error.InvalidChunkFactor;
    if (teacher_cfg.d_model % c1 != 0) return error.InvalidChunkFactor;
    if (teacher_cfg.n_layers < 4 * n_layers_per_stack or n_layers_per_stack == 0) {
        return error.InsufficientTeacherLayers;
    }

    return PhotonConfig.initLevels(&.{ c1, c2 }, &.{ r1, r2 }, .{
        .vocab_size = teacher_cfg.vocab_size,
        .d_0_enc = teacher_cfg.d_model / c1,
        .d_model = teacher_cfg.d_model,
        .d_ff = teacher_cfg.d_ff,
        .n_heads = teacher_cfg.n_heads,
        .n_kv_heads = teacher_cfg.n_kv_heads,
        .head_dim = teacher_cfg.head_dim,
        .n_layers = n_layers_per_stack,
        .rope_theta = teacher_cfg.rope_theta,
        .norm_eps = teacher_cfg.norm_eps,
        .level1_chunker_type = .concat,
        .chunker_type = .rmsnorm_linear,
        .start_latent_mode = .learned,
    });
}

pub const InitOptions = struct {
    seed: u64 = 42,
    /// When true, initializes `enc_embed` (`[V, D_0_enc]`) via truncated SVD/PCA of centered
    /// teacher `embed_tokens` rescaled to match `RMS(embed_tokens)`. When false, uses random normal init.
    use_svd_enc_embed: bool = true,
    /// Subspace iteration steps for symmetric covariance top-`D_0_enc` eigenvectors.
    svd_power_iters: usize = 14,
    /// Optional empirical mean hidden state of the top encoder teacher layer (`[D]`) for `start_latent`.
    start_latent_mean: ?[]const f32 = null,
    /// Thread count for parallel covariance & projection during SVD init.
    num_threads: usize = 8,
};

pub const LayerMapping = struct {
    enc1_start: usize,
    enc2_start: usize,
    dec2_start: usize,
    dec1_start: usize,
    layers_per_stack: usize,

    pub fn droppedLayers(self: LayerMapping, teacher_layers: usize) usize {
        return teacher_layers - 4 * self.layers_per_stack;
    }

    pub fn topEncoderTeacherLayer(self: LayerMapping) usize {
        return self.enc2_start + self.layers_per_stack - 1;
    }
};

/// Canonical symmetric teacher-layer partition for `L=2` uniform-stack PHOTON (`CONVERSION_DESIGN.md` §1.2):
/// - For `N=30, n=7`: `enc[1]=0..6`, `enc[2]=7..13`, drops middle `14..15`, `dec[2]=16..22`, `dec[1]=23..29`.
/// - For `N=32, n=8`: `enc[1]=0..7`, `enc[2]=8..15`, zero dropped layers, `dec[2]=16..23`, `dec[1]=24..31`.
pub fn computeLayerMapping(teacher_layers: usize, layers_per_stack: usize) InitError!LayerMapping {
    if (layers_per_stack == 0 or teacher_layers < 4 * layers_per_stack) {
        return error.InsufficientTeacherLayers;
    }
    return .{
        .enc1_start = 0,
        .enc2_start = layers_per_stack,
        .dec2_start = teacher_layers - 2 * layers_per_stack,
        .dec1_start = teacher_layers - layers_per_stack,
        .layers_per_stack = layers_per_stack,
    };
}

fn copyHostTensor(src: *const HostTensor, dst: *HostTensor) Error!void {
    const s = try src.asSliceConst(f32);
    const d = try dst.asSliceMut(f32);
    if (s.len != d.len) return error.IncompatibleDimensions;
    @memcpy(d, s);
}

fn copyTransformerLayer(src: *const TransformerLayerWeights, dst: *TransformerLayerWeights) Error!void {
    try copyHostTensor(&src.attn_norm, &dst.attn_norm);
    try copyHostTensor(&src.w_q, &dst.w_q);
    try copyHostTensor(&src.w_k, &dst.w_k);
    try copyHostTensor(&src.w_v, &dst.w_v);
    try copyHostTensor(&src.w_o, &dst.w_o);
    try copyHostTensor(&src.ffn_norm, &dst.ffn_norm);
    try copyHostTensor(&src.w_gate, &dst.w_gate);
    try copyHostTensor(&src.w_up, &dst.w_up);
    try copyHostTensor(&src.w_down, &dst.w_down);
}

/// Computes symmetric covariance `cov = (1/V) * E_centered^T @ E_centered` (`[D, D]`) in parallel across vocabulary rows.
fn computeCenteredCovariance(
    allocator: std.mem.Allocator,
    emb: []const f32,
    mean: []const f32,
    vocab_size: usize,
    d: usize,
    cov_out: []f32,
    num_threads: usize,
) std.mem.Allocator.Error!void {
    const n_threads = @max(1, @min(num_threads, @min(16, (vocab_size + 255) / 256)));
    const partials = try allocator.alloc([]f32, n_threads);
    var p_init: usize = 0;
    defer {
        for (partials[0..p_init]) |p| allocator.free(p);
        allocator.free(partials);
    }
    for (0..n_threads) |t| {
        partials[t] = try allocator.alloc(f32, d * d);
        @memset(partials[t], 0.0);
        p_init += 1;
    }

    const Worker = struct {
        emb: []const f32,
        mean: []const f32,
        d: usize,
        v_start: usize,
        v_end: usize,
        partial: []f32,

        fn run(ctx: @This()) void {
            const VEC = 8;
            const Vec = @Vector(VEC, f32);
            const dim = ctx.d;
            const vec_end = dim - (dim % VEC);

            var row_buf: [2048]f32 = undefined;
            const use_stack = dim <= row_buf.len;

            for (ctx.v_start..ctx.v_end) |v| {
                const src = ctx.emb[v * dim ..][0..dim];
                if (use_stack) {
                    const centered = row_buf[0..dim];
                    for (0..dim) |j| centered[j] = src[j] - ctx.mean[j];

                    for (0..dim) |i| {
                        const ci = centered[i];
                        const vci: Vec = @splat(ci);
                        const dst_row = ctx.partial[i * dim ..][0..dim];
                        var j: usize = i;
                        // Align to SIMD loop over upper triangle `[i .. dim)`
                        while (j < dim and (j % VEC != 0)) : (j += 1) {
                            dst_row[j] += ci * centered[j];
                        }
                        while (j < vec_end) : (j += VEC) {
                            const vc: Vec = centered[j..][0..VEC].*;
                            dst_row[j..][0..VEC].* = @mulAdd(Vec, vci, vc, dst_row[j..][0..VEC].*);
                        }
                        while (j < dim) : (j += 1) {
                            dst_row[j] += ci * centered[j];
                        }
                    }
                } else {
                    for (0..dim) |i| {
                        const ci = src[i] - ctx.mean[i];
                        const dst_row = ctx.partial[i * dim ..][0..dim];
                        for (i..dim) |j| {
                            dst_row[j] += ci * (src[j] - ctx.mean[j]);
                        }
                    }
                }
            }
        }
    };

    var handles: [16]?std.Thread = @splat(null);
    const chunk = (vocab_size + n_threads - 1) / n_threads;

    for (1..n_threads) |t| {
        const start = t * chunk;
        if (start >= vocab_size) break;
        const end = @min(start + chunk, vocab_size);
        handles[t] = std.Thread.spawn(.{}, Worker.run, .{Worker{
            .emb = emb,
            .mean = mean,
            .d = d,
            .v_start = start,
            .v_end = end,
            .partial = partials[t],
        }}) catch null;
        if (handles[t] == null) {
            Worker.run(.{
                .emb = emb,
                .mean = mean,
                .d = d,
                .v_start = start,
                .v_end = end,
                .partial = partials[t],
            });
        }
    }

    Worker.run(.{
        .emb = emb,
        .mean = mean,
        .d = d,
        .v_start = 0,
        .v_end = @min(chunk, vocab_size),
        .partial = partials[0],
    });

    for (1..n_threads) |t| {
        if (handles[t]) |h| h.join();
    }

    // Reduce upper triangle and mirror symmetrically.
    @memset(cov_out, 0.0);
    const inv_v: f32 = 1.0 / @as(f32, @floatFromInt(@max(vocab_size, 1)));
    for (0..d) |i| {
        for (i..d) |j| {
            var acc: f64 = 0.0;
            for (0..n_threads) |t| {
                acc += @as(f64, @floatCast(partials[t][i * d + j]));
            }
            const val: f32 = @floatCast(acc * @as(f64, @floatCast(inv_v)));
            cov_out[i * d + j] = val;
            cov_out[j * d + i] = val;
        }
    }
}

/// Orthonormalizes rows of `basis` (`[k, d]`) in-place via Modified Gram-Schmidt (re-orthogonalized twice for precision).
fn orthonormalizeRows(basis: []f32, k: usize, d: usize, rng: *DeterministicRng) void {
    for (0..k) |r| {
        const row = basis[r * d ..][0..d];
        for (0..2) |_| {
            for (0..r) |prev| {
                const p_row = basis[prev * d ..][0..d];
                var dot: f64 = 0.0;
                for (0..d) |j| dot += @as(f64, @floatCast(row[j])) * @as(f64, @floatCast(p_row[j]));
                const dot_f: f32 = @floatCast(dot);
                for (0..d) |j| row[j] -= dot_f * p_row[j];
            }
        }
        var norm_sq: f64 = 0.0;
        for (row) |v| norm_sq += @as(f64, @floatCast(v)) * @as(f64, @floatCast(v));
        if (norm_sq < 1e-18) {
            // Deterministic refill if rank-deficient.
            for (row) |*v| v.* = rng.nextNormal(1.0);
            for (0..r) |prev| {
                const p_row = basis[prev * d ..][0..d];
                var dot: f64 = 0.0;
                for (0..d) |j| dot += @as(f64, @floatCast(row[j])) * @as(f64, @floatCast(p_row[j]));
                const dot_f: f32 = @floatCast(dot);
                for (0..d) |j| row[j] -= dot_f * p_row[j];
            }
            norm_sq = 0.0;
            for (row) |v| norm_sq += @as(f64, @floatCast(v)) * @as(f64, @floatCast(v));
        }
        const inv_norm: f32 = if (norm_sq > 0.0) @floatCast(1.0 / @sqrt(norm_sq)) else 0.0;
        for (row) |*v| v.* *= inv_norm;
    }
}

/// Initializes `enc_embed` (`[V, D_0_enc]`) from teacher `embed_tokens` (`[V, D]`) using exact
/// truncated SVD / PCA (`U_{:, :k} Sigma_{:k} = E_centered @ V_top^T`) rescaled so that
/// `RMS(enc_embed) == RMS(E_teacher)` (CONVERSION_DESIGN.md §2.1 #2).
fn initEncEmbedSvd(
    allocator: std.mem.Allocator,
    teacher_emb: []const f32,
    vocab_size: usize,
    d: usize,
    d_0_enc: usize,
    enc_embed_out: []f32,
    power_iters: usize,
    rng: *DeterministicRng,
    num_threads: usize,
) std.mem.Allocator.Error!void {
    // 1. Compute per-channel mean and target RMS of teacher embeddings.
    const mean = try allocator.alloc(f32, d);
    defer allocator.free(mean);
    @memset(mean, 0.0);

    var teacher_sq_sum: f64 = 0.0;
    const mean_acc = try allocator.alloc(f64, d);
    defer allocator.free(mean_acc);
    @memset(mean_acc, 0.0);

    for (0..vocab_size) |v| {
        const row = teacher_emb[v * d ..][0..d];
        for (0..d) |j| {
            const val: f64 = @floatCast(row[j]);
            mean_acc[j] += val;
            teacher_sq_sum += val * val;
        }
    }
    const inv_v: f64 = 1.0 / @as(f64, @floatFromInt(@max(vocab_size, 1)));
    for (0..d) |j| mean[j] = @floatCast(mean_acc[j] * inv_v);
    const teacher_rms: f64 = @sqrt(teacher_sq_sum / @as(f64, @floatFromInt(@max(vocab_size * d, 1))));

    // 2. Compute D x D symmetric covariance matrix `C = (1/V) E_centered^T E_centered`.
    const cov = try allocator.alloc(f32, d * d);
    defer allocator.free(cov);
    try computeCenteredCovariance(allocator, teacher_emb, mean, vocab_size, d, cov, num_threads);

    // 3. Block orthogonal subspace iteration for top-`d_0_enc` eigenvectors `basis: [d_0_enc, d]`.
    const basis = try allocator.alloc(f32, d_0_enc * d);
    defer allocator.free(basis);
    const next_basis = try allocator.alloc(f32, d_0_enc * d);
    defer allocator.free(next_basis);

    for (basis) |*v| v.* = rng.nextNormal(1.0);
    orthonormalizeRows(basis, d_0_enc, d, rng);

    const iters = @max(power_iters, 4);
    for (0..iters) |_| {
        // next_basis = basis @ cov^T = basis @ cov (since cov is symmetric)
        teacher.linearForwardParallel(basis, cov, null, d_0_enc, d, d, next_basis, num_threads);
        @memcpy(basis, next_basis);
        orthonormalizeRows(basis, d_0_enc, d, rng);
    }

    // 4. Project centered embeddings: `enc_embed = (E - mean) @ basis^T` (`[V, d_0_enc]`).
    // Use `E @ basis^T - (mean @ basis^T)` to avoid allocating a full `[V, D]` centered copy!
    const mean_proj = try allocator.alloc(f32, d_0_enc);
    defer allocator.free(mean_proj);
    teacher.linearForwardSimd(mean, basis, null, 1, d, d_0_enc, mean_proj);

    teacher.linearForwardParallel(teacher_emb, basis, null, vocab_size, d, d_0_enc, enc_embed_out, num_threads);

    var enc_sq_sum: f64 = 0.0;
    for (0..vocab_size) |v| {
        const row = enc_embed_out[v * d_0_enc ..][0..d_0_enc];
        for (0..d_0_enc) |k| {
            const val = row[k] - mean_proj[k];
            row[k] = val;
            enc_sq_sum += @as(f64, @floatCast(val)) * @as(f64, @floatCast(val));
        }
    }

    const enc_rms: f64 = @sqrt(enc_sq_sum / @as(f64, @floatFromInt(@max(vocab_size * d_0_enc, 1))));
    if (enc_rms > 1e-12 and teacher_rms > 0.0) {
        const scale: f32 = @floatCast(teacher_rms / enc_rms);
        for (enc_embed_out) |*v| v.* *= scale;
    }
}

/// Initializes a complete `L=2` PHOTON model from a dense `LlamaForCausalLM` teacher
/// following `research/CONVERSION_DESIGN.md` §1.2 & §2.1:
/// - Copies teacher layers into `enc[1]`, `enc[2]`, `dec[2]`, `dec[1]`.
/// - Clones `dec[1].final_norm` from teacher `model.norm`, sets intermediate stack `final_norm = 1.0`.
/// - Clones `dec_embed` and untied `lm_head` from teacher `embed_tokens`.
/// - Initializes `enc_embed` via truncated SVD (or random normal ablation), mean-pool `chunker[2]`,
///   near-identity split `conv[1..2]`, and non-zero `start_latent`.
/// - Sets `is_synthetic_fixture = false` (real converted weights).
pub fn initPhotonFromTeacher(
    allocator: std.mem.Allocator,
    t_weights: *const TeacherWeights,
    target_cfg: PhotonConfig,
    opts: InitOptions,
) Error!PhotonWeights {
    try target_cfg.validate();
    if (target_cfg.num_levels != 2) return error.UnsupportedHierarchyDepth;

    const t_cfg = &t_weights.config;
    if (target_cfg.vocab_size != t_cfg.vocab_size or
        target_cfg.d_model != t_cfg.d_model or
        target_cfg.d_ff != t_cfg.d_ff or
        target_cfg.n_heads != t_cfg.n_heads or
        target_cfg.n_kv_heads != t_cfg.n_kv_heads or
        target_cfg.head_dim != t_cfg.head_dim)
    {
        return error.IncompatibleDimensions;
    }

    const mapping = try computeLayerMapping(t_cfg.n_layers, target_cfg.n_layers);

    var w = try PhotonWeights.allocZeroed(allocator, target_cfg);
    errdefer w.deinit();
    w.is_synthetic_fixture = false;

    var rng = DeterministicRng.init(opts.seed);
    const d = target_cfg.d_model;

    // 1. Embeddings & LM Head
    try copyHostTensor(&t_weights.embed_tokens, &w.dec_embed);
    try copyHostTensor(t_weights.lmHeadTensor(), &w.lm_head);

    const t_emb_slice = try t_weights.embed_tokens.asSliceConst(f32);
    const enc_emb_slice = try w.enc_embed.asSliceMut(f32);
    if (opts.use_svd_enc_embed) {
        try initEncEmbedSvd(
            allocator,
            t_emb_slice,
            target_cfg.vocab_size,
            d,
            target_cfg.d_0_enc,
            enc_emb_slice,
            opts.svd_power_iters,
            &rng,
            opts.num_threads,
        );
    } else {
        var sq_sum: f64 = 0.0;
        for (t_emb_slice) |v| sq_sum += @as(f64, @floatCast(v)) * @as(f64, @floatCast(v));
        const std_dev: f32 = @floatCast(@sqrt(sq_sum / @as(f64, @floatFromInt(@max(t_emb_slice.len, 1)))));
        for (enc_emb_slice) |*v| v.* = rng.nextNormal(if (std_dev > 0.0) std_dev else 0.02);
    }

    // 2. Partitioned Backbone Transformer Stacks
    for (0..mapping.layers_per_stack) |i| {
        try copyTransformerLayer(&t_weights.layers[mapping.enc1_start + i], &w.levels[0].encoder.layers[i]);
        try copyTransformerLayer(&t_weights.layers[mapping.enc2_start + i], &w.levels[1].encoder.layers[i]);
        try copyTransformerLayer(&t_weights.layers[mapping.dec2_start + i], &w.levels[1].decoder.layers[i]);
        try copyTransformerLayer(&t_weights.layers[mapping.dec1_start + i], &w.levels[0].decoder.layers[i]);
    }
    @memset(try w.levels[0].encoder.final_norm.asSliceMut(f32), 1.0);
    @memset(try w.levels[1].encoder.final_norm.asSliceMut(f32), 1.0);
    @memset(try w.levels[1].decoder.final_norm.asSliceMut(f32), 1.0);
    try copyHostTensor(&t_weights.final_norm, &w.levels[0].decoder.final_norm);

    // 3. Context Chunker `chunker[2]` (`rmsnorm_linear`, mean-pool linear init)
    switch (w.levels[1].chunker) {
        .rmsnorm_linear => |*cw| {
            @memset(try cw.norm_weight.asSliceMut(f32), 1.0);
            const proj_w = try cw.proj_weight.asSliceMut(f32);
            const c2 = target_cfg.chunk_sizes[1];
            const flat_in = c2 * d;
            const inv_c2: f32 = 1.0 / @as(f32, @floatFromInt(c2));

            for (proj_w) |*v| v.* = rng.nextNormal(0.005);
            for (0..d) |out_i| {
                for (0..c2) |slot| {
                    proj_w[out_i * flat_in + slot * d + out_i] += inv_c2;
                }
            }
            @memset(try cw.proj_bias.asSliceMut(f32), 0.0);
        },
        .linear => |*cw| {
            const proj_w = try cw.proj_weight.asSliceMut(f32);
            const c2 = target_cfg.chunk_sizes[1];
            const flat_in = c2 * d;
            const inv_c2: f32 = 1.0 / @as(f32, @floatFromInt(c2));
            for (proj_w) |*v| v.* = rng.nextNormal(0.005);
            for (0..d) |out_i| {
                for (0..c2) |slot| {
                    proj_w[out_i * flat_in + slot * d + out_i] += inv_c2;
                }
            }
            @memset(try cw.proj_bias.asSliceMut(f32), 0.0);
        },
        .pos_linear => |*cw| {
            @memset(try cw.pos_emb.asSliceMut(f32), 0.0);
            const proj_w = try cw.proj_weight.asSliceMut(f32);
            const c2 = target_cfg.chunk_sizes[1];
            const flat_in = c2 * d;
            const inv_c2: f32 = 1.0 / @as(f32, @floatFromInt(c2));
            for (proj_w) |*v| v.* = rng.nextNormal(0.005);
            for (0..d) |out_i| {
                for (0..c2) |slot| {
                    proj_w[out_i * flat_in + slot * d + out_i] += inv_c2;
                }
            }
            @memset(try cw.proj_bias.asSliceMut(f32), 0.0);
        },
        .concat => {},
    }

    // 4. Context Converters `conv[1]` and `conv[2]` (near-identity split init)
    for (0..2) |lvl| {
        const r_l = target_cfg.prefix_lens[lvl];
        const conv_w = try w.levels[lvl].converter.weight.asSliceMut(f32);
        const conv_b = try w.levels[lvl].converter.bias.asSliceMut(f32);
        @memset(conv_w, 0.0);
        @memset(conv_b, 0.0);

        for (0..r_l) |r| {
            const block_base = r * d * d;
            if (r > 0) {
                for (conv_w[block_base .. block_base + d * d]) |*v| {
                    v.* = rng.nextNormal(0.01);
                }
            }
            for (0..d) |i| {
                conv_w[block_base + i * d + i] += 1.0;
            }
        }
    }

    // 5. Top-Level Start Latent `start_latent` (strictly non-zero per PHOTON_SPEC §3.5)
    if (w.start_latent) |*sl| {
        const sl_slice = try sl.asSliceMut(f32);
        if (opts.start_latent_mean) |mean_vec| {
            if (mean_vec.len != d) return error.IncompatibleDimensions;
            @memcpy(sl_slice, mean_vec);
        } else {
            for (sl_slice) |*v| v.* = rng.nextNormal(0.02);
        }
        var norm_sq: f64 = 0.0;
        for (sl_slice) |v| norm_sq += @as(f64, @floatCast(v)) * @as(f64, @floatCast(v));
        if (norm_sq < 1e-12) {
            for (sl_slice) |*v| v.* = 0.02;
        }
    }

    return w;
}

pub const ExportSummary = struct {
    byte_size: usize,
    total_params: u64,
    sha256: [model.SHA256_SIZE]u8,
    is_synthetic_fixture: bool,

    pub fn formatHex(self: *const ExportSummary) [64]u8 {
        const hex = "0123456789abcdef";
        var out: [64]u8 = undefined;
        for (self.sha256, 0..) |b, i| {
            out[i * 2] = hex[b >> 4];
            out[i * 2 + 1] = hex[b & 0x0f];
        }
        return out;
    }
};

/// Serializes converted PHOTON weights to RFRT v1 bytes, strictly validates via `CheckpointReader`,
/// writes to `<out_dir>/<filename>`, and returns exact byte size, param count, and SHA-256 digest.
pub fn exportConvertedCheckpointFile(
    allocator: std.mem.Allocator,
    io: std.Io,
    weights: *const PhotonWeights,
    out_dir: []const u8,
    filename: []const u8,
    provenance_seed: u64,
    max_seq_len: u32,
) (Error || std.Io.Dir.OpenError || std.Io.Dir.CreateDirPathError || std.Io.Dir.WriteFileError)!ExportSummary {
    const bytes = try generation.saveWeightsToBytes(allocator, weights, .{
        .provenance_seed = provenance_seed,
        .max_seq_len = max_seq_len,
    });
    defer allocator.free(bytes);

    var reader = try model.CheckpointReader.openBorrowed(allocator, bytes);
    defer reader.deinit();

    try std.Io.Dir.cwd().createDirPath(io, out_dir);
    var dir = try std.Io.Dir.cwd().openDir(io, out_dir, .{});
    defer dir.close(io);
    try dir.writeFile(io, .{ .sub_path = filename, .data = bytes });

    return .{
        .byte_size = bytes.len,
        .total_params = reader.totalParameters(),
        .sha256 = reader.sha256(),
        .is_synthetic_fixture = reader.provenance().is_synthetic_fixture,
    };
}
