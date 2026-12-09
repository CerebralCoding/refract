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

/// Exact zero-drop `SmolPHOTON-135M-L1-U15` parameter count (30 layers = 15L enc[1] + 15L dec[1], 0 dropped).
pub const SMOLPHOTON_L1_U15_EXACT_PARAMS: u64 = 170_570_304;
/// Exact `SmolPHOTON-135M-L1-U15` frozen-backbone adapter trainable parameter count.
pub const SMOLPHOTON_L1_U15_ADAPTER_PARAMS: u64 = 7_744_320;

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

/// Canonical zero-drop `SmolPHOTON-135M-L1-U15` configuration (`L=1, C=[4], R=[2], D_0_enc=144, D=576, d_ff=1536, 9/3 GQA, n_layers=15`).
pub fn smolPhotonL1U15Config() PhotonConfig {
    return PhotonConfig.initLevels(&.{4}, &.{2}, .{
        .vocab_size = 49152,
        .d_0_enc = 144,
        .d_model = 576,
        .d_ff = 1536,
        .n_heads = 9,
        .n_kv_heads = 3,
        .head_dim = 64,
        .n_layers = 15,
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
    smol135m_l1,
    smol360m,

    pub fn parse(text: []const u8) ?ConversionPreset {
        if (std.mem.eql(u8, text, "auto")) return .auto;
        if (std.mem.eql(u8, text, "smol135m")) return .smol135m;
        if (std.mem.eql(u8, text, "smol135m-l1")) return .smol135m_l1;
        if (std.mem.eql(u8, text, "smol360m")) return .smol360m;
        return null;
    }

    pub fn name(self: ConversionPreset) []const u8 {
        return switch (self) {
            .auto => "auto",
            .smol135m => "smol135m",
            .smol135m_l1 => "smol135m-l1",
            .smol360m => "smol360m",
        };
    }
};

pub const LayerMapMode = enum {
    sequential,
    unet,

    pub fn parse(text: []const u8) ?LayerMapMode {
        if (std.mem.eql(u8, text, "sequential")) return .sequential;
        if (std.mem.eql(u8, text, "unet")) return .unet;
        return null;
    }

    pub fn name(self: LayerMapMode) []const u8 {
        return switch (self) {
            .sequential => "sequential",
            .unet => "unet",
        };
    }
};

pub const MAX_STACK_LAYERS: usize = 64;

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

/// Resolves a PHOTON conversion target from any `LlamaForCausalLM` `TeacherConfig`
/// using default `sequential` layer mapping.
pub fn resolveTargetSpec(
    teacher_cfg: TeacherConfig,
    preset: ConversionPreset,
) (InitError || photon.PhotonError)!TargetSpec {
    return resolveTargetSpecWithLayerMap(teacher_cfg, preset, .sequential);
}

/// Resolves a PHOTON conversion target (`L=2` or `L=1`) from any `LlamaForCausalLM` `TeacherConfig`,
/// explicit `--preset <auto|smol135m|smol135m-l1|smol360m>`, and `--layer-map <sequential|unet>`.
pub fn resolveTargetSpecWithLayerMap(
    teacher_cfg: TeacherConfig,
    preset: ConversionPreset,
    layer_map_mode: LayerMapMode,
) (InitError || photon.PhotonError)!TargetSpec {
    switch (preset) {
        .smol135m => {
            if (!teacher_cfg.isSmolLm2_135M()) return error.IncompatibleDimensions;
            const target_cfg = smolPhotonL2U7Config();
            const mapping = try computeLayerMappingWithMode(teacher_cfg.n_layers, target_cfg.n_layers, 2, layer_map_mode);
            return .{
                .resolved_preset = .smol135m,
                .target_cfg = target_cfg,
                .mapping = mapping,
                .dropped_layers = mapping.droppedLayers(teacher_cfg.n_layers),
                .top_enc_teacher_layer = mapping.topEncoderTeacherLayer(),
                .teacher_label = "SmolLM2-135M",
                .target_label = if (layer_map_mode == .unet) "SmolPHOTON-L2-U7-UNet" else "SmolPHOTON-L2-U7",
                .file_prefix = if (layer_map_mode == .unet) "smolphoton-l2-u7-unet" else "smolphoton-l2-u7",
            };
        },
        .smol135m_l1 => {
            if (!teacher_cfg.isSmolLm2_135M()) return error.IncompatibleDimensions;
            const target_cfg = smolPhotonL1U15Config();
            const mapping = try computeLayerMappingWithMode(teacher_cfg.n_layers, target_cfg.n_layers, 1, .sequential);
            return .{
                .resolved_preset = .smol135m_l1,
                .target_cfg = target_cfg,
                .mapping = mapping,
                .dropped_layers = mapping.droppedLayers(teacher_cfg.n_layers),
                .top_enc_teacher_layer = mapping.topEncoderTeacherLayer(),
                .teacher_label = "SmolLM2-135M",
                .target_label = "SmolPHOTON-135M-L1-U15",
                .file_prefix = "smolphoton-135m-l1-u15",
            };
        },
        .smol360m => {
            if (!teacher_cfg.isSmolLm2_360M()) return error.IncompatibleDimensions;
            const target_cfg = smolPhoton360ML2U8Config();
            const mapping = try computeLayerMappingWithMode(teacher_cfg.n_layers, target_cfg.n_layers, 2, layer_map_mode);
            return .{
                .resolved_preset = .smol360m,
                .target_cfg = target_cfg,
                .mapping = mapping,
                .dropped_layers = mapping.droppedLayers(teacher_cfg.n_layers),
                .top_enc_teacher_layer = mapping.topEncoderTeacherLayer(),
                .teacher_label = "SmolLM2-360M",
                .target_label = if (layer_map_mode == .unet) "SmolPHOTON-360M-L2-U8-UNet" else "SmolPHOTON-360M-L2-U8",
                .file_prefix = if (layer_map_mode == .unet) "smolphoton-360m-l2-u8-unet" else "smolphoton-360m-l2-u8",
            };
        },
        .auto => {
            if (teacher_cfg.isSmolLm2_135M()) {
                return resolveTargetSpecWithLayerMap(teacher_cfg, .smol135m, layer_map_mode);
            }
            if (teacher_cfg.isSmolLm2_360M()) {
                return resolveTargetSpecWithLayerMap(teacher_cfg, .smol360m, layer_map_mode);
            }
            const n_per_stack = teacher_cfg.n_layers / 4;
            const target_cfg = try buildL2TargetConfig(teacher_cfg, n_per_stack, 4, 4, 2, 2);
            const mapping = try computeLayerMappingWithMode(teacher_cfg.n_layers, n_per_stack, 2, layer_map_mode);
            return .{
                .resolved_preset = .auto,
                .target_cfg = target_cfg,
                .mapping = mapping,
                .dropped_layers = mapping.droppedLayers(teacher_cfg.n_layers),
                .top_enc_teacher_layer = mapping.topEncoderTeacherLayer(),
                .teacher_label = "LlamaForCausalLM",
                .target_label = if (layer_map_mode == .unet) "PHOTON-L2-UNet" else "PHOTON-L2",
                .file_prefix = if (layer_map_mode == .unet) "photon-l2-unet" else "photon-l2",
            };
        },
    }
}

/// Constructs a validated `L=1` PHOTON target config derived from any dense `TeacherConfig`.
pub fn buildL1TargetConfig(
    teacher_cfg: TeacherConfig,
    n_layers_per_stack: usize,
    c1: usize,
    r1: usize,
) (InitError || photon.PhotonError)!PhotonConfig {
    if (c1 == 0 or r1 == 0) return error.InvalidChunkFactor;
    if (teacher_cfg.d_model % c1 != 0) return error.InvalidChunkFactor;
    if (teacher_cfg.n_layers < 2 * n_layers_per_stack or n_layers_per_stack == 0) {
        return error.InsufficientTeacherLayers;
    }

    return PhotonConfig.initLevels(&.{c1}, &.{r1}, .{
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
    /// Teacher-to-PHOTON layer mapping strategy (`sequential` or `unet` for `L=2`).
    layer_map_mode: LayerMapMode = .sequential,
};

pub const LayerMapping = struct {
    num_levels: usize = 2,
    mode: LayerMapMode = .sequential,
    enc1_start: usize = 0,
    enc2_start: usize = 0,
    dec2_start: usize = 0,
    dec1_start: usize = 0,
    layers_per_stack: usize,
    enc1_layers: [MAX_STACK_LAYERS]usize = @splat(0),
    enc2_layers: [MAX_STACK_LAYERS]usize = @splat(0),
    dec2_layers: [MAX_STACK_LAYERS]usize = @splat(0),
    dec1_layers: [MAX_STACK_LAYERS]usize = @splat(0),

    pub fn droppedLayers(self: LayerMapping, teacher_layers: usize) usize {
        return teacher_layers - 2 * self.num_levels * self.layers_per_stack;
    }

    pub fn topEncoderTeacherLayer(self: LayerMapping) usize {
        return if (self.num_levels == 1)
            self.enc1_layers[self.layers_per_stack - 1]
        else
            self.enc2_layers[self.layers_per_stack - 1];
    }

    pub fn enc1LastTeacherLayer(self: LayerMapping) usize {
        return self.enc1_layers[self.layers_per_stack - 1];
    }

    pub fn enc2LastTeacherLayer(self: LayerMapping) usize {
        return self.enc2_layers[self.layers_per_stack - 1];
    }

    pub fn dec2LastTeacherLayer(self: LayerMapping) usize {
        return self.dec2_layers[self.layers_per_stack - 1];
    }

    pub fn enc1Slice(self: *const LayerMapping) []const usize {
        return self.enc1_layers[0..self.layers_per_stack];
    }

    pub fn enc2Slice(self: *const LayerMapping) []const usize {
        return self.enc2_layers[0..self.layers_per_stack];
    }

    pub fn dec2Slice(self: *const LayerMapping) []const usize {
        return self.dec2_layers[0..self.layers_per_stack];
    }

    pub fn dec1Slice(self: *const LayerMapping) []const usize {
        return self.dec1_layers[0..self.layers_per_stack];
    }
};

/// Canonical symmetric teacher-layer partition for `L=2` uniform-stack PHOTON (`CONVERSION_DESIGN.md` §1.2):
/// - For `N=30, n=7`: `enc[1]=0..6`, `enc[2]=7..13`, drops middle `14..15`, `dec[2]=16..22`, `dec[1]=23..29`.
/// - For `N=32, n=8`: `enc[1]=0..7`, `enc[2]=8..15`, zero dropped layers, `dec[2]=16..23`, `dec[1]=24..31`.
pub fn computeLayerMapping(teacher_layers: usize, layers_per_stack: usize) InitError!LayerMapping {
    return computeLayerMappingWithMode(teacher_layers, layers_per_stack, 2, .sequential);
}

/// Computes exact teacher-to-PHOTON layer mapping for `num_levels in {1, 2}` and `mode in {.sequential, .unet}`.
/// - `L=1`: `enc[1] = 0..n-1`, `dec[1] = N-n..N-1` (for `N=30, n=15`: `0..14` & `15..29`, 0 dropped).
/// - `L=2 sequential`: `enc[1] = 0..n-1`, `enc[2] = n..2n-1`, `dec[2] = N-2n..N-n-1`, `dec[1] = N-n..N-1`.
/// - `L=2 unet`: `early = n / 2`, `late = n - early`:
///   `dec[1] = {0..early-1} U {N-late..N-1}` (early lexical/syntactic + late output layers),
///   `enc[1] = {early .. early+n-1}`, `enc[2] = {early+n .. early+2n-1}`, `dec[2] = {early+2n .. early+3n-1}`.
///   For `N=30, n=7`: `dec[1]={0,1,2,26,27,28,29}`, `enc[1]={3..9}`, `enc[2]={10..16}`, `dec[2]={17..23}`.
pub fn computeLayerMappingWithMode(
    teacher_layers: usize,
    layers_per_stack: usize,
    num_levels: usize,
    mode: LayerMapMode,
) InitError!LayerMapping {
    if (num_levels != 1 and num_levels != 2) return error.UnsupportedHierarchyDepth;
    if (layers_per_stack == 0 or layers_per_stack > MAX_STACK_LAYERS) return error.InsufficientTeacherLayers;
    if (teacher_layers < 2 * num_levels * layers_per_stack) return error.InsufficientTeacherLayers;

    var m = LayerMapping{
        .num_levels = num_levels,
        .mode = if (num_levels == 1) .sequential else mode,
        .layers_per_stack = layers_per_stack,
    };

    if (num_levels == 1) {
        m.enc1_start = 0;
        m.dec1_start = teacher_layers - layers_per_stack;
        for (0..layers_per_stack) |i| {
            m.enc1_layers[i] = i;
            m.dec1_layers[i] = m.dec1_start + i;
        }
        return m;
    }

    switch (mode) {
        .sequential => {
            m.enc1_start = 0;
            m.enc2_start = layers_per_stack;
            m.dec2_start = teacher_layers - 2 * layers_per_stack;
            m.dec1_start = teacher_layers - layers_per_stack;
            for (0..layers_per_stack) |i| {
                m.enc1_layers[i] = m.enc1_start + i;
                m.enc2_layers[i] = m.enc2_start + i;
                m.dec2_layers[i] = m.dec2_start + i;
                m.dec1_layers[i] = m.dec1_start + i;
            }
        },
        .unet => {
            const early = layers_per_stack / 2;
            const late = layers_per_stack - early;
            m.enc1_start = early;
            m.enc2_start = early + layers_per_stack;
            m.dec2_start = early + 2 * layers_per_stack;
            m.dec1_start = 0;
            for (0..layers_per_stack) |i| {
                m.enc1_layers[i] = m.enc1_start + i;
                m.enc2_layers[i] = m.enc2_start + i;
                m.dec2_layers[i] = m.dec2_start + i;
            }
            for (0..early) |i| {
                m.dec1_layers[i] = i;
            }
            for (0..late) |i| {
                m.dec1_layers[early + i] = teacher_layers - late + i;
            }
        },
    }
    return m;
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

/// Initializes a complete `L=1` or `L=2` PHOTON model from a dense `LlamaForCausalLM` teacher
/// following `research/CONVERSION_DESIGN.md` §1.2 & §2.1 (supporting both `sequential` and `unet` maps):
/// - Copies teacher layers into `enc[1..L]` and `dec[1..L]`.
/// - Clones `dec[1].final_norm` from teacher `model.norm`, sets intermediate stack `final_norm = 1.0`.
/// - Clones `dec_embed` and untied `lm_head` from teacher `embed_tokens`.
/// - Initializes `enc_embed` via truncated SVD (or random normal ablation), mean-pool `chunker[2]` (for `L=2`),
///   near-identity split `conv[1..L]`, and non-zero `start_latent`.
/// - Sets `is_synthetic_fixture = false` (real converted weights).
pub fn initPhotonFromTeacher(
    allocator: std.mem.Allocator,
    t_weights: *const TeacherWeights,
    target_cfg: PhotonConfig,
    opts: InitOptions,
) Error!PhotonWeights {
    try target_cfg.validate();
    if (target_cfg.num_levels != 1 and target_cfg.num_levels != 2) return error.UnsupportedHierarchyDepth;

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

    const mapping = try computeLayerMappingWithMode(
        t_cfg.n_layers,
        target_cfg.n_layers,
        target_cfg.num_levels,
        opts.layer_map_mode,
    );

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
    if (target_cfg.num_levels == 1) {
        for (0..mapping.layers_per_stack) |i| {
            try copyTransformerLayer(&t_weights.layers[mapping.enc1_layers[i]], &w.levels[0].encoder.layers[i]);
            try copyTransformerLayer(&t_weights.layers[mapping.dec1_layers[i]], &w.levels[0].decoder.layers[i]);
        }
        @memset(try w.levels[0].encoder.final_norm.asSliceMut(f32), 1.0);
        try copyHostTensor(&t_weights.final_norm, &w.levels[0].decoder.final_norm);
    } else {
        for (0..mapping.layers_per_stack) |i| {
            try copyTransformerLayer(&t_weights.layers[mapping.enc1_layers[i]], &w.levels[0].encoder.layers[i]);
            try copyTransformerLayer(&t_weights.layers[mapping.enc2_layers[i]], &w.levels[1].encoder.layers[i]);
            try copyTransformerLayer(&t_weights.layers[mapping.dec2_layers[i]], &w.levels[1].decoder.layers[i]);
            try copyTransformerLayer(&t_weights.layers[mapping.dec1_layers[i]], &w.levels[0].decoder.layers[i]);
        }
        @memset(try w.levels[0].encoder.final_norm.asSliceMut(f32), 1.0);
        @memset(try w.levels[1].encoder.final_norm.asSliceMut(f32), 1.0);
        @memset(try w.levels[1].decoder.final_norm.asSliceMut(f32), 1.0);
        try copyHostTensor(&t_weights.final_norm, &w.levels[0].decoder.final_norm);
    }

    // 3. Context Chunker `chunker[2]` (`L >= 2`, mean-pool linear init)
    if (target_cfg.num_levels >= 2) {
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
    }

    // 4. Context Converters `conv[1..L]` (near-identity split init)
    for (0..target_cfg.num_levels) |lvl| {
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

    // 6. Optional Lightning Indexer projections (Normal(0, 1/sqrt(D)); w_head already 1/H_idx)
    if (w.indexer_w_q) |*wq| {
        const std_idx: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(d)));
        for (try wq.asSliceMut(f32)) |*v| v.* = rng.nextNormal(std_idx);
    }
    if (w.indexer_w_k) |*wk| {
        const std_idx: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(d)));
        for (try wk.asSliceMut(f32)) |*v| v.* = rng.nextNormal(std_idx);
    }

    return w;
}

/// Exact closed-form FP64 Cholesky Ridge Regression solver with unpenalized intercept:
/// Solves `min_{W, b} || (X @ W^T + b) - Y ||_F^2 + lambda * ||W||_F^2`
/// via centered normal equations `(X_c^T X_c + lambda * I) W^T = X_c^T Y_c`, `b = y_mean - W @ x_mean`.
/// `lambda` is scaled automatically as `max(lambda_rel * trace(X_c^T X_c) / in_dim, 1e-6)`.
/// Returns the mean squared residual before (zero-weight mean predictor) and after the solve.
pub const RidgeSolveMetrics = struct {
    lambda_eff: f64,
    mse_before_centered: f64,
    mse_after: f64,
};

pub fn solveRidgeRegression(
    allocator: std.mem.Allocator,
    x: []const f32, // [n_samples, in_dim]
    y: []const f32, // [n_samples, out_dim]
    n_samples: usize,
    in_dim: usize,
    out_dim: usize,
    lambda_rel: f64,
    w_out: []f32, // [out_dim, in_dim] row-major
    b_out: []f32, // [out_dim]
) std.mem.Allocator.Error!RidgeSolveMetrics {
    std.debug.assert(x.len == n_samples * in_dim);
    std.debug.assert(y.len == n_samples * out_dim);
    std.debug.assert(w_out.len == out_dim * in_dim);
    std.debug.assert(b_out.len == out_dim);

    if (n_samples == 0 or in_dim == 0 or out_dim == 0) {
        @memset(w_out, 0.0);
        @memset(b_out, 0.0);
        return .{ .lambda_eff = 0.0, .mse_before_centered = 0.0, .mse_after = 0.0 };
    }

    const x_mean = try allocator.alloc(f64, in_dim);
    defer allocator.free(x_mean);
    @memset(x_mean, 0.0);

    const y_mean = try allocator.alloc(f64, out_dim);
    defer allocator.free(y_mean);
    @memset(y_mean, 0.0);

    for (0..n_samples) |n| {
        const xr = x[n * in_dim ..][0..in_dim];
        const yr = y[n * out_dim ..][0..out_dim];
        for (0..in_dim) |i| x_mean[i] += @floatCast(xr[i]);
        for (0..out_dim) |q| y_mean[q] += @floatCast(yr[q]);
    }
    const inv_n: f64 = 1.0 / @as(f64, @floatFromInt(n_samples));
    for (x_mean) |*v| v.* *= inv_n;
    for (y_mean) |*v| v.* *= inv_n;

    // Centered copies in FP64 for exact Gram & cross-covariance accumulation
    const xc = try allocator.alloc(f64, n_samples * in_dim);
    defer allocator.free(xc);
    const yc = try allocator.alloc(f64, n_samples * out_dim);
    defer allocator.free(yc);

    var y_var_sum: f64 = 0.0;
    for (0..n_samples) |n| {
        const xr = x[n * in_dim ..][0..in_dim];
        const yr = y[n * out_dim ..][0..out_dim];
        const xcr = xc[n * in_dim ..][0..in_dim];
        const ycr = yc[n * out_dim ..][0..out_dim];
        for (0..in_dim) |i| xcr[i] = @as(f64, @floatCast(xr[i])) - x_mean[i];
        for (0..out_dim) |q| {
            const d = @as(f64, @floatCast(yr[q])) - y_mean[q];
            ycr[q] = d;
            y_var_sum += d * d;
        }
    }
    const mse_before = y_var_sum / @as(f64, @floatFromInt(n_samples * out_dim));

    // A = X_c^T X_c ([in_dim, in_dim] symmetric lower-triangle + mirrored)
    const a_mat = try allocator.alloc(f64, in_dim * in_dim);
    defer allocator.free(a_mat);
    @memset(a_mat, 0.0);

    // B = X_c^T Y_c ([in_dim, out_dim])
    const b_mat = try allocator.alloc(f64, in_dim * out_dim);
    defer allocator.free(b_mat);
    @memset(b_mat, 0.0);

    const VEC = 4;
    const Vec4 = @Vector(VEC, f64);
    const p_vec_end = in_dim - (in_dim % VEC);
    const q_vec_end = out_dim - (out_dim % VEC);

    for (0..n_samples) |n| {
        const xcr = xc[n * in_dim ..][0..in_dim];
        const ycr = yc[n * out_dim ..][0..out_dim];
        for (0..in_dim) |i| {
            const xi = xcr[i];
            const vxi: Vec4 = @splat(xi);

            const a_row = a_mat[i * in_dim ..][0..in_dim];
            var j: usize = i;
            while (j < in_dim and (j % VEC != 0)) : (j += 1) {
                a_row[j] += xi * xcr[j];
            }
            while (j < p_vec_end) : (j += VEC) {
                const vxj: Vec4 = xcr[j..][0..VEC].*;
                a_row[j..][0..VEC].* = @mulAdd(Vec4, vxi, vxj, a_row[j..][0..VEC].*);
            }
            while (j < in_dim) : (j += 1) {
                a_row[j] += xi * xcr[j];
            }

            const b_row = b_mat[i * out_dim ..][0..out_dim];
            var q: usize = 0;
            while (q < q_vec_end) : (q += VEC) {
                const vyq: Vec4 = ycr[q..][0..VEC].*;
                b_row[q..][0..VEC].* = @mulAdd(Vec4, vxi, vyq, b_row[q..][0..VEC].*);
            }
            while (q < out_dim) : (q += 1) {
                b_row[q] += xi * ycr[q];
            }
        }
    }

    var trace_a: f64 = 0.0;
    for (0..in_dim) |i| {
        trace_a += a_mat[i * in_dim + i];
        for (i + 1..in_dim) |j| {
            a_mat[j * in_dim + i] = a_mat[i * in_dim + j];
        }
    }
    const avg_diag = trace_a / @as(f64, @floatFromInt(in_dim));
    const lambda_eff = @max(lambda_rel * avg_diag, 1e-6);
    for (0..in_dim) |i| {
        a_mat[i * in_dim + i] += lambda_eff;
    }

    // Exact in-place Cholesky factorization A = L L^T (lower triangle stored in a_mat)
    for (0..in_dim) |i| {
        const row_i = a_mat[i * in_dim ..][0..in_dim];
        for (0..i) |j| {
            const row_j = a_mat[j * in_dim ..][0..in_dim];
            var v_acc: Vec4 = @splat(0.0);
            const j_vec_end = j - (j % VEC);
            var k: usize = 0;
            while (k < j_vec_end) : (k += VEC) {
                const vi: Vec4 = row_i[k..][0..VEC].*;
                const vj: Vec4 = row_j[k..][0..VEC].*;
                v_acc = @mulAdd(Vec4, vi, vj, v_acc);
            }
            var sum: f64 = row_i[j] - @reduce(.Add, v_acc);
            while (k < j) : (k += 1) {
                sum -= row_i[k] * row_j[k];
            }
            row_i[j] = sum / row_j[j];
        }
        var diag_v: Vec4 = @splat(0.0);
        const i_vec_end = i - (i % VEC);
        var k: usize = 0;
        while (k < i_vec_end) : (k += VEC) {
            const vi: Vec4 = row_i[k..][0..VEC].*;
            diag_v = @mulAdd(Vec4, vi, vi, diag_v);
        }
        var diag: f64 = row_i[i] - @reduce(.Add, diag_v);
        while (k < i) : (k += 1) {
            diag -= row_i[k] * row_i[k];
        }
        row_i[i] = @sqrt(@max(diag, 1e-18));
    }

    // Forward substitution: L Z = B  (in-place into b_mat, row-by-row over all out_dim columns)
    for (0..in_dim) |i| {
        const l_row = a_mat[i * in_dim ..][0..in_dim];
        const z_row = b_mat[i * out_dim ..][0..out_dim];
        for (0..i) |k| {
            const lik = l_row[k];
            const vlik: Vec4 = @splat(lik);
            const zk_row = b_mat[k * out_dim ..][0..out_dim];
            var q: usize = 0;
            while (q < q_vec_end) : (q += VEC) {
                z_row[q..][0..VEC].* = @mulAdd(Vec4, -vlik, zk_row[q..][0..VEC].*, z_row[q..][0..VEC].*);
            }
            while (q < out_dim) : (q += 1) {
                z_row[q] -= lik * zk_row[q];
            }
        }
        const inv_lii = 1.0 / l_row[i];
        const vinv: Vec4 = @splat(inv_lii);
        var q: usize = 0;
        while (q < q_vec_end) : (q += VEC) {
            const vz: Vec4 = z_row[q..][0..VEC].*;
            z_row[q..][0..VEC].* = vz * vinv;
        }
        while (q < out_dim) : (q += 1) {
            z_row[q] *= inv_lii;
        }
    }

    // Back substitution: L^T W^T = Z (in-place into b_mat: after this, b_mat[i, q] = W[q, i])
    var ii: usize = in_dim;
    while (ii > 0) {
        ii -= 1;
        const w_row = b_mat[ii * out_dim ..][0..out_dim];
        for (ii + 1..in_dim) |k| {
            const lki = a_mat[k * in_dim + ii];
            const vlki: Vec4 = @splat(lki);
            const wk_row = b_mat[k * out_dim ..][0..out_dim];
            var q: usize = 0;
            while (q < q_vec_end) : (q += VEC) {
                w_row[q..][0..VEC].* = @mulAdd(Vec4, -vlki, wk_row[q..][0..VEC].*, w_row[q..][0..VEC].*);
            }
            while (q < out_dim) : (q += 1) {
                w_row[q] -= lki * wk_row[q];
            }
        }
        const inv_lii = 1.0 / a_mat[ii * in_dim + ii];
        const vinv: Vec4 = @splat(inv_lii);
        var q: usize = 0;
        while (q < q_vec_end) : (q += VEC) {
            const vw: Vec4 = w_row[q..][0..VEC].*;
            w_row[q..][0..VEC].* = vw * vinv;
        }
        while (q < out_dim) : (q += 1) {
            w_row[q] *= inv_lii;
        }
    }

    // Write W_out [out_dim, in_dim] and b_out [out_dim] = y_mean - W @ x_mean
    for (0..out_dim) |q| {
        var dot_xm: f64 = 0.0;
        for (0..in_dim) |i| {
            const wqi = b_mat[i * out_dim + q];
            w_out[q * in_dim + i] = @floatCast(wqi);
            dot_xm += wqi * x_mean[i];
        }
        b_out[q] = @floatCast(y_mean[q] - dot_xm);
    }

    // Evaluate post-solve MSE in FP64
    var err_sq_sum: f64 = 0.0;
    for (0..n_samples) |n| {
        const xr = x[n * in_dim ..][0..in_dim];
        const yr = y[n * out_dim ..][0..out_dim];
        for (0..out_dim) |q| {
            var pred: f64 = @floatCast(b_out[q]);
            const w_row = w_out[q * in_dim ..][0..in_dim];
            for (0..in_dim) |i| pred += @as(f64, @floatCast(xr[i])) * @as(f64, @floatCast(w_row[i]));
            const diff = pred - @as(f64, @floatCast(yr[q]));
            err_sq_sum += diff * diff;
        }
    }

    return .{
        .lambda_eff = lambda_eff,
        .mse_before_centered = mse_before,
        .mse_after = err_sq_sum / @as(f64, @floatFromInt(n_samples * out_dim)),
    };
}

pub const UpcycleMoEOptions = struct {
    num_experts: u32 = 8,
    top_k: u32 = 2,
    num_shared_experts: u32 = 1,
    moe_intermediate_size: u32 = 512,
    norm_topk_prob: bool = true,
    router_init_std: f32 = 0.01,
    expert_noise_std: f32 = 0.002,
    seed: u64 = 42,
};

fn copyTensorData(dst: *HostTensor, src: *const HostTensor) photon.Error!void {
    @memcpy(try dst.asSliceMut(f32), try src.asSliceConst(f32));
}

fn copyDenseLayerWeights(dst: *TransformerLayerWeights, src: *const TransformerLayerWeights) photon.Error!void {
    try copyTensorData(&dst.attn_norm, &src.attn_norm);
    try copyTensorData(&dst.w_q, &src.w_q);
    try copyTensorData(&dst.w_k, &src.w_k);
    try copyTensorData(&dst.w_v, &src.w_v);
    try copyTensorData(&dst.w_o, &src.w_o);
    try copyTensorData(&dst.ffn_norm, &src.ffn_norm);
    try copyTensorData(&dst.w_gate, &src.w_gate);
    try copyTensorData(&dst.w_up, &src.w_up);
    try copyTensorData(&dst.w_down, &src.w_down);
}

/// Performs low-shock **Sparse Upcycling** on a dense `PhotonWeights` checkpoint, converting
/// ONLY the top-level coarse encoder `enc[L]` FFN layers into fine-grained routed experts +
/// optional shared expert(s) while preserving `dec[1..L]`, `enc[1..L-1]`, embeddings, chunkers,
/// converters, and optional Lightning Indexer / MTP / Vision weights bit-for-bit.
///
/// Initialization guarantees scale preservation at step 0:
/// - Shared experts copy contiguous dense FFN neuron slices at scale `1.0`.
/// - Routed experts partition the remaining dense FFN neuron pool evenly (each neuron covered
///   equally across experts) with `w_down` scaled to match the dense pool expectation under uniform
///   routing, plus tiny Gaussian symmetry-breaking noise (`expert_noise_std`).
/// - Router weights are initialized from `Normal(0, router_init_std)`.
pub fn upcycleDenseToCoarseMoE(
    allocator: std.mem.Allocator,
    src: *const PhotonWeights,
    opts: UpcycleMoEOptions,
) (Error || photon.Error)!PhotonWeights {
    if (src.config.hasCoarseMoE()) return error.IncompatibleDimensions;

    var dst_cfg = src.config;
    dst_cfg.moe_num_experts = opts.num_experts;
    dst_cfg.moe_top_k = opts.top_k;
    dst_cfg.moe_num_shared_experts = opts.num_shared_experts;
    dst_cfg.moe_intermediate_size = opts.moe_intermediate_size;
    dst_cfg.moe_norm_topk_prob = opts.norm_topk_prob;
    try dst_cfg.validate();

    var dst = try PhotonWeights.allocZeroed(allocator, dst_cfg);
    errdefer dst.deinit();
    dst.is_synthetic_fixture = src.is_synthetic_fixture;

    try copyTensorData(&dst.enc_embed, &src.enc_embed);
    try copyTensorData(&dst.dec_embed, &src.dec_embed);
    try copyTensorData(&dst.lm_head, &src.lm_head);
    if (src.start_latent) |*s| try copyTensorData(&dst.start_latent.?, s);
    if (src.top_enc_loop_in_alpha) |*s| try copyTensorData(&dst.top_enc_loop_in_alpha.?, s);
    if (src.top_enc_loop_out_alpha) |*s| try copyTensorData(&dst.top_enc_loop_out_alpha.?, s);
    if (src.indexer_w_q) |*s| try copyTensorData(&dst.indexer_w_q.?, s);
    if (src.indexer_w_k) |*s| try copyTensorData(&dst.indexer_w_k.?, s);
    if (src.indexer_w_head) |*s| try copyTensorData(&dst.indexer_w_head.?, s);
    if (src.mtp_head_projs) |src_mtp| {
        for (dst.mtp_head_projs.?, src_mtp) |*dm, *sm| {
            try copyTensorData(dm, sm);
        }
    }

    const d = dst_cfg.d_model;
    const d_ff = dst_cfg.d_ff;
    const d_exp: usize = @intCast(opts.moe_intermediate_size);
    const n_experts: usize = @intCast(opts.num_experts);
    const top_k: usize = @intCast(opts.top_k);
    const n_shared: usize = @intCast(opts.num_shared_experts);
    const top_lvl = dst_cfg.num_levels - 1;

    var rng = DeterministicRng.init(opts.seed ^ 0x4D4F455F_55504359);

    for (dst.levels, src.levels, 0..) |*dlv, *slv, lvl| {
        switch (slv.chunker) {
            .concat => {},
            .rmsnorm_linear => |*sc| {
                try copyTensorData(&dlv.chunker.rmsnorm_linear.norm_weight, &sc.norm_weight);
                try copyTensorData(&dlv.chunker.rmsnorm_linear.proj_weight, &sc.proj_weight);
                try copyTensorData(&dlv.chunker.rmsnorm_linear.proj_bias, &sc.proj_bias);
            },
            .pos_linear => |*sc| {
                try copyTensorData(&dlv.chunker.pos_linear.pos_emb, &sc.pos_emb);
                try copyTensorData(&dlv.chunker.pos_linear.proj_weight, &sc.proj_weight);
                try copyTensorData(&dlv.chunker.pos_linear.proj_bias, &sc.proj_bias);
            },
            .linear => |*sc| {
                try copyTensorData(&dlv.chunker.linear.proj_weight, &sc.proj_weight);
                try copyTensorData(&dlv.chunker.linear.proj_bias, &sc.proj_bias);
            },
        }
        try copyTensorData(&dlv.converter.weight, &slv.converter.weight);
        try copyTensorData(&dlv.converter.bias, &slv.converter.bias);
        try copyTensorData(&dlv.encoder.final_norm, &slv.encoder.final_norm);
        try copyTensorData(&dlv.decoder.final_norm, &slv.decoder.final_norm);

        for (dlv.decoder.layers, slv.decoder.layers) |*dl, *sl| {
            try copyDenseLayerWeights(dl, sl);
        }

        if (lvl != top_lvl) {
            for (dlv.encoder.layers, slv.encoder.layers) |*dl, *sl| {
                try copyDenseLayerWeights(dl, sl);
            }
        } else {
            const shared_covered = @min(d_ff, n_shared * d_exp);
            const pool_start: usize = if (d_ff > shared_covered) shared_covered else 0;
            const pool_len: usize = if (d_ff > shared_covered) (d_ff - shared_covered) else d_ff;
            const base_down_scale: f32 = @as(f32, @floatFromInt(pool_len)) / @as(f32, @floatFromInt(d_exp));
            const routed_down_scale: f32 = if (opts.norm_topk_prob)
                base_down_scale
            else
                base_down_scale * (@as(f32, @floatFromInt(n_experts)) / @as(f32, @floatFromInt(top_k)));

            for (dlv.encoder.layers, slv.encoder.layers) |*dl, *sl| {
                try copyTensorData(&dl.attn_norm, &sl.attn_norm);
                try copyTensorData(&dl.w_q, &sl.w_q);
                try copyTensorData(&dl.w_k, &sl.w_k);
                try copyTensorData(&dl.w_v, &sl.w_v);
                try copyTensorData(&dl.w_o, &sl.w_o);
                try copyTensorData(&dl.ffn_norm, &sl.ffn_norm);

                const src_gate = try sl.w_gate.asSliceConst(f32);
                const src_up = try sl.w_up.asSliceConst(f32);
                const src_down = try sl.w_down.asSliceConst(f32);

                const moe = &(dl.moe.?);
                for (try moe.router.asSliceMut(f32)) |*v| {
                    v.* = rng.nextNormal(opts.router_init_std);
                }

                // Shared experts: exact contiguous slice from dense FFN (scale 1.0)
                for (moe.shared_experts, 0..) |*sh, s_idx| {
                    const dst_gate = try sh.w_gate.asSliceMut(f32);
                    const dst_up = try sh.w_up.asSliceMut(f32);
                    const dst_down = try sh.w_down.asSliceMut(f32);
                    const base_h = (s_idx * d_exp) % d_ff;
                    for (0..d_exp) |h| {
                        const src_h = (base_h + h) % d_ff;
                        @memcpy(dst_gate[h * d ..][0..d], src_gate[src_h * d ..][0..d]);
                        @memcpy(dst_up[h * d ..][0..d], src_up[src_h * d ..][0..d]);
                        for (0..d) |o| {
                            dst_down[o * d_exp + h] = src_down[o * d_ff + src_h];
                        }
                    }
                }

                // Routed experts: evenly staggered slices across remaining dense neuron pool
                for (moe.experts, 0..) |*ex, e_idx| {
                    const dst_gate = try ex.w_gate.asSliceMut(f32);
                    const dst_up = try ex.w_up.asSliceMut(f32);
                    const dst_down = try ex.w_down.asSliceMut(f32);
                    const start_h = (e_idx * pool_len) / n_experts;
                    for (0..d_exp) |h| {
                        const src_h = pool_start + ((start_h + h) % pool_len);
                        for (0..d) |k| {
                            const ng = if (opts.expert_noise_std > 0.0) rng.nextNormal(opts.expert_noise_std) else 0.0;
                            const nu = if (opts.expert_noise_std > 0.0) rng.nextNormal(opts.expert_noise_std) else 0.0;
                            dst_gate[h * d + k] = src_gate[src_h * d + k] + ng;
                            dst_up[h * d + k] = src_up[src_h * d + k] + nu;
                        }
                        for (0..d) |o| {
                            const nd = if (opts.expert_noise_std > 0.0) rng.nextNormal(opts.expert_noise_std) else 0.0;
                            dst_down[o * d_exp + h] = src_down[o * d_ff + src_h] * routed_down_scale + nd;
                        }
                    }
                }
            }
        }
    }

    return dst;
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
