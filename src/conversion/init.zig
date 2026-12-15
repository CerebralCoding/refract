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

/// Exact `SmolPHOTON-L2-U7` parameter count (including 128/4 Lightning Indexer = +147,460 params).
pub const SMOLPHOTON_L2_U7_EXACT_PARAMS: u64 = 165_633_412;
/// Exact `SmolPHOTON-L2-U7` Arm B frozen-backbone adapter trainable parameter count (including Lightning Indexer).
pub const SMOLPHOTON_L2_U7_ADAPTER_PARAMS: u64 = 9_887_620;
/// Exact `SmolPHOTON-L2-U7` lower-encoder parameter count released in RecGen (`enc_embed` + `enc[1]`).
pub const SMOLPHOTON_L2_U7_LOWER_ENCODER_PARAMS: u64 = 31_859_136;

/// Exact zero-drop `SmolPHOTON-135M-L1-U15` parameter count (30 layers = 15L enc[1] + 15L dec[1] + 128/4 Indexer).
pub const SMOLPHOTON_L1_U15_EXACT_PARAMS: u64 = 170_717_764;
/// Exact `SmolPHOTON-135M-L1-U15` frozen-backbone adapter trainable parameter count (including Lightning Indexer).
pub const SMOLPHOTON_L1_U15_ADAPTER_PARAMS: u64 = 7_891_780;

/// Exact zero-drop `SmolPHOTON-360M-L2-U8` parameter count (32 layers = 4 stacks x 8 layers + 128/4 Indexer = +245,764).
pub const SMOLPHOTON_360M_L2_U8_EXACT_PARAMS: u64 = 428_434_564;
/// Exact `SmolPHOTON-360M-L2-U8` Arm B frozen-backbone adapter trainable parameter count (including Lightning Indexer).
pub const SMOLPHOTON_360M_L2_U8_ADAPTER_PARAMS: u64 = 19_428_484;
/// Exact `SmolPHOTON-360M-L2-U8` lower-encoder parameter count released in RecGen (`enc_embed` + `enc[1]`).
pub const SMOLPHOTON_360M_L2_U8_LOWER_ENCODER_PARAMS: u64 = 90_456_000;

/// Exact zero-drop `SmolPHOTON-1.7B-L2-U6` parameter count (24 layers = 4 stacks x 6 layers + 128/4 Indexer = +524,292).
pub const SMOLPHOTON_1_7B_L2_U6_EXACT_PARAMS: u64 = 1_871_310_852;
/// Exact `SmolPHOTON-1.7B-L2-U6` Arm B frozen-backbone adapter trainable parameter count (including Lightning Indexer).
pub const SMOLPHOTON_1_7B_L2_U6_ADAPTER_PARAMS: u64 = 59_273_220;
/// Exact `SmolPHOTON-1.7B-L2-U6` lower-encoder parameter count released in RecGen (`enc_embed` + `enc[1]`).
pub const SMOLPHOTON_1_7B_L2_U6_LOWER_ENCODER_PARAMS: u64 = 427_845_632;

/// Exact zero-drop `SmolPHOTON-3B-L2-U9` parameter count (36 layers = 4 stacks x 9 layers + 128/4 Indexer = +524,292).
pub const SMOLPHOTON_3B_L2_U9_EXACT_PARAMS: u64 = 3_437_539_332;
/// Exact `SmolPHOTON-3B-L2-U9` Arm B frozen-backbone adapter trainable parameter count (including Lightning Indexer).
pub const SMOLPHOTON_3B_L2_U9_ADAPTER_PARAMS: u64 = 99_774_468;
/// Exact `SmolPHOTON-3B-L2-U9` lower-encoder parameter count released in RecGen (`enc_embed` + `enc[1]`).
pub const SMOLPHOTON_3B_L2_U9_LOWER_ENCODER_PARAMS: u64 = 768_776_192;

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

/// Canonical zero-drop `SmolPHOTON-1.7B-L2-U6` configuration (`L=2, C=[4,4], R=[2,2], D_0_enc=512, D=2048, d_ff=8192, 32/32 MHA, n_layers=6`).
pub fn smolPhoton1_7BL2U6Config() PhotonConfig {
    return PhotonConfig.initLevels(&.{ 4, 4 }, &.{ 2, 2 }, .{
        .vocab_size = 49152,
        .d_0_enc = 512,
        .d_model = 2048,
        .d_ff = 8192,
        .n_heads = 32,
        .n_kv_heads = 32,
        .head_dim = 64,
        .n_layers = 6,
        .rope_theta = 130000.0,
        .norm_eps = 1e-5,
        .level1_chunker_type = .concat,
        .chunker_type = .rmsnorm_linear,
        .start_latent_mode = .learned,
    }) catch unreachable;
}

/// Canonical zero-drop `SmolPHOTON-3B-L2-U9` configuration derived from `HuggingFaceTB/SmolLM3-3B`
/// (`L=2, C=[4,4], R=[2,2], D_0_enc=512, D=2048, d_ff=11008, 16:4 GQA, head_dim=128, V=128256, n_layers=9/stack = 36L`).
pub fn smolPhoton3BL2U9Config() PhotonConfig {
    return PhotonConfig.initLevels(&.{ 4, 4 }, &.{ 2, 2 }, .{
        .vocab_size = 128256,
        .d_0_enc = 512,
        .d_model = 2048,
        .d_ff = 11008,
        .n_heads = 16,
        .n_kv_heads = 4,
        .head_dim = 128,
        .n_layers = 9,
        .rope_theta = 5000000.0,
        .norm_eps = 1e-6,
        .level1_chunker_type = .concat,
        .chunker_type = .rmsnorm_linear,
        .start_latent_mode = .learned,
        .local_swa_window = 128,
        .sparse_recall_top_k = 4,
        .lightning_indexer_dim = 128,
        .lightning_indexer_heads = 4,
    }) catch unreachable;
}

pub const ConversionPreset = enum {
    auto,
    smol135m,
    smol135m_l1,
    smol360m,
    smol1_7b,
    smol3b,
    qwen38_27b,

    pub fn parse(text: []const u8) ?ConversionPreset {
        if (std.mem.eql(u8, text, "auto")) return .auto;
        if (std.mem.eql(u8, text, "smol135m")) return .smol135m;
        if (std.mem.eql(u8, text, "smol135m-l1")) return .smol135m_l1;
        if (std.mem.eql(u8, text, "smol360m")) return .smol360m;
        if (std.mem.eql(u8, text, "smol1.7b") or std.mem.eql(u8, text, "smol1700m")) return .smol1_7b;
        if (std.mem.eql(u8, text, "smol3b") or std.mem.eql(u8, text, "smol3000m")) return .smol3b;
        if (std.mem.eql(u8, text, "qwen38-27b") or std.mem.eql(u8, text, "qwen38_27b")) return .qwen38_27b;
        return null;
    }

    pub fn name(self: ConversionPreset) []const u8 {
        return switch (self) {
            .auto => "auto",
            .smol135m => "smol135m",
            .smol135m_l1 => "smol135m-l1",
            .smol360m => "smol360m",
            .smol1_7b => "smol1.7b",
            .smol3b => "smol3b",
            .qwen38_27b => "qwen38-27b",
        };
    }
};

pub const LayerMapMode = enum {
    sequential,
    unet,
    asymmetric,
    full_dec1,

    pub fn parse(text: []const u8) ?LayerMapMode {
        if (std.mem.eql(u8, text, "sequential")) return .sequential;
        if (std.mem.eql(u8, text, "unet")) return .unet;
        if (std.mem.eql(u8, text, "asymmetric")) return .asymmetric;
        if (std.mem.eql(u8, text, "full-dec1") or std.mem.eql(u8, text, "full_dec1")) return .full_dec1;
        return null;
    }

    pub fn name(self: LayerMapMode) []const u8 {
        return switch (self) {
            .sequential => "sequential",
            .unet => "unet",
            .asymmetric => "asymmetric",
            .full_dec1 => "full-dec1",
        };
    }
};

pub const AsymmetricOverrides = struct {
    enc1_layers: ?usize = null,
    enc2_layers: ?usize = null,
    dec2_layers: ?usize = null,
    dec1_layers: ?usize = null,
    chunk_sizes: ?[2]usize = null,
    prefix_lens: ?[2]usize = null,
    d_0_enc: ?usize = null,
    level1_chunker_type: ?photon.ChunkerType = null,
    use_stride_rope: bool = false,
    /// Optional explicit list of teacher layer indices for `dec[1]` (overrides BI/default selection).
    custom_dec1_layers: ?[]const usize = null,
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

/// Resolves a PHOTON conversion target (`L=2` or `L=1`) from any dense `TeacherConfig`,
/// explicit `--preset`, `--layer-map <sequential|unet|asymmetric|full-dec1>`, and optional
/// per-stack overrides (`--dec1-layers`, `--enc2-layers`, `--enc1-layers`, `--dec2-layers`,
/// `--l1-chunker`, `--stride-rope`). Always propagates per-layer NoPE masks from `teacher_cfg`.
pub fn resolveTargetSpecWithLayerMap(
    teacher_cfg: TeacherConfig,
    preset: ConversionPreset,
    layer_map_mode: LayerMapMode,
) (InitError || photon.PhotonError)!TargetSpec {
    return resolveTargetSpecEx(teacher_cfg, preset, layer_map_mode, .{});
}

/// Default asymmetric `(enc1, enc2, dec2, dec1)` layer budget for a teacher with `N` layers:
/// - `N == 36` (SmolLM3-3B / Qwen3-8B): `enc1=2, enc2=8, dec2=2, dec1=24`
/// - `N == 32` (Llama-3-8B / SmolLM2-360M): `enc1=2, enc2=6, dec2=2, dec1=20`
/// - `N == 28` (Qwen2.5-7B-Instruct): `enc1=2, enc2=6, dec2=2, dec1=18`
/// - General `N >= 4`: `dec1 ~ 2/3 N`, `enc2 ~ 1/5 N`, `enc1 = max(1, N/16)`, `dec2 = max(1, N/16)`
pub fn defaultAsymmetricCounts(teacher_layers: usize) [4]usize {
    if (teacher_layers == 36) return .{ 2, 8, 2, 24 };
    if (teacher_layers == 32) return .{ 2, 6, 2, 20 };
    if (teacher_layers == 28) return .{ 2, 6, 2, 18 };
    if (teacher_layers >= 12) {
        const enc1: usize = @max(@as(usize, 1), teacher_layers / 16);
        const dec2: usize = @max(@as(usize, 1), teacher_layers / 16);
        const enc2: usize = @max(@as(usize, 1), teacher_layers / 5);
        const used = enc1 + enc2 + dec2;
        const dec1: usize = if (teacher_layers > used) teacher_layers - used else 1;
        return .{ enc1, enc2, dec2, dec1 };
    }
    const dec1: usize = @max(@as(usize, 1), (teacher_layers * 2) / 3);
    return .{ 1, 1, 1, dec1 };
}

/// Default macro-block-aligned asymmetric `(enc1, enc2, dec2, dec1)` layer budget for
/// heterogeneous GDN+Full teachers with periodic `full_attention_interval`:
/// - `N == 64, interval == 4` (Qwen3.8-27B = 16 macro-blocks): `enc1=4, enc2=12, dec2=4, dec1=44` (1+3+1+11, 0 dropped).
/// - General `B = N / interval >= 4`: disjoint whole macro-blocks across all 4 stacks (0 dropped).
/// - Small `B < 4` (e.g. `8L = 2` blocks): `enc1=interval, enc2=interval, dec2=interval, dec1=N` (whole macro-blocks, 0 dropped).
pub fn defaultHeterogeneousAsymmetricCounts(teacher_layers: usize, interval_in: usize) [4]usize {
    const interval = if (interval_in > 0) interval_in else 4;
    if (teacher_layers == 64 and interval == 4) return .{ 4, 12, 4, 44 };
    if (interval > 0 and teacher_layers >= interval and (teacher_layers % interval) == 0) {
        const num_blocks = teacher_layers / interval;
        if (num_blocks >= 4) {
            const enc1_b: usize = 1;
            const dec2_b: usize = 1;
            const enc2_b: usize = @max(@as(usize, 1), @min(num_blocks - 3, (num_blocks + 2) / 5));
            const dec1_b: usize = num_blocks - enc1_b - enc2_b - dec2_b;
            return .{ enc1_b * interval, enc2_b * interval, dec2_b * interval, dec1_b * interval };
        }
        return .{ interval, interval, interval, teacher_layers };
    }
    return defaultAsymmetricCounts(teacher_layers);
}

pub fn applyTeacherNopeMasksToConfig(
    teacher_cfg: TeacherConfig,
    mapping: *const LayerMapping,
    target_cfg: *PhotonConfig,
) void {
    target_cfg.enc_nope_mask = @splat(0);
    target_cfg.dec_nope_mask = @splat(0);
    for (mapping.enc1Slice(), 0..) |t_li, i| {
        if (!teacher_cfg.layerUsesRope(t_li) and i < 64) {
            target_cfg.enc_nope_mask[0] |= (@as(u64, 1) << @intCast(i));
        }
    }
    for (mapping.dec1Slice(), 0..) |t_li, i| {
        if (!teacher_cfg.layerUsesRope(t_li) and i < 64) {
            target_cfg.dec_nope_mask[0] |= (@as(u64, 1) << @intCast(i));
        }
    }
    if (target_cfg.num_levels >= 2) {
        for (mapping.enc2Slice(), 0..) |t_li, i| {
            if (!teacher_cfg.layerUsesRope(t_li) and i < 64) {
                target_cfg.enc_nope_mask[1] |= (@as(u64, 1) << @intCast(i));
            }
        }
        for (mapping.dec2Slice(), 0..) |t_li, i| {
            if (!teacher_cfg.layerUsesRope(t_li) and i < 64) {
                target_cfg.dec_nope_mask[1] |= (@as(u64, 1) << @intCast(i));
            }
        }
    }
}

/// Propagates all teacher NoPE + heterogeneous Qwen3.8 fields (`has_attn_output_gate`,
/// `partial_rotary_factor`, `has_gdn_layers`, `enc_gdn_mask`, `dec_gdn_mask`, `linear_*`,
/// `has_qk_norm`, `has_qkv_bias`) into `target_cfg` according to `mapping`.
pub fn applyTeacherHeteroMasksToConfig(
    teacher_cfg: TeacherConfig,
    mapping: *const LayerMapping,
    target_cfg: *PhotonConfig,
) void {
    applyTeacherNopeMasksToConfig(teacher_cfg, mapping, target_cfg);
    target_cfg.has_qk_norm = teacher_cfg.has_qk_norm;
    target_cfg.has_qkv_bias = teacher_cfg.has_qkv_bias;
    target_cfg.has_attn_output_gate = teacher_cfg.attn_output_gate;
    target_cfg.partial_rotary_factor = teacher_cfg.partial_rotary_factor;
    target_cfg.has_gdn_layers = teacher_cfg.hasGdnLayers();
    target_cfg.linear_num_key_heads = teacher_cfg.linear_num_key_heads;
    target_cfg.linear_num_value_heads = teacher_cfg.linear_num_value_heads;
    target_cfg.linear_key_head_dim = teacher_cfg.linear_key_head_dim;
    target_cfg.linear_value_head_dim = teacher_cfg.linear_value_head_dim;
    target_cfg.linear_conv_kernel_dim = teacher_cfg.linear_conv_kernel_dim;

    target_cfg.enc_gdn_mask = @splat(0);
    target_cfg.dec_gdn_mask = @splat(0);
    if (!target_cfg.has_gdn_layers) return;

    for (mapping.enc1Slice(), 0..) |t_li, i| {
        if (teacher_cfg.layerIsGdn(t_li) and i < 64) {
            target_cfg.enc_gdn_mask[0] |= (@as(u64, 1) << @intCast(i));
        }
    }
    for (mapping.dec1Slice(), 0..) |t_li, i| {
        if (teacher_cfg.layerIsGdn(t_li) and i < 64) {
            target_cfg.dec_gdn_mask[0] |= (@as(u64, 1) << @intCast(i));
        }
    }
    if (target_cfg.num_levels >= 2) {
        for (mapping.enc2Slice(), 0..) |t_li, i| {
            if (teacher_cfg.layerIsGdn(t_li) and i < 64) {
                target_cfg.enc_gdn_mask[1] |= (@as(u64, 1) << @intCast(i));
            }
        }
        for (mapping.dec2Slice(), 0..) |t_li, i| {
            if (teacher_cfg.layerIsGdn(t_li) and i < 64) {
                target_cfg.dec_gdn_mask[1] |= (@as(u64, 1) << @intCast(i));
            }
        }
    }
}

pub fn resolveTargetSpecEx(
    teacher_cfg: TeacherConfig,
    preset: ConversionPreset,
    layer_map_mode: LayerMapMode,
    overrides: AsymmetricOverrides,
) (InitError || photon.PhotonError)!TargetSpec {
    const has_explicit_stack_override = overrides.enc1_layers != null or
        overrides.enc2_layers != null or
        overrides.dec2_layers != null or
        overrides.dec1_layers != null or
        overrides.custom_dec1_layers != null;

    if (preset == .qwen38_27b or (preset == .auto and teacher_cfg.isQwen38_27B() and layer_map_mode != .full_dec1)) {
        if (preset == .qwen38_27b and !teacher_cfg.isQwen38_27B()) return error.IncompatibleDimensions;
        const defaults = defaultHeterogeneousAsymmetricCounts(teacher_cfg.n_layers, teacher_cfg.full_attention_interval);
        const enc1_c: usize = overrides.enc1_layers orelse defaults[0];
        const enc2_c: usize = overrides.enc2_layers orelse defaults[1];
        const dec2_c: usize = overrides.dec2_layers orelse defaults[2];
        const dec1_c: usize = if (overrides.custom_dec1_layers) |cl| cl.len else overrides.dec1_layers orelse defaults[3];

        var mapping = try computeHeterogeneousAsymmetricLayerMapping(
            teacher_cfg,
            enc1_c,
            enc2_c,
            dec2_c,
            dec1_c,
            null,
            null,
        );
        if (overrides.custom_dec1_layers) |cl| {
            mapping.dec1_count = cl.len;
            mapping.layers_per_stack = cl.len;
            for (cl, 0..) |t_li, i| mapping.dec1_layers[i] = t_li;
            mapping.dec1_start = cl[0];
        }
        const c1: usize = if (overrides.chunk_sizes) |cs| cs[0] else 4;
        const c2: usize = if (overrides.chunk_sizes) |cs| cs[1] else 4;
        const r1: usize = if (overrides.prefix_lens) |ps| ps[0] else 2;
        const r2: usize = if (overrides.prefix_lens) |ps| ps[1] else 2;
        var target_cfg = try buildL2TargetConfigAsymmetric(
            teacher_cfg,
            enc1_c,
            enc2_c,
            dec2_c,
            dec1_c,
            c1,
            c2,
            r1,
            r2,
            overrides.level1_chunker_type orelse .concat,
            overrides.use_stride_rope,
        );
        if (overrides.d_0_enc) |d0| {
            target_cfg.d_0_enc = d0;
        }
        applyTeacherHeteroMasksToConfig(teacher_cfg, &mapping, &target_cfg);
        try target_cfg.validate();

        return .{
            .resolved_preset = .qwen38_27b,
            .target_cfg = target_cfg,
            .mapping = mapping,
            .dropped_layers = mapping.droppedLayers(teacher_cfg.n_layers),
            .top_enc_teacher_layer = mapping.topEncoderTeacherLayer(),
            .teacher_label = "Qwen3.8-27B",
            .target_label = "Qwen3.8-27B-PHOTON-L2-Asym",
            .file_prefix = "qwen38-27b-photon-l2-asym",
        };
    }

    if (layer_map_mode == .asymmetric or layer_map_mode == .full_dec1 or has_explicit_stack_override) {
        const is_hetero = teacher_cfg.hasGdnLayers();
        const defaults = if (is_hetero)
            defaultHeterogeneousAsymmetricCounts(teacher_cfg.n_layers, teacher_cfg.full_attention_interval)
        else
            defaultAsymmetricCounts(teacher_cfg.n_layers);
        const enc1_c: usize = if (overrides.enc1_layers) |v| v else if (layer_map_mode == .full_dec1) (if (is_hetero) defaults[0] else 1) else defaults[0];
        const enc2_c: usize = if (overrides.enc2_layers) |v| v else if (layer_map_mode == .full_dec1) (if (is_hetero) defaults[1] else 1) else defaults[1];
        const dec2_c: usize = if (overrides.dec2_layers) |v| v else if (layer_map_mode == .full_dec1) (if (is_hetero) defaults[2] else 1) else defaults[2];
        const dec1_c: usize = if (overrides.custom_dec1_layers) |cl| cl.len else if (overrides.dec1_layers) |v| v else if (layer_map_mode == .full_dec1) teacher_cfg.n_layers else defaults[3];

        var mapping = if (layer_map_mode == .full_dec1 and !has_explicit_stack_override and overrides.custom_dec1_layers == null)
            try computeFullDec1LayerMapping(teacher_cfg.n_layers, enc1_c, enc2_c, dec2_c)
        else if (is_hetero)
            try computeHeterogeneousAsymmetricLayerMapping(teacher_cfg, enc1_c, enc2_c, dec2_c, dec1_c, null, null)
        else
            try computeAsymmetricLayerMapping(teacher_cfg.n_layers, enc1_c, enc2_c, dec2_c, dec1_c, null, null);
        if (overrides.custom_dec1_layers) |cl| {
            mapping.dec1_count = cl.len;
            mapping.layers_per_stack = cl.len;
            for (cl, 0..) |t_li, i| mapping.dec1_layers[i] = t_li;
            mapping.dec1_start = cl[0];
        }

        const c1: usize = if (overrides.chunk_sizes) |cs| cs[0] else 4;
        const c2: usize = if (overrides.chunk_sizes) |cs| cs[1] else 4;
        const r1: usize = if (overrides.prefix_lens) |ps| ps[0] else 2;
        const r2: usize = if (overrides.prefix_lens) |ps| ps[1] else 2;
        var target_cfg = try buildL2TargetConfigAsymmetric(
            teacher_cfg,
            enc1_c,
            enc2_c,
            dec2_c,
            dec1_c,
            c1,
            c2,
            r1,
            r2,
            overrides.level1_chunker_type orelse .concat,
            overrides.use_stride_rope,
        );
        if (overrides.d_0_enc) |d0| {
            target_cfg.d_0_enc = d0;
        }
        applyTeacherHeteroMasksToConfig(teacher_cfg, &mapping, &target_cfg);
        try target_cfg.validate();

        const teacher_label: []const u8 = if (teacher_cfg.isQwen38_27B())
            "Qwen3.8-27B"
        else if (teacher_cfg.is_qwen38_hybrid)
            "Qwen3.8-Hybrid"
        else if (teacher_cfg.isSmolLm3_3B())
            "SmolLM3-3B"
        else if (teacher_cfg.isSmolLm2_1_7B())
            "SmolLM2-1.7B"
        else if (teacher_cfg.isSmolLm2_360M())
            "SmolLM2-360M"
        else if (teacher_cfg.isSmolLm2_135M())
            "SmolLM2-135M"
        else
            "DenseTransformer";

        const is_full = (layer_map_mode == .full_dec1);
        return .{
            .resolved_preset = if (teacher_cfg.isQwen38_27B()) .qwen38_27b else preset,
            .target_cfg = target_cfg,
            .mapping = mapping,
            .dropped_layers = mapping.droppedLayers(teacher_cfg.n_layers),
            .top_enc_teacher_layer = mapping.topEncoderTeacherLayer(),
            .teacher_label = teacher_label,
            .target_label = if (is_full) "PHOTON-L2-FullDec1" else "PHOTON-L2-Asym",
            .file_prefix = if (is_full) "photon-l2-full-dec1" else "photon-l2-asym",
        };
    }

    switch (preset) {
        .smol135m => {
            if (!teacher_cfg.isSmolLm2_135M()) return error.IncompatibleDimensions;
            var target_cfg = smolPhotonL2U7Config();
            if (overrides.level1_chunker_type) |ct| target_cfg.level1_chunker_type = ct;
            target_cfg.use_stride_rope = overrides.use_stride_rope;
            const mapping = try computeLayerMappingWithMode(teacher_cfg.n_layers, target_cfg.n_layers, 2, layer_map_mode);
            applyTeacherNopeMasksToConfig(teacher_cfg, &mapping, &target_cfg);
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
            var target_cfg = smolPhotonL1U15Config();
            if (overrides.level1_chunker_type) |ct| target_cfg.level1_chunker_type = ct;
            target_cfg.use_stride_rope = overrides.use_stride_rope;
            const mapping = try computeLayerMappingWithMode(teacher_cfg.n_layers, target_cfg.n_layers, 1, .sequential);
            applyTeacherNopeMasksToConfig(teacher_cfg, &mapping, &target_cfg);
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
            var target_cfg = smolPhoton360ML2U8Config();
            if (overrides.level1_chunker_type) |ct| target_cfg.level1_chunker_type = ct;
            target_cfg.use_stride_rope = overrides.use_stride_rope;
            const mapping = try computeLayerMappingWithMode(teacher_cfg.n_layers, target_cfg.n_layers, 2, layer_map_mode);
            applyTeacherNopeMasksToConfig(teacher_cfg, &mapping, &target_cfg);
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
        .smol1_7b => {
            if (!teacher_cfg.isSmolLm2_1_7B()) return error.IncompatibleDimensions;
            var target_cfg = smolPhoton1_7BL2U6Config();
            if (overrides.level1_chunker_type) |ct| target_cfg.level1_chunker_type = ct;
            target_cfg.use_stride_rope = overrides.use_stride_rope;
            const mapping = try computeLayerMappingWithMode(teacher_cfg.n_layers, target_cfg.n_layers, 2, layer_map_mode);
            applyTeacherNopeMasksToConfig(teacher_cfg, &mapping, &target_cfg);
            return .{
                .resolved_preset = .smol1_7b,
                .target_cfg = target_cfg,
                .mapping = mapping,
                .dropped_layers = mapping.droppedLayers(teacher_cfg.n_layers),
                .top_enc_teacher_layer = mapping.topEncoderTeacherLayer(),
                .teacher_label = "SmolLM2-1.7B",
                .target_label = if (layer_map_mode == .unet) "SmolPHOTON-1.7B-L2-U6-UNet" else "SmolPHOTON-1.7B-L2-U6",
                .file_prefix = if (layer_map_mode == .unet) "smolphoton-1.7b-l2-u6-unet" else "smolphoton-1.7b-l2-u6",
            };
        },
        .smol3b => {
            if (!teacher_cfg.isSmolLm3_3B()) return error.IncompatibleDimensions;
            var target_cfg = smolPhoton3BL2U9Config();
            if (overrides.level1_chunker_type) |ct| target_cfg.level1_chunker_type = ct;
            target_cfg.use_stride_rope = overrides.use_stride_rope;
            const mapping = try computeLayerMappingWithMode(teacher_cfg.n_layers, target_cfg.n_layers, 2, layer_map_mode);
            applyTeacherNopeMasksToConfig(teacher_cfg, &mapping, &target_cfg);
            return .{
                .resolved_preset = .smol3b,
                .target_cfg = target_cfg,
                .mapping = mapping,
                .dropped_layers = mapping.droppedLayers(teacher_cfg.n_layers),
                .top_enc_teacher_layer = mapping.topEncoderTeacherLayer(),
                .teacher_label = "SmolLM3-3B",
                .target_label = if (layer_map_mode == .unet) "SmolPHOTON-3B-L2-U9-UNet" else "SmolPHOTON-3B-L2-U9",
                .file_prefix = if (layer_map_mode == .unet) "smolphoton-3b-l2-u9-unet" else "smolphoton-3b-l2-u9",
            };
        },
        .qwen38_27b => unreachable,
        .auto => {
            if (teacher_cfg.isSmolLm2_135M()) {
                return resolveTargetSpecEx(teacher_cfg, .smol135m, layer_map_mode, overrides);
            }
            if (teacher_cfg.isSmolLm2_360M()) {
                return resolveTargetSpecEx(teacher_cfg, .smol360m, layer_map_mode, overrides);
            }
            if (teacher_cfg.isSmolLm2_1_7B()) {
                return resolveTargetSpecEx(teacher_cfg, .smol1_7b, layer_map_mode, overrides);
            }
            if (teacher_cfg.isSmolLm3_3B()) {
                return resolveTargetSpecEx(teacher_cfg, .smol3b, layer_map_mode, overrides);
            }
            if (teacher_cfg.is_qwen38_hybrid) {
                return resolveTargetSpecEx(teacher_cfg, .auto, .asymmetric, overrides);
            }
            const n_per_stack = teacher_cfg.n_layers / 4;
            var target_cfg = try buildL2TargetConfig(teacher_cfg, n_per_stack, 4, 4, 2, 2);
            if (overrides.level1_chunker_type) |ct| target_cfg.level1_chunker_type = ct;
            target_cfg.use_stride_rope = overrides.use_stride_rope;
            const mapping = try computeLayerMappingWithMode(teacher_cfg.n_layers, n_per_stack, 2, layer_map_mode);
            applyTeacherHeteroMasksToConfig(teacher_cfg, &mapping, &target_cfg);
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
        .has_qkv_bias = teacher_cfg.has_qkv_bias,
        .has_qk_norm = teacher_cfg.has_qk_norm,
        .has_attn_output_gate = teacher_cfg.attn_output_gate,
        .partial_rotary_factor = teacher_cfg.partial_rotary_factor,
        .has_gdn_layers = teacher_cfg.hasGdnLayers(),
        .linear_num_key_heads = teacher_cfg.linear_num_key_heads,
        .linear_num_value_heads = teacher_cfg.linear_num_value_heads,
        .linear_key_head_dim = teacher_cfg.linear_key_head_dim,
        .linear_value_head_dim = teacher_cfg.linear_value_head_dim,
        .linear_conv_kernel_dim = teacher_cfg.linear_conv_kernel_dim,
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
        .has_qkv_bias = teacher_cfg.has_qkv_bias,
        .has_qk_norm = teacher_cfg.has_qk_norm,
        .has_attn_output_gate = teacher_cfg.attn_output_gate,
        .partial_rotary_factor = teacher_cfg.partial_rotary_factor,
        .has_gdn_layers = teacher_cfg.hasGdnLayers(),
        .linear_num_key_heads = teacher_cfg.linear_num_key_heads,
        .linear_num_value_heads = teacher_cfg.linear_num_value_heads,
        .linear_key_head_dim = teacher_cfg.linear_key_head_dim,
        .linear_value_head_dim = teacher_cfg.linear_value_head_dim,
        .linear_conv_kernel_dim = teacher_cfg.linear_conv_kernel_dim,
        .level1_chunker_type = .concat,
        .chunker_type = .rmsnorm_linear,
        .start_latent_mode = .learned,
    });
}

/// Constructs a validated `L=2` PHOTON target config with explicit asymmetric per-stack layer counts.
pub fn buildL2TargetConfigAsymmetric(
    teacher_cfg: TeacherConfig,
    enc1_layers: usize,
    enc2_layers: usize,
    dec2_layers: usize,
    dec1_layers: usize,
    c1: usize,
    c2: usize,
    r1: usize,
    r2: usize,
    level1_chunker_type: photon.ChunkerType,
    use_stride_rope: bool,
) (InitError || photon.PhotonError)!PhotonConfig {
    if (c1 == 0 or c2 == 0 or r1 == 0 or r2 == 0) return error.InvalidChunkFactor;
    if (teacher_cfg.d_model % c1 != 0) return error.InvalidChunkFactor;
    if (enc1_layers == 0 or enc2_layers == 0 or dec2_layers == 0 or dec1_layers == 0) {
        return error.InsufficientTeacherLayers;
    }
    if (enc1_layers > teacher_cfg.n_layers or enc2_layers > teacher_cfg.n_layers or
        dec2_layers > teacher_cfg.n_layers or dec1_layers > teacher_cfg.n_layers)
    {
        return error.InsufficientTeacherLayers;
    }

    var cfg = try PhotonConfig.initLevels(&.{ c1, c2 }, &.{ r1, r2 }, .{
        .vocab_size = teacher_cfg.vocab_size,
        .d_0_enc = teacher_cfg.d_model / c1,
        .d_model = teacher_cfg.d_model,
        .d_ff = teacher_cfg.d_ff,
        .n_heads = teacher_cfg.n_heads,
        .n_kv_heads = teacher_cfg.n_kv_heads,
        .head_dim = teacher_cfg.head_dim,
        .n_layers = dec1_layers,
        .rope_theta = teacher_cfg.rope_theta,
        .norm_eps = teacher_cfg.norm_eps,
        .has_qkv_bias = teacher_cfg.has_qkv_bias,
        .has_qk_norm = teacher_cfg.has_qk_norm,
        .has_attn_output_gate = teacher_cfg.attn_output_gate,
        .partial_rotary_factor = teacher_cfg.partial_rotary_factor,
        .has_gdn_layers = teacher_cfg.hasGdnLayers(),
        .linear_num_key_heads = teacher_cfg.linear_num_key_heads,
        .linear_num_value_heads = teacher_cfg.linear_num_value_heads,
        .linear_key_head_dim = teacher_cfg.linear_key_head_dim,
        .linear_value_head_dim = teacher_cfg.linear_value_head_dim,
        .linear_conv_kernel_dim = teacher_cfg.linear_conv_kernel_dim,
        .level1_chunker_type = level1_chunker_type,
        .chunker_type = .rmsnorm_linear,
        .start_latent_mode = .learned,
        .use_stride_rope = use_stride_rope,
    });
    cfg.enc_layers[0] = enc1_layers;
    cfg.enc_layers[1] = enc2_layers;
    cfg.dec_layers[0] = dec1_layers;
    cfg.dec_layers[1] = dec2_layers;
    try cfg.validate();
    return cfg;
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
    /// Teacher-to-PHOTON layer mapping strategy.
    layer_map_mode: LayerMapMode = .sequential,
    /// Optional explicit precomputed layer mapping (takes precedence over `layer_map_mode`).
    explicit_mapping: ?LayerMapping = null,
    /// When true, initializes `conv[1]` with `W = 0, b = [dec_embed(bos_token_id); R_1]` (Zero-Shock BOS-sink).
    bos_sink_conv1: bool = false,
    /// BOS token ID used when `bos_sink_conv1 == true`.
    bos_token_id: u32 = 0,
};

pub const LayerMapping = struct {
    num_levels: usize = 2,
    mode: LayerMapMode = .sequential,
    enc1_start: usize = 0,
    enc2_start: usize = 0,
    dec2_start: usize = 0,
    dec1_start: usize = 0,
    layers_per_stack: usize,
    enc1_count: usize = 0,
    enc2_count: usize = 0,
    dec2_count: usize = 0,
    dec1_count: usize = 0,
    enc1_layers: [MAX_STACK_LAYERS]usize = @splat(0),
    enc2_layers: [MAX_STACK_LAYERS]usize = @splat(0),
    dec2_layers: [MAX_STACK_LAYERS]usize = @splat(0),
    dec1_layers: [MAX_STACK_LAYERS]usize = @splat(0),
    /// Optional LaCo merge partner for each `dec[1]` layer (when set, delta-merges partner into `dec1_layers[i]`).
    dec1_merge_partner: [MAX_STACK_LAYERS]?usize = @splat(null),

    pub fn enc1Len(self: LayerMapping) usize {
        return if (self.enc1_count > 0) self.enc1_count else self.layers_per_stack;
    }

    pub fn enc2Len(self: LayerMapping) usize {
        if (self.num_levels < 2) return 0;
        return if (self.enc2_count > 0) self.enc2_count else self.layers_per_stack;
    }

    pub fn dec2Len(self: LayerMapping) usize {
        if (self.num_levels < 2) return 0;
        return if (self.dec2_count > 0) self.dec2_count else self.layers_per_stack;
    }

    pub fn dec1Len(self: LayerMapping) usize {
        return if (self.dec1_count > 0) self.dec1_count else self.layers_per_stack;
    }

    pub fn droppedLayers(self: LayerMapping, teacher_layers: usize) usize {
        if (self.mode == .asymmetric or self.mode == .full_dec1) {
            // Count unique teacher layers unused across all stacks.
            var used: [128]bool = @splat(false);
            const cap: usize = @min(teacher_layers, used.len);
            for (self.enc1_layers[0..self.enc1Len()]) |li| {
                if (li < cap) used[li] = true;
            }
            for (self.dec1_layers[0..self.dec1Len()]) |li| {
                if (li < cap) used[li] = true;
            }
            if (self.num_levels >= 2) {
                for (self.enc2_layers[0..self.enc2Len()]) |li| {
                    if (li < cap) used[li] = true;
                }
                for (self.dec2_layers[0..self.dec2Len()]) |li| {
                    if (li < cap) used[li] = true;
                }
            }
            var unused: usize = 0;
            for (0..cap) |li| {
                if (!used[li]) unused += 1;
            }
            return unused;
        }
        return teacher_layers - 2 * self.num_levels * self.layers_per_stack;
    }

    pub fn topEncoderTeacherLayer(self: LayerMapping) usize {
        return if (self.num_levels == 1)
            self.enc1_layers[self.enc1Len() - 1]
        else
            self.enc2_layers[self.enc2Len() - 1];
    }

    pub fn enc1LastTeacherLayer(self: LayerMapping) usize {
        return self.enc1_layers[self.enc1Len() - 1];
    }

    pub fn enc2LastTeacherLayer(self: LayerMapping) usize {
        return self.enc2_layers[self.enc2Len() - 1];
    }

    pub fn dec2LastTeacherLayer(self: LayerMapping) usize {
        return self.dec2_layers[self.dec2Len() - 1];
    }

    pub fn enc1Slice(self: *const LayerMapping) []const usize {
        return self.enc1_layers[0..self.enc1Len()];
    }

    pub fn enc2Slice(self: *const LayerMapping) []const usize {
        return self.enc2_layers[0..self.enc2Len()];
    }

    pub fn dec2Slice(self: *const LayerMapping) []const usize {
        return self.dec2_layers[0..self.dec2Len()];
    }

    pub fn dec1Slice(self: *const LayerMapping) []const usize {
        return self.dec1_layers[0..self.dec1Len()];
    }
};

/// Exact zero-shock `full-dec1` mapping: `dec[1] = 0..N-1` (all teacher layers!),
/// `enc[1]` from early layers, `enc[2]` from middle layers, `dec[2]` from late-mid layers.
pub fn computeFullDec1LayerMapping(
    teacher_layers: usize,
    enc1_count: usize,
    enc2_count: usize,
    dec2_count: usize,
) InitError!LayerMapping {
    if (teacher_layers == 0 or teacher_layers > MAX_STACK_LAYERS) return error.InsufficientTeacherLayers;
    if (enc1_count == 0 or enc2_count == 0 or dec2_count == 0) return error.InsufficientTeacherLayers;
    if (enc1_count > teacher_layers or enc2_count > teacher_layers or dec2_count > teacher_layers) {
        return error.InsufficientTeacherLayers;
    }

    var m = LayerMapping{
        .num_levels = 2,
        .mode = .full_dec1,
        .layers_per_stack = teacher_layers,
        .enc1_count = enc1_count,
        .enc2_count = enc2_count,
        .dec2_count = dec2_count,
        .dec1_count = teacher_layers,
    };
    for (0..teacher_layers) |i| m.dec1_layers[i] = i;

    m.enc1_start = 0;
    for (0..enc1_count) |i| m.enc1_layers[i] = i;

    const mid_start = if (teacher_layers > enc2_count) (teacher_layers - enc2_count) / 2 else 0;
    m.enc2_start = mid_start;
    for (0..enc2_count) |i| m.enc2_layers[i] = mid_start + i;

    const d2_start = if (teacher_layers > dec2_count + 1) teacher_layers - dec2_count - 1 else 0;
    m.dec2_start = d2_start;
    for (0..dec2_count) |i| m.dec2_layers[i] = d2_start + i;
    return m;
}

/// Computes an asymmetric `L=2` teacher-to-PHOTON layer mapping.
/// - When `bi_scores` is provided (`len == teacher_layers`), selects `dec1_count` layers for `dec[1]`
///   by always protecting the first 2 and last 2 teacher layers and keeping the highest Block Influence
///   (`BI_i`) interior layers in ascending order. Otherwise uses an early+late U-Net split.
/// - When `retrieval_scores` is provided (`len == teacher_layers`), selects `enc2_count` layers for
///   `enc[2]` by keeping the highest retrieval-head scoring layers in ascending order. Otherwise picks
///   interior mid-depth layers.
pub fn computeAsymmetricLayerMapping(
    teacher_layers: usize,
    enc1_count: usize,
    enc2_count: usize,
    dec2_count: usize,
    dec1_count: usize,
    bi_scores: ?[]const f64,
    retrieval_scores: ?[]const f64,
) InitError!LayerMapping {
    if (teacher_layers == 0 or teacher_layers > MAX_STACK_LAYERS) return error.InsufficientTeacherLayers;
    if (enc1_count == 0 or enc2_count == 0 or dec2_count == 0 or dec1_count == 0) return error.InsufficientTeacherLayers;
    if (enc1_count > teacher_layers or enc2_count > teacher_layers or
        dec2_count > teacher_layers or dec1_count > teacher_layers)
    {
        return error.InsufficientTeacherLayers;
    }

    var m = LayerMapping{
        .num_levels = 2,
        .mode = .asymmetric,
        .layers_per_stack = dec1_count,
        .enc1_count = enc1_count,
        .enc2_count = enc2_count,
        .dec2_count = dec2_count,
        .dec1_count = dec1_count,
    };

    // 1. `dec[1]` selection: protect early/late layers + highest-BI interior layers
    if (dec1_count == teacher_layers) {
        for (0..teacher_layers) |i| m.dec1_layers[i] = i;
    } else if (bi_scores) |bi| {
        if (bi.len != teacher_layers) return error.InsufficientTeacherLayers;
        var selected: [MAX_STACK_LAYERS]bool = @splat(false);
        var sel_cnt: usize = 0;

        // Protect first 2 and last 2 layers (if budget allows)
        const protect_early: usize = @min(@as(usize, 2), @min(dec1_count, teacher_layers));
        for (0..protect_early) |i| {
            selected[i] = true;
            sel_cnt += 1;
        }
        const protect_late: usize = @min(@as(usize, 2), dec1_count - sel_cnt);
        for (0..protect_late) |k| {
            const idx = teacher_layers - 1 - k;
            if (!selected[idx]) {
                selected[idx] = true;
                sel_cnt += 1;
            }
        }
        // Greedily pick highest-BI remaining layers
        while (sel_cnt < dec1_count) {
            var best_idx: usize = 0;
            var best_val: f64 = -1.0e30;
            for (0..teacher_layers) |i| {
                if (selected[i]) continue;
                if (bi[i] > best_val) {
                    best_val = bi[i];
                    best_idx = i;
                }
            }
            selected[best_idx] = true;
            sel_cnt += 1;
        }
        var out_i: usize = 0;
        for (0..teacher_layers) |i| {
            if (selected[i]) {
                m.dec1_layers[out_i] = i;
                out_i += 1;
            }
        }
    } else {
        // Analytic default without BI scores: keep early ~35% + late ~65% (preserves layer 0 & final layers)
        const early = @max(@as(usize, 1), dec1_count / 3);
        const late = dec1_count - early;
        for (0..early) |i| m.dec1_layers[i] = i;
        for (0..late) |i| m.dec1_layers[early + i] = teacher_layers - late + i;
    }
    m.dec1_start = m.dec1_layers[0];

    // 2. `enc[1]` selection: early layers (`0..enc1_count-1`)
    m.enc1_start = 0;
    for (0..enc1_count) |i| m.enc1_layers[i] = i;

    // 3. `enc[2]` selection: highest retrieval-head scoring layers (or mid-depth block)
    if (retrieval_scores) |rs| {
        if (rs.len != teacher_layers) return error.InsufficientTeacherLayers;
        var selected: [MAX_STACK_LAYERS]bool = @splat(false);
        for (0..enc2_count) |_| {
            var best_idx: usize = 0;
            var best_val: f64 = -1.0e30;
            for (0..teacher_layers) |i| {
                if (selected[i]) continue;
                if (rs[i] > best_val) {
                    best_val = rs[i];
                    best_idx = i;
                }
            }
            selected[best_idx] = true;
        }
        var out_i: usize = 0;
        for (0..teacher_layers) |i| {
            if (selected[i]) {
                m.enc2_layers[out_i] = i;
                out_i += 1;
            }
        }
        m.enc2_start = m.enc2_layers[0];
    } else {
        const mid_start = if (teacher_layers > enc2_count) (teacher_layers / 3) else 0;
        const clamped_start = @min(mid_start, teacher_layers - enc2_count);
        m.enc2_start = clamped_start;
        for (0..enc2_count) |i| m.enc2_layers[i] = clamped_start + i;
    }

    // 4. `dec[2]` selection: mid-late bridge layers
    const d2_start = if (teacher_layers > dec2_count)
        @min((teacher_layers * 2) / 3, teacher_layers - dec2_count)
    else
        0;
    m.dec2_start = d2_start;
    for (0..dec2_count) |i| m.dec2_layers[i] = d2_start + i;

    return m;
}

/// Macro-block-aware asymmetric `L=2` teacher-to-PHOTON layer mapping for heterogeneous GDN+Full
/// teachers (e.g. Qwen3.8-27B `64L = 16` macro-blocks of `[GDN, GDN, GDN, Full]`).
/// Assigns whole macro-blocks to `enc[1]`, `enc[2]` (preferring highest retrieval-head full-attention
/// macro-blocks when `retrieval_scores` is provided), `dec[2]`, and `dec[1]`, preserving exact
/// ascending macro-block order inside every stack and zero dropped layers when budgets partition `B`.
pub fn computeHeterogeneousAsymmetricLayerMapping(
    teacher_cfg: TeacherConfig,
    enc1_count: usize,
    enc2_count: usize,
    dec2_count: usize,
    dec1_count: usize,
    bi_scores: ?[]const f64,
    retrieval_scores: ?[]const f64,
) InitError!LayerMapping {
    const teacher_layers = teacher_cfg.n_layers;
    if (teacher_layers == 0 or teacher_layers > MAX_STACK_LAYERS) return error.InsufficientTeacherLayers;
    if (enc1_count == 0 or enc2_count == 0 or dec2_count == 0 or dec1_count == 0) return error.InsufficientTeacherLayers;
    if (enc1_count > teacher_layers or enc2_count > teacher_layers or
        dec2_count > teacher_layers or dec1_count > teacher_layers)
    {
        return error.InsufficientTeacherLayers;
    }

    const interval: usize = if (teacher_cfg.full_attention_interval > 0) teacher_cfg.full_attention_interval else 4;
    if (!teacher_cfg.hasGdnLayers() or
        (teacher_layers % interval) != 0 or
        (enc1_count % interval) != 0 or
        (enc2_count % interval) != 0 or
        (dec2_count % interval) != 0 or
        (dec1_count % interval) != 0)
    {
        return computeAsymmetricLayerMapping(teacher_layers, enc1_count, enc2_count, dec2_count, dec1_count, bi_scores, retrieval_scores);
    }

    const num_blocks = teacher_layers / interval;
    const e1_b = enc1_count / interval;
    const e2_b = enc2_count / interval;
    const d2_b = dec2_count / interval;
    const d1_b = dec1_count / interval;

    var block_bi: [MAX_STACK_LAYERS]f64 = @splat(0.0);
    var block_ret: [MAX_STACK_LAYERS]f64 = @splat(0.0);
    if (bi_scores) |bi| {
        if (bi.len != teacher_layers) return error.InsufficientTeacherLayers;
        for (0..num_blocks) |b| {
            var acc: f64 = 0.0;
            for (0..interval) |k| acc += bi[b * interval + k];
            block_bi[b] = acc / @as(f64, @floatFromInt(interval));
        }
    }
    if (retrieval_scores) |rs| {
        if (rs.len != teacher_layers) return error.InsufficientTeacherLayers;
        for (0..num_blocks) |b| {
            var best: f64 = -1.0e30;
            var found_full = false;
            for (0..interval) |k| {
                const li = b * interval + k;
                if (!teacher_cfg.layerIsGdn(li)) {
                    if (rs[li] > best) best = rs[li];
                    found_full = true;
                }
            }
            block_ret[b] = if (found_full) best else rs[b * interval + interval - 1];
        }
    }

    var enc1_sel: [MAX_STACK_LAYERS]bool = @splat(false);
    var enc2_sel: [MAX_STACK_LAYERS]bool = @splat(false);
    var dec2_sel: [MAX_STACK_LAYERS]bool = @splat(false);
    var dec1_sel: [MAX_STACK_LAYERS]bool = @splat(false);

    if (e1_b + e2_b + d2_b + d1_b == num_blocks) {
        var taken: [MAX_STACK_LAYERS]bool = @splat(false);

        var d1_assigned: usize = 0;
        if (d1_b >= 1) {
            dec1_sel[0] = true;
            taken[0] = true;
            d1_assigned += 1;
        }
        if (d1_b >= 2 and num_blocks > 1) {
            dec1_sel[num_blocks - 1] = true;
            taken[num_blocks - 1] = true;
            d1_assigned += 1;
        }

        var e1_done: usize = 0;
        for (0..num_blocks) |b| {
            if (e1_done >= e1_b) break;
            if (!taken[b]) {
                enc1_sel[b] = true;
                taken[b] = true;
                e1_done += 1;
            }
        }

        if (retrieval_scores != null) {
            for (0..e2_b) |_| {
                var best_b: usize = 0;
                var best_v: f64 = -1.0e30;
                for (0..num_blocks) |b| {
                    if (taken[b]) continue;
                    if (block_ret[b] > best_v) {
                        best_v = block_ret[b];
                        best_b = b;
                    }
                }
                enc2_sel[best_b] = true;
                taken[best_b] = true;
            }
        } else {
            const target_start = @min(num_blocks / 3, num_blocks - e2_b);
            var e2_done: usize = 0;
            for (target_start..num_blocks) |b| {
                if (e2_done >= e2_b) break;
                if (!taken[b]) {
                    enc2_sel[b] = true;
                    taken[b] = true;
                    e2_done += 1;
                }
            }
            for (0..num_blocks) |b| {
                if (e2_done >= e2_b) break;
                if (!taken[b]) {
                    enc2_sel[b] = true;
                    taken[b] = true;
                    e2_done += 1;
                }
            }
        }

        if (bi_scores != null) {
            for (0..d2_b) |_| {
                var best_b: usize = 0;
                var min_bi: f64 = 1.0e30;
                for (0..num_blocks) |b| {
                    if (taken[b]) continue;
                    if (block_bi[b] < min_bi) {
                        min_bi = block_bi[b];
                        best_b = b;
                    }
                }
                dec2_sel[best_b] = true;
                taken[best_b] = true;
            }
        } else {
            const d2_target = @min((num_blocks * 2) / 3, num_blocks - d2_b);
            var d2_done: usize = 0;
            for (d2_target..num_blocks) |b| {
                if (d2_done >= d2_b) break;
                if (!taken[b]) {
                    dec2_sel[b] = true;
                    taken[b] = true;
                    d2_done += 1;
                }
            }
            for (0..num_blocks) |b| {
                if (d2_done >= d2_b) break;
                if (!taken[b]) {
                    dec2_sel[b] = true;
                    taken[b] = true;
                    d2_done += 1;
                }
            }
        }

        for (0..num_blocks) |b| {
            if (!taken[b]) {
                dec1_sel[b] = true;
                taken[b] = true;
                d1_assigned += 1;
            }
        }
        std.debug.assert(d1_assigned == d1_b);
    } else {
        if (d1_b == num_blocks) {
            for (0..num_blocks) |b| dec1_sel[b] = true;
        } else if (bi_scores != null) {
            var d1_cnt: usize = 0;
            dec1_sel[0] = true;
            d1_cnt += 1;
            if (d1_cnt < d1_b and num_blocks > 1) {
                dec1_sel[num_blocks - 1] = true;
                d1_cnt += 1;
            }
            while (d1_cnt < d1_b) {
                var best_b: usize = 0;
                var best_v: f64 = -1.0e30;
                for (0..num_blocks) |b| {
                    if (dec1_sel[b]) continue;
                    if (block_bi[b] > best_v) {
                        best_v = block_bi[b];
                        best_b = b;
                    }
                }
                dec1_sel[best_b] = true;
                d1_cnt += 1;
            }
        } else {
            const early_b = @max(@as(usize, 1), d1_b / 3);
            const late_b = d1_b - early_b;
            for (0..early_b) |b| dec1_sel[b] = true;
            for (0..late_b) |k| dec1_sel[num_blocks - late_b + k] = true;
        }

        for (0..e1_b) |b| enc1_sel[b] = true;

        if (retrieval_scores != null) {
            for (0..e2_b) |_| {
                var best_b: usize = 0;
                var best_v: f64 = -1.0e30;
                for (0..num_blocks) |b| {
                    if (enc2_sel[b]) continue;
                    if (block_ret[b] > best_v) {
                        best_v = block_ret[b];
                        best_b = b;
                    }
                }
                enc2_sel[best_b] = true;
            }
        } else {
            const e2_start = @min(num_blocks / 3, num_blocks - e2_b);
            for (0..e2_b) |k| enc2_sel[e2_start + k] = true;
        }

        const d2_start = @min((num_blocks * 2) / 3, num_blocks - d2_b);
        for (0..d2_b) |k| dec2_sel[d2_start + k] = true;
    }

    var m = LayerMapping{
        .num_levels = 2,
        .mode = .asymmetric,
        .layers_per_stack = dec1_count,
        .enc1_count = enc1_count,
        .enc2_count = enc2_count,
        .dec2_count = dec2_count,
        .dec1_count = dec1_count,
    };

    var out_i: usize = 0;
    for (0..num_blocks) |b| {
        if (!enc1_sel[b]) continue;
        for (0..interval) |k| {
            m.enc1_layers[out_i] = b * interval + k;
            out_i += 1;
        }
    }
    m.enc1_start = m.enc1_layers[0];

    out_i = 0;
    for (0..num_blocks) |b| {
        if (!enc2_sel[b]) continue;
        for (0..interval) |k| {
            m.enc2_layers[out_i] = b * interval + k;
            out_i += 1;
        }
    }
    m.enc2_start = m.enc2_layers[0];

    out_i = 0;
    for (0..num_blocks) |b| {
        if (!dec2_sel[b]) continue;
        for (0..interval) |k| {
            m.dec2_layers[out_i] = b * interval + k;
            out_i += 1;
        }
    }
    m.dec2_start = m.dec2_layers[0];

    out_i = 0;
    for (0..num_blocks) |b| {
        if (!dec1_sel[b]) continue;
        for (0..interval) |k| {
            m.dec1_layers[out_i] = b * interval + k;
            out_i += 1;
        }
    }
    m.dec1_start = m.dec1_layers[0];

    return m;
}

/// Canonical symmetric teacher-layer partition for `L=2` uniform-stack PHOTON:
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
        .enc1_count = layers_per_stack,
        .enc2_count = if (num_levels >= 2) layers_per_stack else 0,
        .dec2_count = if (num_levels >= 2) layers_per_stack else 0,
        .dec1_count = layers_per_stack,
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
        .asymmetric => {
            const defaults = defaultAsymmetricCounts(teacher_layers);
            return computeAsymmetricLayerMapping(teacher_layers, defaults[0], defaults[1], defaults[2], defaults[3], null, null);
        },
        .full_dec1 => {
            return computeFullDec1LayerMapping(teacher_layers, 1, 1, 1);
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
    if (src.layer_kind != dst.layer_kind) return error.IncompatibleDimensions;
    try copyHostTensor(&src.attn_norm, &dst.attn_norm);
    if (src.layer_kind == .linear_attention) {
        const sg = &(src.gdn orelse return error.IncompatibleDimensions);
        const dg = &(dst.gdn orelse return error.IncompatibleDimensions);
        try copyHostTensor(&sg.in_proj_qkv, &dg.in_proj_qkv);
        try copyHostTensor(&sg.in_proj_z, &dg.in_proj_z);
        try copyHostTensor(&sg.in_proj_b, &dg.in_proj_b);
        try copyHostTensor(&sg.in_proj_a, &dg.in_proj_a);
        try copyHostTensor(&sg.conv1d_weight, &dg.conv1d_weight);
        try copyHostTensor(&sg.a_log, &dg.a_log);
        try copyHostTensor(&sg.dt_bias, &dg.dt_bias);
        try copyHostTensor(&sg.norm_weight, &dg.norm_weight);
        try copyHostTensor(&sg.out_proj, &dg.out_proj);
    } else {
        try copyHostTensor(&src.w_q, &dst.w_q);
        try copyHostTensor(&src.w_k, &dst.w_k);
        try copyHostTensor(&src.w_v, &dst.w_v);
        try copyHostTensor(&src.w_o, &dst.w_o);
        if (src.q_bias) |*sb| {
            if (dst.q_bias) |*db| try copyHostTensor(sb, db) else return error.IncompatibleDimensions;
        } else if (dst.q_bias != null) {
            return error.IncompatibleDimensions;
        }
        if (src.k_bias) |*sb| {
            if (dst.k_bias) |*db| try copyHostTensor(sb, db) else return error.IncompatibleDimensions;
        } else if (dst.k_bias != null) {
            return error.IncompatibleDimensions;
        }
        if (src.v_bias) |*sb| {
            if (dst.v_bias) |*db| try copyHostTensor(sb, db) else return error.IncompatibleDimensions;
        } else if (dst.v_bias != null) {
            return error.IncompatibleDimensions;
        }
        if (src.q_norm) |*sn| {
            if (dst.q_norm) |*dn| try copyHostTensor(sn, dn) else return error.IncompatibleDimensions;
        } else if (dst.q_norm != null) {
            return error.IncompatibleDimensions;
        }
        if (src.k_norm) |*sn| {
            if (dst.k_norm) |*dn| try copyHostTensor(sn, dn) else return error.IncompatibleDimensions;
        } else if (dst.k_norm != null) {
            return error.IncompatibleDimensions;
        }
    }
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
    const n_threads: usize = @max(1, @min(num_threads, @min(16, (vocab_size + 255) / 256)));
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

            var row_buf: [4096]f32 = undefined;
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
/// `RMS(enc_embed) == RMS(E_teacher)`.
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

/// Zero-Shock BOS-Sink initialization for `conv[1]`:
/// Sets `conv[1].weight = 0` and `conv[1].bias[r * D .. (r + 1) * D] = dec_embed[bos_token_id]`
/// for every prefix slot `r in 0..R_1`, so `dec[1]`'s Region-1 prefix behaves identically to
/// the teacher's native BOS attention sink at step 0 without stealing softmax mass.
pub fn initConv1BosSink(weights: *PhotonWeights, bos_token_id: u32) Error!void {
    const cfg = &weights.config;
    const d = cfg.d0Dec();
    const r1 = cfg.prefix_lens[0];
    if (bos_token_id >= cfg.vocab_size) return error.IncompatibleDimensions;

    const dec_emb = try weights.dec_embed.asSliceConst(f32);
    const bos_vec = dec_emb[@as(usize, bos_token_id) * d ..][0..d];
    const conv_w = try weights.levels[0].converter.weight.asSliceMut(f32);
    const conv_b = try weights.levels[0].converter.bias.asSliceMut(f32);
    @memset(conv_w, 0.0);
    for (0..r1) |r| {
        @memcpy(conv_b[r * d ..][0..d], bos_vec);
    }
}

/// Initializes a complete `L=1` or `L=2` PHOTON model from a dense `LlamaForCausalLM` teacher
/// (supporting `sequential`, `unet`, `asymmetric`, and `full-dec1` layer maps):
/// - Copies teacher layers into `enc[1..L]` and `dec[1..L]` (propagating NoPE masks).
/// - Clones `dec[1].final_norm` from teacher `model.norm`, sets intermediate stack `final_norm = 1.0`.
/// - Clones `dec_embed` and untied `lm_head` from teacher `embed_tokens`.
/// - Initializes `enc_embed` via truncated SVD (or random normal ablation), mean-pool chunkers,
///   near-identity split or BOS-sink `conv[1]`, and non-zero `start_latent`.
/// - Sets `is_synthetic_fixture = false` (real converted weights).
pub fn initPhotonFromTeacher(
    allocator: std.mem.Allocator,
    t_weights: *const TeacherWeights,
    target_cfg_in: PhotonConfig,
    opts: InitOptions,
) Error!PhotonWeights {
    var target_cfg = target_cfg_in;
    try target_cfg.validate();
    if (target_cfg.num_levels != 1 and target_cfg.num_levels != 2) return error.UnsupportedHierarchyDepth;

    const t_cfg = &t_weights.config;
    if (target_cfg.vocab_size != t_cfg.vocab_size or
        target_cfg.d_model != t_cfg.d_model or
        target_cfg.d_ff != t_cfg.d_ff or
        target_cfg.n_heads != t_cfg.n_heads or
        target_cfg.n_kv_heads != t_cfg.n_kv_heads or
        target_cfg.head_dim != t_cfg.head_dim or
        target_cfg.has_qkv_bias != t_cfg.has_qkv_bias or
        target_cfg.has_qk_norm != t_cfg.has_qk_norm)
    {
        return error.IncompatibleDimensions;
    }

    const mapping: LayerMapping = if (opts.explicit_mapping) |em|
        em
    else if (opts.layer_map_mode == .full_dec1)
        try computeFullDec1LayerMapping(t_cfg.n_layers, target_cfg.encLayersAt(0), if (target_cfg.num_levels >= 2) target_cfg.encLayersAt(1) else 1, if (target_cfg.num_levels >= 2) target_cfg.decLayersAt(1) else 1)
    else if (opts.layer_map_mode == .asymmetric or !target_cfg.isUniformLayers())
        try computeAsymmetricLayerMapping(
            t_cfg.n_layers,
            target_cfg.encLayersAt(0),
            if (target_cfg.num_levels >= 2) target_cfg.encLayersAt(1) else 1,
            if (target_cfg.num_levels >= 2) target_cfg.decLayersAt(1) else 1,
            target_cfg.decLayersAt(0),
            null,
            null,
        )
    else
        try computeLayerMappingWithMode(
            t_cfg.n_layers,
            target_cfg.n_layers,
            target_cfg.num_levels,
            opts.layer_map_mode,
        );

    applyTeacherHeteroMasksToConfig(t_cfg.*, &mapping, &target_cfg);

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

    // 2. Partitioned Backbone Transformer Stacks (supports asymmetric per-stack layer counts)
    for (mapping.enc1Slice(), 0..) |t_li, i| {
        try copyTransformerLayer(&t_weights.layers[t_li], &w.levels[0].encoder.layers[i]);
    }
    for (mapping.dec1Slice(), 0..) |t_li, i| {
        try copyTransformerLayer(&t_weights.layers[t_li], &w.levels[0].decoder.layers[i]);
    }
    @memset(try w.levels[0].encoder.final_norm.asSliceMut(f32), 1.0);
    try copyHostTensor(&t_weights.final_norm, &w.levels[0].decoder.final_norm);

    if (target_cfg.num_levels >= 2) {
        for (mapping.enc2Slice(), 0..) |t_li, i| {
            try copyTransformerLayer(&t_weights.layers[t_li], &w.levels[1].encoder.layers[i]);
        }
        for (mapping.dec2Slice(), 0..) |t_li, i| {
            try copyTransformerLayer(&t_weights.layers[t_li], &w.levels[1].decoder.layers[i]);
        }
        @memset(try w.levels[1].encoder.final_norm.asSliceMut(f32), 1.0);
        @memset(try w.levels[1].decoder.final_norm.asSliceMut(f32), 1.0);
    }

    // 3. Context Chunkers (mean-pool / near-identity init for any non-concat chunker at levels 0..L-1)
    for (0..target_cfg.num_levels) |lvl| {
        const c_l = target_cfg.chunk_sizes[lvl];
        const d_in = target_cfg.chunkerInputDim(lvl);
        const flat_in = c_l * d_in;
        switch (w.levels[lvl].chunker) {
            .concat => {},
            .rmsnorm_linear => |*cw| {
                @memset(try cw.norm_weight.asSliceMut(f32), 1.0);
                const proj_w = try cw.proj_weight.asSliceMut(f32);
                for (proj_w) |*v| v.* = rng.nextNormal(0.005);
                if (d_in == d) {
                    const inv_c: f32 = 1.0 / @as(f32, @floatFromInt(c_l));
                    for (0..d) |out_i| {
                        for (0..c_l) |slot| proj_w[out_i * flat_in + slot * d + out_i] += inv_c;
                    }
                } else if (flat_in == d) {
                    for (0..d) |out_i| proj_w[out_i * flat_in + out_i] += 1.0;
                }
                @memset(try cw.proj_bias.asSliceMut(f32), 0.0);
            },
            .linear => |*cw| {
                const proj_w = try cw.proj_weight.asSliceMut(f32);
                for (proj_w) |*v| v.* = rng.nextNormal(0.005);
                if (d_in == d) {
                    const inv_c: f32 = 1.0 / @as(f32, @floatFromInt(c_l));
                    for (0..d) |out_i| {
                        for (0..c_l) |slot| proj_w[out_i * flat_in + slot * d + out_i] += inv_c;
                    }
                } else if (flat_in == d) {
                    for (0..d) |out_i| proj_w[out_i * flat_in + out_i] += 1.0;
                }
                @memset(try cw.proj_bias.asSliceMut(f32), 0.0);
            },
            .pos_linear => |*cw| {
                @memset(try cw.pos_emb.asSliceMut(f32), 0.0);
                const proj_w = try cw.proj_weight.asSliceMut(f32);
                for (proj_w) |*v| v.* = rng.nextNormal(0.005);
                if (d_in == d) {
                    const inv_c: f32 = 1.0 / @as(f32, @floatFromInt(c_l));
                    for (0..d) |out_i| {
                        for (0..c_l) |slot| proj_w[out_i * flat_in + slot * d + out_i] += inv_c;
                    }
                } else if (flat_in == d) {
                    for (0..d) |out_i| proj_w[out_i * flat_in + out_i] += 1.0;
                }
                @memset(try cw.proj_bias.asSliceMut(f32), 0.0);
            },
        }
    }

    // 4. Context Converters `conv[1..L]` (near-identity split init, or Zero-Shock BOS-sink for conv[1])
    for (0..target_cfg.num_levels) |lvl| {
        if (lvl == 0 and opts.bos_sink_conv1) {
            try initConv1BosSink(&w, opts.bos_token_id);
            continue;
        }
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

    // 6. Lightning Indexer projections (Normal(0, 1/sqrt(D)); w_head already 1/H_idx)
    {
        const std_idx: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(d)));
        for (try w.indexer_w_q.asSliceMut(f32)) |*v| v.* = rng.nextNormal(std_idx);
        for (try w.indexer_w_k.asSliceMut(f32)) |*v| v.* = rng.nextNormal(std_idx);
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
/// writes atomically to `<out_dir>/<filename>`, and returns exact byte size, param count, and SHA-256 digest.
pub fn exportConvertedCheckpointFile(
    allocator: std.mem.Allocator,
    io: std.Io,
    weights: *const PhotonWeights,
    out_dir: []const u8,
    filename: []const u8,
    provenance_seed: u64,
    max_seq_len: u32,
) (Error || std.Io.Dir.OpenError || std.Io.Dir.CreateDirPathError || model.WriteFileChunkedError)!ExportSummary {
    return exportConvertedCheckpointFileEx(allocator, io, weights, out_dir, filename, provenance_seed, max_seq_len, false);
}

/// Same as `exportConvertedCheckpointFile` with optional on-disk `hint8_b256` packing (`FLAG_HAS_HINT8_WEIGHTS`).
pub fn exportConvertedCheckpointFileEx(
    allocator: std.mem.Allocator,
    io: std.Io,
    weights: *const PhotonWeights,
    out_dir: []const u8,
    filename: []const u8,
    provenance_seed: u64,
    max_seq_len: u32,
    quantize_hint8: bool,
) (Error || std.Io.Dir.OpenError || std.Io.Dir.CreateDirPathError || model.WriteFileChunkedError)!ExportSummary {
    return exportConvertedCheckpointFileWithFormat(
        allocator,
        io,
        weights,
        out_dir,
        filename,
        provenance_seed,
        max_seq_len,
        quantize_hint8,
        .b256,
    );
}

/// Same as `exportConvertedCheckpointFileEx` with selectable HINT8 format (`hint8_b256` vs `hint8_pc`).
pub fn exportConvertedCheckpointFileWithFormat(
    allocator: std.mem.Allocator,
    io: std.Io,
    weights: *const PhotonWeights,
    out_dir: []const u8,
    filename: []const u8,
    provenance_seed: u64,
    max_seq_len: u32,
    quantize_hint8: bool,
    hint8_format: generation.weights_io.Hint8Format,
) (Error || std.Io.Dir.OpenError || std.Io.Dir.CreateDirPathError || model.WriteFileChunkedError)!ExportSummary {
    const bytes = try generation.saveWeightsToBytes(allocator, weights, .{
        .provenance_seed = provenance_seed,
        .max_seq_len = max_seq_len,
        .quantize_hint8 = quantize_hint8,
        .hint8_format = hint8_format,
    });
    defer allocator.free(bytes);

    var reader = try model.CheckpointReader.openBorrowed(allocator, bytes);
    defer reader.deinit();

    try std.Io.Dir.cwd().createDirPath(io, out_dir);
    var dir = try std.Io.Dir.cwd().openDir(io, out_dir, .{});
    defer dir.close(io);
    try model.writeFileChunked(dir, io, filename, bytes);

    return .{
        .byte_size = bytes.len,
        .total_params = reader.totalParameters(),
        .sha256 = reader.sha256(),
        .is_synthetic_fixture = reader.provenance().is_synthetic_fixture,
    };
}

/// Checks whether a loaded PHOTON checkpoint configuration is structurally compatible with a
/// target configuration for `--resume` (including asymmetric per-level stack depths, per-layer
/// NoPE/GDN bitmasks, heterogeneous Qwen3.8 parameters, and Nyquist stride RoPE).
pub fn configsCompatible(loaded: PhotonConfig, target: PhotonConfig) bool {
    if (loaded.vocab_size != target.vocab_size or
        loaded.d_0_enc != target.d_0_enc or
        loaded.d_model != target.d_model or
        loaded.d0Dec() != target.d0Dec() or
        loaded.d_ff != target.d_ff or
        loaded.n_heads != target.n_heads or
        loaded.n_kv_heads != target.n_kv_heads or
        loaded.head_dim != target.head_dim or
        loaded.num_levels != target.num_levels or
        loaded.start_latent_mode != target.start_latent_mode or
        loaded.local_swa_window != target.local_swa_window or
        loaded.use_stride_rope != target.use_stride_rope)
    {
        return false;
    }
    if (loaded.lightning_indexer_dim != target.lightning_indexer_dim or
        loaded.lightning_indexer_heads != target.lightning_indexer_heads or
        loaded.has_qkv_bias != target.has_qkv_bias or
        loaded.has_qk_norm != target.has_qk_norm or
        loaded.has_attn_output_gate != target.has_attn_output_gate or
        loaded.partial_rotary_factor != target.partial_rotary_factor or
        loaded.has_gdn_layers != target.has_gdn_layers)
    {
        return false;
    }
    if (loaded.has_gdn_layers and
        (loaded.linear_num_key_heads != target.linear_num_key_heads or
            loaded.linear_num_value_heads != target.linear_num_value_heads or
            loaded.linear_key_head_dim != target.linear_key_head_dim or
            loaded.linear_value_head_dim != target.linear_value_head_dim or
            loaded.linear_conv_kernel_dim != target.linear_conv_kernel_dim))
    {
        return false;
    }
    for (0..loaded.num_levels) |lvl| {
        if (loaded.chunk_sizes[lvl] != target.chunk_sizes[lvl] or
            loaded.prefix_lens[lvl] != target.prefix_lens[lvl] or
            loaded.encLayersAt(lvl) != target.encLayersAt(lvl) or
            loaded.decLayersAt(lvl) != target.decLayersAt(lvl) or
            loaded.enc_nope_mask[lvl] != target.enc_nope_mask[lvl] or
            loaded.dec_nope_mask[lvl] != target.dec_nope_mask[lvl] or
            loaded.enc_gdn_mask[lvl] != target.enc_gdn_mask[lvl] or
            loaded.dec_gdn_mask[lvl] != target.dec_gdn_mask[lvl] or
            loaded.chunkerTypeAt(lvl) != target.chunkerTypeAt(lvl))
        {
            return false;
        }
    }
    return true;
}
