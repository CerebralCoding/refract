const std = @import("std");
const Io = std.Io;
const core = @import("../core/mod.zig");
const model = @import("../model/mod.zig");
const photon = @import("../photon/mod.zig");
const generation = @import("../generation/mod.zig");
const config_mod = @import("config.zig");
const vit_cpu = @import("vit_cpu.zig");

const HostTensor = core.HostTensor;
const SafetensorsFile = model.SafetensorsFile;
const VisionConfig = config_mod.VisionConfig;
const VisionWeights = vit_cpu.VisionWeights;
const VisionLayerWeights = vit_cpu.VisionLayerWeights;

pub const SmolVlmImportError = error{
    InvalidConfigJson,
    UnsupportedArchitecture,
    TensorShapeMismatch,
    IncompatibleLmDimensions,
    VocabShrinkNotSupported,
    CholeskyFailed,
};

pub const Error = SmolVlmImportError ||
    model.SafetensorsError ||
    model.ModelIoError ||
    generation.WeightsIoError ||
    vit_cpu.VitError ||
    config_mod.VisionConfigError ||
    photon.Error ||
    core.CoreError ||
    std.mem.Allocator.Error;

pub const ParsedSmolVlmConfig = struct {
    vision: VisionConfig,
    vocab_size: u32,
    text_hidden_size: u32,
    text_num_layers: u32,
};

pub const GraftOptions = struct {
    max_seq_len: u32 = 8192,
    provenance_seed: u64 = 0,
    spec_version: []const u8 = model.DEFAULT_SPEC_VERSION,
    num_threads: usize = 8,
};

pub const GraftReport = struct {
    base_vocab_size: u32,
    target_vocab_size: u32,
    vocab_rows_added: u32,
    vision_tensors_loaded: usize,
    vision_params: u64,
    lm_params: u64,
    total_params: u64,
    total_tensors: usize,
    output_bytes: usize,
    sha256: [model.SHA256_SIZE]u8,
    enc_embed_projection_rmse: f64,
    local_swa_window: u32 = 0,
    top_encoder_loops: u32 = 1,
    mtp_num_heads: u32 = 0,
    sparse_recall_top_k: u32 = 0,
    lightning_indexer_dim: u32 = 0,
    lightning_indexer_heads: u32 = 0,
};

pub const GraftBytesResult = struct {
    allocator: std.mem.Allocator,
    bytes: []align(model.PAYLOAD_ALIGNMENT) u8,
    report: GraftReport,

    pub fn deinit(self: *GraftBytesResult) void {
        self.allocator.free(self.bytes);
        self.bytes = &.{};
    }
};

fn jsonIntToU32(val: std.json.Value) ?u32 {
    return switch (val) {
        .integer => |n| if (n < 0) null else std.math.cast(u32, n),
        else => null,
    };
}

fn jsonFloatToF32(val: std.json.Value) ?f32 {
    return switch (val) {
        .float => |f| @floatCast(f),
        .integer => |n| @floatFromInt(n),
        else => null,
    };
}

/// Parses Apache-2.0 `HuggingFaceTB/SmolVLM-{256M,500M}-Instruct` (`Idefics3ForConditionalGeneration`)
/// `config.json` into a validated Refract `VisionConfig` + text vocab metadata.
pub fn parseSmolVlmConfigJson(
    allocator: std.mem.Allocator,
    json_bytes: []const u8,
) (SmolVlmImportError || config_mod.VisionConfigError || std.mem.Allocator.Error)!ParsedSmolVlmConfig {
    var parsed = std.json.parseFromSlice(std.json.Value, allocator, json_bytes, .{}) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return error.InvalidConfigJson,
    };
    defer parsed.deinit();

    const root = switch (parsed.value) {
        .object => |o| o,
        else => return error.InvalidConfigJson,
    };

    if (root.get("model_type")) |mt| {
        switch (mt) {
            .string => |s| {
                if (!std.mem.eql(u8, s, "idefics3")) return error.UnsupportedArchitecture;
            },
            else => return error.InvalidConfigJson,
        }
    }

    const vis_obj = switch (root.get("vision_config") orelse return error.InvalidConfigJson) {
        .object => |o| o,
        else => return error.InvalidConfigJson,
    };
    const txt_obj = switch (root.get("text_config") orelse return error.InvalidConfigJson) {
        .object => |o| o,
        else => return error.InvalidConfigJson,
    };

    const image_size = jsonIntToU32(vis_obj.get("image_size") orelse return error.InvalidConfigJson) orelse return error.InvalidConfigJson;
    const patch_size = jsonIntToU32(vis_obj.get("patch_size") orelse return error.InvalidConfigJson) orelse return error.InvalidConfigJson;
    const vision_hidden_dim = jsonIntToU32(vis_obj.get("hidden_size") orelse return error.InvalidConfigJson) orelse return error.InvalidConfigJson;
    const vision_mlp_dim = jsonIntToU32(vis_obj.get("intermediate_size") orelse return error.InvalidConfigJson) orelse return error.InvalidConfigJson;
    const vision_layers = jsonIntToU32(vis_obj.get("num_hidden_layers") orelse return error.InvalidConfigJson) orelse return error.InvalidConfigJson;
    const vision_heads = jsonIntToU32(vis_obj.get("num_attention_heads") orelse return error.InvalidConfigJson) orelse return error.InvalidConfigJson;
    const num_channels_u32 = if (vis_obj.get("num_channels")) |nc|
        jsonIntToU32(nc) orelse return error.InvalidConfigJson
    else
        3;
    if (num_channels_u32 != 3) return error.UnsupportedArchitecture;

    const norm_eps: f32 = if (vis_obj.get("layer_norm_eps")) |le|
        jsonFloatToF32(le) orelse return error.InvalidConfigJson
    else
        1e-6;

    const scale_factor = if (root.get("scale_factor")) |sf_v|
        jsonIntToU32(sf_v) orelse return error.InvalidConfigJson
    else if (txt_obj.get("pixel_shuffle_factor")) |ps_v|
        jsonIntToU32(ps_v) orelse return error.InvalidConfigJson
    else
        4;

    const image_token_id = jsonIntToU32(root.get("image_token_id") orelse return error.InvalidConfigJson) orelse return error.InvalidConfigJson;
    const text_hidden_size = jsonIntToU32(txt_obj.get("hidden_size") orelse return error.InvalidConfigJson) orelse return error.InvalidConfigJson;
    const text_num_layers = jsonIntToU32(txt_obj.get("num_hidden_layers") orelse return error.InvalidConfigJson) orelse return error.InvalidConfigJson;
    const vocab_size = if (txt_obj.get("vocab_size")) |vv|
        jsonIntToU32(vv) orelse return error.InvalidConfigJson
    else if (root.get("vocab_size")) |rv|
        jsonIntToU32(rv) orelse return error.InvalidConfigJson
    else
        return error.InvalidConfigJson;

    const vision_start_id: u32 = if (image_token_id == 49190 and vocab_size >= 49191)
        49189
    else
        config_mod.UNUSED_VISION_TOKEN_ID;

    const vis_cfg = VisionConfig{
        .vision_arch = .siglip_vit,
        .image_size = image_size,
        .patch_size = patch_size,
        .spatial_merge_size = scale_factor,
        .vision_hidden_dim = vision_hidden_dim,
        .vision_mlp_dim = vision_mlp_dim,
        .vision_layers = vision_layers,
        .vision_heads = vision_heads,
        .lm_hidden_dim = text_hidden_size,
        .projector_type = .linear_no_bias,
        .projector_hidden_dim = 0,
        .injection_level = .level_1,
        .vision_pos_mode = .learned_2d,
        .num_channels = 3,
        .image_token_id = image_token_id,
        .vision_start_token_id = vision_start_id,
        .vision_end_token_id = vision_start_id,
        .image_mean = .{ 0.5, 0.5, 0.5 },
        .image_std = .{ 0.5, 0.5, 0.5 },
        .norm_eps = norm_eps,
    };
    try vis_cfg.validate();

    return .{
        .vision = vis_cfg,
        .vocab_size = vocab_size,
        .text_hidden_size = text_hidden_size,
        .text_num_layers = text_num_layers,
    };
}

fn loadRequiredTensorF32(
    allocator: std.mem.Allocator,
    sf: *const SafetensorsFile,
    name: []const u8,
    expected_dims: []const usize,
) Error!HostTensor {
    const info = sf.findTensor(name) orelse return error.TensorNotFound;
    if (info.shape.len != expected_dims.len) return error.TensorShapeMismatch;
    for (info.shape, expected_dims) |actual, exp| {
        if (actual != exp) return error.TensorShapeMismatch;
    }
    var t = try HostTensor.allocZeroed(allocator, .f32, expected_dims);
    errdefer t.deinit();
    const dst = try t.asSliceMut(f32);
    try sf.copyTensorAsF32(name, dst);
    return t;
}

/// Loads all pretrained SigLIP Vision Transformer + 4x4 modality projector tensors
/// directly from a Hugging Face `SmolVLM` (`Idefics3ForConditionalGeneration`) `.safetensors`
/// file into `VisionWeights` (`is_synthetic_fixture = false`, FP32).
pub fn loadVisionWeightsFromSafetensors(
    allocator: std.mem.Allocator,
    sf: *const SafetensorsFile,
    cfg: VisionConfig,
) Error!VisionWeights {
    try cfg.validate();

    const d_v: usize = cfg.vision_hidden_dim;
    const d_ff: usize = cfg.vision_mlp_dim;
    const p: usize = cfg.patch_size;
    const n_p: usize = std.math.cast(usize, try cfg.numPatches()) orelse return error.IntegerOverflow;
    const proj_in: usize = std.math.cast(usize, try cfg.projectorInputDim()) orelse return error.IntegerOverflow;
    const proj_out: usize = cfg.lm_hidden_dim;

    var patch_w = try loadRequiredTensorF32(
        allocator,
        sf,
        "model.vision_model.embeddings.patch_embedding.weight",
        &.{ d_v, 3, p, p },
    );
    errdefer patch_w.deinit();

    var patch_b = try loadRequiredTensorF32(
        allocator,
        sf,
        "model.vision_model.embeddings.patch_embedding.bias",
        &.{d_v},
    );
    errdefer patch_b.deinit();

    var pos_emb = try loadRequiredTensorF32(
        allocator,
        sf,
        "model.vision_model.embeddings.position_embedding.weight",
        &.{ n_p, d_v },
    );
    errdefer pos_emb.deinit();

    const layers = try allocator.alloc(VisionLayerWeights, cfg.vision_layers);
    var built: usize = 0;
    errdefer {
        for (layers[0..built]) |*l| l.deinit();
        allocator.free(layers);
    }

    var name_buf: [160]u8 = undefined;
    for (0..cfg.vision_layers) |i| {
        var ln1_w = try loadRequiredTensorF32(allocator, sf, std.fmt.bufPrint(&name_buf, "model.vision_model.encoder.layers.{d}.layer_norm1.weight", .{i}) catch unreachable, &.{d_v});
        errdefer ln1_w.deinit();
        var ln1_b = try loadRequiredTensorF32(allocator, sf, std.fmt.bufPrint(&name_buf, "model.vision_model.encoder.layers.{d}.layer_norm1.bias", .{i}) catch unreachable, &.{d_v});
        errdefer ln1_b.deinit();
        var w_q = try loadRequiredTensorF32(allocator, sf, std.fmt.bufPrint(&name_buf, "model.vision_model.encoder.layers.{d}.self_attn.q_proj.weight", .{i}) catch unreachable, &.{ d_v, d_v });
        errdefer w_q.deinit();
        var b_q = try loadRequiredTensorF32(allocator, sf, std.fmt.bufPrint(&name_buf, "model.vision_model.encoder.layers.{d}.self_attn.q_proj.bias", .{i}) catch unreachable, &.{d_v});
        errdefer b_q.deinit();
        var w_k = try loadRequiredTensorF32(allocator, sf, std.fmt.bufPrint(&name_buf, "model.vision_model.encoder.layers.{d}.self_attn.k_proj.weight", .{i}) catch unreachable, &.{ d_v, d_v });
        errdefer w_k.deinit();
        var b_k = try loadRequiredTensorF32(allocator, sf, std.fmt.bufPrint(&name_buf, "model.vision_model.encoder.layers.{d}.self_attn.k_proj.bias", .{i}) catch unreachable, &.{d_v});
        errdefer b_k.deinit();
        var w_v = try loadRequiredTensorF32(allocator, sf, std.fmt.bufPrint(&name_buf, "model.vision_model.encoder.layers.{d}.self_attn.v_proj.weight", .{i}) catch unreachable, &.{ d_v, d_v });
        errdefer w_v.deinit();
        var b_v = try loadRequiredTensorF32(allocator, sf, std.fmt.bufPrint(&name_buf, "model.vision_model.encoder.layers.{d}.self_attn.v_proj.bias", .{i}) catch unreachable, &.{d_v});
        errdefer b_v.deinit();
        var w_o = try loadRequiredTensorF32(allocator, sf, std.fmt.bufPrint(&name_buf, "model.vision_model.encoder.layers.{d}.self_attn.out_proj.weight", .{i}) catch unreachable, &.{ d_v, d_v });
        errdefer w_o.deinit();
        var b_o = try loadRequiredTensorF32(allocator, sf, std.fmt.bufPrint(&name_buf, "model.vision_model.encoder.layers.{d}.self_attn.out_proj.bias", .{i}) catch unreachable, &.{d_v});
        errdefer b_o.deinit();
        var ln2_w = try loadRequiredTensorF32(allocator, sf, std.fmt.bufPrint(&name_buf, "model.vision_model.encoder.layers.{d}.layer_norm2.weight", .{i}) catch unreachable, &.{d_v});
        errdefer ln2_w.deinit();
        var ln2_b = try loadRequiredTensorF32(allocator, sf, std.fmt.bufPrint(&name_buf, "model.vision_model.encoder.layers.{d}.layer_norm2.bias", .{i}) catch unreachable, &.{d_v});
        errdefer ln2_b.deinit();
        var fc1_w = try loadRequiredTensorF32(allocator, sf, std.fmt.bufPrint(&name_buf, "model.vision_model.encoder.layers.{d}.mlp.fc1.weight", .{i}) catch unreachable, &.{ d_ff, d_v });
        errdefer fc1_w.deinit();
        var fc1_b = try loadRequiredTensorF32(allocator, sf, std.fmt.bufPrint(&name_buf, "model.vision_model.encoder.layers.{d}.mlp.fc1.bias", .{i}) catch unreachable, &.{d_ff});
        errdefer fc1_b.deinit();
        var fc2_w = try loadRequiredTensorF32(allocator, sf, std.fmt.bufPrint(&name_buf, "model.vision_model.encoder.layers.{d}.mlp.fc2.weight", .{i}) catch unreachable, &.{ d_v, d_ff });
        errdefer fc2_w.deinit();
        var fc2_b = try loadRequiredTensorF32(allocator, sf, std.fmt.bufPrint(&name_buf, "model.vision_model.encoder.layers.{d}.mlp.fc2.bias", .{i}) catch unreachable, &.{d_v});
        errdefer fc2_b.deinit();

        layers[i] = .{
            .ln1_weight = ln1_w,
            .ln1_bias = ln1_b,
            .w_q = w_q,
            .b_q = b_q,
            .w_k = w_k,
            .b_k = b_k,
            .w_v = w_v,
            .b_v = b_v,
            .w_o = w_o,
            .b_o = b_o,
            .ln2_weight = ln2_w,
            .ln2_bias = ln2_b,
            .fc1_weight = fc1_w,
            .fc1_bias = fc1_b,
            .fc2_weight = fc2_w,
            .fc2_bias = fc2_b,
        };
        built += 1;
    }

    var post_ln_w = try loadRequiredTensorF32(allocator, sf, "model.vision_model.post_layernorm.weight", &.{d_v});
    errdefer post_ln_w.deinit();
    var post_ln_b = try loadRequiredTensorF32(allocator, sf, "model.vision_model.post_layernorm.bias", &.{d_v});
    errdefer post_ln_b.deinit();

    if (cfg.projector_type != .linear_no_bias) return error.UnsupportedArchitecture;
    var proj_w = try loadRequiredTensorF32(
        allocator,
        sf,
        "model.connector.modality_projection.proj.weight",
        &.{ proj_out, proj_in },
    );
    errdefer proj_w.deinit();

    return .{
        .allocator = allocator,
        .config = cfg,
        .is_synthetic_fixture = false,
        .provenance_seed = 0,
        .patch_embed_weight = patch_w,
        .patch_embed_bias = patch_b,
        .pos_embed = pos_emb,
        .layers = layers,
        .post_ln_weight = post_ln_w,
        .post_ln_bias = post_ln_b,
        .projector_weight = proj_w,
        .projector_bias = null,
        .projector_fc2_weight = null,
        .projector_fc2_bias = null,
    };
}

/// Computes the exact ridge-regularized least-squares linear map `P: [d_in, d_out]`
/// solving `(X_c^T X_c + lambda * I) P = X_c^T Y_c` in FP64 via Cholesky decomposition,
/// then projects `new_x` rows into `new_y_out` (`z_mean + (x - x_mean) @ P`) and returns
/// the training RMSE on the base vocabulary rows.
fn projectNewEncEmbeddingsRidge(
    allocator: std.mem.Allocator,
    base_x: []const f32, // [v_old, d_in]
    base_y: []const f32, // [v_old, d_out]
    new_x: []const f32, // [v_added, d_in]
    new_y_out: []f32, // [v_added, d_out]
    v_old: usize,
    v_added: usize,
    d_in: usize,
    d_out: usize,
    num_threads: usize,
) (SmolVlmImportError || std.mem.Allocator.Error)!f64 {
    if (v_added == 0) return 0.0;

    const x_mean = try allocator.alloc(f64, d_in);
    defer allocator.free(x_mean);
    @memset(x_mean, 0.0);
    const y_mean = try allocator.alloc(f64, d_out);
    defer allocator.free(y_mean);
    @memset(y_mean, 0.0);

    for (0..v_old) |r| {
        const xr = base_x[r * d_in ..][0..d_in];
        const yr = base_y[r * d_out ..][0..d_out];
        for (0..d_in) |j| x_mean[j] += @as(f64, xr[j]);
        for (0..d_out) |k| y_mean[k] += @as(f64, yr[k]);
    }
    const inv_v: f64 = 1.0 / @as(f64, @floatFromInt(@max(v_old, 1)));
    for (x_mean) |*m| m.* *= inv_v;
    for (y_mean) |*m| m.* *= inv_v;

    const x_mean_f32 = try allocator.alloc(f32, d_in);
    defer allocator.free(x_mean_f32);
    for (0..d_in) |j| x_mean_f32[j] = @floatCast(x_mean[j]);
    const y_mean_f32 = try allocator.alloc(f32, d_out);
    defer allocator.free(y_mean_f32);
    for (0..d_out) |k| y_mean_f32[k] = @floatCast(y_mean[k]);

    // Parallel accumulation of upper-triangular G = X_c^T X_c ([d_in, d_in]) and B = X_c^T Y_c ([d_in, d_out])
    const n_threads = @max(1, @min(num_threads, @min(16, (v_old + 511) / 512)));
    const partial_g = try allocator.alloc([]f32, n_threads);
    var g_init: usize = 0;
    defer {
        for (partial_g[0..g_init]) |p| allocator.free(p);
        allocator.free(partial_g);
    }
    const partial_b = try allocator.alloc([]f32, n_threads);
    var b_init: usize = 0;
    defer {
        for (partial_b[0..b_init]) |p| allocator.free(p);
        allocator.free(partial_b);
    }
    for (0..n_threads) |t| {
        partial_g[t] = try allocator.alloc(f32, d_in * d_in);
        @memset(partial_g[t], 0.0);
        g_init += 1;
        partial_b[t] = try allocator.alloc(f32, d_in * d_out);
        @memset(partial_b[t], 0.0);
        b_init += 1;
    }

    const Worker = struct {
        base_x: []const f32,
        base_y: []const f32,
        x_mean: []const f32,
        y_mean: []const f32,
        d_in: usize,
        d_out: usize,
        r_start: usize,
        r_end: usize,
        g_out: []f32,
        b_out: []f32,

        fn run(ctx: @This()) void {
            const VEC = 8;
            const Vec = @Vector(VEC, f32);
            const din = ctx.d_in;
            const dout = ctx.d_out;
            const din_vec = din - (din % VEC);
            const dout_vec = dout - (dout % VEC);

            var xc_stack: [2048]f32 = undefined;
            var yc_stack: [1024]f32 = undefined;
            const use_stack = din <= xc_stack.len and dout <= yc_stack.len;

            for (ctx.r_start..ctx.r_end) |r| {
                const xr = ctx.base_x[r * din ..][0..din];
                const yr = ctx.base_y[r * dout ..][0..dout];
                if (use_stack) {
                    const xc = xc_stack[0..din];
                    const yc = yc_stack[0..dout];
                    for (0..din) |j| xc[j] = xr[j] - ctx.x_mean[j];
                    for (0..dout) |k| yc[k] = yr[k] - ctx.y_mean[k];

                    for (0..din) |i| {
                        const xi = xc[i];
                        const vxi: Vec = @splat(xi);

                        const g_row = ctx.g_out[i * din ..][0..din];
                        var j: usize = i;
                        while (j < din and (j % VEC != 0)) : (j += 1) {
                            g_row[j] += xi * xc[j];
                        }
                        while (j < din_vec) : (j += VEC) {
                            const vx: Vec = xc[j..][0..VEC].*;
                            g_row[j..][0..VEC].* = @mulAdd(Vec, vxi, vx, g_row[j..][0..VEC].*);
                        }
                        while (j < din) : (j += 1) {
                            g_row[j] += xi * xc[j];
                        }

                        const b_row = ctx.b_out[i * dout ..][0..dout];
                        var k: usize = 0;
                        while (k < dout_vec) : (k += VEC) {
                            const vy: Vec = yc[k..][0..VEC].*;
                            b_row[k..][0..VEC].* = @mulAdd(Vec, vxi, vy, b_row[k..][0..VEC].*);
                        }
                        while (k < dout) : (k += 1) {
                            b_row[k] += xi * yc[k];
                        }
                    }
                } else {
                    for (0..din) |i| {
                        const xi = xr[i] - ctx.x_mean[i];
                        const g_row = ctx.g_out[i * din ..][0..din];
                        for (i..din) |j| g_row[j] += xi * (xr[j] - ctx.x_mean[j]);
                        const b_row = ctx.b_out[i * dout ..][0..dout];
                        for (0..dout) |k| b_row[k] += xi * (yr[k] - ctx.y_mean[k]);
                    }
                }
            }
        }
    };

    var handles: [16]?std.Thread = @splat(null);
    const chunk = (v_old + n_threads - 1) / n_threads;
    for (1..n_threads) |t| {
        const start = t * chunk;
        if (start >= v_old) break;
        const end = @min(start + chunk, v_old);
        const w = Worker{
            .base_x = base_x,
            .base_y = base_y,
            .x_mean = x_mean_f32,
            .y_mean = y_mean_f32,
            .d_in = d_in,
            .d_out = d_out,
            .r_start = start,
            .r_end = end,
            .g_out = partial_g[t],
            .b_out = partial_b[t],
        };
        handles[t] = std.Thread.spawn(.{}, Worker.run, .{w}) catch null;
        if (handles[t] == null) Worker.run(w);
    }
    Worker.run(.{
        .base_x = base_x,
        .base_y = base_y,
        .x_mean = x_mean_f32,
        .y_mean = y_mean_f32,
        .d_in = d_in,
        .d_out = d_out,
        .r_start = 0,
        .r_end = @min(chunk, v_old),
        .g_out = partial_g[0],
        .b_out = partial_b[0],
    });
    for (1..n_threads) |t| {
        if (handles[t]) |h| h.join();
    }

    // Reduce into FP64 SPD matrix G and RHS B
    const g_mat = try allocator.alloc(f64, d_in * d_in);
    defer allocator.free(g_mat);
    const b_mat = try allocator.alloc(f64, d_in * d_out);
    defer allocator.free(b_mat);

    var trace_g: f64 = 0.0;
    for (0..d_in) |i| {
        for (i..d_in) |j| {
            var acc: f64 = 0.0;
            for (0..n_threads) |t| acc += @as(f64, partial_g[t][i * d_in + j]);
            const val = acc * inv_v;
            g_mat[i * d_in + j] = val;
            g_mat[j * d_in + i] = val;
            if (i == j) trace_g += val;
        }
        for (0..d_out) |k| {
            var acc: f64 = 0.0;
            for (0..n_threads) |t| acc += @as(f64, partial_b[t][i * d_out + k]);
            b_mat[i * d_out + k] = acc * inv_v;
        }
    }

    // Ridge regularization guarantees strict positive-definiteness even on low-rank fixtures.
    const mean_diag = trace_g / @as(f64, @floatFromInt(@max(d_in, 1)));
    const lambda: f64 = @max(1e-6, 1e-4 * mean_diag);
    for (0..d_in) |i| {
        g_mat[i * d_in + i] += lambda;
    }

    // In-place Cholesky factorization G = L L^T (lower triangle of g_mat)
    for (0..d_in) |i| {
        for (0..i + 1) |j| {
            var sum: f64 = g_mat[i * d_in + j];
            for (0..j) |k| {
                sum -= g_mat[i * d_in + k] * g_mat[j * d_in + k];
            }
            if (i == j) {
                if (sum <= 0.0 or !std.math.isFinite(sum)) return error.CholeskyFailed;
                g_mat[i * d_in + j] = @sqrt(sum);
            } else {
                g_mat[i * d_in + j] = sum / g_mat[j * d_in + j];
            }
        }
    }

    // Solve L L^T P = B for all d_out columns (stored in p_mat [d_in, d_out])
    const p_mat = try allocator.alloc(f64, d_in * d_out);
    defer allocator.free(p_mat);
    @memcpy(p_mat, b_mat);

    // Forward substitution: L Z = B
    for (0..d_in) |i| {
        const diag = g_mat[i * d_in + i];
        for (0..d_out) |col| {
            var sum = p_mat[i * d_out + col];
            for (0..i) |k| {
                sum -= g_mat[i * d_in + k] * p_mat[k * d_out + col];
            }
            p_mat[i * d_out + col] = sum / diag;
        }
    }

    // Back substitution: L^T P = Z
    var i_rev: usize = d_in;
    while (i_rev > 0) {
        i_rev -= 1;
        const diag = g_mat[i_rev * d_in + i_rev];
        for (0..d_out) |col| {
            var sum = p_mat[i_rev * d_out + col];
            for (i_rev + 1..d_in) |k| {
                sum -= g_mat[k * d_in + i_rev] * p_mat[k * d_out + col];
            }
            p_mat[i_rev * d_out + col] = sum / diag;
        }
    }

    // Project new multimodal special-token rows: new_y = y_mean + (new_x - x_mean) @ P
    for (0..v_added) |r| {
        const xr = new_x[r * d_in ..][0..d_in];
        const dst = new_y_out[r * d_out ..][0..d_out];
        for (0..d_out) |col| {
            var acc: f64 = y_mean[col];
            for (0..d_in) |j| {
                acc += (@as(f64, xr[j]) - x_mean[j]) * p_mat[j * d_out + col];
            }
            dst[col] = @floatCast(acc);
        }
    }

    // Measure fit RMSE on a deterministic sample (up to 1024 base vocab rows)
    const sample_n = @min(v_old, 1024);
    var sq_err: f64 = 0.0;
    for (0..sample_n) |r| {
        const xr = base_x[r * d_in ..][0..d_in];
        const yr = base_y[r * d_out ..][0..d_out];
        for (0..d_out) |col| {
            var pred: f64 = y_mean[col];
            for (0..d_in) |j| {
                pred += (@as(f64, xr[j]) - x_mean[j]) * p_mat[j * d_out + col];
            }
            const diff = pred - @as(f64, yr[col]);
            sq_err += diff * diff;
        }
    }
    return @sqrt(sq_err / @as(f64, @floatFromInt(@max(sample_n * d_out, 1))));
}

fn cloneTensor(allocator: std.mem.Allocator, src: *const HostTensor) (core.CoreError || std.mem.Allocator.Error)!HostTensor {
    var out = try HostTensor.allocZeroed(allocator, src.desc.dtype, src.desc.shape.slice());
    errdefer out.deinit();
    @memcpy(out.rawBytes(), src.rawBytesConst());
    return out;
}

/// Expands `weights` (`enc_embed`, `dec_embed`, `lm_head`) from `V_old` to `target_vocab_size`
/// (e.g. `49,152 -> 49,280`) in-place, preserving rows `0..V_old` verbatim from our distilled
/// PHOTON LM checkpoint, copying the new multimodal rows (`V_old..V_new`) from `SmolVLM`'s
/// `model.text_model.embed_tokens.weight` (and `lm_head.weight` if present), and projecting
/// those new rows cleanly into `enc_embed`'s learned coordinate space via ridge Cholesky.
pub fn expandPhotonWeightsVocabInPlace(
    allocator: std.mem.Allocator,
    weights: *photon.PhotonWeights,
    sf: *const SafetensorsFile,
    target_vocab_size: usize,
    num_threads: usize,
) Error!f64 {
    const v_old = weights.config.vocab_size;
    if (target_vocab_size < v_old) return error.VocabShrinkNotSupported;
    if (target_vocab_size == v_old) return 0.0;

    const d_model = weights.config.d_model;
    const d_0_enc = weights.config.d_0_enc;
    const d_0_dec = weights.config.d0Dec();
    if (d_0_dec != d_model) return error.IncompatibleLmDimensions;

    var vlm_embed = try loadRequiredTensorF32(
        allocator,
        sf,
        "model.text_model.embed_tokens.weight",
        &.{ target_vocab_size, d_model },
    );
    defer vlm_embed.deinit();
    const vlm_emb_s = try vlm_embed.asSliceConst(f32);

    var vlm_lm_head_opt: ?HostTensor = null;
    defer if (vlm_lm_head_opt) |*t| t.deinit();
    if (sf.findTensor("lm_head.weight") != null) {
        vlm_lm_head_opt = try loadRequiredTensorF32(allocator, sf, "lm_head.weight", &.{ target_vocab_size, d_model });
    }
    const vlm_head_s = if (vlm_lm_head_opt) |*t| try t.asSliceConst(f32) else vlm_emb_s;

    const v_added = target_vocab_size - v_old;

    // 1. Expand dec_embed: copy 0..v_old verbatim, v_old..target from SmolVLM embed_tokens
    var new_dec_embed = try HostTensor.allocZeroed(allocator, .f32, &.{ target_vocab_size, d_0_dec });
    errdefer new_dec_embed.deinit();
    {
        const old_s = try weights.dec_embed.asSliceConst(f32);
        const dst = try new_dec_embed.asSliceMut(f32);
        @memcpy(dst[0 .. v_old * d_0_dec], old_s);
        @memcpy(dst[v_old * d_0_dec .. target_vocab_size * d_0_dec], vlm_emb_s[v_old * d_0_dec .. target_vocab_size * d_0_dec]);
    }

    // 2. Expand lm_head: copy 0..v_old verbatim, v_old..target from SmolVLM lm_head (or embed_tokens)
    var new_lm_head = try HostTensor.allocZeroed(allocator, .f32, &.{ target_vocab_size, d_0_dec });
    errdefer new_lm_head.deinit();
    {
        const old_s = try weights.lm_head.asSliceConst(f32);
        const dst = try new_lm_head.asSliceMut(f32);
        @memcpy(dst[0 .. v_old * d_0_dec], old_s);
        @memcpy(dst[v_old * d_0_dec .. target_vocab_size * d_0_dec], vlm_head_s[v_old * d_0_dec .. target_vocab_size * d_0_dec]);
    }

    // 3. Expand enc_embed: copy 0..v_old verbatim, project v_old..target into distilled enc_embed subspace
    var new_enc_embed = try HostTensor.allocZeroed(allocator, .f32, &.{ target_vocab_size, d_0_enc });
    errdefer new_enc_embed.deinit();
    const old_enc_s = try weights.enc_embed.asSliceConst(f32);
    const dst_enc = try new_enc_embed.asSliceMut(f32);
    @memcpy(dst_enc[0 .. v_old * d_0_enc], old_enc_s);

    const rmse = try projectNewEncEmbeddingsRidge(
        allocator,
        vlm_emb_s[0 .. v_old * d_model],
        old_enc_s,
        vlm_emb_s[v_old * d_model .. target_vocab_size * d_model],
        dst_enc[v_old * d_0_enc .. target_vocab_size * d_0_enc],
        v_old,
        v_added,
        d_model,
        d_0_enc,
        num_threads,
    );

    // Commit replacements and updated vocab_size
    weights.enc_embed.deinit();
    weights.enc_embed = new_enc_embed;
    weights.dec_embed.deinit();
    weights.dec_embed = new_dec_embed;
    weights.lm_head.deinit();
    weights.lm_head = new_lm_head;
    weights.config.vocab_size = target_vocab_size;

    return rmse;
}

/// Grafts pretrained `SmolVLM` vision tower + `4x4` projector onto a validated `SmolPHOTON`
/// LM checkpoint, expands vocabulary (`V_old -> target_vocab_size`), and exports + self-validates
/// a complete 64-byte-aligned SHA-256-protected `RFRT` v2 multimodal checkpoint buffer.
pub fn graftAndExportRfrtV2Bytes(
    allocator: std.mem.Allocator,
    base_lm_reader: *const model.CheckpointReader,
    sf: *const SafetensorsFile,
    vis_cfg: VisionConfig,
    target_vocab_size: u32,
    opts: GraftOptions,
) Error!GraftBytesResult {
    var loaded = try generation.loadWeightsFromReader(allocator, base_lm_reader);
    defer loaded.deinit();

    const base_vocab: u32 = @intCast(loaded.weights.config.vocab_size);
    if (loaded.weights.config.d_model != vis_cfg.lm_hidden_dim) {
        return error.IncompatibleLmDimensions;
    }

    const rmse = try expandPhotonWeightsVocabInPlace(
        allocator,
        &loaded.weights,
        sf,
        target_vocab_size,
        opts.num_threads,
    );

    var vis_weights = try loadVisionWeightsFromSafetensors(allocator, sf, vis_cfg);
    defer vis_weights.deinit();

    const max_seq = if (opts.max_seq_len > 0) opts.max_seq_len else loaded.max_seq_len;
    const lm_meta = try generation.weights_io.configToMeta(&loaded.weights.config, max_seq);
    const vh = try vis_cfg.toVisionHeader(&lm_meta);
    const prov = try model.Provenance.init(false, opts.provenance_seed, opts.spec_version);

    var writer = try model.CheckpointWriter.initV2(allocator, lm_meta, vh, prov);
    defer writer.deinit();

    try generation.weights_io.populateWriter(&writer, &loaded.weights);
    try vis_weights.stageToCheckpointWriter(&writer);

    const out_bytes = try writer.writeToOwnedBytes(allocator);
    errdefer allocator.free(out_bytes);

    // Strictly validate the generated RFRT v2 artifact before returning.
    var verify_reader = try model.CheckpointReader.openBorrowed(allocator, out_bytes);
    defer verify_reader.deinit();

    const vis_params = try vis_cfg.totalParameters();
    const lm_params = try lm_meta.totalParameters();
    const vis_tensors = try vis_cfg.expectedTensorCount();

    return .{
        .allocator = allocator,
        .bytes = out_bytes,
        .report = .{
            .base_vocab_size = base_vocab,
            .target_vocab_size = target_vocab_size,
            .vocab_rows_added = target_vocab_size - base_vocab,
            .vision_tensors_loaded = vis_tensors,
            .vision_params = vis_params,
            .lm_params = lm_params,
            .total_params = verify_reader.totalParameters(),
            .total_tensors = verify_reader.tensorCount(),
            .output_bytes = out_bytes.len,
            .sha256 = verify_reader.sha256(),
            .enc_embed_projection_rmse = rmse,
            .local_swa_window = verify_reader.meta().local_swa_window,
            .top_encoder_loops = verify_reader.meta().top_encoder_loops,
            .mtp_num_heads = verify_reader.meta().mtp_num_heads,
            .sparse_recall_top_k = verify_reader.meta().sparse_recall_top_k,
            .lightning_indexer_dim = verify_reader.meta().lightning_indexer_dim,
            .lightning_indexer_heads = verify_reader.meta().lightning_indexer_heads,
        },
    };
}

/// End-to-end file importer: reads `lm_ckpt_path` (`RFRT` v1) + `hf_dir/{config.json,model.safetensors}`,
/// writes a validated `RFRT` v2 multimodal checkpoint to `out_rfrt_path`, and returns `GraftReport`.
pub fn graftAndExportRfrtV2File(
    allocator: std.mem.Allocator,
    io: Io,
    lm_ckpt_path: []const u8,
    hf_dir: []const u8,
    out_rfrt_path: []const u8,
    opts: GraftOptions,
) !GraftReport {
    const cwd = Io.Dir.cwd();

    const cfg_path = try std.fmt.allocPrint(allocator, "{s}/config.json", .{hf_dir});
    defer allocator.free(cfg_path);
    const st_path = try std.fmt.allocPrint(allocator, "{s}/model.safetensors", .{hf_dir});
    defer allocator.free(st_path);

    const cfg_bytes = try cwd.readFileAlloc(io, cfg_path, allocator, .unlimited);
    defer allocator.free(cfg_bytes);
    const parsed_cfg = try parseSmolVlmConfigJson(allocator, cfg_bytes);

    var lm_reader = try model.CheckpointReader.openFile(allocator, cwd, io, lm_ckpt_path);
    defer lm_reader.deinit();

    var sf = try SafetensorsFile.openFile(allocator, cwd, io, st_path);
    defer sf.deinit();

    var res = try graftAndExportRfrtV2Bytes(
        allocator,
        &lm_reader,
        &sf,
        parsed_cfg.vision,
        parsed_cfg.vocab_size,
        opts,
    );
    defer res.deinit();

    try cwd.writeFile(io, .{
        .sub_path = out_rfrt_path,
        .data = res.bytes,
    });

    return res.report;
}

// ---------------------------------------------------------------------------
// Pure-Zig RFC-1950 / PNG Encoder (Arbitrary Width x Height, Zero Dependencies)
// ---------------------------------------------------------------------------

fn writeU32Be(buf: []u8, off: usize, v: u32) void {
    std.mem.writeInt(u32, buf[off..][0..4], v, .big);
}

fn appendPngChunk(
    allocator: std.mem.Allocator,
    out: *std.ArrayList(u8),
    chunk_type: *const [4]u8,
    data: []const u8,
) std.mem.Allocator.Error!void {
    var len_be: [4]u8 = undefined;
    writeU32Be(&len_be, 0, @intCast(data.len));
    try out.appendSlice(allocator, &len_be);
    try out.appendSlice(allocator, chunk_type);
    try out.appendSlice(allocator, data);

    var crc = std.hash.Crc32.init();
    crc.update(chunk_type);
    crc.update(data);
    var crc_be: [4]u8 = undefined;
    writeU32Be(&crc_be, 0, crc.final());
    try out.appendSlice(allocator, &crc_be);
}

/// Encodes an arbitrary-resolution RGB8 (`width * height * 3`) image into a valid
/// standard PNG byte stream using RFC-1950 multi-block uncompressed DEFLATE (zero external deps).
pub fn encodeRgb8Png(
    allocator: std.mem.Allocator,
    width: u32,
    height: u32,
    rgb: []const u8,
) std.mem.Allocator.Error![]u8 {
    const w: usize = width;
    const h: usize = height;
    std.debug.assert(w > 0 and h > 0 and rgb.len == w * h * 3);

    const row_bytes = 1 + w * 3;
    const raw_len = row_bytes * h;
    const raw = try allocator.alloc(u8, raw_len);
    defer allocator.free(raw);

    for (0..h) |y| {
        raw[y * row_bytes] = 0; // filter type 0 (None)
        const src_off = y * w * 3;
        @memcpy(raw[y * row_bytes + 1 .. (y + 1) * row_bytes], rgb[src_off .. src_off + w * 3]);
    }

    const max_block: usize = 65535;
    const num_blocks: usize = (raw_len + max_block - 1) / max_block;
    var zlib: std.ArrayList(u8) = .empty;
    defer zlib.deinit(allocator);
    try zlib.ensureTotalCapacity(allocator, 2 + num_blocks * 5 + raw_len + 4);

    // Zlib header: CMF=0x78 (deflate, 32K window), FLG=0x01 (no dict, FCHECK valid)
    try zlib.appendSlice(allocator, &.{ 0x78, 0x01 });

    var offset: usize = 0;
    while (offset < raw_len) {
        const chunk_len = @min(max_block, raw_len - offset);
        const is_final: u8 = if (offset + chunk_len == raw_len) 1 else 0;
        const len16: u16 = @intCast(chunk_len);
        var hdr: [5]u8 = undefined;
        hdr[0] = is_final; // BFINAL=is_final, BTYPE=00 (stored)
        std.mem.writeInt(u16, hdr[1..3], len16, .little);
        std.mem.writeInt(u16, hdr[3..5], ~len16, .little);
        try zlib.appendSlice(allocator, &hdr);
        try zlib.appendSlice(allocator, raw[offset .. offset + chunk_len]);
        offset += chunk_len;
    }

    var adler_be: [4]u8 = undefined;
    writeU32Be(&adler_be, 0, std.hash.Adler32.hash(raw));
    try zlib.appendSlice(allocator, &adler_be);

    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    try out.appendSlice(allocator, &[_]u8{ 0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A });

    var ihdr: [13]u8 = undefined;
    writeU32Be(&ihdr, 0, width);
    writeU32Be(&ihdr, 4, height);
    ihdr[8] = 8; // bit depth
    ihdr[9] = 2; // color type 2 (Truecolor RGB)
    ihdr[10] = 0; // compression
    ihdr[11] = 0; // filter
    ihdr[12] = 0; // interlace
    try appendPngChunk(allocator, &out, "IHDR", &ihdr);
    try appendPngChunk(allocator, &out, "IDAT", zlib.items);
    try appendPngChunk(allocator, &out, "IEND", &.{});

    return out.toOwnedSlice(allocator);
}

pub const TestPattern = enum {
    red_horizontal_stripes,
    blue_checkerboard,
};

/// Generates a deterministic geometric RGB8 test image and writes it as a PNG file (pure Zig).
pub fn writeTestPatternPng(
    allocator: std.mem.Allocator,
    io: Io,
    out_path: []const u8,
    width: u32,
    height: u32,
    pattern: TestPattern,
) !void {
    const w: usize = width;
    const h: usize = height;
    const rgb = try allocator.alloc(u8, w * h * 3);
    defer allocator.free(rgb);

    for (0..h) |y| {
        for (0..w) |x| {
            const off = (y * w + x) * 3;
            switch (pattern) {
                .red_horizontal_stripes => {
                    const stripe = ((y / 32) % 2) == 0;
                    rgb[off + 0] = if (stripe) 235 else 25;
                    rgb[off + 1] = if (stripe) 40 else 25;
                    rgb[off + 2] = if (stripe) 35 else 25;
                },
                .blue_checkerboard => {
                    const cell = (((x / 32) + (y / 32)) % 2) == 0;
                    rgb[off + 0] = if (cell) 20 else 240;
                    rgb[off + 1] = if (cell) 110 else 245;
                    rgb[off + 2] = if (cell) 245 else 250;
                },
            }
        }
    }

    const png_bytes = try encodeRgb8Png(allocator, width, height, rgb);
    defer allocator.free(png_bytes);
    try Io.Dir.cwd().writeFile(io, .{
        .sub_path = out_path,
        .data = png_bytes,
    });
}
