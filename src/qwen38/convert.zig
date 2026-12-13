const std = @import("std");
const Io = std.Io;
const core = @import("../core/mod.zig");
const model = @import("../model/mod.zig");
const metal = @import("../metal/mod.zig");
const wsp = @import("../conversion/wsp.zig");
const config_mod = @import("config.zig");
const gdn_metal = @import("gdn_metal.zig");
const hybrid_photon = @import("hybrid_photon.zig");
const q38p_io = @import("q38p_io.zig");
const dflash2 = @import("dflash2.zig");

const Device = metal.Device;
const Buffer = metal.Buffer;
const BufferSlice = metal.BufferSlice;
const PhotonKernelLib = metal.PhotonKernelLib;
const Int8KernelLib = metal.int8_kernels.Int8KernelLib;
const StreamingSafetensors = wsp.StreamingSafetensors;

const Qwen38Config = config_mod.Qwen38Config;
const Qwen38KernelLib = gdn_metal.Qwen38KernelLib;
const MetalLinearWeight = gdn_metal.MetalLinearWeight;
const Qwen38HybridPhotonConfig = hybrid_photon.Qwen38HybridPhotonConfig;
const HybridCoarseHostWeights = hybrid_photon.HybridCoarseHostWeights;

pub const ConvertError = q38p_io.Error ||
    wsp.Error ||
    Io.Dir.OpenError ||
    Io.Dir.ReadFileAllocError;

pub const ConvertOptions = struct {
    calib_tokens: usize = 512,
    coarse_layers: usize = 4,
    swa_window: usize = 128,
    coarse_chunk_size: usize = 16,
    prefix_len: usize = 2,
    embed_f16: bool = true,
    include_coarse_enc_layers: bool = true,
    is_synthetic_fixture: bool = false,
    /// Automatically embeds all `model.visual.*` tensors as FP16 weights + FP32 norms/biases when present.
    include_vision: bool = true,
    /// Optional HF DFlash-2 drafter directory (`config.json` + safetensors) to embed as `dflash2.*` tensors.
    draft_dir: ?[]const u8 = null,
    /// `null` automatically enables native on-disk `hint8_b256` whenever `canUseHint8Backbone(&cfg)` holds.
    use_hint8: ?bool = null,
    /// When true (with `hint8_b256` enabled and `calib_tokens > 0`), uses streaming 1-layer-at-a-time
    /// Hessian-guided GPTQ rounding in the rotated `H_256` basis via `core.quant.packHint8PcGptqWithPlanCpu`.
    use_gptq: bool = false,
    /// Optional calibration corpus file (plain text or HuggingFace dataset-server JSON with `rows[].row.text`).
    calib_file: ?[]const u8 = null,
    gptq_damp_ratio: f64 = 0.01,
    ridge_lambda: f64 = 10.0,
    zero_shock_alpha: f32 = 0.05,
    log_progress: bool = true,
};

pub const LayerRetrievalScore = struct {
    layer_idx: usize,
    distant_mass: f64,
};

pub const ConversionReport = struct {
    out_path: []const u8,
    file_bytes: u64,
    num_tensors: usize,
    has_mtp: bool,
    embed_f16: bool,
    use_hint8: bool,
    use_gptq: bool,
    embedded_vision: bool = false,
    vision_tensors: usize = 0,
    vision_bytes: u64 = 0,
    embedded_drafter: bool = false,
    drafter_tensors: usize = 0,
    drafter_bytes: u64 = 0,
    calib_tokens: usize,
    selected_coarse_layers: [16]u32,
    selected_coarse_count: usize,
    sha256: [32]u8,
    calib_ms: f64,
    quant_write_ms: f64,
    total_ms: f64,
    peak_gpu_bytes: u64,
};

const CALIB_CORPUS_TEXT: []const u8 =
    "The Refract inference engine executes hybrid linear-and-attention transformers directly on Apple Silicon Metal 4 hardware. " ++
    "In Gated DeltaNet layers, each head maintains a constant-size recurrent state matrix updated with an exponential decay gate and delta rule correction. " ++
    "Full-attention layers appear periodically every fourth block and perform grouped-query attention with per-head QK RMSNorm, partial rotary embeddings, and sigmoid output gating. " ++
    "To bound long-context KV cache memory across tens of thousands of tokens, Asymmetric Hybrid PHOTON converts full-attention layers into split-region sliding window attention paired with a compact coarse encoder tower and a Lightning Indexer for sparse block recall. " ++
    "Consider a multi-step mathematical derivation: let S_t = exp(g_t) * S_{t-1} + k_t * beta_t * (v_t - (exp(g_t) * S_{t-1})^T k_t)^T. " ++
    "When chunked via the WY householder transform across block size C = 16, solving the unit lower triangular matrix T = (I + A)^{-1} allows all 16 tokens in a chunk to read and update S once in coalesced memory order. " ++
    "fn fibonacci(n: u64) u64 { var a: u64 = 0; var b: u64 = 1; var i: u64 = 0; while (i < n) : (i += 1) { const next = a + b; a = b; b = next; } return a; } " ++
    "During speculative decoding, a lightweight drafter proposes K continuation tokens while the target verifies all K+1 positions in a single batched forward pass. " ++
    "Exact Leviathan rejection sampling guarantees the output distribution is mathematically indistinguishable from target-only autoregressive decoding. ";

fn parseBosTokenId(allocator: std.mem.Allocator, json_bytes: []const u8, vocab_size: usize) u32 {
    var parsed = std.json.parseFromSlice(std.json.Value, allocator, json_bytes, .{}) catch return 0;
    defer parsed.deinit();
    const root = switch (parsed.value) {
        .object => |o| o,
        else => return 0,
    };
    const text_obj = if (root.get("text_config")) |tc| switch (tc) {
        .object => |o| o,
        else => root,
    } else root;

    const keys = [_][]const u8{ "bos_token_id", "eos_token_id" };
    for (keys) |k| {
        if (text_obj.get(k)) |v| {
            if (v == .integer and v.integer >= 0 and @as(usize, @intCast(v.integer)) < vocab_size) {
                return @intCast(v.integer);
            }
        }
        if (root.get(k)) |v| {
            if (v == .integer and v.integer >= 0 and @as(usize, @intCast(v.integer)) < vocab_size) {
                return @intCast(v.integer);
            }
        }
    }
    return 0;
}

/// Extracts calibration text from a local file: supports plain text or HuggingFace
/// dataset-server JSON (`{"rows":[{"row":{"text":"..."}}]}`).
pub fn readCalibrationCorpusText(
    allocator: std.mem.Allocator,
    io: Io,
    calib_file: []const u8,
) ![]u8 {
    const raw = try Io.Dir.cwd().readFileAlloc(io, calib_file, allocator, .limited(32 * 1024 * 1024));
    errdefer allocator.free(raw);

    // Detect HuggingFace wikitext JSON format (`{"rows":[{"row":{"text":...}}]}`)
    const trimmed = std.mem.trimStart(u8, raw, " \t\r\n");
    if (trimmed.len > 0 and trimmed[0] == '{') {
        var parsed = std.json.parseFromSlice(std.json.Value, allocator, raw, .{}) catch return raw;
        defer parsed.deinit();
        if (parsed.value == .object) {
            if (parsed.value.object.get("rows")) |rows_val| {
                if (rows_val == .array) {
                    var buf: std.ArrayList(u8) = .empty;
                    errdefer buf.deinit(allocator);
                    for (rows_val.array.items) |item| {
                        if (item != .object) continue;
                        const row_v = item.object.get("row") orelse continue;
                        if (row_v != .object) continue;
                        const txt_v = row_v.object.get("text") orelse continue;
                        if (txt_v != .string or txt_v.string.len == 0) continue;
                        try buf.appendSlice(allocator, txt_v.string);
                        if (txt_v.string[txt_v.string.len - 1] != '\n') {
                            try buf.append(allocator, '\n');
                        }
                    }
                    if (buf.items.len > 0) {
                        allocator.free(raw);
                        return try buf.toOwnedSlice(allocator);
                    }
                    buf.deinit(allocator);
                }
            }
        }
    }
    return raw;
}

fn buildCalibrationTokens(
    allocator: std.mem.Allocator,
    io: Io,
    teacher_dir: []const u8,
    calib_file: ?[]const u8,
    vocab_size: usize,
    bos_id: u32,
    t_cal: usize,
) ![]u32 {
    const out = try allocator.alloc(u32, t_cal);
    errdefer allocator.free(out);
    if (t_cal == 0) return out;

    var custom_text_opt: ?[]u8 = null;
    defer if (custom_text_opt) |t| allocator.free(t);
    if (calib_file) |cf| {
        custom_text_opt = try readCalibrationCorpusText(allocator, io, cf);
    }
    const corpus_text: []const u8 = custom_text_opt orelse CALIB_CORPUS_TEXT;

    // Try loading tokenizer.json from teacher_dir for realistic calibration tokens
    var dir = try Io.Dir.cwd().openDir(io, teacher_dir, .{});
    defer dir.close(io);

    const tok_bytes_opt: ?[]u8 = dir.readFileAlloc(io, "tokenizer.json", allocator, .limited(64 * 1024 * 1024)) catch null;
    if (tok_bytes_opt) |tok_bytes| {
        defer allocator.free(tok_bytes);
        var tok_opt: ?model.BpeTokenizer = model.BpeTokenizer.initFromJsonBytes(allocator, tok_bytes) catch null;
        if (tok_opt) |*tok| {
            defer tok.deinit();
            const encoded = tok.encode(allocator, corpus_text) catch null;
            if (encoded) |ids| {
                defer allocator.free(ids);
                if (ids.len > 0) {
                    out[0] = bos_id;
                    for (1..t_cal) |i| {
                        const raw_id = ids[(i - 1) % ids.len];
                        out[i] = if (raw_id < vocab_size) raw_id else @intCast(i % vocab_size);
                    }
                    return out;
                }
            }
        }
    }

    // Deterministic fallback when no tokenizer is present
    out[0] = bos_id;
    for (1..t_cal) |i| {
        out[i] = @intCast((i * 131 + 17) % vocab_size);
    }
    return out;
}

/// FP64 Cholesky solve for symmetric positive-definite `A [n, n]` (`A x = b`, multiple RHS `B [n, cols]`).
fn solveCholeskyF64(
    allocator: std.mem.Allocator,
    a_in: []const f64,
    b_in: []const f64,
    n: usize,
    cols: usize,
    out: []f64,
) !void {
    const L = try allocator.alloc(f64, n * n);
    defer allocator.free(L);
    @memset(L, 0.0);

    for (0..n) |i| {
        for (0..i + 1) |j| {
            var sum: f64 = a_in[i * n + j];
            for (0..j) |k| sum -= L[i * n + k] * L[j * n + k];
            if (i == j) {
                L[i * n + j] = @sqrt(@max(sum, 1e-18));
            } else {
                L[i * n + j] = sum / L[j * n + j];
            }
        }
    }

    const y = try allocator.alloc(f64, n);
    defer allocator.free(y);

    for (0..cols) |col| {
        // Forward substitution: L y = b[:, col]
        for (0..n) |i| {
            var sum: f64 = b_in[i * cols + col];
            for (0..i) |k| sum -= L[i * n + k] * y[k];
            y[i] = sum / L[i * n + i];
        }
        // Backward substitution: L^T x = y
        var ii: usize = n;
        while (ii > 0) {
            ii -= 1;
            var sum: f64 = y[ii];
            for (ii + 1..n) |k| sum -= L[k * n + ii] * out[k * cols + col];
            out[ii * cols + col] = sum / L[ii * n + ii];
        }
    }
}

/// Prior-Centered Woodbury Dual Ridge:
/// Given `X [c, d]` and target residual `Y_res [c, out_d]`, solves
/// `W [out_d, d] = Y_res^T (X X^T + lambda * I_c)^{-1} X` in O(c^3 + c^2 d)!
fn solveWoodburyDualRidge(
    allocator: std.mem.Allocator,
    x_mat: []const f32, // [c, d]
    y_res: []const f32, // [c, out_d]
    c: usize,
    d: usize,
    out_d: usize,
    lambda: f64,
    w_out: []f32, // [out_d, d]
) !void {
    if (c == 0 or d == 0 or out_d == 0) {
        @memset(w_out, 0.0);
        return;
    }

    // 1. Dual Gram matrix G = X X^T + lambda * I [c, c]
    const G = try allocator.alloc(f64, c * c);
    defer allocator.free(G);
    var trace: f64 = 0.0;
    for (0..c) |i| {
        const xi = x_mat[i * d ..][0..d];
        for (i..c) |j| {
            const xj = x_mat[j * d ..][0..d];
            var dot: f64 = 0.0;
            for (0..d) |k| dot += @as(f64, xi[k]) * @as(f64, xj[k]);
            G[i * c + j] = dot;
            G[j * c + i] = dot;
            if (i == j) trace += dot;
        }
    }
    const avg_diag = if (trace > 0.0) trace / @as(f64, @floatFromInt(c)) else 1.0;
    const lambda_eff = @max(lambda * avg_diag, 1e-6);
    for (0..c) |i| G[i * c + i] += lambda_eff;

    // 2. Solve G @ alpha = Y_res ([c, out_d]) -> alpha [c, out_d]
    const y_f64 = try allocator.alloc(f64, c * out_d);
    defer allocator.free(y_f64);
    for (y_res, 0..) |v, i| y_f64[i] = @floatCast(v);

    const alpha = try allocator.alloc(f64, c * out_d);
    defer allocator.free(alpha);
    try solveCholeskyF64(allocator, G, y_f64, c, out_d, alpha);

    // 3. Form W [out_d, d] = alpha^T @ X
    for (0..out_d) |r| {
        const w_row = w_out[r * d ..][0..d];
        @memset(w_row, 0.0);
        for (0..c) |ci| {
            const a_val: f32 = @floatCast(alpha[ci * out_d + r]);
            const x_row = x_mat[ci * d ..][0..d];
            for (0..d) |k| w_row[k] += a_val * x_row[k];
        }
    }
}

fn readTensorFolded(
    allocator: std.mem.Allocator,
    st: *const StreamingSafetensors,
    name: []const u8,
    expected_len: usize,
    fold_plus_one: bool,
) ConvertError![]f32 {
    const out = try allocator.alloc(f32, expected_len);
    errdefer allocator.free(out);
    try st.readTensorAsF32(name, out);
    if (fold_plus_one) {
        for (out) |*v| v.* += 1.0;
    }
    return out;
}

fn streamAndQuantizeLinear(
    allocator: std.mem.Allocator,
    st: *const StreamingSafetensors,
    src_name: []const u8,
    writer: *q38p_io.Q38pStreamWriter,
    dst_prefix: []const u8,
    rows: usize,
    cols: usize,
) ConvertError!void {
    const data = try allocator.alloc(f32, rows * cols);
    defer allocator.free(data);
    try st.readTensorAsF32(src_name, data);
    try writer.writeQuantizedLinearFromF32(dst_prefix, data, rows, cols);
}

/// Streams a 2D source weight straight from FP32/BF16 safetensors into canonical on-disk `hint8_b256`
/// (`I8-H256-B256F`) without intermediate per-row `i8` rounding! Uses GPU `fwht_quantize_i8_b256_f32`
/// in 4096-row strips when available (peak ~100 MiB even on 27B), falling back seamlessly to CPU.
fn streamAndPackHint8Linear(
    allocator: std.mem.Allocator,
    device: *Device,
    int8_kernels: *const Int8KernelLib,
    st: *const StreamingSafetensors,
    src_name: []const u8,
    writer: *q38p_io.Q38pStreamWriter,
    dst_name: []const u8,
    rows: usize,
    cols: usize,
) ConvertError!void {
    if (int8_kernels.fwht_quantize_i8_pc_f32 != null) {
        const chunk_rows: usize = @min(rows, @as(usize, 4096));

        var f32_stage = try device.allocShared(chunk_rows * cols * @sizeOf(f32));
        defer f32_stage.deinit();
        var i8_stage = try device.allocShared(chunk_rows * cols);
        defer i8_stage.deinit();
        var s_stage = try device.allocShared(chunk_rows * @sizeOf(f32));
        defer s_stage.deinit();

        const all_scales = try allocator.alloc(f32, rows);
        defer allocator.free(all_scales);

        var r0: usize = 0;
        while (r0 < rows) {
            const take_rows: usize = @min(chunk_rows, rows - r0);
            const elems = take_rows * cols;
            const f32_dst = (try f32_stage.asSliceMut(f32))[0..elems];
            try st.readTensorSliceAsF32(src_name, r0 * cols, f32_dst);

            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoder();
            errdefer enc.end();
            try int8_kernels.encodeFwhtQuantizeI8Pc(
                &enc,
                BufferSlice.whole(&f32_stage),
                BufferSlice.whole(&i8_stage),
                BufferSlice.whole(&s_stage),
                take_rows,
                cols,
                core.quant.HINT8_DEFAULT_SEED,
            );
            enc.end();
            _ = try cmd.commitAndWait(null, "qwen38_pack_hint8_pc_f32");

            const i8_bytes = (try i8_stage.asBytesConst())[0..elems];
            try writer.writeTensorChunk(dst_name, i8_bytes);

            const chunk_scales = (try s_stage.asSliceConst(f32))[0..take_rows];
            @memcpy(all_scales[r0..][0..take_rows], chunk_scales);
            r0 += take_rows;
        }
        try writer.writeTensorChunk(dst_name, std.mem.sliceAsBytes(all_scales));
        return;
    }

    const data = try allocator.alloc(f32, rows * cols);
    defer allocator.free(data);
    try st.readTensorAsF32(src_name, data);
    try writer.writeHint8LinearFromF32(dst_name, data, rows, cols);
}

fn streamBackboneLinear(
    allocator: std.mem.Allocator,
    device: *Device,
    int8_kernels: *const Int8KernelLib,
    st: *const StreamingSafetensors,
    src_name: []const u8,
    writer: *q38p_io.Q38pStreamWriter,
    dst_prefix: []const u8,
    rows: usize,
    cols: usize,
    use_hint8: bool,
) ConvertError!void {
    if (use_hint8 and (cols % core.quant.HINT8_BLOCK_SIZE) == 0) {
        try streamAndPackHint8Linear(allocator, device, int8_kernels, st, src_name, writer, dst_prefix, rows, cols);
    } else {
        try streamAndQuantizeLinear(allocator, st, src_name, writer, dst_prefix, rows, cols);
    }
}

/// Accumulates `[cols / 256, 256, 256]` f64 block Hessians `H_g = (X_rot_g)^T X_rot_g / n_samples`
/// directly in the rotated `H_256` basis for GPTQ weight rounding.
fn accumulateRotatedHessians(
    allocator: std.mem.Allocator,
    x_host: []const f32,
    n_samples: usize,
    cols: usize,
    hessians_out: []f64,
) ConvertError!void {
    try core.quant.accumulateRotatedHessiansCpu(allocator, x_host, n_samples, cols, core.quant.HINT8_DEFAULT_SEED, hessians_out);
}

fn uploadHint8PackedToMetalLinear(
    allocator: std.mem.Allocator,
    device: *Device,
    packed_bytes: []const u8,
    rows: usize,
    cols: usize,
) ConvertError!MetalLinearWeight {
    const w_bytes = try core.quant.hint8WeightBytes(rows, cols);
    const s_bytes = try core.quant.hint8PcScaleBytes(rows, cols);
    const num_blocks = cols / core.quant.HINT8_BLOCK_SIZE;
    // Replicate per-channel `[rows]` scales across `[num_blocks, rows]` for the ephemeral
    // calibration-only `encodeLinearDispatch` inline-HINT8 forward pass.
    const expanded_scales = try allocator.alloc(u8, num_blocks * s_bytes);
    defer allocator.free(expanded_scales);
    const row_scale_bytes = packed_bytes[w_bytes .. w_bytes + s_bytes];
    for (0..num_blocks) |g| {
        @memcpy(expanded_scales[g * s_bytes .. (g + 1) * s_bytes], row_scale_bytes);
    }
    var w_buf = try gdn_metal.uploadBytesChunked(device, packed_bytes[0..w_bytes], .private);
    errdefer w_buf.deinit();
    const s_buf = try gdn_metal.uploadBytesChunked(device, expanded_scales, .private);
    return .{ .i8 = .{
        .weights = w_buf,
        .scales = s_buf,
        .rows = rows,
        .cols = cols,
        .scheme = .per_group,
        .group_size = core.quant.HINT8_BLOCK_SIZE,
        .num_groups_per_row = num_blocks,
        .is_hint8 = true,
        .hint8_seed = core.quant.HINT8_DEFAULT_SEED,
    } };
}

fn streamAndPackGptqLinearWithPlan(
    allocator: std.mem.Allocator,
    device: *Device,
    st: *const StreamingSafetensors,
    src_name: []const u8,
    writer: *q38p_io.Q38pStreamWriter,
    dst_name: []const u8,
    plan: *const core.quant.Hint8GptqPlan,
    rows: usize,
    cols: usize,
    need_gpu_weight: bool,
) ConvertError!?MetalLinearWeight {
    const data = try allocator.alloc(f32, rows * cols);
    defer allocator.free(data);
    try st.readTensorAsF32(src_name, data);

    const packed_bytes = try core.quant.packHint8PcGptqWithPlanCpu(
        allocator,
        plan,
        data,
        rows,
        cols,
        core.quant.HINT8_DEFAULT_SEED,
    );
    defer allocator.free(packed_bytes);

    try writer.writeTensorBytes(dst_name, packed_bytes);

    if (!need_gpu_weight) return null;
    return try uploadHint8PackedToMetalLinear(allocator, device, packed_bytes, rows, cols);
}

fn streamAndPackGptqLinear(
    allocator: std.mem.Allocator,
    device: *Device,
    st: *const StreamingSafetensors,
    src_name: []const u8,
    writer: *q38p_io.Q38pStreamWriter,
    dst_name: []const u8,
    hessians: []const f64,
    rows: usize,
    cols: usize,
    damp_ratio: f64,
    need_gpu_weight: bool,
) ConvertError!?MetalLinearWeight {
    var plan = try core.quant.Hint8GptqPlan.init(allocator, hessians, cols, damp_ratio);
    defer plan.deinit(allocator);
    return streamAndPackGptqLinearWithPlan(allocator, device, st, src_name, writer, dst_name, &plan, rows, cols, need_gpu_weight);
}

/// Streams all backbone layers 1 layer at a time with per-group Hessian-guided GPTQ rounding
/// in the rotated `H_256` basis (peak Hessian RAM = 1 group at a time, ~36 MiB max on 27B!).
fn streamBackboneWithGptq(
    allocator: std.mem.Allocator,
    device: *Device,
    photon_kernels: *const PhotonKernelLib,
    qwen38_kernels: *const Qwen38KernelLib,
    int8_kernels: *const Int8KernelLib,
    st: *const StreamingSafetensors,
    cfg: *const Qwen38Config,
    prefix: []const u8,
    embed_name: []const u8,
    cal_tokens: []const u32,
    damp_ratio: f64,
    writer: *q38p_io.Q38pStreamWriter,
    out_peak_gpu: *u64,
) ConvertError!void {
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
    const t_cal = cal_tokens.len;
    const B = core.quant.HINT8_BLOCK_SIZE;

    const init_emb = try allocator.alloc(f32, t_cal * d);
    defer allocator.free(init_emb);
    for (cal_tokens, 0..) |tok, ti| {
        try st.readTensorSliceAsF32(embed_name, @as(usize, tok) * d, init_emb[ti * d ..][0..d]);
    }

    var hidden_a = try gdn_metal.uploadF32Buffer(device, init_emb, .shared);
    defer hidden_a.deinit();
    var hidden_b = try device.allocPrivate(t_cal * d * @sizeOf(f32));
    defer hidden_b.deinit();
    var normed = try device.allocShared(t_cal * d * @sizeOf(f32));
    defer normed.deinit();
    var sub_out = try device.allocPrivate(t_cal * d * @sizeOf(f32));
    defer sub_out.deinit();

    var qkv_buf = try device.allocPrivate(t_cal * conv_dim * @sizeOf(f32));
    defer qkv_buf.deinit();
    var qkv_conv_buf = try device.allocPrivate(t_cal * conv_dim * @sizeOf(f32));
    defer qkv_conv_buf.deinit();
    var z_buf = try device.allocPrivate(t_cal * val_dim * @sizeOf(f32));
    defer z_buf.deinit();
    var a_buf = try device.allocPrivate(t_cal * hv * @sizeOf(f32));
    defer a_buf.deinit();
    var b_buf = try device.allocPrivate(t_cal * hv * @sizeOf(f32));
    defer b_buf.deinit();
    var gdn_out = try device.allocShared(t_cal * val_dim * @sizeOf(f32));
    defer gdn_out.deinit();
    var gdn_conv_state = try device.allocShared(conv_dim * ck * @sizeOf(f32));
    defer gdn_conv_state.deinit();
    var gdn_ssm_state = try device.allocShared(hv * d_k * d_v * @sizeOf(f32));
    defer gdn_ssm_state.deinit();

    var q_gate_buf = try device.allocPrivate(t_cal * q_proj_out * @sizeOf(f32));
    defer q_gate_buf.deinit();
    var q_buf = try device.allocPrivate(t_cal * q_dim * @sizeOf(f32));
    defer q_buf.deinit();
    var gate_buf = try device.allocPrivate(t_cal * q_dim * @sizeOf(f32));
    defer gate_buf.deinit();
    var k_buf = try device.allocPrivate(t_cal * kv_dim * @sizeOf(f32));
    defer k_buf.deinit();
    var v_buf = try device.allocPrivate(t_cal * kv_dim * @sizeOf(f32));
    defer v_buf.deinit();
    var attn_out = try device.allocShared(t_cal * q_dim * @sizeOf(f32));
    defer attn_out.deinit();

    var ffn_gate = try device.allocShared(t_cal * ff * @sizeOf(f32));
    defer ffn_gate.deinit();
    var ffn_up = try device.allocPrivate(t_cal * ff * @sizeOf(f32));
    defer ffn_up.deinit();

    // Single reusable Hessian buffer sized to the largest input dimension across all 4 groups
    const max_k = @max(@max(d, ff), @max(val_dim, q_dim));
    const hessian_scratch = try allocator.alloc(f64, (max_k / B) * B * B);
    defer allocator.free(hessian_scratch);

    var snb: [256]u8 = undefined;
    var dnb: [80]u8 = undefined;

    for (0..cfg.num_hidden_layers) |li| {
        const is_last_layer = (li + 1 == cfg.num_hidden_layers);

        const in_norm_h = try readTensorFolded(allocator, st, std.fmt.bufPrint(&snb, "{s}layers.{d}.input_layernorm.weight", .{ prefix, li }) catch return error.InvalidConfig, d, true);
        defer allocator.free(in_norm_h);
        try writer.writeF32Tensor(std.fmt.bufPrint(&dnb, "L{d}.in_norm", .{li}) catch return error.CorruptTensorTable, in_norm_h);
        var in_norm = try gdn_metal.uploadF32Buffer(device, in_norm_h, .private);
        defer in_norm.deinit();

        const post_norm_h = try readTensorFolded(allocator, st, std.fmt.bufPrint(&snb, "{s}layers.{d}.post_attention_layernorm.weight", .{ prefix, li }) catch return error.InvalidConfig, d, true);
        defer allocator.free(post_norm_h);
        try writer.writeF32Tensor(std.fmt.bufPrint(&dnb, "L{d}.post_norm", .{li}) catch return error.CorruptTensorTable, post_norm_h);
        var post_norm = try gdn_metal.uploadF32Buffer(device, post_norm_h, .private);
        defer post_norm.deinit();

        // Group 1 input: normed = RMSNorm(hidden_a, in_norm)
        {
            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoder();
            errdefer enc.end();
            try photon_kernels.encodeRmsNorm(&enc, BufferSlice.whole(&hidden_a), BufferSlice.whole(&in_norm), BufferSlice.whole(&normed), t_cal, d, cfg.rms_norm_eps);
            enc.end();
            _ = try cmd.commitAndWait(null, "qwen38_gptq_in_norm");
        }
        const h_d = hessian_scratch[0 .. (d / B) * B * B];
        try accumulateRotatedHessians(allocator, try normed.asSliceConst(f32), t_cal, d, h_d);
        var plan_in = try core.quant.Hint8GptqPlan.init(allocator, h_d, d, damp_ratio);
        defer plan_in.deinit(allocator);

        switch (cfg.layer_types[li]) {
            .linear_attention => {
                var in_qkv = (try streamAndPackGptqLinearWithPlan(allocator, device, st, std.fmt.bufPrint(&snb, "{s}layers.{d}.linear_attn.in_proj_qkv.weight", .{ prefix, li }) catch return error.InvalidConfig, writer, std.fmt.bufPrint(&dnb, "L{d}.in_qkv", .{li}) catch return error.CorruptTensorTable, &plan_in, conv_dim, d, true)).?;
                defer in_qkv.deinit();
                var in_z = (try streamAndPackGptqLinearWithPlan(allocator, device, st, std.fmt.bufPrint(&snb, "{s}layers.{d}.linear_attn.in_proj_z.weight", .{ prefix, li }) catch return error.InvalidConfig, writer, std.fmt.bufPrint(&dnb, "L{d}.in_z", .{li}) catch return error.CorruptTensorTable, &plan_in, val_dim, d, true)).?;
                defer in_z.deinit();
                var in_a = (try streamAndPackGptqLinearWithPlan(allocator, device, st, std.fmt.bufPrint(&snb, "{s}layers.{d}.linear_attn.in_proj_a.weight", .{ prefix, li }) catch return error.InvalidConfig, writer, std.fmt.bufPrint(&dnb, "L{d}.in_a", .{li}) catch return error.CorruptTensorTable, &plan_in, hv, d, true)).?;
                defer in_a.deinit();
                var in_b = (try streamAndPackGptqLinearWithPlan(allocator, device, st, std.fmt.bufPrint(&snb, "{s}layers.{d}.linear_attn.in_proj_b.weight", .{ prefix, li }) catch return error.InvalidConfig, writer, std.fmt.bufPrint(&dnb, "L{d}.in_b", .{li}) catch return error.CorruptTensorTable, &plan_in, hv, d, true)).?;
                defer in_b.deinit();

                const conv1d_h = try readTensorFolded(allocator, st, std.fmt.bufPrint(&snb, "{s}layers.{d}.linear_attn.conv1d.weight", .{ prefix, li }) catch return error.InvalidConfig, conv_dim * ck, false);
                defer allocator.free(conv1d_h);
                var conv1d = try gdn_metal.uploadF32Buffer(device, conv1d_h, .private);
                defer conv1d.deinit();
                const a_log_h = try readTensorFolded(allocator, st, std.fmt.bufPrint(&snb, "{s}layers.{d}.linear_attn.A_log", .{ prefix, li }) catch return error.InvalidConfig, hv, false);
                defer allocator.free(a_log_h);
                var a_log = try gdn_metal.uploadF32Buffer(device, a_log_h, .private);
                defer a_log.deinit();
                const dt_bias_h = try readTensorFolded(allocator, st, std.fmt.bufPrint(&snb, "{s}layers.{d}.linear_attn.dt_bias", .{ prefix, li }) catch return error.InvalidConfig, hv, false);
                defer allocator.free(dt_bias_h);
                var dt_bias = try gdn_metal.uploadF32Buffer(device, dt_bias_h, .private);
                defer dt_bias.deinit();
                const norm_w_h = try readTensorFolded(allocator, st, std.fmt.bufPrint(&snb, "{s}layers.{d}.linear_attn.norm.weight", .{ prefix, li }) catch return error.InvalidConfig, d_v, false);
                defer allocator.free(norm_w_h);
                var norm_w = try gdn_metal.uploadF32Buffer(device, norm_w_h, .private);
                defer norm_w.deinit();

                @memset(try gdn_conv_state.asBytesMut(), 0);
                @memset(try gdn_ssm_state.asBytesMut(), 0);

                // Run GDN core to obtain Group 2 activations (`gdn_out [t_cal, val_dim]`)
                {
                    var cmd = try device.beginCommandBuffer();
                    defer cmd.deinit();
                    var enc = try cmd.beginComputeEncoder();
                    errdefer enc.end();
                    try gdn_metal.encodeLinearDispatch(photon_kernels, qwen38_kernels, int8_kernels, &enc, BufferSlice.whole(&normed), null, &in_qkv, BufferSlice.whole(&qkv_buf), t_cal, conv_dim, d);
                    try gdn_metal.encodeLinearDispatch(photon_kernels, qwen38_kernels, int8_kernels, &enc, BufferSlice.whole(&normed), null, &in_z, BufferSlice.whole(&z_buf), t_cal, val_dim, d);
                    try gdn_metal.encodeLinearDispatch(photon_kernels, qwen38_kernels, int8_kernels, &enc, BufferSlice.whole(&normed), null, &in_a, BufferSlice.whole(&a_buf), t_cal, hv, d);
                    try gdn_metal.encodeLinearDispatch(photon_kernels, qwen38_kernels, int8_kernels, &enc, BufferSlice.whole(&normed), null, &in_b, BufferSlice.whole(&b_buf), t_cal, hv, d);
                    enc.memoryBarrier();
                    try qwen38_kernels.encodeGdnConv1dSilu(&enc, BufferSlice.whole(&qkv_buf), BufferSlice.whole(&conv1d), BufferSlice.whole(&gdn_conv_state), BufferSlice.whole(&qkv_conv_buf), t_cal, conv_dim, ck);
                    enc.memoryBarrier();
                    try qwen38_kernels.encodeGdnStepOrPrefill(&enc, BufferSlice.whole(&qkv_conv_buf), BufferSlice.whole(&z_buf), BufferSlice.whole(&a_buf), BufferSlice.whole(&b_buf), BufferSlice.whole(&a_log), BufferSlice.whole(&dt_bias), BufferSlice.whole(&norm_w), BufferSlice.whole(&gdn_ssm_state), BufferSlice.whole(&gdn_out), t_cal, hk, hv, d_k, d_v, cfg.rms_norm_eps, true);
                    enc.end();
                    _ = try cmd.commitAndWait(null, "qwen38_gptq_gdn_core");
                }

                const h_val = hessian_scratch[0 .. (val_dim / B) * B * B];
                try accumulateRotatedHessians(allocator, try gdn_out.asSliceConst(f32), t_cal, val_dim, h_val);
                var out_proj = (try streamAndPackGptqLinear(allocator, device, st, std.fmt.bufPrint(&snb, "{s}layers.{d}.linear_attn.out_proj.weight", .{ prefix, li }) catch return error.InvalidConfig, writer, std.fmt.bufPrint(&dnb, "L{d}.out_proj", .{li}) catch return error.CorruptTensorTable, h_val, d, val_dim, damp_ratio, true)).?;
                defer out_proj.deinit();

                try writer.writeF32Tensor(std.fmt.bufPrint(&dnb, "L{d}.conv1d", .{li}) catch return error.CorruptTensorTable, conv1d_h);
                try writer.writeF32Tensor(std.fmt.bufPrint(&dnb, "L{d}.a_log", .{li}) catch return error.CorruptTensorTable, a_log_h);
                try writer.writeF32Tensor(std.fmt.bufPrint(&dnb, "L{d}.dt_bias", .{li}) catch return error.CorruptTensorTable, dt_bias_h);
                try writer.writeF32Tensor(std.fmt.bufPrint(&dnb, "L{d}.norm_w", .{li}) catch return error.CorruptTensorTable, norm_w_h);

                const cur_gpu = device.accounting.totalAllocatedBytes();
                if (cur_gpu > out_peak_gpu.*) out_peak_gpu.* = cur_gpu;

                // Residual + post_norm -> Group 3 activations (`normed [t_cal, d]`)
                {
                    var cmd = try device.beginCommandBuffer();
                    defer cmd.deinit();
                    var enc = try cmd.beginComputeEncoder();
                    errdefer enc.end();
                    try gdn_metal.encodeLinearAddResidualDispatch(photon_kernels, qwen38_kernels, int8_kernels, &enc, BufferSlice.whole(&gdn_out), null, &out_proj, BufferSlice.whole(&hidden_a), BufferSlice.whole(&sub_out), BufferSlice.whole(&hidden_b), t_cal, d, val_dim);
                    enc.memoryBarrier();
                    try photon_kernels.encodeRmsNorm(&enc, BufferSlice.whole(&hidden_b), BufferSlice.whole(&post_norm), BufferSlice.whole(&normed), t_cal, d, cfg.rms_norm_eps);
                    enc.end();
                    _ = try cmd.commitAndWait(null, "qwen38_gptq_gdn_post");
                }
            },
            .full_attention => {
                var q_proj = (try streamAndPackGptqLinearWithPlan(allocator, device, st, std.fmt.bufPrint(&snb, "{s}layers.{d}.self_attn.q_proj.weight", .{ prefix, li }) catch return error.InvalidConfig, writer, std.fmt.bufPrint(&dnb, "L{d}.q_proj", .{li}) catch return error.CorruptTensorTable, &plan_in, q_proj_out, d, true)).?;
                defer q_proj.deinit();
                var k_proj = (try streamAndPackGptqLinearWithPlan(allocator, device, st, std.fmt.bufPrint(&snb, "{s}layers.{d}.self_attn.k_proj.weight", .{ prefix, li }) catch return error.InvalidConfig, writer, std.fmt.bufPrint(&dnb, "L{d}.k_proj", .{li}) catch return error.CorruptTensorTable, &plan_in, kv_dim, d, true)).?;
                defer k_proj.deinit();
                var v_proj = (try streamAndPackGptqLinearWithPlan(allocator, device, st, std.fmt.bufPrint(&snb, "{s}layers.{d}.self_attn.v_proj.weight", .{ prefix, li }) catch return error.InvalidConfig, writer, std.fmt.bufPrint(&dnb, "L{d}.v_proj", .{li}) catch return error.CorruptTensorTable, &plan_in, kv_dim, d, true)).?;
                defer v_proj.deinit();

                const q_norm_h = try readTensorFolded(allocator, st, std.fmt.bufPrint(&snb, "{s}layers.{d}.self_attn.q_norm.weight", .{ prefix, li }) catch return error.InvalidConfig, hd, true);
                defer allocator.free(q_norm_h);
                var q_norm = try gdn_metal.uploadF32Buffer(device, q_norm_h, .private);
                defer q_norm.deinit();
                const k_norm_h = try readTensorFolded(allocator, st, std.fmt.bufPrint(&snb, "{s}layers.{d}.self_attn.k_norm.weight", .{ prefix, li }) catch return error.InvalidConfig, hd, true);
                defer allocator.free(k_norm_h);
                var k_norm = try gdn_metal.uploadF32Buffer(device, k_norm_h, .private);
                defer k_norm.deinit();

                // Run full attention core to obtain Group 2 activations (`attn_out [t_cal, q_dim]`)
                {
                    var cmd = try device.beginCommandBuffer();
                    defer cmd.deinit();
                    var enc = try cmd.beginComputeEncoder();
                    errdefer enc.end();
                    if (cfg.attn_output_gate) {
                        try gdn_metal.encodeLinearDispatch(photon_kernels, qwen38_kernels, int8_kernels, &enc, BufferSlice.whole(&normed), null, &q_proj, BufferSlice.whole(&q_gate_buf), t_cal, q_proj_out, d);
                    } else {
                        try gdn_metal.encodeLinearDispatch(photon_kernels, qwen38_kernels, int8_kernels, &enc, BufferSlice.whole(&normed), null, &q_proj, BufferSlice.whole(&q_buf), t_cal, q_dim, d);
                    }
                    try gdn_metal.encodeLinearDispatch(photon_kernels, qwen38_kernels, int8_kernels, &enc, BufferSlice.whole(&normed), null, &k_proj, BufferSlice.whole(&k_buf), t_cal, kv_dim, d);
                    try gdn_metal.encodeLinearDispatch(photon_kernels, qwen38_kernels, int8_kernels, &enc, BufferSlice.whole(&normed), null, &v_proj, BufferSlice.whole(&v_buf), t_cal, kv_dim, d);
                    enc.memoryBarrier();
                    if (cfg.attn_output_gate) {
                        try qwen38_kernels.encodeSplitQGate(&enc, BufferSlice.whole(&q_gate_buf), BufferSlice.whole(&q_buf), BufferSlice.whole(&gate_buf), t_cal, n_heads, hd);
                        enc.memoryBarrier();
                    }
                    try photon_kernels.encodeRmsNorm(&enc, BufferSlice.whole(&q_buf), BufferSlice.whole(&q_norm), BufferSlice.whole(&q_buf), t_cal * n_heads, hd, cfg.rms_norm_eps);
                    try photon_kernels.encodeRmsNorm(&enc, BufferSlice.whole(&k_buf), BufferSlice.whole(&k_norm), BufferSlice.whole(&k_buf), t_cal * n_kv, hd, cfg.rms_norm_eps);
                    enc.memoryBarrier();
                    try qwen38_kernels.encodePartialRopeInPlace(&enc, BufferSlice.whole(&q_buf), t_cal, n_heads, hd, rdim, 0, cfg.rope_theta);
                    try qwen38_kernels.encodePartialRopeInPlace(&enc, BufferSlice.whole(&k_buf), t_cal, n_kv, hd, rdim, 0, cfg.rope_theta);
                    enc.memoryBarrier();
                    try photon_kernels.encodeCausalSdpa(&enc, BufferSlice.whole(&q_buf), BufferSlice.whole(&k_buf), BufferSlice.whole(&v_buf), BufferSlice.whole(&attn_out), t_cal, t_cal, n_heads, n_kv, hd, 0);
                    enc.memoryBarrier();
                    if (cfg.attn_output_gate) {
                        try qwen38_kernels.encodeApplySigmoidGate(&enc, BufferSlice.whole(&attn_out), BufferSlice.whole(&gate_buf), t_cal * q_dim);
                    }
                    enc.end();
                    _ = try cmd.commitAndWait(null, "qwen38_gptq_attn_core");
                }

                const h_q = hessian_scratch[0 .. (q_dim / B) * B * B];
                try accumulateRotatedHessians(allocator, try attn_out.asSliceConst(f32), t_cal, q_dim, h_q);
                var o_proj = (try streamAndPackGptqLinear(allocator, device, st, std.fmt.bufPrint(&snb, "{s}layers.{d}.self_attn.o_proj.weight", .{ prefix, li }) catch return error.InvalidConfig, writer, std.fmt.bufPrint(&dnb, "L{d}.o_proj", .{li}) catch return error.CorruptTensorTable, h_q, d, q_dim, damp_ratio, true)).?;
                defer o_proj.deinit();

                try writer.writeF32Tensor(std.fmt.bufPrint(&dnb, "L{d}.q_norm", .{li}) catch return error.CorruptTensorTable, q_norm_h);
                try writer.writeF32Tensor(std.fmt.bufPrint(&dnb, "L{d}.k_norm", .{li}) catch return error.CorruptTensorTable, k_norm_h);

                const cur_gpu = device.accounting.totalAllocatedBytes();
                if (cur_gpu > out_peak_gpu.*) out_peak_gpu.* = cur_gpu;

                // Residual + post_norm -> Group 3 activations (`normed [t_cal, d]`)
                {
                    var cmd = try device.beginCommandBuffer();
                    defer cmd.deinit();
                    var enc = try cmd.beginComputeEncoder();
                    errdefer enc.end();
                    try gdn_metal.encodeLinearAddResidualDispatch(photon_kernels, qwen38_kernels, int8_kernels, &enc, BufferSlice.whole(&attn_out), null, &o_proj, BufferSlice.whole(&hidden_a), BufferSlice.whole(&sub_out), BufferSlice.whole(&hidden_b), t_cal, d, q_dim);
                    enc.memoryBarrier();
                    try photon_kernels.encodeRmsNorm(&enc, BufferSlice.whole(&hidden_b), BufferSlice.whole(&post_norm), BufferSlice.whole(&normed), t_cal, d, cfg.rms_norm_eps);
                    enc.end();
                    _ = try cmd.commitAndWait(null, "qwen38_gptq_attn_post");
                }
            },
        }

        // Group 3: MLP gate & up projections
        try accumulateRotatedHessians(allocator, try normed.asSliceConst(f32), t_cal, d, h_d);
        var plan_mlp = try core.quant.Hint8GptqPlan.init(allocator, h_d, d, damp_ratio);
        defer plan_mlp.deinit(allocator);
        var mlp_gate = (try streamAndPackGptqLinearWithPlan(allocator, device, st, std.fmt.bufPrint(&snb, "{s}layers.{d}.mlp.gate_proj.weight", .{ prefix, li }) catch return error.InvalidConfig, writer, std.fmt.bufPrint(&dnb, "L{d}.mlp_gate", .{li}) catch return error.CorruptTensorTable, &plan_mlp, ff, d, true)).?;
        defer mlp_gate.deinit();
        var mlp_up = (try streamAndPackGptqLinearWithPlan(allocator, device, st, std.fmt.bufPrint(&snb, "{s}layers.{d}.mlp.up_proj.weight", .{ prefix, li }) catch return error.InvalidConfig, writer, std.fmt.bufPrint(&dnb, "L{d}.mlp_up", .{li}) catch return error.CorruptTensorTable, &plan_mlp, ff, d, true)).?;
        defer mlp_up.deinit();

        // Compute Group 4 activations (`ffn_gate = SiLU(gate) * up [t_cal, ff]`)
        {
            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoder();
            errdefer enc.end();
            try gdn_metal.encodeLinearDispatch(photon_kernels, qwen38_kernels, int8_kernels, &enc, BufferSlice.whole(&normed), null, &mlp_gate, BufferSlice.whole(&ffn_gate), t_cal, ff, d);
            try gdn_metal.encodeLinearDispatch(photon_kernels, qwen38_kernels, int8_kernels, &enc, BufferSlice.whole(&normed), null, &mlp_up, BufferSlice.whole(&ffn_up), t_cal, ff, d);
            enc.memoryBarrier();
            try photon_kernels.encodeSiluMul(&enc, BufferSlice.whole(&ffn_gate), BufferSlice.whole(&ffn_up), BufferSlice.whole(&ffn_gate), t_cal * ff);
            enc.end();
            _ = try cmd.commitAndWait(null, "qwen38_gptq_mlp_swiglu");
        }

        const h_ff = hessian_scratch[0 .. (ff / B) * B * B];
        try accumulateRotatedHessians(allocator, try ffn_gate.asSliceConst(f32), t_cal, ff, h_ff);
        var mlp_down_opt = try streamAndPackGptqLinear(allocator, device, st, std.fmt.bufPrint(&snb, "{s}layers.{d}.mlp.down_proj.weight", .{ prefix, li }) catch return error.InvalidConfig, writer, std.fmt.bufPrint(&dnb, "L{d}.mlp_down", .{li}) catch return error.CorruptTensorTable, h_ff, d, ff, damp_ratio, !is_last_layer);
        defer if (mlp_down_opt) |*md| md.deinit();

        if (mlp_down_opt) |*mlp_down| {
            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoder();
            errdefer enc.end();
            try gdn_metal.encodeLinearAddResidualDispatch(photon_kernels, qwen38_kernels, int8_kernels, &enc, BufferSlice.whole(&ffn_gate), null, mlp_down, BufferSlice.whole(&hidden_b), BufferSlice.whole(&sub_out), BufferSlice.whole(&hidden_a), t_cal, d, ff);
            enc.end();
            _ = try cmd.commitAndWait(null, "qwen38_gptq_mlp_down");
        }
    }
}

fn streamF32Tensor(
    allocator: std.mem.Allocator,
    st: *const StreamingSafetensors,
    src_name: []const u8,
    writer: *q38p_io.Q38pStreamWriter,
    dst_name: []const u8,
    expected_len: usize,
    fold_plus_one: bool,
) ConvertError!void {
    const data = try readTensorFolded(allocator, st, src_name, expected_len, fold_plus_one);
    defer allocator.free(data);
    try writer.writeF32Tensor(dst_name, data);
}

/// Streams an arbitrary BF16/F16/F32 tensor from safetensors -> `.f16` on disk in bounded chunks
/// (`<= 16 MiB` host scratch), avoiding full-tensor host expansion for large vision/drafter matrices.
fn streamF16TensorChunked(
    allocator: std.mem.Allocator,
    st: *const StreamingSafetensors,
    src_name: []const u8,
    writer: *q38p_io.Q38pStreamWriter,
    dst_name: []const u8,
    total_elems: usize,
) ConvertError!void {
    const chunk_elems: usize = @min(total_elems, @as(usize, 4 * 1024 * 1024));
    const f32_buf = try allocator.alloc(f32, chunk_elems);
    defer allocator.free(f32_buf);
    const f16_buf = try allocator.alloc(u16, chunk_elems);
    defer allocator.free(f16_buf);

    var done: usize = 0;
    while (done < total_elems) {
        const take: usize = @min(chunk_elems, total_elems - done);
        try st.readTensorSliceAsF32(src_name, done, f32_buf[0..take]);
        try q38p_io.f32SliceToF16Bits(f32_buf[0..take], f16_buf[0..take]);
        try writer.writeTensorChunk(dst_name, std.mem.sliceAsBytes(f16_buf[0..take]));
        done += take;
    }
}

fn checkStShape1d(st: *const StreamingSafetensors, name: []const u8, d0: usize) ConvertError!void {
    const loc = st.findTensor(name) orelse return error.MissingTensor;
    if (loc.shape.len != 1 or loc.shape[0] != d0) return error.TensorShapeMismatch;
}

fn checkStShape2d(st: *const StreamingSafetensors, name: []const u8, d0: usize, d1: usize) ConvertError!void {
    const loc = st.findTensor(name) orelse return error.MissingTensor;
    if (loc.shape.len != 2 or loc.shape[0] != d0 or loc.shape[1] != d1) return error.TensorShapeMismatch;
}

fn checkStShape3d(st: *const StreamingSafetensors, name: []const u8, d0: usize, d1: usize, d2: usize) ConvertError!void {
    const loc = st.findTensor(name) orelse return error.MissingTensor;
    if (loc.shape.len != 3 or loc.shape[0] != d0 or loc.shape[1] != d1 or loc.shape[2] != d2) return error.TensorShapeMismatch;
}

fn validateVisionSafetensors(
    st: *const StreamingSafetensors,
    meta: config_mod.VisionMetadata,
    vis_prefix: []const u8,
) ConvertError!void {
    try meta.validate();
    const d = meta.hidden_size;
    const ff = meta.intermediate_size;
    const merged_d = meta.mergedHiddenSize();
    const out_d = meta.out_hidden_size;
    const patch_in = meta.patchInputDim();

    var nb: [256]u8 = undefined;
    const patch_w_name = std.fmt.bufPrint(&nb, "{s}patch_embed.proj.weight", .{vis_prefix}) catch return error.InvalidConfig;
    const patch_w = st.findTensor(patch_w_name) orelse return error.MissingTensor;
    const valid_patch_shape = (patch_w.shape.len == 5 and
        patch_w.shape[0] == d and
        patch_w.shape[1] == meta.in_channels and
        patch_w.shape[2] == meta.temporal_patch_size and
        patch_w.shape[3] == meta.patch_size and
        patch_w.shape[4] == meta.patch_size) or
        (patch_w.shape.len == 2 and patch_w.shape[0] == d and patch_w.shape[1] == patch_in);
    if (!valid_patch_shape) return error.TensorShapeMismatch;

    try checkStShape1d(st, std.fmt.bufPrint(&nb, "{s}patch_embed.proj.bias", .{vis_prefix}) catch return error.InvalidConfig, d);
    try checkStShape2d(st, std.fmt.bufPrint(&nb, "{s}pos_embed.weight", .{vis_prefix}) catch return error.InvalidConfig, meta.num_position_embeddings, d);

    for (0..meta.depth) |bi| {
        try checkStShape1d(st, std.fmt.bufPrint(&nb, "{s}blocks.{d}.norm1.weight", .{ vis_prefix, bi }) catch return error.InvalidConfig, d);
        try checkStShape1d(st, std.fmt.bufPrint(&nb, "{s}blocks.{d}.norm1.bias", .{ vis_prefix, bi }) catch return error.InvalidConfig, d);
        try checkStShape2d(st, std.fmt.bufPrint(&nb, "{s}blocks.{d}.attn.qkv.weight", .{ vis_prefix, bi }) catch return error.InvalidConfig, 3 * d, d);
        try checkStShape1d(st, std.fmt.bufPrint(&nb, "{s}blocks.{d}.attn.qkv.bias", .{ vis_prefix, bi }) catch return error.InvalidConfig, 3 * d);
        try checkStShape2d(st, std.fmt.bufPrint(&nb, "{s}blocks.{d}.attn.proj.weight", .{ vis_prefix, bi }) catch return error.InvalidConfig, d, d);
        try checkStShape1d(st, std.fmt.bufPrint(&nb, "{s}blocks.{d}.attn.proj.bias", .{ vis_prefix, bi }) catch return error.InvalidConfig, d);
        try checkStShape1d(st, std.fmt.bufPrint(&nb, "{s}blocks.{d}.norm2.weight", .{ vis_prefix, bi }) catch return error.InvalidConfig, d);
        try checkStShape1d(st, std.fmt.bufPrint(&nb, "{s}blocks.{d}.norm2.bias", .{ vis_prefix, bi }) catch return error.InvalidConfig, d);
        try checkStShape2d(st, std.fmt.bufPrint(&nb, "{s}blocks.{d}.mlp.linear_fc1.weight", .{ vis_prefix, bi }) catch return error.InvalidConfig, ff, d);
        try checkStShape1d(st, std.fmt.bufPrint(&nb, "{s}blocks.{d}.mlp.linear_fc1.bias", .{ vis_prefix, bi }) catch return error.InvalidConfig, ff);
        try checkStShape2d(st, std.fmt.bufPrint(&nb, "{s}blocks.{d}.mlp.linear_fc2.weight", .{ vis_prefix, bi }) catch return error.InvalidConfig, d, ff);
        try checkStShape1d(st, std.fmt.bufPrint(&nb, "{s}blocks.{d}.mlp.linear_fc2.bias", .{ vis_prefix, bi }) catch return error.InvalidConfig, d);
    }

    try checkStShape1d(st, std.fmt.bufPrint(&nb, "{s}merger.norm.weight", .{vis_prefix}) catch return error.InvalidConfig, d);
    try checkStShape1d(st, std.fmt.bufPrint(&nb, "{s}merger.norm.bias", .{vis_prefix}) catch return error.InvalidConfig, d);
    try checkStShape2d(st, std.fmt.bufPrint(&nb, "{s}merger.linear_fc1.weight", .{vis_prefix}) catch return error.InvalidConfig, merged_d, merged_d);
    try checkStShape1d(st, std.fmt.bufPrint(&nb, "{s}merger.linear_fc1.bias", .{vis_prefix}) catch return error.InvalidConfig, merged_d);
    try checkStShape2d(st, std.fmt.bufPrint(&nb, "{s}merger.linear_fc2.weight", .{vis_prefix}) catch return error.InvalidConfig, out_d, merged_d);
    try checkStShape1d(st, std.fmt.bufPrint(&nb, "{s}merger.linear_fc2.bias", .{vis_prefix}) catch return error.InvalidConfig, out_d);
}

fn validateDFlash2Safetensors(
    st: *const StreamingSafetensors,
    df_cfg: dflash2.DFlash2Config,
) ConvertError!void {
    try df_cfg.validate();
    const d = df_cfg.hidden_size;
    const ff = df_cfg.intermediate_size;
    const q_dim = df_cfg.qDim();
    const kv_dim = df_cfg.kvDim();
    const hd = df_cfg.head_dim;
    const r = df_cfg.selector_rank;
    const cproj = df_cfg.convProjOutDim();

    try checkStShape2d(st, "fc.weight", d, df_cfg.fcInDim());
    try checkStShape1d(st, "hidden_norm.weight", d);
    try checkStShape1d(st, "norm.weight", d);
    try checkStShape2d(st, "candidate_selector.hidden_projection.weight", r, d);
    try checkStShape2d(st, "candidate_selector.predecessor_codebook", df_cfg.vocab_size, r);
    try checkStShape2d(st, "candidate_selector.successor_codebook", df_cfg.vocab_size, r);

    var nb: [256]u8 = undefined;
    for (0..df_cfg.num_hidden_layers) |li| {
        try checkStShape1d(st, std.fmt.bufPrint(&nb, "layers.{d}.input_layernorm.weight", .{li}) catch return error.InvalidConfig, d);
        try checkStShape1d(st, std.fmt.bufPrint(&nb, "layers.{d}.post_attention_layernorm.weight", .{li}) catch return error.InvalidConfig, d);
        try checkStShape3d(st, std.fmt.bufPrint(&nb, "layers.{d}.attention_conv.base_kernel", .{li}) catch return error.InvalidConfig, 2, 2, d);
        try checkStShape2d(st, std.fmt.bufPrint(&nb, "layers.{d}.attention_conv.kernel_projection.weight", .{li}) catch return error.InvalidConfig, cproj, d);
        try checkStShape2d(st, std.fmt.bufPrint(&nb, "layers.{d}.self_attn.q_proj.weight", .{li}) catch return error.InvalidConfig, q_dim, d);
        try checkStShape2d(st, std.fmt.bufPrint(&nb, "layers.{d}.self_attn.k_proj.weight", .{li}) catch return error.InvalidConfig, kv_dim, d);
        try checkStShape2d(st, std.fmt.bufPrint(&nb, "layers.{d}.self_attn.v_proj.weight", .{li}) catch return error.InvalidConfig, kv_dim, d);
        try checkStShape2d(st, std.fmt.bufPrint(&nb, "layers.{d}.self_attn.o_proj.weight", .{li}) catch return error.InvalidConfig, d, q_dim);
        try checkStShape1d(st, std.fmt.bufPrint(&nb, "layers.{d}.self_attn.q_norm.weight", .{li}) catch return error.InvalidConfig, hd);
        try checkStShape1d(st, std.fmt.bufPrint(&nb, "layers.{d}.self_attn.k_norm.weight", .{li}) catch return error.InvalidConfig, hd);
        try checkStShape3d(st, std.fmt.bufPrint(&nb, "layers.{d}.mlp_conv.base_kernel", .{li}) catch return error.InvalidConfig, 2, 2, d);
        try checkStShape2d(st, std.fmt.bufPrint(&nb, "layers.{d}.mlp_conv.kernel_projection.weight", .{li}) catch return error.InvalidConfig, cproj, d);
        try checkStShape2d(st, std.fmt.bufPrint(&nb, "layers.{d}.mlp.gate_proj.weight", .{li}) catch return error.InvalidConfig, ff, d);
        try checkStShape2d(st, std.fmt.bufPrint(&nb, "layers.{d}.mlp.up_proj.weight", .{li}) catch return error.InvalidConfig, ff, d);
        try checkStShape2d(st, std.fmt.bufPrint(&nb, "layers.{d}.mlp.down_proj.weight", .{li}) catch return error.InvalidConfig, d, ff);
    }
}

fn streamVisionToWriter(
    allocator: std.mem.Allocator,
    st: *const StreamingSafetensors,
    meta: config_mod.VisionMetadata,
    vis_prefix: []const u8,
    writer: *q38p_io.Q38pStreamWriter,
) ConvertError!struct { tensors: usize, bytes: u64 } {
    const d = meta.hidden_size;
    const ff = meta.intermediate_size;
    const merged_d = meta.mergedHiddenSize();
    const out_d = meta.out_hidden_size;
    const patch_in = meta.patchInputDim();

    const start_idx = writer.next_tensor_idx;
    var snb: [256]u8 = undefined;
    var dnb: [80]u8 = undefined;

    try streamF16TensorChunked(allocator, st, std.fmt.bufPrint(&snb, "{s}patch_embed.proj.weight", .{vis_prefix}) catch return error.InvalidConfig, writer, "model.visual.patch_embed.proj.weight", d * patch_in);
    try streamF32Tensor(allocator, st, std.fmt.bufPrint(&snb, "{s}patch_embed.proj.bias", .{vis_prefix}) catch return error.InvalidConfig, writer, "model.visual.patch_embed.proj.bias", d, false);
    try streamF16TensorChunked(allocator, st, std.fmt.bufPrint(&snb, "{s}pos_embed.weight", .{vis_prefix}) catch return error.InvalidConfig, writer, "model.visual.pos_embed.weight", meta.num_position_embeddings * d);

    for (0..meta.depth) |bi| {
        try streamF32Tensor(allocator, st, std.fmt.bufPrint(&snb, "{s}blocks.{d}.norm1.weight", .{ vis_prefix, bi }) catch return error.InvalidConfig, writer, std.fmt.bufPrint(&dnb, "model.visual.blocks.{d}.norm1.weight", .{bi}) catch return error.CorruptTensorTable, d, false);
        try streamF32Tensor(allocator, st, std.fmt.bufPrint(&snb, "{s}blocks.{d}.norm1.bias", .{ vis_prefix, bi }) catch return error.InvalidConfig, writer, std.fmt.bufPrint(&dnb, "model.visual.blocks.{d}.norm1.bias", .{bi}) catch return error.CorruptTensorTable, d, false);
        try streamF16TensorChunked(allocator, st, std.fmt.bufPrint(&snb, "{s}blocks.{d}.attn.qkv.weight", .{ vis_prefix, bi }) catch return error.InvalidConfig, writer, std.fmt.bufPrint(&dnb, "model.visual.blocks.{d}.attn.qkv.weight", .{bi}) catch return error.CorruptTensorTable, 3 * d * d);
        try streamF32Tensor(allocator, st, std.fmt.bufPrint(&snb, "{s}blocks.{d}.attn.qkv.bias", .{ vis_prefix, bi }) catch return error.InvalidConfig, writer, std.fmt.bufPrint(&dnb, "model.visual.blocks.{d}.attn.qkv.bias", .{bi}) catch return error.CorruptTensorTable, 3 * d, false);
        try streamF16TensorChunked(allocator, st, std.fmt.bufPrint(&snb, "{s}blocks.{d}.attn.proj.weight", .{ vis_prefix, bi }) catch return error.InvalidConfig, writer, std.fmt.bufPrint(&dnb, "model.visual.blocks.{d}.attn.proj.weight", .{bi}) catch return error.CorruptTensorTable, d * d);
        try streamF32Tensor(allocator, st, std.fmt.bufPrint(&snb, "{s}blocks.{d}.attn.proj.bias", .{ vis_prefix, bi }) catch return error.InvalidConfig, writer, std.fmt.bufPrint(&dnb, "model.visual.blocks.{d}.attn.proj.bias", .{bi}) catch return error.CorruptTensorTable, d, false);
        try streamF32Tensor(allocator, st, std.fmt.bufPrint(&snb, "{s}blocks.{d}.norm2.weight", .{ vis_prefix, bi }) catch return error.InvalidConfig, writer, std.fmt.bufPrint(&dnb, "model.visual.blocks.{d}.norm2.weight", .{bi}) catch return error.CorruptTensorTable, d, false);
        try streamF32Tensor(allocator, st, std.fmt.bufPrint(&snb, "{s}blocks.{d}.norm2.bias", .{ vis_prefix, bi }) catch return error.InvalidConfig, writer, std.fmt.bufPrint(&dnb, "model.visual.blocks.{d}.norm2.bias", .{bi}) catch return error.CorruptTensorTable, d, false);
        try streamF16TensorChunked(allocator, st, std.fmt.bufPrint(&snb, "{s}blocks.{d}.mlp.linear_fc1.weight", .{ vis_prefix, bi }) catch return error.InvalidConfig, writer, std.fmt.bufPrint(&dnb, "model.visual.blocks.{d}.mlp.linear_fc1.weight", .{bi}) catch return error.CorruptTensorTable, ff * d);
        try streamF32Tensor(allocator, st, std.fmt.bufPrint(&snb, "{s}blocks.{d}.mlp.linear_fc1.bias", .{ vis_prefix, bi }) catch return error.InvalidConfig, writer, std.fmt.bufPrint(&dnb, "model.visual.blocks.{d}.mlp.linear_fc1.bias", .{bi}) catch return error.CorruptTensorTable, ff, false);
        try streamF16TensorChunked(allocator, st, std.fmt.bufPrint(&snb, "{s}blocks.{d}.mlp.linear_fc2.weight", .{ vis_prefix, bi }) catch return error.InvalidConfig, writer, std.fmt.bufPrint(&dnb, "model.visual.blocks.{d}.mlp.linear_fc2.weight", .{bi}) catch return error.CorruptTensorTable, d * ff);
        try streamF32Tensor(allocator, st, std.fmt.bufPrint(&snb, "{s}blocks.{d}.mlp.linear_fc2.bias", .{ vis_prefix, bi }) catch return error.InvalidConfig, writer, std.fmt.bufPrint(&dnb, "model.visual.blocks.{d}.mlp.linear_fc2.bias", .{bi}) catch return error.CorruptTensorTable, d, false);
    }

    try streamF32Tensor(allocator, st, std.fmt.bufPrint(&snb, "{s}merger.norm.weight", .{vis_prefix}) catch return error.InvalidConfig, writer, "model.visual.merger.norm.weight", d, false);
    try streamF32Tensor(allocator, st, std.fmt.bufPrint(&snb, "{s}merger.norm.bias", .{vis_prefix}) catch return error.InvalidConfig, writer, "model.visual.merger.norm.bias", d, false);
    try streamF16TensorChunked(allocator, st, std.fmt.bufPrint(&snb, "{s}merger.linear_fc1.weight", .{vis_prefix}) catch return error.InvalidConfig, writer, "model.visual.merger.linear_fc1.weight", merged_d * merged_d);
    try streamF32Tensor(allocator, st, std.fmt.bufPrint(&snb, "{s}merger.linear_fc1.bias", .{vis_prefix}) catch return error.InvalidConfig, writer, "model.visual.merger.linear_fc1.bias", merged_d, false);
    try streamF16TensorChunked(allocator, st, std.fmt.bufPrint(&snb, "{s}merger.linear_fc2.weight", .{vis_prefix}) catch return error.InvalidConfig, writer, "model.visual.merger.linear_fc2.weight", out_d * merged_d);
    try streamF32Tensor(allocator, st, std.fmt.bufPrint(&snb, "{s}merger.linear_fc2.bias", .{vis_prefix}) catch return error.InvalidConfig, writer, "model.visual.merger.linear_fc2.bias", out_d, false);

    const end_idx = writer.next_tensor_idx;
    var bytes: u64 = 0;
    for (writer.entries.items[start_idx..end_idx]) |*e| bytes += e.byte_len;
    return .{ .tensors = end_idx - start_idx, .bytes = bytes };
}

fn streamDFlash2ToWriter(
    allocator: std.mem.Allocator,
    st: *const StreamingSafetensors,
    df_cfg: dflash2.DFlash2Config,
    writer: *q38p_io.Q38pStreamWriter,
) ConvertError!struct { tensors: usize, bytes: u64 } {
    const d = df_cfg.hidden_size;
    const ff = df_cfg.intermediate_size;
    const q_dim = df_cfg.qDim();
    const kv_dim = df_cfg.kvDim();
    const hd = df_cfg.head_dim;
    const r = df_cfg.selector_rank;
    const cproj = df_cfg.convProjOutDim();

    const start_idx = writer.next_tensor_idx;
    var snb: [256]u8 = undefined;
    var dnb: [80]u8 = undefined;

    try streamF16TensorChunked(allocator, st, "fc.weight", writer, "dflash2.fc.weight", d * df_cfg.fcInDim());
    try streamF32Tensor(allocator, st, "hidden_norm.weight", writer, "dflash2.hidden_norm.weight", d, false);
    try streamF32Tensor(allocator, st, "norm.weight", writer, "dflash2.norm.weight", d, false);
    try streamF16TensorChunked(allocator, st, "candidate_selector.hidden_projection.weight", writer, "dflash2.candidate_selector.hidden_projection.weight", r * d);
    try streamF16TensorChunked(allocator, st, "candidate_selector.predecessor_codebook", writer, "dflash2.candidate_selector.predecessor_codebook", df_cfg.vocab_size * r);
    try streamF16TensorChunked(allocator, st, "candidate_selector.successor_codebook", writer, "dflash2.candidate_selector.successor_codebook", df_cfg.vocab_size * r);

    for (0..df_cfg.num_hidden_layers) |li| {
        try streamF32Tensor(allocator, st, std.fmt.bufPrint(&snb, "layers.{d}.input_layernorm.weight", .{li}) catch return error.InvalidConfig, writer, std.fmt.bufPrint(&dnb, "dflash2.layers.{d}.input_layernorm.weight", .{li}) catch return error.CorruptTensorTable, d, false);
        try streamF32Tensor(allocator, st, std.fmt.bufPrint(&snb, "layers.{d}.post_attention_layernorm.weight", .{li}) catch return error.InvalidConfig, writer, std.fmt.bufPrint(&dnb, "dflash2.layers.{d}.post_attention_layernorm.weight", .{li}) catch return error.CorruptTensorTable, d, false);
        try streamF32Tensor(allocator, st, std.fmt.bufPrint(&snb, "layers.{d}.attention_conv.base_kernel", .{li}) catch return error.InvalidConfig, writer, std.fmt.bufPrint(&dnb, "dflash2.layers.{d}.attention_conv.base_kernel", .{li}) catch return error.CorruptTensorTable, 4 * d, false);
        try streamF16TensorChunked(allocator, st, std.fmt.bufPrint(&snb, "layers.{d}.attention_conv.kernel_projection.weight", .{li}) catch return error.InvalidConfig, writer, std.fmt.bufPrint(&dnb, "dflash2.layers.{d}.attention_conv.kernel_projection.weight", .{li}) catch return error.CorruptTensorTable, cproj * d);
        try streamF16TensorChunked(allocator, st, std.fmt.bufPrint(&snb, "layers.{d}.self_attn.q_proj.weight", .{li}) catch return error.InvalidConfig, writer, std.fmt.bufPrint(&dnb, "dflash2.layers.{d}.self_attn.q_proj.weight", .{li}) catch return error.CorruptTensorTable, q_dim * d);
        try streamF16TensorChunked(allocator, st, std.fmt.bufPrint(&snb, "layers.{d}.self_attn.k_proj.weight", .{li}) catch return error.InvalidConfig, writer, std.fmt.bufPrint(&dnb, "dflash2.layers.{d}.self_attn.k_proj.weight", .{li}) catch return error.CorruptTensorTable, kv_dim * d);
        try streamF16TensorChunked(allocator, st, std.fmt.bufPrint(&snb, "layers.{d}.self_attn.v_proj.weight", .{li}) catch return error.InvalidConfig, writer, std.fmt.bufPrint(&dnb, "dflash2.layers.{d}.self_attn.v_proj.weight", .{li}) catch return error.CorruptTensorTable, kv_dim * d);
        try streamF16TensorChunked(allocator, st, std.fmt.bufPrint(&snb, "layers.{d}.self_attn.o_proj.weight", .{li}) catch return error.InvalidConfig, writer, std.fmt.bufPrint(&dnb, "dflash2.layers.{d}.self_attn.o_proj.weight", .{li}) catch return error.CorruptTensorTable, d * q_dim);
        try streamF32Tensor(allocator, st, std.fmt.bufPrint(&snb, "layers.{d}.self_attn.q_norm.weight", .{li}) catch return error.InvalidConfig, writer, std.fmt.bufPrint(&dnb, "dflash2.layers.{d}.self_attn.q_norm.weight", .{li}) catch return error.CorruptTensorTable, hd, false);
        try streamF32Tensor(allocator, st, std.fmt.bufPrint(&snb, "layers.{d}.self_attn.k_norm.weight", .{li}) catch return error.InvalidConfig, writer, std.fmt.bufPrint(&dnb, "dflash2.layers.{d}.self_attn.k_norm.weight", .{li}) catch return error.CorruptTensorTable, hd, false);
        try streamF32Tensor(allocator, st, std.fmt.bufPrint(&snb, "layers.{d}.mlp_conv.base_kernel", .{li}) catch return error.InvalidConfig, writer, std.fmt.bufPrint(&dnb, "dflash2.layers.{d}.mlp_conv.base_kernel", .{li}) catch return error.CorruptTensorTable, 4 * d, false);
        try streamF16TensorChunked(allocator, st, std.fmt.bufPrint(&snb, "layers.{d}.mlp_conv.kernel_projection.weight", .{li}) catch return error.InvalidConfig, writer, std.fmt.bufPrint(&dnb, "dflash2.layers.{d}.mlp_conv.kernel_projection.weight", .{li}) catch return error.CorruptTensorTable, cproj * d);
        try streamF16TensorChunked(allocator, st, std.fmt.bufPrint(&snb, "layers.{d}.mlp.gate_proj.weight", .{li}) catch return error.InvalidConfig, writer, std.fmt.bufPrint(&dnb, "dflash2.layers.{d}.mlp.gate_proj.weight", .{li}) catch return error.CorruptTensorTable, ff * d);
        try streamF16TensorChunked(allocator, st, std.fmt.bufPrint(&snb, "layers.{d}.mlp.up_proj.weight", .{li}) catch return error.InvalidConfig, writer, std.fmt.bufPrint(&dnb, "dflash2.layers.{d}.mlp.up_proj.weight", .{li}) catch return error.CorruptTensorTable, ff * d);
        try streamF16TensorChunked(allocator, st, std.fmt.bufPrint(&snb, "layers.{d}.mlp.down_proj.weight", .{li}) catch return error.InvalidConfig, writer, std.fmt.bufPrint(&dnb, "dflash2.layers.{d}.mlp.down_proj.weight", .{li}) catch return error.CorruptTensorTable, d * ff);
    }

    const end_idx = writer.next_tensor_idx;
    var bytes: u64 = 0;
    for (writer.entries.items[start_idx..end_idx]) |*e| bytes += e.byte_len;
    return .{ .tensors = end_idx - start_idx, .bytes = bytes };
}

/// Streams a huge 2D table `[rows, cols]` (`embed_tokens` or `lm_head`) row-by-row in `4096`-row chunks
/// so peak host RAM stays `< 100 MiB` even for `248,320 x 5,120`!
fn streamEmbedTable(
    allocator: std.mem.Allocator,
    st: *const StreamingSafetensors,
    src_name: []const u8,
    writer: *q38p_io.Q38pStreamWriter,
    rows: usize,
    cols: usize,
    as_f16: bool,
) ConvertError!void {
    const chunk_rows: usize = @min(rows, @as(usize, 4096));
    const f32_buf = try allocator.alloc(f32, chunk_rows * cols);
    defer allocator.free(f32_buf);
    const f16_buf: []u16 = if (as_f16) try allocator.alloc(u16, chunk_rows * cols) else &.{};
    defer if (as_f16) allocator.free(f16_buf);

    var r0: usize = 0;
    while (r0 < rows) {
        const take_rows: usize = @min(chunk_rows, rows - r0);
        const elems = take_rows * cols;
        try st.readTensorSliceAsF32(src_name, r0 * cols, f32_buf[0..elems]);
        if (as_f16) {
            try q38p_io.f32SliceToF16Bits(f32_buf[0..elems], f16_buf[0..elems]);
            try writer.writeTensorChunk("embed_tokens", std.mem.sliceAsBytes(f16_buf[0..elems]));
        } else {
            try writer.writeTensorChunk("embed_tokens", std.mem.sliceAsBytes(f32_buf[0..elems]));
        }
        r0 += take_rows;
    }
}

fn streamQuantizedLmHead(
    allocator: std.mem.Allocator,
    st: *const StreamingSafetensors,
    src_name: []const u8,
    writer: *q38p_io.Q38pStreamWriter,
    rows: usize,
    cols: usize,
) ConvertError!void {
    const chunk_rows: usize = @min(rows, @as(usize, 4096));
    const f32_buf = try allocator.alloc(f32, chunk_rows * cols);
    defer allocator.free(f32_buf);
    const all_scales = try allocator.alloc(f32, rows);
    defer allocator.free(all_scales);

    var r0: usize = 0;
    while (r0 < rows) {
        const take_rows: usize = @min(chunk_rows, rows - r0);
        const elems = take_rows * cols;
        try st.readTensorSliceAsF32(src_name, r0 * cols, f32_buf[0..elems]);
        var q = try q38p_io.quantizeRowWiseI8Fast(allocator, f32_buf[0..elems], take_rows, cols);
        defer q.deinit();
        try writer.writeTensorChunk("lm_head.q", std.mem.sliceAsBytes(q.data));
        @memcpy(all_scales[r0 .. r0 + take_rows], q.scales);
        r0 += take_rows;
    }
    try writer.writeF32Tensor("lm_head.s", all_scales);
}

/// Computes exact Wu et al. distant attention mass outside `swa_window` for one full-attention layer
/// from host copies of `Q [q_samp, n_heads, hd]` (at positions `[t_start..t_cal)`) and `K [t_cal, n_kv, hd]`.
/// Also writes per-head distant mass into `head_masses [n_heads]`.
fn computeWuDistantMass(
    q_host: []const f32,
    k_host: []const f32,
    t_start: usize,
    q_samp: usize,
    n_heads: usize,
    n_kv: usize,
    hd: usize,
    swa_window: usize,
    head_masses: []f64,
) f64 {
    @memset(head_masses, 0.0);
    if (q_samp == 0 or n_heads == 0) return 0.0;
    const gqa = n_heads / n_kv;
    const scale: f64 = 1.0 / @sqrt(@as(f64, @floatFromInt(hd)));

    for (0..q_samp) |qi| {
        const t = t_start + qi;
        const win_lo: usize = if (t > swa_window) (t - swa_window) else (t / 2);
        if (win_lo == 0) continue;

        for (0..n_heads) |h| {
            const kvh = h / gqa;
            const q_vec = q_host[(qi * n_heads + h) * hd ..][0..hd];

            var max_s: f64 = -std.math.inf(f64);
            // Pass 1: max logit
            for (0..t + 1) |j| {
                const k_vec = k_host[(j * n_kv + kvh) * hd ..][0..hd];
                var dot: f64 = 0.0;
                for (0..hd) |k| dot += @as(f64, q_vec[k]) * @as(f64, k_vec[k]);
                const s = dot * scale;
                if (s > max_s) max_s = s;
            }
            // Pass 2: sum exp & distant mass (`j < win_lo`)
            var sum_all: f64 = 0.0;
            var sum_dist: f64 = 0.0;
            for (0..t + 1) |j| {
                const k_vec = k_host[(j * n_kv + kvh) * hd ..][0..hd];
                var dot: f64 = 0.0;
                for (0..hd) |k| dot += @as(f64, q_vec[k]) * @as(f64, k_vec[k]);
                const w = @exp(dot * scale - max_s);
                sum_all += w;
                if (j < win_lo) sum_dist += w;
            }
            if (sum_all > 0.0) {
                head_masses[h] += sum_dist / sum_all;
            }
        }
    }

    var total: f64 = 0.0;
    for (0..n_heads) |h| {
        head_masses[h] /= @as(f64, @floatFromInt(q_samp));
        total += head_masses[h];
    }
    return total / @as(f64, @floatFromInt(n_heads));
}

/// Runs streaming 1-layer-at-a-time GPU calibration (`T_cal` tokens, `< 4 GiB` UMA) across all layers
/// of a Hugging Face `Qwen3_5` / `Qwen3.8-27B` checkpoint, producing:
/// - Top `N_enc` retrieval-ranked full-attention layers (`Wu et al.`)
/// - Calibrated `HybridCoarseHostWeights` (Prior-Centered Woodbury Dual Ridge + BOS-sink `conv[1]` + WSP-3 Pullback Indexer!)
fn runStreamingCalibration(
    allocator: std.mem.Allocator,
    device: *Device,
    photon_kernels: *const PhotonKernelLib,
    qwen38_kernels: *const Qwen38KernelLib,
    int8_kernels: *const Int8KernelLib,
    st: *const StreamingSafetensors,
    cfg: *const Qwen38Config,
    hcfg: Qwen38HybridPhotonConfig,
    prefix: []const u8,
    embed_name: []const u8,
    cal_tokens: []const u32,
    bos_id: u32,
    opts: ConvertOptions,
    out_selected: *[16]u32,
    out_selected_count: *usize,
    out_peak_gpu: *u64,
) ConvertError!HybridCoarseHostWeights {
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
    const t_cal = cal_tokens.len;

    // Load BOS embedding row `[D]` directly from disk (20 KiB!)
    const bos_embed = try allocator.alloc(f32, d);
    defer allocator.free(bos_embed);
    try st.readTensorSliceAsF32(embed_name, @as(usize, bos_id) * d, bos_embed);

    // Allocate HybridCoarseHostWeights (BOS-sink initialized by default)
    const exp_dim = hcfg.prefix_len * d;
    const idx_total = hcfg.indexer_heads * hcfg.indexer_dim;
    const converter_w = try allocator.alloc(f32, exp_dim * d);
    errdefer allocator.free(converter_w);
    @memset(converter_w, 0.0);
    const converter_b = try allocator.alloc(f32, exp_dim);
    errdefer allocator.free(converter_b);
    for (0..hcfg.prefix_len) |r| @memcpy(converter_b[r * d ..][0..d], bos_embed);
    const enc_norm = try allocator.alloc(f32, d);
    errdefer allocator.free(enc_norm);
    @memset(enc_norm, 1.0);
    const enc_proj = try allocator.alloc(f32, d * d);
    errdefer allocator.free(enc_proj);
    @memset(enc_proj, 0.0);
    const idx_w_q = try allocator.alloc(f32, idx_total * d);
    errdefer allocator.free(idx_w_q);
    @memset(idx_w_q, 0.0);
    const idx_w_k = try allocator.alloc(f32, idx_total * d);
    errdefer allocator.free(idx_w_k);
    @memset(idx_w_k, 0.0);
    const idx_w_head = try allocator.alloc(f32, hcfg.indexer_heads);
    errdefer allocator.free(idx_w_head);
    for (idx_w_head) |*v| v.* = 1.0 / @as(f32, @floatFromInt(hcfg.indexer_heads));

    // Collect full-attention layer indices
    var full_indices: std.ArrayList(usize) = .empty;
    defer full_indices.deinit(allocator);
    for (cfg.layer_types, 0..) |lt, li| {
        if (lt == .full_attention) try full_indices.append(allocator, li);
    }

    const n_enc: usize = @min(@min(opts.coarse_layers, full_indices.items.len), @as(usize, 16));
    out_selected_count.* = n_enc;

    // Fast path when calib_tokens == 0: evenly spaced full-attention layers + exact BOS-sink prior!
    if (t_cal == 0 or full_indices.items.len == 0) {
        for (0..n_enc) |ci| {
            const pick = (ci * full_indices.items.len) / @max(@as(usize, 1), n_enc);
            out_selected[ci] = @intCast(full_indices.items[pick]);
        }
        // Deterministic orthogonal-like tiny indexer weights
        const s_idx: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(d)));
        for (0..idx_total) |r| {
            idx_w_q[r * d + (r % d)] = s_idx;
            idx_w_k[r * d + (r % d)] = s_idx;
        }
        return .{
            .allocator = allocator,
            .d_model = d,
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

    // Load initial calibration embeddings [T_cal, D] directly from shard (e.g. 512 * 5120 * 4 = 10 MiB!)
    const init_emb = try allocator.alloc(f32, t_cal * d);
    defer allocator.free(init_emb);
    for (cal_tokens, 0..) |tok, ti| {
        try st.readTensorSliceAsF32(embed_name, @as(usize, tok) * d, init_emb[ti * d ..][0..d]);
    }

    // Allocate reusable calibration GPU scratch buffers for T_cal tokens (< 200 MiB total at T_cal = 512!)
    var hidden_a = try gdn_metal.uploadF32Buffer(device, init_emb, .shared);
    defer hidden_a.deinit();
    var hidden_b = try device.allocPrivate(t_cal * d * @sizeOf(f32));
    defer hidden_b.deinit();
    var normed = try device.allocPrivate(t_cal * d * @sizeOf(f32));
    defer normed.deinit();
    var normed_f16 = try device.allocPrivate(t_cal * d * @sizeOf(u16));
    defer normed_f16.deinit();
    var sub_out = try device.allocPrivate(t_cal * d * @sizeOf(f32));
    defer sub_out.deinit();
    var qkv_buf = try device.allocPrivate(t_cal * conv_dim * @sizeOf(f32));
    defer qkv_buf.deinit();
    var qkv_conv_buf = try device.allocPrivate(t_cal * conv_dim * @sizeOf(f32));
    defer qkv_conv_buf.deinit();
    var z_buf = try device.allocPrivate(t_cal * val_dim * @sizeOf(f32));
    defer z_buf.deinit();
    var a_buf = try device.allocPrivate(t_cal * hv * @sizeOf(f32));
    defer a_buf.deinit();
    var b_buf = try device.allocPrivate(t_cal * hv * @sizeOf(f32));
    defer b_buf.deinit();
    var gdn_out = try device.allocPrivate(t_cal * val_dim * @sizeOf(f32));
    defer gdn_out.deinit();
    var gdn_out_f16 = try device.allocPrivate(t_cal * val_dim * @sizeOf(u16));
    defer gdn_out_f16.deinit();
    var gdn_conv_state = try device.allocShared(conv_dim * ck * @sizeOf(f32));
    defer gdn_conv_state.deinit();
    var gdn_ssm_state = try device.allocShared(hv * d_k * d_v * @sizeOf(f32));
    defer gdn_ssm_state.deinit();

    var q_gate_buf = try device.allocPrivate(t_cal * q_proj_out * @sizeOf(f32));
    defer q_gate_buf.deinit();
    var q_buf = try device.allocShared(t_cal * q_dim * @sizeOf(f32));
    defer q_buf.deinit();
    var gate_buf = try device.allocPrivate(t_cal * q_dim * @sizeOf(f32));
    defer gate_buf.deinit();
    var k_buf = try device.allocShared(t_cal * kv_dim * @sizeOf(f32));
    defer k_buf.deinit();
    var v_buf = try device.allocPrivate(t_cal * kv_dim * @sizeOf(f32));
    defer v_buf.deinit();
    var attn_out = try device.allocPrivate(t_cal * q_dim * @sizeOf(f32));
    defer attn_out.deinit();
    var attn_out_f16 = try device.allocPrivate(t_cal * q_dim * @sizeOf(u16));
    defer attn_out_f16.deinit();
    var ffn_gate = try device.allocPrivate(t_cal * ff * @sizeOf(f32));
    defer ffn_gate.deinit();
    var ffn_up = try device.allocPrivate(t_cal * ff * @sizeOf(f32));
    defer ffn_up.deinit();
    var ffn_f16 = try device.allocPrivate(t_cal * ff * @sizeOf(u16));
    defer ffn_f16.deinit();

    const use_nax_f16 = (t_cal >= 16 and int8_kernels.hasNaxF16());
    var scores = try allocator.alloc(LayerRetrievalScore, full_indices.items.len);
    defer allocator.free(scores);
    var full_seen: usize = 0;

    const head_masses = try allocator.alloc(f64, n_heads);
    defer allocator.free(head_masses);
    const best_head_masses = try allocator.alloc(f64, n_heads);
    defer allocator.free(best_head_masses);
    @memset(best_head_masses, 0.0);
    var best_retrieval_layer: usize = full_indices.items[0];
    var best_retrieval_mass: f64 = -1.0;

    const q_samp: usize = @min(@as(usize, 24), @max(@as(usize, 1), t_cal / 4));
    const t_start: usize = t_cal - q_samp;

    var nb: [256]u8 = undefined;
    for (0..cfg.num_hidden_layers) |li| {
        const in_norm_h = try readTensorFolded(allocator, st, std.fmt.bufPrint(&nb, "{s}layers.{d}.input_layernorm.weight", .{ prefix, li }) catch return error.InvalidConfig, d, true);
        defer allocator.free(in_norm_h);
        var in_norm = try gdn_metal.uploadF32Buffer(device, in_norm_h, .private);
        defer in_norm.deinit();

        const post_norm_h = try readTensorFolded(allocator, st, std.fmt.bufPrint(&nb, "{s}layers.{d}.post_attention_layernorm.weight", .{ prefix, li }) catch return error.InvalidConfig, d, true);
        defer allocator.free(post_norm_h);
        var post_norm = try gdn_metal.uploadF32Buffer(device, post_norm_h, .private);
        defer post_norm.deinit();

        var mlp_gate = try loadSingleLinearI8Gpu(allocator, device, st, std.fmt.bufPrint(&nb, "{s}layers.{d}.mlp.gate_proj.weight", .{ prefix, li }) catch return error.InvalidConfig, ff, d);
        defer mlp_gate.deinit();
        var mlp_up = try loadSingleLinearI8Gpu(allocator, device, st, std.fmt.bufPrint(&nb, "{s}layers.{d}.mlp.up_proj.weight", .{ prefix, li }) catch return error.InvalidConfig, ff, d);
        defer mlp_up.deinit();
        var mlp_down = try loadSingleLinearI8Gpu(allocator, device, st, std.fmt.bufPrint(&nb, "{s}layers.{d}.mlp.down_proj.weight", .{ prefix, li }) catch return error.InvalidConfig, d, ff);
        defer mlp_down.deinit();

        const cur_in = BufferSlice.whole(&hidden_a);
        const cur_out = BufferSlice.whole(&hidden_b);

        switch (cfg.layer_types[li]) {
            .linear_attention => {
                var in_qkv = try loadSingleLinearI8Gpu(allocator, device, st, std.fmt.bufPrint(&nb, "{s}layers.{d}.linear_attn.in_proj_qkv.weight", .{ prefix, li }) catch return error.InvalidConfig, conv_dim, d);
                defer in_qkv.deinit();
                var in_z = try loadSingleLinearI8Gpu(allocator, device, st, std.fmt.bufPrint(&nb, "{s}layers.{d}.linear_attn.in_proj_z.weight", .{ prefix, li }) catch return error.InvalidConfig, val_dim, d);
                defer in_z.deinit();
                var in_a = try loadSingleLinearI8Gpu(allocator, device, st, std.fmt.bufPrint(&nb, "{s}layers.{d}.linear_attn.in_proj_a.weight", .{ prefix, li }) catch return error.InvalidConfig, hv, d);
                defer in_a.deinit();
                var in_b = try loadSingleLinearI8Gpu(allocator, device, st, std.fmt.bufPrint(&nb, "{s}layers.{d}.linear_attn.in_proj_b.weight", .{ prefix, li }) catch return error.InvalidConfig, hv, d);
                defer in_b.deinit();
                var out_proj = try loadSingleLinearI8Gpu(allocator, device, st, std.fmt.bufPrint(&nb, "{s}layers.{d}.linear_attn.out_proj.weight", .{ prefix, li }) catch return error.InvalidConfig, d, val_dim);
                defer out_proj.deinit();
                var conv1d = try loadSingleF32Gpu(allocator, device, st, std.fmt.bufPrint(&nb, "{s}layers.{d}.linear_attn.conv1d.weight", .{ prefix, li }) catch return error.InvalidConfig, conv_dim * ck, false);
                defer conv1d.deinit();
                var a_log = try loadSingleF32Gpu(allocator, device, st, std.fmt.bufPrint(&nb, "{s}layers.{d}.linear_attn.A_log", .{ prefix, li }) catch return error.InvalidConfig, hv, false);
                defer a_log.deinit();
                var dt_bias = try loadSingleF32Gpu(allocator, device, st, std.fmt.bufPrint(&nb, "{s}layers.{d}.linear_attn.dt_bias", .{ prefix, li }) catch return error.InvalidConfig, hv, false);
                defer dt_bias.deinit();
                // CRITICAL: plain `w`, NOT `1 + w`!
                var norm_w = try loadSingleF32Gpu(allocator, device, st, std.fmt.bufPrint(&nb, "{s}layers.{d}.linear_attn.norm.weight", .{ prefix, li }) catch return error.InvalidConfig, d_v, false);
                defer norm_w.deinit();

                const cur_gpu = device.accounting.totalAllocatedBytes();
                if (cur_gpu > out_peak_gpu.*) out_peak_gpu.* = cur_gpu;

                @memset(try gdn_conv_state.asBytesMut(), 0);
                @memset(try gdn_ssm_state.asBytesMut(), 0);

                var cmd = try device.beginCommandBuffer();
                defer cmd.deinit();
                var enc = try cmd.beginComputeEncoder();
                errdefer enc.end();

                if (use_nax_f16) {
                    try photon_kernels.encodeRmsNormToF16(&enc, cur_in, BufferSlice.whole(&in_norm), BufferSlice.whole(&normed_f16), t_cal, d, cfg.rms_norm_eps);
                } else {
                    try photon_kernels.encodeRmsNorm(&enc, cur_in, BufferSlice.whole(&in_norm), BufferSlice.whole(&normed), t_cal, d, cfg.rms_norm_eps);
                }
                enc.memoryBarrier();
                const nf16: ?BufferSlice = if (use_nax_f16) BufferSlice.whole(&normed_f16) else null;
                try gdn_metal.encodeLinearDispatch(photon_kernels, qwen38_kernels, int8_kernels, &enc, BufferSlice.whole(&normed), nf16, &in_qkv, BufferSlice.whole(&qkv_buf), t_cal, conv_dim, d);
                try gdn_metal.encodeLinearDispatch(photon_kernels, qwen38_kernels, int8_kernels, &enc, BufferSlice.whole(&normed), nf16, &in_z, BufferSlice.whole(&z_buf), t_cal, val_dim, d);
                try gdn_metal.encodeLinearDispatch(photon_kernels, qwen38_kernels, int8_kernels, &enc, BufferSlice.whole(&normed), nf16, &in_a, BufferSlice.whole(&a_buf), t_cal, hv, d);
                try gdn_metal.encodeLinearDispatch(photon_kernels, qwen38_kernels, int8_kernels, &enc, BufferSlice.whole(&normed), nf16, &in_b, BufferSlice.whole(&b_buf), t_cal, hv, d);
                enc.memoryBarrier();
                try qwen38_kernels.encodeGdnConv1dSilu(&enc, BufferSlice.whole(&qkv_buf), BufferSlice.whole(&conv1d), BufferSlice.whole(&gdn_conv_state), BufferSlice.whole(&qkv_conv_buf), t_cal, conv_dim, ck);
                enc.memoryBarrier();
                try qwen38_kernels.encodeGdnStepOrPrefill(&enc, BufferSlice.whole(&qkv_conv_buf), BufferSlice.whole(&z_buf), BufferSlice.whole(&a_buf), BufferSlice.whole(&b_buf), BufferSlice.whole(&a_log), BufferSlice.whole(&dt_bias), BufferSlice.whole(&norm_w), BufferSlice.whole(&gdn_ssm_state), BufferSlice.whole(&gdn_out), t_cal, hk, hv, d_k, d_v, cfg.rms_norm_eps, true);
                enc.memoryBarrier();
                var gf16: ?BufferSlice = null;
                if (use_nax_f16) {
                    try int8_kernels.encodeCastF32ToF16(&enc, BufferSlice.whole(&gdn_out), BufferSlice.whole(&gdn_out_f16), t_cal * val_dim);
                    enc.memoryBarrier();
                    gf16 = BufferSlice.whole(&gdn_out_f16);
                }
                try gdn_metal.encodeLinearAddResidualDispatch(photon_kernels, qwen38_kernels, int8_kernels, &enc, BufferSlice.whole(&gdn_out), gf16, &out_proj, cur_in, BufferSlice.whole(&sub_out), cur_out, t_cal, d, val_dim);
                enc.memoryBarrier();
                if (use_nax_f16) {
                    try photon_kernels.encodeRmsNormToF16(&enc, cur_out, BufferSlice.whole(&post_norm), BufferSlice.whole(&normed_f16), t_cal, d, cfg.rms_norm_eps);
                } else {
                    try photon_kernels.encodeRmsNorm(&enc, cur_out, BufferSlice.whole(&post_norm), BufferSlice.whole(&normed), t_cal, d, cfg.rms_norm_eps);
                }
                enc.memoryBarrier();
                try gdn_metal.encodeSwiGluMlp(photon_kernels, qwen38_kernels, int8_kernels, &enc, BufferSlice.whole(&normed), nf16, &mlp_gate, &mlp_up, &mlp_down, cur_out, BufferSlice.whole(&ffn_gate), BufferSlice.whole(&ffn_up), if (use_nax_f16) BufferSlice.whole(&ffn_f16) else null, BufferSlice.whole(&sub_out), cur_in, t_cal, d, ff);
                enc.end();
                _ = try cmd.commitAndWait(null, "qwen38_calib_gdn");
            },
            .full_attention => {
                var q_proj = try loadSingleLinearI8Gpu(allocator, device, st, std.fmt.bufPrint(&nb, "{s}layers.{d}.self_attn.q_proj.weight", .{ prefix, li }) catch return error.InvalidConfig, q_proj_out, d);
                defer q_proj.deinit();
                var k_proj = try loadSingleLinearI8Gpu(allocator, device, st, std.fmt.bufPrint(&nb, "{s}layers.{d}.self_attn.k_proj.weight", .{ prefix, li }) catch return error.InvalidConfig, kv_dim, d);
                defer k_proj.deinit();
                var v_proj = try loadSingleLinearI8Gpu(allocator, device, st, std.fmt.bufPrint(&nb, "{s}layers.{d}.self_attn.v_proj.weight", .{ prefix, li }) catch return error.InvalidConfig, kv_dim, d);
                defer v_proj.deinit();
                var o_proj = try loadSingleLinearI8Gpu(allocator, device, st, std.fmt.bufPrint(&nb, "{s}layers.{d}.self_attn.o_proj.weight", .{ prefix, li }) catch return error.InvalidConfig, d, q_dim);
                defer o_proj.deinit();
                var q_norm = try loadSingleF32Gpu(allocator, device, st, std.fmt.bufPrint(&nb, "{s}layers.{d}.self_attn.q_norm.weight", .{ prefix, li }) catch return error.InvalidConfig, hd, true);
                defer q_norm.deinit();
                var k_norm = try loadSingleF32Gpu(allocator, device, st, std.fmt.bufPrint(&nb, "{s}layers.{d}.self_attn.k_norm.weight", .{ prefix, li }) catch return error.InvalidConfig, hd, true);
                defer k_norm.deinit();

                const cur_gpu = device.accounting.totalAllocatedBytes();
                if (cur_gpu > out_peak_gpu.*) out_peak_gpu.* = cur_gpu;

                var cmd = try device.beginCommandBuffer();
                defer cmd.deinit();
                var enc = try cmd.beginComputeEncoder();
                errdefer enc.end();

                if (use_nax_f16) {
                    try photon_kernels.encodeRmsNormToF16(&enc, cur_in, BufferSlice.whole(&in_norm), BufferSlice.whole(&normed_f16), t_cal, d, cfg.rms_norm_eps);
                } else {
                    try photon_kernels.encodeRmsNorm(&enc, cur_in, BufferSlice.whole(&in_norm), BufferSlice.whole(&normed), t_cal, d, cfg.rms_norm_eps);
                }
                enc.memoryBarrier();
                const nf16: ?BufferSlice = if (use_nax_f16) BufferSlice.whole(&normed_f16) else null;
                if (cfg.attn_output_gate) {
                    try gdn_metal.encodeLinearDispatch(photon_kernels, qwen38_kernels, int8_kernels, &enc, BufferSlice.whole(&normed), nf16, &q_proj, BufferSlice.whole(&q_gate_buf), t_cal, q_proj_out, d);
                } else {
                    try gdn_metal.encodeLinearDispatch(photon_kernels, qwen38_kernels, int8_kernels, &enc, BufferSlice.whole(&normed), nf16, &q_proj, BufferSlice.whole(&q_buf), t_cal, q_dim, d);
                }
                try gdn_metal.encodeLinearDispatch(photon_kernels, qwen38_kernels, int8_kernels, &enc, BufferSlice.whole(&normed), nf16, &k_proj, BufferSlice.whole(&k_buf), t_cal, kv_dim, d);
                try gdn_metal.encodeLinearDispatch(photon_kernels, qwen38_kernels, int8_kernels, &enc, BufferSlice.whole(&normed), nf16, &v_proj, BufferSlice.whole(&v_buf), t_cal, kv_dim, d);
                enc.memoryBarrier();
                if (cfg.attn_output_gate) {
                    try qwen38_kernels.encodeSplitQGate(&enc, BufferSlice.whole(&q_gate_buf), BufferSlice.whole(&q_buf), BufferSlice.whole(&gate_buf), t_cal, n_heads, hd);
                    enc.memoryBarrier();
                }
                try photon_kernels.encodeRmsNorm(&enc, BufferSlice.whole(&q_buf), BufferSlice.whole(&q_norm), BufferSlice.whole(&q_buf), t_cal * n_heads, hd, cfg.rms_norm_eps);
                try photon_kernels.encodeRmsNorm(&enc, BufferSlice.whole(&k_buf), BufferSlice.whole(&k_norm), BufferSlice.whole(&k_buf), t_cal * n_kv, hd, cfg.rms_norm_eps);
                enc.memoryBarrier();
                try qwen38_kernels.encodePartialRopeInPlace(&enc, BufferSlice.whole(&q_buf), t_cal, n_heads, hd, rdim, 0, cfg.rope_theta);
                try qwen38_kernels.encodePartialRopeInPlace(&enc, BufferSlice.whole(&k_buf), t_cal, n_kv, hd, rdim, 0, cfg.rope_theta);
                enc.memoryBarrier();

                try photon_kernels.encodeCausalSdpa(&enc, BufferSlice.whole(&q_buf), BufferSlice.whole(&k_buf), BufferSlice.whole(&v_buf), BufferSlice.whole(&attn_out), t_cal, t_cal, n_heads, n_kv, hd, 0);
                enc.memoryBarrier();
                if (cfg.attn_output_gate) {
                    try qwen38_kernels.encodeApplySigmoidGate(&enc, BufferSlice.whole(&attn_out), BufferSlice.whole(&gate_buf), t_cal * q_dim);
                    enc.memoryBarrier();
                }
                var af16: ?BufferSlice = null;
                if (use_nax_f16) {
                    try int8_kernels.encodeCastF32ToF16(&enc, BufferSlice.whole(&attn_out), BufferSlice.whole(&attn_out_f16), t_cal * q_dim);
                    enc.memoryBarrier();
                    af16 = BufferSlice.whole(&attn_out_f16);
                }
                try gdn_metal.encodeLinearAddResidualDispatch(photon_kernels, qwen38_kernels, int8_kernels, &enc, BufferSlice.whole(&attn_out), af16, &o_proj, cur_in, BufferSlice.whole(&sub_out), cur_out, t_cal, d, q_dim);
                enc.memoryBarrier();
                if (use_nax_f16) {
                    try photon_kernels.encodeRmsNormToF16(&enc, cur_out, BufferSlice.whole(&post_norm), BufferSlice.whole(&normed_f16), t_cal, d, cfg.rms_norm_eps);
                } else {
                    try photon_kernels.encodeRmsNorm(&enc, cur_out, BufferSlice.whole(&post_norm), BufferSlice.whole(&normed), t_cal, d, cfg.rms_norm_eps);
                }
                enc.memoryBarrier();
                try gdn_metal.encodeSwiGluMlp(photon_kernels, qwen38_kernels, int8_kernels, &enc, BufferSlice.whole(&normed), nf16, &mlp_gate, &mlp_up, &mlp_down, cur_out, BufferSlice.whole(&ffn_gate), BufferSlice.whole(&ffn_up), if (use_nax_f16) BufferSlice.whole(&ffn_f16) else null, BufferSlice.whole(&sub_out), cur_in, t_cal, d, ff);
                enc.end();
                _ = try cmd.commitAndWait(null, "qwen38_calib_full");

                // Score Wu et al. distant attention mass outside `W = swa_window`!
                const q_all = try q_buf.asSliceConst(f32);
                const k_all = try k_buf.asSliceConst(f32);
                const mass = computeWuDistantMass(
                    q_all[t_start * q_dim ..][0 .. q_samp * q_dim],
                    k_all[0 .. t_cal * kv_dim],
                    t_start,
                    q_samp,
                    n_heads,
                    n_kv,
                    hd,
                    hcfg.swa_window,
                    head_masses,
                );
                scores[full_seen] = .{ .layer_idx = li, .distant_mass = mass };
                full_seen += 1;
                if (mass > best_retrieval_mass) {
                    best_retrieval_mass = mass;
                    best_retrieval_layer = li;
                    @memcpy(best_head_masses, head_masses);
                }
            },
        }
    }

    // 1. Rank full-attention layers by Wu et al. distant attention mass and select top N_enc!
    std.mem.sort(LayerRetrievalScore, scores[0..full_seen], {}, struct {
        fn gt(_: void, a: LayerRetrievalScore, b: LayerRetrievalScore) bool {
            return a.distant_mass > b.distant_mass;
        }
    }.gt);
    for (0..n_enc) |ci| out_selected[ci] = @intCast(scores[ci].layer_idx);
    // Keep selected coarse layers in ascending depth order
    std.mem.sort(u32, out_selected[0..n_enc], {}, struct {
        fn lt(_: void, a: u32, b: u32) bool {
            return a < b;
        }
    }.lt);

    // 2. Prior-Centered Woodbury Dual Ridge for `enc_proj` & `converter_w` + BOS-sink `converter_b`!
    const num_chunks = t_cal / hcfg.coarse_chunk_size;
    if (num_chunks >= 2) {
        const x_chunks = try allocator.alloc(f32, num_chunks * d);
        defer allocator.free(x_chunks);
        const y_enc_res = try allocator.alloc(f32, num_chunks * d);
        defer allocator.free(y_enc_res);
        const y_conv_res = try allocator.alloc(f32, num_chunks * exp_dim);
        defer allocator.free(y_conv_res);

        const final_h = try hidden_a.asSliceConst(f32);
        const inv_b: f32 = 1.0 / @as(f32, @floatFromInt(hcfg.coarse_chunk_size));
        for (0..num_chunks) |c| {
            const x_dst = x_chunks[c * d ..][0..d];
            @memset(x_dst, 0.0);
            for (0..hcfg.coarse_chunk_size) |r| {
                const emb_row = init_emb[(c * hcfg.coarse_chunk_size + r) * d ..][0..d];
                for (0..d) |k| x_dst[k] += emb_row[k] * inv_b;
            }
        }
        // RMSNorm(x_chunks) for enc_proj input; target is gentle residual shift toward chunk summary
        const x_normed = try allocator.alloc(f32, num_chunks * d);
        defer allocator.free(x_normed);
        for (0..num_chunks) |c| {
            const x_row = x_chunks[c * d ..][0..d];
            const xn_row = x_normed[c * d ..][0..d];
            var sq: f64 = 0.0;
            for (x_row) |v| sq += @as(f64, v) * @as(f64, v);
            const inv_r: f32 = @floatCast(1.0 / @sqrt(sq / @as(f64, @floatFromInt(d)) + @as(f64, cfg.rms_norm_eps)));
            for (0..d) |k| xn_row[k] = x_row[k] * inv_r;

            // Enc residual target: small shift toward next chunk's embedding mean (prior-centered at 0)
            const next_c = @min(c + 1, num_chunks - 1);
            const y_e = y_enc_res[c * d ..][0..d];
            for (0..d) |k| y_e[k] = opts.zero_shock_alpha * (x_chunks[next_c * d + k] - x_row[k]);

            // Converter residual target around BOS-sink prior: tiny alpha * (normalized_chunk_hidden - bos_embed)
            const h_base = (c * hcfg.coarse_chunk_size + hcfg.coarse_chunk_size - 1) * d;
            var h_sq: f64 = 0.0;
            var b_sq: f64 = 0.0;
            for (0..d) |k| {
                h_sq += @as(f64, final_h[h_base + k]) * @as(f64, final_h[h_base + k]);
                b_sq += @as(f64, bos_embed[k]) * @as(f64, bos_embed[k]);
            }
            const h_scale: f32 = @floatCast(@sqrt(@max(b_sq, 1e-8) / @max(h_sq, 1e-8)));
            for (0..hcfg.prefix_len) |r| {
                const y_c = y_conv_res[c * exp_dim + r * d ..][0..d];
                for (0..d) |k| {
                    y_c[k] = opts.zero_shock_alpha * (final_h[h_base + k] * h_scale - bos_embed[k]);
                }
            }
        }

        try solveWoodburyDualRidge(allocator, x_normed, y_enc_res, num_chunks, d, d, opts.ridge_lambda, enc_proj);
        try solveWoodburyDualRidge(allocator, x_chunks, y_conv_res, num_chunks, d, exp_dim, opts.ridge_lambda, converter_w);
    }

    // 3. WSP-3 Retrieval-Head Pullback for Lightning Indexer (`idx_w_q`, `idx_w_k`, `idx_w_head`)!
    {
        // Load Q and K projection rows for top retrieval heads from `best_retrieval_layer`
        var qnb: [256]u8 = undefined;
        var knb: [256]u8 = undefined;
        const q_name = std.fmt.bufPrint(&qnb, "{s}layers.{d}.self_attn.q_proj.weight", .{ prefix, best_retrieval_layer }) catch return error.InvalidConfig;
        const k_name = std.fmt.bufPrint(&knb, "{s}layers.{d}.self_attn.k_proj.weight", .{ prefix, best_retrieval_layer }) catch return error.InvalidConfig;
        const gqa = n_heads / n_kv;
        const q_head_stride = if (cfg.attn_output_gate) 2 * hd else hd;

        // Sort heads by distant mass descending
        const HeadRank = struct { h: usize, m: f64 };
        const hr = try allocator.alloc(HeadRank, n_heads);
        defer allocator.free(hr);
        for (0..n_heads) |h| hr[h] = .{ .h = h, .m = best_head_masses[h] };
        std.mem.sort(HeadRank, hr, {}, struct {
            fn gt(_: void, a: HeadRank, b: HeadRank) bool {
                return a.m > b.m;
            }
        }.gt);

        const row_tmp = try allocator.alloc(f32, @min(hd, hcfg.indexer_dim) * d);
        defer allocator.free(row_tmp);
        const take_dim: usize = @min(hd, hcfg.indexer_dim);

        var weight_sum: f64 = 0.0;
        for (0..hcfg.indexer_heads) |ih| {
            const pick_h = hr[ih % n_heads].h;
            const pick_kvh = pick_h / gqa;
            const q_start_row = pick_h * q_head_stride;
            const k_start_row = pick_kvh * hd;

            try st.readTensorSliceAsF32(q_name, q_start_row * d, row_tmp[0 .. take_dim * d]);
            for (0..take_dim) |r| {
                @memcpy(idx_w_q[(ih * hcfg.indexer_dim + r) * d ..][0..d], row_tmp[r * d ..][0..d]);
            }
            try st.readTensorSliceAsF32(k_name, k_start_row * d, row_tmp[0 .. take_dim * d]);
            for (0..take_dim) |r| {
                @memcpy(idx_w_k[(ih * hcfg.indexer_dim + r) * d ..][0..d], row_tmp[r * d ..][0..d]);
            }
            const m_w = @max(hr[ih % n_heads].m, 1e-4);
            idx_w_head[ih] = @floatCast(m_w);
            weight_sum += m_w;
        }
        if (weight_sum > 0.0) {
            for (idx_w_head) |*w| w.* = @floatCast(@as(f64, w.*) / weight_sum);
        }
    }

    return .{
        .allocator = allocator,
        .d_model = d,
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

fn loadSingleLinearI8Gpu(
    allocator: std.mem.Allocator,
    device: *Device,
    st: *const StreamingSafetensors,
    name: []const u8,
    rows: usize,
    cols: usize,
) ConvertError!MetalLinearWeight {
    const data = try allocator.alloc(f32, rows * cols);
    defer allocator.free(data);
    try st.readTensorAsF32(name, data);
    var q = try q38p_io.quantizeRowWiseI8Fast(allocator, data, rows, cols);
    defer q.deinit();
    return MetalLinearWeight.uploadRawI8(device, q.data, q.scales, rows, cols, .private);
}

fn loadSingleF32Gpu(
    allocator: std.mem.Allocator,
    device: *Device,
    st: *const StreamingSafetensors,
    name: []const u8,
    expected_len: usize,
    fold_plus_one: bool,
) ConvertError!Buffer {
    const data = try readTensorFolded(allocator, st, name, expected_len, fold_plus_one);
    defer allocator.free(data);
    return gdn_metal.uploadF32Buffer(device, data, .private);
}

/// Streaming 1-layer-at-a-time 8-bit (`hint8_b256` + FP16 embed) WSP Stage A converter from a
/// Hugging Face `Qwen3_5ForConditionalGeneration` / `Qwen3.8-27B` directory to an `RFRT v1` `.rfrt` file.
/// Peak host & GPU memory stays `< 4 GiB` even for the 55.6 GB 18-shard `Qwen/Qwen3.8-27B` model!
pub fn convertQwen38Streaming(
    allocator: std.mem.Allocator,
    io: Io,
    device: *Device,
    photon_kernels: *const PhotonKernelLib,
    qwen38_kernels: *const Qwen38KernelLib,
    int8_kernels: *const Int8KernelLib,
    teacher_dir: []const u8,
    out_path: []const u8,
    opts: ConvertOptions,
) ConvertError!ConversionReport {
    const t0_ns = metal.profiler.hostTimeNs();

    // 1. Parse config.json & open header-only streaming safetensors (< 1 MiB RAM)
    var cfg_bytes: []u8 = undefined;
    {
        var dir = try Io.Dir.cwd().openDir(io, teacher_dir, .{});
        defer dir.close(io);
        cfg_bytes = try dir.readFileAlloc(io, "config.json", allocator, .limited(4 * 1024 * 1024));
    }
    defer allocator.free(cfg_bytes);

    var cfg = try Qwen38Config.parseJson(allocator, cfg_bytes);
    defer cfg.deinit();
    const bos_id = parseBosTokenId(allocator, cfg_bytes, cfg.vocab_size);

    var st = try StreamingSafetensors.openDirPath(allocator, io, teacher_dir);
    defer st.deinit();

    const prefix: []const u8 = if (st.findTensor("model.language_model.embed_tokens.weight") != null)
        "model.language_model."
    else if (st.findTensor("model.embed_tokens.weight") != null)
        "model."
    else
        return error.MissingTensor;

    var nb: [256]u8 = undefined;
    const embed_name = try std.fmt.allocPrint(allocator, "{s}embed_tokens.weight", .{prefix});
    defer allocator.free(embed_name);
    const final_norm_name = try std.fmt.allocPrint(allocator, "{s}norm.weight", .{prefix});
    defer allocator.free(final_norm_name);

    const lm_head_name: []const u8 = if (cfg.tie_word_embeddings)
        embed_name
    else if (st.findTensor("lm_head.weight") != null)
        "lm_head.weight"
    else
        std.fmt.bufPrint(&nb, "{s}lm_head.weight", .{prefix}) catch return error.InvalidConfig;
    const lm_head_name_owned = try allocator.dupe(u8, lm_head_name);
    defer allocator.free(lm_head_name_owned);

    const has_mtp = (st.findTensor("mtp.fc.weight") != null);

    // Detect & pre-validate embedded Vision Tower when enabled and present in teacher_dir
    var embed_vision = false;
    var vis_prefix: []const u8 = "model.visual.";
    if (opts.include_vision and cfg.vision.isEnabled()) {
        if (st.findTensor("model.visual.patch_embed.proj.weight") != null) {
            vis_prefix = "model.visual.";
            embed_vision = true;
        } else if (st.findTensor("visual.patch_embed.proj.weight") != null) {
            vis_prefix = "visual.";
            embed_vision = true;
        } else {
            for (st.locs) |loc| {
                if (std.mem.startsWith(u8, loc.name, "model.visual.") or std.mem.startsWith(u8, loc.name, "visual.")) {
                    return error.MissingTensor;
                }
            }
        }
        if (embed_vision) {
            try validateVisionSafetensors(&st, cfg.vision, vis_prefix);
        }
    }

    // Open & pre-validate optional DFlash-2 drafter directory (`--draft-dir`)
    var df_cfg_opt: ?dflash2.DFlash2Config = null;
    var df_st_opt: ?StreamingSafetensors = null;
    defer if (df_st_opt) |*dst| dst.deinit();
    if (opts.draft_dir) |draft_dir| {
        var d_dir = try Io.Dir.cwd().openDir(io, draft_dir, .{});
        defer d_dir.close(io);
        const df_cfg_bytes = try d_dir.readFileAlloc(io, "config.json", allocator, .limited(4 * 1024 * 1024));
        defer allocator.free(df_cfg_bytes);
        const df_cfg = try dflash2.DFlash2Config.parseFromConfigJson(allocator, df_cfg_bytes);
        if (df_cfg.vocab_size != cfg.vocab_size or
            df_cfg.hidden_size != cfg.hidden_size or
            df_cfg.num_target_layers != cfg.num_hidden_layers)
        {
            return error.InvalidConfig;
        }
        for (df_cfg.targetLayers()) |tid| {
            if (tid >= cfg.num_hidden_layers) return error.InvalidConfig;
        }
        var df_st = try StreamingSafetensors.openDirPath(allocator, io, draft_dir);
        errdefer df_st.deinit();
        try validateDFlash2Safetensors(&df_st, df_cfg);
        df_cfg_opt = df_cfg;
        df_st_opt = df_st;
    }

    const hcfg = Qwen38HybridPhotonConfig{
        .swa_window = opts.swa_window,
        .coarse_chunk_size = opts.coarse_chunk_size,
        .prefix_len = opts.prefix_len,
        .coarse_enc_layers = @min(opts.coarse_layers, cfg.numFullLayers()),
    };

    // 2. Streaming 1-layer-at-a-time calibration pass
    const cal_tokens = try buildCalibrationTokens(allocator, io, teacher_dir, opts.calib_file, cfg.vocab_size, bos_id, opts.calib_tokens);
    defer allocator.free(cal_tokens);

    var selected_coarse: [16]u32 = @splat(0);
    var selected_count: usize = 0;
    var peak_gpu: u64 = 0;

    var coarse_host = try runStreamingCalibration(
        allocator,
        device,
        photon_kernels,
        qwen38_kernels,
        int8_kernels,
        &st,
        &cfg,
        hcfg,
        prefix,
        embed_name,
        cal_tokens,
        bos_id,
        opts,
        &selected_coarse,
        &selected_count,
        &peak_gpu,
    );
    defer coarse_host.deinit();

    const t1_ns = metal.profiler.hostTimeNs();

    // 3. Streaming 1-layer-at-a-time quantization & direct canonical RFRT v1 disk write
    const use_hint8 = opts.use_hint8 orelse q38p_io.canUseHint8Backbone(&cfg);
    if (use_hint8 and !q38p_io.canUseHint8Backbone(&cfg)) return error.InvalidConfig;
    const effective_gptq = opts.use_gptq and use_hint8 and cal_tokens.len > 0;

    var flags: u32 = q38p_io.FLAG_Q38P_HAS_HYBRID_COARSE;
    if (opts.embed_f16) flags |= q38p_io.FLAG_Q38P_EMBED_F16;
    if (has_mtp) flags |= q38p_io.FLAG_Q38P_HAS_MTP;
    if (opts.is_synthetic_fixture) flags |= q38p_io.FLAG_Q38P_SYNTHETIC_FIXTURE;
    if (use_hint8) flags |= q38p_io.FLAG_Q38P_HAS_HINT8_WEIGHTS;

    const num_coarse_enc_write: usize = if (opts.include_coarse_enc_layers) selected_count else 0;

    var writer = try q38p_io.Q38pStreamWriter.create(
        allocator,
        io,
        out_path,
        &cfg,
        hcfg,
        flags,
        selected_coarse[0..selected_count],
    );
    defer writer.deinit();

    if (embed_vision) {
        try writer.setVisionConfig(&cfg);
    }
    if (df_cfg_opt) |df_cfg| {
        try writer.setDFlash2Config(df_cfg);
    }

    try q38p_io.registerCanonicalSpecs(&writer, &cfg, hcfg, opts.embed_f16, true, num_coarse_enc_write, has_mtp, use_hint8);
    if (embed_vision) {
        try q38p_io.registerVisionSpecs(&writer, cfg.vision, .f16);
    }
    if (df_cfg_opt) |df_cfg| {
        try q38p_io.registerDFlash2Specs(&writer, df_cfg, .f16);
    }
    try writer.beginData();

    const d = cfg.hidden_size;
    const ff = cfg.intermediate_size;
    const conv_dim = cfg.convDim();
    const val_dim = cfg.valueDim();
    const hv = cfg.linear_num_value_heads;
    const dv = cfg.linear_value_head_dim;
    const ck = cfg.linear_conv_kernel_dim;
    const q_proj_out = cfg.qProjOutDim();
    const q_dim = cfg.qDim();
    const kv_dim = cfg.kvDim();
    const hd = cfg.head_dim;

    // 3a. Stream embed_tokens, final_norm (1+w), and quantized lm_head
    try streamEmbedTable(allocator, &st, embed_name, &writer, cfg.vocab_size, d, opts.embed_f16);
    try streamF32Tensor(allocator, &st, final_norm_name, &writer, "final_norm", d, true);
    try streamQuantizedLmHead(allocator, &st, lm_head_name_owned, &writer, cfg.vocab_size, d);

    // 3b. Stream all N backbone layers 1 layer at a time (HINT8 RTN or Hessian-guided GPTQ!)
    var snb: [256]u8 = undefined;
    var dnb: [80]u8 = undefined;
    if (effective_gptq) {
        try streamBackboneWithGptq(
            allocator,
            device,
            photon_kernels,
            qwen38_kernels,
            int8_kernels,
            &st,
            &cfg,
            prefix,
            embed_name,
            cal_tokens,
            opts.gptq_damp_ratio,
            &writer,
            &peak_gpu,
        );
    } else {
        for (0..cfg.num_hidden_layers) |li| {
            try streamF32Tensor(allocator, &st, std.fmt.bufPrint(&snb, "{s}layers.{d}.input_layernorm.weight", .{ prefix, li }) catch return error.InvalidConfig, &writer, std.fmt.bufPrint(&dnb, "L{d}.in_norm", .{li}) catch return error.CorruptTensorTable, d, true);
            try streamF32Tensor(allocator, &st, std.fmt.bufPrint(&snb, "{s}layers.{d}.post_attention_layernorm.weight", .{ prefix, li }) catch return error.InvalidConfig, &writer, std.fmt.bufPrint(&dnb, "L{d}.post_norm", .{li}) catch return error.CorruptTensorTable, d, true);

            switch (cfg.layer_types[li]) {
                .linear_attention => {
                    try streamBackboneLinear(allocator, device, int8_kernels, &st, std.fmt.bufPrint(&snb, "{s}layers.{d}.linear_attn.in_proj_qkv.weight", .{ prefix, li }) catch return error.InvalidConfig, &writer, std.fmt.bufPrint(&dnb, "L{d}.in_qkv", .{li}) catch return error.CorruptTensorTable, conv_dim, d, use_hint8);
                    try streamBackboneLinear(allocator, device, int8_kernels, &st, std.fmt.bufPrint(&snb, "{s}layers.{d}.linear_attn.in_proj_z.weight", .{ prefix, li }) catch return error.InvalidConfig, &writer, std.fmt.bufPrint(&dnb, "L{d}.in_z", .{li}) catch return error.CorruptTensorTable, val_dim, d, use_hint8);
                    try streamBackboneLinear(allocator, device, int8_kernels, &st, std.fmt.bufPrint(&snb, "{s}layers.{d}.linear_attn.in_proj_a.weight", .{ prefix, li }) catch return error.InvalidConfig, &writer, std.fmt.bufPrint(&dnb, "L{d}.in_a", .{li}) catch return error.CorruptTensorTable, hv, d, use_hint8);
                    try streamBackboneLinear(allocator, device, int8_kernels, &st, std.fmt.bufPrint(&snb, "{s}layers.{d}.linear_attn.in_proj_b.weight", .{ prefix, li }) catch return error.InvalidConfig, &writer, std.fmt.bufPrint(&dnb, "L{d}.in_b", .{li}) catch return error.CorruptTensorTable, hv, d, use_hint8);
                    try streamBackboneLinear(allocator, device, int8_kernels, &st, std.fmt.bufPrint(&snb, "{s}layers.{d}.linear_attn.out_proj.weight", .{ prefix, li }) catch return error.InvalidConfig, &writer, std.fmt.bufPrint(&dnb, "L{d}.out_proj", .{li}) catch return error.CorruptTensorTable, d, val_dim, use_hint8);
                    try streamF32Tensor(allocator, &st, std.fmt.bufPrint(&snb, "{s}layers.{d}.linear_attn.conv1d.weight", .{ prefix, li }) catch return error.InvalidConfig, &writer, std.fmt.bufPrint(&dnb, "L{d}.conv1d", .{li}) catch return error.CorruptTensorTable, conv_dim * ck, false);
                    try streamF32Tensor(allocator, &st, std.fmt.bufPrint(&snb, "{s}layers.{d}.linear_attn.A_log", .{ prefix, li }) catch return error.InvalidConfig, &writer, std.fmt.bufPrint(&dnb, "L{d}.a_log", .{li}) catch return error.CorruptTensorTable, hv, false);
                    try streamF32Tensor(allocator, &st, std.fmt.bufPrint(&snb, "{s}layers.{d}.linear_attn.dt_bias", .{ prefix, li }) catch return error.InvalidConfig, &writer, std.fmt.bufPrint(&dnb, "L{d}.dt_bias", .{li}) catch return error.CorruptTensorTable, hv, false);
                    // Plain `w`, NOT `1 + w`!
                    try streamF32Tensor(allocator, &st, std.fmt.bufPrint(&snb, "{s}layers.{d}.linear_attn.norm.weight", .{ prefix, li }) catch return error.InvalidConfig, &writer, std.fmt.bufPrint(&dnb, "L{d}.norm_w", .{li}) catch return error.CorruptTensorTable, dv, false);
                },
                .full_attention => {
                    try streamBackboneLinear(allocator, device, int8_kernels, &st, std.fmt.bufPrint(&snb, "{s}layers.{d}.self_attn.q_proj.weight", .{ prefix, li }) catch return error.InvalidConfig, &writer, std.fmt.bufPrint(&dnb, "L{d}.q_proj", .{li}) catch return error.CorruptTensorTable, q_proj_out, d, use_hint8);
                    try streamBackboneLinear(allocator, device, int8_kernels, &st, std.fmt.bufPrint(&snb, "{s}layers.{d}.self_attn.k_proj.weight", .{ prefix, li }) catch return error.InvalidConfig, &writer, std.fmt.bufPrint(&dnb, "L{d}.k_proj", .{li}) catch return error.CorruptTensorTable, kv_dim, d, use_hint8);
                    try streamBackboneLinear(allocator, device, int8_kernels, &st, std.fmt.bufPrint(&snb, "{s}layers.{d}.self_attn.v_proj.weight", .{ prefix, li }) catch return error.InvalidConfig, &writer, std.fmt.bufPrint(&dnb, "L{d}.v_proj", .{li}) catch return error.CorruptTensorTable, kv_dim, d, use_hint8);
                    try streamBackboneLinear(allocator, device, int8_kernels, &st, std.fmt.bufPrint(&snb, "{s}layers.{d}.self_attn.o_proj.weight", .{ prefix, li }) catch return error.InvalidConfig, &writer, std.fmt.bufPrint(&dnb, "L{d}.o_proj", .{li}) catch return error.CorruptTensorTable, d, q_dim, use_hint8);
                    try streamF32Tensor(allocator, &st, std.fmt.bufPrint(&snb, "{s}layers.{d}.self_attn.q_norm.weight", .{ prefix, li }) catch return error.InvalidConfig, &writer, std.fmt.bufPrint(&dnb, "L{d}.q_norm", .{li}) catch return error.CorruptTensorTable, hd, true);
                    try streamF32Tensor(allocator, &st, std.fmt.bufPrint(&snb, "{s}layers.{d}.self_attn.k_norm.weight", .{ prefix, li }) catch return error.InvalidConfig, &writer, std.fmt.bufPrint(&dnb, "L{d}.k_norm", .{li}) catch return error.CorruptTensorTable, hd, true);
                },
            }
            try streamBackboneLinear(allocator, device, int8_kernels, &st, std.fmt.bufPrint(&snb, "{s}layers.{d}.mlp.gate_proj.weight", .{ prefix, li }) catch return error.InvalidConfig, &writer, std.fmt.bufPrint(&dnb, "L{d}.mlp_gate", .{li}) catch return error.CorruptTensorTable, ff, d, use_hint8);
            try streamBackboneLinear(allocator, device, int8_kernels, &st, std.fmt.bufPrint(&snb, "{s}layers.{d}.mlp.up_proj.weight", .{ prefix, li }) catch return error.InvalidConfig, &writer, std.fmt.bufPrint(&dnb, "L{d}.mlp_up", .{li}) catch return error.CorruptTensorTable, ff, d, use_hint8);
            try streamBackboneLinear(allocator, device, int8_kernels, &st, std.fmt.bufPrint(&snb, "{s}layers.{d}.mlp.down_proj.weight", .{ prefix, li }) catch return error.InvalidConfig, &writer, std.fmt.bufPrint(&dnb, "L{d}.mlp_down", .{li}) catch return error.CorruptTensorTable, d, ff, use_hint8);
        }
    }

    // 3c. Stream calibrated Hybrid PHOTON coarse tower + converter + Lightning Indexer
    const exp_dim = hcfg.prefix_len * d;
    try writer.writeQuantizedLinearFromF32("coarse.converter_w", coarse_host.converter_w, exp_dim, d);
    try writer.writeF32Tensor("coarse.converter_b", coarse_host.converter_b);
    try writer.writeF32Tensor("coarse.enc_norm", coarse_host.enc_norm);
    try writer.writeQuantizedLinearFromF32("coarse.enc_proj", coarse_host.enc_proj, d, d);
    try writer.writeF32Tensor("coarse.idx_w_q", coarse_host.idx_w_q);
    try writer.writeF32Tensor("coarse.idx_w_k", coarse_host.idx_w_k);
    try writer.writeF32Tensor("coarse.idx_w_head", coarse_host.idx_w_head);

    for (0..num_coarse_enc_write) |ci| {
        const src_li: usize = @intCast(selected_coarse[ci]);
        try streamF32Tensor(allocator, &st, std.fmt.bufPrint(&snb, "{s}layers.{d}.input_layernorm.weight", .{ prefix, src_li }) catch return error.InvalidConfig, &writer, std.fmt.bufPrint(&dnb, "C{d}.in_norm", .{ci}) catch return error.CorruptTensorTable, d, true);
        try streamF32Tensor(allocator, &st, std.fmt.bufPrint(&snb, "{s}layers.{d}.post_attention_layernorm.weight", .{ prefix, src_li }) catch return error.InvalidConfig, &writer, std.fmt.bufPrint(&dnb, "C{d}.post_norm", .{ci}) catch return error.CorruptTensorTable, d, true);
        try streamAndQuantizeLinear(allocator, &st, std.fmt.bufPrint(&snb, "{s}layers.{d}.self_attn.q_proj.weight", .{ prefix, src_li }) catch return error.InvalidConfig, &writer, std.fmt.bufPrint(&dnb, "C{d}.q_proj", .{ci}) catch return error.CorruptTensorTable, q_proj_out, d);
        try streamAndQuantizeLinear(allocator, &st, std.fmt.bufPrint(&snb, "{s}layers.{d}.self_attn.k_proj.weight", .{ prefix, src_li }) catch return error.InvalidConfig, &writer, std.fmt.bufPrint(&dnb, "C{d}.k_proj", .{ci}) catch return error.CorruptTensorTable, kv_dim, d);
        try streamAndQuantizeLinear(allocator, &st, std.fmt.bufPrint(&snb, "{s}layers.{d}.self_attn.v_proj.weight", .{ prefix, src_li }) catch return error.InvalidConfig, &writer, std.fmt.bufPrint(&dnb, "C{d}.v_proj", .{ci}) catch return error.CorruptTensorTable, kv_dim, d);
        try streamAndQuantizeLinear(allocator, &st, std.fmt.bufPrint(&snb, "{s}layers.{d}.self_attn.o_proj.weight", .{ prefix, src_li }) catch return error.InvalidConfig, &writer, std.fmt.bufPrint(&dnb, "C{d}.o_proj", .{ci}) catch return error.CorruptTensorTable, d, q_dim);
        try streamF32Tensor(allocator, &st, std.fmt.bufPrint(&snb, "{s}layers.{d}.self_attn.q_norm.weight", .{ prefix, src_li }) catch return error.InvalidConfig, &writer, std.fmt.bufPrint(&dnb, "C{d}.q_norm", .{ci}) catch return error.CorruptTensorTable, hd, true);
        try streamF32Tensor(allocator, &st, std.fmt.bufPrint(&snb, "{s}layers.{d}.self_attn.k_norm.weight", .{ prefix, src_li }) catch return error.InvalidConfig, &writer, std.fmt.bufPrint(&dnb, "C{d}.k_norm", .{ci}) catch return error.CorruptTensorTable, hd, true);
        try streamAndQuantizeLinear(allocator, &st, std.fmt.bufPrint(&snb, "{s}layers.{d}.mlp.gate_proj.weight", .{ prefix, src_li }) catch return error.InvalidConfig, &writer, std.fmt.bufPrint(&dnb, "C{d}.mlp_gate", .{ci}) catch return error.CorruptTensorTable, ff, d);
        try streamAndQuantizeLinear(allocator, &st, std.fmt.bufPrint(&snb, "{s}layers.{d}.mlp.up_proj.weight", .{ prefix, src_li }) catch return error.InvalidConfig, &writer, std.fmt.bufPrint(&dnb, "C{d}.mlp_up", .{ci}) catch return error.CorruptTensorTable, ff, d);
        try streamAndQuantizeLinear(allocator, &st, std.fmt.bufPrint(&snb, "{s}layers.{d}.mlp.down_proj.weight", .{ prefix, src_li }) catch return error.InvalidConfig, &writer, std.fmt.bufPrint(&dnb, "C{d}.mlp_down", .{ci}) catch return error.CorruptTensorTable, d, ff);
    }

    // 3d. Stream native MTP-1 drafter weights when present!
    if (has_mtp) {
        try streamF32Tensor(allocator, &st, "mtp.pre_fc_norm_embedding.weight", &writer, "mtp.pre_fc_emb", d, true);
        try streamF32Tensor(allocator, &st, "mtp.pre_fc_norm_hidden.weight", &writer, "mtp.pre_fc_hid", d, true);
        try streamAndQuantizeLinear(allocator, &st, "mtp.fc.weight", &writer, "mtp.fc", d, 2 * d);
        try streamF32Tensor(allocator, &st, "mtp.norm.weight", &writer, "mtp.norm", d, true);
        try streamF32Tensor(allocator, &st, "mtp.layers.0.input_layernorm.weight", &writer, "mtp.L0.in_norm", d, true);
        try streamF32Tensor(allocator, &st, "mtp.layers.0.post_attention_layernorm.weight", &writer, "mtp.L0.post_norm", d, true);
        try streamAndQuantizeLinear(allocator, &st, "mtp.layers.0.self_attn.q_proj.weight", &writer, "mtp.L0.q_proj", q_proj_out, d);
        try streamAndQuantizeLinear(allocator, &st, "mtp.layers.0.self_attn.k_proj.weight", &writer, "mtp.L0.k_proj", kv_dim, d);
        try streamAndQuantizeLinear(allocator, &st, "mtp.layers.0.self_attn.v_proj.weight", &writer, "mtp.L0.v_proj", kv_dim, d);
        try streamAndQuantizeLinear(allocator, &st, "mtp.layers.0.self_attn.o_proj.weight", &writer, "mtp.L0.o_proj", d, q_dim);
        try streamF32Tensor(allocator, &st, "mtp.layers.0.self_attn.q_norm.weight", &writer, "mtp.L0.q_norm", hd, true);
        try streamF32Tensor(allocator, &st, "mtp.layers.0.self_attn.k_norm.weight", &writer, "mtp.L0.k_norm", hd, true);
        try streamAndQuantizeLinear(allocator, &st, "mtp.layers.0.mlp.gate_proj.weight", &writer, "mtp.L0.mlp_gate", ff, d);
        try streamAndQuantizeLinear(allocator, &st, "mtp.layers.0.mlp.up_proj.weight", &writer, "mtp.L0.mlp_up", ff, d);
        try streamAndQuantizeLinear(allocator, &st, "mtp.layers.0.mlp.down_proj.weight", &writer, "mtp.L0.mlp_down", d, ff);
    }

    // 3e. Stream embedded FP16 Vision Tower (`model.visual.*`) when present
    var vision_tensors: usize = 0;
    var vision_bytes: u64 = 0;
    if (embed_vision) {
        const vis_rep = try streamVisionToWriter(allocator, &st, cfg.vision, vis_prefix, &writer);
        vision_tensors = vis_rep.tensors;
        vision_bytes = vis_rep.bytes;
    }

    // 3f. Stream embedded FP16 DFlash-2 Drafter (`dflash2.*`) when `--draft-dir` was provided
    var drafter_tensors: usize = 0;
    var drafter_bytes: u64 = 0;
    if (df_cfg_opt) |df_cfg| {
        const df_rep = try streamDFlash2ToWriter(allocator, &df_st_opt.?, df_cfg, &writer);
        drafter_tensors = df_rep.tensors;
        drafter_bytes = df_rep.bytes;
    }

    const summary = try writer.finish();
    const t2_ns = metal.profiler.hostTimeNs();

    return .{
        .out_path = out_path,
        .file_bytes = summary.total_bytes,
        .num_tensors = summary.num_tensors,
        .has_mtp = has_mtp,
        .embed_f16 = opts.embed_f16,
        .use_hint8 = use_hint8,
        .use_gptq = effective_gptq,
        .embedded_vision = embed_vision,
        .vision_tensors = vision_tensors,
        .vision_bytes = vision_bytes,
        .embedded_drafter = (df_cfg_opt != null),
        .drafter_tensors = drafter_tensors,
        .drafter_bytes = drafter_bytes,
        .calib_tokens = opts.calib_tokens,
        .selected_coarse_layers = selected_coarse,
        .selected_coarse_count = selected_count,
        .sha256 = summary.sha256,
        .calib_ms = @as(f64, @floatFromInt(t1_ns -| t0_ns)) / 1_000_000.0,
        .quant_write_ms = @as(f64, @floatFromInt(t2_ns -| t1_ns)) / 1_000_000.0,
        .total_ms = @as(f64, @floatFromInt(t2_ns -| t0_ns)) / 1_000_000.0,
        .peak_gpu_bytes = peak_gpu,
    };
}
