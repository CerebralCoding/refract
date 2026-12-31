const std = @import("std");
const Io = std.Io;
const core = @import("../core/mod.zig");
const metal = @import("../metal/mod.zig");
const model = @import("../model/mod.zig");
const generation = @import("../generation/mod.zig");
const config_mod = @import("config.zig");
const weights_mod = @import("weights.zig");
const kernels_mod = @import("metal_kernels.zig");
const dspark_mod = @import("dspark.zig");
const hint8_mod = @import("hint8.zig");

const Device = metal.Device;
const Buffer = metal.Buffer;
const Library = metal.Library;
const Pipeline = metal.Pipeline;
const ComputeEncoder = metal.ComputeEncoder;
const BytesBinding = metal.BytesBinding;
const Inkling2Error = config_mod.Inkling2Error;
const Inkling2MetalWeights = weights_mod.Inkling2MetalWeights;
const Inkling2KernelLib = kernels_mod.Inkling2KernelLib;
const DSparkAdaptiveController = dspark_mod.DSparkAdaptiveController;

pub const INKLING2_DFLASH2_METALLIB_BYTES: []const u8 = @embedFile("inkling2_dflash2_metallib");
const dflash2_metallib_bytes: []const u8 = INKLING2_DFLASH2_METALLIB_BYTES;

pub const MAX_DFLASH2_LAYERS: usize = 16;
pub const MAX_DFLASH2_TAPS: usize = 8;
pub const MAX_DFLASH2_DRAFT_TOKENS: usize = 15;
pub const MAX_SELECTOR_TOP_K: usize = 16;
pub const MAX_DFLASH2_SDPA_SPLITS: usize = 8;
pub const MAX_DFLASH2_SLOTS: usize = 8;
pub const MAX_DFLASH2_BATCH_DRAFT_ROWS: usize = 16;
const MAX_DFLASH2_DRAFT_CBS: usize = 16;

pub const BatchDraftSlotReq = struct {
    slot: usize,
    anchor_tok: u32,
    k: usize,
    ingest_row_off: usize = 0,
    ingest_m: usize = 0,
    ingest_start_pos: usize = 0,
    sampling: ?generation.SamplingConfig = null,
    rng: ?*generation.SplitMix64 = null,
};

pub const DFlash2Config = struct {
    hidden_size: usize = 2304,
    num_hidden_layers: usize = 5,
    num_attention_heads: usize = 32,
    num_key_value_heads: usize = 8,
    head_dim: usize = 128,
    intermediate_size: usize = 6912,
    vocab_size: usize = 201_024,
    max_position_embeddings: usize = 1_048_576,
    rms_norm_eps: f32 = 1e-6,
    rope_theta: f32 = 10_000.0,
    sliding_window: usize = 2048,
    use_sliding_window: bool = true,
    is_sliding: [MAX_DFLASH2_LAYERS]bool = @splat(true),

    block_size: usize = 8,
    conv_group_size: usize = 16,
    conv_kernel_size: usize = 2,
    final_logit_softcapping: f32 = 30.0,
    mask_token_id: u32 = 200_056,
    selector_rank: usize = 256,
    selector_top_k: usize = 16,
    softcap_before_correction: bool = false,
    tap_count: usize = 4,
    target_layer_ids: [MAX_DFLASH2_TAPS]usize = .{ 5, 23, 41, 48, 0, 0, 0, 0 },

    pub fn qDim(self: DFlash2Config) usize {
        return self.num_attention_heads * self.head_dim;
    }

    pub fn kvDim(self: DFlash2Config) usize {
        return self.num_key_value_heads * self.head_dim;
    }

    pub fn convGroups(self: DFlash2Config) usize {
        return self.hidden_size / self.conv_group_size;
    }

    pub fn convProjOutDim(self: DFlash2Config) usize {
        return 2 * self.conv_kernel_size * self.convGroups();
    }

    pub fn validate(self: DFlash2Config, total_visits: usize) Inkling2Error!void {
        if (self.hidden_size == 0 or self.num_hidden_layers == 0 or self.num_hidden_layers > MAX_DFLASH2_LAYERS) return error.InvalidConfig;
        if (self.num_attention_heads == 0 or self.num_key_value_heads == 0) return error.InvalidConfig;
        if (self.num_attention_heads % self.num_key_value_heads != 0) return error.InvalidConfig;
        if (self.head_dim == 0 or self.head_dim % 2 != 0) return error.InvalidConfig;
        if (self.intermediate_size == 0 or self.vocab_size == 0) return error.InvalidConfig;
        if (self.block_size < 2 or self.block_size > 16) return error.InvalidConfig;
        if (self.conv_group_size == 0 or self.hidden_size % self.conv_group_size != 0) return error.InvalidConfig;
        if (self.conv_kernel_size == 0 or self.conv_kernel_size > 4) return error.InvalidConfig;
        if (self.selector_rank == 0 or self.selector_rank > 512) return error.InvalidConfig;
        if (self.selector_top_k == 0 or self.selector_top_k > MAX_SELECTOR_TOP_K) return error.InvalidConfig;
        if (self.tap_count == 0 or self.tap_count > MAX_DFLASH2_TAPS) return error.InvalidConfig;
        for (self.target_layer_ids[0..self.tap_count]) |t| {
            if (t > total_visits) return error.InvalidConfig;
        }
    }

    pub fn parseFromJson(allocator: std.mem.Allocator, json_bytes: []const u8) Inkling2Error!DFlash2Config {
        var parsed = std.json.parseFromSlice(std.json.Value, allocator, json_bytes, .{}) catch return error.InvalidJson;
        defer parsed.deinit();
        if (parsed.value != .object) return error.InvalidJson;
        const root = parsed.value.object;

        if (root.get("architectures")) |archs| {
            if (archs == .array and archs.array.items.len > 0) {
                var ok = false;
                for (archs.array.items) |it| {
                    if (it == .string and (std.mem.eql(u8, it.string, "DFlash2DraftModel") or
                        std.mem.indexOf(u8, it.string, "DFlash2") != null))
                    {
                        ok = true;
                        break;
                    }
                }
                if (!ok) return error.UnsupportedArchitecture;
            }
        }

        var cfg = DFlash2Config{};
        cfg.hidden_size = optUsize(root, "hidden_size") orelse cfg.hidden_size;
        cfg.num_hidden_layers = optUsize(root, "num_hidden_layers") orelse cfg.num_hidden_layers;
        cfg.num_attention_heads = optUsize(root, "num_attention_heads") orelse cfg.num_attention_heads;
        cfg.num_key_value_heads = optUsize(root, "num_key_value_heads") orelse cfg.num_key_value_heads;
        cfg.head_dim = optUsize(root, "head_dim") orelse (cfg.hidden_size / cfg.num_attention_heads);
        cfg.intermediate_size = optUsize(root, "intermediate_size") orelse cfg.intermediate_size;
        cfg.vocab_size = optUsize(root, "vocab_size") orelse cfg.vocab_size;
        cfg.max_position_embeddings = optUsize(root, "max_position_embeddings") orelse cfg.max_position_embeddings;
        cfg.rms_norm_eps = optF32(root, "rms_norm_eps") orelse cfg.rms_norm_eps;
        cfg.sliding_window = optUsize(root, "sliding_window") orelse cfg.sliding_window;
        cfg.use_sliding_window = optBool(root, "use_sliding_window") orelse cfg.use_sliding_window;

        if (root.get("rope_parameters")) |rp| {
            if (rp == .object) {
                cfg.rope_theta = optF32(rp.object, "rope_theta") orelse cfg.rope_theta;
            }
        } else if (optF32(root, "rope_theta")) |rt| {
            cfg.rope_theta = rt;
        }

        @memset(&cfg.is_sliding, cfg.use_sliding_window);
        if (root.get("layer_types")) |lt| {
            if (lt == .array) {
                for (lt.array.items, 0..) |it, i| {
                    if (i < MAX_DFLASH2_LAYERS and it == .string) {
                        cfg.is_sliding[i] = std.mem.eql(u8, it.string, "sliding_attention");
                    }
                }
            }
        }

        if (root.get("dflash_config")) |dfv| {
            if (dfv != .object) return error.InvalidConfig;
            const df = dfv.object;
            cfg.block_size = optUsize(df, "block_size") orelse cfg.block_size;
            cfg.conv_group_size = optUsize(df, "conv_group_size") orelse cfg.conv_group_size;
            cfg.conv_kernel_size = optUsize(df, "conv_kernel_size") orelse cfg.conv_kernel_size;
            cfg.final_logit_softcapping = optF32(df, "final_logit_softcapping") orelse cfg.final_logit_softcapping;
            if (optUsize(df, "mask_token_id")) |mt| cfg.mask_token_id = @intCast(mt);
            cfg.selector_rank = optUsize(df, "selector_rank") orelse cfg.selector_rank;
            cfg.selector_top_k = optUsize(df, "selector_top_k") orelse cfg.selector_top_k;
            if (df.get("selector_softcap_mode")) |sm| {
                if (sm == .string) {
                    cfg.softcap_before_correction = std.mem.eql(u8, sm.string, "before_correction");
                }
            }
            if (df.get("target_layer_ids")) |tl| {
                if (tl == .array and tl.array.items.len > 0 and tl.array.items.len <= MAX_DFLASH2_TAPS) {
                    cfg.tap_count = tl.array.items.len;
                    for (tl.array.items, 0..) |item, i| {
                        if (item != .integer or item.integer < 0) return error.InvalidConfig;
                        cfg.target_layer_ids[i] = @intCast(item.integer);
                    }
                }
            }
        }
        return cfg;
    }

    pub fn parseFromDir(allocator: std.mem.Allocator, dir: Io.Dir, io: Io, drafter_dir: []const u8) !DFlash2Config {
        const cfg_path = try std.fs.path.join(allocator, &.{ drafter_dir, "config.json" });
        defer allocator.free(cfg_path);
        const bytes = try dir.readFileAlloc(io, cfg_path, allocator, .limited(2 * 1024 * 1024));
        defer allocator.free(bytes);
        return try parseFromJson(allocator, bytes);
    }
};

pub const DFlash2LayerOffsets = struct {
    in_norm_off: usize,
    post_norm_off: usize,
    attn_conv_base_off: usize,
    attn_conv_proj_off: usize,
    q_proj_off: usize,
    k_proj_off: usize,
    v_proj_off: usize,
    o_proj_off: usize,
    q_norm_off: usize,
    k_norm_off: usize,
    mlp_conv_base_off: usize,
    mlp_conv_proj_off: usize,
    gate_proj_off: usize,
    up_proj_off: usize,
    down_proj_off: usize,
};

pub const DFlash2Hint8LayerBanks = struct {
    qkv_bank: hint8_mod.Hint8BankOffsets,
    o_proj: hint8_mod.Hint8MatrixOffsets,
    gate_up_bank: hint8_mod.Hint8BankOffsets,
    down_proj: hint8_mod.Hint8MatrixOffsets,
};

pub const DFlash2Hint8Weights = struct {
    allocator: std.mem.Allocator,
    weights_buf: Buffer,
    scales_buf: Buffer,
    owns_buffers: bool = true,
    fc: hint8_mod.Hint8MatrixOffsets,
    layers: []DFlash2Hint8LayerBanks,
    seed: u32 = hint8_mod.HINT8_SEED,

    pub fn totalBytes(self: *const DFlash2Hint8Weights) u64 {
        if (!self.owns_buffers) return 0;
        return self.weights_buf.logical_bytes + self.scales_buf.logical_bytes;
    }

    pub fn fcView(self: *const DFlash2Hint8Weights) hint8_mod.Hint8MatrixView {
        return .{
            .weights = &self.weights_buf,
            .weights_off = self.fc.w_off,
            .scales = &self.scales_buf,
            .scales_off = self.fc.s_off,
            .rows = self.fc.rows,
            .cols = self.fc.cols,
            .is_per_channel = true,
            .seed = self.seed,
        };
    }

    pub fn bankView(self: *const DFlash2Hint8Weights, bo: hint8_mod.Hint8BankOffsets) hint8_mod.Hint8BankView {
        return .{
            .weights = &self.weights_buf,
            .weights_off = bo.w_off,
            .scales = &self.scales_buf,
            .scales_off = bo.s_off,
            .num_slices = bo.num_slices,
            .cols = bo.cols,
            .slice_rows = bo.slice_rows,
            .weight_offsets = bo.weight_offsets,
            .scale_offsets = bo.scale_offsets,
            .scale_elem_offsets = bo.scale_elem_offsets,
            .is_per_channel = true,
            .seed = self.seed,
        };
    }

    /// Zero-copy 2-slice `[k_proj; v_proj]` view over slices 1..2 of `qkv_bank`.
    pub fn kvBankView(self: *const DFlash2Hint8Weights, li: usize) hint8_mod.Hint8BankView {
        const qkv = self.layers[li].qkv_bank;
        return .{
            .weights = &self.weights_buf,
            .weights_off = qkv.w_off + qkv.weight_offsets[1],
            .scales = &self.scales_buf,
            .scales_off = qkv.s_off + qkv.scale_offsets[1],
            .num_slices = 2,
            .cols = qkv.cols,
            .slice_rows = .{ qkv.slice_rows[1], qkv.slice_rows[2], 0, 0 },
            .weight_offsets = .{ 0, qkv.weight_offsets[2] - qkv.weight_offsets[1], 0, 0 },
            .scale_offsets = .{ 0, qkv.scale_offsets[2] - qkv.scale_offsets[1], 0, 0 },
            .scale_elem_offsets = .{ 0, qkv.scale_elem_offsets[2] - qkv.scale_elem_offsets[1], 0, 0 },
            .is_per_channel = true,
            .seed = self.seed,
        };
    }

    pub fn matrixView(self: *const DFlash2Hint8Weights, mo: hint8_mod.Hint8MatrixOffsets) hint8_mod.Hint8MatrixView {
        return .{
            .weights = &self.weights_buf,
            .weights_off = mo.w_off,
            .scales = &self.scales_buf,
            .scales_off = mo.s_off,
            .rows = mo.rows,
            .cols = mo.cols,
            .is_per_channel = true,
            .seed = self.seed,
        };
    }

    pub fn deinit(self: *DFlash2Hint8Weights) void {
        if (self.owns_buffers) {
            self.scales_buf.deinit();
            self.weights_buf.deinit();
        }
        self.allocator.free(self.layers);
        self.* = undefined;
    }
};

pub const DFlash2Weights = struct {
    allocator: std.mem.Allocator,
    config: DFlash2Config,
    buf: Buffer,
    owns_buf: bool = true,
    /// Backing mmap file when zero-copy mapped (released AFTER `buf.deinit()`).
    sf_file: ?model.SafetensorsFile = null,
    is_zero_copy: bool = false,
    /// Optional compact HINT8-PC 5-layer body + `fc` (~379 MB vs 757 MB BF16; unmaps BF16 file!).
    hint8: ?DFlash2Hint8Weights = null,
    /// Optional per-row INT8 codebooks (~105 MB vs 206 MB BF16; saves -101 MB!).
    sel_pred_i8: ?Buffer = null,
    sel_pred_scales: ?Buffer = null,
    sel_succ_i8: ?Buffer = null,
    sel_succ_scales: ?Buffer = null,
    owns_sel_i8: bool = true,
    sel_pred_i8_off: u64 = 0,
    sel_pred_scales_off: u64 = 0,
    sel_succ_i8_off: u64 = 0,
    sel_succ_scales_off: u64 = 0,

    fc_w_off: usize, // BF16 [H, tap_count * H] (0 when `hint8 != null`)
    hidden_norm_off: usize, // BF16 [H]
    norm_off: usize, // BF16 [H]
    sel_hidden_proj_off: usize, // BF16 [R, H]
    sel_pred_cb_off: usize, // BF16 [V, R] (0 when `sel_pred_i8 != null`)
    sel_succ_cb_off: usize, // BF16 [V, R] (0 when `sel_succ_i8 != null`)
    layers: []DFlash2LayerOffsets,

    pub fn totalGpuBytes(self: *const DFlash2Weights) u64 {
        var total: u64 = if (self.owns_buf) self.buf.logical_bytes else 0;
        if (self.hint8) |*h8| total += h8.totalBytes();
        if (self.owns_sel_i8) {
            if (self.sel_pred_i8) |*b| total += b.logical_bytes;
            if (self.sel_pred_scales) |*b| total += b.logical_bytes;
            if (self.sel_succ_i8) |*b| total += b.logical_bytes;
            if (self.sel_succ_scales) |*b| total += b.logical_bytes;
        }
        return total;
    }

    pub fn deinit(self: *DFlash2Weights) void {
        if (self.owns_sel_i8) {
            if (self.sel_succ_scales) |*b| b.deinit();
            if (self.sel_succ_i8) |*b| b.deinit();
            if (self.sel_pred_scales) |*b| b.deinit();
            if (self.sel_pred_i8) |*b| b.deinit();
        }
        if (self.hint8) |*h8| h8.deinit();
        if (self.owns_buf) self.buf.deinit();
        if (self.sf_file) |*sf| sf.deinit();
        self.allocator.free(self.layers);
        self.* = undefined;
    }

    /// Zero-copy loads embedded DFlash-2 weights directly from an open `Inkling2RfrtFile`
    /// backed by the parent's single `rfrt_buf` (non-owning shallow buffer views; parent
    /// `Inkling2MetalWeights.deinit()` always releases `dflash2` before `trunk_buf`).
    pub fn loadFromInkling2Rfrt(
        allocator: std.mem.Allocator,
        rfrt: anytype,
        rfrt_buf: Buffer,
        target_total_visits: usize,
    ) !DFlash2Weights {
        const cfg = rfrt.header.dflash2_config orelse return error.InvalidConfig;
        try cfg.validate(target_total_visits);

        const H = cfg.hidden_size;
        const Q = cfg.qDim();
        const KV = cfg.kvDim();
        const HD = cfg.head_dim;
        const I = cfg.intermediate_size;
        const R = cfg.selector_rank;
        const V = cfg.vocab_size;
        const NL = cfg.num_hidden_layers;
        const T = cfg.tap_count;
        const KCONV = cfg.conv_kernel_size;
        const CPROJ = cfg.convProjOutDim();
        const is_hint8 = rfrt.header.hasDFlash2Hint8();

        const reqOff = struct {
            fn get(rf: anytype, name: []const u8, expected_bytes: usize) !usize {
                const e = rf.require(name) catch return error.MissingWeight;
                if (e.byte_len != expected_bytes) return error.WeightShapeMismatch;
                return @intCast(e.data_offset);
            }
        }.get;

        const hidden_norm_off = try reqOff(rfrt, "dflash2.hidden_norm.weight", H * 2);
        const norm_off = try reqOff(rfrt, "dflash2.norm.weight", H * 2);
        const sel_hidden_proj_off = try reqOff(rfrt, "dflash2.sel.hidden_proj.weight", R * H * 2);

        const layers = try allocator.alloc(DFlash2LayerOffsets, NL);
        errdefer allocator.free(layers);

        var nb: [128]u8 = undefined;
        for (0..NL) |li| {
            layers[li] = .{
                .in_norm_off = try reqOff(rfrt, std.fmt.bufPrint(&nb, "dflash2.layers.{d}.input_layernorm.weight", .{li}) catch unreachable, H * 2),
                .post_norm_off = try reqOff(rfrt, std.fmt.bufPrint(&nb, "dflash2.layers.{d}.post_attention_layernorm.weight", .{li}) catch unreachable, H * 2),
                .attn_conv_base_off = try reqOff(rfrt, std.fmt.bufPrint(&nb, "dflash2.layers.{d}.attn_conv.base_kernel", .{li}) catch unreachable, 2 * KCONV * H * 2),
                .attn_conv_proj_off = try reqOff(rfrt, std.fmt.bufPrint(&nb, "dflash2.layers.{d}.attn_conv.kernel_proj.weight", .{li}) catch unreachable, CPROJ * H * 2),
                .q_proj_off = if (is_hint8) 0 else try reqOff(rfrt, std.fmt.bufPrint(&nb, "dflash2.layers.{d}.self_attn.q_proj.weight", .{li}) catch unreachable, Q * H * 2),
                .k_proj_off = if (is_hint8) 0 else try reqOff(rfrt, std.fmt.bufPrint(&nb, "dflash2.layers.{d}.self_attn.k_proj.weight", .{li}) catch unreachable, KV * H * 2),
                .v_proj_off = if (is_hint8) 0 else try reqOff(rfrt, std.fmt.bufPrint(&nb, "dflash2.layers.{d}.self_attn.v_proj.weight", .{li}) catch unreachable, KV * H * 2),
                .o_proj_off = if (is_hint8) 0 else try reqOff(rfrt, std.fmt.bufPrint(&nb, "dflash2.layers.{d}.self_attn.o_proj.weight", .{li}) catch unreachable, H * Q * 2),
                .q_norm_off = try reqOff(rfrt, std.fmt.bufPrint(&nb, "dflash2.layers.{d}.self_attn.q_norm.weight", .{li}) catch unreachable, HD * 2),
                .k_norm_off = try reqOff(rfrt, std.fmt.bufPrint(&nb, "dflash2.layers.{d}.self_attn.k_norm.weight", .{li}) catch unreachable, HD * 2),
                .mlp_conv_base_off = try reqOff(rfrt, std.fmt.bufPrint(&nb, "dflash2.layers.{d}.mlp_conv.base_kernel", .{li}) catch unreachable, 2 * KCONV * H * 2),
                .mlp_conv_proj_off = try reqOff(rfrt, std.fmt.bufPrint(&nb, "dflash2.layers.{d}.mlp_conv.kernel_proj.weight", .{li}) catch unreachable, CPROJ * H * 2),
                .gate_proj_off = if (is_hint8) 0 else try reqOff(rfrt, std.fmt.bufPrint(&nb, "dflash2.layers.{d}.mlp.gate_proj.weight", .{li}) catch unreachable, I * H * 2),
                .up_proj_off = if (is_hint8) 0 else try reqOff(rfrt, std.fmt.bufPrint(&nb, "dflash2.layers.{d}.mlp.up_proj.weight", .{li}) catch unreachable, I * H * 2),
                .down_proj_off = if (is_hint8) 0 else try reqOff(rfrt, std.fmt.bufPrint(&nb, "dflash2.layers.{d}.mlp.down_proj.weight", .{li}) catch unreachable, H * I * 2),
            };
        }

        if (is_hint8) {
            const h8_layers = try allocator.alloc(DFlash2Hint8LayerBanks, NL);
            errdefer allocator.free(h8_layers);

            const qkv_rows = [_]usize{ Q, KV, KV };
            const qkv_plan = hint8_mod.Hint8Bank.planBankOffsets(H, &qkv_rows, true);
            const gu_rows = [_]usize{ I, I };
            const gu_plan = hint8_mod.Hint8Bank.planBankOffsets(H, &gu_rows, true);

            const fc_mo = hint8_mod.Hint8MatrixOffsets{
                .w_off = @intCast(try reqOff(rfrt, "dflash2.fc_hint8.weight", H * T * H)),
                .s_off = @intCast(try reqOff(rfrt, "dflash2.fc_hint8.scale", H * 4)),
                .rows = H,
                .cols = T * H,
            };

            for (0..NL) |li| {
                const qkv_w = try reqOff(rfrt, std.fmt.bufPrint(&nb, "dflash2.layers.{d}.attn.qkv_hint8.weight", .{li}) catch unreachable, qkv_plan.weight_bytes);
                const qkv_s = try reqOff(rfrt, std.fmt.bufPrint(&nb, "dflash2.layers.{d}.attn.qkv_hint8.scale", .{li}) catch unreachable, qkv_plan.scale_bytes);
                const o_w = try reqOff(rfrt, std.fmt.bufPrint(&nb, "dflash2.layers.{d}.attn.o_hint8.weight", .{li}) catch unreachable, H * Q);
                const o_s = try reqOff(rfrt, std.fmt.bufPrint(&nb, "dflash2.layers.{d}.attn.o_hint8.scale", .{li}) catch unreachable, H * 4);
                const gu_w = try reqOff(rfrt, std.fmt.bufPrint(&nb, "dflash2.layers.{d}.mlp.gate_up_hint8.weight", .{li}) catch unreachable, gu_plan.weight_bytes);
                const gu_s = try reqOff(rfrt, std.fmt.bufPrint(&nb, "dflash2.layers.{d}.mlp.gate_up_hint8.scale", .{li}) catch unreachable, gu_plan.scale_bytes);
                const d_w = try reqOff(rfrt, std.fmt.bufPrint(&nb, "dflash2.layers.{d}.mlp.down_hint8.weight", .{li}) catch unreachable, H * I);
                const d_s = try reqOff(rfrt, std.fmt.bufPrint(&nb, "dflash2.layers.{d}.mlp.down_hint8.scale", .{li}) catch unreachable, H * 4);

                h8_layers[li] = .{
                    .qkv_bank = .{
                        .w_off = @intCast(qkv_w),
                        .s_off = @intCast(qkv_s),
                        .num_slices = 3,
                        .cols = H,
                        .slice_rows = qkv_plan.slice_rows,
                        .weight_offsets = qkv_plan.weight_offsets,
                        .scale_offsets = qkv_plan.scale_offsets,
                        .scale_elem_offsets = qkv_plan.scale_elem_offsets,
                    },
                    .o_proj = .{ .w_off = @intCast(o_w), .s_off = @intCast(o_s), .rows = H, .cols = Q },
                    .gate_up_bank = .{
                        .w_off = @intCast(gu_w),
                        .s_off = @intCast(gu_s),
                        .num_slices = 2,
                        .cols = H,
                        .slice_rows = gu_plan.slice_rows,
                        .weight_offsets = gu_plan.weight_offsets,
                        .scale_offsets = gu_plan.scale_offsets,
                        .scale_elem_offsets = gu_plan.scale_elem_offsets,
                    },
                    .down_proj = .{ .w_off = @intCast(d_w), .s_off = @intCast(d_s), .rows = H, .cols = I },
                };
            }

            const pi_off: u64 = @intCast(try reqOff(rfrt, "dflash2.sel_pred_i8.weight", V * R));
            const ps_off: u64 = @intCast(try reqOff(rfrt, "dflash2.sel_pred_i8.scale", V * 4));
            const si_off: u64 = @intCast(try reqOff(rfrt, "dflash2.sel_succ_i8.weight", V * R));
            const ss_off: u64 = @intCast(try reqOff(rfrt, "dflash2.sel_succ_i8.scale", V * 4));

            return .{
                .allocator = allocator,
                .config = cfg,
                .buf = rfrt_buf,
                .owns_buf = false,
                .sf_file = null,
                .is_zero_copy = true,
                .hint8 = .{
                    .allocator = allocator,
                    .weights_buf = rfrt_buf,
                    .scales_buf = rfrt_buf,
                    .owns_buffers = false,
                    .fc = fc_mo,
                    .layers = h8_layers,
                    .seed = rfrt.header.hint8_seed,
                },
                .sel_pred_i8 = rfrt_buf,
                .sel_pred_scales = rfrt_buf,
                .sel_succ_i8 = rfrt_buf,
                .sel_succ_scales = rfrt_buf,
                .owns_sel_i8 = false,
                .sel_pred_i8_off = pi_off,
                .sel_pred_scales_off = ps_off,
                .sel_succ_i8_off = si_off,
                .sel_succ_scales_off = ss_off,
                .fc_w_off = 0,
                .hidden_norm_off = hidden_norm_off,
                .norm_off = norm_off,
                .sel_hidden_proj_off = sel_hidden_proj_off,
                .sel_pred_cb_off = 0,
                .sel_succ_cb_off = 0,
                .layers = layers,
            };
        }

        const fc_w_off = try reqOff(rfrt, "dflash2.fc.weight", H * T * H * 2);
        const sel_pred_cb_off = try reqOff(rfrt, "dflash2.sel_pred_cb", V * R * 2);
        const sel_succ_cb_off = try reqOff(rfrt, "dflash2.sel_succ_cb", V * R * 2);
        return .{
            .allocator = allocator,
            .config = cfg,
            .buf = rfrt_buf,
            .owns_buf = false,
            .sf_file = null,
            .is_zero_copy = true,
            .fc_w_off = fc_w_off,
            .hidden_norm_off = hidden_norm_off,
            .norm_off = norm_off,
            .sel_hidden_proj_off = sel_hidden_proj_off,
            .sel_pred_cb_off = sel_pred_cb_off,
            .sel_succ_cb_off = sel_succ_cb_off,
            .layers = layers,
        };
    }

    pub fn loadFromDir(
        allocator: std.mem.Allocator,
        device: *Device,
        dir: Io.Dir,
        io: Io,
        drafter_dir: []const u8,
        target_total_visits: usize,
        quant_mode: hint8_mod.DenseQuantMode,
        hint8_kernels: ?*const hint8_mod.Hint8KernelLib,
    ) !DFlash2Weights {
        const cfg = try DFlash2Config.parseFromDir(allocator, dir, io, drafter_dir);
        try cfg.validate(target_total_visits);

        const st_path = try std.fs.path.join(allocator, &.{ drafter_dir, "model.safetensors" });
        defer allocator.free(st_path);
        var sf = try model.SafetensorsFile.openFile(allocator, dir, io, st_path);
        var keep_sf = false;
        defer if (!keep_sf) sf.deinit();

        const H = cfg.hidden_size;
        const Q = cfg.qDim();
        const KV = cfg.kvDim();
        const HD = cfg.head_dim;
        const I = cfg.intermediate_size;
        const R = cfg.selector_rank;
        const V = cfg.vocab_size;
        const NL = cfg.num_hidden_layers;
        const T = cfg.tap_count;
        const KCONV = cfg.conv_kernel_size;
        const CPROJ = cfg.convProjOutDim();

        const layers = try allocator.alloc(DFlash2LayerOffsets, NL);
        errdefer allocator.free(layers);

        // Fast compact HINT8-PC path (~511 MB total vs 990 MB BF16 + 870 MB Q8_0 = -1.35 GB!):
        // Quantizes 5-layer body + `fc` to HINT8-PC and codebooks to per-row INT8 straight from
        // mmap'd `model.safetensors`, copies tiny permanent BF16 norms/convs (~28 MB), then
        // immediately unmaps `model.safetensors` so 0 MB of BF16 drafter is retained!
        if (quant_mode.isHint8() and
            hint8_kernels != null and
            (H % hint8_mod.HINT8_BLOCK_SIZE == 0) and
            ((T * H) % hint8_mod.HINT8_BLOCK_SIZE == 0) and
            (Q % hint8_mod.HINT8_BLOCK_SIZE == 0) and
            (I % hint8_mod.HINT8_BLOCK_SIZE == 0))
        {
            const hk = hint8_kernels.?;
            const h8_align = hint8_mod.HINT8_SLICE_ALIGN;

            var plan_off: usize = 0;
            const allocSmall = struct {
                fn next(cur: *usize, nbytes: usize) usize {
                    const o = alignUp(cur.*, 64);
                    cur.* = o + nbytes;
                    return o;
                }
            }.next;

            const hidden_norm_off = allocSmall(&plan_off, H * 2);
            const norm_off = allocSmall(&plan_off, H * 2);
            const sel_hidden_proj_off = allocSmall(&plan_off, R * H * 2);
            for (0..NL) |li| {
                layers[li] = .{
                    .in_norm_off = allocSmall(&plan_off, H * 2),
                    .post_norm_off = allocSmall(&plan_off, H * 2),
                    .attn_conv_base_off = allocSmall(&plan_off, 2 * KCONV * H * 2),
                    .attn_conv_proj_off = allocSmall(&plan_off, CPROJ * H * 2),
                    .q_proj_off = 0,
                    .k_proj_off = 0,
                    .v_proj_off = 0,
                    .o_proj_off = 0,
                    .q_norm_off = allocSmall(&plan_off, HD * 2),
                    .k_norm_off = allocSmall(&plan_off, HD * 2),
                    .mlp_conv_base_off = allocSmall(&plan_off, 2 * KCONV * H * 2),
                    .mlp_conv_proj_off = allocSmall(&plan_off, CPROJ * H * 2),
                    .gate_proj_off = 0,
                    .up_proj_off = 0,
                    .down_proj_off = 0,
                };
            }

            var buf = try Buffer.initWithTier(device, @max(plan_off, 64), .shared, .long_lived);
            errdefer buf.deinit();
            const dst = try buf.asBytesMut();

            const copyRaw = struct {
                fn go(f: *const model.SafetensorsFile, dst_bytes: []u8, name: []const u8, off: usize, expected: usize) !void {
                    const raw = f.tensorBytes(name) catch return error.MissingWeight;
                    if (raw.len != expected) return error.WeightShapeMismatch;
                    @memcpy(dst_bytes[off .. off + expected], raw);
                }
            }.go;

            try copyRaw(&sf, dst, "hidden_norm.weight", hidden_norm_off, H * 2);
            try copyRaw(&sf, dst, "norm.weight", norm_off, H * 2);
            try copyRaw(&sf, dst, "candidate_selector.hidden_projection.weight", sel_hidden_proj_off, R * H * 2);
            var nb: [160]u8 = undefined;
            for (0..NL) |li| {
                const L = layers[li];
                try copyRaw(&sf, dst, std.fmt.bufPrint(&nb, "layers.{d}.input_layernorm.weight", .{li}) catch unreachable, L.in_norm_off, H * 2);
                try copyRaw(&sf, dst, std.fmt.bufPrint(&nb, "layers.{d}.post_attention_layernorm.weight", .{li}) catch unreachable, L.post_norm_off, H * 2);
                try copyRaw(&sf, dst, std.fmt.bufPrint(&nb, "layers.{d}.attention_conv.base_kernel", .{li}) catch unreachable, L.attn_conv_base_off, 2 * KCONV * H * 2);
                try copyRaw(&sf, dst, std.fmt.bufPrint(&nb, "layers.{d}.attention_conv.kernel_projection.weight", .{li}) catch unreachable, L.attn_conv_proj_off, CPROJ * H * 2);
                try copyRaw(&sf, dst, std.fmt.bufPrint(&nb, "layers.{d}.self_attn.q_norm.weight", .{li}) catch unreachable, L.q_norm_off, HD * 2);
                try copyRaw(&sf, dst, std.fmt.bufPrint(&nb, "layers.{d}.self_attn.k_norm.weight", .{li}) catch unreachable, L.k_norm_off, HD * 2);
                try copyRaw(&sf, dst, std.fmt.bufPrint(&nb, "layers.{d}.mlp_conv.base_kernel", .{li}) catch unreachable, L.mlp_conv_base_off, 2 * KCONV * H * 2);
                try copyRaw(&sf, dst, std.fmt.bufPrint(&nb, "layers.{d}.mlp_conv.kernel_projection.weight", .{li}) catch unreachable, L.mlp_conv_proj_off, CPROJ * H * 2);
            }

            // Plan compact HINT8-PC body offsets (`fc` + 5 layers)
            const h8_layers = try allocator.alloc(DFlash2Hint8LayerBanks, NL);
            errdefer allocator.free(h8_layers);
            var w_off: usize = 0;
            var s_off: usize = 0;

            w_off = alignUp(w_off, h8_align);
            s_off = alignUp(s_off, h8_align);
            const fc_mo = hint8_mod.Hint8MatrixOffsets{
                .w_off = @intCast(w_off),
                .s_off = @intCast(s_off),
                .rows = H,
                .cols = T * H,
            };
            w_off += H * (T * H);
            s_off += H * 4;

            const qkv_rows = [_]usize{ Q, KV, KV };
            const qkv_plan = hint8_mod.Hint8Bank.planBankOffsets(H, &qkv_rows, true);
            const gu_rows = [_]usize{ I, I };
            const gu_plan = hint8_mod.Hint8Bank.planBankOffsets(H, &gu_rows, true);

            for (0..NL) |li| {
                w_off = alignUp(w_off, h8_align);
                s_off = alignUp(s_off, h8_align);
                const qkv_bo = hint8_mod.Hint8BankOffsets{
                    .w_off = @intCast(w_off),
                    .s_off = @intCast(s_off),
                    .num_slices = 3,
                    .cols = H,
                    .slice_rows = qkv_plan.slice_rows,
                    .weight_offsets = qkv_plan.weight_offsets,
                    .scale_offsets = qkv_plan.scale_offsets,
                    .scale_elem_offsets = qkv_plan.scale_elem_offsets,
                };
                w_off += qkv_plan.weight_bytes;
                s_off += qkv_plan.scale_bytes;

                w_off = alignUp(w_off, h8_align);
                s_off = alignUp(s_off, h8_align);
                const o_mo = hint8_mod.Hint8MatrixOffsets{ .w_off = @intCast(w_off), .s_off = @intCast(s_off), .rows = H, .cols = Q };
                w_off += H * Q;
                s_off += H * 4;

                w_off = alignUp(w_off, h8_align);
                s_off = alignUp(s_off, h8_align);
                const gu_bo = hint8_mod.Hint8BankOffsets{
                    .w_off = @intCast(w_off),
                    .s_off = @intCast(s_off),
                    .num_slices = 2,
                    .cols = H,
                    .slice_rows = gu_plan.slice_rows,
                    .weight_offsets = gu_plan.weight_offsets,
                    .scale_offsets = gu_plan.scale_offsets,
                    .scale_elem_offsets = gu_plan.scale_elem_offsets,
                };
                w_off += gu_plan.weight_bytes;
                s_off += gu_plan.scale_bytes;

                w_off = alignUp(w_off, h8_align);
                s_off = alignUp(s_off, h8_align);
                const d_mo = hint8_mod.Hint8MatrixOffsets{ .w_off = @intCast(w_off), .s_off = @intCast(s_off), .rows = H, .cols = I };
                w_off += H * I;
                s_off += H * 4;

                h8_layers[li] = .{
                    .qkv_bank = qkv_bo,
                    .o_proj = o_mo,
                    .gate_up_bank = gu_bo,
                    .down_proj = d_mo,
                };
            }

            var w_buf = try Buffer.initWithTier(device, @max(alignUp(w_off, h8_align), h8_align), .private, .long_lived);
            errdefer w_buf.deinit();
            var s_buf = try Buffer.initWithTier(device, @max(alignUp(s_off, h8_align), h8_align), .private, .long_lived);
            errdefer s_buf.deinit();

            // Per-row INT8 codebooks (-101 MB vs BF16!)
            var pred_i8 = try Buffer.initWithTier(device, V * R, .private, .long_lived);
            errdefer pred_i8.deinit();
            var pred_s = try Buffer.initWithTier(device, V * 4, .private, .long_lived);
            errdefer pred_s.deinit();
            var succ_i8 = try Buffer.initWithTier(device, V * R, .private, .long_lived);
            errdefer succ_i8.deinit();
            var succ_s = try Buffer.initWithTier(device, V * 4, .private, .long_lived);
            errdefer succ_s.deinit();

            var quant_lib = try device.loadLibraryFromData(dflash2_metallib_bytes);
            defer quant_lib.deinit();
            var quant_cb_pipe = try Pipeline.initWithOptions(device, &quant_lib, "dflash2_quantize_bf16_to_i8_per_row", .{
                .max_total_threads_per_threadgroup = 128,
                .tg_size_multiple_of_simd = true,
            });
            defer quant_cb_pipe.deinit();

            const stage_bytes: usize = 64 * 1024 * 1024;
            var stage = try Buffer.initWithTier(device, stage_bytes, .shared, .transient);
            defer stage.deinit();
            const stage_slice = try stage.asBytesMut();

            const QuantHint8Job = struct {
                stage_off: u64,
                w_off: u64,
                s_off: u64,
                rows: u32,
                cols: u32,
            };
            var pending: std.ArrayList(QuantHint8Job) = .empty;
            defer pending.deinit(allocator);
            var stage_used: usize = 0;

            const flushHint8 = struct {
                fn run(
                    dev: *Device,
                    hk_lib: *const hint8_mod.Hint8KernelLib,
                    st_buf: *const Buffer,
                    dst_w: *const Buffer,
                    dst_s: *const Buffer,
                    jobs: *std.ArrayList(QuantHint8Job),
                    used: *usize,
                ) !void {
                    if (jobs.items.len == 0) return;
                    var cmd = try dev.beginCommandBuffer();
                    defer cmd.deinit();
                    var enc = try cmd.beginComputeEncoderConcurrent();
                    for (jobs.items) |j| {
                        hk_lib.encodeConvertBf16ToHint8(&enc, st_buf, j.stage_off, dst_w, j.w_off, dst_s, j.s_off, j.rows, j.cols, true, hint8_mod.HINT8_SEED);
                    }
                    enc.end();
                    _ = try cmd.commitAndWait(null, "dflash2_hint8_quant");
                    jobs.clearRetainingCapacity();
                    used.* = 0;
                }
            }.run;

            const enqueueHint8 = struct {
                fn add(
                    alloc: std.mem.Allocator,
                    dev: *Device,
                    hk_lib: *const hint8_mod.Hint8KernelLib,
                    f: *const model.SafetensorsFile,
                    st_buf: *const Buffer,
                    st_bytes: []u8,
                    dst_w: *const Buffer,
                    dst_s: *const Buffer,
                    jobs: *std.ArrayList(QuantHint8Job),
                    used: *usize,
                    name: []const u8,
                    dst_w_off: u64,
                    dst_s_off: u64,
                    rows: usize,
                    cols: usize,
                ) !void {
                    const raw = f.tensorBytes(name) catch return error.MissingWeight;
                    if (raw.len != rows * cols * 2) return error.WeightShapeMismatch;
                    const row_bytes = cols * 2;
                    var r0: usize = 0;
                    while (r0 < rows) {
                        const avail = st_bytes.len - alignUp(used.*, 256);
                        if (avail < row_bytes) {
                            try flushHint8(dev, hk_lib, st_buf, dst_w, dst_s, jobs, used);
                            continue;
                        }
                        const chunk_rows = @min(rows - r0, avail / row_bytes);
                        const s_off_cur = alignUp(used.*, 256);
                        const chunk_bytes = chunk_rows * row_bytes;
                        @memcpy(st_bytes[s_off_cur .. s_off_cur + chunk_bytes], raw[r0 * row_bytes .. r0 * row_bytes + chunk_bytes]);
                        try jobs.append(alloc, .{
                            .stage_off = @intCast(s_off_cur),
                            .w_off = dst_w_off + @as(u64, r0 * cols),
                            .s_off = dst_s_off + @as(u64, r0 * 4),
                            .rows = @intCast(chunk_rows),
                            .cols = @intCast(cols),
                        });
                        used.* = s_off_cur + chunk_bytes;
                        r0 += chunk_rows;
                    }
                }
            }.add;

            try enqueueHint8(allocator, device, hk, &sf, &stage, stage_slice, &w_buf, &s_buf, &pending, &stage_used, "fc.weight", fc_mo.w_off, fc_mo.s_off, H, T * H);
            for (0..NL) |li| {
                const HL = h8_layers[li];
                try enqueueHint8(allocator, device, hk, &sf, &stage, stage_slice, &w_buf, &s_buf, &pending, &stage_used, std.fmt.bufPrint(&nb, "layers.{d}.self_attn.q_proj.weight", .{li}) catch unreachable, HL.qkv_bank.w_off + HL.qkv_bank.weight_offsets[0], HL.qkv_bank.s_off + HL.qkv_bank.scale_offsets[0], Q, H);
                try enqueueHint8(allocator, device, hk, &sf, &stage, stage_slice, &w_buf, &s_buf, &pending, &stage_used, std.fmt.bufPrint(&nb, "layers.{d}.self_attn.k_proj.weight", .{li}) catch unreachable, HL.qkv_bank.w_off + HL.qkv_bank.weight_offsets[1], HL.qkv_bank.s_off + HL.qkv_bank.scale_offsets[1], KV, H);
                try enqueueHint8(allocator, device, hk, &sf, &stage, stage_slice, &w_buf, &s_buf, &pending, &stage_used, std.fmt.bufPrint(&nb, "layers.{d}.self_attn.v_proj.weight", .{li}) catch unreachable, HL.qkv_bank.w_off + HL.qkv_bank.weight_offsets[2], HL.qkv_bank.s_off + HL.qkv_bank.scale_offsets[2], KV, H);
                try enqueueHint8(allocator, device, hk, &sf, &stage, stage_slice, &w_buf, &s_buf, &pending, &stage_used, std.fmt.bufPrint(&nb, "layers.{d}.self_attn.o_proj.weight", .{li}) catch unreachable, HL.o_proj.w_off, HL.o_proj.s_off, H, Q);
                try enqueueHint8(allocator, device, hk, &sf, &stage, stage_slice, &w_buf, &s_buf, &pending, &stage_used, std.fmt.bufPrint(&nb, "layers.{d}.mlp.gate_proj.weight", .{li}) catch unreachable, HL.gate_up_bank.w_off + HL.gate_up_bank.weight_offsets[0], HL.gate_up_bank.s_off + HL.gate_up_bank.scale_offsets[0], I, H);
                try enqueueHint8(allocator, device, hk, &sf, &stage, stage_slice, &w_buf, &s_buf, &pending, &stage_used, std.fmt.bufPrint(&nb, "layers.{d}.mlp.up_proj.weight", .{li}) catch unreachable, HL.gate_up_bank.w_off + HL.gate_up_bank.weight_offsets[1], HL.gate_up_bank.s_off + HL.gate_up_bank.scale_offsets[1], I, H);
                try enqueueHint8(allocator, device, hk, &sf, &stage, stage_slice, &w_buf, &s_buf, &pending, &stage_used, std.fmt.bufPrint(&nb, "layers.{d}.mlp.down_proj.weight", .{li}) catch unreachable, HL.down_proj.w_off, HL.down_proj.s_off, H, I);
            }
            try flushHint8(device, hk, &stage, &w_buf, &s_buf, &pending, &stage_used);

            // Quantize `predecessor_codebook` & `successor_codebook` to per-row INT8 via transient staging
            const quantCodebook = struct {
                fn go(
                    dev: *Device,
                    pipe: *const Pipeline,
                    f: *const model.SafetensorsFile,
                    st_buf: *const Buffer,
                    st_bytes: []u8,
                    name: []const u8,
                    dst_i8: *const Buffer,
                    dst_s: *const Buffer,
                    rows: usize,
                    cols: usize,
                ) !void {
                    const raw = f.tensorBytes(name) catch return error.MissingWeight;
                    if (raw.len != rows * cols * 2) return error.WeightShapeMismatch;
                    const row_bytes = cols * 2;
                    const max_rows_per_chunk = st_bytes.len / row_bytes;
                    var r0: usize = 0;
                    while (r0 < rows) {
                        const rc = @min(rows - r0, max_rows_per_chunk);
                        @memcpy(st_bytes[0 .. rc * row_bytes], raw[r0 * row_bytes .. (r0 + rc) * row_bytes]);
                        const qp = QuantI8Params{ .rows = @intCast(rc), .cols = @intCast(cols) };
                        var cmd = try dev.beginCommandBuffer();
                        defer cmd.deinit();
                        var enc = try cmd.beginComputeEncoderConcurrent();
                        enc.dispatchThreadgroupsFast(
                            pipe,
                            .{ (rc + 3) / 4, 1, 1 },
                            .{ 128, 1, 1 },
                            &.{
                                .{ .buffer = st_buf, .offset = 0, .index = 0 },
                                .{ .buffer = dst_i8, .offset = @intCast(r0 * cols), .index = 1 },
                                .{ .buffer = dst_s, .offset = @intCast(r0 * 4), .index = 2 },
                            },
                            &.{BytesBinding.fromValue(QuantI8Params, &qp, 3)},
                        );
                        enc.end();
                        _ = try cmd.commitAndWait(null, "dflash2_cb_i8_quant");
                        r0 += rc;
                    }
                }
            }.go;
            try quantCodebook(device, &quant_cb_pipe, &sf, &stage, stage_slice, "candidate_selector.predecessor_codebook", &pred_i8, &pred_s, V, R);
            try quantCodebook(device, &quant_cb_pipe, &sf, &stage, stage_slice, "candidate_selector.successor_codebook", &succ_i8, &succ_s, V, R);

            // `keep_sf` stays false -> `sf.deinit()` unmaps `drafter/model.safetensors` immediately!
            return .{
                .allocator = allocator,
                .config = cfg,
                .buf = buf,
                .sf_file = null,
                .is_zero_copy = false,
                .hint8 = .{
                    .allocator = allocator,
                    .weights_buf = w_buf,
                    .scales_buf = s_buf,
                    .fc = fc_mo,
                    .layers = h8_layers,
                },
                .sel_pred_i8 = pred_i8,
                .sel_pred_scales = pred_s,
                .sel_succ_i8 = succ_i8,
                .sel_succ_scales = succ_s,
                .fc_w_off = 0,
                .hidden_norm_off = hidden_norm_off,
                .norm_off = norm_off,
                .sel_hidden_proj_off = sel_hidden_proj_off,
                .sel_pred_cb_off = 0,
                .sel_succ_cb_off = 0,
                .layers = layers,
            };
        }

        // Try zero-copy mmap path first when every tensor is 16B-aligned in the file.
        const page_sz = std.heap.pageSize();
        var can_zero_copy = false;
        if (sf.mmapSlice()) |mapped| {
            const aligned_len = alignUp(mapped.len, page_sz);
            if (aligned_len <= device.info.max_buffer_length and (sf.payload_offset & 15) == 0) {
                can_zero_copy = true;
                var name_buf: [160]u8 = undefined;
                const checkAligned = struct {
                    fn ok(f: *const model.SafetensorsFile, name: []const u8, expected: usize) bool {
                        const info = f.findTensor(name) orelse return false;
                        if (info.byteLen() != expected) return false;
                        return ((f.payload_offset + info.data_start) & 15) == 0;
                    }
                }.ok;
                can_zero_copy = checkAligned(&sf, "fc.weight", H * T * H * 2) and
                    checkAligned(&sf, "hidden_norm.weight", H * 2) and
                    checkAligned(&sf, "norm.weight", H * 2) and
                    checkAligned(&sf, "candidate_selector.hidden_projection.weight", R * H * 2) and
                    checkAligned(&sf, "candidate_selector.predecessor_codebook", V * R * 2) and
                    checkAligned(&sf, "candidate_selector.successor_codebook", V * R * 2);
                if (can_zero_copy) {
                    for (0..NL) |li| {
                        can_zero_copy = checkAligned(&sf, std.fmt.bufPrint(&name_buf, "layers.{d}.input_layernorm.weight", .{li}) catch unreachable, H * 2) and
                            checkAligned(&sf, std.fmt.bufPrint(&name_buf, "layers.{d}.post_attention_layernorm.weight", .{li}) catch unreachable, H * 2) and
                            checkAligned(&sf, std.fmt.bufPrint(&name_buf, "layers.{d}.attention_conv.base_kernel", .{li}) catch unreachable, 2 * KCONV * H * 2) and
                            checkAligned(&sf, std.fmt.bufPrint(&name_buf, "layers.{d}.attention_conv.kernel_projection.weight", .{li}) catch unreachable, CPROJ * H * 2) and
                            checkAligned(&sf, std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.q_proj.weight", .{li}) catch unreachable, Q * H * 2) and
                            checkAligned(&sf, std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.k_proj.weight", .{li}) catch unreachable, KV * H * 2) and
                            checkAligned(&sf, std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.v_proj.weight", .{li}) catch unreachable, KV * H * 2) and
                            checkAligned(&sf, std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.o_proj.weight", .{li}) catch unreachable, H * Q * 2) and
                            checkAligned(&sf, std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.q_norm.weight", .{li}) catch unreachable, HD * 2) and
                            checkAligned(&sf, std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.k_norm.weight", .{li}) catch unreachable, HD * 2) and
                            checkAligned(&sf, std.fmt.bufPrint(&name_buf, "layers.{d}.mlp_conv.base_kernel", .{li}) catch unreachable, 2 * KCONV * H * 2) and
                            checkAligned(&sf, std.fmt.bufPrint(&name_buf, "layers.{d}.mlp_conv.kernel_projection.weight", .{li}) catch unreachable, CPROJ * H * 2) and
                            checkAligned(&sf, std.fmt.bufPrint(&name_buf, "layers.{d}.mlp.gate_proj.weight", .{li}) catch unreachable, I * H * 2) and
                            checkAligned(&sf, std.fmt.bufPrint(&name_buf, "layers.{d}.mlp.up_proj.weight", .{li}) catch unreachable, I * H * 2) and
                            checkAligned(&sf, std.fmt.bufPrint(&name_buf, "layers.{d}.mlp.down_proj.weight", .{li}) catch unreachable, H * I * 2);
                        if (!can_zero_copy) break;
                    }
                }
                if (can_zero_copy) {
                    if (Buffer.initNoCopy(device, @ptrCast(mapped.ptr), aligned_len)) |buf| {
                        const fileOff = struct {
                            fn get(f: *const model.SafetensorsFile, name: []const u8, expected: usize) !usize {
                                const info = f.findTensor(name) orelse return error.MissingWeight;
                                if (info.byteLen() != expected) return error.WeightShapeMismatch;
                                return f.payload_offset + info.data_start;
                            }
                        }.get;
                        var nb: [160]u8 = undefined;
                        for (0..NL) |li| {
                            layers[li] = .{
                                .in_norm_off = try fileOff(&sf, std.fmt.bufPrint(&nb, "layers.{d}.input_layernorm.weight", .{li}) catch unreachable, H * 2),
                                .post_norm_off = try fileOff(&sf, std.fmt.bufPrint(&nb, "layers.{d}.post_attention_layernorm.weight", .{li}) catch unreachable, H * 2),
                                .attn_conv_base_off = try fileOff(&sf, std.fmt.bufPrint(&nb, "layers.{d}.attention_conv.base_kernel", .{li}) catch unreachable, 2 * KCONV * H * 2),
                                .attn_conv_proj_off = try fileOff(&sf, std.fmt.bufPrint(&nb, "layers.{d}.attention_conv.kernel_projection.weight", .{li}) catch unreachable, CPROJ * H * 2),
                                .q_proj_off = try fileOff(&sf, std.fmt.bufPrint(&nb, "layers.{d}.self_attn.q_proj.weight", .{li}) catch unreachable, Q * H * 2),
                                .k_proj_off = try fileOff(&sf, std.fmt.bufPrint(&nb, "layers.{d}.self_attn.k_proj.weight", .{li}) catch unreachable, KV * H * 2),
                                .v_proj_off = try fileOff(&sf, std.fmt.bufPrint(&nb, "layers.{d}.self_attn.v_proj.weight", .{li}) catch unreachable, KV * H * 2),
                                .o_proj_off = try fileOff(&sf, std.fmt.bufPrint(&nb, "layers.{d}.self_attn.o_proj.weight", .{li}) catch unreachable, H * Q * 2),
                                .q_norm_off = try fileOff(&sf, std.fmt.bufPrint(&nb, "layers.{d}.self_attn.q_norm.weight", .{li}) catch unreachable, HD * 2),
                                .k_norm_off = try fileOff(&sf, std.fmt.bufPrint(&nb, "layers.{d}.self_attn.k_norm.weight", .{li}) catch unreachable, HD * 2),
                                .mlp_conv_base_off = try fileOff(&sf, std.fmt.bufPrint(&nb, "layers.{d}.mlp_conv.base_kernel", .{li}) catch unreachable, 2 * KCONV * H * 2),
                                .mlp_conv_proj_off = try fileOff(&sf, std.fmt.bufPrint(&nb, "layers.{d}.mlp_conv.kernel_projection.weight", .{li}) catch unreachable, CPROJ * H * 2),
                                .gate_proj_off = try fileOff(&sf, std.fmt.bufPrint(&nb, "layers.{d}.mlp.gate_proj.weight", .{li}) catch unreachable, I * H * 2),
                                .up_proj_off = try fileOff(&sf, std.fmt.bufPrint(&nb, "layers.{d}.mlp.up_proj.weight", .{li}) catch unreachable, I * H * 2),
                                .down_proj_off = try fileOff(&sf, std.fmt.bufPrint(&nb, "layers.{d}.mlp.down_proj.weight", .{li}) catch unreachable, H * I * 2),
                            };
                        }
                        const res = DFlash2Weights{
                            .allocator = allocator,
                            .config = cfg,
                            .buf = buf,
                            .sf_file = sf,
                            .is_zero_copy = true,
                            .fc_w_off = try fileOff(&sf, "fc.weight", H * T * H * 2),
                            .hidden_norm_off = try fileOff(&sf, "hidden_norm.weight", H * 2),
                            .norm_off = try fileOff(&sf, "norm.weight", H * 2),
                            .sel_hidden_proj_off = try fileOff(&sf, "candidate_selector.hidden_projection.weight", R * H * 2),
                            .sel_pred_cb_off = try fileOff(&sf, "candidate_selector.predecessor_codebook", V * R * 2),
                            .sel_succ_cb_off = try fileOff(&sf, "candidate_selector.successor_codebook", V * R * 2),
                            .layers = layers,
                        };
                        keep_sf = true;
                        return res;
                    } else |_| {}
                }
            }
        }

        // Copy fallback when mmap or alignment is unavailable.
        var plan_off: usize = 0;
        const allocArena = struct {
            fn next(cur: *usize, nbytes: usize) usize {
                const o = alignUp(cur.*, 64);
                cur.* = o + nbytes;
                return o;
            }
        }.next;

        const fc_w_off = allocArena(&plan_off, H * T * H * 2);
        const hidden_norm_off = allocArena(&plan_off, H * 2);
        const norm_off = allocArena(&plan_off, H * 2);
        const sel_hidden_proj_off = allocArena(&plan_off, R * H * 2);
        const sel_pred_cb_off = allocArena(&plan_off, V * R * 2);
        const sel_succ_cb_off = allocArena(&plan_off, V * R * 2);

        for (0..NL) |li| {
            layers[li] = .{
                .in_norm_off = allocArena(&plan_off, H * 2),
                .post_norm_off = allocArena(&plan_off, H * 2),
                .attn_conv_base_off = allocArena(&plan_off, 2 * KCONV * H * 2),
                .attn_conv_proj_off = allocArena(&plan_off, CPROJ * H * 2),
                .q_proj_off = allocArena(&plan_off, Q * H * 2),
                .k_proj_off = allocArena(&plan_off, KV * H * 2),
                .v_proj_off = allocArena(&plan_off, KV * H * 2),
                .o_proj_off = allocArena(&plan_off, H * Q * 2),
                .q_norm_off = allocArena(&plan_off, HD * 2),
                .k_norm_off = allocArena(&plan_off, HD * 2),
                .mlp_conv_base_off = allocArena(&plan_off, 2 * KCONV * H * 2),
                .mlp_conv_proj_off = allocArena(&plan_off, CPROJ * H * 2),
                .gate_proj_off = allocArena(&plan_off, I * H * 2),
                .up_proj_off = allocArena(&plan_off, I * H * 2),
                .down_proj_off = allocArena(&plan_off, H * I * 2),
            };
        }

        var buf = try Buffer.initWithTier(device, @max(plan_off, 64), .shared, .long_lived);
        errdefer buf.deinit();
        const dst = try buf.asBytesMut();

        const copyRaw = struct {
            fn go(f: *const model.SafetensorsFile, dst_bytes: []u8, name: []const u8, off: usize, expected: usize) !void {
                const raw = f.tensorBytes(name) catch return error.MissingWeight;
                if (raw.len != expected) return error.WeightShapeMismatch;
                @memcpy(dst_bytes[off .. off + expected], raw);
            }
        }.go;

        try copyRaw(&sf, dst, "fc.weight", fc_w_off, H * T * H * 2);
        try copyRaw(&sf, dst, "hidden_norm.weight", hidden_norm_off, H * 2);
        try copyRaw(&sf, dst, "norm.weight", norm_off, H * 2);
        try copyRaw(&sf, dst, "candidate_selector.hidden_projection.weight", sel_hidden_proj_off, R * H * 2);
        try copyRaw(&sf, dst, "candidate_selector.predecessor_codebook", sel_pred_cb_off, V * R * 2);
        try copyRaw(&sf, dst, "candidate_selector.successor_codebook", sel_succ_cb_off, V * R * 2);

        var nb: [160]u8 = undefined;
        for (0..NL) |li| {
            const L = layers[li];
            try copyRaw(&sf, dst, std.fmt.bufPrint(&nb, "layers.{d}.input_layernorm.weight", .{li}) catch unreachable, L.in_norm_off, H * 2);
            try copyRaw(&sf, dst, std.fmt.bufPrint(&nb, "layers.{d}.post_attention_layernorm.weight", .{li}) catch unreachable, L.post_norm_off, H * 2);
            try copyRaw(&sf, dst, std.fmt.bufPrint(&nb, "layers.{d}.attention_conv.base_kernel", .{li}) catch unreachable, L.attn_conv_base_off, 2 * KCONV * H * 2);
            try copyRaw(&sf, dst, std.fmt.bufPrint(&nb, "layers.{d}.attention_conv.kernel_projection.weight", .{li}) catch unreachable, L.attn_conv_proj_off, CPROJ * H * 2);
            try copyRaw(&sf, dst, std.fmt.bufPrint(&nb, "layers.{d}.self_attn.q_proj.weight", .{li}) catch unreachable, L.q_proj_off, Q * H * 2);
            try copyRaw(&sf, dst, std.fmt.bufPrint(&nb, "layers.{d}.self_attn.k_proj.weight", .{li}) catch unreachable, L.k_proj_off, KV * H * 2);
            try copyRaw(&sf, dst, std.fmt.bufPrint(&nb, "layers.{d}.self_attn.v_proj.weight", .{li}) catch unreachable, L.v_proj_off, KV * H * 2);
            try copyRaw(&sf, dst, std.fmt.bufPrint(&nb, "layers.{d}.self_attn.o_proj.weight", .{li}) catch unreachable, L.o_proj_off, H * Q * 2);
            try copyRaw(&sf, dst, std.fmt.bufPrint(&nb, "layers.{d}.self_attn.q_norm.weight", .{li}) catch unreachable, L.q_norm_off, HD * 2);
            try copyRaw(&sf, dst, std.fmt.bufPrint(&nb, "layers.{d}.self_attn.k_norm.weight", .{li}) catch unreachable, L.k_norm_off, HD * 2);
            try copyRaw(&sf, dst, std.fmt.bufPrint(&nb, "layers.{d}.mlp_conv.base_kernel", .{li}) catch unreachable, L.mlp_conv_base_off, 2 * KCONV * H * 2);
            try copyRaw(&sf, dst, std.fmt.bufPrint(&nb, "layers.{d}.mlp_conv.kernel_projection.weight", .{li}) catch unreachable, L.mlp_conv_proj_off, CPROJ * H * 2);
            try copyRaw(&sf, dst, std.fmt.bufPrint(&nb, "layers.{d}.mlp.gate_proj.weight", .{li}) catch unreachable, L.gate_proj_off, I * H * 2);
            try copyRaw(&sf, dst, std.fmt.bufPrint(&nb, "layers.{d}.mlp.up_proj.weight", .{li}) catch unreachable, L.up_proj_off, I * H * 2);
            try copyRaw(&sf, dst, std.fmt.bufPrint(&nb, "layers.{d}.mlp.down_proj.weight", .{li}) catch unreachable, L.down_proj_off, H * I * 2);
        }

        return .{
            .allocator = allocator,
            .config = cfg,
            .buf = buf,
            .sf_file = null,
            .is_zero_copy = false,
            .fc_w_off = fc_w_off,
            .hidden_norm_off = hidden_norm_off,
            .norm_off = norm_off,
            .sel_hidden_proj_off = sel_hidden_proj_off,
            .sel_pred_cb_off = sel_pred_cb_off,
            .sel_succ_cb_off = sel_succ_cb_off,
            .layers = layers,
        };
    }
};

// Metal shader parameter structs matching `kernels/dflash2.metal`
pub const ConcatTapsParams = extern struct {
    m: u32,
    hidden: u32,
    tap_count: u32,
    tap_stride_elems: u32,
};

pub const BlockInitParams = extern struct {
    block_size: u32,
    hidden: u32,
    anchor_tok: u32,
    mask_token_id: u32,
    norm_mode: u32,
    eps: f32,
};

pub const DynConvParams = extern struct {
    m: u32,
    hidden: u32,
    group_size: u32,
    kernel_size: u32,
    side: u32,
    add_residual: u32,
};

pub const RopeParams = extern struct {
    m: u32,
    num_heads: u32,
    head_dim: u32,
    start_pos: u32,
    cache_cap: u32,
    write_to_cache: u32,
    rope_theta: f32,
    eps: f32,
};

pub const SdpaParams = extern struct {
    block_size: u32,
    ctx_len: u32,
    num_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
    window_size: u32,
    is_sliding: u32,
    cache_cap: u32,
};

pub const UnembedTopKParams = extern struct {
    m: u32,
    vocab_size: u32,
    k: u32,
    num_tgs_per_row: u32,
    top_k: u32,
    _pad: u32 = 0,
};

pub const SelectorParams = extern struct {
    n_draft: u32,
    top_k: u32,
    rank: u32,
    use_viterbi: u32,
    softcap: f32,
    softcap_before: u32,
};

pub const QuantI8Params = extern struct {
    rows: u32,
    cols: u32,
};

pub const DynConvFinishNormParams = extern struct {
    m: u32,
    hidden: u32,
    group_size: u32,
    kernel_size: u32,
    eps: f32,
    block_size: u32 = 0,
};

pub const SdpaSplitKParams = extern struct {
    block_size: u32,
    q_active_m: u32,
    ctx_len: u32,
    num_heads: u32,
    num_kv_heads: u32,
    window_size: u32,
    is_sliding: u32,
    cache_cap: u32,
    num_splits: u32,
    _pad: u32 = 0,
};

pub const StochSelectorParams = extern struct {
    n_draft: u32,
    top_k: u32,
    rank: u32,
    softcap: f32,
    softcap_before: u32,
    top_k_filter: u32,
    inv_temp: f32,
    top_p: f32,
    min_p: f32,
    _pad0: u32 = 0,
    _pad1: u32 = 0,
    _pad2: u32 = 0,
    rand_u: [16]f32 = @splat(0.0),
};

pub const Q2ConvertParams = extern struct {
    total_rows: u32,
    cols: u32,
    groups: u32,
    _pad: u32 = 0,
};

pub const Q2TopKStage1Params = extern struct {
    m: u32,
    vocab_size: u32,
    k: u32,
    groups: u32,
    num_tgs_per_row: u32,
    stage1_k: u32,
    _pad0: u32 = 0,
    _pad1: u32 = 0,
};

pub const TopKStage2K64Params = extern struct {
    m: u32,
    total_partials: u32,
    out_k: u32,
    _pad: u32 = 0,
};

pub const I8RescoreTopKParams = extern struct {
    rows: u32,
    k_dim: u32,
    cand_k: u32,
    out_k: u32,
    vocab_size: u32,
    _pad0: u32 = 0,
    _pad1: u32 = 0,
    _pad2: u32 = 0,
};

pub const DynConvPrepHint8Params = extern struct {
    m: u32,
    hidden: u32,
    group_size: u32,
    kernel_size: u32,
    block_stride: u32,
    num_blocks: u32,
    seed: u32,
    out_mode: u32, // 0 = Dual-FP16 (m<=8), 1 = FP16
};

pub const SwiGluHint8Params = extern struct {
    m: u32,
    k: u32,
    num_blocks: u32,
    seed: u32,
    out_mode: u32, // 0 = Dual-FP16 (m<=8), 1 = FP16
    _pad0: u32 = 0,
    _pad1: u32 = 0,
    _pad2: u32 = 0,
};

pub const FwhtDualOutParams = extern struct {
    m: u32,
    k: u32,
    num_blocks: u32,
    seed: u32,
};

pub const StepMeta = extern struct {
    eff_ctx_len: u32 = 0,
    ingest_start_pos: u32 = 0,
    ingest_m: u32 = 0,
    tap_row_off: u32 = 0,
    tap_stride_elems: u32 = 0,
    n_draft: u32 = 0,
    _pad0: u32 = 0,
    _pad1: u32 = 0,
    rand_u: [16]f32 = @splat(0.0),
};

pub const BatchSlotMeta = extern struct {
    slot_id: u32 = 0,
    ctx_len: u32 = 0,
    anchor_tok: u32 = 0,
    draft_row_off: u32 = 0,
    n_draft: u32 = 0,
    top_k_filter: u32 = 0,
    top_p: f32 = 1.0,
    min_p: f32 = 0.0,
};

pub const BatchInitParams = extern struct {
    num_slots: u32,
    block_size: u32,
    hidden: u32,
    mask_token_id: u32,
    norm_mode: u32,
    eps: f32,
};

pub const DynConvBatchedParams = extern struct {
    m: u32,
    hidden: u32,
    group_size: u32,
    kernel_size: u32,
    side: u32,
    add_residual: u32,
    block_size: u32,
    _pad: u32 = 0,
};

pub const RopeBatchedParams = extern struct {
    num_slots: u32,
    block_size: u32,
    num_heads: u32,
    head_dim: u32,
    rope_theta: f32,
    eps: f32,
};

pub const SdpaBatchedParams = extern struct {
    kv_slot_stride_elems: u64,
    num_slots: u32,
    block_size: u32,
    num_heads: u32,
    num_kv_heads: u32,
    window_size: u32,
    is_sliding: u32,
    cache_cap: u32,
    num_splits: u32,
};

pub const GatherRowsParams = extern struct {
    num_rows: u32,
    hidden: u32,
    _pad0: u32 = 0,
    _pad1: u32 = 0,
    row_map: [16]u32 = @splat(0),
};

pub const BatchSelectorParams = extern struct {
    num_slots: u32,
    block_size: u32,
    top_k: u32,
    rank: u32,
    softcap: f32,
    softcap_before: u32,
    inv_temp: f32,
    is_stochastic: u32,
};

pub const BatchConcatTapsParams = extern struct {
    m: u32,
    hidden: u32,
    tap_count: u32,
    tap_stride_elems: u32,
    src_rows: [16]u32 = @splat(0),
};

pub const BatchIngestRopeParams = extern struct {
    kv_slot_stride_elems: u64,
    m: u32,
    num_heads: u32,
    head_dim: u32,
    cache_cap: u32,
    rope_theta: f32,
    eps: f32,
    dst_slot: [16]u32 = @splat(0),
    dst_pos: [16]u32 = @splat(0),
};

pub const DFlash2KernelLib = struct {
    lib: Library,
    concat_taps: Pipeline,
    concat_taps_dyn: Pipeline,
    init_block: Pipeline,
    init_block_dyn: Pipeline,
    init_block_a8g64: Pipeline,
    init_block_dyn_a8g64: Pipeline,
    grouped_dyn_conv: Pipeline,
    grouped_dyn_conv_prep_hint8: Pipeline,
    swiglu_hint8: Pipeline,
    fwht256_f32_and_f16: Pipeline,
    dyn_conv_finish_rmsnorm: Pipeline,
    head_norm_rope: Pipeline,
    head_norm_rope_dyn: Pipeline,
    sdpa: Pipeline,
    sdpa_dyn: Pipeline,
    sdpa_hd128_splitk: Pipeline,
    sdpa_hd128_splitk_dyn: Pipeline,
    sdpa_splitk_combine: Pipeline,
    sdpa_splitk_combine_dyn: Pipeline,
    unembed_topk_q8_0_stage1: Pipeline,
    unembed_topk_bf16_stage1: Pipeline,
    unembed_topk_stage2: Pipeline,
    i8_to_q2_g64: Pipeline,
    unembed_q2g64_topk_stage1: ?Pipeline = null,
    unembed_q2g64_topk_stage1_dyn: ?Pipeline = null,
    unembed_q2g64_topk_stage1_m16: ?Pipeline = null,
    unembed_topk_stage2_k64: Pipeline,
    unembed_topk_stage2_k64_dyn: Pipeline,
    i8_rescore_topk_fused_f32: Pipeline,
    i8_rescore_topk_fused_f32_dyn: Pipeline,
    candidate_select: Pipeline,
    candidate_select_i8: Pipeline,
    candidate_select_i8_dyn: Pipeline,
    candidate_select_stoch: Pipeline,
    candidate_select_stoch_i8: Pipeline,
    candidate_select_stoch_dyn: Pipeline,
    candidate_select_stoch_i8_dyn: Pipeline,
    init_block_batched: Pipeline,
    init_block_batched_a8g64: Pipeline,
    concat_taps_batched: Pipeline,
    grouped_dyn_conv_batched: Pipeline,
    head_norm_rope_batched: Pipeline,
    head_norm_rope_ingest_batched: Pipeline,
    sdpa_hd128_batched: Pipeline,
    gather_draft_rows: Pipeline,
    candidate_select_i8_batched: Pipeline,

    pub fn init(device: *Device) core.MetalError!DFlash2KernelLib {
        var lib = try device.loadLibraryFromData(dflash2_metallib_bytes);
        errdefer lib.deinit();

        var self: DFlash2KernelLib = undefined;
        self.lib = lib;
        self.unembed_q2g64_topk_stage1 = null;
        self.unembed_q2g64_topk_stage1_dyn = null;
        self.unembed_q2g64_topk_stage1_m16 = null;

        const hw_nax = device.info.supports_apple10 and device.info.supports_metal4;
        const opt_tg128_simd = metal.pipeline.PipelineOptions{
            .max_total_threads_per_threadgroup = 128,
            .tg_size_multiple_of_simd = true,
        };
        const opt_tg256_simd = metal.pipeline.PipelineOptions{
            .max_total_threads_per_threadgroup = 256,
            .tg_size_multiple_of_simd = true,
        };
        const opt_tg512_simd = metal.pipeline.PipelineOptions{
            .max_total_threads_per_threadgroup = 512,
            .tg_size_multiple_of_simd = true,
        };
        const opt_tg256 = metal.pipeline.PipelineOptions{
            .max_total_threads_per_threadgroup = 256,
        };

        const jobs = [_]Pipeline.ParallelJob{
            .{ .fn_name = "dflash2_concat_taps", .dst_req = &self.concat_taps, .options = opt_tg256 },
            .{ .fn_name = "dflash2_concat_taps_dyn", .dst_req = &self.concat_taps_dyn, .options = opt_tg256 },
            .{ .fn_name = "dflash2_init_block", .dst_req = &self.init_block, .options = opt_tg256_simd },
            .{ .fn_name = "dflash2_init_block_dyn", .dst_req = &self.init_block_dyn, .options = opt_tg256_simd },
            .{ .fn_name = "dflash2_init_block_a8g64", .dst_req = &self.init_block_a8g64, .options = opt_tg256_simd },
            .{ .fn_name = "dflash2_init_block_dyn_a8g64", .dst_req = &self.init_block_dyn_a8g64, .options = opt_tg256_simd },
            .{ .fn_name = "dflash2_grouped_dyn_conv", .dst_req = &self.grouped_dyn_conv, .options = opt_tg256 },
            .{ .fn_name = "dflash2_grouped_dyn_conv_prep_hint8", .dst_req = &self.grouped_dyn_conv_prep_hint8, .options = opt_tg128_simd },
            .{ .fn_name = "dflash2_swiglu_hint8", .dst_req = &self.swiglu_hint8, .options = opt_tg128_simd },
            .{ .fn_name = "dflash2_fwht256_f32_and_f16", .dst_req = &self.fwht256_f32_and_f16, .options = opt_tg128_simd },
            .{ .fn_name = "dflash2_dyn_conv_finish_rmsnorm", .dst_req = &self.dyn_conv_finish_rmsnorm, .options = opt_tg256_simd },
            .{ .fn_name = "dflash2_head_norm_rope", .dst_req = &self.head_norm_rope, .options = opt_tg128_simd },
            .{ .fn_name = "dflash2_head_norm_rope_dyn", .dst_req = &self.head_norm_rope_dyn, .options = opt_tg128_simd },
            .{ .fn_name = "dflash2_sdpa", .dst_req = &self.sdpa, .options = opt_tg128_simd },
            .{ .fn_name = "dflash2_sdpa_dyn", .dst_req = &self.sdpa_dyn, .options = opt_tg128_simd },
            .{ .fn_name = "dflash2_sdpa_hd128_splitk", .dst_req = &self.sdpa_hd128_splitk, .options = opt_tg128_simd },
            .{ .fn_name = "dflash2_sdpa_hd128_splitk_dyn", .dst_req = &self.sdpa_hd128_splitk_dyn, .options = opt_tg128_simd },
            .{ .fn_name = "dflash2_sdpa_splitk_combine", .dst_req = &self.sdpa_splitk_combine, .options = opt_tg128_simd },
            .{ .fn_name = "dflash2_sdpa_splitk_combine_dyn", .dst_req = &self.sdpa_splitk_combine_dyn, .options = opt_tg128_simd },
            .{ .fn_name = "dflash2_unembed_topk_q8_0_stage1", .dst_req = &self.unembed_topk_q8_0_stage1, .options = opt_tg128_simd },
            .{ .fn_name = "dflash2_unembed_topk_bf16_stage1", .dst_req = &self.unembed_topk_bf16_stage1, .options = opt_tg128_simd },
            .{ .fn_name = "dflash2_unembed_topk_stage2", .dst_req = &self.unembed_topk_stage2, .options = opt_tg256_simd },
            .{ .fn_name = "dflash2_i8_to_q2_g64", .dst_req = &self.i8_to_q2_g64, .options = opt_tg128_simd },
            .{ .fn_name = "dflash2_unembed_q2g64_topk_stage1", .dst_opt = &self.unembed_q2g64_topk_stage1, .options = opt_tg128_simd, .enabled = hw_nax },
            .{ .fn_name = "dflash2_unembed_q2g64_topk_stage1_dyn", .dst_opt = &self.unembed_q2g64_topk_stage1_dyn, .options = opt_tg128_simd, .enabled = hw_nax },
            .{ .fn_name = "dflash2_unembed_q2g64_topk_stage1_m16", .dst_opt = &self.unembed_q2g64_topk_stage1_m16, .options = opt_tg128_simd, .enabled = hw_nax },
            .{ .fn_name = "dflash2_unembed_topk_stage2_k64", .dst_req = &self.unembed_topk_stage2_k64, .options = opt_tg256_simd },
            .{ .fn_name = "dflash2_unembed_topk_stage2_k64_dyn", .dst_req = &self.unembed_topk_stage2_k64_dyn, .options = opt_tg256_simd },
            .{ .fn_name = "dflash2_i8_rescore_topk_fused_f32", .dst_req = &self.i8_rescore_topk_fused_f32, .options = opt_tg512_simd },
            .{ .fn_name = "dflash2_i8_rescore_topk_fused_f32_dyn", .dst_req = &self.i8_rescore_topk_fused_f32_dyn, .options = opt_tg512_simd },
            .{ .fn_name = "dflash2_candidate_select", .dst_req = &self.candidate_select, .options = opt_tg256_simd },
            .{ .fn_name = "dflash2_candidate_select_i8", .dst_req = &self.candidate_select_i8, .options = opt_tg256_simd },
            .{ .fn_name = "dflash2_candidate_select_i8_dyn", .dst_req = &self.candidate_select_i8_dyn, .options = opt_tg256_simd },
            .{ .fn_name = "dflash2_candidate_select_stoch", .dst_req = &self.candidate_select_stoch, .options = opt_tg256_simd },
            .{ .fn_name = "dflash2_candidate_select_stoch_i8", .dst_req = &self.candidate_select_stoch_i8, .options = opt_tg256_simd },
            .{ .fn_name = "dflash2_candidate_select_stoch_dyn", .dst_req = &self.candidate_select_stoch_dyn, .options = opt_tg256_simd },
            .{ .fn_name = "dflash2_candidate_select_stoch_i8_dyn", .dst_req = &self.candidate_select_stoch_i8_dyn, .options = opt_tg256_simd },
            .{ .fn_name = "dflash2_init_block_batched", .dst_req = &self.init_block_batched, .options = opt_tg256_simd },
            .{ .fn_name = "dflash2_init_block_batched_a8g64", .dst_req = &self.init_block_batched_a8g64, .options = opt_tg256_simd },
            .{ .fn_name = "dflash2_concat_taps_batched", .dst_req = &self.concat_taps_batched, .options = opt_tg256 },
            .{ .fn_name = "dflash2_grouped_dyn_conv_batched", .dst_req = &self.grouped_dyn_conv_batched, .options = opt_tg256 },
            .{ .fn_name = "dflash2_head_norm_rope_batched", .dst_req = &self.head_norm_rope_batched, .options = opt_tg128_simd },
            .{ .fn_name = "dflash2_head_norm_rope_ingest_batched", .dst_req = &self.head_norm_rope_ingest_batched, .options = opt_tg128_simd },
            .{ .fn_name = "dflash2_sdpa_hd128_batched", .dst_req = &self.sdpa_hd128_batched, .options = opt_tg128_simd },
            .{ .fn_name = "dflash2_gather_draft_rows", .dst_req = &self.gather_draft_rows, .options = opt_tg256 },
            .{ .fn_name = "dflash2_candidate_select_i8_batched", .dst_req = &self.candidate_select_i8_batched, .options = opt_tg256_simd },
        };
        try Pipeline.initManyParallel(device, &self.lib, &jobs);
        return self;
    }

    pub fn deinit(self: *DFlash2KernelLib) void {
        self.concat_taps.deinit();
        self.concat_taps_dyn.deinit();
        self.init_block.deinit();
        self.init_block_dyn.deinit();
        self.init_block_a8g64.deinit();
        self.init_block_dyn_a8g64.deinit();
        self.grouped_dyn_conv.deinit();
        self.grouped_dyn_conv_prep_hint8.deinit();
        self.swiglu_hint8.deinit();
        self.fwht256_f32_and_f16.deinit();
        self.dyn_conv_finish_rmsnorm.deinit();
        self.head_norm_rope.deinit();
        self.head_norm_rope_dyn.deinit();
        self.sdpa.deinit();
        self.sdpa_dyn.deinit();
        self.sdpa_hd128_splitk.deinit();
        self.sdpa_hd128_splitk_dyn.deinit();
        self.sdpa_splitk_combine.deinit();
        self.sdpa_splitk_combine_dyn.deinit();
        self.unembed_topk_q8_0_stage1.deinit();
        self.unembed_topk_bf16_stage1.deinit();
        self.unembed_topk_stage2.deinit();
        self.i8_to_q2_g64.deinit();
        if (self.unembed_q2g64_topk_stage1) |*p| p.deinit();
        if (self.unembed_q2g64_topk_stage1_dyn) |*p| p.deinit();
        if (self.unembed_q2g64_topk_stage1_m16) |*p| p.deinit();
        self.unembed_topk_stage2_k64.deinit();
        self.unembed_topk_stage2_k64_dyn.deinit();
        self.i8_rescore_topk_fused_f32.deinit();
        self.i8_rescore_topk_fused_f32_dyn.deinit();
        self.candidate_select.deinit();
        self.candidate_select_i8.deinit();
        self.candidate_select_i8_dyn.deinit();
        self.candidate_select_stoch.deinit();
        self.candidate_select_stoch_i8.deinit();
        self.candidate_select_stoch_dyn.deinit();
        self.candidate_select_stoch_i8_dyn.deinit();
        self.init_block_batched.deinit();
        self.init_block_batched_a8g64.deinit();
        self.concat_taps_batched.deinit();
        self.grouped_dyn_conv_batched.deinit();
        self.head_norm_rope_batched.deinit();
        self.head_norm_rope_ingest_batched.deinit();
        self.sdpa_hd128_batched.deinit();
        self.gather_draft_rows.deinit();
        self.candidate_select_i8_batched.deinit();
        self.lib.deinit();
    }
};

pub const DFlash2Session = struct {
    allocator: std.mem.Allocator,
    device: *Device,
    kernels: *const Inkling2KernelLib,
    df_kernels: DFlash2KernelLib,
    weights: *const Inkling2MetalWeights,
    dw: *const DFlash2Weights,
    cfg: DFlash2Config,
    max_seq: usize,
    max_sliding_kv_cap: usize,
    sliding_kv_cap: usize,
    global_kv_cap: usize,
    ctx_len: usize = 0,
    slots_cap: usize = 1,
    slot_ctx_lens: [MAX_DFLASH2_SLOTS]usize = @splat(0),
    slot_adaptive: [MAX_DFLASH2_SLOTS - 1]DSparkAdaptiveController = @splat(.{ .parallel_draft = true }),
    max_ingest: usize,

    // Per-layer context KV caches: `[slots_cap, cap, kv_heads, head_dim]` BF16
    // Sliding layers cap at `2 * sliding_window = 4096` with dynamic growth `1024 -> 2048 -> 4096`.
    k_caches: []Buffer,
    v_caches: []Buffer,
    step_meta_buf: Buffer, // .shared [128] dynamic step metadata for reusable Metal 4 CB replay!
    cached_draft_cbs: [MAX_DFLASH2_DRAFT_CBS]CachedDraftCb = @splat(.{}),
    draft_cb_tick: u64 = 0,
    batch_scratch: ?*BatchScratch = null,

    // Context ingest scratch
    concat_taps_buf: Buffer, // [max_ingest, T * H] F32
    target_hidden_buf: Buffer, // [max_ingest, H] F32
    k_ctx_tmp: Buffer, // [NL * max_ingest, KV] F32
    v_ctx_tmp: Buffer, // [NL * max_ingest, KV] F32

    // Block forward scratch (`B = block_size`, typically 8)
    blk_h: Buffer, // [B, H] F32
    blk_o: Buffer, // [B, H] F32
    blk_norm: Buffer, // [B, H] F32
    blk_conv_delta: Buffer, // [B, 2 * K_conv * G] F32
    blk_conv_in: Buffer, // [B, H] F32
    blk_sub_out: Buffer, // [B, H] F32
    blk_q: Buffer, // [B, Q] F32
    blk_k: Buffer, // [B, KV] F32
    blk_v: Buffer, // [B, KV] F32
    blk_attn: Buffer, // [B, Q] F32
    blk_gate: Buffer, // [B, I] F32
    blk_up: Buffer, // [B, I] F32
    blk_rows: Buffer, // [B, H] F32

    // Head + CandidateSelector scratch
    sel_h_proj: Buffer, // [B, R] F32
    topk_p_vals: Buffer, // [B * num_tgs * top_k] F32
    topk_p_ids: Buffer, // [B * num_tgs * top_k] u32
    cand_vals: Buffer, // [B * top_k] F32
    cand_ids: Buffer, // [B * top_k] u32
    cand_ids_64: Buffer, // [B * 64] u32 (Q2-G64 Stage-2 screening candidates for exact HINT8-PC rescore)
    draft_toks_buf: Buffer, // .shared [B] u32
    draft_dist_ids_buf: Buffer, // .shared [B * top_k] u32 (stochastic sparse draft dist)
    draft_dist_probs_buf: Buffer, // .shared [B * top_k] F32 (stochastic sparse draft dist)
    sdpa_partial_ml: Buffer, // .private [B * num_heads * MAX_DFLASH2_SDPA_SPLITS * 2] F32
    sdpa_partial_acc: Buffer, // .private [B * num_heads * MAX_DFLASH2_SDPA_SPLITS * 128] F32
    draft_dist_ids_cpu: [MAX_DFLASH2_DRAFT_TOKENS][MAX_SELECTOR_TOP_K]u32 = undefined,
    draft_dist_probs_f64: [MAX_DFLASH2_DRAFT_TOKENS][MAX_SELECTOR_TOP_K]f64 = undefined,

    // Draft-only lazy Q8_0 quantized 5-layer block weights (~389 MB vs 754 MB BF16)
    blk_q8_packed: ?Buffer = null,
    blk_q8_scales: ?Buffer = null,
    blk_q8_fc_p: u64 = 0,
    blk_q8_fc_s: u64 = 0,
    blk_q8_layers: []BlkQuantLayerOffsets = &.{},
    blk_q8_ready: bool = false,

    // Draft-only lazy Q8_0 unembed (~474 MB vs 922 MB BF16; skipped when target is HINT8-PC)
    unembed_q8_packed: ?Buffer = null,
    unembed_q8_scales: ?Buffer = null,
    unembed_q8_ready: bool = false,

    // Draft-only lazy Q2-G64 screening projection of target HINT8-PC unembed (~144.7 MB vs 463 MB, 3.2x faster!)
    // Exact HINT8-PC rescore over Top-64 candidates preserves 100% exact HINT8-PC logits for Top-16!
    unembed_q2_w: ?Buffer = null,
    unembed_q2_sb: ?Buffer = null,
    unembed_q2_ready: bool = false,

    // Tiny transient HINT8-PC activation scratch (~2.6 MB) when DFlash2 body or target unembed uses HINT8-PC:
    // slice 0 (offset 0) = block forward, slice 1 (offset `hint8_ingest_act_off`) = overlapped tap ingest!
    hint8_act_buf: ?Buffer = null,
    hint8_act_scales: ?Buffer = null,
    hint8_ingest_act_off: u64 = 0,
    hint8_ingest_scale_off: u64 = 0,

    // Runtime options (default matches incoai/Inkling-2-Mini-DFlash2)
    embed_norm_mode: u32 = 2, // 2 = apply target embed_norm to anchor + mask tokens
    use_viterbi: u32 = 0, // 0 = greedy walk, 1 = Viterbi DP

    last_draft_included_q_init: bool = false,
    adaptive: DSparkAdaptiveController = .{ .parallel_draft = true },

    const DraftCbKey = struct {
        has_ingest: bool,
        sliding_splits: u8, // 0 = legacy dflash2_sdpa (<128 ctx), 1/4/8 = splitk
        global_splits: u8,
        use_q2_screen: bool,
        is_stochastic: bool,
        top_k_filter: u8 = 0,
        inv_temp_bits: u32 = 0,
        top_p_bits: u32 = 0,
        min_p_bits: u32 = 0,
        taps_handle: usize = 0,

        fn eql(a: DraftCbKey, b: DraftCbKey) bool {
            return a.has_ingest == b.has_ingest and
                a.sliding_splits == b.sliding_splits and a.global_splits == b.global_splits and
                a.use_q2_screen == b.use_q2_screen and a.is_stochastic == b.is_stochastic and
                a.top_k_filter == b.top_k_filter and a.inv_temp_bits == b.inv_temp_bits and
                a.top_p_bits == b.top_p_bits and a.min_p_bits == b.min_p_bits and
                a.taps_handle == b.taps_handle;
        }
    };

    const CachedDraftCb = struct {
        key: ?DraftCbKey = null,
        cb: ?metal.CommandBuffer = null,
        last_use: u64 = 0,
    };

    const BatchScratch = struct {
        blk_h: Buffer,
        blk_o: Buffer,
        blk_norm: Buffer,
        blk_conv_delta: Buffer,
        blk_conv_in: Buffer,
        blk_sub_out: Buffer,
        blk_q: Buffer,
        blk_k: Buffer,
        blk_v: Buffer,
        blk_attn: Buffer,
        blk_gate: Buffer,
        blk_up: Buffer,
        blk_rows: Buffer,
        packed_draft_rows: Buffer,
        hint8_act_buf: Buffer,
        hint8_act_scales: Buffer,
        hint8_f16_off: u64,
        sel_h_proj: Buffer,
        topk_p_vals: Buffer,
        topk_p_ids: Buffer,
        cand_vals: Buffer,
        cand_ids: Buffer,
        cand_ids_64: Buffer,
        sdpa_partial_ml: Buffer,
        sdpa_partial_acc: Buffer,
        slot_meta_buf: Buffer,
        rand_u_buf: Buffer,
        draft_toks_buf: Buffer,
        draft_dist_ids_buf: Buffer,
        draft_dist_probs_buf: Buffer,
        draft_dist_ids_cpu: [MAX_DFLASH2_BATCH_DRAFT_ROWS][MAX_SELECTOR_TOP_K]u32 = undefined,
        draft_dist_probs_f64: [MAX_DFLASH2_BATCH_DRAFT_ROWS][MAX_SELECTOR_TOP_K]f64 = undefined,

        fn init(allocator: std.mem.Allocator, device: *Device, dc: DFlash2Config, v_unpad: usize) !*BatchScratch {
            const bs = try allocator.create(BatchScratch);
            errdefer allocator.destroy(bs);

            const M_max = MAX_DFLASH2_SLOTS * dc.block_size;
            const H = dc.hidden_size;
            const Q = dc.qDim();
            const KV = dc.kvDim();
            const I = dc.intermediate_size;
            const R = dc.selector_rank;
            const TK = dc.selector_top_k;
            const CPROJ = dc.convProjOutDim();
            const max_blk_k = @max(@max(I, Q), H);
            const num_tgs_q2 = (v_unpad + 31) / 32;

            bs.blk_h = try Buffer.initWithTier(device, M_max * H * 4, .private, .transient);
            errdefer bs.blk_h.deinit();
            bs.blk_o = try Buffer.initWithTier(device, M_max * H * 4, .private, .transient);
            errdefer bs.blk_o.deinit();
            bs.blk_norm = try Buffer.initWithTier(device, M_max * H * 4, .private, .transient);
            errdefer bs.blk_norm.deinit();
            bs.blk_conv_delta = try Buffer.initWithTier(device, M_max * CPROJ * 4, .private, .transient);
            errdefer bs.blk_conv_delta.deinit();
            bs.blk_conv_in = try Buffer.initWithTier(device, M_max * H * 4, .private, .transient);
            errdefer bs.blk_conv_in.deinit();
            bs.blk_sub_out = try Buffer.initWithTier(device, M_max * H * 4, .private, .transient);
            errdefer bs.blk_sub_out.deinit();
            bs.blk_q = try Buffer.initWithTier(device, M_max * Q * 4, .private, .transient);
            errdefer bs.blk_q.deinit();
            bs.blk_k = try Buffer.initWithTier(device, M_max * KV * 4, .private, .transient);
            errdefer bs.blk_k.deinit();
            bs.blk_v = try Buffer.initWithTier(device, M_max * KV * 4, .private, .transient);
            errdefer bs.blk_v.deinit();
            bs.blk_attn = try Buffer.initWithTier(device, M_max * Q * 4, .private, .transient);
            errdefer bs.blk_attn.deinit();
            bs.blk_gate = try Buffer.initWithTier(device, M_max * I * 4, .private, .transient);
            errdefer bs.blk_gate.deinit();
            bs.blk_up = try Buffer.initWithTier(device, M_max * I * 4, .private, .transient);
            errdefer bs.blk_up.deinit();
            bs.blk_rows = try Buffer.initWithTier(device, M_max * H * 4, .private, .transient);
            errdefer bs.blk_rows.deinit();
            bs.packed_draft_rows = try Buffer.initWithTier(device, MAX_DFLASH2_BATCH_DRAFT_ROWS * H * 4, .private, .transient);
            errdefer bs.packed_draft_rows.deinit();

            const main_act_bytes = alignUp(@max(hint8_mod.activationBytesPerColumn(M_max, true) * max_blk_k, MAX_DFLASH2_BATCH_DRAFT_ROWS * H * 4), 256);
            const f16_act_bytes = alignUp(MAX_DFLASH2_BATCH_DRAFT_ROWS * H * 2, 256);
            bs.hint8_f16_off = @intCast(main_act_bytes);
            bs.hint8_act_buf = try Buffer.initWithTier(device, main_act_bytes + f16_act_bytes, .private, .transient);
            errdefer bs.hint8_act_buf.deinit();
            bs.hint8_act_scales = try Buffer.initWithTier(device, @max(alignUp(M_max * 4, 256), 256), .private, .transient);
            errdefer bs.hint8_act_scales.deinit();

            bs.sel_h_proj = try Buffer.initWithTier(device, MAX_DFLASH2_BATCH_DRAFT_ROWS * R * 4, .private, .transient);
            errdefer bs.sel_h_proj.deinit();
            const partial_elems = MAX_DFLASH2_BATCH_DRAFT_ROWS * num_tgs_q2 * 4;
            bs.topk_p_vals = try Buffer.initWithTier(device, @max(partial_elems * 4, 64), .private, .transient);
            errdefer bs.topk_p_vals.deinit();
            bs.topk_p_ids = try Buffer.initWithTier(device, @max(partial_elems * 4, 64), .private, .transient);
            errdefer bs.topk_p_ids.deinit();
            bs.cand_vals = try Buffer.initWithTier(device, @max(MAX_DFLASH2_BATCH_DRAFT_ROWS * TK * 4, 64), .private, .transient);
            errdefer bs.cand_vals.deinit();
            bs.cand_ids = try Buffer.initWithTier(device, @max(MAX_DFLASH2_BATCH_DRAFT_ROWS * TK * 4, 64), .private, .transient);
            errdefer bs.cand_ids.deinit();
            bs.cand_ids_64 = try Buffer.initWithTier(device, @max(MAX_DFLASH2_BATCH_DRAFT_ROWS * 64 * 4, 64), .private, .transient);
            errdefer bs.cand_ids_64.deinit();
            bs.sdpa_partial_ml = try Buffer.initWithTier(device, @max(M_max * dc.num_attention_heads * 4 * 2 * 4, 64), .private, .transient);
            errdefer bs.sdpa_partial_ml.deinit();
            bs.sdpa_partial_acc = try Buffer.initWithTier(device, @max(M_max * dc.num_attention_heads * 4 * 128 * 4, 64), .private, .transient);
            errdefer bs.sdpa_partial_acc.deinit();
            bs.slot_meta_buf = try Buffer.initWithTier(device, MAX_DFLASH2_SLOTS * @sizeOf(BatchSlotMeta), .shared, .transient);
            errdefer bs.slot_meta_buf.deinit();
            bs.rand_u_buf = try Buffer.initWithTier(device, 64, .shared, .transient);
            errdefer bs.rand_u_buf.deinit();
            bs.draft_toks_buf = try Buffer.initWithTier(device, @max(M_max * 4, 64), .shared, .transient);
            errdefer bs.draft_toks_buf.deinit();
            bs.draft_dist_ids_buf = try Buffer.initWithTier(device, @max(MAX_DFLASH2_BATCH_DRAFT_ROWS * TK * 4, 64), .shared, .transient);
            errdefer bs.draft_dist_ids_buf.deinit();
            bs.draft_dist_probs_buf = try Buffer.initWithTier(device, @max(MAX_DFLASH2_BATCH_DRAFT_ROWS * TK * 4, 64), .shared, .transient);
            errdefer bs.draft_dist_probs_buf.deinit();
            return bs;
        }

        fn deinit(self: *BatchScratch, allocator: std.mem.Allocator) void {
            self.draft_dist_probs_buf.deinit();
            self.draft_dist_ids_buf.deinit();
            self.draft_toks_buf.deinit();
            self.rand_u_buf.deinit();
            self.slot_meta_buf.deinit();
            self.sdpa_partial_acc.deinit();
            self.sdpa_partial_ml.deinit();
            self.cand_ids_64.deinit();
            self.cand_ids.deinit();
            self.cand_vals.deinit();
            self.topk_p_ids.deinit();
            self.topk_p_vals.deinit();
            self.sel_h_proj.deinit();
            self.hint8_act_scales.deinit();
            self.hint8_act_buf.deinit();
            self.packed_draft_rows.deinit();
            self.blk_rows.deinit();
            self.blk_up.deinit();
            self.blk_gate.deinit();
            self.blk_attn.deinit();
            self.blk_v.deinit();
            self.blk_k.deinit();
            self.blk_q.deinit();
            self.blk_sub_out.deinit();
            self.blk_conv_in.deinit();
            self.blk_conv_delta.deinit();
            self.blk_norm.deinit();
            self.blk_o.deinit();
            self.blk_h.deinit();
            allocator.destroy(self);
        }
    };

    const BlkQuantLayerOffsets = struct {
        q_p: u64,
        q_s: u64,
        k_p: u64,
        k_s: u64,
        v_p: u64,
        v_s: u64,
        o_p: u64,
        o_s: u64,
        gate_p: u64,
        gate_s: u64,
        up_p: u64,
        up_s: u64,
        down_p: u64,
        down_s: u64,
    };

    inline fn alignUp64(v: u64) u64 {
        return (v + 63) & ~@as(u64, 63);
    }

    pub inline fn layerCacheCap(self: *const DFlash2Session, li: usize) usize {
        return if (self.cfg.is_sliding[li]) self.sliding_kv_cap else self.global_kv_cap;
    }

    fn nextPow2Cap(v: usize) usize {
        if (v <= 1) return 1;
        return std.math.ceilPowerOfTwo(usize, v) catch v;
    }

    pub fn init(
        allocator: std.mem.Allocator,
        device: *Device,
        kernels: *const Inkling2KernelLib,
        weights: *const Inkling2MetalWeights,
        max_seq: usize,
        max_ingest: usize,
    ) !DFlash2Session {
        const dw = &(weights.dflash2 orelse return error.MissingWeight);
        const dc = dw.config;
        const NL = dc.num_hidden_layers;
        const H = dc.hidden_size;
        const Q = dc.qDim();
        const KV = dc.kvDim();
        const I = dc.intermediate_size;
        const B = dc.block_size;
        const R = dc.selector_rank;
        const T = dc.tap_count;
        const TK = dc.selector_top_k;
        const CPROJ = dc.convProjOutDim();
        const V_unpad = weights.config.unpadded_vocab_size;
        const num_tgs: usize = (V_unpad + 63) / 64;

        var df_kernels = try DFlash2KernelLib.init(device);
        errdefer df_kernels.deinit();

        const df_sliding_mult: usize = if (device.info.recommended_max_working_set_size >= 48 * 1024 * 1024 * 1024)
            8
        else if (device.info.recommended_max_working_set_size >= 24 * 1024 * 1024 * 1024)
            4
        else
            2;
        const max_sliding_kv_cap = @min(max_seq, dc.sliding_window * df_sliding_mult);
        const init_kv_cap = @min(max_seq, @as(usize, 1024));
        const sliding_kv_cap = @min(init_kv_cap, max_sliding_kv_cap);
        const global_kv_cap = init_kv_cap;

        const k_caches = try allocator.alloc(Buffer, NL);
        errdefer allocator.free(k_caches);
        const v_caches = try allocator.alloc(Buffer, NL);
        errdefer allocator.free(v_caches);

        var built: usize = 0;
        errdefer {
            for (0..built) |i| {
                k_caches[i].deinit();
                v_caches[i].deinit();
            }
        }
        for (0..NL) |i| {
            const cap = if (dc.is_sliding[i]) sliding_kv_cap else global_kv_cap;
            k_caches[i] = try Buffer.initWithTier(device, cap * KV * 2, .private, .long_lived);
            errdefer k_caches[i].deinit();
            v_caches[i] = try Buffer.initWithTier(device, cap * KV * 2, .private, .long_lived);
            built += 1;
        }

        const cap_in: usize = @min(@max(max_ingest, B), @as(usize, 256));

        var concat_taps_buf = try Buffer.initWithTier(device, cap_in * T * H * 4, .private, .transient);
        errdefer concat_taps_buf.deinit();
        var target_hidden_buf = try Buffer.initWithTier(device, cap_in * H * 4, .private, .transient);
        errdefer target_hidden_buf.deinit();
        var k_ctx_tmp = try Buffer.initWithTier(device, NL * cap_in * KV * 4, .private, .transient);
        errdefer k_ctx_tmp.deinit();
        var v_ctx_tmp = try Buffer.initWithTier(device, NL * cap_in * KV * 4, .private, .transient);
        errdefer v_ctx_tmp.deinit();

        var blk_h = try Buffer.initWithTier(device, B * H * 4, .private, .transient);
        errdefer blk_h.deinit();
        var blk_o = try Buffer.initWithTier(device, B * H * 4, .private, .transient);
        errdefer blk_o.deinit();
        var blk_norm = try Buffer.initWithTier(device, B * H * 4, .private, .transient);
        errdefer blk_norm.deinit();
        var blk_conv_delta = try Buffer.initWithTier(device, B * CPROJ * 4, .private, .transient);
        errdefer blk_conv_delta.deinit();
        var blk_conv_in = try Buffer.initWithTier(device, B * H * 4, .private, .transient);
        errdefer blk_conv_in.deinit();
        var blk_sub_out = try Buffer.initWithTier(device, B * H * 4, .private, .transient);
        errdefer blk_sub_out.deinit();
        var blk_q = try Buffer.initWithTier(device, B * Q * 4, .private, .transient);
        errdefer blk_q.deinit();
        var blk_k = try Buffer.initWithTier(device, B * KV * 4, .private, .transient);
        errdefer blk_k.deinit();
        var blk_v = try Buffer.initWithTier(device, B * KV * 4, .private, .transient);
        errdefer blk_v.deinit();
        var blk_attn = try Buffer.initWithTier(device, B * Q * 4, .private, .transient);
        errdefer blk_attn.deinit();
        var blk_gate = try Buffer.initWithTier(device, B * I * 4, .private, .transient);
        errdefer blk_gate.deinit();
        var blk_up = try Buffer.initWithTier(device, B * I * 4, .private, .transient);
        errdefer blk_up.deinit();
        var blk_rows = try Buffer.initWithTier(device, B * H * 4, .private, .transient);
        errdefer blk_rows.deinit();

        const num_tgs_q2 = (V_unpad + 31) / 32;
        const partial_elems = @max(B * num_tgs * TK, B * num_tgs_q2 * 4);
        var sel_h_proj = try Buffer.initWithTier(device, B * R * 4, .private, .transient);
        errdefer sel_h_proj.deinit();
        var topk_p_vals = try Buffer.initWithTier(device, @max(partial_elems * 4, 64), .private, .transient);
        errdefer topk_p_vals.deinit();
        var topk_p_ids = try Buffer.initWithTier(device, @max(partial_elems * 4, 64), .private, .transient);
        errdefer topk_p_ids.deinit();
        var cand_vals = try Buffer.initWithTier(device, @max(B * TK * 4, 64), .private, .transient);
        errdefer cand_vals.deinit();
        var cand_ids = try Buffer.initWithTier(device, @max(B * TK * 4, 64), .private, .transient);
        errdefer cand_ids.deinit();
        var cand_ids_64 = try Buffer.initWithTier(device, @max(B * 64 * 4, 64), .private, .transient);
        errdefer cand_ids_64.deinit();
        var draft_toks_buf = try Buffer.initWithTier(device, @max(B * 4, 64), .shared, .transient);
        errdefer draft_toks_buf.deinit();
        var draft_dist_ids_buf = try Buffer.initWithTier(device, @max(B * TK * 4, 64), .shared, .transient);
        errdefer draft_dist_ids_buf.deinit();
        var draft_dist_probs_buf = try Buffer.initWithTier(device, @max(B * TK * 4, 64), .shared, .transient);
        errdefer draft_dist_probs_buf.deinit();
        var sdpa_partial_ml = try Buffer.initWithTier(device, @max(B * dc.num_attention_heads * MAX_DFLASH2_SDPA_SPLITS * 2 * 4, 64), .private, .transient);
        errdefer sdpa_partial_ml.deinit();
        var sdpa_partial_acc = try Buffer.initWithTier(device, @max(B * dc.num_attention_heads * MAX_DFLASH2_SDPA_SPLITS * 128 * 4, 64), .private, .transient);
        errdefer sdpa_partial_acc.deinit();
        var step_meta_buf = try Buffer.initWithTier(device, @sizeOf(StepMeta), .shared, .transient);
        errdefer step_meta_buf.deinit();

        const use_hint8_blk = (dw.hint8 != null and kernels.hint8 != null);
        const use_hint8_unembed = (weights.hint8 != null and kernels.hint8 != null and
            weights.hint8.?.isPerChannel() and kernels.hint8.?.lm_head_topk_hint8_pc_dualfp16 != null);

        // Lazy Q8_0 quantization for 5-layer DFlash2 block weights (only when BF16 mode, skipped for HINT8-PC!)
        const dims_ok = (!use_hint8_blk) and (B <= 8) and (H % 32 == 0) and (Q % 32 == 0) and (KV % 32 == 0) and (I % 32 == 0) and
            (kernels.quantize_bf16_to_q8_0 != null and kernels.q8_0_gemm_8x32_f32 != null);

        var blk_q8_packed: ?Buffer = null;
        var blk_q8_scales: ?Buffer = null;
        var blk_q8_fc_p: u64 = 0;
        var blk_q8_fc_s: u64 = 0;
        var blk_q8_layers: []BlkQuantLayerOffsets = &.{};
        errdefer {
            if (blk_q8_packed) |*b| b.deinit();
            if (blk_q8_scales) |*b| b.deinit();
            if (blk_q8_layers.len > 0) allocator.free(blk_q8_layers);
        }
        if (dims_ok) {
            blk_q8_layers = try allocator.alloc(BlkQuantLayerOffsets, NL);
            var p_off: u64 = 0;
            var s_off: u64 = 0;
            const allocPair = struct {
                fn next(p_cur: *u64, s_cur: *u64, rows: usize, cols: usize) struct { p: u64, s: u64 } {
                    const po = alignUp64(p_cur.*);
                    const so = alignUp64(s_cur.*);
                    p_cur.* = po + @as(u64, rows) * @as(u64, cols);
                    s_cur.* = so + @as(u64, rows) * (@as(u64, cols) / 32) * 2;
                    return .{ .p = po, .s = so };
                }
            }.next;

            const fc_pair = allocPair(&p_off, &s_off, H, T * H);
            blk_q8_fc_p = fc_pair.p;
            blk_q8_fc_s = fc_pair.s;

            for (0..NL) |li| {
                const q_pair = allocPair(&p_off, &s_off, Q, H);
                const k_pair = allocPair(&p_off, &s_off, KV, H);
                const v_pair = allocPair(&p_off, &s_off, KV, H);
                const o_pair = allocPair(&p_off, &s_off, H, Q);
                const g_pair = allocPair(&p_off, &s_off, I, H);
                const u_pair = allocPair(&p_off, &s_off, I, H);
                const d_pair = allocPair(&p_off, &s_off, H, I);
                blk_q8_layers[li] = .{
                    .q_p = q_pair.p,
                    .q_s = q_pair.s,
                    .k_p = k_pair.p,
                    .k_s = k_pair.s,
                    .v_p = v_pair.p,
                    .v_s = v_pair.s,
                    .o_p = o_pair.p,
                    .o_s = o_pair.s,
                    .gate_p = g_pair.p,
                    .gate_s = g_pair.s,
                    .up_p = u_pair.p,
                    .up_s = u_pair.s,
                    .down_p = d_pair.p,
                    .down_s = d_pair.s,
                };
            }
            blk_q8_packed = try Buffer.initWithTier(device, @max(p_off, 64), .private, .long_lived);
            blk_q8_scales = try Buffer.initWithTier(device, @max(s_off, 64), .private, .long_lived);
        }

        // Lazy Q8_0 unembed (~474 MB) — skipped completely when target uses HINT8-PC (shares target's HINT8-PC unembed with 0 extra VRAM!)
        var unembed_q8_packed: ?Buffer = null;
        var unembed_q8_scales: ?Buffer = null;
        errdefer {
            if (unembed_q8_packed) |*b| b.deinit();
            if (unembed_q8_scales) |*b| b.deinit();
        }
        if (!use_hint8_unembed and weights.has_bf16_unembed and (H % 64 == 0) and kernels.quantize_bf16_to_q8_0 != null) {
            unembed_q8_packed = try Buffer.initWithTier(device, V_unpad * H, .private, .long_lived);
            unembed_q8_scales = try Buffer.initWithTier(device, V_unpad * (H / 32) * 2, .private, .long_lived);
        }

        // Lazy Q2-G64 screening projection of target HINT8-PC unembed (~144.7 MB vs 463 MB, 3.2x faster!)
        var unembed_q2_w: ?Buffer = null;
        var unembed_q2_sb: ?Buffer = null;
        errdefer {
            if (unembed_q2_w) |*b| b.deinit();
            if (unembed_q2_sb) |*b| b.deinit();
        }
        if (use_hint8_unembed and df_kernels.unembed_q2g64_topk_stage1 != null and (H % 64 == 0) and B <= 8) {
            unembed_q2_w = try Buffer.initWithTier(device, V_unpad * (H / 4), .private, .long_lived);
            unembed_q2_sb = try Buffer.initWithTier(device, V_unpad * (H / 64) * 4, .private, .long_lived);
        }

        var hint8_act_buf: ?Buffer = null;
        var hint8_act_scales: ?Buffer = null;
        var hint8_ingest_act_off: u64 = 0;
        var hint8_ingest_scale_off: u64 = 0;
        errdefer {
            if (hint8_act_buf) |*b| b.deinit();
            if (hint8_act_scales) |*b| b.deinit();
        }
        if (use_hint8_blk or use_hint8_unembed) {
            const max_blk_k = @max(@max(I, Q), H);
            const supports_nax = kernels.hint8.?.supports_nax;
            const blk_act_bytes = alignUp(hint8_mod.activationBytesPerColumn(B, supports_nax) * max_blk_k, 256);
            const ing_k_dim = @max(T * H, H);
            const ing_act_bytes = alignUp(hint8_mod.activationBytesPerColumn(cap_in, supports_nax) * ing_k_dim, 256);
            hint8_ingest_act_off = @intCast(blk_act_bytes);
            hint8_ingest_scale_off = 256;
            hint8_act_buf = try Buffer.initWithTier(device, blk_act_bytes + ing_act_bytes, .private, .transient);
            hint8_act_scales = try Buffer.initWithTier(device, 256 + @max(alignUp(cap_in * 4, 256), 256), .private, .transient);
        }

        // Seed adaptive controller with DFlash2 parallel priors (high acceptance ~0.72, flat ~1.55-2.85 ms block)
        const target_is_h8 = (weights.hint8 != null);
        var adaptive = DSparkAdaptiveController{ .parallel_draft = true, .target_is_hint8 = target_is_h8 };
        adaptive.ema_acc = 2.16;
        adaptive.ema_trials = 3.0;
        adaptive.ema_p = 0.72;
        adaptive.ema_block_ns = if (unembed_q2_w != null)
            1_550_000.0
        else if (use_hint8_blk or use_hint8_unembed)
            2_250_000.0
        else
            2_850_000.0;
        adaptive.ema_markov_ns = 60_000.0;

        return .{
            .allocator = allocator,
            .device = device,
            .kernels = kernels,
            .df_kernels = df_kernels,
            .weights = weights,
            .dw = dw,
            .cfg = dc,
            .max_seq = max_seq,
            .max_sliding_kv_cap = max_sliding_kv_cap,
            .sliding_kv_cap = sliding_kv_cap,
            .global_kv_cap = global_kv_cap,
            .max_ingest = cap_in,
            .k_caches = k_caches,
            .v_caches = v_caches,
            .step_meta_buf = step_meta_buf,
            .concat_taps_buf = concat_taps_buf,
            .target_hidden_buf = target_hidden_buf,
            .k_ctx_tmp = k_ctx_tmp,
            .v_ctx_tmp = v_ctx_tmp,
            .blk_h = blk_h,
            .blk_o = blk_o,
            .blk_norm = blk_norm,
            .blk_conv_delta = blk_conv_delta,
            .blk_conv_in = blk_conv_in,
            .blk_sub_out = blk_sub_out,
            .blk_q = blk_q,
            .blk_k = blk_k,
            .blk_v = blk_v,
            .blk_attn = blk_attn,
            .blk_gate = blk_gate,
            .blk_up = blk_up,
            .blk_rows = blk_rows,
            .sel_h_proj = sel_h_proj,
            .topk_p_vals = topk_p_vals,
            .topk_p_ids = topk_p_ids,
            .cand_vals = cand_vals,
            .cand_ids = cand_ids,
            .cand_ids_64 = cand_ids_64,
            .draft_toks_buf = draft_toks_buf,
            .draft_dist_ids_buf = draft_dist_ids_buf,
            .draft_dist_probs_buf = draft_dist_probs_buf,
            .sdpa_partial_ml = sdpa_partial_ml,
            .sdpa_partial_acc = sdpa_partial_acc,
            .blk_q8_packed = blk_q8_packed,
            .blk_q8_scales = blk_q8_scales,
            .blk_q8_fc_p = blk_q8_fc_p,
            .blk_q8_fc_s = blk_q8_fc_s,
            .blk_q8_layers = blk_q8_layers,
            .unembed_q8_packed = unembed_q8_packed,
            .unembed_q8_scales = unembed_q8_scales,
            .unembed_q2_w = unembed_q2_w,
            .unembed_q2_sb = unembed_q2_sb,
            .hint8_act_buf = hint8_act_buf,
            .hint8_act_scales = hint8_act_scales,
            .hint8_ingest_act_off = hint8_ingest_act_off,
            .hint8_ingest_scale_off = hint8_ingest_scale_off,
            .adaptive = adaptive,
        };
    }

    pub fn invalidateDraftCbs(self: *DFlash2Session) void {
        for (&self.cached_draft_cbs) |*e| {
            if (e.cb) |*cb| cb.deinit();
            e.* = .{};
        }
    }

    pub fn deinit(self: *DFlash2Session) void {
        self.invalidateDraftCbs();
        if (self.batch_scratch) |bs| {
            bs.deinit(self.allocator);
            self.batch_scratch = null;
        }
        self.step_meta_buf.deinit();
        if (self.hint8_act_scales) |*b| b.deinit();
        if (self.hint8_act_buf) |*b| b.deinit();
        if (self.unembed_q2_w) |*b| b.deinit();
        if (self.unembed_q2_sb) |*b| b.deinit();
        if (self.unembed_q8_packed) |*b| b.deinit();
        if (self.unembed_q8_scales) |*b| b.deinit();
        if (self.blk_q8_packed) |*b| b.deinit();
        if (self.blk_q8_scales) |*b| b.deinit();
        if (self.blk_q8_layers.len > 0) self.allocator.free(self.blk_q8_layers);
        for (self.k_caches) |*b| b.deinit();
        for (self.v_caches) |*b| b.deinit();
        self.allocator.free(self.k_caches);
        self.allocator.free(self.v_caches);
        self.concat_taps_buf.deinit();
        self.target_hidden_buf.deinit();
        self.k_ctx_tmp.deinit();
        self.v_ctx_tmp.deinit();
        self.blk_h.deinit();
        self.blk_o.deinit();
        self.blk_norm.deinit();
        self.blk_conv_delta.deinit();
        self.blk_conv_in.deinit();
        self.blk_sub_out.deinit();
        self.blk_q.deinit();
        self.blk_k.deinit();
        self.blk_v.deinit();
        self.blk_attn.deinit();
        self.blk_gate.deinit();
        self.blk_up.deinit();
        self.blk_rows.deinit();
        self.sel_h_proj.deinit();
        self.topk_p_vals.deinit();
        self.topk_p_ids.deinit();
        self.cand_vals.deinit();
        self.cand_ids.deinit();
        self.cand_ids_64.deinit();
        self.draft_toks_buf.deinit();
        self.draft_dist_ids_buf.deinit();
        self.draft_dist_probs_buf.deinit();
        self.sdpa_partial_ml.deinit();
        self.sdpa_partial_acc.deinit();
        self.df_kernels.deinit();
    }

    pub fn supportsBatchedSlots(self: *const DFlash2Session) bool {
        const dc = self.cfg;
        const H = dc.hidden_size;
        const I = dc.intermediate_size;
        return self.dw.hint8 != null and
            self.kernels.hint8 != null and
            self.kernels.hint8.?.supports_nax and
            self.weights.hint8 != null and
            self.weights.hint8.?.isPerChannel() and
            self.unembed_q2_w != null and
            self.unembed_q2_sb != null and
            self.df_kernels.unembed_q2g64_topk_stage1 != null and
            self.df_kernels.unembed_q2g64_topk_stage1_m16 != null and
            self.dw.sel_pred_i8 != null and
            self.dw.sel_pred_scales != null and
            self.dw.sel_succ_i8 != null and
            self.dw.sel_succ_scales != null and
            dc.head_dim == 128 and
            dc.block_size <= 8 and
            (H % 256 == 0) and
            (I % 256 == 0);
    }

    /// Lazily upgrades DFlash2 KV caches to support `slot` in pairs
    /// and allocates shared-weight batched draft scratch (0 extra bytes for `B = 1`).
    pub fn ensureSlot(self: *DFlash2Session, slot: usize) !void {
        if (slot >= MAX_DFLASH2_SLOTS) return error.InvalidConfig;
        if (slot < self.slots_cap and (slot == 0 or self.batch_scratch != null)) return;

        const target_slots: usize = if (slot < 2)
            2
        else if (slot < 4)
            4
        else if (slot < 6)
            6
        else
            MAX_DFLASH2_SLOTS;

        if (target_slots > self.slots_cap) {
            const dc = self.cfg;
            const NL = dc.num_hidden_layers;
            const KV = dc.kvDim();

            var new_k: [MAX_DFLASH2_LAYERS]?Buffer = @splat(null);
            var new_v: [MAX_DFLASH2_LAYERS]?Buffer = @splat(null);
            errdefer {
                for (0..NL) |li| {
                    if (new_k[li]) |*b| b.deinit();
                    if (new_v[li]) |*b| b.deinit();
                }
            }

            for (0..NL) |li| {
                const cap = self.layerCacheCap(li);
                const new_bytes = target_slots * cap * KV * 2;
                new_k[li] = try Buffer.initWithTier(self.device, new_bytes, .private, .long_lived);
                new_v[li] = try Buffer.initWithTier(self.device, new_bytes, .private, .long_lived);
            }
            metal.c_abi.refract_metal_device_flush_residency(self.device.handle);

            var any_live = (self.ctx_len > 0);
            for (1..self.slots_cap) |s| {
                if (self.slot_ctx_lens[s] > 0) any_live = true;
            }
            if (any_live) {
                var cmd = try self.device.beginCommandBuffer();
                defer cmd.deinit();
                var enc = try cmd.beginComputeEncoderConcurrent();
                for (0..NL) |li| {
                    const cap = self.layerCacheCap(li);
                    const copy_bytes: u64 = self.slots_cap * cap * KV * 2;
                    enc.copyBuffer(&self.k_caches[li], 0, &new_k[li].?, 0, copy_bytes);
                    enc.copyBuffer(&self.v_caches[li], 0, &new_v[li].?, 0, copy_bytes);
                }
                enc.blitBarrier();
                enc.end();
                _ = try cmd.commitAndWait(null, "dflash2_slot_grow");
            }

            self.invalidateDraftCbs();
            for (0..NL) |li| {
                self.k_caches[li].deinit();
                self.v_caches[li].deinit();
                self.k_caches[li] = new_k[li].?;
                self.v_caches[li] = new_v[li].?;
            }
            self.slots_cap = target_slots;
        }

        if (self.slots_cap > 1 and self.batch_scratch == null) {
            self.batch_scratch = try BatchScratch.init(
                self.allocator,
                self.device,
                self.cfg,
                self.weights.config.unpadded_vocab_size,
            );
            const target_is_h8 = (self.weights.hint8 != null);
            for (&self.slot_adaptive) |*a| {
                a.* = .{ .parallel_draft = true, .target_is_hint8 = target_is_h8 };
                a.ema_acc = 2.16;
                a.ema_trials = 3.0;
                a.ema_p = 0.72;
                a.ema_block_ns = self.adaptive.ema_block_ns;
                a.ema_markov_ns = self.adaptive.ema_markov_ns;
            }
        }
        metal.c_abi.refract_metal_device_flush_residency(self.device.handle);
    }

    pub fn resetSlot(self: *DFlash2Session, slot: usize) void {
        if (slot == 0) {
            self.reset();
            return;
        }
        if (slot >= MAX_DFLASH2_SLOTS) return;
        self.slot_ctx_lens[slot] = 0;
        const a = &self.slot_adaptive[slot - 1];
        a.resetForNewContextKeepDraftTimings();
        a.ema_acc = 2.16;
        a.ema_trials = 3.0;
        a.ema_p = 0.72;
    }

    pub fn slotCtxLen(self: *const DFlash2Session, slot: usize) usize {
        if (slot == 0) return self.ctx_len;
        if (slot < MAX_DFLASH2_SLOTS) return self.slot_ctx_lens[slot];
        return 0;
    }

    pub fn setSlotCtxLen(self: *DFlash2Session, slot: usize, pos: usize) void {
        if (slot == 0) {
            self.ctx_len = pos;
            self.slot_ctx_lens[0] = pos;
        } else if (slot < MAX_DFLASH2_SLOTS) {
            self.slot_ctx_lens[slot] = pos;
        }
    }

    /// Returns `true` when `src_slot`'s KV caches cleanly contain all positions needed to clone
    /// `[0..prefix_len)` into a peer slot without sliding-window wrap collision.
    pub fn canCloneSlotPrefix(self: *const DFlash2Session, src_slot: usize, prefix_len: usize, src_logical_ctx: usize, src_max_written: usize) bool {
        if (src_slot >= self.slots_cap) return false;
        if (prefix_len == 0 or prefix_len > src_logical_ctx) return false;
        var has_sliding = false;
        for (0..self.cfg.num_hidden_layers) |li| {
            if (self.cfg.is_sliding[li]) {
                has_sliding = true;
                break;
            }
        }
        if (has_sliding and self.sliding_kv_cap < self.max_seq) {
            const slack = self.sliding_kv_cap -| self.cfg.sliding_window;
            const eff_max = @max(@max(self.slotCtxLen(src_slot), src_logical_ctx), src_max_written);
            if (eff_max > self.sliding_kv_cap and eff_max > prefix_len and (eff_max - prefix_len) > slack) {
                return false;
            }
        }
        return true;
    }

    pub fn canCloneSlot0Prefix(self: *const DFlash2Session, prefix_len: usize, slot0_logical_ctx: usize, slot0_max_written: usize) bool {
        return self.canCloneSlotPrefix(0, prefix_len, slot0_logical_ctx, slot0_max_written);
    }

    /// Clones `src_slot`'s DFlash2 K/V caches into `dst_slot` on GPU so concurrent or forked
    /// requests reuse DFlash2 without re-ingesting the shared prefix.
    pub fn encodeCloneSlotPrefix(self: *DFlash2Session, enc: *ComputeEncoder, src_slot: usize, dst_slot: usize, prefix_len: usize) void {
        std.debug.assert(src_slot < self.slots_cap and dst_slot < self.slots_cap and src_slot != dst_slot);
        const dc = self.cfg;
        const KV = dc.kvDim();
        for (0..dc.num_hidden_layers) |li| {
            const cap = self.layerCacheCap(li);
            const slot_bytes: u64 = @as(u64, cap) * @as(u64, KV) * 2;
            enc.copyBuffer(&self.k_caches[li], @as(u64, src_slot) * slot_bytes, &self.k_caches[li], @as(u64, dst_slot) * slot_bytes, slot_bytes);
            enc.copyBuffer(&self.v_caches[li], @as(u64, src_slot) * slot_bytes, &self.v_caches[li], @as(u64, dst_slot) * slot_bytes, slot_bytes);
        }
        self.setSlotCtxLen(dst_slot, prefix_len);
    }

    pub fn encodeCloneSlot0Prefix(self: *DFlash2Session, enc: *ComputeEncoder, slot: usize, prefix_len: usize) void {
        self.encodeCloneSlotPrefix(enc, 0, slot, prefix_len);
    }

    fn slotAdaptiveConst(self: *const DFlash2Session, slot: usize) *const DSparkAdaptiveController {
        if (slot == 0 or slot >= MAX_DFLASH2_SLOTS) return &self.adaptive;
        return &self.slot_adaptive[slot - 1];
    }

    fn slotAdaptiveMut(self: *DFlash2Session, slot: usize) *DSparkAdaptiveController {
        if (slot == 0 or slot >= MAX_DFLASH2_SLOTS) return &self.adaptive;
        return &self.slot_adaptive[slot - 1];
    }

    pub fn recommendedDraftLenForSlot(self: *const DFlash2Session, slot: usize, max_k: usize) usize {
        const cap = @min(max_k, self.cfg.block_size - 1);
        return self.slotAdaptiveConst(slot).recommendedDraftLen(cap);
    }

    pub fn recommendedBatchDraftLenForSlot(self: *const DFlash2Session, slot: usize, max_k: usize, batch_size: usize) usize {
        const cap = @min(max_k, self.cfg.block_size - 1);
        return self.slotAdaptiveConst(slot).recommendedBatchDraftLen(cap, batch_size);
    }

    pub fn expectedAcceptedForSlot(self: *const DFlash2Session, slot: usize, k: usize) f64 {
        return self.slotAdaptiveConst(slot).expectedAccepted(k);
    }

    pub fn setSamplingModeForSlot(self: *DFlash2Session, slot: usize, is_stochastic: bool) void {
        self.slotAdaptiveMut(slot).setSamplingMode(is_stochastic);
    }

    pub fn recordBatchOutcomeForSlot(self: *DFlash2Session, slot: usize, proposed: usize, accepted: usize) void {
        if (slot == 0) self.last_draft_included_q_init = false;
        self.slotAdaptiveMut(slot).recordBatchAcceptanceOnly(proposed, accepted);
    }

    pub fn recordOutcomeForSlot(self: *DFlash2Session, slot: usize, proposed: usize, accepted: usize, draft_ns: u64, verify_ns: u64) void {
        const clean_draft_ns: u64 = if (slot == 0 and self.last_draft_included_q_init) 0 else draft_ns;
        if (slot == 0) self.last_draft_included_q_init = false;
        const a = self.slotAdaptiveMut(slot);
        a.current_ctx_len = self.slotCtxLen(slot);
        a.recordOutcome(proposed, accepted, clean_draft_ns, verify_ns);
    }

    pub fn recordPlainStepNsForSlot(self: *DFlash2Session, slot: usize, plain_ns: u64) void {
        const a = self.slotAdaptiveMut(slot);
        a.current_ctx_len = self.slotCtxLen(slot);
        a.recordPlainDecodeNs(plain_ns);
    }

    /// Dynamically grows DFlash2 KV caches on demand (`sliding`: `1024 -> 2048 -> 2*sliding_window`,
    /// `global`: `1024 -> 2048 -> ... -> max_seq`) across all active slots while preserving live tokens.
    pub fn ensureKvCap(self: *DFlash2Session, needed_tokens: usize) !void {
        const want = @max(needed_tokens, nextPow2Cap(@max(needed_tokens, 1)));
        const target_global = @min(self.max_seq, want);
        const target_sliding = @min(self.max_sliding_kv_cap, want);
        const grow_global = (target_global > self.global_kv_cap);
        const grow_sliding = (target_sliding > self.sliding_kv_cap);
        if (!grow_global and !grow_sliding) return;

        const new_global_cap = @max(self.global_kv_cap, target_global);
        const new_sliding_cap = @max(self.sliding_kv_cap, target_sliding);
        const dc = self.cfg;
        const NL = dc.num_hidden_layers;
        const KV = dc.kvDim();

        var new_k: [MAX_DFLASH2_LAYERS]?Buffer = @splat(null);
        var new_v: [MAX_DFLASH2_LAYERS]?Buffer = @splat(null);
        errdefer {
            for (0..NL) |li| {
                if (new_k[li]) |*b| b.deinit();
                if (new_v[li]) |*b| b.deinit();
            }
        }

        var any_grown = false;
        for (0..NL) |li| {
            const is_sl = dc.is_sliding[li];
            if (is_sl and !grow_sliding) continue;
            if (!is_sl and !grow_global) continue;
            any_grown = true;
            const new_bytes = self.slots_cap * (if (is_sl) new_sliding_cap else new_global_cap) * KV * 2;
            new_k[li] = try Buffer.initWithTier(self.device, new_bytes, .private, .long_lived);
            new_v[li] = try Buffer.initWithTier(self.device, new_bytes, .private, .long_lived);
        }
        if (!any_grown) {
            self.global_kv_cap = new_global_cap;
            self.sliding_kv_cap = new_sliding_cap;
            return;
        }
        metal.c_abi.refract_metal_device_flush_residency(self.device.handle);

        var any_live = (self.ctx_len > 0);
        for (1..self.slots_cap) |s| {
            if (self.slot_ctx_lens[s] > 0) any_live = true;
        }
        if (any_live) {
            var cmd = try self.device.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoderConcurrent();
            for (0..NL) |li| {
                if (new_k[li] == null) continue;
                const old_cap = self.layerCacheCap(li);
                const new_cap = if (dc.is_sliding[li]) new_sliding_cap else new_global_cap;
                const old_slot_bytes: u64 = old_cap * KV * 2;
                const new_slot_bytes: u64 = new_cap * KV * 2;
                for (0..self.slots_cap) |s| {
                    const s_len = self.slotCtxLen(s);
                    if (s_len == 0) continue;
                    const copy_bytes: u64 = @min(s_len, old_cap) * KV * 2;
                    enc.copyBuffer(&self.k_caches[li], @as(u64, s) * old_slot_bytes, &new_k[li].?, @as(u64, s) * new_slot_bytes, copy_bytes);
                    enc.copyBuffer(&self.v_caches[li], @as(u64, s) * old_slot_bytes, &new_v[li].?, @as(u64, s) * new_slot_bytes, copy_bytes);
                }
            }
            enc.blitBarrier();
            enc.end();
            _ = try cmd.commitAndWait(null, "dflash2_kv_grow");
        }

        self.invalidateDraftCbs();
        for (0..NL) |li| {
            if (new_k[li] == null) continue;
            self.k_caches[li].deinit();
            self.v_caches[li].deinit();
            self.k_caches[li] = new_k[li].?;
            self.v_caches[li] = new_v[li].?;
        }
        self.global_kv_cap = new_global_cap;
        self.sliding_kv_cap = new_sliding_cap;
        metal.c_abi.refract_metal_device_flush_residency(self.device.handle);
    }

    pub fn reset(self: *DFlash2Session) void {
        self.ctx_len = 0;
        self.last_draft_included_q_init = false;
        self.adaptive.resetForNewContextKeepDraftTimings();
        self.adaptive.ema_acc = 2.16;
        self.adaptive.ema_trials = 3.0;
        self.adaptive.ema_p = 0.72;
    }

    pub fn rollbackTo(self: *DFlash2Session, new_ctx_len: usize) void {
        if (new_ctx_len < self.ctx_len) self.ctx_len = new_ctx_len;
        self.slot_ctx_lens[0] = self.ctx_len;
        self.last_draft_included_q_init = false;
        self.adaptive.resetAcceptanceKeepTimings();
        self.adaptive.ema_acc = 2.16;
        self.adaptive.ema_trials = 3.0;
        self.adaptive.ema_p = 0.72;
    }

    pub fn rollbackSlotTo(self: *DFlash2Session, slot: usize, new_ctx_len: usize) void {
        if (slot == 0) {
            self.rollbackTo(new_ctx_len);
            return;
        }
        if (slot >= MAX_DFLASH2_SLOTS) return;
        if (new_ctx_len < self.slot_ctx_lens[slot]) {
            self.slot_ctx_lens[slot] = new_ctx_len;
        }
        const a = &self.slot_adaptive[slot - 1];
        a.resetAcceptanceKeepTimings();
        a.ema_acc = 2.16;
        a.ema_trials = 3.0;
        a.ema_p = 0.72;
    }

    pub fn recommendedDraftLen(self: *const DFlash2Session, max_k: usize) usize {
        const cap = @min(max_k, self.cfg.block_size - 1);
        return self.adaptive.recommendedDraftLen(cap);
    }

    pub fn recommendedBatchDraftLen(self: *const DFlash2Session, max_k: usize, batch_size: usize) usize {
        const cap = @min(max_k, self.cfg.block_size - 1);
        return self.adaptive.recommendedBatchDraftLen(cap, batch_size);
    }

    pub fn setSamplingMode(self: *DFlash2Session, is_stochastic: bool) void {
        self.adaptive.setSamplingMode(is_stochastic);
    }

    pub fn recordBatchOutcome(self: *DFlash2Session, proposed: usize, accepted: usize) void {
        self.last_draft_included_q_init = false;
        self.adaptive.recordBatchAcceptanceOnly(proposed, accepted);
    }

    pub fn recordOutcome(self: *DFlash2Session, proposed: usize, accepted: usize, draft_ns: u64, verify_ns: u64) void {
        const clean_draft_ns: u64 = if (self.last_draft_included_q_init) 0 else draft_ns;
        self.last_draft_included_q_init = false;
        self.adaptive.current_ctx_len = self.ctx_len;
        self.adaptive.recordOutcome(proposed, accepted, clean_draft_ns, verify_ns);
    }

    pub fn recordPlainStepNs(self: *DFlash2Session, plain_ns: u64) void {
        self.adaptive.current_ctx_len = self.ctx_len;
        self.adaptive.recordPlainDecodeNs(plain_ns);
    }

    const LazyQuantFlags = struct {
        blk: bool,
        unembed: bool,
    };

    fn encodeLazyQuantIfNeeded(self: *const DFlash2Session, enc: *ComputeEncoder) LazyQuantFlags {
        const dc = self.cfg;
        const H = dc.hidden_size;
        const Q = dc.qDim();
        const KV = dc.kvDim();
        const I = dc.intermediate_size;
        const T = dc.tap_count;
        const V_unpad = self.weights.config.unpadded_vocab_size;

        const q_blk = (self.blk_q8_packed != null and !self.blk_q8_ready);
        if (q_blk) {
            self.kernels.encodeQuantizeBf16ToQ8_0(
                enc,
                &self.dw.buf,
                self.dw.fc_w_off,
                &self.blk_q8_packed.?,
                self.blk_q8_fc_p,
                &self.blk_q8_scales.?,
                self.blk_q8_fc_s,
                @intCast(H),
                @intCast(T * H),
            );
            for (0..dc.num_hidden_layers) |li| {
                const L = self.dw.layers[li];
                const QL = self.blk_q8_layers[li];
                self.kernels.encodeQuantizeBf16ToQ8_0(enc, &self.dw.buf, L.q_proj_off, &self.blk_q8_packed.?, QL.q_p, &self.blk_q8_scales.?, QL.q_s, @intCast(Q), @intCast(H));
                self.kernels.encodeQuantizeBf16ToQ8_0(enc, &self.dw.buf, L.k_proj_off, &self.blk_q8_packed.?, QL.k_p, &self.blk_q8_scales.?, QL.k_s, @intCast(KV), @intCast(H));
                self.kernels.encodeQuantizeBf16ToQ8_0(enc, &self.dw.buf, L.v_proj_off, &self.blk_q8_packed.?, QL.v_p, &self.blk_q8_scales.?, QL.v_s, @intCast(KV), @intCast(H));
                self.kernels.encodeQuantizeBf16ToQ8_0(enc, &self.dw.buf, L.o_proj_off, &self.blk_q8_packed.?, QL.o_p, &self.blk_q8_scales.?, QL.o_s, @intCast(H), @intCast(Q));
                self.kernels.encodeQuantizeBf16ToQ8_0(enc, &self.dw.buf, L.gate_proj_off, &self.blk_q8_packed.?, QL.gate_p, &self.blk_q8_scales.?, QL.gate_s, @intCast(I), @intCast(H));
                self.kernels.encodeQuantizeBf16ToQ8_0(enc, &self.dw.buf, L.up_proj_off, &self.blk_q8_packed.?, QL.up_p, &self.blk_q8_scales.?, QL.up_s, @intCast(I), @intCast(H));
                self.kernels.encodeQuantizeBf16ToQ8_0(enc, &self.dw.buf, L.down_proj_off, &self.blk_q8_packed.?, QL.down_p, &self.blk_q8_scales.?, QL.down_s, @intCast(H), @intCast(I));
            }
        }

        const q_unembed_q8 = (self.unembed_q8_packed != null and !self.unembed_q8_ready);
        if (q_unembed_q8) {
            self.kernels.encodeQuantizeBf16ToQ8_0(
                enc,
                &self.weights.trunk_buf,
                self.weights.unembed_off,
                &self.unembed_q8_packed.?,
                0,
                &self.unembed_q8_scales.?,
                0,
                @intCast(V_unpad),
                @intCast(H),
            );
        }

        const q_unembed_q2 = (self.unembed_q2_w != null and !self.unembed_q2_ready and self.weights.hint8 != null);
        if (q_unembed_q2) {
            const th8 = &self.weights.hint8.?;
            const u_view = th8.matrixView(th8.unembed, &self.weights.trunk_buf, self.weights.shard_bufs);
            const q2p = Q2ConvertParams{
                .total_rows = @intCast(V_unpad),
                .cols = @intCast(H),
                .groups = @intCast(H / 64),
            };
            enc.dispatchThreadgroupsFast(
                &self.df_kernels.i8_to_q2_g64,
                .{ V_unpad, 1, 1 },
                .{ 128, 1, 1 },
                &.{
                    .{ .buffer = u_view.weights, .offset = u_view.weights_off, .index = 0 },
                    .{ .buffer = u_view.scales, .offset = u_view.scales_off, .index = 1 },
                    .{ .buffer = &self.unembed_q2_w.?, .index = 2 },
                    .{ .buffer = &self.unembed_q2_sb.?, .index = 3 },
                },
                &.{BytesBinding.fromValue(Q2ConvertParams, &q2p, 4)},
            );
        }

        return .{ .blk = q_blk, .unembed = q_unembed_q8 or q_unembed_q2 };
    }

    /// Eagerly runs any pending one-time GPU weight quantizations (BF16->Q8_0 block/unembed or
    /// HINT8->Q2-G64 screening unembed) so Request 1's first draft step incurs zero conversion stall.
    pub fn prewarmLazyQuant(self: *DFlash2Session) !void {
        const need_blk = (self.blk_q8_packed != null and !self.blk_q8_ready);
        const need_u8 = (self.unembed_q8_packed != null and !self.unembed_q8_ready);
        const need_u2 = (self.unembed_q2_w != null and !self.unembed_q2_ready and self.weights.hint8 != null);
        if (!need_blk and !need_u8 and !need_u2) return;

        var cmd = try self.device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoderConcurrent();
        const qf = self.encodeLazyQuantIfNeeded(&enc);
        enc.end();
        _ = try cmd.commitAndWait(null, "dflash2_prewarm_quant");

        if (qf.blk) self.blk_q8_ready = true;
        if (qf.unembed) {
            if (self.unembed_q8_packed != null) self.unembed_q8_ready = true;
            if (self.unembed_q2_w != null) self.unembed_q2_ready = true;
        }
    }

    fn encodeLinearFused2Or3(
        self: *const DFlash2Session,
        enc: *ComputeEncoder,
        x_buf: *const Buffer,
        x_off: u64,
        w0_off: u64,
        w1_off: u64,
        w2_off: u64,
        out0_buf: *const Buffer,
        out0_off: u64,
        out1_buf: *const Buffer,
        out1_off: u64,
        out2_buf: *const Buffer,
        out2_off: u64,
        m: u32,
        k: u32,
        n0: u32,
        n1: u32,
        n2: u32,
    ) void {
        self.kernels.encodeLinearFused4(
            enc,
            x_buf,
            x_off,
            &self.dw.buf,
            w0_off,
            &self.dw.buf,
            w1_off,
            &self.dw.buf,
            if (n2 > 0) w2_off else w0_off,
            &self.dw.buf,
            w0_off,
            out0_buf,
            out0_off,
            out1_buf,
            out1_off,
            out2_buf,
            out2_off,
            out0_buf,
            out0_off,
            m,
            k,
            n0,
            n1,
            n2,
            0,
        );
    }

    /// Encodes DFlash2 context tap ingestion (`m` committed tokens starting at `start_pos`)
    /// into an existing concurrent Metal 4 compute encoder.
    pub fn encodeIngestTaps(
        self: *const DFlash2Session,
        enc: *ComputeEncoder,
        taps_buf: *const Buffer,
        tap_m_stride: usize,
        m: usize,
        start_pos: usize,
    ) !void {
        try self.encodeIngestTapsInternal(enc, 0, taps_buf, tap_m_stride, 0, m, start_pos, self.blk_q8_ready);
    }

    pub fn encodeIngestTapsRowOff(
        self: *const DFlash2Session,
        enc: *ComputeEncoder,
        taps_buf: *const Buffer,
        tap_m_stride: usize,
        tap_row_offset: usize,
        m: usize,
        start_pos: usize,
    ) !void {
        try self.encodeIngestTapsInternal(enc, 0, taps_buf, tap_m_stride, tap_row_offset, m, start_pos, self.blk_q8_ready);
    }

    pub fn encodeIngestTapsForSlot(
        self: *const DFlash2Session,
        enc: *ComputeEncoder,
        slot: usize,
        taps_buf: *const Buffer,
        tap_m_stride: usize,
        tap_row_offset: usize,
        m: usize,
        start_pos: usize,
    ) !void {
        if (slot >= self.slots_cap) return error.InvalidConfig;
        try self.encodeIngestTapsInternal(enc, slot, taps_buf, tap_m_stride, tap_row_offset, m, start_pos, self.blk_q8_ready);
    }

    fn encodeIngestTapsInternal(
        self: *const DFlash2Session,
        enc: *ComputeEncoder,
        slot: usize,
        taps_buf: *const Buffer,
        tap_m_stride: usize,
        tap_row_offset: usize,
        m: usize,
        start_pos: usize,
        blk_q8_avail: bool,
    ) !void {
        if (m == 0) return;
        const dc = self.cfg;
        const H = dc.hidden_size;
        const KV = dc.kvDim();
        const NL = dc.num_hidden_layers;
        const T = dc.tap_count;
        const kv_layer_bytes: u64 = self.max_ingest * KV * 4;

        var sub_off: usize = 0;
        while (sub_off < m) {
            const sub_m = @min(self.max_ingest, m - sub_off);
            const tap_sub_off: u64 = (tap_row_offset + sub_off) * H * 4;
            if (sub_off > 0) enc.memoryBarrier();

            // Stage 1: Concat 4 target taps [T, tap_m_stride, H] -> [sub_m, T * H]
            const cat_p = ConcatTapsParams{
                .m = @intCast(sub_m),
                .hidden = @intCast(H),
                .tap_count = @intCast(T),
                .tap_stride_elems = @intCast(tap_m_stride * H),
            };
            const total_h = T * H;
            const x_units: u64 = if ((H & 3) == 0) total_h / 4 else total_h;
            enc.dispatchThreadgroupsFast(
                &self.df_kernels.concat_taps,
                .{ (x_units + 255) / 256, sub_m, 1 },
                .{ 256, 1, 1 },
                &.{
                    .{ .buffer = taps_buf, .offset = tap_sub_off, .index = 0 },
                    .{ .buffer = &self.concat_taps_buf, .index = 1 },
                },
                &.{BytesBinding.fromValue(ConcatTapsParams, &cat_p, 2)},
            );
            enc.memoryBarrier();

            // Stage 2: fc projection [sub_m, T*H] -> [sub_m, H]
            const use_h8 = (self.dw.hint8 != null and self.kernels.hint8 != null);
            const use_q8 = (!use_h8 and blk_q8_avail and self.blk_q8_packed != null and sub_m <= 8);
            if (use_h8) {
                const h8 = &self.dw.hint8.?;
                const hk = &self.kernels.hint8.?;
                hk.encodePrepActAuto(enc, &self.concat_taps_buf, 0, false, &self.hint8_act_buf.?, 0, &self.hint8_act_scales.?, 0, @intCast(sub_m), @intCast(T * H), true, h8.seed);
                enc.memoryBarrier();
                hk.encodeHint8Linear(enc, &self.hint8_act_buf.?, 0, &self.hint8_act_scales.?, 0, h8.fcView(), &self.target_hidden_buf, 0, false, @intCast(sub_m), true, 0.0);
            } else if (use_q8) {
                self.kernels.encodeQ8_0Gemm8x32(
                    enc,
                    &self.concat_taps_buf,
                    0,
                    &self.blk_q8_packed.?,
                    self.blk_q8_fc_p,
                    &self.blk_q8_scales.?,
                    self.blk_q8_fc_s,
                    null,
                    0,
                    &self.target_hidden_buf,
                    0,
                    @intCast(sub_m),
                    @intCast(H),
                    @intCast(T * H),
                );
            } else {
                try self.kernels.encodeLinear(
                    enc,
                    &self.concat_taps_buf,
                    0,
                    &self.dw.buf,
                    self.dw.fc_w_off,
                    null,
                    0,
                    null,
                    0,
                    &self.target_hidden_buf,
                    0,
                    @intCast(sub_m),
                    @intCast(H),
                    @intCast(T * H),
                    0.0,
                );
            }
            enc.memoryBarrier();

            // Stage 3: hidden_norm RMSNorm in-place on target_hidden_buf
            try self.kernels.encodeRmsNorm(
                enc,
                &self.target_hidden_buf,
                0,
                &self.dw.buf,
                self.dw.hidden_norm_off,
                &self.target_hidden_buf,
                0,
                @intCast(sub_m),
                @intCast(H),
                dc.rms_norm_eps,
            );
            enc.memoryBarrier();

            // Stage 4: All NL layers' context K/V projections concurrently
            if (use_h8) {
                const h8 = &self.dw.hint8.?;
                const hk = &self.kernels.hint8.?;
                // Rotate shared `target_hidden_buf` ONCE for all NL layers!
                hk.encodePrepActAuto(enc, &self.target_hidden_buf, 0, false, &self.hint8_act_buf.?, 0, &self.hint8_act_scales.?, 0, @intCast(sub_m), @intCast(H), true, h8.seed);
                enc.memoryBarrier();
                for (0..NL) |li| {
                    const kv_off = li * kv_layer_bytes;
                    hk.encodeHint8Stacked(
                        enc,
                        &self.hint8_act_buf.?,
                        0,
                        &self.hint8_act_scales.?,
                        0,
                        h8.kvBankView(li),
                        .{
                            .{ .buf = &self.k_ctx_tmp, .offset = kv_off },
                            .{ .buf = &self.v_ctx_tmp, .offset = kv_off },
                            .{ .buf = &self.k_ctx_tmp, .offset = kv_off },
                            .{ .buf = &self.k_ctx_tmp, .offset = kv_off },
                        },
                        false,
                        @intCast(sub_m),
                        true,
                        false,
                    );
                }
            } else {
                for (0..NL) |li| {
                    const L = self.dw.layers[li];
                    const kv_off = li * kv_layer_bytes;
                    if (use_q8 and self.kernels.q8_0_gemm_fused3_8x32_f32 != null) {
                        const QL = self.blk_q8_layers[li];
                        self.kernels.encodeQ8_0GemmFused3_8x32(
                            enc,
                            &self.target_hidden_buf,
                            0,
                            &self.blk_q8_packed.?,
                            QL.k_p,
                            &self.blk_q8_scales.?,
                            QL.k_s,
                            &self.blk_q8_packed.?,
                            QL.v_p,
                            &self.blk_q8_scales.?,
                            QL.v_s,
                            &self.blk_q8_packed.?,
                            QL.k_p,
                            &self.blk_q8_scales.?,
                            QL.k_s,
                            &self.k_ctx_tmp,
                            kv_off,
                            &self.v_ctx_tmp,
                            kv_off,
                            &self.k_ctx_tmp,
                            kv_off,
                            @intCast(sub_m),
                            @intCast(H),
                            @intCast(KV),
                            @intCast(KV),
                            0,
                        );
                    } else {
                        self.encodeLinearFused2Or3(
                            enc,
                            &self.target_hidden_buf,
                            0,
                            L.k_proj_off,
                            L.v_proj_off,
                            L.k_proj_off,
                            &self.k_ctx_tmp,
                            kv_off,
                            &self.v_ctx_tmp,
                            kv_off,
                            &self.k_ctx_tmp,
                            kv_off,
                            @intCast(sub_m),
                            @intCast(H),
                            @intCast(KV),
                            @intCast(KV),
                            0,
                        );
                    }
                }
            }
            enc.memoryBarrier();

            // Stage 5: All NL layers' context k_norm + RoPE + KV cache append concurrently
            for (0..NL) |li| {
                const L = self.dw.layers[li];
                const kv_off = li * kv_layer_bytes;
                const layer_cap = self.layerCacheCap(li);
                const slot_kv_off: u64 = @as(u64, slot) * @as(u64, layer_cap) * @as(u64, KV) * 2;
                const rope_p = RopeParams{
                    .m = @intCast(sub_m),
                    .num_heads = @intCast(dc.num_key_value_heads),
                    .head_dim = @intCast(dc.head_dim),
                    .start_pos = @intCast(start_pos + sub_off),
                    .cache_cap = @intCast(layer_cap),
                    .write_to_cache = 1,
                    .rope_theta = dc.rope_theta,
                    .eps = dc.rms_norm_eps,
                };
                enc.dispatchThreadgroupsFast(
                    &self.df_kernels.head_norm_rope,
                    .{ dc.num_key_value_heads, sub_m, 1 },
                    .{ 128, 1, 1 },
                    &.{
                        .{ .buffer = &self.k_ctx_tmp, .offset = kv_off, .index = 0 },
                        .{ .buffer = &self.dw.buf, .offset = L.k_norm_off, .index = 1 },
                        .{ .buffer = &self.v_ctx_tmp, .offset = kv_off, .index = 2 },
                        .{ .buffer = &self.k_caches[li], .offset = slot_kv_off, .index = 3 },
                        .{ .buffer = &self.v_caches[li], .offset = slot_kv_off, .index = 4 },
                    },
                    &.{BytesBinding.fromValue(RopeParams, &rope_p, 5)},
                );
            }

            sub_off += sub_m;
        }
    }

    pub fn ingestTaps(
        self: *DFlash2Session,
        taps_buf: *const Buffer,
        tap_m_stride: usize,
        m: usize,
        start_pos: usize,
    ) !void {
        if (m == 0) return;
        try self.ensureKvCap(start_pos + m);
        var cmd = try self.device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoderConcurrent();
        try self.encodeIngestTaps(&enc, taps_buf, tap_m_stride, m, start_pos);
        enc.end();
        _ = try cmd.commitAndWait(null, "dflash2_ingest");
        self.ctx_len = start_pos + m;
    }

    pub fn draftBlockFixed(
        self: *DFlash2Session,
        anchor_tok: u32,
        out_tokens: []u32,
    ) !usize {
        return self.draftBlockInternal(anchor_tok, out_tokens, null, 0, 0, 0, 0, null);
    }

    /// Single-CB parallel DFlash2 draft + fused deferred context tap ingestion:
    /// 0 intermediate host-GPU syncs, reads back only `n_draft * 4` bytes of drafted token IDs!
    pub fn draftBlockFixedWithIngest(
        self: *DFlash2Session,
        anchor_tok: u32,
        out_tokens: []u32,
        taps_buf: ?*const Buffer,
        tap_m_stride: usize,
        ingest_m: usize,
        ingest_start_pos: usize,
    ) !usize {
        return self.draftBlockInternal(anchor_tok, out_tokens, taps_buf, tap_m_stride, 0, ingest_m, ingest_start_pos, null);
    }

    pub fn draftBlockFixedWithIngestRowOff(
        self: *DFlash2Session,
        anchor_tok: u32,
        out_tokens: []u32,
        taps_buf: ?*const Buffer,
        tap_m_stride: usize,
        tap_row_offset: usize,
        ingest_m: usize,
        ingest_start_pos: usize,
    ) !usize {
        return self.draftBlockInternal(anchor_tok, out_tokens, taps_buf, tap_m_stride, tap_row_offset, ingest_m, ingest_start_pos, null);
    }

    pub const StochasticDraftReq = struct {
        sampling: generation.SamplingConfig,
        rng: *generation.SplitMix64,
        out_sparse_dists: []generation.speculative.SparseDraftDist,
    };

    /// Single-CB parallel DFlash2 stochastic draft + fused deferred context tap ingestion:
    /// Samples tokens from the exact temperature/top_k/min_p/top_p-filtered top-K bilinear
    /// selector distribution and fills `out_sparse_dists[0..valid]` (zero heap allocations)
    /// for 100% lossless Leviathan/Chen stochastic speculative verification!
    pub fn draftBlockStochasticWithIngestRowOff(
        self: *DFlash2Session,
        anchor_tok: u32,
        out_tokens: []u32,
        taps_buf: ?*const Buffer,
        tap_m_stride: usize,
        tap_row_offset: usize,
        ingest_m: usize,
        ingest_start_pos: usize,
        sampling: generation.SamplingConfig,
        rng: *generation.SplitMix64,
        out_sparse_dists: []generation.speculative.SparseDraftDist,
    ) !usize {
        return self.draftBlockInternal(
            anchor_tok,
            out_tokens,
            taps_buf,
            tap_m_stride,
            tap_row_offset,
            ingest_m,
            ingest_start_pos,
            .{ .sampling = sampling, .rng = rng, .out_sparse_dists = out_sparse_dists },
        );
    }

    fn chooseDFlash2SdpaSplits(ctx_count: usize) u32 {
        if (ctx_count < 256) return 1;
        if (ctx_count < 1024) return 4;
        return MAX_DFLASH2_SDPA_SPLITS;
    }

    fn encodeDraftSingleInCb(
        self: *const DFlash2Session,
        enc: *ComputeEncoder,
        anchor_tok: u32,
        n_draft: usize,
        taps_buf: ?*const Buffer,
        tap_m_stride: usize,
        tap_row_offset: usize,
        ingest_m: usize,
        ingest_start_pos: usize,
        eff_ctx_len: usize,
        stoch_sampling: ?generation.SamplingConfig,
        stoch_rand_u: ?[16]f32,
        use_dyn_meta: bool,
        use_q2_screen: bool,
    ) !void {
        const dc = self.cfg;
        const B = dc.block_size;
        const H = dc.hidden_size;
        const Q = dc.qDim();
        const KV = dc.kvDim();
        const I = dc.intermediate_size;
        const R = dc.selector_rank;
        const TK = dc.selector_top_k;
        const T = dc.tap_count;
        const CPROJ = dc.convProjOutDim();
        const NL = dc.num_hidden_layers;
        const V_unpad = self.weights.config.unpadded_vocab_size;

        const has_ingest = (taps_buf != null and ingest_m > 0);
        const use_h8_blk = (self.dw.hint8 != null and self.kernels.hint8 != null);
        // Dual-FP16 fused prep requires `m == 8` so `lo_off = (8 + row) * k` matches both
        // dynamic-stride and fixed-stride-8 Dual-FP16 NAX consumers cleanly!
        const use_h8_fused = use_h8_blk and self.kernels.hint8.?.supports_nax and (H % 256 == 0) and (B == 8);
        const use_q8_blk = (!use_h8_blk and self.blk_q8_packed != null);
        const use_q8_ing = (!use_h8_blk and use_q8_blk and ingest_m <= 8);
        const overlap_ingest = has_ingest and (ingest_m <= self.max_ingest);
        // When recording a universal reusable Metal 4 CB (`use_dyn_meta == true`), dispatch fixed
        // 1-tile NAX sizes (`ing_m = 8`, `out_m = B = 8`, `lm_m = B - 1 = 7`) and let dynamic
        // kernels read `meta->ingest_m`, `meta->tap_row_off`, `meta->tap_stride_elems`, `meta->n_draft`!
        const ing_m: usize = if (use_dyn_meta and overlap_ingest) @min(self.max_ingest, @as(usize, 8)) else ingest_m;
        const lm_m: usize = if (use_dyn_meta) (B - 1) else n_draft;
        const kv_layer_bytes: u64 = self.max_ingest * KV * 4;
        const tap_sub_off: u64 = tap_row_offset * H * 4;

        // 1. Block init (`embed[anchor_tok]` + `embed[mask_token_id]`, fused `embed_norm`)
        //    overlaps concurrently with deferred tap ingestion Stage 1 (`concat_taps`)!
        const init_p = BlockInitParams{
            .block_size = @intCast(B),
            .hidden = @intCast(H),
            .anchor_tok = anchor_tok,
            .mask_token_id = dc.mask_token_id,
            .norm_mode = self.embed_norm_mode,
            .eps = self.weights.config.rms_norm_eps,
        };
        if (use_dyn_meta) {
            if (self.weights.embed_is_a8g64) {
                enc.dispatchThreadgroupsFast(
                    &self.df_kernels.init_block_dyn_a8g64,
                    .{ B, 1, 1 },
                    .{ 256, 1, 1 },
                    &.{
                        .{ .buffer = &self.weights.trunk_buf, .offset = self.weights.embed_off, .index = 0 },
                        .{ .buffer = &self.weights.trunk_buf, .offset = self.weights.embed_norm_off, .index = 1 },
                        .{ .buffer = &self.blk_h, .index = 2 },
                        .{ .buffer = &self.draft_toks_buf, .index = 4 },
                        .{ .buffer = &self.weights.trunk_buf, .offset = self.weights.embed_scales_off, .index = 5 },
                        .{ .buffer = &self.weights.trunk_buf, .offset = self.weights.embed_biases_off, .index = 6 },
                    },
                    &.{BytesBinding.fromValue(BlockInitParams, &init_p, 3)},
                );
            } else {
                enc.dispatchThreadgroupsFast(
                    &self.df_kernels.init_block_dyn,
                    .{ B, 1, 1 },
                    .{ 256, 1, 1 },
                    &.{
                        .{ .buffer = &self.weights.trunk_buf, .offset = self.weights.embed_off, .index = 0 },
                        .{ .buffer = &self.weights.trunk_buf, .offset = self.weights.embed_norm_off, .index = 1 },
                        .{ .buffer = &self.blk_h, .index = 2 },
                        .{ .buffer = &self.draft_toks_buf, .index = 4 },
                    },
                    &.{BytesBinding.fromValue(BlockInitParams, &init_p, 3)},
                );
            }
        } else {
            if (self.weights.embed_is_a8g64) {
                enc.dispatchThreadgroupsFast(
                    &self.df_kernels.init_block_a8g64,
                    .{ B, 1, 1 },
                    .{ 256, 1, 1 },
                    &.{
                        .{ .buffer = &self.weights.trunk_buf, .offset = self.weights.embed_off, .index = 0 },
                        .{ .buffer = &self.weights.trunk_buf, .offset = self.weights.embed_norm_off, .index = 1 },
                        .{ .buffer = &self.blk_h, .index = 2 },
                        .{ .buffer = &self.weights.trunk_buf, .offset = self.weights.embed_scales_off, .index = 4 },
                        .{ .buffer = &self.weights.trunk_buf, .offset = self.weights.embed_biases_off, .index = 5 },
                    },
                    &.{BytesBinding.fromValue(BlockInitParams, &init_p, 3)},
                );
            } else {
                enc.dispatchThreadgroupsFast(
                    &self.df_kernels.init_block,
                    .{ B, 1, 1 },
                    .{ 256, 1, 1 },
                    &.{
                        .{ .buffer = &self.weights.trunk_buf, .offset = self.weights.embed_off, .index = 0 },
                        .{ .buffer = &self.weights.trunk_buf, .offset = self.weights.embed_norm_off, .index = 1 },
                        .{ .buffer = &self.blk_h, .index = 2 },
                    },
                    &.{BytesBinding.fromValue(BlockInitParams, &init_p, 3)},
                );
            }
        }

        if (overlap_ingest) {
            const cat_p = ConcatTapsParams{
                .m = @intCast(ing_m),
                .hidden = @intCast(H),
                .tap_count = @intCast(T),
                .tap_stride_elems = @intCast(tap_m_stride * H),
            };
            const total_h = T * H;
            const x_units: u64 = if ((H & 3) == 0) total_h / 4 else total_h;
            if (use_dyn_meta) {
                enc.dispatchThreadgroupsFast(
                    &self.df_kernels.concat_taps_dyn,
                    .{ (x_units + 255) / 256, ing_m, 1 },
                    .{ 256, 1, 1 },
                    &.{
                        .{ .buffer = taps_buf.?, .offset = 0, .index = 0 },
                        .{ .buffer = &self.concat_taps_buf, .index = 1 },
                        .{ .buffer = &self.step_meta_buf, .index = 3 },
                    },
                    &.{BytesBinding.fromValue(ConcatTapsParams, &cat_p, 2)},
                );
            } else {
                enc.dispatchThreadgroupsFast(
                    &self.df_kernels.concat_taps,
                    .{ (x_units + 255) / 256, ing_m, 1 },
                    .{ 256, 1, 1 },
                    &.{
                        .{ .buffer = taps_buf.?, .offset = tap_sub_off, .index = 0 },
                        .{ .buffer = &self.concat_taps_buf, .index = 1 },
                    },
                    &.{BytesBinding.fromValue(ConcatTapsParams, &cat_p, 2)},
                );
            }
        } else if (has_ingest) {
            try self.encodeIngestTapsInternal(enc, 0, taps_buf.?, tap_m_stride, tap_row_offset, ingest_m, ingest_start_pos, use_q8_blk);
        }
        enc.memoryBarrier();

        var cur_h: *const Buffer = &self.blk_h;
        var alt_h: *const Buffer = &self.blk_o;

        const final_active_m = if (use_dyn_meta) B else @min(n_draft + 1, B);
        for (0..NL) |li| {
            const L = self.dw.layers[li];
            const out_m: usize = if (li + 1 == NL) final_active_m else B;

            // 2a. Pre-attention RMSNorm (li == 0 only; li > 0 already fused into prev layer's mlp finish!)
            if (li == 0) {
                try self.kernels.encodeRmsNorm(enc, cur_h, 0, &self.dw.buf, L.in_norm_off, &self.blk_norm, 0, @intCast(B), @intCast(H), dc.rms_norm_eps);
                if (overlap_ingest) {
                    if (use_h8_blk) {
                        const h8 = &self.dw.hint8.?;
                        const hk = &self.kernels.hint8.?;
                        hk.encodePrepActAuto(enc, &self.concat_taps_buf, 0, false, &self.hint8_act_buf.?, self.hint8_ingest_act_off, &self.hint8_act_scales.?, self.hint8_ingest_scale_off, @intCast(ing_m), @intCast(T * H), true, h8.seed);
                    } else if (use_q8_ing) {
                        self.kernels.encodeQ8_0Gemm8x32(enc, &self.concat_taps_buf, 0, &self.blk_q8_packed.?, self.blk_q8_fc_p, &self.blk_q8_scales.?, self.blk_q8_fc_s, null, 0, &self.target_hidden_buf, 0, @intCast(ing_m), @intCast(H), @intCast(T * H));
                    } else {
                        try self.kernels.encodeLinear(enc, &self.concat_taps_buf, 0, &self.dw.buf, self.dw.fc_w_off, null, 0, null, 0, &self.target_hidden_buf, 0, @intCast(ing_m), @intCast(H), @intCast(T * H), 0.0);
                    }
                }
                enc.memoryBarrier();
            }

            // 2b. attention_conv.kernel_projection(norm_h) -> blk_conv_delta [B, 2*K_conv*G]
            try self.kernels.encodeLinear(
                enc,
                &self.blk_norm,
                0,
                &self.dw.buf,
                L.attn_conv_proj_off,
                null,
                0,
                null,
                0,
                &self.blk_conv_delta,
                0,
                @intCast(B),
                @intCast(CPROJ),
                @intCast(H),
                0.0,
            );
            if (overlap_ingest and li == 0) {
                if (use_h8_blk) {
                    const h8 = &self.dw.hint8.?;
                    const hk = &self.kernels.hint8.?;
                    hk.encodeHint8Linear(enc, &self.hint8_act_buf.?, self.hint8_ingest_act_off, &self.hint8_act_scales.?, self.hint8_ingest_scale_off, h8.fcView(), &self.target_hidden_buf, 0, false, @intCast(ing_m), true, 0.0);
                } else {
                    try self.kernels.encodeRmsNorm(enc, &self.target_hidden_buf, 0, &self.dw.buf, self.dw.hidden_norm_off, &self.target_hidden_buf, 0, @intCast(ing_m), @intCast(H), dc.rms_norm_eps);
                }
            }
            enc.memoryBarrier();

            // 2c+2d. attention_conv.prepare + Q/K/V projections:
            // Fused `grouped_dyn_conv_prep_hint8` eliminates conv_in round-trip + barrier on all non-overlapped layers!
            const fuse_attn_prep = use_h8_fused and !(overlap_ingest and li == 0);
            if (fuse_attn_prep) {
                const h8 = &self.dw.hint8.?;
                const hk = &self.kernels.hint8.?;
                const nb_h: u32 = @intCast(H / 256);
                const sg_per_tg: u32 = @min(@as(u32, @intCast(B)), 4);
                const cp_p = DynConvPrepHint8Params{
                    .m = @intCast(B),
                    .hidden = @intCast(H),
                    .group_size = @intCast(dc.conv_group_size),
                    .kernel_size = @intCast(dc.conv_kernel_size),
                    .block_stride = @intCast(B),
                    .num_blocks = nb_h,
                    .seed = h8.seed,
                    .out_mode = 0, // Dual-FP16
                };
                enc.dispatchThreadgroupsFast(
                    &self.df_kernels.grouped_dyn_conv_prep_hint8,
                    .{ nb_h, (@as(u32, @intCast(B)) + sg_per_tg - 1) / sg_per_tg, 1 },
                    .{ sg_per_tg * 32, 1, 1 },
                    &.{
                        .{ .buffer = &self.blk_norm, .index = 0 },
                        .{ .buffer = &self.blk_conv_delta, .index = 1 },
                        .{ .buffer = &self.dw.buf, .offset = L.attn_conv_base_off, .index = 2 },
                        .{ .buffer = &self.hint8_act_buf.?, .index = 3 },
                    },
                    &.{BytesBinding.fromValue(DynConvPrepHint8Params, &cp_p, 4)},
                );
                enc.memoryBarrier();
                hk.encodeHint8Stacked(
                    enc,
                    &self.hint8_act_buf.?,
                    0,
                    &self.hint8_act_scales.?,
                    0,
                    h8.bankView(h8.layers[li].qkv_bank),
                    .{
                        .{ .buf = &self.blk_q, .offset = 0 },
                        .{ .buf = &self.blk_k, .offset = 0 },
                        .{ .buf = &self.blk_v, .offset = 0 },
                        .{ .buf = &self.blk_q, .offset = 0 },
                    },
                    false,
                    @intCast(B),
                    true,
                    false,
                );
            } else {
                const attn_prep_p = DynConvParams{
                    .m = @intCast(B),
                    .hidden = @intCast(H),
                    .group_size = @intCast(dc.conv_group_size),
                    .kernel_size = @intCast(dc.conv_kernel_size),
                    .side = 0,
                    .add_residual = 0,
                };
                enc.dispatchThreadsFast(
                    &self.df_kernels.grouped_dyn_conv,
                    .{ H, B, 1 },
                    .{ @min(@as(u64, 256), H), 1, 1 },
                    &.{
                        .{ .buffer = &self.blk_norm, .index = 0 },
                        .{ .buffer = &self.blk_conv_delta, .index = 1 },
                        .{ .buffer = &self.dw.buf, .offset = L.attn_conv_base_off, .index = 2 },
                        .{ .buffer = cur_h, .index = 3 },
                        .{ .buffer = &self.blk_conv_in, .index = 4 },
                    },
                    &.{BytesBinding.fromValue(DynConvParams, &attn_prep_p, 5)},
                );
                if (overlap_ingest and li == 0) {
                    if (use_h8_blk) {
                        try self.kernels.encodeRmsNorm(enc, &self.target_hidden_buf, 0, &self.dw.buf, self.dw.hidden_norm_off, &self.target_hidden_buf, 0, @intCast(ing_m), @intCast(H), dc.rms_norm_eps);
                    } else {
                        for (0..NL) |cli| {
                            const CL = self.dw.layers[cli];
                            const kv_off = cli * kv_layer_bytes;
                            if (use_q8_ing and self.kernels.q8_0_gemm_fused3_8x32_f32 != null) {
                                const CQL = self.blk_q8_layers[cli];
                                self.kernels.encodeQ8_0GemmFused3_8x32(enc, &self.target_hidden_buf, 0, &self.blk_q8_packed.?, CQL.k_p, &self.blk_q8_scales.?, CQL.k_s, &self.blk_q8_packed.?, CQL.v_p, &self.blk_q8_scales.?, CQL.v_s, &self.blk_q8_packed.?, CQL.k_p, &self.blk_q8_scales.?, CQL.k_s, &self.k_ctx_tmp, kv_off, &self.v_ctx_tmp, kv_off, &self.k_ctx_tmp, kv_off, @intCast(ing_m), @intCast(H), @intCast(KV), @intCast(KV), 0);
                            } else {
                                self.encodeLinearFused2Or3(enc, &self.target_hidden_buf, 0, CL.k_proj_off, CL.v_proj_off, CL.k_proj_off, &self.k_ctx_tmp, kv_off, &self.v_ctx_tmp, kv_off, &self.k_ctx_tmp, kv_off, @intCast(ing_m), @intCast(H), @intCast(KV), @intCast(KV), 0);
                            }
                        }
                    }
                }
                enc.memoryBarrier();

                if (use_h8_blk) {
                    const h8 = &self.dw.hint8.?;
                    const hk = &self.kernels.hint8.?;
                    hk.encodePrepActAuto(enc, &self.blk_conv_in, 0, false, &self.hint8_act_buf.?, 0, &self.hint8_act_scales.?, 0, @intCast(B), @intCast(H), true, h8.seed);
                    if (overlap_ingest and li == 0) {
                        hk.encodePrepActAuto(enc, &self.target_hidden_buf, 0, false, &self.hint8_act_buf.?, self.hint8_ingest_act_off, &self.hint8_act_scales.?, self.hint8_ingest_scale_off, @intCast(ing_m), @intCast(H), true, h8.seed);
                    }
                    enc.memoryBarrier();
                    hk.encodeHint8Stacked(
                        enc,
                        &self.hint8_act_buf.?,
                        0,
                        &self.hint8_act_scales.?,
                        0,
                        h8.bankView(h8.layers[li].qkv_bank),
                        .{
                            .{ .buf = &self.blk_q, .offset = 0 },
                            .{ .buf = &self.blk_k, .offset = 0 },
                            .{ .buf = &self.blk_v, .offset = 0 },
                            .{ .buf = &self.blk_q, .offset = 0 },
                        },
                        false,
                        @intCast(B),
                        true,
                        false,
                    );
                    if (overlap_ingest and li == 0) {
                        for (0..NL) |cli| {
                            const kv_off = cli * kv_layer_bytes;
                            hk.encodeHint8Stacked(
                                enc,
                                &self.hint8_act_buf.?,
                                self.hint8_ingest_act_off,
                                &self.hint8_act_scales.?,
                                self.hint8_ingest_scale_off,
                                h8.kvBankView(cli),
                                .{
                                    .{ .buf = &self.k_ctx_tmp, .offset = kv_off },
                                    .{ .buf = &self.v_ctx_tmp, .offset = kv_off },
                                    .{ .buf = &self.k_ctx_tmp, .offset = kv_off },
                                    .{ .buf = &self.k_ctx_tmp, .offset = kv_off },
                                },
                                false,
                                @intCast(ing_m),
                                true,
                                false,
                            );
                        }
                    }
                } else if (use_q8_blk and self.kernels.q8_0_gemm_fused3_8x32_f32 != null) {
                    const QL = self.blk_q8_layers[li];
                    self.kernels.encodeQ8_0GemmFused3_8x32(
                        enc,
                        &self.blk_conv_in,
                        0,
                        &self.blk_q8_packed.?,
                        QL.q_p,
                        &self.blk_q8_scales.?,
                        QL.q_s,
                        &self.blk_q8_packed.?,
                        QL.k_p,
                        &self.blk_q8_scales.?,
                        QL.k_s,
                        &self.blk_q8_packed.?,
                        QL.v_p,
                        &self.blk_q8_scales.?,
                        QL.v_s,
                        &self.blk_q,
                        0,
                        &self.blk_k,
                        0,
                        &self.blk_v,
                        0,
                        @intCast(B),
                        @intCast(H),
                        @intCast(Q),
                        @intCast(KV),
                        @intCast(KV),
                    );
                } else {
                    self.encodeLinearFused2Or3(
                        enc,
                        &self.blk_conv_in,
                        0,
                        L.q_proj_off,
                        L.k_proj_off,
                        L.v_proj_off,
                        &self.blk_q,
                        0,
                        &self.blk_k,
                        0,
                        &self.blk_v,
                        0,
                        @intCast(B),
                        @intCast(H),
                        @intCast(Q),
                        @intCast(KV),
                        @intCast(KV),
                    );
                }
                if (overlap_ingest and li == 0 and !use_h8_blk) {
                    for (0..NL) |cli| {
                        const CL = self.dw.layers[cli];
                        const kv_off = cli * kv_layer_bytes;
                        const c_rope_p = RopeParams{
                            .m = @intCast(ingest_m),
                            .num_heads = @intCast(dc.num_key_value_heads),
                            .head_dim = @intCast(dc.head_dim),
                            .start_pos = @intCast(ingest_start_pos),
                            .cache_cap = @intCast(self.layerCacheCap(cli)),
                            .write_to_cache = 1,
                            .rope_theta = dc.rope_theta,
                            .eps = dc.rms_norm_eps,
                        };
                        if (use_dyn_meta) {
                            enc.dispatchThreadgroupsFast(
                                &self.df_kernels.head_norm_rope_dyn,
                                .{ dc.num_key_value_heads, ingest_m, 1 },
                                .{ 128, 1, 1 },
                                &.{
                                    .{ .buffer = &self.k_ctx_tmp, .offset = kv_off, .index = 0 },
                                    .{ .buffer = &self.dw.buf, .offset = CL.k_norm_off, .index = 1 },
                                    .{ .buffer = &self.v_ctx_tmp, .offset = kv_off, .index = 2 },
                                    .{ .buffer = &self.k_caches[cli], .index = 3 },
                                    .{ .buffer = &self.v_caches[cli], .index = 4 },
                                    .{ .buffer = &self.step_meta_buf, .index = 6 },
                                },
                                &.{BytesBinding.fromValue(RopeParams, &c_rope_p, 5)},
                            );
                        } else {
                            enc.dispatchThreadgroupsFast(
                                &self.df_kernels.head_norm_rope,
                                .{ dc.num_key_value_heads, ingest_m, 1 },
                                .{ 128, 1, 1 },
                                &.{
                                    .{ .buffer = &self.k_ctx_tmp, .offset = kv_off, .index = 0 },
                                    .{ .buffer = &self.dw.buf, .offset = CL.k_norm_off, .index = 1 },
                                    .{ .buffer = &self.v_ctx_tmp, .offset = kv_off, .index = 2 },
                                    .{ .buffer = &self.k_caches[cli], .index = 3 },
                                    .{ .buffer = &self.v_caches[cli], .index = 4 },
                                },
                                &.{BytesBinding.fromValue(RopeParams, &c_rope_p, 5)},
                            );
                        }
                    }
                }
            }
            enc.memoryBarrier();

            // 2e. Q (out_m rows) and K (all B rows) head RMSNorm + RoPE concurrently
            const layer_cap: u32 = @intCast(self.layerCacheCap(li));
            const q_rope_p = RopeParams{
                .m = @intCast(out_m),
                .num_heads = @intCast(dc.num_attention_heads),
                .head_dim = @intCast(dc.head_dim),
                .start_pos = @intCast(eff_ctx_len),
                .cache_cap = layer_cap,
                .write_to_cache = 0,
                .rope_theta = dc.rope_theta,
                .eps = dc.rms_norm_eps,
            };
            const k_rope_p = RopeParams{
                .m = @intCast(B),
                .num_heads = @intCast(dc.num_key_value_heads),
                .head_dim = @intCast(dc.head_dim),
                .start_pos = @intCast(eff_ctx_len),
                .cache_cap = layer_cap,
                .write_to_cache = 0,
                .rope_theta = dc.rope_theta,
                .eps = dc.rms_norm_eps,
            };
            if (use_dyn_meta) {
                enc.dispatchThreadgroupsFast(
                    &self.df_kernels.head_norm_rope_dyn,
                    .{ dc.num_attention_heads, out_m, 1 },
                    .{ 128, 1, 1 },
                    &.{
                        .{ .buffer = &self.blk_q, .index = 0 },
                        .{ .buffer = &self.dw.buf, .offset = L.q_norm_off, .index = 1 },
                        .{ .buffer = &self.blk_v, .index = 2 },
                        .{ .buffer = &self.k_caches[li], .index = 3 },
                        .{ .buffer = &self.v_caches[li], .index = 4 },
                        .{ .buffer = &self.step_meta_buf, .index = 6 },
                    },
                    &.{BytesBinding.fromValue(RopeParams, &q_rope_p, 5)},
                );
                enc.dispatchThreadgroupsFast(
                    &self.df_kernels.head_norm_rope_dyn,
                    .{ dc.num_key_value_heads, B, 1 },
                    .{ 128, 1, 1 },
                    &.{
                        .{ .buffer = &self.blk_k, .index = 0 },
                        .{ .buffer = &self.dw.buf, .offset = L.k_norm_off, .index = 1 },
                        .{ .buffer = &self.blk_v, .index = 2 },
                        .{ .buffer = &self.k_caches[li], .index = 3 },
                        .{ .buffer = &self.v_caches[li], .index = 4 },
                        .{ .buffer = &self.step_meta_buf, .index = 6 },
                    },
                    &.{BytesBinding.fromValue(RopeParams, &k_rope_p, 5)},
                );
            } else {
                enc.dispatchThreadgroupsFast(
                    &self.df_kernels.head_norm_rope,
                    .{ dc.num_attention_heads, out_m, 1 },
                    .{ 128, 1, 1 },
                    &.{
                        .{ .buffer = &self.blk_q, .index = 0 },
                        .{ .buffer = &self.dw.buf, .offset = L.q_norm_off, .index = 1 },
                        .{ .buffer = &self.blk_v, .index = 2 },
                        .{ .buffer = &self.k_caches[li], .index = 3 },
                        .{ .buffer = &self.v_caches[li], .index = 4 },
                    },
                    &.{BytesBinding.fromValue(RopeParams, &q_rope_p, 5)},
                );
                enc.dispatchThreadgroupsFast(
                    &self.df_kernels.head_norm_rope,
                    .{ dc.num_key_value_heads, B, 1 },
                    .{ 128, 1, 1 },
                    &.{
                        .{ .buffer = &self.blk_k, .index = 0 },
                        .{ .buffer = &self.dw.buf, .offset = L.k_norm_off, .index = 1 },
                        .{ .buffer = &self.blk_v, .index = 2 },
                        .{ .buffer = &self.k_caches[li], .index = 3 },
                        .{ .buffer = &self.v_caches[li], .index = 4 },
                    },
                    &.{BytesBinding.fromValue(RopeParams, &k_rope_p, 5)},
                );
            }
            if (overlap_ingest and li == 0 and use_h8_blk) {
                for (0..NL) |cli| {
                    const CL = self.dw.layers[cli];
                    const kv_off = cli * kv_layer_bytes;
                    const c_rope_p = RopeParams{
                        .m = @intCast(ing_m),
                        .num_heads = @intCast(dc.num_key_value_heads),
                        .head_dim = @intCast(dc.head_dim),
                        .start_pos = @intCast(ingest_start_pos),
                        .cache_cap = @intCast(self.layerCacheCap(cli)),
                        .write_to_cache = 1,
                        .rope_theta = dc.rope_theta,
                        .eps = dc.rms_norm_eps,
                    };
                    if (use_dyn_meta) {
                        enc.dispatchThreadgroupsFast(
                            &self.df_kernels.head_norm_rope_dyn,
                            .{ dc.num_key_value_heads, ing_m, 1 },
                            .{ 128, 1, 1 },
                            &.{
                                .{ .buffer = &self.k_ctx_tmp, .offset = kv_off, .index = 0 },
                                .{ .buffer = &self.dw.buf, .offset = CL.k_norm_off, .index = 1 },
                                .{ .buffer = &self.v_ctx_tmp, .offset = kv_off, .index = 2 },
                                .{ .buffer = &self.k_caches[cli], .index = 3 },
                                .{ .buffer = &self.v_caches[cli], .index = 4 },
                                .{ .buffer = &self.step_meta_buf, .index = 6 },
                            },
                            &.{BytesBinding.fromValue(RopeParams, &c_rope_p, 5)},
                        );
                    } else {
                        enc.dispatchThreadgroupsFast(
                            &self.df_kernels.head_norm_rope,
                            .{ dc.num_key_value_heads, ing_m, 1 },
                            .{ 128, 1, 1 },
                            &.{
                                .{ .buffer = &self.k_ctx_tmp, .offset = kv_off, .index = 0 },
                                .{ .buffer = &self.dw.buf, .offset = CL.k_norm_off, .index = 1 },
                                .{ .buffer = &self.v_ctx_tmp, .offset = kv_off, .index = 2 },
                                .{ .buffer = &self.k_caches[cli], .index = 3 },
                                .{ .buffer = &self.v_caches[cli], .index = 4 },
                            },
                            &.{BytesBinding.fromValue(RopeParams, &c_rope_p, 5)},
                        );
                    }
                }
            }
            enc.memoryBarrier();

            // 2f. Non-causal sliding-window GQA FlashAttention
            const ctx_count = if (dc.is_sliding[li] and eff_ctx_len > dc.sliding_window)
                dc.sliding_window
            else
                eff_ctx_len;
            if (dc.head_dim == 128 and B <= 8 and ctx_count >= 128) {
                const n_splits = chooseDFlash2SdpaSplits(ctx_count);
                const sk_q_act: u32 = if (use_dyn_meta and li + 1 == NL) 0 else @intCast(out_m);
                const sk_p = SdpaSplitKParams{
                    .block_size = @intCast(B),
                    .q_active_m = sk_q_act,
                    .ctx_len = @intCast(eff_ctx_len),
                    .num_heads = @intCast(dc.num_attention_heads),
                    .num_kv_heads = @intCast(dc.num_key_value_heads),
                    .window_size = @intCast(dc.sliding_window),
                    .is_sliding = if (dc.is_sliding[li]) 1 else 0,
                    .cache_cap = layer_cap,
                    .num_splits = n_splits,
                };
                if (use_dyn_meta) {
                    enc.dispatchThreadgroupsFast(
                        &self.df_kernels.sdpa_hd128_splitk_dyn,
                        .{ dc.num_attention_heads, n_splits, 1 },
                        .{ 128, 1, 1 },
                        &.{
                            .{ .buffer = &self.blk_q, .index = 0 },
                            .{ .buffer = &self.k_caches[li], .index = 1 },
                            .{ .buffer = &self.v_caches[li], .index = 2 },
                            .{ .buffer = &self.blk_k, .index = 3 },
                            .{ .buffer = &self.blk_v, .index = 4 },
                            .{ .buffer = &self.blk_attn, .index = 5 },
                            .{ .buffer = &self.sdpa_partial_ml, .index = 6 },
                            .{ .buffer = &self.sdpa_partial_acc, .index = 7 },
                            .{ .buffer = &self.step_meta_buf, .index = 9 },
                        },
                        &.{BytesBinding.fromValue(SdpaSplitKParams, &sk_p, 8)},
                    );
                } else {
                    enc.dispatchThreadgroupsFast(
                        &self.df_kernels.sdpa_hd128_splitk,
                        .{ dc.num_attention_heads, n_splits, 1 },
                        .{ 128, 1, 1 },
                        &.{
                            .{ .buffer = &self.blk_q, .index = 0 },
                            .{ .buffer = &self.k_caches[li], .index = 1 },
                            .{ .buffer = &self.v_caches[li], .index = 2 },
                            .{ .buffer = &self.blk_k, .index = 3 },
                            .{ .buffer = &self.blk_v, .index = 4 },
                            .{ .buffer = &self.blk_attn, .index = 5 },
                            .{ .buffer = &self.sdpa_partial_ml, .index = 6 },
                            .{ .buffer = &self.sdpa_partial_acc, .index = 7 },
                        },
                        &.{BytesBinding.fromValue(SdpaSplitKParams, &sk_p, 8)},
                    );
                }
                if (n_splits > 1) {
                    enc.memoryBarrier();
                    if (use_dyn_meta and sk_q_act == 0) {
                        enc.dispatchThreadgroupsFast(
                            &self.df_kernels.sdpa_splitk_combine_dyn,
                            .{ dc.num_attention_heads, out_m, 1 },
                            .{ 128, 1, 1 },
                            &.{
                                .{ .buffer = &self.sdpa_partial_ml, .index = 0 },
                                .{ .buffer = &self.sdpa_partial_acc, .index = 1 },
                                .{ .buffer = &self.blk_attn, .index = 2 },
                                .{ .buffer = &self.step_meta_buf, .index = 4 },
                            },
                            &.{BytesBinding.fromValue(SdpaSplitKParams, &sk_p, 3)},
                        );
                    } else {
                        enc.dispatchThreadgroupsFast(
                            &self.df_kernels.sdpa_splitk_combine,
                            .{ dc.num_attention_heads, out_m, 1 },
                            .{ 128, 1, 1 },
                            &.{
                                .{ .buffer = &self.sdpa_partial_ml, .index = 0 },
                                .{ .buffer = &self.sdpa_partial_acc, .index = 1 },
                                .{ .buffer = &self.blk_attn, .index = 2 },
                            },
                            &.{BytesBinding.fromValue(SdpaSplitKParams, &sk_p, 3)},
                        );
                    }
                }
            } else {
                const sdpa_p = SdpaParams{
                    .block_size = @intCast(B),
                    .ctx_len = @intCast(eff_ctx_len),
                    .num_heads = @intCast(dc.num_attention_heads),
                    .num_kv_heads = @intCast(dc.num_key_value_heads),
                    .head_dim = @intCast(dc.head_dim),
                    .window_size = @intCast(dc.sliding_window),
                    .is_sliding = if (dc.is_sliding[li]) 1 else 0,
                    .cache_cap = layer_cap,
                };
                if (use_dyn_meta) {
                    enc.dispatchThreadgroupsFast(
                        &self.df_kernels.sdpa_dyn,
                        .{ dc.num_attention_heads, out_m, 1 },
                        .{ 128, 1, 1 },
                        &.{
                            .{ .buffer = &self.blk_q, .index = 0 },
                            .{ .buffer = &self.k_caches[li], .index = 1 },
                            .{ .buffer = &self.v_caches[li], .index = 2 },
                            .{ .buffer = &self.blk_k, .index = 3 },
                            .{ .buffer = &self.blk_v, .index = 4 },
                            .{ .buffer = &self.blk_attn, .index = 5 },
                            .{ .buffer = &self.step_meta_buf, .index = 7 },
                        },
                        &.{BytesBinding.fromValue(SdpaParams, &sdpa_p, 6)},
                    );
                } else {
                    enc.dispatchThreadgroupsFast(
                        &self.df_kernels.sdpa,
                        .{ dc.num_attention_heads, out_m, 1 },
                        .{ 128, 1, 1 },
                        &.{
                            .{ .buffer = &self.blk_q, .index = 0 },
                            .{ .buffer = &self.k_caches[li], .index = 1 },
                            .{ .buffer = &self.v_caches[li], .index = 2 },
                            .{ .buffer = &self.blk_k, .index = 3 },
                            .{ .buffer = &self.blk_v, .index = 4 },
                            .{ .buffer = &self.blk_attn, .index = 5 },
                        },
                        &.{BytesBinding.fromValue(SdpaParams, &sdpa_p, 6)},
                    );
                }
            }
            enc.memoryBarrier();

            // 2g. o_proj -> blk_sub_out
            if (use_h8_blk) {
                const h8 = &self.dw.hint8.?;
                const hk = &self.kernels.hint8.?;
                hk.encodePrepActAuto(enc, &self.blk_attn, 0, false, &self.hint8_act_buf.?, 0, &self.hint8_act_scales.?, 0, @intCast(out_m), @intCast(Q), true, h8.seed);
                enc.memoryBarrier();
                hk.encodeHint8Linear(enc, &self.hint8_act_buf.?, 0, &self.hint8_act_scales.?, 0, h8.matrixView(h8.layers[li].o_proj), &self.blk_sub_out, 0, false, @intCast(out_m), true, 0.0);
            } else if (use_q8_blk) {
                const QL = self.blk_q8_layers[li];
                self.kernels.encodeQ8_0Gemm8x32(enc, &self.blk_attn, 0, &self.blk_q8_packed.?, QL.o_p, &self.blk_q8_scales.?, QL.o_s, null, 0, &self.blk_sub_out, 0, @intCast(out_m), @intCast(H), @intCast(Q));
            } else {
                try self.kernels.encodeLinear(enc, &self.blk_attn, 0, &self.dw.buf, L.o_proj_off, null, 0, null, 0, &self.blk_sub_out, 0, @intCast(out_m), @intCast(H), @intCast(Q), 0.0);
            }
            enc.memoryBarrier();

            // 2h+2i. Fused attention_conv.finish + residual + post_norm!
            const attn_fin_norm_p = DynConvFinishNormParams{
                .m = @intCast(out_m),
                .hidden = @intCast(H),
                .group_size = @intCast(dc.conv_group_size),
                .kernel_size = @intCast(dc.conv_kernel_size),
                .eps = dc.rms_norm_eps,
            };
            enc.dispatchThreadgroupsFast(
                &self.df_kernels.dyn_conv_finish_rmsnorm,
                .{ out_m, 1, 1 },
                .{ 256, 1, 1 },
                &.{
                    .{ .buffer = &self.blk_sub_out, .index = 0 },
                    .{ .buffer = &self.blk_conv_delta, .index = 1 },
                    .{ .buffer = &self.dw.buf, .offset = L.attn_conv_base_off, .index = 2 },
                    .{ .buffer = cur_h, .index = 3 },
                    .{ .buffer = &self.dw.buf, .offset = L.post_norm_off, .index = 4 },
                    .{ .buffer = alt_h, .index = 5 },
                    .{ .buffer = &self.blk_norm, .index = 6 },
                },
                &.{BytesBinding.fromValue(DynConvFinishNormParams, &attn_fin_norm_p, 7)},
            );
            std.mem.swap(*const Buffer, &cur_h, &alt_h);
            enc.memoryBarrier();

            // 2j. mlp_conv.kernel_projection(norm_h) -> blk_conv_delta
            try self.kernels.encodeLinear(
                enc,
                &self.blk_norm,
                0,
                &self.dw.buf,
                L.mlp_conv_proj_off,
                null,
                0,
                null,
                0,
                &self.blk_conv_delta,
                0,
                @intCast(out_m),
                @intCast(CPROJ),
                @intCast(H),
                0.0,
            );
            enc.memoryBarrier();

            // 2k+2l. Fused mlp_conv.prepare + FWHT-256 Dual-FP16 -> gate_up_bank!
            if (use_h8_fused and out_m == 8) {
                const h8 = &self.dw.hint8.?;
                const hk = &self.kernels.hint8.?;
                const nb_h: u32 = @intCast(H / 256);
                const sg_per_tg: u32 = @min(@as(u32, @intCast(out_m)), 4);
                const cp_p = DynConvPrepHint8Params{
                    .m = @intCast(out_m),
                    .hidden = @intCast(H),
                    .group_size = @intCast(dc.conv_group_size),
                    .kernel_size = @intCast(dc.conv_kernel_size),
                    .block_stride = @intCast(B),
                    .num_blocks = nb_h,
                    .seed = h8.seed,
                    .out_mode = 0, // Dual-FP16
                };
                enc.dispatchThreadgroupsFast(
                    &self.df_kernels.grouped_dyn_conv_prep_hint8,
                    .{ nb_h, (@as(u32, @intCast(out_m)) + sg_per_tg - 1) / sg_per_tg, 1 },
                    .{ sg_per_tg * 32, 1, 1 },
                    &.{
                        .{ .buffer = &self.blk_norm, .index = 0 },
                        .{ .buffer = &self.blk_conv_delta, .index = 1 },
                        .{ .buffer = &self.dw.buf, .offset = L.mlp_conv_base_off, .index = 2 },
                        .{ .buffer = &self.hint8_act_buf.?, .index = 3 },
                    },
                    &.{BytesBinding.fromValue(DynConvPrepHint8Params, &cp_p, 4)},
                );
                enc.memoryBarrier();
                hk.encodeHint8Stacked(
                    enc,
                    &self.hint8_act_buf.?,
                    0,
                    &self.hint8_act_scales.?,
                    0,
                    h8.bankView(h8.layers[li].gate_up_bank),
                    .{
                        .{ .buf = &self.blk_gate, .offset = 0 },
                        .{ .buf = &self.blk_up, .offset = 0 },
                        .{ .buf = &self.blk_gate, .offset = 0 },
                        .{ .buf = &self.blk_gate, .offset = 0 },
                    },
                    false,
                    @intCast(out_m),
                    true,
                    false,
                );
            } else {
                const mlp_prep_p = DynConvParams{
                    .m = @intCast(out_m),
                    .hidden = @intCast(H),
                    .group_size = @intCast(dc.conv_group_size),
                    .kernel_size = @intCast(dc.conv_kernel_size),
                    .side = 0,
                    .add_residual = 0,
                };
                enc.dispatchThreadsFast(
                    &self.df_kernels.grouped_dyn_conv,
                    .{ H, out_m, 1 },
                    .{ @min(@as(u64, 256), H), 1, 1 },
                    &.{
                        .{ .buffer = &self.blk_norm, .index = 0 },
                        .{ .buffer = &self.blk_conv_delta, .index = 1 },
                        .{ .buffer = &self.dw.buf, .offset = L.mlp_conv_base_off, .index = 2 },
                        .{ .buffer = cur_h, .index = 3 },
                        .{ .buffer = &self.blk_conv_in, .index = 4 },
                    },
                    &.{BytesBinding.fromValue(DynConvParams, &mlp_prep_p, 5)},
                );
                enc.memoryBarrier();

                if (use_h8_blk) {
                    const h8 = &self.dw.hint8.?;
                    const hk = &self.kernels.hint8.?;
                    hk.encodePrepActAuto(enc, &self.blk_conv_in, 0, false, &self.hint8_act_buf.?, 0, &self.hint8_act_scales.?, 0, @intCast(out_m), @intCast(H), true, h8.seed);
                    enc.memoryBarrier();
                    hk.encodeHint8Stacked(
                        enc,
                        &self.hint8_act_buf.?,
                        0,
                        &self.hint8_act_scales.?,
                        0,
                        h8.bankView(h8.layers[li].gate_up_bank),
                        .{
                            .{ .buf = &self.blk_gate, .offset = 0 },
                            .{ .buf = &self.blk_up, .offset = 0 },
                            .{ .buf = &self.blk_gate, .offset = 0 },
                            .{ .buf = &self.blk_gate, .offset = 0 },
                        },
                        false,
                        @intCast(out_m),
                        true,
                        false,
                    );
                } else if (use_q8_blk and self.kernels.q8_0_gemm_fused3_8x32_f32 != null) {
                    const QL = self.blk_q8_layers[li];
                    self.kernels.encodeQ8_0GemmFused3_8x32(
                        enc,
                        &self.blk_conv_in,
                        0,
                        &self.blk_q8_packed.?,
                        QL.gate_p,
                        &self.blk_q8_scales.?,
                        QL.gate_s,
                        &self.blk_q8_packed.?,
                        QL.up_p,
                        &self.blk_q8_scales.?,
                        QL.up_s,
                        &self.blk_q8_packed.?,
                        QL.gate_p,
                        &self.blk_q8_scales.?,
                        QL.gate_s,
                        &self.blk_gate,
                        0,
                        &self.blk_up,
                        0,
                        &self.blk_gate,
                        0,
                        @intCast(out_m),
                        @intCast(H),
                        @intCast(I),
                        @intCast(I),
                        0,
                    );
                } else {
                    self.encodeLinearFused2Or3(
                        enc,
                        &self.blk_conv_in,
                        0,
                        L.gate_proj_off,
                        L.up_proj_off,
                        L.gate_proj_off,
                        &self.blk_gate,
                        0,
                        &self.blk_up,
                        0,
                        &self.blk_gate,
                        0,
                        @intCast(out_m),
                        @intCast(H),
                        @intCast(I),
                        @intCast(I),
                        0,
                    );
                }
            }
            enc.memoryBarrier();

            // 2m. Fused SwiGLU + FWHT-256 Dual-FP16 -> down_proj!
            if (use_h8_fused and (I % 256 == 0) and out_m == 8) {
                const h8 = &self.dw.hint8.?;
                const hk = &self.kernels.hint8.?;
                const nb_i: u32 = @intCast(I / 256);
                const sg_per_tg: u32 = @min(@as(u32, @intCast(out_m)), 4);
                const sw_h8_p = SwiGluHint8Params{
                    .m = @intCast(out_m),
                    .k = @intCast(I),
                    .num_blocks = nb_i,
                    .seed = h8.seed,
                    .out_mode = 0, // Dual-FP16
                };
                enc.dispatchThreadgroupsFast(
                    &self.df_kernels.swiglu_hint8,
                    .{ nb_i, (@as(u32, @intCast(out_m)) + sg_per_tg - 1) / sg_per_tg, 1 },
                    .{ sg_per_tg * 32, 1, 1 },
                    &.{
                        .{ .buffer = &self.blk_gate, .index = 0 },
                        .{ .buffer = &self.blk_up, .index = 1 },
                        .{ .buffer = &self.hint8_act_buf.?, .index = 2 },
                    },
                    &.{BytesBinding.fromValue(SwiGluHint8Params, &sw_h8_p, 3)},
                );
                enc.memoryBarrier();
                hk.encodeHint8Linear(enc, &self.hint8_act_buf.?, 0, &self.hint8_act_scales.?, 0, h8.matrixView(h8.layers[li].down_proj), &self.blk_sub_out, 0, false, @intCast(out_m), true, 0.0);
            } else {
                const sw_count: u64 = @as(u64, out_m) * I;
                const sw_p = kernels_mod.ElemParams{ .count = @intCast(sw_count) };
                enc.dispatchThreadsFast(
                    &self.kernels.dspark_swiglu,
                    .{ sw_count, 1, 1 },
                    .{ 256, 1, 1 },
                    &.{
                        .{ .buffer = &self.blk_gate, .index = 0 },
                        .{ .buffer = &self.blk_up, .index = 1 },
                        .{ .buffer = &self.blk_gate, .index = 2 },
                    },
                    &.{BytesBinding.fromValue(kernels_mod.ElemParams, &sw_p, 3)},
                );
                enc.memoryBarrier();

                if (use_h8_blk) {
                    const h8 = &self.dw.hint8.?;
                    const hk = &self.kernels.hint8.?;
                    hk.encodePrepActAuto(enc, &self.blk_gate, 0, false, &self.hint8_act_buf.?, 0, &self.hint8_act_scales.?, 0, @intCast(out_m), @intCast(I), true, h8.seed);
                    enc.memoryBarrier();
                    hk.encodeHint8Linear(enc, &self.hint8_act_buf.?, 0, &self.hint8_act_scales.?, 0, h8.matrixView(h8.layers[li].down_proj), &self.blk_sub_out, 0, false, @intCast(out_m), true, 0.0);
                } else if (use_q8_blk) {
                    const QL = self.blk_q8_layers[li];
                    self.kernels.encodeQ8_0Gemm8x32(enc, &self.blk_gate, 0, &self.blk_q8_packed.?, QL.down_p, &self.blk_q8_scales.?, QL.down_s, null, 0, &self.blk_sub_out, 0, @intCast(out_m), @intCast(H), @intCast(I));
                } else {
                    try self.kernels.encodeLinear(enc, &self.blk_gate, 0, &self.dw.buf, L.down_proj_off, null, 0, null, 0, &self.blk_sub_out, 0, @intCast(out_m), @intCast(H), @intCast(I), 0.0);
                }
            }
            enc.memoryBarrier();

            // 2n. Fused mlp_conv.finish + residual + next layer's in_norm (or final norm)!
            const next_norm_off = if (li + 1 < NL) self.dw.layers[li + 1].in_norm_off else self.dw.norm_off;
            const next_norm_buf: *const Buffer = if (li + 1 < NL) &self.blk_norm else &self.blk_rows;
            const mlp_fin_norm_p = DynConvFinishNormParams{
                .m = @intCast(out_m),
                .hidden = @intCast(H),
                .group_size = @intCast(dc.conv_group_size),
                .kernel_size = @intCast(dc.conv_kernel_size),
                .eps = dc.rms_norm_eps,
            };
            enc.dispatchThreadgroupsFast(
                &self.df_kernels.dyn_conv_finish_rmsnorm,
                .{ out_m, 1, 1 },
                .{ 256, 1, 1 },
                &.{
                    .{ .buffer = &self.blk_sub_out, .index = 0 },
                    .{ .buffer = &self.blk_conv_delta, .index = 1 },
                    .{ .buffer = &self.dw.buf, .offset = L.mlp_conv_base_off, .index = 2 },
                    .{ .buffer = cur_h, .index = 3 },
                    .{ .buffer = &self.dw.buf, .offset = next_norm_off, .index = 4 },
                    .{ .buffer = alt_h, .index = 5 },
                    .{ .buffer = next_norm_buf, .index = 6 },
                },
                &.{BytesBinding.fromValue(DynConvFinishNormParams, &mlp_fin_norm_p, 7)},
            );
            std.mem.swap(*const Buffer, &cur_h, &alt_h);
            enc.memoryBarrier();
        }

        // 3+4. Parallel lm_head Top-K || candidate_selector.hidden_projection concurrently!
        const first_draft_off: u64 = H * 4;
        const num_tgs: u32 = @intCast((V_unpad + 63) / 64);
        const topk_p = UnembedTopKParams{
            .m = @intCast(n_draft),
            .vocab_size = @intCast(V_unpad),
            .k = @intCast(H),
            .num_tgs_per_row = num_tgs,
            .top_k = @intCast(TK),
        };
        const use_h8_unembed = (self.weights.hint8 != null and self.kernels.hint8 != null and
            self.weights.hint8.?.isPerChannel() and self.kernels.hint8.?.lm_head_topk_hint8_pc_dualfp16 != null);

        if (use_q2_screen) {
            const th8 = &self.weights.hint8.?;
            const u_view = th8.matrixView(th8.unembed, &self.weights.trunk_buf, self.weights.shard_bufs);
            if (H % 256 == 0) {
                const nb_h: u32 = @intCast(H / 256);
                const sg_per_tg: u32 = @min(@as(u32, @intCast(lm_m)), 4);
                const fw_p = FwhtDualOutParams{
                    .m = @intCast(lm_m),
                    .k = @intCast(H),
                    .num_blocks = nb_h,
                    .seed = th8.seed,
                };
                enc.dispatchThreadgroupsFast(
                    &self.df_kernels.fwht256_f32_and_f16,
                    .{ nb_h, (@as(u32, @intCast(lm_m)) + sg_per_tg - 1) / sg_per_tg, 1 },
                    .{ sg_per_tg * 32, 1, 1 },
                    &.{
                        .{ .buffer = &self.blk_rows, .offset = first_draft_off, .index = 0 },
                        .{ .buffer = &self.hint8_act_buf.?, .offset = 0, .index = 1 },
                        .{ .buffer = &self.hint8_act_buf.?, .offset = self.hint8_ingest_act_off, .index = 2 },
                    },
                    &.{BytesBinding.fromValue(FwhtDualOutParams, &fw_p, 3)},
                );
            } else {
                const hk = &self.kernels.hint8.?;
                hk.encodeRotateToF32(enc, &self.blk_rows, first_draft_off, false, &self.hint8_act_buf.?, 0, @intCast(lm_m), @intCast(H), th8.seed);
                hk.encodeRotateToF16(enc, &self.blk_rows, first_draft_off, false, &self.hint8_act_buf.?, self.hint8_ingest_act_off, @intCast(lm_m), @intCast(H), th8.seed);
            }
            try self.kernels.encodeLinear(
                enc,
                &self.blk_rows,
                first_draft_off,
                &self.dw.buf,
                self.dw.sel_hidden_proj_off,
                null,
                0,
                null,
                0,
                &self.sel_h_proj,
                0,
                @intCast(lm_m),
                @intCast(R),
                @intCast(H),
                0.0,
            );
            enc.memoryBarrier();

            const num_tgs_q2: u32 = @intCast((V_unpad + 31) / 32);
            const stage1_k: u32 = 4;
            const q2_s1_p = Q2TopKStage1Params{
                .m = @intCast(lm_m),
                .vocab_size = @intCast(V_unpad),
                .k = @intCast(H),
                .groups = @intCast(H / 64),
                .num_tgs_per_row = num_tgs_q2,
                .stage1_k = stage1_k,
            };
            if (use_dyn_meta and self.df_kernels.unembed_q2g64_topk_stage1_dyn != null) {
                enc.dispatchThreadgroupsFast(
                    &self.df_kernels.unembed_q2g64_topk_stage1_dyn.?,
                    .{ num_tgs_q2, 1, 1 },
                    .{ 128, 1, 1 },
                    &.{
                        .{ .buffer = &self.hint8_act_buf.?, .offset = self.hint8_ingest_act_off, .index = 0 },
                        .{ .buffer = &self.unembed_q2_w.?, .index = 1 },
                        .{ .buffer = &self.unembed_q2_sb.?, .index = 2 },
                        .{ .buffer = &self.topk_p_vals, .index = 3 },
                        .{ .buffer = &self.topk_p_ids, .index = 4 },
                        .{ .buffer = &self.step_meta_buf, .index = 6 },
                    },
                    &.{BytesBinding.fromValue(Q2TopKStage1Params, &q2_s1_p, 5)},
                );
            } else {
                enc.dispatchThreadgroupsFast(
                    &self.df_kernels.unembed_q2g64_topk_stage1.?,
                    .{ num_tgs_q2, 1, 1 },
                    .{ 128, 1, 1 },
                    &.{
                        .{ .buffer = &self.hint8_act_buf.?, .offset = self.hint8_ingest_act_off, .index = 0 },
                        .{ .buffer = &self.unembed_q2_w.?, .index = 1 },
                        .{ .buffer = &self.unembed_q2_sb.?, .index = 2 },
                        .{ .buffer = &self.topk_p_vals, .index = 3 },
                        .{ .buffer = &self.topk_p_ids, .index = 4 },
                    },
                    &.{BytesBinding.fromValue(Q2TopKStage1Params, &q2_s1_p, 5)},
                );
            }
            enc.memoryBarrier();

            const cand_k: u32 = @intCast(@min(@as(usize, 64), V_unpad));
            const s2_p = TopKStage2K64Params{
                .m = @intCast(lm_m),
                .total_partials = num_tgs_q2 * stage1_k,
                .out_k = cand_k,
            };
            if (use_dyn_meta) {
                enc.dispatchThreadgroupsFast(
                    &self.df_kernels.unembed_topk_stage2_k64_dyn,
                    .{ lm_m, 1, 1 },
                    .{ 256, 1, 1 },
                    &.{
                        .{ .buffer = &self.topk_p_vals, .index = 0 },
                        .{ .buffer = &self.topk_p_ids, .index = 1 },
                        .{ .buffer = &self.cand_ids_64, .index = 2 },
                        .{ .buffer = &self.step_meta_buf, .index = 4 },
                    },
                    &.{BytesBinding.fromValue(TopKStage2K64Params, &s2_p, 3)},
                );
            } else {
                enc.dispatchThreadgroupsFast(
                    &self.df_kernels.unembed_topk_stage2_k64,
                    .{ lm_m, 1, 1 },
                    .{ 256, 1, 1 },
                    &.{
                        .{ .buffer = &self.topk_p_vals, .index = 0 },
                        .{ .buffer = &self.topk_p_ids, .index = 1 },
                        .{ .buffer = &self.cand_ids_64, .index = 2 },
                    },
                    &.{BytesBinding.fromValue(TopKStage2K64Params, &s2_p, 3)},
                );
            }
            enc.memoryBarrier();

            const rs_p = I8RescoreTopKParams{
                .rows = @intCast(lm_m),
                .k_dim = @intCast(H),
                .cand_k = cand_k,
                .out_k = @intCast(TK),
                .vocab_size = @intCast(V_unpad),
            };
            if (use_dyn_meta) {
                enc.dispatchThreadgroupsFast(
                    &self.df_kernels.i8_rescore_topk_fused_f32_dyn,
                    .{ lm_m, 1, 1 },
                    .{ 512, 1, 1 },
                    &.{
                        .{ .buffer = &self.hint8_act_buf.?, .index = 0 },
                        .{ .buffer = u_view.weights, .offset = u_view.weights_off, .index = 1 },
                        .{ .buffer = u_view.scales, .offset = u_view.scales_off, .index = 2 },
                        .{ .buffer = &self.cand_ids_64, .index = 3 },
                        .{ .buffer = &self.cand_ids, .index = 4 },
                        .{ .buffer = &self.cand_vals, .index = 5 },
                        .{ .buffer = &self.step_meta_buf, .index = 7 },
                    },
                    &.{BytesBinding.fromValue(I8RescoreTopKParams, &rs_p, 6)},
                );
            } else {
                enc.dispatchThreadgroupsFast(
                    &self.df_kernels.i8_rescore_topk_fused_f32,
                    .{ lm_m, 1, 1 },
                    .{ 512, 1, 1 },
                    &.{
                        .{ .buffer = &self.hint8_act_buf.?, .index = 0 },
                        .{ .buffer = u_view.weights, .offset = u_view.weights_off, .index = 1 },
                        .{ .buffer = u_view.scales, .offset = u_view.scales_off, .index = 2 },
                        .{ .buffer = &self.cand_ids_64, .index = 3 },
                        .{ .buffer = &self.cand_ids, .index = 4 },
                        .{ .buffer = &self.cand_vals, .index = 5 },
                    },
                    &.{BytesBinding.fromValue(I8RescoreTopKParams, &rs_p, 6)},
                );
            }
            enc.memoryBarrier();
        } else {
            if (use_h8_unembed) {
                const th8 = &self.weights.hint8.?;
                const hk = &self.kernels.hint8.?;
                const u_view = th8.matrixView(th8.unembed, &self.weights.trunk_buf, self.weights.shard_bufs);
                hk.encodeRotateToDualFp16(enc, &self.blk_rows, first_draft_off, false, &self.hint8_act_buf.?, 0, @intCast(n_draft), @intCast(H), th8.seed);
                try self.kernels.encodeLinear(
                    enc,
                    &self.blk_rows,
                    first_draft_off,
                    &self.dw.buf,
                    self.dw.sel_hidden_proj_off,
                    null,
                    0,
                    null,
                    0,
                    &self.sel_h_proj,
                    0,
                    @intCast(n_draft),
                    @intCast(R),
                    @intCast(H),
                    0.0,
                );
                enc.memoryBarrier();
                hk.encodeHint8LmHeadTopKStage1(enc, &self.hint8_act_buf.?, 0, u_view, &self.topk_p_vals, 0, &self.topk_p_ids, 0, @intCast(n_draft), @intCast(TK), true);
            } else {
                if (self.unembed_q8_packed != null and self.unembed_q8_scales != null) {
                    enc.dispatchThreadgroupsFast(
                        &self.df_kernels.unembed_topk_q8_0_stage1,
                        .{ num_tgs, 1, 1 },
                        .{ 128, 1, 1 },
                        &.{
                            .{ .buffer = &self.blk_rows, .offset = first_draft_off, .index = 0 },
                            .{ .buffer = &self.unembed_q8_packed.?, .index = 1 },
                            .{ .buffer = &self.unembed_q8_scales.?, .index = 2 },
                            .{ .buffer = &self.topk_p_vals, .index = 3 },
                            .{ .buffer = &self.topk_p_ids, .index = 4 },
                        },
                        &.{BytesBinding.fromValue(UnembedTopKParams, &topk_p, 5)},
                    );
                } else {
                    enc.dispatchThreadgroupsFast(
                        &self.df_kernels.unembed_topk_bf16_stage1,
                        .{ num_tgs, 1, 1 },
                        .{ 128, 1, 1 },
                        &.{
                            .{ .buffer = &self.blk_rows, .offset = first_draft_off, .index = 0 },
                            .{ .buffer = &self.weights.trunk_buf, .offset = self.weights.unembed_off, .index = 1 },
                            .{ .buffer = &self.topk_p_vals, .index = 2 },
                            .{ .buffer = &self.topk_p_ids, .index = 3 },
                        },
                        &.{BytesBinding.fromValue(UnembedTopKParams, &topk_p, 4)},
                    );
                }
                try self.kernels.encodeLinear(
                    enc,
                    &self.blk_rows,
                    first_draft_off,
                    &self.dw.buf,
                    self.dw.sel_hidden_proj_off,
                    null,
                    0,
                    null,
                    0,
                    &self.sel_h_proj,
                    0,
                    @intCast(n_draft),
                    @intCast(R),
                    @intCast(H),
                    0.0,
                );
            }
            enc.memoryBarrier();

            enc.dispatchThreadgroupsFast(
                &self.df_kernels.unembed_topk_stage2,
                .{ n_draft, 1, 1 },
                .{ 256, 1, 1 },
                &.{
                    .{ .buffer = &self.topk_p_vals, .index = 0 },
                    .{ .buffer = &self.topk_p_ids, .index = 1 },
                    .{ .buffer = &self.cand_vals, .index = 2 },
                    .{ .buffer = &self.cand_ids, .index = 3 },
                },
                &.{BytesBinding.fromValue(UnembedTopKParams, &topk_p, 4)},
            );
            enc.memoryBarrier();
        }

        // 6. Single-TG GPU-resident Bilinear CandidateSelector (greedy or stochastic sparse dist)
        const use_i8_cb = (self.dw.sel_pred_i8 != null and self.dw.sel_pred_scales != null and
            self.dw.sel_succ_i8 != null and self.dw.sel_succ_scales != null);
        if (stoch_sampling) |samp_cfg| {
            var sp = StochSelectorParams{
                .n_draft = @intCast(n_draft),
                .top_k = @intCast(TK),
                .rank = @intCast(R),
                .softcap = dc.final_logit_softcapping,
                .softcap_before = if (dc.softcap_before_correction) 1 else 0,
                .top_k_filter = if (samp_cfg.top_k) |tkf| @intCast(@min(tkf, TK)) else 0,
                .inv_temp = 1.0 / samp_cfg.temperature,
                .top_p = samp_cfg.top_p,
                .min_p = samp_cfg.min_p,
            };
            if (stoch_rand_u) |ru| sp.rand_u = ru;
            if (use_dyn_meta) {
                if (use_i8_cb) {
                    enc.dispatchThreadgroupsFast(
                        &self.df_kernels.candidate_select_stoch_i8_dyn,
                        .{ 1, 1, 1 },
                        .{ 256, 1, 1 },
                        &.{
                            .{ .buffer = &self.sel_h_proj, .index = 0 },
                            .{ .buffer = &self.cand_ids, .index = 1 },
                            .{ .buffer = &self.cand_vals, .index = 2 },
                            .{ .buffer = &self.dw.sel_pred_i8.?, .offset = self.dw.sel_pred_i8_off, .index = 3 },
                            .{ .buffer = &self.dw.sel_pred_scales.?, .offset = self.dw.sel_pred_scales_off, .index = 4 },
                            .{ .buffer = &self.dw.sel_succ_i8.?, .offset = self.dw.sel_succ_i8_off, .index = 5 },
                            .{ .buffer = &self.dw.sel_succ_scales.?, .offset = self.dw.sel_succ_scales_off, .index = 6 },
                            .{ .buffer = &self.draft_toks_buf, .index = 7 },
                            .{ .buffer = &self.draft_dist_ids_buf, .index = 8 },
                            .{ .buffer = &self.draft_dist_probs_buf, .index = 9 },
                            .{ .buffer = &self.step_meta_buf, .index = 11 },
                        },
                        &.{BytesBinding.fromValue(StochSelectorParams, &sp, 10)},
                    );
                } else {
                    enc.dispatchThreadgroupsFast(
                        &self.df_kernels.candidate_select_stoch_dyn,
                        .{ 1, 1, 1 },
                        .{ 256, 1, 1 },
                        &.{
                            .{ .buffer = &self.sel_h_proj, .index = 0 },
                            .{ .buffer = &self.cand_ids, .index = 1 },
                            .{ .buffer = &self.cand_vals, .index = 2 },
                            .{ .buffer = &self.dw.buf, .offset = self.dw.sel_pred_cb_off, .index = 3 },
                            .{ .buffer = &self.dw.buf, .offset = self.dw.sel_succ_cb_off, .index = 4 },
                            .{ .buffer = &self.draft_toks_buf, .index = 5 },
                            .{ .buffer = &self.draft_dist_ids_buf, .index = 6 },
                            .{ .buffer = &self.draft_dist_probs_buf, .index = 7 },
                            .{ .buffer = &self.step_meta_buf, .index = 9 },
                        },
                        &.{BytesBinding.fromValue(StochSelectorParams, &sp, 8)},
                    );
                }
            } else if (use_i8_cb) {
                enc.dispatchThreadgroupsFast(
                    &self.df_kernels.candidate_select_stoch_i8,
                    .{ 1, 1, 1 },
                    .{ 256, 1, 1 },
                    &.{
                        .{ .buffer = &self.sel_h_proj, .index = 0 },
                        .{ .buffer = &self.cand_ids, .index = 1 },
                        .{ .buffer = &self.cand_vals, .index = 2 },
                        .{ .buffer = &self.dw.sel_pred_i8.?, .offset = self.dw.sel_pred_i8_off, .index = 3 },
                        .{ .buffer = &self.dw.sel_pred_scales.?, .offset = self.dw.sel_pred_scales_off, .index = 4 },
                        .{ .buffer = &self.dw.sel_succ_i8.?, .offset = self.dw.sel_succ_i8_off, .index = 5 },
                        .{ .buffer = &self.dw.sel_succ_scales.?, .offset = self.dw.sel_succ_scales_off, .index = 6 },
                        .{ .buffer = &self.draft_toks_buf, .index = 7 },
                        .{ .buffer = &self.draft_dist_ids_buf, .index = 8 },
                        .{ .buffer = &self.draft_dist_probs_buf, .index = 9 },
                    },
                    &.{BytesBinding.fromValue(StochSelectorParams, &sp, 10)},
                );
            } else {
                enc.dispatchThreadgroupsFast(
                    &self.df_kernels.candidate_select_stoch,
                    .{ 1, 1, 1 },
                    .{ 256, 1, 1 },
                    &.{
                        .{ .buffer = &self.sel_h_proj, .index = 0 },
                        .{ .buffer = &self.cand_ids, .index = 1 },
                        .{ .buffer = &self.cand_vals, .index = 2 },
                        .{ .buffer = &self.dw.buf, .offset = self.dw.sel_pred_cb_off, .index = 3 },
                        .{ .buffer = &self.dw.buf, .offset = self.dw.sel_succ_cb_off, .index = 4 },
                        .{ .buffer = &self.draft_toks_buf, .index = 5 },
                        .{ .buffer = &self.draft_dist_ids_buf, .index = 6 },
                        .{ .buffer = &self.draft_dist_probs_buf, .index = 7 },
                    },
                    &.{BytesBinding.fromValue(StochSelectorParams, &sp, 8)},
                );
            }
        } else {
            const sel_p = SelectorParams{
                .n_draft = @intCast(lm_m),
                .top_k = @intCast(TK),
                .rank = @intCast(R),
                .use_viterbi = self.use_viterbi,
                .softcap = dc.final_logit_softcapping,
                .softcap_before = if (dc.softcap_before_correction) 1 else 0,
            };
            if (use_dyn_meta and use_i8_cb) {
                enc.dispatchThreadgroupsFast(
                    &self.df_kernels.candidate_select_i8_dyn,
                    .{ 1, 1, 1 },
                    .{ 256, 1, 1 },
                    &.{
                        .{ .buffer = &self.sel_h_proj, .index = 0 },
                        .{ .buffer = &self.cand_ids, .index = 1 },
                        .{ .buffer = &self.cand_vals, .index = 2 },
                        .{ .buffer = &self.dw.sel_pred_i8.?, .offset = self.dw.sel_pred_i8_off, .index = 3 },
                        .{ .buffer = &self.dw.sel_pred_scales.?, .offset = self.dw.sel_pred_scales_off, .index = 4 },
                        .{ .buffer = &self.dw.sel_succ_i8.?, .offset = self.dw.sel_succ_i8_off, .index = 5 },
                        .{ .buffer = &self.dw.sel_succ_scales.?, .offset = self.dw.sel_succ_scales_off, .index = 6 },
                        .{ .buffer = &self.draft_toks_buf, .index = 7 },
                        .{ .buffer = &self.step_meta_buf, .index = 9 },
                    },
                    &.{BytesBinding.fromValue(SelectorParams, &sel_p, 8)},
                );
            } else if (use_i8_cb) {
                enc.dispatchThreadgroupsFast(
                    &self.df_kernels.candidate_select_i8,
                    .{ 1, 1, 1 },
                    .{ 256, 1, 1 },
                    &.{
                        .{ .buffer = &self.sel_h_proj, .index = 0 },
                        .{ .buffer = &self.cand_ids, .index = 1 },
                        .{ .buffer = &self.cand_vals, .index = 2 },
                        .{ .buffer = &self.dw.sel_pred_i8.?, .offset = self.dw.sel_pred_i8_off, .index = 3 },
                        .{ .buffer = &self.dw.sel_pred_scales.?, .offset = self.dw.sel_pred_scales_off, .index = 4 },
                        .{ .buffer = &self.dw.sel_succ_i8.?, .offset = self.dw.sel_succ_i8_off, .index = 5 },
                        .{ .buffer = &self.dw.sel_succ_scales.?, .offset = self.dw.sel_succ_scales_off, .index = 6 },
                        .{ .buffer = &self.draft_toks_buf, .index = 7 },
                    },
                    &.{BytesBinding.fromValue(SelectorParams, &sel_p, 8)},
                );
            } else {
                enc.dispatchThreadgroupsFast(
                    &self.df_kernels.candidate_select,
                    .{ 1, 1, 1 },
                    .{ 256, 1, 1 },
                    &.{
                        .{ .buffer = &self.sel_h_proj, .index = 0 },
                        .{ .buffer = &self.cand_ids, .index = 1 },
                        .{ .buffer = &self.cand_vals, .index = 2 },
                        .{ .buffer = &self.dw.buf, .offset = self.dw.sel_pred_cb_off, .index = 3 },
                        .{ .buffer = &self.dw.buf, .offset = self.dw.sel_succ_cb_off, .index = 4 },
                        .{ .buffer = &self.draft_toks_buf, .index = 5 },
                    },
                    &.{BytesBinding.fromValue(SelectorParams, &sel_p, 6)},
                );
            }
        }
    }

    fn draftBlockInternal(
        self: *DFlash2Session,
        anchor_tok: u32,
        out_tokens: []u32,
        taps_buf: ?*const Buffer,
        tap_m_stride: usize,
        tap_row_offset: usize,
        ingest_m: usize,
        ingest_start_pos: usize,
        stoch: ?StochasticDraftReq,
    ) !usize {
        const dc = self.cfg;
        const B = dc.block_size;
        const max_draft = B - 1;
        const n_draft = @min(out_tokens.len, max_draft);
        const has_ingest = (taps_buf != null and ingest_m > 0);
        const eff_ctx_len = if (has_ingest) ingest_start_pos + ingest_m else self.ctx_len;
        if (n_draft == 0 or eff_ctx_len == 0) {
            if (has_ingest) {
                try self.ensureKvCap(eff_ctx_len);
                var cmd_i = try self.device.beginCommandBuffer();
                defer cmd_i.deinit();
                var enc_i = try cmd_i.beginComputeEncoderConcurrent();
                try self.encodeIngestTapsRowOff(&enc_i, taps_buf.?, tap_m_stride, tap_row_offset, ingest_m, ingest_start_pos);
                enc_i.end();
                _ = try cmd_i.commitAndWait(null, "dflash2_ingest");
                self.ctx_len = eff_ctx_len;
            }
            return 0;
        }

        const H = dc.hidden_size;
        const TK = dc.selector_top_k;
        const V_unpad = self.weights.config.unpadded_vocab_size;

        if (has_ingest) {
            try self.ensureKvCap(eff_ctx_len);
        }

        // Seed slot 0 of GPU-resident token buffer & dynamic step metadata.
        const toks_mut = try self.draft_toks_buf.asSliceMut(u32);
        toks_mut[0] = anchor_tok;
        var rand_u: [16]f32 = @splat(0.0);
        if (stoch) |sr| {
            for (0..n_draft) |s| rand_u[s] = @floatCast(sr.rng.nextUnitF64());
        }
        const meta_mut = try self.step_meta_buf.asSliceMut(StepMeta);
        meta_mut[0] = .{
            .eff_ctx_len = @intCast(eff_ctx_len),
            .ingest_start_pos = @intCast(ingest_start_pos),
            .ingest_m = if (has_ingest) @intCast(ingest_m) else 0,
            .tap_row_off = if (has_ingest) @intCast(tap_row_offset) else 0,
            .tap_stride_elems = if (has_ingest) @intCast(tap_m_stride * H) else 0,
            .n_draft = @intCast(n_draft),
            .rand_u = rand_u,
        };

        const needs_lazy_quant = (self.blk_q8_packed != null and !self.blk_q8_ready) or
            (self.unembed_q8_packed != null and !self.unembed_q8_ready) or
            (self.unembed_q2_w != null and !self.unembed_q2_ready and self.weights.hint8 != null);
        const use_h8_blk = (self.dw.hint8 != null and self.kernels.hint8 != null);
        const use_h8_unembed = (self.weights.hint8 != null and self.kernels.hint8 != null and
            self.weights.hint8.?.isPerChannel() and self.kernels.hint8.?.lm_head_topk_hint8_pc_dualfp16 != null);
        const use_q2_screen = (use_h8_unembed and self.unembed_q2_w != null and self.unembed_q2_sb != null and
            self.df_kernels.unembed_q2g64_topk_stage1 != null and n_draft <= 8 and (H % 64 == 0));
        const use_i8_cb = (self.dw.sel_pred_i8 != null and self.dw.sel_pred_scales != null and
            self.dw.sel_succ_i8 != null and self.dw.sel_succ_scales != null);

        // Universal reusable Metal 4 CB: covers ALL `n_draft in 1..7`, ALL `ingest_m in 1..8`,
        // ALL `tap_row_off`, and ALL `tap_m_stride` in 1 single recorded CB (98%+ replay hit rate)!
        const can_reuse_cb = !needs_lazy_quant and use_h8_blk and use_q2_screen and
            (stoch != null or use_i8_cb) and
            (!has_ingest or (ingest_m <= 8 and self.max_ingest >= 8)) and
            dc.head_dim == 128 and B == 8;

        if (can_reuse_cb) {
            const sl_ctx = @min(eff_ctx_len, dc.sliding_window);
            const sl_splits: u8 = if (sl_ctx >= 128) @intCast(chooseDFlash2SdpaSplits(sl_ctx)) else 0;
            const gl_splits: u8 = if (eff_ctx_len >= 128) @intCast(chooseDFlash2SdpaSplits(eff_ctx_len)) else 0;
            const key = DraftCbKey{
                .has_ingest = has_ingest,
                .sliding_splits = sl_splits,
                .global_splits = gl_splits,
                .use_q2_screen = use_q2_screen,
                .is_stochastic = (stoch != null),
                .top_k_filter = if (stoch) |sr| (if (sr.sampling.top_k) |tkf| @intCast(@min(tkf, TK)) else 0) else 0,
                .inv_temp_bits = if (stoch) |sr| @bitCast(@as(f32, 1.0 / sr.sampling.temperature)) else 0,
                .top_p_bits = if (stoch) |sr| @bitCast(sr.sampling.top_p) else 0,
                .min_p_bits = if (stoch) |sr| @bitCast(sr.sampling.min_p) else 0,
                .taps_handle = if (has_ingest) @intFromPtr(taps_buf.?.handle) else 0,
            };

            self.draft_cb_tick += 1;
            const tick = self.draft_cb_tick;
            var hit_idx: ?usize = null;
            var victim_idx: usize = 0;
            var oldest_use: u64 = std.math.maxInt(u64);
            for (self.cached_draft_cbs, 0..) |e, i| {
                if (e.key) |k| {
                    if (k.eql(key) and e.cb != null) {
                        hit_idx = i;
                        break;
                    }
                    if (e.last_use < oldest_use) {
                        oldest_use = e.last_use;
                        victim_idx = i;
                    }
                } else if (oldest_use != 0) {
                    oldest_use = 0;
                    victim_idx = i;
                }
            }

            if (hit_idx) |hi| {
                self.cached_draft_cbs[hi].last_use = tick;
                _ = try self.cached_draft_cbs[hi].cb.?.replayAndWait(null, "dflash2_replay");
            } else {
                if (self.cached_draft_cbs[victim_idx].cb) |*old| old.deinit();
                self.cached_draft_cbs[victim_idx] = .{};
                var rcb = try self.device.beginReusableCommandBuffer();
                errdefer rcb.deinit();
                var enc = try rcb.beginComputeEncoderConcurrent();
                try self.encodeDraftSingleInCb(
                    &enc,
                    anchor_tok,
                    n_draft,
                    taps_buf,
                    tap_m_stride,
                    tap_row_offset,
                    ingest_m,
                    ingest_start_pos,
                    eff_ctx_len,
                    if (stoch) |sr| sr.sampling else null,
                    null,
                    true,
                    use_q2_screen,
                );
                enc.end();
                self.cached_draft_cbs[victim_idx] = .{
                    .key = key,
                    .cb = rcb,
                    .last_use = tick,
                };
                _ = try self.cached_draft_cbs[victim_idx].cb.?.replayAndWait(null, "dflash2_replay");
            }
            if (has_ingest) self.ctx_len = eff_ctx_len;
            self.last_draft_included_q_init = false;
        } else {
            var cmd = try self.device.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoderConcurrent();
            const qf = self.encodeLazyQuantIfNeeded(&enc);
            if (qf.blk or qf.unembed) enc.memoryBarrier();
            try self.encodeDraftSingleInCb(
                &enc,
                anchor_tok,
                n_draft,
                taps_buf,
                tap_m_stride,
                tap_row_offset,
                ingest_m,
                ingest_start_pos,
                eff_ctx_len,
                if (stoch) |sr| sr.sampling else null,
                if (stoch != null) rand_u else null,
                false,
                use_q2_screen,
            );
            enc.end();
            _ = try cmd.commitAndWait(null, "dflash2");

            if (has_ingest) self.ctx_len = eff_ctx_len;
            self.last_draft_included_q_init = qf.blk or qf.unembed;
            if (qf.blk) self.blk_q8_ready = true;
            if (qf.unembed) {
                if (self.unembed_q8_packed != null) self.unembed_q8_ready = true;
                if (self.unembed_q2_w != null) self.unembed_q2_ready = true;
            }
        }

        const toks = try self.draft_toks_buf.asSliceConst(u32);
        var valid: usize = 0;
        for (0..n_draft) |s| {
            const t = toks[s + 1];
            if (t >= V_unpad) break;
            out_tokens[s] = t;
            valid += 1;
        }
        if (stoch) |sr| {
            const d_ids = try self.draft_dist_ids_buf.asSliceConst(u32);
            const d_probs = try self.draft_dist_probs_buf.asSliceConst(f32);
            const copy_n = @min(valid, sr.out_sparse_dists.len);
            for (0..copy_n) |s| {
                var k_valid: usize = 0;
                for (0..TK) |c| {
                    const id = d_ids[s * TK + c];
                    const pr = d_probs[s * TK + c];
                    if (id >= V_unpad or pr <= 0.0) continue;
                    self.draft_dist_ids_cpu[s][k_valid] = id;
                    self.draft_dist_probs_f64[s][k_valid] = @floatCast(pr);
                    k_valid += 1;
                }
                if (k_valid == 0) {
                    self.draft_dist_ids_cpu[s][0] = out_tokens[s];
                    self.draft_dist_probs_f64[s][0] = 1.0;
                    k_valid = 1;
                }
                sr.out_sparse_dists[s] = .{
                    .ids = self.draft_dist_ids_cpu[s][0..k_valid],
                    .probs = self.draft_dist_probs_f64[s][0..k_valid],
                };
            }
        }
        return valid;
    }

    /// Single-CB shared-weight multi-slot batched DFlash2 drafting (`B = 1..MAX_DFLASH2_SLOTS`,
    /// `sum(k_b) <= MAX_DFLASH2_BATCH_DRAFT_ROWS = 16`):
    /// - Reads all 5-layer HINT8-PC weights ONCE across all `B` concurrent streams (`M = B * 8`)!
    /// - Reads Q2-G64 unembed ONCE across all `sum(k_b) <= 16` packed draft rows!
    /// - Runs all `B` bilinear CandidateSelectors in parallel (supports BOTH greedy AND exact
    ///   stochastic sparse draft distributions for 100% lossless Leviathan/Chen verification)!
    pub fn draftBatchSlots(
        self: *DFlash2Session,
        reqs: []const BatchDraftSlotReq,
        taps_buf: ?*const Buffer,
        tap_m_stride: usize,
        out_tokens: [][MAX_DFLASH2_DRAFT_TOKENS]u32,
        out_lens: []usize,
        out_sparse_dists: ?[][MAX_DFLASH2_DRAFT_TOKENS]generation.speculative.SparseDraftDist,
    ) !void {
        const num_reqs = reqs.len;
        if (num_reqs == 0) return;
        if (num_reqs > MAX_DFLASH2_SLOTS or out_tokens.len < num_reqs or out_lens.len < num_reqs) {
            return error.InvalidConfig;
        }
        for (0..num_reqs) |ri| out_lens[ri] = 0;

        if (num_reqs == 1 and reqs[0].slot == 0) {
            const req = reqs[0];
            if (req.sampling != null and req.rng != null and out_sparse_dists != null) {
                out_lens[0] = try self.draftBlockStochasticWithIngestRowOff(
                    req.anchor_tok,
                    out_tokens[0][0..req.k],
                    taps_buf,
                    tap_m_stride,
                    req.ingest_row_off,
                    req.ingest_m,
                    req.ingest_start_pos,
                    req.sampling.?,
                    req.rng.?,
                    &out_sparse_dists.?[0],
                );
            } else {
                out_lens[0] = try self.draftBlockFixedWithIngestRowOff(
                    req.anchor_tok,
                    out_tokens[0][0..req.k],
                    taps_buf,
                    tap_m_stride,
                    req.ingest_row_off,
                    req.ingest_m,
                    req.ingest_start_pos,
                );
            }
            return;
        }

        const dc = self.cfg;
        const B_blk = dc.block_size;
        const H = dc.hidden_size;
        const Q = dc.qDim();
        const KV = dc.kvDim();
        const I = dc.intermediate_size;
        const R = dc.selector_rank;
        const TK = dc.selector_top_k;
        const CPROJ = dc.convProjOutDim();
        const NL = dc.num_hidden_layers;
        const V_unpad = self.weights.config.unpadded_vocab_size;

        const use_h8_blk = (self.dw.hint8 != null and self.kernels.hint8 != null and self.kernels.hint8.?.supports_nax);
        const use_q2 = (self.weights.hint8 != null and self.kernels.hint8 != null and
            self.weights.hint8.?.isPerChannel() and self.unembed_q2_w != null and self.unembed_q2_sb != null and
            self.df_kernels.unembed_q2g64_topk_stage1 != null and self.df_kernels.unembed_q2g64_topk_stage1_m16 != null and
            (H % 256 == 0) and (I % 256 == 0));
        const use_i8_cb = (self.dw.sel_pred_i8 != null and self.dw.sel_pred_scales != null and
            self.dw.sel_succ_i8 != null and self.dw.sel_succ_scales != null);
        if (!use_h8_blk or !use_q2 or !use_i8_cb or dc.head_dim != 128 or B_blk > 8) {
            return error.Metal4Unavailable;
        }

        var max_need_ctx: usize = 0;
        var max_slot_id: usize = 0;
        for (reqs) |req| {
            if (req.slot > max_slot_id) max_slot_id = req.slot;
            if (taps_buf != null and req.ingest_m > 0) {
                max_need_ctx = @max(max_need_ctx, req.ingest_start_pos + req.ingest_m);
            }
        }
        try self.ensureSlot(max_slot_id);
        if (max_need_ctx > 0) try self.ensureKvCap(max_need_ctx);
        const bs = self.batch_scratch orelse return error.InvalidConfig;

        var active_map: [MAX_DFLASH2_SLOTS]usize = @splat(0);
        var active_n: usize = 0;
        var total_draft_rows: usize = 0;
        var row_map: [16]u32 = @splat(0);
        var max_ctx_len: usize = 0;
        var is_stochastic = false;
        var shared_inv_temp: f32 = 1.0;

        const sm_dst = try bs.slot_meta_buf.asSliceMut(BatchSlotMeta);
        const ru_dst = try bs.rand_u_buf.asSliceMut(f32);

        for (reqs, 0..) |req, ri| {
            const has_ing = (taps_buf != null and req.ingest_m > 0);
            const eff_ctx = if (has_ing) req.ingest_start_pos + req.ingest_m else self.slotCtxLen(req.slot);
            const k_want = @min(req.k, @min(B_blk - 1, MAX_DFLASH2_BATCH_DRAFT_ROWS -| total_draft_rows));
            if (k_want == 0 or eff_ctx == 0) continue;

            if (req.sampling) |sc| {
                is_stochastic = true;
                shared_inv_temp = 1.0 / sc.temperature;
            }
            const b = active_n;
            active_map[b] = ri;
            sm_dst[b] = .{
                .slot_id = @intCast(req.slot),
                .ctx_len = @intCast(eff_ctx),
                .anchor_tok = req.anchor_tok,
                .draft_row_off = @intCast(total_draft_rows),
                .n_draft = @intCast(k_want),
                .top_k_filter = if (req.sampling) |sc| (if (sc.top_k) |tkf| @intCast(@min(tkf, TK)) else 0) else 0,
                .top_p = if (req.sampling) |sc| sc.top_p else 1.0,
                .min_p = if (req.sampling) |sc| sc.min_p else 0.0,
            };
            for (0..k_want) |s| {
                row_map[total_draft_rows + s] = @intCast(b * B_blk + 1 + s);
                if (req.rng) |rng| {
                    ru_dst[total_draft_rows + s] = @floatCast(rng.nextUnitF64());
                } else {
                    ru_dst[total_draft_rows + s] = 0.0;
                }
            }
            total_draft_rows += k_want;
            if (eff_ctx > max_ctx_len) max_ctx_len = eff_ctx;
            active_n += 1;
        }

        // Flush ingests for all reqs (even if active_n == 0).
        var cmd = try self.device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoderConcurrent();

        const qf = self.encodeLazyQuantIfNeeded(&enc);
        if (qf.blk or qf.unembed) enc.memoryBarrier();

        // Batched shared-weight tap ingest across all slots: reads 45 MB (fc + 5x k/v) ONCE
        // instead of B times sequentially (saves ~0.3ms on B=2 and ~1.2ms on B=6!).
        var did_ingest = false;
        var total_ing_rows: usize = 0;
        var n_ing_slots: usize = 0;
        var ing_src_rows: [16]u32 = @splat(0);
        var ing_dst_slot: [16]u32 = @splat(0);
        var ing_dst_pos: [16]u32 = @splat(0);
        if (taps_buf != null) {
            for (reqs) |req| {
                if (req.ingest_m > 0) {
                    n_ing_slots += 1;
                    if (total_ing_rows + req.ingest_m <= 16) {
                        for (0..req.ingest_m) |t_i| {
                            ing_src_rows[total_ing_rows + t_i] = @intCast(req.ingest_row_off + t_i);
                            ing_dst_slot[total_ing_rows + t_i] = @intCast(req.slot);
                            ing_dst_pos[total_ing_rows + t_i] = @intCast(req.ingest_start_pos + t_i);
                        }
                    }
                    total_ing_rows += req.ingest_m;
                }
            }
        }
        if (taps_buf != null and n_ing_slots >= 2 and total_ing_rows > 0 and total_ing_rows <= 16 and total_ing_rows <= self.max_ingest and self.dw.hint8 != null and self.kernels.hint8 != null) {
            const h8_ing = &self.dw.hint8.?;
            const hk_ing = &self.kernels.hint8.?;
            const T = dc.tap_count;
            const total_h = T * H;
            const x_units: u64 = if ((H & 3) == 0) total_h / 4 else total_h;
            const cat_bp = BatchConcatTapsParams{
                .m = @intCast(total_ing_rows),
                .hidden = @intCast(H),
                .tap_count = @intCast(T),
                .tap_stride_elems = @intCast(tap_m_stride * H),
                .src_rows = ing_src_rows,
            };
            enc.dispatchThreadgroupsFast(
                &self.df_kernels.concat_taps_batched,
                .{ (x_units + 255) / 256, total_ing_rows, 1 },
                .{ 256, 1, 1 },
                &.{
                    .{ .buffer = taps_buf.?, .offset = 0, .index = 0 },
                    .{ .buffer = &self.concat_taps_buf, .index = 1 },
                },
                &.{BytesBinding.fromValue(BatchConcatTapsParams, &cat_bp, 2)},
            );
            enc.memoryBarrier();
            hk_ing.encodePrepActAuto(&enc, &self.concat_taps_buf, 0, false, &self.hint8_act_buf.?, self.hint8_ingest_act_off, &self.hint8_act_scales.?, self.hint8_ingest_scale_off, @intCast(total_ing_rows), @intCast(total_h), true, h8_ing.seed);
            enc.memoryBarrier();
            hk_ing.encodeHint8Linear(&enc, &self.hint8_act_buf.?, self.hint8_ingest_act_off, &self.hint8_act_scales.?, self.hint8_ingest_scale_off, h8_ing.fcView(), &self.target_hidden_buf, 0, false, @intCast(total_ing_rows), true, 0.0);
            enc.memoryBarrier();
            try self.kernels.encodeRmsNorm(&enc, &self.target_hidden_buf, 0, &self.dw.buf, self.dw.hidden_norm_off, &self.target_hidden_buf, 0, @intCast(total_ing_rows), @intCast(H), dc.rms_norm_eps);
            enc.memoryBarrier();
            hk_ing.encodePrepActAuto(&enc, &self.target_hidden_buf, 0, false, &self.hint8_act_buf.?, self.hint8_ingest_act_off, &self.hint8_act_scales.?, self.hint8_ingest_scale_off, @intCast(total_ing_rows), @intCast(H), true, h8_ing.seed);
            enc.memoryBarrier();
            const kv_layer_bytes: u64 = self.max_ingest * KV * 4;
            for (0..NL) |cli| {
                const kv_off = cli * kv_layer_bytes;
                hk_ing.encodeHint8Stacked(
                    &enc,
                    &self.hint8_act_buf.?,
                    self.hint8_ingest_act_off,
                    &self.hint8_act_scales.?,
                    self.hint8_ingest_scale_off,
                    h8_ing.kvBankView(cli),
                    .{
                        .{ .buf = &self.k_ctx_tmp, .offset = kv_off },
                        .{ .buf = &self.v_ctx_tmp, .offset = kv_off },
                        .{ .buf = &self.k_ctx_tmp, .offset = kv_off },
                        .{ .buf = &self.k_ctx_tmp, .offset = kv_off },
                    },
                    false,
                    @intCast(total_ing_rows),
                    true,
                    false,
                );
            }
            enc.memoryBarrier();
            for (0..NL) |cli| {
                const CL = self.dw.layers[cli];
                const kv_off = cli * kv_layer_bytes;
                const lcap = self.layerCacheCap(cli);
                const irp = BatchIngestRopeParams{
                    .kv_slot_stride_elems = @as(u64, lcap) * @as(u64, KV),
                    .m = @intCast(total_ing_rows),
                    .num_heads = @intCast(dc.num_key_value_heads),
                    .head_dim = @intCast(dc.head_dim),
                    .cache_cap = @intCast(lcap),
                    .rope_theta = dc.rope_theta,
                    .eps = dc.rms_norm_eps,
                    .dst_slot = ing_dst_slot,
                    .dst_pos = ing_dst_pos,
                };
                enc.dispatchThreadgroupsFast(
                    &self.df_kernels.head_norm_rope_ingest_batched,
                    .{ dc.num_key_value_heads, total_ing_rows, 1 },
                    .{ 128, 1, 1 },
                    &.{
                        .{ .buffer = &self.k_ctx_tmp, .offset = kv_off, .index = 0 },
                        .{ .buffer = &self.dw.buf, .offset = CL.k_norm_off, .index = 1 },
                        .{ .buffer = &self.v_ctx_tmp, .offset = kv_off, .index = 2 },
                        .{ .buffer = &self.k_caches[cli], .index = 3 },
                        .{ .buffer = &self.v_caches[cli], .index = 4 },
                    },
                    &.{BytesBinding.fromValue(BatchIngestRopeParams, &irp, 5)},
                );
            }
            did_ingest = true;
        } else {
            for (reqs) |req| {
                if (taps_buf != null and req.ingest_m > 0) {
                    if (did_ingest) enc.memoryBarrier();
                    try self.encodeIngestTapsForSlot(&enc, req.slot, taps_buf.?, tap_m_stride, req.ingest_row_off, req.ingest_m, req.ingest_start_pos);
                    did_ingest = true;
                }
            }
        }
        if (active_n == 0 or total_draft_rows == 0) {
            enc.end();
            if (did_ingest or qf.blk or qf.unembed) {
                _ = try cmd.commitAndWait(null, "dflash2_batch_ingest");
            }
            for (reqs) |req| {
                if (taps_buf != null and req.ingest_m > 0) {
                    self.setSlotCtxLen(req.slot, req.ingest_start_pos + req.ingest_m);
                }
            }
            if (qf.unembed and self.unembed_q2_w != null) self.unembed_q2_ready = true;
            return;
        }
        if (did_ingest) enc.memoryBarrier();

        const M_blk = active_n * B_blk;
        const h8 = &self.dw.hint8.?;
        const hk = &self.kernels.hint8.?;

        // 1. Batched block init (`M_blk = active_n * B_blk` rows)
        const binit_p = BatchInitParams{
            .num_slots = @intCast(active_n),
            .block_size = @intCast(B_blk),
            .hidden = @intCast(H),
            .mask_token_id = dc.mask_token_id,
            .norm_mode = self.embed_norm_mode,
            .eps = self.weights.config.rms_norm_eps,
        };
        if (self.weights.embed_is_a8g64) {
            enc.dispatchThreadgroupsFast(
                &self.df_kernels.init_block_batched_a8g64,
                .{ M_blk, 1, 1 },
                .{ 256, 1, 1 },
                &.{
                    .{ .buffer = &self.weights.trunk_buf, .offset = self.weights.embed_off, .index = 0 },
                    .{ .buffer = &self.weights.trunk_buf, .offset = self.weights.embed_norm_off, .index = 1 },
                    .{ .buffer = &bs.blk_h, .index = 2 },
                    .{ .buffer = &bs.slot_meta_buf, .index = 3 },
                    .{ .buffer = &self.weights.trunk_buf, .offset = self.weights.embed_scales_off, .index = 5 },
                    .{ .buffer = &self.weights.trunk_buf, .offset = self.weights.embed_biases_off, .index = 6 },
                },
                &.{BytesBinding.fromValue(BatchInitParams, &binit_p, 4)},
            );
        } else {
            enc.dispatchThreadgroupsFast(
                &self.df_kernels.init_block_batched,
                .{ M_blk, 1, 1 },
                .{ 256, 1, 1 },
                &.{
                    .{ .buffer = &self.weights.trunk_buf, .offset = self.weights.embed_off, .index = 0 },
                    .{ .buffer = &self.weights.trunk_buf, .offset = self.weights.embed_norm_off, .index = 1 },
                    .{ .buffer = &bs.blk_h, .index = 2 },
                    .{ .buffer = &bs.slot_meta_buf, .index = 3 },
                },
                &.{BytesBinding.fromValue(BatchInitParams, &binit_p, 4)},
            );
        }
        enc.memoryBarrier();

        var cur_h: *const Buffer = &bs.blk_h;
        var alt_h: *const Buffer = &bs.blk_o;
        const use_fused_f16_prep = (M_blk >= 9 and M_blk <= 16) or hk.useF16M32(@intCast(M_blk), true);

        // 2. Five batched DFlash2 transformer layers (reads all 379 MB weights ONCE across all B slots!)
        for (0..NL) |li| {
            const L = self.dw.layers[li];
            if (li == 0) {
                try self.kernels.encodeRmsNorm(&enc, cur_h, 0, &self.dw.buf, L.in_norm_off, &bs.blk_norm, 0, @intCast(M_blk), @intCast(H), dc.rms_norm_eps);
                enc.memoryBarrier();
            }

            try self.kernels.encodeLinear(&enc, &bs.blk_norm, 0, &self.dw.buf, L.attn_conv_proj_off, null, 0, null, 0, &bs.blk_conv_delta, 0, @intCast(M_blk), @intCast(CPROJ), @intCast(H), 0.0);
            enc.memoryBarrier();

            if (use_fused_f16_prep) {
                const nb_h: u32 = @intCast(H / 256);
                const cp_p = DynConvPrepHint8Params{
                    .m = @intCast(M_blk),
                    .hidden = @intCast(H),
                    .group_size = @intCast(dc.conv_group_size),
                    .kernel_size = @intCast(dc.conv_kernel_size),
                    .block_stride = @intCast(B_blk),
                    .num_blocks = nb_h,
                    .seed = h8.seed,
                    .out_mode = 1,
                };
                enc.dispatchThreadgroupsFast(
                    &self.df_kernels.grouped_dyn_conv_prep_hint8,
                    .{ nb_h, (@as(u32, @intCast(M_blk)) + 3) / 4, 1 },
                    .{ 128, 1, 1 },
                    &.{
                        .{ .buffer = &bs.blk_norm, .index = 0 },
                        .{ .buffer = &bs.blk_conv_delta, .index = 1 },
                        .{ .buffer = &self.dw.buf, .offset = L.attn_conv_base_off, .index = 2 },
                        .{ .buffer = &bs.hint8_act_buf, .index = 3 },
                    },
                    &.{BytesBinding.fromValue(DynConvPrepHint8Params, &cp_p, 4)},
                );
                enc.memoryBarrier();
            } else {
                const attn_prep_p = DynConvBatchedParams{
                    .m = @intCast(M_blk),
                    .hidden = @intCast(H),
                    .group_size = @intCast(dc.conv_group_size),
                    .kernel_size = @intCast(dc.conv_kernel_size),
                    .side = 0,
                    .add_residual = 0,
                    .block_size = @intCast(B_blk),
                };
                enc.dispatchThreadsFast(
                    &self.df_kernels.grouped_dyn_conv_batched,
                    .{ H, M_blk, 1 },
                    .{ @min(@as(u64, 256), H), 1, 1 },
                    &.{
                        .{ .buffer = &bs.blk_norm, .index = 0 },
                        .{ .buffer = &bs.blk_conv_delta, .index = 1 },
                        .{ .buffer = &self.dw.buf, .offset = L.attn_conv_base_off, .index = 2 },
                        .{ .buffer = cur_h, .index = 3 },
                        .{ .buffer = &bs.blk_conv_in, .index = 4 },
                    },
                    &.{BytesBinding.fromValue(DynConvBatchedParams, &attn_prep_p, 5)},
                );
                enc.memoryBarrier();
                hk.encodePrepActAuto(&enc, &bs.blk_conv_in, 0, false, &bs.hint8_act_buf, 0, &bs.hint8_act_scales, 0, @intCast(M_blk), @intCast(H), true, h8.seed);
                enc.memoryBarrier();
            }

            hk.encodeHint8Stacked(
                &enc,
                &bs.hint8_act_buf,
                0,
                &bs.hint8_act_scales,
                0,
                h8.bankView(h8.layers[li].qkv_bank),
                .{
                    .{ .buf = &bs.blk_q, .offset = 0 },
                    .{ .buf = &bs.blk_k, .offset = 0 },
                    .{ .buf = &bs.blk_v, .offset = 0 },
                    .{ .buf = &bs.blk_q, .offset = 0 },
                },
                false,
                @intCast(M_blk),
                true,
                false,
            );
            enc.memoryBarrier();

            // Batched Q & K head norm + RoPE concurrently
            const q_rp = RopeBatchedParams{
                .num_slots = @intCast(active_n),
                .block_size = @intCast(B_blk),
                .num_heads = @intCast(dc.num_attention_heads),
                .head_dim = @intCast(dc.head_dim),
                .rope_theta = dc.rope_theta,
                .eps = dc.rms_norm_eps,
            };
            const k_rp = RopeBatchedParams{
                .num_slots = @intCast(active_n),
                .block_size = @intCast(B_blk),
                .num_heads = @intCast(dc.num_key_value_heads),
                .head_dim = @intCast(dc.head_dim),
                .rope_theta = dc.rope_theta,
                .eps = dc.rms_norm_eps,
            };
            enc.dispatchThreadgroupsFast(
                &self.df_kernels.head_norm_rope_batched,
                .{ dc.num_attention_heads, M_blk, 1 },
                .{ 128, 1, 1 },
                &.{
                    .{ .buffer = &bs.blk_q, .index = 0 },
                    .{ .buffer = &self.dw.buf, .offset = L.q_norm_off, .index = 1 },
                    .{ .buffer = &bs.slot_meta_buf, .index = 2 },
                },
                &.{BytesBinding.fromValue(RopeBatchedParams, &q_rp, 3)},
            );
            enc.dispatchThreadgroupsFast(
                &self.df_kernels.head_norm_rope_batched,
                .{ dc.num_key_value_heads, M_blk, 1 },
                .{ 128, 1, 1 },
                &.{
                    .{ .buffer = &bs.blk_k, .index = 0 },
                    .{ .buffer = &self.dw.buf, .offset = L.k_norm_off, .index = 1 },
                    .{ .buffer = &bs.slot_meta_buf, .index = 2 },
                },
                &.{BytesBinding.fromValue(RopeBatchedParams, &k_rp, 3)},
            );
            enc.memoryBarrier();

            // Batched non-causal GQA SDPA across all active slots concurrently
            const layer_cap = self.layerCacheCap(li);
            const eff_max_ctx = if (dc.is_sliding[li] and max_ctx_len > dc.sliding_window) dc.sliding_window else max_ctx_len;
            const n_splits: u32 = if (eff_max_ctx >= 256) 4 else 1;
            const sdpa_bp = SdpaBatchedParams{
                .kv_slot_stride_elems = @as(u64, layer_cap) * @as(u64, KV),
                .num_slots = @intCast(active_n),
                .block_size = @intCast(B_blk),
                .num_heads = @intCast(dc.num_attention_heads),
                .num_kv_heads = @intCast(dc.num_key_value_heads),
                .window_size = @intCast(dc.sliding_window),
                .is_sliding = if (dc.is_sliding[li]) 1 else 0,
                .cache_cap = @intCast(layer_cap),
                .num_splits = n_splits,
            };
            enc.dispatchThreadgroupsFast(
                &self.df_kernels.sdpa_hd128_batched,
                .{ dc.num_attention_heads, n_splits, active_n },
                .{ 128, 1, 1 },
                &.{
                    .{ .buffer = &bs.blk_q, .index = 0 },
                    .{ .buffer = &self.k_caches[li], .index = 1 },
                    .{ .buffer = &self.v_caches[li], .index = 2 },
                    .{ .buffer = &bs.blk_k, .index = 3 },
                    .{ .buffer = &bs.blk_v, .index = 4 },
                    .{ .buffer = &bs.blk_attn, .index = 5 },
                    .{ .buffer = &bs.sdpa_partial_ml, .index = 6 },
                    .{ .buffer = &bs.sdpa_partial_acc, .index = 7 },
                    .{ .buffer = &bs.slot_meta_buf, .index = 8 },
                },
                &.{BytesBinding.fromValue(SdpaBatchedParams, &sdpa_bp, 9)},
            );
            if (n_splits > 1) {
                enc.memoryBarrier();
                const comb_p = SdpaSplitKParams{
                    .block_size = @intCast(B_blk),
                    .q_active_m = @intCast(M_blk),
                    .ctx_len = 0,
                    .num_heads = @intCast(dc.num_attention_heads),
                    .num_kv_heads = @intCast(dc.num_key_value_heads),
                    .window_size = @intCast(dc.sliding_window),
                    .is_sliding = if (dc.is_sliding[li]) 1 else 0,
                    .cache_cap = @intCast(layer_cap),
                    .num_splits = n_splits,
                };
                enc.dispatchThreadgroupsFast(
                    &self.df_kernels.sdpa_splitk_combine,
                    .{ dc.num_attention_heads, M_blk, 1 },
                    .{ 128, 1, 1 },
                    &.{
                        .{ .buffer = &bs.sdpa_partial_ml, .index = 0 },
                        .{ .buffer = &bs.sdpa_partial_acc, .index = 1 },
                        .{ .buffer = &bs.blk_attn, .index = 2 },
                    },
                    &.{BytesBinding.fromValue(SdpaSplitKParams, &comb_p, 3)},
                );
            }
            enc.memoryBarrier();

            // o_proj
            hk.encodePrepActAuto(&enc, &bs.blk_attn, 0, false, &bs.hint8_act_buf, 0, &bs.hint8_act_scales, 0, @intCast(M_blk), @intCast(Q), true, h8.seed);
            enc.memoryBarrier();
            hk.encodeHint8Linear(&enc, &bs.hint8_act_buf, 0, &bs.hint8_act_scales, 0, h8.matrixView(h8.layers[li].o_proj), &bs.blk_sub_out, 0, false, @intCast(M_blk), true, 0.0);
            enc.memoryBarrier();

            // Fused attention finish conv + residual + post_norm (slot-isolated via `block_size = B_blk`)
            const attn_fin_p = DynConvFinishNormParams{
                .m = @intCast(M_blk),
                .hidden = @intCast(H),
                .group_size = @intCast(dc.conv_group_size),
                .kernel_size = @intCast(dc.conv_kernel_size),
                .eps = dc.rms_norm_eps,
                .block_size = @intCast(B_blk),
            };
            enc.dispatchThreadgroupsFast(
                &self.df_kernels.dyn_conv_finish_rmsnorm,
                .{ M_blk, 1, 1 },
                .{ 256, 1, 1 },
                &.{
                    .{ .buffer = &bs.blk_sub_out, .index = 0 },
                    .{ .buffer = &bs.blk_conv_delta, .index = 1 },
                    .{ .buffer = &self.dw.buf, .offset = L.attn_conv_base_off, .index = 2 },
                    .{ .buffer = cur_h, .index = 3 },
                    .{ .buffer = &self.dw.buf, .offset = L.post_norm_off, .index = 4 },
                    .{ .buffer = alt_h, .index = 5 },
                    .{ .buffer = &bs.blk_norm, .index = 6 },
                },
                &.{BytesBinding.fromValue(DynConvFinishNormParams, &attn_fin_p, 7)},
            );
            std.mem.swap(*const Buffer, &cur_h, &alt_h);
            enc.memoryBarrier();

            // MLP conv proj + prep + gate_up + SwiGLU + down
            try self.kernels.encodeLinear(&enc, &bs.blk_norm, 0, &self.dw.buf, L.mlp_conv_proj_off, null, 0, null, 0, &bs.blk_conv_delta, 0, @intCast(M_blk), @intCast(CPROJ), @intCast(H), 0.0);
            enc.memoryBarrier();

            if (use_fused_f16_prep) {
                const nb_h: u32 = @intCast(H / 256);
                const cp_p = DynConvPrepHint8Params{
                    .m = @intCast(M_blk),
                    .hidden = @intCast(H),
                    .group_size = @intCast(dc.conv_group_size),
                    .kernel_size = @intCast(dc.conv_kernel_size),
                    .block_stride = @intCast(B_blk),
                    .num_blocks = nb_h,
                    .seed = h8.seed,
                    .out_mode = 1,
                };
                enc.dispatchThreadgroupsFast(
                    &self.df_kernels.grouped_dyn_conv_prep_hint8,
                    .{ nb_h, (@as(u32, @intCast(M_blk)) + 3) / 4, 1 },
                    .{ 128, 1, 1 },
                    &.{
                        .{ .buffer = &bs.blk_norm, .index = 0 },
                        .{ .buffer = &bs.blk_conv_delta, .index = 1 },
                        .{ .buffer = &self.dw.buf, .offset = L.mlp_conv_base_off, .index = 2 },
                        .{ .buffer = &bs.hint8_act_buf, .index = 3 },
                    },
                    &.{BytesBinding.fromValue(DynConvPrepHint8Params, &cp_p, 4)},
                );
                enc.memoryBarrier();
            } else {
                const mlp_prep_p = DynConvBatchedParams{
                    .m = @intCast(M_blk),
                    .hidden = @intCast(H),
                    .group_size = @intCast(dc.conv_group_size),
                    .kernel_size = @intCast(dc.conv_kernel_size),
                    .side = 0,
                    .add_residual = 0,
                    .block_size = @intCast(B_blk),
                };
                enc.dispatchThreadsFast(
                    &self.df_kernels.grouped_dyn_conv_batched,
                    .{ H, M_blk, 1 },
                    .{ @min(@as(u64, 256), H), 1, 1 },
                    &.{
                        .{ .buffer = &bs.blk_norm, .index = 0 },
                        .{ .buffer = &bs.blk_conv_delta, .index = 1 },
                        .{ .buffer = &self.dw.buf, .offset = L.mlp_conv_base_off, .index = 2 },
                        .{ .buffer = cur_h, .index = 3 },
                        .{ .buffer = &bs.blk_conv_in, .index = 4 },
                    },
                    &.{BytesBinding.fromValue(DynConvBatchedParams, &mlp_prep_p, 5)},
                );
                enc.memoryBarrier();
                hk.encodePrepActAuto(&enc, &bs.blk_conv_in, 0, false, &bs.hint8_act_buf, 0, &bs.hint8_act_scales, 0, @intCast(M_blk), @intCast(H), true, h8.seed);
                enc.memoryBarrier();
            }

            hk.encodeHint8Stacked(
                &enc,
                &bs.hint8_act_buf,
                0,
                &bs.hint8_act_scales,
                0,
                h8.bankView(h8.layers[li].gate_up_bank),
                .{
                    .{ .buf = &bs.blk_gate, .offset = 0 },
                    .{ .buf = &bs.blk_up, .offset = 0 },
                    .{ .buf = &bs.blk_gate, .offset = 0 },
                    .{ .buf = &bs.blk_gate, .offset = 0 },
                },
                false,
                @intCast(M_blk),
                true,
                false,
            );
            enc.memoryBarrier();

            if (use_fused_f16_prep) {
                const nb_i: u32 = @intCast(I / 256);
                const sw_p = SwiGluHint8Params{
                    .m = @intCast(M_blk),
                    .k = @intCast(I),
                    .num_blocks = nb_i,
                    .seed = h8.seed,
                    .out_mode = 1,
                };
                enc.dispatchThreadgroupsFast(
                    &self.df_kernels.swiglu_hint8,
                    .{ nb_i, (@as(u32, @intCast(M_blk)) + 3) / 4, 1 },
                    .{ 128, 1, 1 },
                    &.{
                        .{ .buffer = &bs.blk_gate, .index = 0 },
                        .{ .buffer = &bs.blk_up, .index = 1 },
                        .{ .buffer = &bs.hint8_act_buf, .index = 2 },
                    },
                    &.{BytesBinding.fromValue(SwiGluHint8Params, &sw_p, 3)},
                );
                enc.memoryBarrier();
            } else {
                const sw_count: u64 = @as(u64, M_blk) * I;
                const sw_p = kernels_mod.ElemParams{ .count = @intCast(sw_count) };
                enc.dispatchThreadsFast(
                    &self.kernels.dspark_swiglu,
                    .{ sw_count, 1, 1 },
                    .{ 256, 1, 1 },
                    &.{
                        .{ .buffer = &bs.blk_gate, .index = 0 },
                        .{ .buffer = &bs.blk_up, .index = 1 },
                        .{ .buffer = &bs.blk_gate, .index = 2 },
                    },
                    &.{BytesBinding.fromValue(kernels_mod.ElemParams, &sw_p, 3)},
                );
                enc.memoryBarrier();
                hk.encodePrepActAuto(&enc, &bs.blk_gate, 0, false, &bs.hint8_act_buf, 0, &bs.hint8_act_scales, 0, @intCast(M_blk), @intCast(I), true, h8.seed);
                enc.memoryBarrier();
            }

            hk.encodeHint8Linear(&enc, &bs.hint8_act_buf, 0, &bs.hint8_act_scales, 0, h8.matrixView(h8.layers[li].down_proj), &bs.blk_sub_out, 0, false, @intCast(M_blk), true, 0.0);
            enc.memoryBarrier();

            const next_norm_off = if (li + 1 < NL) self.dw.layers[li + 1].in_norm_off else self.dw.norm_off;
            const next_norm_buf: *const Buffer = if (li + 1 < NL) &bs.blk_norm else &bs.blk_rows;
            const mlp_fin_p = DynConvFinishNormParams{
                .m = @intCast(M_blk),
                .hidden = @intCast(H),
                .group_size = @intCast(dc.conv_group_size),
                .kernel_size = @intCast(dc.conv_kernel_size),
                .eps = dc.rms_norm_eps,
                .block_size = @intCast(B_blk),
            };
            enc.dispatchThreadgroupsFast(
                &self.df_kernels.dyn_conv_finish_rmsnorm,
                .{ M_blk, 1, 1 },
                .{ 256, 1, 1 },
                &.{
                    .{ .buffer = &bs.blk_sub_out, .index = 0 },
                    .{ .buffer = &bs.blk_conv_delta, .index = 1 },
                    .{ .buffer = &self.dw.buf, .offset = L.mlp_conv_base_off, .index = 2 },
                    .{ .buffer = cur_h, .index = 3 },
                    .{ .buffer = &self.dw.buf, .offset = next_norm_off, .index = 4 },
                    .{ .buffer = alt_h, .index = 5 },
                    .{ .buffer = next_norm_buf, .index = 6 },
                },
                &.{BytesBinding.fromValue(DynConvFinishNormParams, &mlp_fin_p, 7)},
            );
            std.mem.swap(*const Buffer, &cur_h, &alt_h);
            enc.memoryBarrier();
        }

        // 3. Pack active draft rows across all B slots (`total_draft_rows <= 16`)
        const g_p = GatherRowsParams{
            .num_rows = @intCast(total_draft_rows),
            .hidden = @intCast(H),
            .row_map = row_map,
        };
        enc.dispatchThreadgroupsFast(
            &self.df_kernels.gather_draft_rows,
            .{ ((H / 4) + 255) / 256, total_draft_rows, 1 },
            .{ 256, 1, 1 },
            &.{
                .{ .buffer = &bs.blk_rows, .index = 0 },
                .{ .buffer = &bs.packed_draft_rows, .index = 1 },
            },
            &.{BytesBinding.fromValue(GatherRowsParams, &g_p, 2)},
        );
        enc.memoryBarrier();

        // 4. Shared 1-pass FWHT-256 (F32 + F16) || sel_hidden_proj across all packed draft rows
        const th8 = &self.weights.hint8.?;
        const u_view = th8.matrixView(th8.unembed, &self.weights.trunk_buf, self.weights.shard_bufs);
        const nb_h: u32 = @intCast(H / 256);
        const sg_per_tg: u32 = @min(@as(u32, @intCast(total_draft_rows)), 4);
        const fw_p = FwhtDualOutParams{
            .m = @intCast(total_draft_rows),
            .k = @intCast(H),
            .num_blocks = nb_h,
            .seed = th8.seed,
        };
        enc.dispatchThreadgroupsFast(
            &self.df_kernels.fwht256_f32_and_f16,
            .{ nb_h, (@as(u32, @intCast(total_draft_rows)) + sg_per_tg - 1) / sg_per_tg, 1 },
            .{ sg_per_tg * 32, 1, 1 },
            &.{
                .{ .buffer = &bs.packed_draft_rows, .index = 0 },
                .{ .buffer = &bs.hint8_act_buf, .offset = 0, .index = 1 },
                .{ .buffer = &bs.hint8_act_buf, .offset = bs.hint8_f16_off, .index = 2 },
            },
            &.{BytesBinding.fromValue(FwhtDualOutParams, &fw_p, 3)},
        );
        try self.kernels.encodeLinear(
            &enc,
            &bs.packed_draft_rows,
            0,
            &self.dw.buf,
            self.dw.sel_hidden_proj_off,
            null,
            0,
            null,
            0,
            &bs.sel_h_proj,
            0,
            @intCast(total_draft_rows),
            @intCast(R),
            @intCast(H),
            0.0,
        );
        enc.memoryBarrier();

        // 5. Shared 1-pass Q2-G64 Stage 1 (`8x32` or `16x32` NAX!) -> Stage 2 Top-64 -> Stage 3 Exact HINT8-PC Rescore
        const num_tgs_q2: u32 = @intCast((V_unpad + 31) / 32);
        const stage1_k: u32 = 4;
        const q2_s1_p = Q2TopKStage1Params{
            .m = @intCast(total_draft_rows),
            .vocab_size = @intCast(V_unpad),
            .k = @intCast(H),
            .groups = @intCast(H / 64),
            .num_tgs_per_row = num_tgs_q2,
            .stage1_k = stage1_k,
        };
        const q2_pipe = if (total_draft_rows <= 8)
            &self.df_kernels.unembed_q2g64_topk_stage1.?
        else
            &self.df_kernels.unembed_q2g64_topk_stage1_m16.?;
        enc.dispatchThreadgroupsFast(
            q2_pipe,
            .{ num_tgs_q2, 1, 1 },
            .{ 128, 1, 1 },
            &.{
                .{ .buffer = &bs.hint8_act_buf, .offset = bs.hint8_f16_off, .index = 0 },
                .{ .buffer = &self.unembed_q2_w.?, .index = 1 },
                .{ .buffer = &self.unembed_q2_sb.?, .index = 2 },
                .{ .buffer = &bs.topk_p_vals, .index = 3 },
                .{ .buffer = &bs.topk_p_ids, .index = 4 },
            },
            &.{BytesBinding.fromValue(Q2TopKStage1Params, &q2_s1_p, 5)},
        );
        enc.memoryBarrier();

        const cand_k: u32 = @intCast(@min(@as(usize, 64), V_unpad));
        const s2_p = TopKStage2K64Params{
            .m = @intCast(total_draft_rows),
            .total_partials = num_tgs_q2 * stage1_k,
            .out_k = cand_k,
        };
        enc.dispatchThreadgroupsFast(
            &self.df_kernels.unembed_topk_stage2_k64,
            .{ total_draft_rows, 1, 1 },
            .{ 256, 1, 1 },
            &.{
                .{ .buffer = &bs.topk_p_vals, .index = 0 },
                .{ .buffer = &bs.topk_p_ids, .index = 1 },
                .{ .buffer = &bs.cand_ids_64, .index = 2 },
            },
            &.{BytesBinding.fromValue(TopKStage2K64Params, &s2_p, 3)},
        );
        enc.memoryBarrier();

        const rs_p = I8RescoreTopKParams{
            .rows = @intCast(total_draft_rows),
            .k_dim = @intCast(H),
            .cand_k = cand_k,
            .out_k = @intCast(TK),
            .vocab_size = @intCast(V_unpad),
        };
        enc.dispatchThreadgroupsFast(
            &self.df_kernels.i8_rescore_topk_fused_f32,
            .{ total_draft_rows, 1, 1 },
            .{ 512, 1, 1 },
            &.{
                .{ .buffer = &bs.hint8_act_buf, .index = 0 },
                .{ .buffer = u_view.weights, .offset = u_view.weights_off, .index = 1 },
                .{ .buffer = u_view.scales, .offset = u_view.scales_off, .index = 2 },
                .{ .buffer = &bs.cand_ids_64, .index = 3 },
                .{ .buffer = &bs.cand_ids, .index = 4 },
                .{ .buffer = &bs.cand_vals, .index = 5 },
            },
            &.{BytesBinding.fromValue(I8RescoreTopKParams, &rs_p, 6)},
        );
        enc.memoryBarrier();

        // 6. Parallel B-TG Bilinear CandidateSelector (greedy or exact stochastic sparse dist!)
        const bsel_p = BatchSelectorParams{
            .num_slots = @intCast(active_n),
            .block_size = @intCast(B_blk),
            .top_k = @intCast(TK),
            .rank = @intCast(R),
            .softcap = dc.final_logit_softcapping,
            .softcap_before = if (dc.softcap_before_correction) 1 else 0,
            .inv_temp = shared_inv_temp,
            .is_stochastic = if (is_stochastic) 1 else 0,
        };
        enc.dispatchThreadgroupsFast(
            &self.df_kernels.candidate_select_i8_batched,
            .{ active_n, 1, 1 },
            .{ 256, 1, 1 },
            &.{
                .{ .buffer = &bs.sel_h_proj, .index = 0 },
                .{ .buffer = &bs.cand_ids, .index = 1 },
                .{ .buffer = &bs.cand_vals, .index = 2 },
                .{ .buffer = &self.dw.sel_pred_i8.?, .offset = self.dw.sel_pred_i8_off, .index = 3 },
                .{ .buffer = &self.dw.sel_pred_scales.?, .offset = self.dw.sel_pred_scales_off, .index = 4 },
                .{ .buffer = &self.dw.sel_succ_i8.?, .offset = self.dw.sel_succ_i8_off, .index = 5 },
                .{ .buffer = &self.dw.sel_succ_scales.?, .offset = self.dw.sel_succ_scales_off, .index = 6 },
                .{ .buffer = &bs.slot_meta_buf, .index = 7 },
                .{ .buffer = &bs.rand_u_buf, .index = 8 },
                .{ .buffer = &bs.draft_toks_buf, .index = 9 },
                .{ .buffer = &bs.draft_dist_ids_buf, .index = 10 },
                .{ .buffer = &bs.draft_dist_probs_buf, .index = 11 },
            },
            &.{BytesBinding.fromValue(BatchSelectorParams, &bsel_p, 12)},
        );

        enc.end();
        _ = try cmd.commitAndWait(null, "dflash2_batch");

        for (reqs) |req| {
            if (taps_buf != null and req.ingest_m > 0) {
                self.setSlotCtxLen(req.slot, req.ingest_start_pos + req.ingest_m);
            }
        }
        if (qf.unembed and self.unembed_q2_w != null) self.unembed_q2_ready = true;
        self.last_draft_included_q_init = qf.blk or qf.unembed;

        const toks = try bs.draft_toks_buf.asSliceConst(u32);
        const d_ids = if (is_stochastic) try bs.draft_dist_ids_buf.asSliceConst(u32) else &.{};
        const d_probs = if (is_stochastic) try bs.draft_dist_probs_buf.asSliceConst(f32) else &.{};
        const sm_const = try bs.slot_meta_buf.asSliceConst(BatchSlotMeta);

        for (0..active_n) |b| {
            const ri = active_map[b];
            const sm = sm_const[b];
            const base_t = b * B_blk;
            var valid: usize = 0;
            for (0..sm.n_draft) |s| {
                const t = toks[base_t + 1 + s];
                if (t >= V_unpad) break;
                out_tokens[ri][s] = t;
                valid += 1;
            }
            out_lens[ri] = valid;
            if (is_stochastic and out_sparse_dists != null) {
                const row0: usize = sm.draft_row_off;
                for (0..valid) |s| {
                    const gr = row0 + s;
                    var k_valid: usize = 0;
                    for (0..TK) |c| {
                        const id = d_ids[gr * TK + c];
                        const pr = d_probs[gr * TK + c];
                        if (id >= V_unpad or pr <= 0.0) continue;
                        bs.draft_dist_ids_cpu[gr][k_valid] = id;
                        bs.draft_dist_probs_f64[gr][k_valid] = @floatCast(pr);
                        k_valid += 1;
                    }
                    if (k_valid == 0) {
                        bs.draft_dist_ids_cpu[gr][0] = out_tokens[ri][s];
                        bs.draft_dist_probs_f64[gr][0] = 1.0;
                        k_valid = 1;
                    }
                    out_sparse_dists.?[ri][s] = .{
                        .ids = bs.draft_dist_ids_cpu[gr][0..k_valid],
                        .probs = bs.draft_dist_probs_f64[gr][0..k_valid],
                    };
                }
            }
        }
    }
};

fn alignUp(v: usize, a: usize) usize {
    return (v + a - 1) & ~(a - 1);
}

fn optUsize(obj: std.json.ObjectMap, key: []const u8) ?usize {
    const val = obj.get(key) orelse return null;
    if (val != .integer or val.integer < 0) return null;
    return @intCast(val.integer);
}

fn optF32(obj: std.json.ObjectMap, key: []const u8) ?f32 {
    const val = obj.get(key) orelse return null;
    return switch (val) {
        .float => |f| @floatCast(f),
        .integer => |i| @floatFromInt(i),
        else => null,
    };
}

fn optBool(obj: std.json.ObjectMap, key: []const u8) ?bool {
    const val = obj.get(key) orelse return null;
    return switch (val) {
        .bool => |b| b,
        else => null,
    };
}

// ============================================================================
// CPU Reference Oracles & Metal 4 Kernel Unit Tests for DFlash2
// ============================================================================

fn softcapRef(x: f64, cap: f64) f64 {
    if (cap <= 0.0) return x;
    return std.math.tanh(std.math.clamp(x / cap, -10.0, 10.0)) * cap;
}

pub fn groupedDynConvRef(
    x: []const f32,
    delta: []const f32,
    base_kernel_bf16: []const u16,
    residual: ?[]const f32,
    m: usize,
    hidden: usize,
    group_size: usize,
    kernel_size: usize,
    side: usize,
    out: []f32,
) void {
    const num_groups = hidden / group_size;
    for (0..m) |t| {
        for (0..hidden) |c| {
            const g = c / group_size;
            var acc: f64 = 0.0;
            for (0..kernel_size) |tap| {
                if (t >= tap) {
                    const ks = (core.Bf16{ .bits = base_kernel_bf16[(side * kernel_size + tap) * hidden + c] }).toF32();
                    const kd = delta[((t * 2 + side) * kernel_size + tap) * num_groups + g];
                    acc += (@as(f64, ks) + @as(f64, kd)) * @as(f64, x[(t - tap) * hidden + c]);
                }
            }
            if (residual) |res| acc += @as(f64, res[t * hidden + c]);
            out[t * hidden + c] = @floatCast(acc);
        }
    }
}

pub fn candidateSelectGreedyRef(
    anchor_tok: u32,
    h_proj: []const f32,
    cand_ids: []const u32,
    cand_vals: []const f32,
    pred_cb_bf16: []const u16,
    succ_cb_bf16: []const u16,
    n_draft: usize,
    top_k: usize,
    rank: usize,
    softcap: f32,
    softcap_before: bool,
    out_toks: []u32,
) void {
    var prev_tok = anchor_tok;
    for (0..n_draft) |s| {
        var best_score: f64 = -std.math.inf(f64);
        var best_tok: u32 = cand_ids[s * top_k];
        for (0..top_k) |c| {
            const tok = cand_ids[s * top_k + c];
            if (tok == 0xFFFFFFFF) continue;
            var dot_acc: f64 = 0.0;
            for (0..rank) |r| {
                const p_v: f64 = (core.Bf16{ .bits = pred_cb_bf16[@as(usize, prev_tok) * rank + r] }).toF32();
                const s_v: f64 = (core.Bf16{ .bits = succ_cb_bf16[@as(usize, tok) * rank + r] }).toF32();
                dot_acc += p_v * @as(f64, h_proj[s * rank + r]) * s_v;
            }
            const u: f64 = cand_vals[s * top_k + c];
            const score = if (softcap_before)
                softcapRef(u, softcap) + dot_acc
            else
                softcapRef(u + dot_acc, softcap);
            if (score > best_score) {
                best_score = score;
                best_tok = tok;
            }
        }
        out_toks[s] = best_tok;
        prev_tok = best_tok;
    }
}

test "dflash2: config JSON parsing matches incoai/Inkling-2-Mini-DFlash2 schema" {
    const sample_json =
        \\{
        \\  "architectures": ["DFlash2DraftModel"],
        \\  "dflash_config": {
        \\    "block_size": 8,
        \\    "conv_group_size": 16,
        \\    "conv_kernel_size": 2,
        \\    "final_logit_softcapping": 30.0,
        \\    "mask_token_id": 200056,
        \\    "selector_rank": 256,
        \\    "selector_softcap_mode": "after_correction",
        \\    "selector_top_k": 16,
        \\    "target_layer_ids": [5, 23, 41, 48]
        \\  },
        \\  "head_dim": 128,
        \\  "hidden_size": 2304,
        \\  "intermediate_size": 6912,
        \\  "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention"],
        \\  "num_attention_heads": 32,
        \\  "num_hidden_layers": 5,
        \\  "num_key_value_heads": 8,
        \\  "rms_norm_eps": 1e-06,
        \\  "rope_parameters": { "rope_theta": 10000.0, "rope_type": "default" },
        \\  "sliding_window": 2048,
        \\  "vocab_size": 201024
        \\}
    ;
    const cfg = try DFlash2Config.parseFromJson(std.testing.allocator, sample_json);
    try cfg.validate(48);
    try std.testing.expectEqual(@as(usize, 5), cfg.num_hidden_layers);
    try std.testing.expectEqual(@as(usize, 32), cfg.num_attention_heads);
    try std.testing.expectEqual(@as(usize, 8), cfg.num_key_value_heads);
    try std.testing.expectEqual(@as(usize, 6912), cfg.intermediate_size);
    try std.testing.expectEqual(@as(usize, 576), cfg.convProjOutDim());
    try std.testing.expectEqual(@as(u32, 200_056), cfg.mask_token_id);
    try std.testing.expectEqual(@as(usize, 16), cfg.selector_top_k);
    try std.testing.expect(!cfg.softcap_before_correction);
    try std.testing.expectEqualSlices(usize, &.{ 5, 23, 41, 48 }, cfg.target_layer_ids[0..cfg.tap_count]);
}

test "dflash2: Metal 4 kernels (concat_taps, init_block, grouped_dyn_conv, unembed_topk, candidate_select) match CPU oracle" {
    const allocator = std.testing.allocator;
    var device = try Device.initDefault();
    defer device.deinit();

    var ink_kernels = try Inkling2KernelLib.init(&device);
    defer ink_kernels.deinit();
    var df_kernels = try DFlash2KernelLib.init(&device);
    defer df_kernels.deinit();

    // 1. GroupedDynamicCausalConv (`prepare` side=0 and `finish` side=1 with residual)
    {
        const M: usize = 8;
        const H: usize = 64;
        const G_SZ: usize = 16;
        const KS: usize = 2;
        const NG: usize = H / G_SZ;

        var x_buf = try Buffer.init(&device, M * H * 4, .shared);
        defer x_buf.deinit();
        var delta_buf = try Buffer.init(&device, M * 2 * KS * NG * 4, .shared);
        defer delta_buf.deinit();
        var base_buf = try Buffer.init(&device, 2 * KS * H * 2, .shared);
        defer base_buf.deinit();
        var res_buf = try Buffer.init(&device, M * H * 4, .shared);
        defer res_buf.deinit();
        var out_buf = try Buffer.init(&device, M * H * 4, .shared);
        defer out_buf.deinit();

        const x_s = try x_buf.asSliceMut(f32);
        const d_s = try delta_buf.asSliceMut(f32);
        const b_s = try base_buf.asSliceMut(u16);
        const r_s = try res_buf.asSliceMut(f32);

        for (0..x_s.len) |i| {
            x_s[i] = @as(f32, @floatFromInt(@as(i32, @intCast(i % 19)) - 9)) * 0.13;
            r_s[i] = @as(f32, @floatFromInt(@as(i32, @intCast(i % 13)) - 6)) * 0.21;
        }
        for (0..d_s.len) |i| d_s[i] = @as(f32, @floatFromInt(@as(i32, @intCast(i % 11)) - 5)) * 0.07;
        for (0..b_s.len) |i| {
            const tap = (i / H) % KS;
            const v: f32 = if (tap == 0) 1.0 + @as(f32, @floatFromInt(i % 5)) * 0.02 else @as(f32, @floatFromInt(@as(i32, @intCast(i % 7)) - 3)) * 0.05;
            b_s[i] = core.Bf16.fromF32(v).bits;
        }

        const ref_out = try allocator.alloc(f32, M * H);
        defer allocator.free(ref_out);

        for ([_]u32{ 0, 1 }) |side| {
            const p = DynConvParams{
                .m = M,
                .hidden = H,
                .group_size = G_SZ,
                .kernel_size = KS,
                .side = side,
                .add_residual = side,
            };
            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoder();
            enc.dispatchThreadsFast(
                &df_kernels.grouped_dyn_conv,
                .{ H, M, 1 },
                .{ H, 1, 1 },
                &.{
                    .{ .buffer = &x_buf, .index = 0 },
                    .{ .buffer = &delta_buf, .index = 1 },
                    .{ .buffer = &base_buf, .index = 2 },
                    .{ .buffer = &res_buf, .index = 3 },
                    .{ .buffer = &out_buf, .index = 4 },
                },
                &.{BytesBinding.fromValue(DynConvParams, &p, 5)},
            );
            enc.end();
            _ = try cmd.commitAndWait(null, "test_dflash2_conv");

            groupedDynConvRef(x_s, d_s, b_s, if (side == 1) r_s else null, M, H, G_SZ, KS, side, ref_out);
            const gpu_out = try out_buf.asSliceConst(f32);
            for (0..M * H) |i| {
                try std.testing.expectApproxEqAbs(ref_out[i], gpu_out[i], 1e-4);
            }
        }
    }

    // 2. Parallel Multi-Row Unembed Top-K (BF16 & Q8_0 Stage 1 + Stage 2) vs CPU exact Top-16
    {
        const M: usize = 7;
        const V: usize = 300; // non-multiple of 64 to exercise tail handling!
        const K: usize = 128;
        const TK: usize = 16;
        const num_tgs: usize = (V + 63) / 64;

        var x_buf = try Buffer.init(&device, M * K * 4, .shared);
        defer x_buf.deinit();
        var w_bf16_buf = try Buffer.init(&device, V * K * 2, .shared);
        defer w_bf16_buf.deinit();
        var w_q8_p = try Buffer.init(&device, V * K, .shared);
        defer w_q8_p.deinit();
        var w_q8_s = try Buffer.init(&device, V * (K / 32) * 2, .shared);
        defer w_q8_s.deinit();
        var p_vals = try Buffer.init(&device, M * num_tgs * TK * 4, .shared);
        defer p_vals.deinit();
        var p_ids = try Buffer.init(&device, M * num_tgs * TK * 4, .shared);
        defer p_ids.deinit();
        var out_vals = try Buffer.init(&device, M * TK * 4, .shared);
        defer out_vals.deinit();
        var out_ids = try Buffer.init(&device, M * TK * 4, .shared);
        defer out_ids.deinit();

        const xs = try x_buf.asSliceMut(f32);
        const ws = try w_bf16_buf.asSliceMut(u16);
        var rng: u64 = 0x517cc1b727220a95;
        for (0..xs.len) |i| {
            rng = rng *% 6364136223846793005 +% 1442695040888963407;
            const u = @as(f32, @floatFromInt(@as(u32, @truncate(rng >> 40)))) * (1.0 / 16777216.0) - 0.5;
            xs[i] = u * 1.5;
        }
        for (0..ws.len) |i| {
            rng = rng *% 6364136223846793005 +% 1442695040888963407;
            const u = @as(f32, @floatFromInt(@as(u32, @truncate(rng >> 40)))) * (1.0 / 16777216.0) - 0.5;
            ws[i] = core.Bf16.fromF32(u * 1.2).bits;
        }

        // Compute exact CPU top-16 for each row
        var ref_ids: [M * TK]u32 = undefined;
        var ref_vals: [M * TK]f32 = undefined;
        var row_logits: [V]f32 = undefined;
        for (0..M) |r| {
            for (0..V) |v| {
                var acc: f64 = 0.0;
                for (0..K) |k| {
                    acc += @as(f64, xs[r * K + k]) * @as(f64, (core.Bf16{ .bits = ws[v * K + k] }).toF32());
                }
                row_logits[v] = @floatCast(acc);
            }
            var used: [V]bool = @splat(false);
            for (0..TK) |rank| {
                var bv: f32 = -std.math.inf(f32);
                var bi: usize = 0;
                for (0..V) |v| {
                    if (!used[v] and row_logits[v] > bv) {
                        bv = row_logits[v];
                        bi = v;
                    }
                }
                used[bi] = true;
                ref_ids[r * TK + rank] = @intCast(bi);
                ref_vals[r * TK + rank] = bv;
            }
        }

        // Test BF16 Top-K
        const tp = UnembedTopKParams{
            .m = M,
            .vocab_size = V,
            .k = K,
            .num_tgs_per_row = num_tgs,
            .top_k = TK,
        };
        {
            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoder();
            enc.dispatchThreadgroupsFast(
                &df_kernels.unembed_topk_bf16_stage1,
                .{ num_tgs, 1, 1 },
                .{ 128, 1, 1 },
                &.{
                    .{ .buffer = &x_buf, .index = 0 },
                    .{ .buffer = &w_bf16_buf, .index = 1 },
                    .{ .buffer = &p_vals, .index = 2 },
                    .{ .buffer = &p_ids, .index = 3 },
                },
                &.{BytesBinding.fromValue(UnembedTopKParams, &tp, 4)},
            );
            enc.memoryBarrier();
            enc.dispatchThreadgroupsFast(
                &df_kernels.unembed_topk_stage2,
                .{ M, 1, 1 },
                .{ 256, 1, 1 },
                &.{
                    .{ .buffer = &p_vals, .index = 0 },
                    .{ .buffer = &p_ids, .index = 1 },
                    .{ .buffer = &out_vals, .index = 2 },
                    .{ .buffer = &out_ids, .index = 3 },
                },
                &.{BytesBinding.fromValue(UnembedTopKParams, &tp, 4)},
            );
            enc.end();
            _ = try cmd.commitAndWait(null, "test_dflash2_topk_bf16");

            const g_ids = try out_ids.asSliceConst(u32);
            const g_vals = try out_vals.asSliceConst(f32);
            for (0..M) |r| {
                try std.testing.expectEqual(ref_ids[r * TK], g_ids[r * TK]);
                for (0..TK) |rank| {
                    try std.testing.expectApproxEqAbs(ref_vals[r * TK + rank], g_vals[r * TK + rank], 0.05);
                }
            }
        }

        // Test Q8_0 Top-K
        if (ink_kernels.quantize_bf16_to_q8_0 != null) {
            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoder();
            ink_kernels.encodeQuantizeBf16ToQ8_0(&enc, &w_bf16_buf, 0, &w_q8_p, 0, &w_q8_s, 0, V, K);
            enc.memoryBarrier();
            enc.dispatchThreadgroupsFast(
                &df_kernels.unembed_topk_q8_0_stage1,
                .{ num_tgs, 1, 1 },
                .{ 128, 1, 1 },
                &.{
                    .{ .buffer = &x_buf, .index = 0 },
                    .{ .buffer = &w_q8_p, .index = 1 },
                    .{ .buffer = &w_q8_s, .index = 2 },
                    .{ .buffer = &p_vals, .index = 3 },
                    .{ .buffer = &p_ids, .index = 4 },
                },
                &.{BytesBinding.fromValue(UnembedTopKParams, &tp, 5)},
            );
            enc.memoryBarrier();
            enc.dispatchThreadgroupsFast(
                &df_kernels.unembed_topk_stage2,
                .{ M, 1, 1 },
                .{ 256, 1, 1 },
                &.{
                    .{ .buffer = &p_vals, .index = 0 },
                    .{ .buffer = &p_ids, .index = 1 },
                    .{ .buffer = &out_vals, .index = 2 },
                    .{ .buffer = &out_ids, .index = 3 },
                },
                &.{BytesBinding.fromValue(UnembedTopKParams, &tp, 4)},
            );
            enc.end();
            _ = try cmd.commitAndWait(null, "test_dflash2_topk_q8");

            const g_ids = try out_ids.asSliceConst(u32);
            const g_vals = try out_vals.asSliceConst(f32);
            for (0..M) |r| {
                try std.testing.expectEqual(ref_ids[r * TK], g_ids[r * TK]);
                for (0..TK) |rank| {
                    try std.testing.expectApproxEqAbs(ref_vals[r * TK + rank], g_vals[r * TK + rank], 0.15);
                }
            }
        }
    }

    // 3. Bilinear CandidateSelector GPU vs CPU oracle
    {
        const N_DRAFT: usize = 7;
        const TK: usize = 16;
        const R: usize = 256;
        const V: usize = 64;
        const ANCHOR: u32 = 5;

        var hp_buf = try Buffer.init(&device, N_DRAFT * R * 4, .shared);
        defer hp_buf.deinit();
        var cid_buf = try Buffer.init(&device, N_DRAFT * TK * 4, .shared);
        defer cid_buf.deinit();
        var cval_buf = try Buffer.init(&device, N_DRAFT * TK * 4, .shared);
        defer cval_buf.deinit();
        var pcb_buf = try Buffer.init(&device, V * R * 2, .shared);
        defer pcb_buf.deinit();
        var scb_buf = try Buffer.init(&device, V * R * 2, .shared);
        defer scb_buf.deinit();
        var toks_buf = try Buffer.init(&device, (N_DRAFT + 1) * 4, .shared);
        defer toks_buf.deinit();

        const hp = try hp_buf.asSliceMut(f32);
        const cids = try cid_buf.asSliceMut(u32);
        const cvals = try cval_buf.asSliceMut(f32);
        const pcb = try pcb_buf.asSliceMut(u16);
        const scb = try scb_buf.asSliceMut(u16);
        const toks = try toks_buf.asSliceMut(u32);
        toks[0] = ANCHOR;

        var rng: u64 = 0xabcdef0123456789;
        for (0..hp.len) |i| {
            rng = rng *% 6364136223846793005 +% 1442695040888963407;
            hp[i] = (@as(f32, @floatFromInt(@as(u32, @truncate(rng >> 40)))) * (1.0 / 16777216.0) - 0.5) * 0.8;
        }
        for (0..pcb.len) |i| {
            rng = rng *% 6364136223846793005 +% 1442695040888963407;
            pcb[i] = core.Bf16.fromF32((@as(f32, @floatFromInt(@as(u32, @truncate(rng >> 40)))) * (1.0 / 16777216.0) - 0.5) * 1.2).bits;
            rng = rng *% 6364136223846793005 +% 1442695040888963407;
            scb[i] = core.Bf16.fromF32((@as(f32, @floatFromInt(@as(u32, @truncate(rng >> 40)))) * (1.0 / 16777216.0) - 0.5) * 1.2).bits;
        }
        for (0..N_DRAFT) |s| {
            for (0..TK) |c| {
                cids[s * TK + c] = @intCast((s * 7 + c * 3) % V);
                cvals[s * TK + c] = 10.0 - @as(f32, @floatFromInt(c)) * 0.25;
            }
        }

        const sp = SelectorParams{
            .n_draft = N_DRAFT,
            .top_k = TK,
            .rank = R,
            .use_viterbi = 0,
            .softcap = 30.0,
            .softcap_before = 0,
        };
        var cmd = try device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoder();
        enc.dispatchThreadgroupsFast(
            &df_kernels.candidate_select,
            .{ 1, 1, 1 },
            .{ 256, 1, 1 },
            &.{
                .{ .buffer = &hp_buf, .index = 0 },
                .{ .buffer = &cid_buf, .index = 1 },
                .{ .buffer = &cval_buf, .index = 2 },
                .{ .buffer = &pcb_buf, .index = 3 },
                .{ .buffer = &scb_buf, .index = 4 },
                .{ .buffer = &toks_buf, .index = 5 },
            },
            &.{BytesBinding.fromValue(SelectorParams, &sp, 6)},
        );
        enc.end();
        _ = try cmd.commitAndWait(null, "test_dflash2_select");

        var ref_toks: [N_DRAFT]u32 = undefined;
        candidateSelectGreedyRef(ANCHOR, hp, cids, cvals, pcb, scb, N_DRAFT, TK, R, 30.0, false, &ref_toks);
        try std.testing.expectEqualSlices(u32, &ref_toks, toks[1 .. N_DRAFT + 1]);
    }

    // 4. concat_taps + init_block (norm_mode=2) vs CPU oracle
    {
        const M: usize = 3;
        const T: usize = 4;
        const H: usize = 32;
        const STRIDE: usize = 5;

        var taps_buf = try Buffer.init(&device, T * STRIDE * H * 4, .shared);
        defer taps_buf.deinit();
        var cat_buf = try Buffer.init(&device, M * T * H * 4, .shared);
        defer cat_buf.deinit();
        const ts = try taps_buf.asSliceMut(f32);
        for (0..ts.len) |i| ts[i] = @as(f32, @floatFromInt(i % 97)) * 0.03;

        const cp = ConcatTapsParams{
            .m = M,
            .hidden = H,
            .tap_count = T,
            .tap_stride_elems = STRIDE * H,
        };
        var cmd = try device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoder();
        enc.dispatchThreadgroupsFast(
            &df_kernels.concat_taps,
            .{ 1, M, 1 },
            .{ 256, 1, 1 },
            &.{
                .{ .buffer = &taps_buf, .index = 0 },
                .{ .buffer = &cat_buf, .index = 1 },
            },
            &.{BytesBinding.fromValue(ConcatTapsParams, &cp, 2)},
        );
        enc.end();
        _ = try cmd.commitAndWait(null, "test_dflash2_concat");

        const cs = try cat_buf.asSliceConst(f32);
        for (0..M) |tok| {
            for (0..T) |t| {
                for (0..H) |d| {
                    const exp = ts[(t * STRIDE + tok) * H + d];
                    try std.testing.expectApproxEqAbs(exp, cs[(tok * T + t) * H + d], 1e-6);
                }
            }
        }

        // init_block with fused embed_norm (norm_mode = 2)
        const B: usize = 4;
        const V: usize = 8;
        const ANCHOR: u32 = 2;
        const MASK: u32 = 6;
        var emb_buf = try Buffer.init(&device, V * H * 2, .shared);
        defer emb_buf.deinit();
        var nw_buf = try Buffer.init(&device, H * 2, .shared);
        defer nw_buf.deinit();
        var blk_buf = try Buffer.init(&device, B * H * 4, .shared);
        defer blk_buf.deinit();

        const es = try emb_buf.asSliceMut(u16);
        const nws = try nw_buf.asSliceMut(u16);
        for (0..es.len) |i| es[i] = core.Bf16.fromF32(@as(f32, @floatFromInt(@as(i32, @intCast(i % 17)) - 8)) * 0.25).bits;
        for (0..nws.len) |i| nws[i] = core.Bf16.fromF32(0.8 + @as(f32, @floatFromInt(i % 5)) * 0.1).bits;

        const ip = BlockInitParams{
            .block_size = B,
            .hidden = H,
            .anchor_tok = ANCHOR,
            .mask_token_id = MASK,
            .norm_mode = 2,
            .eps = 1e-6,
        };
        var cmd2 = try device.beginCommandBuffer();
        defer cmd2.deinit();
        var enc2 = try cmd2.beginComputeEncoder();
        enc2.dispatchThreadgroupsFast(
            &df_kernels.init_block,
            .{ B, 1, 1 },
            .{ 256, 1, 1 },
            &.{
                .{ .buffer = &emb_buf, .index = 0 },
                .{ .buffer = &nw_buf, .index = 1 },
                .{ .buffer = &blk_buf, .index = 2 },
            },
            &.{BytesBinding.fromValue(BlockInitParams, &ip, 3)},
        );
        enc2.end();
        _ = try cmd2.commitAndWait(null, "test_dflash2_init_block");

        const bs = try blk_buf.asSliceConst(f32);
        for (0..B) |b| {
            const tok: usize = if (b == 0) ANCHOR else MASK;
            var ss: f64 = 0.0;
            for (0..H) |d| {
                const v: f64 = (core.Bf16{ .bits = es[tok * H + d] }).toF32();
                ss += v * v;
            }
            const inv = 1.0 / @sqrt(ss / @as(f64, @floatFromInt(H)) + 1e-6);
            for (0..H) |d| {
                const v: f64 = (core.Bf16{ .bits = es[tok * H + d] }).toF32();
                const w: f64 = (core.Bf16{ .bits = nws[d] }).toF32();
                try std.testing.expectApproxEqAbs(@as(f32, @floatCast(v * inv * w)), bs[b * H + d], 1e-4);
            }
        }
    }

    // 5. head_norm_rope + non-causal sliding-window GQA SDPA vs CPU oracle
    {
        const B: usize = 4;
        const CTX: usize = 6;
        const CAP: usize = 8;
        const NH: usize = 4;
        const NKV: usize = 2;
        const HD: usize = 128;
        const WIN: usize = 4; // exercises sliding window truncation (ctx_start = 2)

        var q_buf = try Buffer.init(&device, B * NH * HD * 4, .shared);
        defer q_buf.deinit();
        var k_ctx_buf = try Buffer.init(&device, CAP * NKV * HD * 2, .shared);
        defer k_ctx_buf.deinit();
        var v_ctx_buf = try Buffer.init(&device, CAP * NKV * HD * 2, .shared);
        defer v_ctx_buf.deinit();
        var k_blk_buf = try Buffer.init(&device, B * NKV * HD * 4, .shared);
        defer k_blk_buf.deinit();
        var v_blk_buf = try Buffer.init(&device, B * NKV * HD * 4, .shared);
        defer v_blk_buf.deinit();
        var out_buf = try Buffer.init(&device, B * NH * HD * 4, .shared);
        defer out_buf.deinit();

        const qs = try q_buf.asSliceMut(f32);
        const kcs = try k_ctx_buf.asSliceMut(u16);
        const vcs = try v_ctx_buf.asSliceMut(u16);
        const kbs = try k_blk_buf.asSliceMut(f32);
        const vbs = try v_blk_buf.asSliceMut(f32);

        var rng: u64 = 0x13579bdf2468ace0;
        const nextF = struct {
            fn f(s: *u64) f32 {
                s.* = s.* *% 6364136223846793005 +% 1442695040888963407;
                return (@as(f32, @floatFromInt(@as(u32, @truncate(s.* >> 40)))) * (1.0 / 16777216.0) - 0.5) * 0.6;
            }
        }.f;
        for (0..qs.len) |i| qs[i] = nextF(&rng);
        for (0..kcs.len) |i| kcs[i] = core.Bf16.fromF32(nextF(&rng)).bits;
        for (0..vcs.len) |i| vcs[i] = core.Bf16.fromF32(nextF(&rng)).bits;
        for (0..kbs.len) |i| kbs[i] = nextF(&rng);
        for (0..vbs.len) |i| vbs[i] = nextF(&rng);

        const sp = SdpaParams{
            .block_size = B,
            .ctx_len = CTX,
            .num_heads = NH,
            .num_kv_heads = NKV,
            .head_dim = HD,
            .window_size = WIN,
            .is_sliding = 1,
            .cache_cap = CAP,
        };
        var cmd = try device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoder();
        enc.dispatchThreadgroupsFast(
            &df_kernels.sdpa,
            .{ NH, B, 1 },
            .{ 128, 1, 1 },
            &.{
                .{ .buffer = &q_buf, .index = 0 },
                .{ .buffer = &k_ctx_buf, .index = 1 },
                .{ .buffer = &v_ctx_buf, .index = 2 },
                .{ .buffer = &k_blk_buf, .index = 3 },
                .{ .buffer = &v_blk_buf, .index = 4 },
                .{ .buffer = &out_buf, .index = 5 },
            },
            &.{BytesBinding.fromValue(SdpaParams, &sp, 6)},
        );
        enc.end();
        _ = try cmd.commitAndWait(null, "test_dflash2_sdpa");

        const g_out = try out_buf.asSliceConst(f32);
        const scale = 1.0 / @sqrt(@as(f64, @floatFromInt(HD)));
        const ctx_start = CTX - WIN;
        const total_kv = WIN + B;
        var scores: [WIN + B]f64 = undefined;
        for (0..B) |tok| {
            for (0..NH) |h| {
                const kh = h / (NH / NKV);
                const q_off = (tok * NH + h) * HD;
                var m_max: f64 = -std.math.inf(f64);
                for (0..total_kv) |idx| {
                    var dot_v: f64 = 0.0;
                    if (idx < WIN) {
                        const slot = (ctx_start + idx) % CAP;
                        const k_off = (slot * NKV + kh) * HD;
                        for (0..HD) |d| dot_v += @as(f64, qs[q_off + d]) * @as(f64, (core.Bf16{ .bits = kcs[k_off + d] }).toF32());
                    } else {
                        const b_idx = idx - WIN;
                        const k_off = (b_idx * NKV + kh) * HD;
                        for (0..HD) |d| dot_v += @as(f64, qs[q_off + d]) * @as(f64, kbs[k_off + d]);
                    }
                    scores[idx] = dot_v * scale;
                    if (scores[idx] > m_max) m_max = scores[idx];
                }
                var sum_w: f64 = 0.0;
                for (0..total_kv) |idx| {
                    scores[idx] = @exp(scores[idx] - m_max);
                    sum_w += scores[idx];
                }
                for (0..HD) |d| {
                    var acc: f64 = 0.0;
                    for (0..total_kv) |idx| {
                        const w = scores[idx] / sum_w;
                        if (idx < WIN) {
                            const slot = (ctx_start + idx) % CAP;
                            acc += w * @as(f64, (core.Bf16{ .bits = vcs[(slot * NKV + kh) * HD + d] }).toF32());
                        } else {
                            const b_idx = idx - WIN;
                            acc += w * @as(f64, vbs[(b_idx * NKV + kh) * HD + d]);
                        }
                    }
                    try std.testing.expectApproxEqAbs(@as(f32, @floatCast(acc)), g_out[q_off + d], 1e-3);
                }
            }
        }
    }
}

test "dflash2: parallel_draft adaptive K controller matches oracle on M5 Max BF16 + DFlash2 timings" {
    const plain_ns: u64 = 13_860_000;
    const verify_ns = [8]u64{ 13_860_000, 16_160_000, 17_690_000, 19_260_000, 21_040_000, 24_070_000, 25_300_000, 26_500_000 };
    const draft_ns = [8]u64{ 0, 2_950_000, 3_000_000, 3_050_000, 3_100_000, 3_160_000, 3_230_000, 3_300_000 };

    const Regime = struct {
        p: [7]f64,
        max_regret: f64,
    };
    const regimes = [_]Regime{
        // Essay / moderate DFlash2 acceptance (~2.0 acc/rnd): optimal K=3..4 beats fixed K=7!
        .{ .p = .{ 0.68, 0.72, 0.72, 0.68, 0.66, 0.66, 0.66 }, .max_regret = 0.045 },
        // Coding / high DFlash2 acceptance (~2.5-3.0 acc/rnd): scales smoothly to K=4..7!
        .{ .p = .{ 0.78, 0.82, 0.75, 0.76, 0.78, 0.80, 0.82 }, .max_regret = 0.045 },
        // Very high acceptance (~4.5+ acc/rnd): locks onto K=7!
        .{ .p = .{ 0.88, 0.88, 0.88, 0.88, 0.88, 0.88, 0.88 }, .max_regret = 0.045 },
    };

    for (regimes) |rg| {
        var oracle_tps: f64 = 1e9 / @as(f64, @floatFromInt(plain_ns));
        for (1..8) |fk| {
            var e_acc: f64 = 0.0;
            var surv: f64 = 1.0;
            for (0..fk) |j| {
                surv *= rg.p[j];
                e_acc += surv;
            }
            const tps = (1.0 + e_acc) * 1e9 / @as(f64, @floatFromInt(draft_ns[fk] + verify_ns[fk]));
            if (tps > oracle_tps) oracle_tps = tps;
        }

        var sim = DSparkAdaptiveController{ .parallel_draft = true };
        sim.current_ctx_len = 500;
        sim.recordPlainDecodeNs(plain_ns);
        sim.recordOutcome(7, 3, draft_ns[7], verify_ns[7]);

        var rng: u64 = 0x55aa33cc77ee1199;
        var total_toks: usize = 0;
        var total_ns: u64 = 0;

        for (0..40) |_| {
            sim.resetForNewContextKeepDraftTimings();
            try std.testing.expect(sim.parallel_draft);
            sim.current_ctx_len = 500;
            var toks: usize = 0;
            while (toks < 256) {
                const k = sim.recommendedDraftLen(7);
                if (k == 0) {
                    sim.recordPlainDecodeNs(plain_ns);
                    toks += 1;
                    total_toks += 1;
                    total_ns += plain_ns;
                } else {
                    var acc: usize = 0;
                    while (acc < k) : (acc += 1) {
                        rng = rng *% 6364136223846793005 +% 1442695040888963407;
                        const u = @as(f64, @floatFromInt(rng >> 11)) * (1.0 / 9007199254740992.0);
                        if (u >= rg.p[acc]) break;
                    }
                    sim.recordOutcome(k, acc, draft_ns[k], verify_ns[k]);
                    toks += 1 + acc;
                    total_toks += 1 + acc;
                    total_ns += draft_ns[k] + verify_ns[k];
                }
            }
        }

        const auto_tps = @as(f64, @floatFromInt(total_toks)) * 1e9 / @as(f64, @floatFromInt(total_ns));
        const regret = (oracle_tps - auto_tps) / oracle_tps;
        try std.testing.expect(regret <= rg.max_regret);
    }
}

test "dflash2: Metal 4 Wave 1+2 fused dyn_conv_finish_rmsnorm, Split-K SDPA, stochastic selector, and Q2-G64+I8 rescore match CPU oracle" {
    var device = try Device.initDefault();
    defer device.deinit();

    var df_kernels = try DFlash2KernelLib.init(&device);
    defer df_kernels.deinit();

    // 1. Fused `dflash2_dyn_conv_finish_rmsnorm` vs CPU oracle (grouped_dyn_conv side=1 + residual + RMSNorm)
    {
        const M: usize = 8;
        const H: usize = 2304;
        const G: usize = 16;
        const KS: usize = 2;
        const NG: usize = H / G;
        const EPS: f32 = 1e-6;

        var x_buf = try Buffer.init(&device, M * H * 4, .shared);
        defer x_buf.deinit();
        var d_buf = try Buffer.init(&device, M * 2 * KS * NG * 4, .shared);
        defer d_buf.deinit();
        var bk_buf = try Buffer.init(&device, 2 * KS * H * 2, .shared);
        defer bk_buf.deinit();
        var res_buf = try Buffer.init(&device, M * H * 4, .shared);
        defer res_buf.deinit();
        var nw_buf = try Buffer.init(&device, H * 2, .shared);
        defer nw_buf.deinit();
        var out_res_buf = try Buffer.init(&device, M * H * 4, .shared);
        defer out_res_buf.deinit();
        var out_norm_buf = try Buffer.init(&device, M * H * 4, .shared);
        defer out_norm_buf.deinit();

        const xs = try x_buf.asSliceMut(f32);
        const ds = try d_buf.asSliceMut(f32);
        const bks = try bk_buf.asSliceMut(u16);
        const rss = try res_buf.asSliceMut(f32);
        const nws = try nw_buf.asSliceMut(u16);

        var rng: u64 = 0x9988776655443322;
        const nextF = struct {
            fn f(s: *u64) f32 {
                s.* = s.* *% 6364136223846793005 +% 1442695040888963407;
                return (@as(f32, @floatFromInt(@as(u32, @truncate(s.* >> 40)))) * (1.0 / 16777216.0) - 0.5) * 1.4;
            }
        }.f;
        for (0..xs.len) |i| xs[i] = nextF(&rng);
        for (0..ds.len) |i| ds[i] = nextF(&rng) * 0.3;
        for (0..bks.len) |i| bks[i] = core.Bf16.fromF32(nextF(&rng) * 0.5).bits;
        for (0..rss.len) |i| rss[i] = nextF(&rng);
        for (0..nws.len) |i| nws[i] = core.Bf16.fromF32(0.75 + nextF(&rng) * 0.25).bits;

        const p = DynConvFinishNormParams{
            .m = M,
            .hidden = H,
            .group_size = G,
            .kernel_size = KS,
            .eps = EPS,
        };
        var cmd = try device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoder();
        enc.dispatchThreadgroupsFast(
            &df_kernels.dyn_conv_finish_rmsnorm,
            .{ M, 1, 1 },
            .{ 256, 1, 1 },
            &.{
                .{ .buffer = &x_buf, .index = 0 },
                .{ .buffer = &d_buf, .index = 1 },
                .{ .buffer = &bk_buf, .index = 2 },
                .{ .buffer = &res_buf, .index = 3 },
                .{ .buffer = &nw_buf, .index = 4 },
                .{ .buffer = &out_res_buf, .index = 5 },
                .{ .buffer = &out_norm_buf, .index = 6 },
            },
            &.{BytesBinding.fromValue(DynConvFinishNormParams, &p, 7)},
        );
        enc.end();
        _ = try cmd.commitAndWait(null, "test_dflash2_dyn_conv_finish_norm");

        const ref_res = try std.testing.allocator.alloc(f32, M * H);
        defer std.testing.allocator.free(ref_res);
        groupedDynConvRef(xs, ds, bks, rss, M, H, G, KS, 1, ref_res);

        const g_res = try out_res_buf.asSliceConst(f32);
        const g_norm = try out_norm_buf.asSliceConst(f32);
        for (0..M) |t| {
            var ss: f64 = 0.0;
            for (0..H) |c| {
                const rv = ref_res[t * H + c];
                try std.testing.expectApproxEqAbs(rv, g_res[t * H + c], 1e-4);
                ss += @as(f64, rv) * @as(f64, rv);
            }
            const inv = 1.0 / @sqrt(ss / @as(f64, @floatFromInt(H)) + @as(f64, EPS));
            for (0..H) |c| {
                const w: f64 = (core.Bf16{ .bits = nws[c] }).toF32();
                const exp_n: f32 = @floatCast(@as(f64, ref_res[t * H + c]) * inv * w);
                try std.testing.expectApproxEqAbs(exp_n, g_norm[t * H + c], 2e-4);
            }
        }
    }

    // 2. Multi-query Shared-KV Split-K SDPA (`num_splits = 1, 4, 8`) vs exact FP64 CPU oracle
    {
        const B: usize = 8;
        const Q_ACT: usize = 7;
        const CTX: usize = 45;
        const CAP: usize = 64;
        const NH: usize = 8;
        const NKV: usize = 2;
        const HD: usize = 128;
        const WIN: usize = 33; // exercises sliding window truncation + non-multiple-of-4 tail

        var q_buf = try Buffer.init(&device, B * NH * HD * 4, .shared);
        defer q_buf.deinit();
        var k_ctx_buf = try Buffer.init(&device, CAP * NKV * HD * 2, .shared);
        defer k_ctx_buf.deinit();
        var v_ctx_buf = try Buffer.init(&device, CAP * NKV * HD * 2, .shared);
        defer v_ctx_buf.deinit();
        var k_blk_buf = try Buffer.init(&device, B * NKV * HD * 4, .shared);
        defer k_blk_buf.deinit();
        var v_blk_buf = try Buffer.init(&device, B * NKV * HD * 4, .shared);
        defer v_blk_buf.deinit();
        var out_buf = try Buffer.init(&device, B * NH * HD * 4, .shared);
        defer out_buf.deinit();
        var p_ml = try Buffer.init(&device, B * NH * MAX_DFLASH2_SDPA_SPLITS * 2 * 4, .private);
        defer p_ml.deinit();
        var p_acc = try Buffer.init(&device, B * NH * MAX_DFLASH2_SDPA_SPLITS * HD * 4, .private);
        defer p_acc.deinit();

        const qs = try q_buf.asSliceMut(f32);
        const kcs = try k_ctx_buf.asSliceMut(u16);
        const vcs = try v_ctx_buf.asSliceMut(u16);
        const kbs = try k_blk_buf.asSliceMut(f32);
        const vbs = try v_blk_buf.asSliceMut(f32);

        var rng: u64 = 0x2468ace013579bdf;
        const nextF = struct {
            fn f(s: *u64) f32 {
                s.* = s.* *% 6364136223846793005 +% 1442695040888963407;
                return (@as(f32, @floatFromInt(@as(u32, @truncate(s.* >> 40)))) * (1.0 / 16777216.0) - 0.5) * 0.7;
            }
        }.f;
        for (0..qs.len) |i| qs[i] = nextF(&rng);
        for (0..kcs.len) |i| kcs[i] = core.Bf16.fromF32(nextF(&rng)).bits;
        for (0..vcs.len) |i| vcs[i] = core.Bf16.fromF32(nextF(&rng)).bits;
        for (0..kbs.len) |i| kbs[i] = nextF(&rng);
        for (0..vbs.len) |i| vbs[i] = nextF(&rng);

        // Compute FP64 reference once
        const ref_out = try std.testing.allocator.alloc(f32, Q_ACT * NH * HD);
        defer std.testing.allocator.free(ref_out);
        const scale = 1.0 / @sqrt(@as(f64, @floatFromInt(HD)));
        const ctx_start = CTX - WIN;
        const total_kv = WIN + B;
        var scores: [WIN + B]f64 = undefined;
        for (0..Q_ACT) |tok| {
            for (0..NH) |h| {
                const kh = h / (NH / NKV);
                const q_off = (tok * NH + h) * HD;
                var m_max: f64 = -std.math.inf(f64);
                for (0..total_kv) |idx| {
                    var dot_v: f64 = 0.0;
                    if (idx < WIN) {
                        const slot = (ctx_start + idx) % CAP;
                        const k_off = (slot * NKV + kh) * HD;
                        for (0..HD) |d| dot_v += @as(f64, qs[q_off + d]) * @as(f64, (core.Bf16{ .bits = kcs[k_off + d] }).toF32());
                    } else {
                        const b_idx = idx - WIN;
                        const k_off = (b_idx * NKV + kh) * HD;
                        for (0..HD) |d| dot_v += @as(f64, qs[q_off + d]) * @as(f64, kbs[k_off + d]);
                    }
                    scores[idx] = dot_v * scale;
                    if (scores[idx] > m_max) m_max = scores[idx];
                }
                var sum_w: f64 = 0.0;
                for (0..total_kv) |idx| {
                    scores[idx] = @exp(scores[idx] - m_max);
                    sum_w += scores[idx];
                }
                for (0..HD) |d| {
                    var acc: f64 = 0.0;
                    for (0..total_kv) |idx| {
                        const w = scores[idx] / sum_w;
                        if (idx < WIN) {
                            const slot = (ctx_start + idx) % CAP;
                            acc += w * @as(f64, (core.Bf16{ .bits = vcs[(slot * NKV + kh) * HD + d] }).toF32());
                        } else {
                            const b_idx = idx - WIN;
                            acc += w * @as(f64, vbs[(b_idx * NKV + kh) * HD + d]);
                        }
                    }
                    ref_out[q_off + d] = @floatCast(acc);
                }
            }
        }

        for ([_]u32{ 1, 4, 8 }) |n_splits| {
            const sk_p = SdpaSplitKParams{
                .block_size = B,
                .q_active_m = Q_ACT,
                .ctx_len = CTX,
                .num_heads = NH,
                .num_kv_heads = NKV,
                .window_size = WIN,
                .is_sliding = 1,
                .cache_cap = CAP,
                .num_splits = n_splits,
            };
            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoder();
            enc.dispatchThreadgroupsFast(
                &df_kernels.sdpa_hd128_splitk,
                .{ NH, n_splits, 1 },
                .{ 128, 1, 1 },
                &.{
                    .{ .buffer = &q_buf, .index = 0 },
                    .{ .buffer = &k_ctx_buf, .index = 1 },
                    .{ .buffer = &v_ctx_buf, .index = 2 },
                    .{ .buffer = &k_blk_buf, .index = 3 },
                    .{ .buffer = &v_blk_buf, .index = 4 },
                    .{ .buffer = &out_buf, .index = 5 },
                    .{ .buffer = &p_ml, .index = 6 },
                    .{ .buffer = &p_acc, .index = 7 },
                },
                &.{BytesBinding.fromValue(SdpaSplitKParams, &sk_p, 8)},
            );
            if (n_splits > 1) {
                enc.memoryBarrier();
                enc.dispatchThreadgroupsFast(
                    &df_kernels.sdpa_splitk_combine,
                    .{ NH, Q_ACT, 1 },
                    .{ 128, 1, 1 },
                    &.{
                        .{ .buffer = &p_ml, .index = 0 },
                        .{ .buffer = &p_acc, .index = 1 },
                        .{ .buffer = &out_buf, .index = 2 },
                    },
                    &.{BytesBinding.fromValue(SdpaSplitKParams, &sk_p, 3)},
                );
            }
            enc.end();
            _ = try cmd.commitAndWait(null, "test_dflash2_sdpa_splitk");

            const g_out = try out_buf.asSliceConst(f32);
            for (0..ref_out.len) |i| {
                try std.testing.expectApproxEqAbs(ref_out[i], g_out[i], 1e-3);
            }
        }
    }

    // 3. Stochastic Bilinear CandidateSelector (`candidate_select_stoch` & `candidate_select_stoch_i8`)
    {
        const N_DRAFT: usize = 5;
        const TK: usize = 16;
        const R: usize = 256;
        const V: usize = 64;
        const ANCHOR: u32 = 3;

        var hp_buf = try Buffer.init(&device, N_DRAFT * R * 4, .shared);
        defer hp_buf.deinit();
        var cid_buf = try Buffer.init(&device, N_DRAFT * TK * 4, .shared);
        defer cid_buf.deinit();
        var cval_buf = try Buffer.init(&device, N_DRAFT * TK * 4, .shared);
        defer cval_buf.deinit();
        var pcb_buf = try Buffer.init(&device, V * R * 2, .shared);
        defer pcb_buf.deinit();
        var scb_buf = try Buffer.init(&device, V * R * 2, .shared);
        defer scb_buf.deinit();
        var pcb_i8_buf = try Buffer.init(&device, V * R, .shared);
        defer pcb_i8_buf.deinit();
        var psc_buf = try Buffer.init(&device, V * 4, .shared);
        defer psc_buf.deinit();
        var scb_i8_buf = try Buffer.init(&device, V * R, .shared);
        defer scb_i8_buf.deinit();
        var ssc_buf = try Buffer.init(&device, V * 4, .shared);
        defer ssc_buf.deinit();
        var toks_buf = try Buffer.init(&device, (N_DRAFT + 1) * 4, .shared);
        defer toks_buf.deinit();
        var dids_buf = try Buffer.init(&device, N_DRAFT * TK * 4, .shared);
        defer dids_buf.deinit();
        var dprobs_buf = try Buffer.init(&device, N_DRAFT * TK * 4, .shared);
        defer dprobs_buf.deinit();

        const hp = try hp_buf.asSliceMut(f32);
        const cids = try cid_buf.asSliceMut(u32);
        const cvals = try cval_buf.asSliceMut(f32);
        const pcb = try pcb_buf.asSliceMut(u16);
        const scb = try scb_buf.asSliceMut(u16);
        const pcb_i8 = try pcb_i8_buf.asSliceMut(i8);
        const psc = try psc_buf.asSliceMut(f32);
        const scb_i8 = try scb_i8_buf.asSliceMut(i8);
        const ssc = try ssc_buf.asSliceMut(f32);
        const toks = try toks_buf.asSliceMut(u32);
        toks[0] = ANCHOR;

        var rng: u64 = 0xdeadbeefcafebabe;
        const nextF = struct {
            fn f(s: *u64) f32 {
                s.* = s.* *% 6364136223846793005 +% 1442695040888963407;
                return (@as(f32, @floatFromInt(@as(u32, @truncate(s.* >> 40)))) * (1.0 / 16777216.0) - 0.5) * 0.9;
            }
        }.f;
        for (0..hp.len) |i| hp[i] = nextF(&rng);
        for (0..V) |v| {
            var pmax: f32 = 1e-6;
            var smax: f32 = 1e-6;
            for (0..R) |r| {
                const pv = nextF(&rng);
                const sv = nextF(&rng);
                pcb[v * R + r] = core.Bf16.fromF32(pv).bits;
                scb[v * R + r] = core.Bf16.fromF32(sv).bits;
                pmax = @max(pmax, @abs(pv));
                smax = @max(smax, @abs(sv));
            }
            psc[v] = pmax / 127.0;
            ssc[v] = smax / 127.0;
            for (0..R) |r| {
                const pf = (core.Bf16{ .bits = pcb[v * R + r] }).toF32();
                const sf = (core.Bf16{ .bits = scb[v * R + r] }).toF32();
                pcb_i8[v * R + r] = @intFromFloat(std.math.clamp(@round(pf / psc[v]), -127.0, 127.0));
                scb_i8[v * R + r] = @intFromFloat(std.math.clamp(@round(sf / ssc[v]), -127.0, 127.0));
            }
        }
        for (0..N_DRAFT) |s| {
            for (0..TK) |c| {
                cids[s * TK + c] = @intCast((s * 11 + c * 3) % V);
                cvals[s * TK + c] = 8.0 - @as(f32, @floatFromInt(c)) * 0.35;
            }
        }

        var sp = StochSelectorParams{
            .n_draft = N_DRAFT,
            .top_k = TK,
            .rank = R,
            .softcap = 30.0,
            .softcap_before = 0,
            .top_k_filter = 0,
            .inv_temp = 1.0,
            .top_p = 0.95,
            .min_p = 0.0,
        };
        sp.rand_u[0] = 0.12;
        sp.rand_u[1] = 0.55;
        sp.rand_u[2] = 0.87;
        sp.rand_u[3] = 0.03;
        sp.rand_u[4] = 0.41;

        var cmd = try device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoder();
        enc.dispatchThreadgroupsFast(
            &df_kernels.candidate_select_stoch,
            .{ 1, 1, 1 },
            .{ 256, 1, 1 },
            &.{
                .{ .buffer = &hp_buf, .index = 0 },
                .{ .buffer = &cid_buf, .index = 1 },
                .{ .buffer = &cval_buf, .index = 2 },
                .{ .buffer = &pcb_buf, .index = 3 },
                .{ .buffer = &scb_buf, .index = 4 },
                .{ .buffer = &toks_buf, .index = 5 },
                .{ .buffer = &dids_buf, .index = 6 },
                .{ .buffer = &dprobs_buf, .index = 7 },
            },
            &.{BytesBinding.fromValue(StochSelectorParams, &sp, 8)},
        );
        enc.end();
        _ = try cmd.commitAndWait(null, "test_dflash2_select_stoch");

        const g_toks = try toks_buf.asSliceConst(u32);
        const g_dids = try dids_buf.asSliceConst(u32);
        const g_dprobs = try dprobs_buf.asSliceConst(f32);
        for (0..N_DRAFT) |s| {
            var sum_p: f64 = 0.0;
            var found = false;
            for (0..TK) |c| {
                const pr = g_dprobs[s * TK + c];
                try std.testing.expect(pr >= 0.0 and pr <= 1.0001);
                sum_p += pr;
                if (pr > 0.0 and g_dids[s * TK + c] == g_toks[s + 1]) found = true;
            }
            try std.testing.expectApproxEqAbs(@as(f64, 1.0), sum_p, 1e-4);
            try std.testing.expect(found);
        }

        // Verify INT8 codebook stochastic selector also produces normalized valid distribution & matching top-1 mass
        var bf_toks_copy: [N_DRAFT]u32 = undefined;
        @memcpy(&bf_toks_copy, g_toks[1 .. N_DRAFT + 1]);
        toks[0] = ANCHOR;
        var cmd2 = try device.beginCommandBuffer();
        defer cmd2.deinit();
        var enc2 = try cmd2.beginComputeEncoder();
        enc2.dispatchThreadgroupsFast(
            &df_kernels.candidate_select_stoch_i8,
            .{ 1, 1, 1 },
            .{ 256, 1, 1 },
            &.{
                .{ .buffer = &hp_buf, .index = 0 },
                .{ .buffer = &cid_buf, .index = 1 },
                .{ .buffer = &cval_buf, .index = 2 },
                .{ .buffer = &pcb_i8_buf, .index = 3 },
                .{ .buffer = &psc_buf, .index = 4 },
                .{ .buffer = &scb_i8_buf, .index = 5 },
                .{ .buffer = &ssc_buf, .index = 6 },
                .{ .buffer = &toks_buf, .index = 7 },
                .{ .buffer = &dids_buf, .index = 8 },
                .{ .buffer = &dprobs_buf, .index = 9 },
            },
            &.{BytesBinding.fromValue(StochSelectorParams, &sp, 10)},
        );
        enc2.end();
        _ = try cmd2.commitAndWait(null, "test_dflash2_select_stoch_i8");

        const g2_toks = try toks_buf.asSliceConst(u32);
        const g2_dids = try dids_buf.asSliceConst(u32);
        const g2_dprobs = try dprobs_buf.asSliceConst(f32);
        for (0..N_DRAFT) |s| {
            var sum_p: f64 = 0.0;
            var found = false;
            for (0..TK) |c| {
                const pr = g2_dprobs[s * TK + c];
                try std.testing.expect(pr >= 0.0 and pr <= 1.0001);
                sum_p += pr;
                if (pr > 0.0 and g2_dids[s * TK + c] == g2_toks[s + 1]) found = true;
            }
            try std.testing.expectApproxEqAbs(@as(f64, 1.0), sum_p, 1e-4);
            try std.testing.expect(found);
        }
        try std.testing.expectEqual(bf_toks_copy[0], g2_toks[1]);
    }

    // 4. Q2-G64 NAX Screening + Stage-2 Top-64 + Exact HINT8-PC Rescore -> Exact Top-16 vs CPU Oracle
    if (df_kernels.unembed_q2g64_topk_stage1 != null) {
        const M: usize = 7;
        const V: usize = 1024;
        const K: usize = 256;
        const GROUPS: usize = K / 64;
        const TK: usize = 16;
        const CAND_K: usize = 64;
        const STAGE1_K: usize = 4;
        const NUM_TGS_Q2: usize = (V + 31) / 32;

        var x_f32_buf = try Buffer.init(&device, 8 * K * 4, .shared);
        defer x_f32_buf.deinit();
        var x_f16_buf = try Buffer.init(&device, 8 * K * 2, .shared);
        defer x_f16_buf.deinit();
        var w_i8_buf = try Buffer.init(&device, V * K, .shared);
        defer w_i8_buf.deinit();
        var w_s_buf = try Buffer.init(&device, V * 4, .shared);
        defer w_s_buf.deinit();
        var q2_w_buf = try Buffer.init(&device, V * (K / 4), .private);
        defer q2_w_buf.deinit();
        var q2_sb_buf = try Buffer.init(&device, V * GROUPS * 4, .private);
        defer q2_sb_buf.deinit();
        var p_vals = try Buffer.init(&device, M * NUM_TGS_Q2 * STAGE1_K * 4, .private);
        defer p_vals.deinit();
        var p_ids = try Buffer.init(&device, M * NUM_TGS_Q2 * STAGE1_K * 4, .private);
        defer p_ids.deinit();
        var c_ids_64 = try Buffer.init(&device, M * CAND_K * 4, .shared);
        defer c_ids_64.deinit();
        var out_ids = try Buffer.init(&device, M * TK * 4, .shared);
        defer out_ids.deinit();
        var out_vals = try Buffer.init(&device, M * TK * 4, .shared);
        defer out_vals.deinit();

        const xf32 = try x_f32_buf.asSliceMut(f32);
        const xf16 = try x_f16_buf.asSliceMut(f16);
        const wi8 = try w_i8_buf.asSliceMut(i8);
        const ws = try w_s_buf.asSliceMut(f32);

        @memset(xf32, 0.0);
        @memset(xf16, @as(f16, 0.0));
        var rng: u64 = 0x1122334455667788;
        const nextF = struct {
            fn f(s: *u64) f32 {
                s.* = s.* *% 6364136223846793005 +% 1442695040888963407;
                return (@as(f32, @floatFromInt(@as(u32, @truncate(s.* >> 40)))) * (1.0 / 16777216.0) - 0.5) * 1.0;
            }
        }.f;
        for (0..M * K) |i| {
            const v = nextF(&rng);
            xf32[i] = v;
            xf16[i] = @floatCast(v);
        }
        for (0..V) |r| {
            ws[r] = 0.004 + @abs(nextF(&rng)) * 0.008;
            for (0..K) |c| {
                const v = nextF(&rng) * 200.0;
                wi8[r * K + c] = @intFromFloat(std.math.clamp(@round(v), -127.0, 127.0));
            }
        }
        // Inject 16 clear high-logit winners per row (simulating peaked LM head distribution)
        for (0..M) |r| {
            for (0..TK) |k_idx| {
                const win_tok = (r * 97 + k_idx * 37 + 13) % V;
                ws[win_tok] = 0.02 + @as(f32, @floatFromInt(TK - k_idx)) * 0.002;
                for (0..K) |c| {
                    const sign: f32 = if (xf32[r * K + c] >= 0.0) 1.0 else -1.0;
                    const mag: f32 = @min(127.0, 40.0 + @abs(xf32[r * K + c]) * 120.0);
                    wi8[win_tok * K + c] = @intFromFloat(sign * mag);
                }
            }
        }

        const q2p = Q2ConvertParams{ .total_rows = V, .cols = K, .groups = GROUPS };
        const s1p = Q2TopKStage1Params{ .m = M, .vocab_size = V, .k = K, .groups = GROUPS, .num_tgs_per_row = NUM_TGS_Q2, .stage1_k = STAGE1_K };
        const s2p = TopKStage2K64Params{ .m = M, .total_partials = NUM_TGS_Q2 * STAGE1_K, .out_k = CAND_K };
        const rsp = I8RescoreTopKParams{ .rows = M, .k_dim = K, .cand_k = CAND_K, .out_k = TK, .vocab_size = V };

        var cmd = try device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoder();
        enc.dispatchThreadgroupsFast(
            &df_kernels.i8_to_q2_g64,
            .{ V, 1, 1 },
            .{ 128, 1, 1 },
            &.{
                .{ .buffer = &w_i8_buf, .index = 0 },
                .{ .buffer = &w_s_buf, .index = 1 },
                .{ .buffer = &q2_w_buf, .index = 2 },
                .{ .buffer = &q2_sb_buf, .index = 3 },
            },
            &.{BytesBinding.fromValue(Q2ConvertParams, &q2p, 4)},
        );
        enc.memoryBarrier();
        enc.dispatchThreadgroupsFast(
            &df_kernels.unembed_q2g64_topk_stage1.?,
            .{ NUM_TGS_Q2, 1, 1 },
            .{ 128, 1, 1 },
            &.{
                .{ .buffer = &x_f16_buf, .index = 0 },
                .{ .buffer = &q2_w_buf, .index = 1 },
                .{ .buffer = &q2_sb_buf, .index = 2 },
                .{ .buffer = &p_vals, .index = 3 },
                .{ .buffer = &p_ids, .index = 4 },
            },
            &.{BytesBinding.fromValue(Q2TopKStage1Params, &s1p, 5)},
        );
        enc.memoryBarrier();
        enc.dispatchThreadgroupsFast(
            &df_kernels.unembed_topk_stage2_k64,
            .{ M, 1, 1 },
            .{ 256, 1, 1 },
            &.{
                .{ .buffer = &p_vals, .index = 0 },
                .{ .buffer = &p_ids, .index = 1 },
                .{ .buffer = &c_ids_64, .index = 2 },
            },
            &.{BytesBinding.fromValue(TopKStage2K64Params, &s2p, 3)},
        );
        enc.memoryBarrier();
        enc.dispatchThreadgroupsFast(
            &df_kernels.i8_rescore_topk_fused_f32,
            .{ M, 1, 1 },
            .{ 512, 1, 1 },
            &.{
                .{ .buffer = &x_f32_buf, .index = 0 },
                .{ .buffer = &w_i8_buf, .index = 1 },
                .{ .buffer = &w_s_buf, .index = 2 },
                .{ .buffer = &c_ids_64, .index = 3 },
                .{ .buffer = &out_ids, .index = 4 },
                .{ .buffer = &out_vals, .index = 5 },
            },
            &.{BytesBinding.fromValue(I8RescoreTopKParams, &rsp, 6)},
        );
        enc.end();
        _ = try cmd.commitAndWait(null, "test_dflash2_q2_rescore");

        const g_ids = try out_ids.asSliceConst(u32);
        const g_vals = try out_vals.asSliceConst(f32);
        for (0..M) |r| {
            // Compute exact CPU INT8 per-channel top-1 and verify exact rescore logit for every returned Top-16 candidate!
            var ref_best_id: u32 = 0;
            var ref_best_val: f32 = -std.math.inf(f32);
            for (0..V) |v| {
                var acc: f64 = 0.0;
                for (0..K) |c| acc += @as(f64, xf32[r * K + c]) * @as(f64, @floatFromInt(wi8[v * K + c]));
                const sc: f32 = @floatCast(acc * @as(f64, ws[v]));
                if (sc > ref_best_val) {
                    ref_best_val = sc;
                    ref_best_id = @intCast(v);
                }
            }
            try std.testing.expectEqual(ref_best_id, g_ids[r * TK]);
            try std.testing.expectApproxEqAbs(ref_best_val, g_vals[r * TK], 2e-3);
            for (0..TK) |k_idx| {
                const tok = g_ids[r * TK + k_idx];
                var acc: f64 = 0.0;
                for (0..K) |c| acc += @as(f64, xf32[r * K + c]) * @as(f64, @floatFromInt(wi8[tok * K + c]));
                const exp_val: f32 = @floatCast(acc * @as(f64, ws[tok]));
                try std.testing.expectApproxEqAbs(exp_val, g_vals[r * TK + k_idx], 2e-3);
                if (k_idx > 0) {
                    try std.testing.expect(g_vals[r * TK + k_idx - 1] >= g_vals[r * TK + k_idx]);
                }
            }
        }
    }
}

test "dflash2: fused HINT8 prep, concat_taps_dyn, and Q2-G64 M16 kernels match reference" {
    var device = Device.initDefault() catch return error.SkipZigTest;
    defer device.deinit();
    var df_kernels = try DFlash2KernelLib.init(&device);
    defer df_kernels.deinit();
    var hk = try hint8_mod.Hint8KernelLib.init(&device);
    defer hk.deinit();
    var ik = try Inkling2KernelLib.init(&device);
    defer ik.deinit();

    var rng: u64 = 0x5566778899AABBCC;
    const nextF = struct {
        fn f(s: *u64) f32 {
            s.* = s.* *% 6364136223846793005 +% 1442695040888963407;
            return (@as(f32, @floatFromInt(@as(u32, @truncate(s.* >> 40)))) * (1.0 / 16777216.0) - 0.5) * 2.0;
        }
    }.f;

    const seed: u32 = hint8_mod.HINT8_SEED;

    // 1. Test dflash2_grouped_dyn_conv_prep_hint8 (Dual-FP16 M=8 & FP16 M=32 batched)
    {
        const H: usize = 2560;
        const G_SZ: usize = 256;
        const KS: usize = 3;
        const NG: usize = H / G_SZ;
        const CPROJ: usize = 2 * KS * NG;
        const B_BLK: usize = 8;
        const M: usize = 32;

        var x_buf = try Buffer.init(&device, M * H * 4, .shared);
        defer x_buf.deinit();
        var delta_buf = try Buffer.init(&device, M * CPROJ * 4, .shared);
        defer delta_buf.deinit();
        var base_buf = try Buffer.init(&device, 2 * KS * H * 2, .shared);
        defer base_buf.deinit();
        var tmp_conv = try Buffer.init(&device, M * H * 4, .shared);
        defer tmp_conv.deinit();
        var ref_dual = try Buffer.init(&device, 2 * B_BLK * H * 2, .shared);
        defer ref_dual.deinit();
        var got_dual = try Buffer.init(&device, 2 * B_BLK * H * 2, .shared);
        defer got_dual.deinit();
        var ref_f16 = try Buffer.init(&device, M * H * 2, .shared);
        defer ref_f16.deinit();
        var got_f16 = try Buffer.init(&device, M * H * 2, .shared);
        defer got_f16.deinit();

        for (try x_buf.asSliceMut(f32)) |*v| v.* = nextF(&rng);
        for (try delta_buf.asSliceMut(f32)) |*v| v.* = nextF(&rng) * 0.25;
        for (try base_buf.asSliceMut(u16)) |*v| {
            const f: f32 = nextF(&rng) * 0.5;
            v.* = @truncate(@as(u32, @bitCast(f)) >> 16);
        }

        var cmd = try device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoder();

        // M=8 Dual-FP16 reference vs fused
        const cp_ref8 = DynConvParams{ .m = B_BLK, .hidden = H, .group_size = G_SZ, .kernel_size = KS, .side = 0, .add_residual = 0 };
        enc.dispatchThreadsFast(&df_kernels.grouped_dyn_conv, .{ H, B_BLK, 1 }, .{ 256, 1, 1 }, &.{
            .{ .buffer = &x_buf, .index = 0 },
            .{ .buffer = &delta_buf, .index = 1 },
            .{ .buffer = &base_buf, .index = 2 },
            .{ .buffer = &x_buf, .index = 3 },
            .{ .buffer = &tmp_conv, .index = 4 },
        }, &.{BytesBinding.fromValue(DynConvParams, &cp_ref8, 5)});
        enc.memoryBarrier();
        hk.encodeRotateToDualFp16(&enc, &tmp_conv, 0, false, &ref_dual, 0, B_BLK, H, seed);

        const cp_f8 = DynConvPrepHint8Params{
            .m = B_BLK,
            .hidden = H,
            .group_size = G_SZ,
            .kernel_size = KS,
            .block_stride = B_BLK,
            .num_blocks = H / 256,
            .seed = seed,
            .out_mode = 0,
        };
        enc.dispatchThreadgroupsFast(&df_kernels.grouped_dyn_conv_prep_hint8, .{ H / 256, 2, 1 }, .{ 128, 1, 1 }, &.{
            .{ .buffer = &x_buf, .index = 0 },
            .{ .buffer = &delta_buf, .index = 1 },
            .{ .buffer = &base_buf, .index = 2 },
            .{ .buffer = &got_dual, .index = 3 },
        }, &.{BytesBinding.fromValue(DynConvPrepHint8Params, &cp_f8, 4)});
        enc.memoryBarrier();

        // Batched FP16 reference vs fused
        const cp_ref16 = DynConvBatchedParams{ .m = M, .hidden = H, .group_size = G_SZ, .kernel_size = KS, .side = 0, .add_residual = 0, .block_size = B_BLK };
        enc.dispatchThreadsFast(&df_kernels.grouped_dyn_conv_batched, .{ H, M, 1 }, .{ 256, 1, 1 }, &.{
            .{ .buffer = &x_buf, .index = 0 },
            .{ .buffer = &delta_buf, .index = 1 },
            .{ .buffer = &base_buf, .index = 2 },
            .{ .buffer = &x_buf, .index = 3 },
            .{ .buffer = &tmp_conv, .index = 4 },
        }, &.{BytesBinding.fromValue(DynConvBatchedParams, &cp_ref16, 5)});
        enc.memoryBarrier();
        hk.encodeRotateToF16(&enc, &tmp_conv, 0, false, &ref_f16, 0, M, H, seed);

        const cp_f16 = DynConvPrepHint8Params{
            .m = M,
            .hidden = H,
            .group_size = G_SZ,
            .kernel_size = KS,
            .block_stride = B_BLK,
            .num_blocks = H / 256,
            .seed = seed,
            .out_mode = 1,
        };
        enc.dispatchThreadgroupsFast(&df_kernels.grouped_dyn_conv_prep_hint8, .{ H / 256, M / 4, 1 }, .{ 128, 1, 1 }, &.{
            .{ .buffer = &x_buf, .index = 0 },
            .{ .buffer = &delta_buf, .index = 1 },
            .{ .buffer = &base_buf, .index = 2 },
            .{ .buffer = &got_f16, .index = 3 },
        }, &.{BytesBinding.fromValue(DynConvPrepHint8Params, &cp_f16, 4)});
        enc.end();
        _ = try cmd.commitAndWait(null, "test_fused_conv_prep");

        const rd = try ref_dual.asSliceConst(f16);
        const gd = try got_dual.asSliceConst(f16);
        var max_diff_d: f32 = 0.0;
        for (rd, gd) |a, b| {
            const d = @abs(@as(f32, a) - @as(f32, b));
            if (d > max_diff_d) max_diff_d = d;
        }
        try std.testing.expect(max_diff_d < 1e-3);

        const rf = try ref_f16.asSliceConst(f16);
        const gf = try got_f16.asSliceConst(f16);
        var max_diff_f: f32 = 0.0;
        for (rf, gf) |a, b| {
            const d = @abs(@as(f32, a) - @as(f32, b));
            if (d > max_diff_f) max_diff_f = d;
        }
        try std.testing.expect(max_diff_f < 1e-3);
    }

    // 2. Test dflash2_swiglu_hint8 & dflash2_fwht256_f32_and_f16
    {
        const M: usize = 8;
        const K: usize = 2560;
        var g_buf = try Buffer.init(&device, M * K * 4, .shared);
        defer g_buf.deinit();
        var u_buf = try Buffer.init(&device, M * K * 4, .shared);
        defer u_buf.deinit();
        var tmp_s = try Buffer.init(&device, M * K * 4, .shared);
        defer tmp_s.deinit();
        var ref_dual = try Buffer.init(&device, 2 * M * K * 2, .shared);
        defer ref_dual.deinit();
        var got_dual = try Buffer.init(&device, 2 * M * K * 2, .shared);
        defer got_dual.deinit();
        var ref_r32 = try Buffer.init(&device, M * K * 4, .shared);
        defer ref_r32.deinit();
        var got_r32 = try Buffer.init(&device, M * K * 4, .shared);
        defer got_r32.deinit();
        var ref_r16 = try Buffer.init(&device, M * K * 2, .shared);
        defer ref_r16.deinit();
        var got_r16 = try Buffer.init(&device, M * K * 2, .shared);
        defer got_r16.deinit();

        for (try g_buf.asSliceMut(f32)) |*v| v.* = nextF(&rng) * 2.0;
        for (try u_buf.asSliceMut(f32)) |*v| v.* = nextF(&rng) * 2.0;

        var cmd = try device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoder();

        const ref_sw_p = kernels_mod.ElemParams{ .count = M * K };
        enc.dispatchThreadsFast(&ik.dspark_swiglu, .{ M * K, 1, 1 }, .{ 256, 1, 1 }, &.{
            .{ .buffer = &g_buf, .index = 0 },
            .{ .buffer = &u_buf, .index = 1 },
            .{ .buffer = &tmp_s, .index = 2 },
        }, &.{BytesBinding.fromValue(kernels_mod.ElemParams, &ref_sw_p, 3)});
        enc.memoryBarrier();
        hk.encodeRotateToDualFp16(&enc, &tmp_s, 0, false, &ref_dual, 0, M, K, seed);

        const sw_p = SwiGluHint8Params{ .m = M, .k = K, .num_blocks = K / 256, .seed = seed, .out_mode = 0 };
        enc.dispatchThreadgroupsFast(&df_kernels.swiglu_hint8, .{ K / 256, 2, 1 }, .{ 128, 1, 1 }, &.{
            .{ .buffer = &g_buf, .index = 0 },
            .{ .buffer = &u_buf, .index = 1 },
            .{ .buffer = &got_dual, .index = 2 },
        }, &.{BytesBinding.fromValue(SwiGluHint8Params, &sw_p, 3)});

        hk.encodeRotateToF32(&enc, &g_buf, 0, false, &ref_r32, 0, M, K, seed);
        hk.encodeRotateToF16(&enc, &g_buf, 0, false, &ref_r16, 0, M, K, seed);
        const fw_p = FwhtDualOutParams{ .m = M, .k = K, .num_blocks = K / 256, .seed = seed };
        enc.dispatchThreadgroupsFast(&df_kernels.fwht256_f32_and_f16, .{ K / 256, 2, 1 }, .{ 128, 1, 1 }, &.{
            .{ .buffer = &g_buf, .index = 0 },
            .{ .buffer = &got_r32, .index = 1 },
            .{ .buffer = &got_r16, .index = 2 },
        }, &.{BytesBinding.fromValue(FwhtDualOutParams, &fw_p, 3)});
        enc.end();
        _ = try cmd.commitAndWait(null, "test_fused_swiglu_fwht");

        for (try ref_dual.asSliceConst(f16), try got_dual.asSliceConst(f16)) |a, b| {
            try std.testing.expect(@abs(@as(f32, a) - @as(f32, b)) < 2e-3);
        }
        for (try ref_r32.asSliceConst(f32), try got_r32.asSliceConst(f32)) |a, b| {
            try std.testing.expectApproxEqAbs(a, b, 1e-5);
        }
        for (try ref_r16.asSliceConst(f16), try got_r16.asSliceConst(f16)) |a, b| {
            try std.testing.expectEqual(a, b);
        }
    }

    // 3. Test dflash2_concat_taps_dyn
    {
        const T: usize = 5;
        const STRIDE_M: usize = 12;
        const ROW_OFF: usize = 3;
        const ING_M: usize = 4;
        const H: usize = 256;

        var taps = try Buffer.init(&device, T * STRIDE_M * H * 4, .shared);
        defer taps.deinit();
        var ref_out = try Buffer.init(&device, ING_M * T * H * 4, .shared);
        defer ref_out.deinit();
        var dyn_out = try Buffer.init(&device, 8 * T * H * 4, .shared);
        defer dyn_out.deinit();
        var meta_buf = try Buffer.init(&device, @sizeOf(StepMeta), .shared);
        defer meta_buf.deinit();

        for (try taps.asSliceMut(f32)) |*v| v.* = nextF(&rng);
        for (try dyn_out.asSliceMut(f32)) |*v| v.* = 999.0;
        (try meta_buf.asSliceMut(StepMeta))[0] = .{
            .ingest_m = ING_M,
            .tap_row_off = ROW_OFF,
            .tap_stride_elems = STRIDE_M * H,
        };

        var cmd = try device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoder();
        const cp_ref = ConcatTapsParams{ .m = ING_M, .hidden = H, .tap_count = T, .tap_stride_elems = STRIDE_M * H };
        enc.dispatchThreadgroupsFast(&df_kernels.concat_taps, .{ (T * H / 4 + 255) / 256, ING_M, 1 }, .{ 256, 1, 1 }, &.{
            .{ .buffer = &taps, .offset = ROW_OFF * H * 4, .index = 0 },
            .{ .buffer = &ref_out, .index = 1 },
        }, &.{BytesBinding.fromValue(ConcatTapsParams, &cp_ref, 2)});
        const cp_dyn = ConcatTapsParams{ .m = 8, .hidden = H, .tap_count = T, .tap_stride_elems = 0 };
        enc.dispatchThreadgroupsFast(&df_kernels.concat_taps_dyn, .{ (T * H / 4 + 255) / 256, 8, 1 }, .{ 256, 1, 1 }, &.{
            .{ .buffer = &taps, .offset = 0, .index = 0 },
            .{ .buffer = &dyn_out, .index = 1 },
            .{ .buffer = &meta_buf, .index = 3 },
        }, &.{BytesBinding.fromValue(ConcatTapsParams, &cp_dyn, 2)});
        enc.end();
        _ = try cmd.commitAndWait(null, "test_concat_taps_dyn");

        const rs = try ref_out.asSliceConst(f32);
        const ds = try dyn_out.asSliceConst(f32);
        for (rs, 0..) |v, i| try std.testing.expectEqual(v, ds[i]);
        for (ds[ING_M * T * H ..]) |v| try std.testing.expectEqual(@as(f32, 0.0), v);
    }

    // 4. Test dflash2_unembed_q2g64_topk_stage1_m16 (M=12 vs M=8 + M=4)
    if (df_kernels.unembed_q2g64_topk_stage1 != null and df_kernels.unembed_q2g64_topk_stage1_m16 != null) {
        const M: usize = 12;
        const V: usize = 512;
        const K: usize = 256;
        const GROUPS: usize = K / 64;
        const NUM_TGS: usize = (V + 31) / 32;
        const S1K: usize = 4;

        var x16 = try Buffer.init(&device, 16 * K * 2, .shared);
        defer x16.deinit();
        var wi8 = try Buffer.init(&device, V * K, .shared);
        defer wi8.deinit();
        var ws = try Buffer.init(&device, V * 4, .shared);
        defer ws.deinit();
        var q2w = try Buffer.init(&device, V * (K / 4), .private);
        defer q2w.deinit();
        var q2sb = try Buffer.init(&device, V * GROUPS * 4, .private);
        defer q2sb.deinit();
        var pv_ref = try Buffer.init(&device, M * NUM_TGS * S1K * 4, .shared);
        defer pv_ref.deinit();
        var pi_ref = try Buffer.init(&device, M * NUM_TGS * S1K * 4, .shared);
        defer pi_ref.deinit();
        var pv_m16 = try Buffer.init(&device, M * NUM_TGS * S1K * 4, .shared);
        defer pv_m16.deinit();
        var pi_m16 = try Buffer.init(&device, M * NUM_TGS * S1K * 4, .shared);
        defer pi_m16.deinit();

        for (try x16.asSliceMut(f16)) |*v| v.* = @floatCast(nextF(&rng));
        for (try wi8.asSliceMut(i8)) |*v| v.* = @intFromFloat(std.math.clamp(@round(nextF(&rng) * 100.0), -127.0, 127.0));
        for (try ws.asSliceMut(f32)) |*v| v.* = 0.005 + @abs(nextF(&rng)) * 0.01;

        var cmd = try device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoder();
        const q2p = Q2ConvertParams{ .total_rows = V, .cols = K, .groups = GROUPS };
        enc.dispatchThreadgroupsFast(&df_kernels.i8_to_q2_g64, .{ V, 1, 1 }, .{ 128, 1, 1 }, &.{
            .{ .buffer = &wi8, .index = 0 },
            .{ .buffer = &ws, .index = 1 },
            .{ .buffer = &q2w, .index = 2 },
            .{ .buffer = &q2sb, .index = 3 },
        }, &.{BytesBinding.fromValue(Q2ConvertParams, &q2p, 4)});
        enc.memoryBarrier();

        const p8 = Q2TopKStage1Params{ .m = 8, .vocab_size = V, .k = K, .groups = GROUPS, .num_tgs_per_row = NUM_TGS, .stage1_k = S1K };
        enc.dispatchThreadgroupsFast(&df_kernels.unembed_q2g64_topk_stage1.?, .{ NUM_TGS, 1, 1 }, .{ 128, 1, 1 }, &.{
            .{ .buffer = &x16, .offset = 0, .index = 0 },
            .{ .buffer = &q2w, .index = 1 },
            .{ .buffer = &q2sb, .index = 2 },
            .{ .buffer = &pv_ref, .offset = 0, .index = 3 },
            .{ .buffer = &pi_ref, .offset = 0, .index = 4 },
        }, &.{BytesBinding.fromValue(Q2TopKStage1Params, &p8, 5)});
        const p4 = Q2TopKStage1Params{ .m = 4, .vocab_size = V, .k = K, .groups = GROUPS, .num_tgs_per_row = NUM_TGS, .stage1_k = S1K };
        enc.dispatchThreadgroupsFast(&df_kernels.unembed_q2g64_topk_stage1.?, .{ NUM_TGS, 1, 1 }, .{ 128, 1, 1 }, &.{
            .{ .buffer = &x16, .offset = 8 * K * 2, .index = 0 },
            .{ .buffer = &q2w, .index = 1 },
            .{ .buffer = &q2sb, .index = 2 },
            .{ .buffer = &pv_ref, .offset = 8 * NUM_TGS * S1K * 4, .index = 3 },
            .{ .buffer = &pi_ref, .offset = 8 * NUM_TGS * S1K * 4, .index = 4 },
        }, &.{BytesBinding.fromValue(Q2TopKStage1Params, &p4, 5)});
        const p12 = Q2TopKStage1Params{ .m = M, .vocab_size = V, .k = K, .groups = GROUPS, .num_tgs_per_row = NUM_TGS, .stage1_k = S1K };
        enc.dispatchThreadgroupsFast(&df_kernels.unembed_q2g64_topk_stage1_m16.?, .{ NUM_TGS, 1, 1 }, .{ 128, 1, 1 }, &.{
            .{ .buffer = &x16, .offset = 0, .index = 0 },
            .{ .buffer = &q2w, .index = 1 },
            .{ .buffer = &q2sb, .index = 2 },
            .{ .buffer = &pv_m16, .offset = 0, .index = 3 },
            .{ .buffer = &pi_m16, .offset = 0, .index = 4 },
        }, &.{BytesBinding.fromValue(Q2TopKStage1Params, &p12, 5)});
        enc.end();
        _ = try cmd.commitAndWait(null, "test_q2_m16");

        const vr = try pv_ref.asSliceConst(f32);
        const ir = try pi_ref.asSliceConst(u32);
        const vm = try pv_m16.asSliceConst(f32);
        const im = try pi_m16.asSliceConst(u32);
        for (vr, vm, ir, im) |a, b, ia, ib| {
            try std.testing.expectEqual(ia, ib);
            try std.testing.expectApproxEqAbs(a, b, 1e-4);
        }
    }

    // 5. Test dflash2_concat_taps_batched & dflash2_head_norm_rope_ingest_batched (2 slots)
    {
        const T: usize = 5;
        const STRIDE_M: usize = 16;
        const H: usize = 256;
        const KV_H: usize = 4;
        const HD: usize = 128;
        const KV_DIM: usize = KV_H * HD;
        const CAP: usize = 32;
        const SLOTS: usize = 2;

        var taps = try Buffer.init(&device, T * STRIDE_M * H * 4, .shared);
        defer taps.deinit();
        var cat_ref = try Buffer.init(&device, 5 * T * H * 4, .shared);
        defer cat_ref.deinit();
        var cat_bat = try Buffer.init(&device, 5 * T * H * 4, .shared);
        defer cat_bat.deinit();
        var k_in = try Buffer.init(&device, 5 * KV_DIM * 4, .shared);
        defer k_in.deinit();
        var v_in = try Buffer.init(&device, 5 * KV_DIM * 4, .shared);
        defer v_in.deinit();
        var nw = try Buffer.init(&device, HD * 2, .shared);
        defer nw.deinit();
        var kc_ref = try Buffer.init(&device, SLOTS * CAP * KV_DIM * 2, .shared);
        defer kc_ref.deinit();
        var vc_ref = try Buffer.init(&device, SLOTS * CAP * KV_DIM * 2, .shared);
        defer vc_ref.deinit();
        var kc_bat = try Buffer.init(&device, SLOTS * CAP * KV_DIM * 2, .shared);
        defer kc_bat.deinit();
        var vc_bat = try Buffer.init(&device, SLOTS * CAP * KV_DIM * 2, .shared);
        defer vc_bat.deinit();

        for (try taps.asSliceMut(f32)) |*v| v.* = nextF(&rng);
        for (try k_in.asSliceMut(f32)) |*v| v.* = nextF(&rng);
        for (try v_in.asSliceMut(f32)) |*v| v.* = nextF(&rng);
        for (try nw.asSliceMut(u16)) |*v| {
            const f: f32 = 0.8 + @abs(nextF(&rng)) * 0.4;
            v.* = @truncate(@as(u32, @bitCast(f)) >> 16);
        }
        @memset(try kc_ref.asSliceMut(u16), 0);
        @memset(try vc_ref.asSliceMut(u16), 0);
        @memset(try kc_bat.asSliceMut(u16), 0);
        @memset(try vc_bat.asSliceMut(u16), 0);

        // Slot 0: 3 rows starting at tap row 1 -> pos 5..7; Slot 1: 2 rows starting at tap row 7 -> pos 12..13
        var cmd = try device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoder();

        const cp0 = ConcatTapsParams{ .m = 3, .hidden = H, .tap_count = T, .tap_stride_elems = STRIDE_M * H };
        enc.dispatchThreadgroupsFast(&df_kernels.concat_taps, .{ (T * H / 4 + 255) / 256, 3, 1 }, .{ 256, 1, 1 }, &.{
            .{ .buffer = &taps, .offset = 1 * H * 4, .index = 0 },
            .{ .buffer = &cat_ref, .offset = 0, .index = 1 },
        }, &.{BytesBinding.fromValue(ConcatTapsParams, &cp0, 2)});
        const cp1 = ConcatTapsParams{ .m = 2, .hidden = H, .tap_count = T, .tap_stride_elems = STRIDE_M * H };
        enc.dispatchThreadgroupsFast(&df_kernels.concat_taps, .{ (T * H / 4 + 255) / 256, 2, 1 }, .{ 256, 1, 1 }, &.{
            .{ .buffer = &taps, .offset = 7 * H * 4, .index = 0 },
            .{ .buffer = &cat_ref, .offset = 3 * T * H * 4, .index = 1 },
        }, &.{BytesBinding.fromValue(ConcatTapsParams, &cp1, 2)});

        var cbp = BatchConcatTapsParams{ .m = 5, .hidden = H, .tap_count = T, .tap_stride_elems = STRIDE_M * H };
        cbp.src_rows[0] = 1;
        cbp.src_rows[1] = 2;
        cbp.src_rows[2] = 3;
        cbp.src_rows[3] = 7;
        cbp.src_rows[4] = 8;
        enc.dispatchThreadgroupsFast(&df_kernels.concat_taps_batched, .{ (T * H / 4 + 255) / 256, 5, 1 }, .{ 256, 1, 1 }, &.{
            .{ .buffer = &taps, .offset = 0, .index = 0 },
            .{ .buffer = &cat_bat, .offset = 0, .index = 1 },
        }, &.{BytesBinding.fromValue(BatchConcatTapsParams, &cbp, 2)});

        const rp0 = RopeParams{ .m = 3, .num_heads = KV_H, .head_dim = HD, .start_pos = 5, .cache_cap = CAP, .write_to_cache = 1, .rope_theta = 10000.0, .eps = 1e-6 };
        enc.dispatchThreadgroupsFast(&df_kernels.head_norm_rope, .{ KV_H, 3, 1 }, .{ 128, 1, 1 }, &.{
            .{ .buffer = &k_in, .offset = 0, .index = 0 },
            .{ .buffer = &nw, .index = 1 },
            .{ .buffer = &v_in, .offset = 0, .index = 2 },
            .{ .buffer = &kc_ref, .offset = 0, .index = 3 },
            .{ .buffer = &vc_ref, .offset = 0, .index = 4 },
        }, &.{BytesBinding.fromValue(RopeParams, &rp0, 5)});
        const rp1 = RopeParams{ .m = 2, .num_heads = KV_H, .head_dim = HD, .start_pos = 12, .cache_cap = CAP, .write_to_cache = 1, .rope_theta = 10000.0, .eps = 1e-6 };
        enc.dispatchThreadgroupsFast(&df_kernels.head_norm_rope, .{ KV_H, 2, 1 }, .{ 128, 1, 1 }, &.{
            .{ .buffer = &k_in, .offset = 3 * KV_DIM * 4, .index = 0 },
            .{ .buffer = &nw, .index = 1 },
            .{ .buffer = &v_in, .offset = 3 * KV_DIM * 4, .index = 2 },
            .{ .buffer = &kc_ref, .offset = CAP * KV_DIM * 2, .index = 3 },
            .{ .buffer = &vc_ref, .offset = CAP * KV_DIM * 2, .index = 4 },
        }, &.{BytesBinding.fromValue(RopeParams, &rp1, 5)});

        var irp = BatchIngestRopeParams{
            .kv_slot_stride_elems = CAP * KV_DIM,
            .m = 5,
            .num_heads = KV_H,
            .head_dim = HD,
            .cache_cap = CAP,
            .rope_theta = 10000.0,
            .eps = 1e-6,
        };
        irp.dst_slot[0] = 0;
        irp.dst_slot[1] = 0;
        irp.dst_slot[2] = 0;
        irp.dst_slot[3] = 1;
        irp.dst_slot[4] = 1;
        irp.dst_pos[0] = 5;
        irp.dst_pos[1] = 6;
        irp.dst_pos[2] = 7;
        irp.dst_pos[3] = 12;
        irp.dst_pos[4] = 13;
        enc.dispatchThreadgroupsFast(&df_kernels.head_norm_rope_ingest_batched, .{ KV_H, 5, 1 }, .{ 128, 1, 1 }, &.{
            .{ .buffer = &k_in, .offset = 0, .index = 0 },
            .{ .buffer = &nw, .index = 1 },
            .{ .buffer = &v_in, .offset = 0, .index = 2 },
            .{ .buffer = &kc_bat, .offset = 0, .index = 3 },
            .{ .buffer = &vc_bat, .offset = 0, .index = 4 },
        }, &.{BytesBinding.fromValue(BatchIngestRopeParams, &irp, 5)});

        enc.end();
        _ = try cmd.commitAndWait(null, "test_batch_ingest_parity");

        for (try cat_ref.asSliceConst(f32), try cat_bat.asSliceConst(f32)) |a, b| try std.testing.expectEqual(a, b);
        for (try kc_ref.asSliceConst(u16), try kc_bat.asSliceConst(u16)) |a, b| try std.testing.expectEqual(a, b);
        for (try vc_ref.asSliceConst(u16), try vc_bat.asSliceConst(u16)) |a, b| try std.testing.expectEqual(a, b);
    }
}
