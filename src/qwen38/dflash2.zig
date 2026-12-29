const std = @import("std");
const Io = std.Io;
const core = @import("../core/mod.zig");
const metal = @import("../metal/mod.zig");
const generation = @import("../generation/mod.zig");
const wsp = @import("../conversion/wsp.zig");
const gdn_cpu = @import("gdn_cpu.zig");
const gdn_metal = @import("gdn_metal.zig");
const q38p_io = @import("q38p_io.zig");

const CoreError = core.CoreError;
const MetalError = core.MetalError;
const Device = metal.Device;
const Buffer = metal.Buffer;
const StorageMode = metal.StorageMode;
const Library = metal.Library;
const Pipeline = metal.Pipeline;
const ComputeEncoder = metal.ComputeEncoder;
const BytesBinding = metal.BytesBinding;
const BufferSlice = metal.BufferSlice;
const PhotonKernelLib = metal.PhotonKernelLib;
const Int8KernelLib = metal.int8_kernels.Int8KernelLib;
const StreamingSafetensors = wsp.StreamingSafetensors;

const Qwen38KernelLib = gdn_metal.Qwen38KernelLib;
const WeightPrecision = gdn_metal.WeightPrecision;
const MetalLinearWeight = gdn_metal.MetalLinearWeight;
const AdaptiveSuffixDrafter = generation.AdaptiveSuffixDrafter;
const SuffixProposal = generation.SuffixProposal;
const SamplingConfig = generation.SamplingConfig;
const SplitMix64 = generation.SplitMix64;

extern "c" fn pthread_mutex_lock(mutex: *std.c.pthread_mutex_t) c_int;
extern "c" fn pthread_mutex_unlock(mutex: *std.c.pthread_mutex_t) c_int;
extern "c" fn pthread_cond_wait(cond: *std.c.pthread_cond_t, mutex: *std.c.pthread_mutex_t) c_int;
extern "c" fn pthread_cond_signal(cond: *std.c.pthread_cond_t) c_int;
extern "c" fn pthread_cond_broadcast(cond: *std.c.pthread_cond_t) c_int;

/// Precompiled Metal library bytes for `kernels/qwen38_dflash2.metal`, built by `build.zig`.
pub const qwen38_dflash2_metallib_bytes: []const u8 = @embedFile("qwen38_dflash2_metallib");

pub const MAX_DFLASH2_BLOCK: usize = 16;
pub const MAX_DFLASH2_TAPS: usize = 8;
pub const MAX_DFLASH2_TOP_K: usize = 32;

pub const DFlash2Error = error{
    InvalidConfig,
    InvalidBlockSize,
    InvalidTapCount,
    InvalidTokenId,
    InvalidShape,
    InvalidRollback,
    TensorCountMismatch,
    TensorShapeMismatch,
} || gdn_metal.MetalRuntimeError || wsp.Error || std.mem.Allocator.Error || generation.SamplerError;

// ============================================================================
// 1. Exact DFlash-2 Architecture Config (`incoai/Qwen3.8-27B-DFlash2`)
// ============================================================================

pub const DFlash2Config = struct {
    vocab_size: usize = 248_320,
    hidden_size: usize = 5120,
    intermediate_size: usize = 17_408,
    num_hidden_layers: usize = 5,
    num_attention_heads: usize = 32,
    num_key_value_heads: usize = 8,
    head_dim: usize = 128,
    rms_norm_eps: f32 = 1e-6,
    rope_theta: f32 = 10_000_000.0,
    sliding_window: usize = 2048,
    num_target_layers: usize = 64,
    block_size: usize = 8,
    conv_group_size: usize = 16,
    conv_kernel_size: usize = 2,
    mask_token_id: u32 = 248_070,
    selector_rank: usize = 256,
    selector_top_k: usize = 16,
    num_target_taps: usize = 5,
    target_layer_ids: [MAX_DFLASH2_TAPS]usize = .{ 5, 19, 33, 47, 61, 0, 0, 0 },

    pub fn qDim(self: DFlash2Config) usize {
        return self.num_attention_heads * self.head_dim;
    }

    pub fn kvDim(self: DFlash2Config) usize {
        return self.num_key_value_heads * self.head_dim;
    }

    pub fn fcInDim(self: DFlash2Config) usize {
        return self.num_target_taps * self.hidden_size;
    }

    pub fn convNumGroups(self: DFlash2Config) usize {
        return self.hidden_size / self.conv_group_size;
    }

    pub fn convProjOutDim(self: DFlash2Config) usize {
        return 2 * self.conv_kernel_size * self.convNumGroups();
    }

    pub fn draftLen(self: DFlash2Config) usize {
        return self.block_size - 1;
    }

    pub fn targetLayers(self: *const DFlash2Config) []const usize {
        return self.target_layer_ids[0..self.num_target_taps];
    }

    pub fn expectedTensorCount(self: DFlash2Config) usize {
        return 6 + 15 * self.num_hidden_layers;
    }

    pub fn expectedQ4RfrtTensorCount(self: DFlash2Config) usize {
        // 1 config.json + 2 global norms + 4 global (i8 + scales) + L * (6 f32 + 9 * 2 i8/scales)
        return 11 + 24 * self.num_hidden_layers;
    }

    pub fn toConfigJson(self: *const DFlash2Config, allocator: std.mem.Allocator) (DFlash2Error || std.mem.Allocator.Error)![]u8 {
        try self.validate();
        var ids_buf: [128]u8 = undefined;
        var ids_len: usize = 0;
        for (self.targetLayers(), 0..) |tid, i| {
            const piece = if (i == 0)
                std.fmt.bufPrint(ids_buf[ids_len..], "{d}", .{tid}) catch return error.InvalidConfig
            else
                std.fmt.bufPrint(ids_buf[ids_len..], ",{d}", .{tid}) catch return error.InvalidConfig;
            ids_len += piece.len;
        }
        return try std.fmt.allocPrint(
            allocator,
            "{{\"vocab_size\":{d},\"hidden_size\":{d},\"intermediate_size\":{d},\"num_hidden_layers\":{d},\"num_attention_heads\":{d},\"num_key_value_heads\":{d},\"head_dim\":{d},\"rms_norm_eps\":{e},\"rope_theta\":{e},\"sliding_window\":{d},\"num_target_layers\":{d},\"dflash_config\":{{\"block_size\":{d},\"conv_group_size\":{d},\"conv_kernel_size\":{d},\"mask_token_id\":{d},\"selector_rank\":{d},\"selector_top_k\":{d},\"target_layer_ids\":[{s}]}}}}",
            .{
                self.vocab_size,
                self.hidden_size,
                self.intermediate_size,
                self.num_hidden_layers,
                self.num_attention_heads,
                self.num_key_value_heads,
                self.head_dim,
                self.rms_norm_eps,
                self.rope_theta,
                self.sliding_window,
                self.num_target_layers,
                self.block_size,
                self.conv_group_size,
                self.conv_kernel_size,
                self.mask_token_id,
                self.selector_rank,
                self.selector_top_k,
                ids_buf[0..ids_len],
            },
        );
    }

    pub fn validate(self: DFlash2Config) DFlash2Error!void {
        if (self.vocab_size == 0 or self.hidden_size == 0 or self.intermediate_size == 0) return error.InvalidConfig;
        if (self.num_hidden_layers == 0) return error.InvalidConfig;
        if (self.num_attention_heads == 0 or self.num_key_value_heads == 0) return error.InvalidConfig;
        if ((self.num_attention_heads % self.num_key_value_heads) != 0) return error.InvalidConfig;
        if (self.head_dim == 0 or (self.head_dim % 2) != 0 or self.head_dim > 256) return error.InvalidConfig;
        if (self.sliding_window == 0) return error.InvalidConfig;
        if (self.block_size < 2 or self.block_size > MAX_DFLASH2_BLOCK) return error.InvalidBlockSize;
        if (self.sliding_window < self.block_size) return error.InvalidConfig;
        if (self.conv_kernel_size != 2) return error.InvalidConfig;
        if (self.conv_group_size == 0 or (self.hidden_size % self.conv_group_size) != 0) return error.InvalidConfig;
        if (self.selector_rank == 0) return error.InvalidConfig;
        if (self.selector_top_k == 0 or self.selector_top_k > MAX_DFLASH2_TOP_K or self.selector_top_k > self.vocab_size) {
            return error.InvalidConfig;
        }
        if (self.num_target_taps == 0 or self.num_target_taps > MAX_DFLASH2_TAPS) return error.InvalidTapCount;
        if (self.mask_token_id >= self.vocab_size) return error.InvalidConfig;
        if (!std.math.isFinite(self.rms_norm_eps) or self.rms_norm_eps <= 0.0) return error.InvalidConfig;
        if (!std.math.isFinite(self.rope_theta) or self.rope_theta <= 0.0) return error.InvalidConfig;
    }

    pub fn parseFromConfigJson(allocator: std.mem.Allocator, json_bytes: []const u8) DFlash2Error!DFlash2Config {
        var parsed = std.json.parseFromSlice(std.json.Value, allocator, json_bytes, .{}) catch return error.InvalidConfig;
        defer parsed.deinit();
        const root = switch (parsed.value) {
            .object => |o| o,
            else => return error.InvalidConfig,
        };

        var cfg = DFlash2Config{};
        if (jsonUsize(root, "vocab_size")) |v| cfg.vocab_size = v;
        if (jsonUsize(root, "hidden_size")) |v| cfg.hidden_size = v;
        if (jsonUsize(root, "intermediate_size")) |v| cfg.intermediate_size = v;
        if (jsonUsize(root, "num_hidden_layers")) |v| cfg.num_hidden_layers = v;
        if (jsonUsize(root, "num_attention_heads")) |v| cfg.num_attention_heads = v;
        if (jsonUsize(root, "num_key_value_heads")) |v| cfg.num_key_value_heads = v;
        if (jsonUsize(root, "head_dim")) |v| cfg.head_dim = v;
        if (jsonF32(root, "rms_norm_eps")) |v| cfg.rms_norm_eps = v;
        if (jsonF32(root, "rope_theta")) |v| cfg.rope_theta = v;
        if (root.get("rope_parameters")) |rp| {
            if (rp == .object) {
                if (jsonF32(rp.object, "rope_theta")) |v| cfg.rope_theta = v;
            }
        }
        if (jsonUsize(root, "sliding_window")) |v| cfg.sliding_window = v;
        if (jsonUsize(root, "num_target_layers")) |v| cfg.num_target_layers = v;

        if (root.get("dflash_config")) |dc_val| {
            if (dc_val == .object) {
                const dc = dc_val.object;
                if (jsonUsize(dc, "block_size")) |v| cfg.block_size = v;
                if (jsonUsize(dc, "conv_group_size")) |v| cfg.conv_group_size = v;
                if (jsonUsize(dc, "conv_kernel_size")) |v| cfg.conv_kernel_size = v;
                if (jsonUsize(dc, "mask_token_id")) |v| {
                    cfg.mask_token_id = std.math.cast(u32, v) orelse return error.InvalidConfig;
                }
                if (jsonUsize(dc, "selector_rank")) |v| cfg.selector_rank = v;
                if (jsonUsize(dc, "selector_top_k")) |v| cfg.selector_top_k = v;
                if (dc.get("target_layer_ids")) |tids| {
                    if (tids == .array) {
                        if (tids.array.items.len == 0 or tids.array.items.len > MAX_DFLASH2_TAPS) {
                            return error.InvalidTapCount;
                        }
                        cfg.num_target_taps = tids.array.items.len;
                        cfg.target_layer_ids = @splat(0);
                        for (tids.array.items, 0..) |item, i| {
                            cfg.target_layer_ids[i] = switch (item) {
                                .integer => |iv| if (iv >= 0) @intCast(iv) else return error.InvalidConfig,
                                else => return error.InvalidConfig,
                            };
                        }
                    }
                }
            }
        }

        try cfg.validate();
        return cfg;
    }
};

fn jsonUsize(obj: std.json.ObjectMap, key: []const u8) ?usize {
    const v = obj.get(key) orelse return null;
    return switch (v) {
        .integer => |iv| if (iv >= 0) std.math.cast(usize, iv) else null,
        else => null,
    };
}

fn jsonF32(obj: std.json.ObjectMap, key: []const u8) ?f32 {
    const v = obj.get(key) orelse return null;
    return switch (v) {
        .float => |fv| @floatCast(fv),
        .integer => |iv| @floatFromInt(iv),
        else => null,
    };
}

// ============================================================================
// 2. Metal 4 Kernel ABI & Library (`kernels/qwen38_dflash2.metal`)
// ============================================================================

pub const DFlash2DynConv2Params = extern struct {
    seq_len: u32,
    hidden_size: u32,
    group_size: u32,
    num_groups: u32,
    stage: u32,
    add_residual: u32,
    _pad0: u32 = 0,
    _pad1: u32 = 0,
};

pub const DFlash2KvRingParams = extern struct {
    count: u32,
    n_kv_heads: u32,
    head_dim: u32,
    start_pos: u32,
    ring_cap: u32,
    mode: u32,
    _pad0: u32 = 0,
    _pad1: u32 = 0,
};

pub const DFlash2NonCausalSwaParams = extern struct {
    q_len: u32,
    ctx_len: u32,
    ring_cap: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    scale: f32,
    num_splits: u32 = 1,
};

pub const DFlash2SwaSplitCombineParams = extern struct {
    q_len: u32,
    n_heads: u32,
    head_dim: u32,
    num_splits: u32,
};

pub const MAX_DFLASH2_SWA_SPLITS: usize = 16;

pub const MAX_DFLASH2_TOPK_SPLITS: usize = 16;

pub const DFlash2TopKParams = extern struct {
    rows: u32,
    vocab_size: u32,
    top_k: u32,
    num_splits: u32 = 1,
    tail_len: u32 = 0,
    tail_vocab_base: u32 = 0,
    _pad0: u32 = 0,
    _pad1: u32 = 0,
};

pub const DFlash2ConcatTapsParams = extern struct {
    count: u32,
    num_taps: u32,
    hidden_size: u32,
    _pad: u32 = 0,
};

pub const DFlash2EmbedA8G64Params = extern struct {
    seq_len: u32,
    d: u32,
    groups: u32,
    _pad: u32 = 0,
};

pub const DFlash2PostConvNormParams = extern struct {
    seq_len: u32,
    hidden_size: u32,
    group_size: u32,
    num_groups: u32,
    eps: f32,
    write_f16: u32,
    f16_row_offset: u32,
    f16_row_count: u32,
};

pub const DFlash2RmsNormDualParams = extern struct {
    seq_len: u32,
    hidden_size: u32,
    eps: f32,
    write_f16: u32,
};

pub const DFlash2QkNormRopeParams = extern struct {
    seq_len: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    pos_offset: u32,
    eps: f32,
    rope_theta: f32,
    _pad: u32 = 0,
};

pub const DFlash2QuantRowParams = extern struct {
    rows: u32,
    cols: u32,
};

pub const DFlash2IngestKvAppendParams = extern struct {
    count: u32,
    n_kv_heads: u32,
    head_dim: u32,
    start_pos: u32,
    ring_cap: u32,
    eps: f32,
    rope_theta: f32,
    _pad: u32 = 0,
};

pub const DFlash2NaxM16Params = extern struct {
    m: u32,
    n: u32,
    k: u32,
    _pad: u32 = 0,
};

pub const DFlash2NaxQkvM16Params = extern struct {
    m: u32,
    n_q: u32,
    n_kv: u32,
    k: u32,
};

pub const DFlash2Q4ConvertParams = extern struct {
    total_rows: u32,
    cols: u32,
    groups: u32,
    _pad: u32 = 0,
};

pub const DFlash2Q4MatmulParams = extern struct {
    m: u32,
    n: u32,
    k: u32,
    groups: u32,
};

pub const DFlash2Q4QkvParams = extern struct {
    m: u32,
    n_q: u32,
    n_kv: u32,
    k: u32,
    groups: u32,
    _pad0: u32 = 0,
    _pad1: u32 = 0,
    _pad2: u32 = 0,
};

pub const DFlash2BatchConvPreParams = extern struct {
    num_slots: u32,
    block_size: u32,
    hidden_size: u32,
    group_size: u32,
    num_groups: u32,
    vec4: u32,
    _pad0: u32 = 0,
    _pad1: u32 = 0,
};

pub const DFlash2BatchPostConvNormParams = extern struct {
    num_slots: u32,
    block_size: u32,
    hidden_size: u32,
    group_size: u32,
    num_groups: u32,
    eps: f32,
    write_f16: u32,
    f16_row_offset: u32,
    f16_row_count: u32,
    pack_noise_f32: u32,
    _pad0: u32 = 0,
    _pad1: u32 = 0,
};

pub const DFlash2QkNormRopeBatchParams = extern struct {
    num_slots: u32,
    block_size: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    eps: f32,
    rope_theta: f32,
    _pad: u32 = 0,
    pos_offsets: [8]u32 = @splat(0),
};

pub const DFlash2RescoreTopKParams = extern struct {
    rows: u32,
    k_dim: u32,
    cand_k: u32,
    out_k: u32,
    vocab_size: u32,
    _pad0: u32 = 0,
    _pad1: u32 = 0,
    _pad2: u32 = 0,
};

pub const DFlash2RotateDualParams = extern struct {
    rows: u32,
    k: u32,
    num_blocks: u32,
    seed: u32,
};

comptime {
    std.debug.assert(@sizeOf(DFlash2DynConv2Params) == 32);
    std.debug.assert(@sizeOf(DFlash2KvRingParams) == 32);
    std.debug.assert(@sizeOf(DFlash2NonCausalSwaParams) == 32);
    std.debug.assert(@sizeOf(DFlash2SwaSplitCombineParams) == 16);
    std.debug.assert(@sizeOf(DFlash2TopKParams) == 32);
    std.debug.assert(@sizeOf(DFlash2ConcatTapsParams) == 16);
    std.debug.assert(@sizeOf(DFlash2EmbedA8G64Params) == 16);
    std.debug.assert(@sizeOf(DFlash2PostConvNormParams) == 32);
    std.debug.assert(@sizeOf(DFlash2RmsNormDualParams) == 16);
    std.debug.assert(@sizeOf(DFlash2QkNormRopeParams) == 32);
    std.debug.assert(@sizeOf(DFlash2IngestKvAppendParams) == 32);
    std.debug.assert(@sizeOf(DFlash2NaxM16Params) == 16);
    std.debug.assert(@sizeOf(DFlash2NaxQkvM16Params) == 16);
    std.debug.assert(@sizeOf(DFlash2Q4ConvertParams) == 16);
    std.debug.assert(@sizeOf(DFlash2Q4MatmulParams) == 16);
    std.debug.assert(@sizeOf(DFlash2Q4QkvParams) == 32);
    std.debug.assert(@sizeOf(DFlash2BatchConvPreParams) == 32);
    std.debug.assert(@sizeOf(DFlash2BatchPostConvNormParams) == 48);
    std.debug.assert(@sizeOf(DFlash2QkNormRopeBatchParams) == 64);
    std.debug.assert(@sizeOf(DFlash2RescoreTopKParams) == 32);
    std.debug.assert(@sizeOf(DFlash2RotateDualParams) == 16);
}

fn checkedU32(val: usize) MetalError!u32 {
    return std.math.cast(u32, val) orelse error.InvalidThreadgroupSize;
}

pub const DFlash2KernelLib = struct {
    library: Library,
    dyn_conv2_f32: Pipeline,
    dyn_conv2_pre_f16: Pipeline,
    dyn_conv2_post_rmsnorm_dual: Pipeline,
    rmsnorm_dual: Pipeline,
    qk_rmsnorm_rope_f32: Pipeline,
    qk_rmsnorm_rope_hd128_f32: Pipeline,
    ingest_knorm_rope_append_f16: Pipeline,
    ingest_knorm_rope_append_hd128_f16: Pipeline,
    kv_ring_op_f32: Pipeline,
    kv_ring_append_f32_to_f16: Pipeline,
    kv_ring_copy_f16: Pipeline,
    noncausal_swa_sdpa_f32: Pipeline,
    noncausal_swa_sdpa_f16kv: Pipeline,
    noncausal_swa_sdpa_f16kv_nax_hd128: ?Pipeline,
    noncausal_swa_sdpa_f16kv_nax_hd128_f16out: ?Pipeline,
    noncausal_swa_sdpa_split_combine_f32: Pipeline,
    noncausal_swa_sdpa_split_combine_f16out: Pipeline,
    topk_f32: Pipeline,
    topk_splitv_stage1_f32: Pipeline,
    topk_splitv_stage2_f32: Pipeline,
    topk_f16: Pipeline,
    topk_splitv_stage1_f16: Pipeline,
    rotate_hint8_b256_dual_f32_f16: Pipeline,
    concat_taps_f32: Pipeline,
    embed_lookup_a8g64: Pipeline,
    gemv_i8_smallm_f32: Pipeline,
    nax_f16_i8_16x32_f32: ?Pipeline,
    nax_f16_i8_32x32_f32: ?Pipeline,
    nax_f16_i8_qkv_16x32_f32: ?Pipeline,
    nax_f16_i8_qkv_32x32_f32: ?Pipeline,
    nax_f16_i8_swiglu_16x64_f16: ?Pipeline,
    nax_f16_i8_swiglu_16x32_sg8_f16: ?Pipeline,
    nax_f16_i8_swiglu_32x32_sg4_k128_f16: ?Pipeline,
    quantize_row_f16_to_i8_pc: ?Pipeline,
    nax_i8_w8a8_pc_16x32_sg4_k128_f32: ?Pipeline,
    nax_i8_w8a8_pc_16x32_sg8_k64_f32: ?Pipeline,
    nax_i8_w8a8_pc_32x32_sg8_k64_f32: ?Pipeline,
    nax_i8_w8a8_pc_qkv_32x32_sg8_k64_f32: ?Pipeline,
    nax_i8_w8a8_pc_swiglu_32x32_sg8_k64_f16: ?Pipeline,
    i8_to_q4_g64: Pipeline,
    i8_to_q2_g64: Pipeline,
    gemv_q4g64_smallm_f32: Pipeline,
    i8_rescore_batch_f32: Pipeline,
    rescore_sort_topk_f32: Pipeline,
    i8_rescore_topk_fused_f32: Pipeline,
    dyn_conv2_pre_batch_f16: Pipeline,
    dyn_conv2_post_rmsnorm_dual_batch: Pipeline,
    qk_rmsnorm_rope_hd128_batch_f32: Pipeline,
    nax_f16_q4g64_16x64_f32: ?Pipeline,
    nax_f16_q4g64_32x64_f32: ?Pipeline,
    nax_f16_q4g64_qkv_16x64_f32: ?Pipeline,
    nax_f16_q4g64_qkv_32x64_f32: ?Pipeline,
    nax_f16_q4g64_swiglu_16x64_f16: ?Pipeline,
    nax_f16_q4g64_swiglu_32x64_f16: ?Pipeline,
    nax_f16_q2g64_16x64_f32: ?Pipeline,
    nax_f16_q2g64_32x64_f32: ?Pipeline,
    nax_f16_q4g64_64x32_f32: ?Pipeline,
    nax_f16_q4g64_qkv_64x32_f32: ?Pipeline,
    nax_f16_q4g64_swiglu_64x32_f16: ?Pipeline,
    nax_f16_q2g64_64x32_f32: ?Pipeline,
    nax_f16_q4g64_16x64_f16: ?Pipeline,
    nax_f16_q4g64_32x64_f16: ?Pipeline,
    nax_f16_q4g64_64x32_f16: ?Pipeline,
    nax_f16_q2g64_16x64_f16: ?Pipeline,
    nax_f16_q2g64_32x64_f16: ?Pipeline,
    nax_f16_q2g64_64x32_f16: ?Pipeline,
    device_supports_nax: bool,

    pub fn init(device: *Device) MetalError!DFlash2KernelLib {
        return initFromData(device, qwen38_dflash2_metallib_bytes);
    }

    pub fn initFromData(device: *Device, metallib_bytes: []const u8) MetalError!DFlash2KernelLib {
        var lib: DFlash2KernelLib = undefined;
        lib.library = try device.loadLibraryFromData(metallib_bytes);
        errdefer lib.library.deinit();

        const hw_nax = device.info.supports_apple10 and device.info.supports_metal4;
        lib.device_supports_nax = hw_nax;

        const jobs = [_]Pipeline.ParallelJob{
            .{ .fn_name = "dflash2_dyn_conv2_f32", .dst_req = &lib.dyn_conv2_f32 },
            .{ .fn_name = "dflash2_dyn_conv2_pre_f16", .dst_req = &lib.dyn_conv2_pre_f16 },
            .{ .fn_name = "dflash2_dyn_conv2_post_rmsnorm_dual", .dst_req = &lib.dyn_conv2_post_rmsnorm_dual },
            .{ .fn_name = "dflash2_rmsnorm_dual", .dst_req = &lib.rmsnorm_dual },
            .{ .fn_name = "dflash2_qk_rmsnorm_rope_f32", .dst_req = &lib.qk_rmsnorm_rope_f32 },
            .{ .fn_name = "dflash2_qk_rmsnorm_rope_hd128_f32", .dst_req = &lib.qk_rmsnorm_rope_hd128_f32 },
            .{ .fn_name = "dflash2_ingest_knorm_rope_append_f16", .dst_req = &lib.ingest_knorm_rope_append_f16 },
            .{ .fn_name = "dflash2_ingest_knorm_rope_append_hd128_f16", .dst_req = &lib.ingest_knorm_rope_append_hd128_f16 },
            .{ .fn_name = "dflash2_kv_ring_op_f32", .dst_req = &lib.kv_ring_op_f32 },
            .{ .fn_name = "dflash2_kv_ring_append_f32_to_f16", .dst_req = &lib.kv_ring_append_f32_to_f16 },
            .{ .fn_name = "dflash2_kv_ring_copy_f16", .dst_req = &lib.kv_ring_copy_f16 },
            .{ .fn_name = "dflash2_noncausal_swa_sdpa_f32", .dst_req = &lib.noncausal_swa_sdpa_f32 },
            .{ .fn_name = "dflash2_noncausal_swa_sdpa_f16kv", .dst_req = &lib.noncausal_swa_sdpa_f16kv },
            .{ .fn_name = "dflash2_noncausal_swa_sdpa_f16kv_nax_hd128", .dst_opt = &lib.noncausal_swa_sdpa_f16kv_nax_hd128, .enabled = hw_nax },
            .{ .fn_name = "dflash2_noncausal_swa_sdpa_f16kv_nax_hd128_f16out", .dst_opt = &lib.noncausal_swa_sdpa_f16kv_nax_hd128_f16out, .enabled = hw_nax },
            .{ .fn_name = "dflash2_noncausal_swa_sdpa_split_combine_f32", .dst_req = &lib.noncausal_swa_sdpa_split_combine_f32 },
            .{ .fn_name = "dflash2_noncausal_swa_sdpa_split_combine_f16out", .dst_req = &lib.noncausal_swa_sdpa_split_combine_f16out },
            .{ .fn_name = "dflash2_topk_f32", .dst_req = &lib.topk_f32 },
            .{ .fn_name = "dflash2_topk_splitv_stage1_f32", .dst_req = &lib.topk_splitv_stage1_f32 },
            .{ .fn_name = "dflash2_topk_splitv_stage2_f32", .dst_req = &lib.topk_splitv_stage2_f32 },
            .{ .fn_name = "dflash2_topk_f16", .dst_req = &lib.topk_f16 },
            .{ .fn_name = "dflash2_topk_splitv_stage1_f16", .dst_req = &lib.topk_splitv_stage1_f16 },
            .{ .fn_name = "dflash2_rotate_hint8_b256_dual_f32_f16", .dst_req = &lib.rotate_hint8_b256_dual_f32_f16 },
            .{ .fn_name = "dflash2_concat_taps_f32", .dst_req = &lib.concat_taps_f32 },
            .{ .fn_name = "dflash2_embed_lookup_a8g64", .dst_req = &lib.embed_lookup_a8g64 },
            .{ .fn_name = "dflash2_gemv_i8_smallm_f32", .dst_req = &lib.gemv_i8_smallm_f32 },
            .{ .fn_name = "dflash2_nax_f16_i8_16x32_f32", .dst_opt = &lib.nax_f16_i8_16x32_f32, .enabled = hw_nax },
            .{ .fn_name = "dflash2_nax_f16_i8_32x32_f32", .dst_opt = &lib.nax_f16_i8_32x32_f32, .enabled = hw_nax },
            .{ .fn_name = "dflash2_nax_f16_i8_qkv_16x32_f32", .dst_opt = &lib.nax_f16_i8_qkv_16x32_f32, .enabled = hw_nax },
            .{ .fn_name = "dflash2_nax_f16_i8_qkv_32x32_f32", .dst_opt = &lib.nax_f16_i8_qkv_32x32_f32, .enabled = hw_nax },
            .{ .fn_name = "dflash2_nax_f16_i8_swiglu_16x64_f16", .dst_opt = &lib.nax_f16_i8_swiglu_16x64_f16, .enabled = hw_nax },
            .{ .fn_name = "dflash2_nax_f16_i8_swiglu_16x32_sg8_f16", .dst_opt = &lib.nax_f16_i8_swiglu_16x32_sg8_f16, .enabled = hw_nax },
            .{ .fn_name = "dflash2_nax_f16_i8_swiglu_32x32_sg4_k128_f16", .dst_opt = &lib.nax_f16_i8_swiglu_32x32_sg4_k128_f16, .enabled = hw_nax },
            .{ .fn_name = "dflash2_quantize_row_f16_to_i8_pc", .dst_opt = &lib.quantize_row_f16_to_i8_pc, .enabled = hw_nax },
            .{ .fn_name = "dflash2_nax_i8_w8a8_pc_16x32_sg4_k128_f32", .dst_opt = &lib.nax_i8_w8a8_pc_16x32_sg4_k128_f32, .enabled = hw_nax },
            .{ .fn_name = "dflash2_nax_i8_w8a8_pc_16x32_sg8_k64_f32", .dst_opt = &lib.nax_i8_w8a8_pc_16x32_sg8_k64_f32, .enabled = hw_nax },
            .{ .fn_name = "dflash2_nax_i8_w8a8_pc_32x32_sg8_k64_f32", .dst_opt = &lib.nax_i8_w8a8_pc_32x32_sg8_k64_f32, .enabled = hw_nax },
            .{ .fn_name = "dflash2_nax_i8_w8a8_pc_qkv_32x32_sg8_k64_f32", .dst_opt = &lib.nax_i8_w8a8_pc_qkv_32x32_sg8_k64_f32, .enabled = hw_nax },
            .{ .fn_name = "dflash2_nax_i8_w8a8_pc_swiglu_32x32_sg8_k64_f16", .dst_opt = &lib.nax_i8_w8a8_pc_swiglu_32x32_sg8_k64_f16, .enabled = hw_nax },
            .{ .fn_name = "dflash2_i8_to_q4_g64", .dst_req = &lib.i8_to_q4_g64 },
            .{ .fn_name = "dflash2_i8_to_q2_g64", .dst_req = &lib.i8_to_q2_g64 },
            .{ .fn_name = "dflash2_gemv_q4g64_smallm_f32", .dst_req = &lib.gemv_q4g64_smallm_f32 },
            .{ .fn_name = "dflash2_i8_rescore_batch_f32", .dst_req = &lib.i8_rescore_batch_f32 },
            .{ .fn_name = "dflash2_rescore_sort_topk_f32", .dst_req = &lib.rescore_sort_topk_f32 },
            .{ .fn_name = "dflash2_i8_rescore_topk_fused_f32", .dst_req = &lib.i8_rescore_topk_fused_f32 },
            .{ .fn_name = "dflash2_dyn_conv2_pre_batch_f16", .dst_req = &lib.dyn_conv2_pre_batch_f16 },
            .{ .fn_name = "dflash2_dyn_conv2_post_rmsnorm_dual_batch", .dst_req = &lib.dyn_conv2_post_rmsnorm_dual_batch },
            .{ .fn_name = "dflash2_qk_rmsnorm_rope_hd128_batch_f32", .dst_req = &lib.qk_rmsnorm_rope_hd128_batch_f32 },
            .{ .fn_name = "dflash2_nax_f16_q4g64_16x64_f32", .dst_opt = &lib.nax_f16_q4g64_16x64_f32, .enabled = hw_nax },
            .{ .fn_name = "dflash2_nax_f16_q4g64_32x64_f32", .dst_opt = &lib.nax_f16_q4g64_32x64_f32, .enabled = hw_nax },
            .{ .fn_name = "dflash2_nax_f16_q4g64_qkv_16x64_f32", .dst_opt = &lib.nax_f16_q4g64_qkv_16x64_f32, .enabled = hw_nax },
            .{ .fn_name = "dflash2_nax_f16_q4g64_qkv_32x64_f32", .dst_opt = &lib.nax_f16_q4g64_qkv_32x64_f32, .enabled = hw_nax },
            .{ .fn_name = "dflash2_nax_f16_q4g64_swiglu_16x64_f16", .dst_opt = &lib.nax_f16_q4g64_swiglu_16x64_f16, .enabled = hw_nax },
            .{ .fn_name = "dflash2_nax_f16_q4g64_swiglu_32x64_f16", .dst_opt = &lib.nax_f16_q4g64_swiglu_32x64_f16, .enabled = hw_nax },
            .{ .fn_name = "dflash2_nax_f16_q2g64_16x64_f32", .dst_opt = &lib.nax_f16_q2g64_16x64_f32, .enabled = hw_nax },
            .{ .fn_name = "dflash2_nax_f16_q2g64_32x64_f32", .dst_opt = &lib.nax_f16_q2g64_32x64_f32, .enabled = hw_nax },
            .{ .fn_name = "dflash2_nax_f16_q4g64_64x32_f32", .dst_opt = &lib.nax_f16_q4g64_64x32_f32, .enabled = hw_nax },
            .{ .fn_name = "dflash2_nax_f16_q4g64_qkv_64x32_f32", .dst_opt = &lib.nax_f16_q4g64_qkv_64x32_f32, .enabled = hw_nax },
            .{ .fn_name = "dflash2_nax_f16_q4g64_swiglu_64x32_f16", .dst_opt = &lib.nax_f16_q4g64_swiglu_64x32_f16, .enabled = hw_nax },
            .{ .fn_name = "dflash2_nax_f16_q2g64_64x32_f32", .dst_opt = &lib.nax_f16_q2g64_64x32_f32, .enabled = hw_nax },
            .{ .fn_name = "dflash2_nax_f16_q4g64_16x64_f16", .dst_opt = &lib.nax_f16_q4g64_16x64_f16, .enabled = hw_nax },
            .{ .fn_name = "dflash2_nax_f16_q4g64_32x64_f16", .dst_opt = &lib.nax_f16_q4g64_32x64_f16, .enabled = hw_nax },
            .{ .fn_name = "dflash2_nax_f16_q4g64_64x32_f16", .dst_opt = &lib.nax_f16_q4g64_64x32_f16, .enabled = hw_nax },
            .{ .fn_name = "dflash2_nax_f16_q2g64_16x64_f16", .dst_opt = &lib.nax_f16_q2g64_16x64_f16, .enabled = hw_nax },
            .{ .fn_name = "dflash2_nax_f16_q2g64_32x64_f16", .dst_opt = &lib.nax_f16_q2g64_32x64_f16, .enabled = hw_nax },
            .{ .fn_name = "dflash2_nax_f16_q2g64_64x32_f16", .dst_opt = &lib.nax_f16_q2g64_64x32_f16, .enabled = hw_nax },
        };
        try Pipeline.initManyParallel(device, &lib.library, &jobs);
        return lib;
    }

    pub fn deinit(self: *DFlash2KernelLib) void {
        if (self.nax_f16_q2g64_64x32_f16) |*p| p.deinit();
        if (self.nax_f16_q2g64_32x64_f16) |*p| p.deinit();
        if (self.nax_f16_q2g64_16x64_f16) |*p| p.deinit();
        if (self.nax_f16_q4g64_64x32_f16) |*p| p.deinit();
        if (self.nax_f16_q4g64_32x64_f16) |*p| p.deinit();
        if (self.nax_f16_q4g64_16x64_f16) |*p| p.deinit();
        if (self.nax_f16_q2g64_64x32_f32) |*p| p.deinit();
        if (self.nax_f16_q4g64_swiglu_64x32_f16) |*p| p.deinit();
        if (self.nax_f16_q4g64_qkv_64x32_f32) |*p| p.deinit();
        if (self.nax_f16_q4g64_64x32_f32) |*p| p.deinit();
        if (self.nax_f16_q2g64_32x64_f32) |*p| p.deinit();
        if (self.nax_f16_q2g64_16x64_f32) |*p| p.deinit();
        if (self.nax_f16_q4g64_swiglu_32x64_f16) |*p| p.deinit();
        if (self.nax_f16_q4g64_swiglu_16x64_f16) |*p| p.deinit();
        if (self.nax_f16_q4g64_qkv_32x64_f32) |*p| p.deinit();
        if (self.nax_f16_q4g64_qkv_16x64_f32) |*p| p.deinit();
        if (self.nax_f16_q4g64_32x64_f32) |*p| p.deinit();
        if (self.nax_f16_q4g64_16x64_f32) |*p| p.deinit();
        self.qk_rmsnorm_rope_hd128_batch_f32.deinit();
        self.dyn_conv2_post_rmsnorm_dual_batch.deinit();
        self.dyn_conv2_pre_batch_f16.deinit();
        self.i8_rescore_topk_fused_f32.deinit();
        self.rescore_sort_topk_f32.deinit();
        self.i8_rescore_batch_f32.deinit();
        self.gemv_q4g64_smallm_f32.deinit();
        self.i8_to_q2_g64.deinit();
        self.i8_to_q4_g64.deinit();
        if (self.nax_i8_w8a8_pc_swiglu_32x32_sg8_k64_f16) |*p| p.deinit();
        if (self.nax_i8_w8a8_pc_qkv_32x32_sg8_k64_f32) |*p| p.deinit();
        if (self.nax_i8_w8a8_pc_32x32_sg8_k64_f32) |*p| p.deinit();
        if (self.nax_i8_w8a8_pc_16x32_sg8_k64_f32) |*p| p.deinit();
        if (self.nax_i8_w8a8_pc_16x32_sg4_k128_f32) |*p| p.deinit();
        if (self.quantize_row_f16_to_i8_pc) |*p| p.deinit();
        if (self.nax_f16_i8_swiglu_32x32_sg4_k128_f16) |*p| p.deinit();
        if (self.nax_f16_i8_swiglu_16x32_sg8_f16) |*p| p.deinit();
        if (self.nax_f16_i8_swiglu_16x64_f16) |*p| p.deinit();
        if (self.nax_f16_i8_qkv_32x32_f32) |*p| p.deinit();
        if (self.nax_f16_i8_qkv_16x32_f32) |*p| p.deinit();
        if (self.nax_f16_i8_32x32_f32) |*p| p.deinit();
        if (self.nax_f16_i8_16x32_f32) |*p| p.deinit();
        self.gemv_i8_smallm_f32.deinit();
        self.embed_lookup_a8g64.deinit();
        self.concat_taps_f32.deinit();
        self.rotate_hint8_b256_dual_f32_f16.deinit();
        self.topk_splitv_stage1_f16.deinit();
        self.topk_f16.deinit();
        self.topk_splitv_stage2_f32.deinit();
        self.topk_splitv_stage1_f32.deinit();
        self.topk_f32.deinit();
        self.noncausal_swa_sdpa_split_combine_f16out.deinit();
        self.noncausal_swa_sdpa_split_combine_f32.deinit();
        if (self.noncausal_swa_sdpa_f16kv_nax_hd128_f16out) |*p| p.deinit();
        if (self.noncausal_swa_sdpa_f16kv_nax_hd128) |*p| p.deinit();
        self.noncausal_swa_sdpa_f16kv.deinit();
        self.noncausal_swa_sdpa_f32.deinit();
        self.kv_ring_copy_f16.deinit();
        self.kv_ring_append_f32_to_f16.deinit();
        self.kv_ring_op_f32.deinit();
        self.ingest_knorm_rope_append_hd128_f16.deinit();
        self.ingest_knorm_rope_append_f16.deinit();
        self.qk_rmsnorm_rope_hd128_f32.deinit();
        self.qk_rmsnorm_rope_f32.deinit();
        self.rmsnorm_dual.deinit();
        self.dyn_conv2_post_rmsnorm_dual.deinit();
        self.dyn_conv2_pre_f16.deinit();
        self.dyn_conv2_f32.deinit();
        self.library.deinit();
    }

    pub fn hasNaxSdpa(self: *const DFlash2KernelLib) bool {
        return self.device_supports_nax and self.noncausal_swa_sdpa_f16kv_nax_hd128 != null;
    }

    pub fn hasNaxSdpaF16Out(self: *const DFlash2KernelLib) bool {
        return self.device_supports_nax and self.noncausal_swa_sdpa_f16kv_nax_hd128_f16out != null;
    }

    pub fn hasNaxM16(self: *const DFlash2KernelLib) bool {
        return self.device_supports_nax and
            self.nax_f16_i8_16x32_f32 != null and
            self.nax_f16_i8_qkv_16x32_f32 != null and
            (self.nax_f16_i8_swiglu_16x32_sg8_f16 != null or self.nax_f16_i8_swiglu_16x64_f16 != null);
    }

    pub fn hasNaxM32(self: *const DFlash2KernelLib) bool {
        return self.device_supports_nax and
            self.nax_f16_i8_32x32_f32 != null and
            self.nax_f16_i8_qkv_32x32_f32 != null and
            self.nax_f16_i8_swiglu_32x32_sg4_k128_f16 != null;
    }

    pub fn hasNaxW8A8Batch(self: *const DFlash2KernelLib) bool {
        return self.device_supports_nax and
            self.quantize_row_f16_to_i8_pc != null and
            self.nax_i8_w8a8_pc_32x32_sg8_k64_f32 != null and
            self.nax_i8_w8a8_pc_qkv_32x32_sg8_k64_f32 != null and
            self.nax_i8_w8a8_pc_swiglu_32x32_sg8_k64_f16 != null;
    }

    pub fn hasNaxW8A8PcSg4K128(self: *const DFlash2KernelLib) bool {
        return self.device_supports_nax and self.nax_i8_w8a8_pc_16x32_sg4_k128_f32 != null;
    }

    pub fn hasNaxW8A8PcSg8K64(self: *const DFlash2KernelLib) bool {
        return self.device_supports_nax and self.nax_i8_w8a8_pc_16x32_sg8_k64_f32 != null;
    }

    pub fn hasNaxW8A8Pc32Sg8K64(self: *const DFlash2KernelLib) bool {
        return self.device_supports_nax and self.nax_i8_w8a8_pc_32x32_sg8_k64_f32 != null;
    }

    pub fn hasNaxQ4M16(self: *const DFlash2KernelLib) bool {
        return self.device_supports_nax and
            self.nax_f16_q4g64_16x64_f32 != null and
            self.nax_f16_q4g64_qkv_16x64_f32 != null and
            self.nax_f16_q4g64_swiglu_16x64_f16 != null;
    }

    pub fn hasNaxQ4M32(self: *const DFlash2KernelLib) bool {
        return self.device_supports_nax and
            self.nax_f16_q4g64_32x64_f32 != null and
            self.nax_f16_q4g64_qkv_32x64_f32 != null and
            self.nax_f16_q4g64_swiglu_32x64_f16 != null;
    }

    pub fn hasNaxQ2(self: *const DFlash2KernelLib) bool {
        return self.device_supports_nax and
            self.nax_f16_q2g64_16x64_f32 != null and
            self.nax_f16_q2g64_32x64_f32 != null;
    }

    pub fn encodeI8ToQ4G64(
        self: *const DFlash2KernelLib,
        enc: *ComputeEncoder,
        src_w: BufferSlice,
        src_s: BufferSlice,
        dst_w: BufferSlice,
        dst_sb: BufferSlice,
        rows: usize,
        cols: usize,
    ) MetalError!void {
        if (rows == 0 or cols == 0) return;
        const params = DFlash2Q4ConvertParams{
            .total_rows = try checkedU32(rows),
            .cols = try checkedU32(cols),
            .groups = try checkedU32(cols / 64),
        };
        try enc.dispatchThreadgroups(
            &self.i8_to_q4_g64,
            .{ @intCast(rows), 1, 1 },
            .{ 128, 1, 1 },
            &.{ src_w.binding(0), src_s.binding(1), dst_w.binding(2), dst_sb.binding(3) },
            &.{BytesBinding.fromValue(DFlash2Q4ConvertParams, &params, 4)},
        );
    }

    pub fn encodeI8ToQ2G64(
        self: *const DFlash2KernelLib,
        enc: *ComputeEncoder,
        src_w: BufferSlice,
        src_s: BufferSlice,
        dst_w: BufferSlice,
        dst_sb: BufferSlice,
        rows: usize,
        cols: usize,
    ) MetalError!void {
        if (rows == 0 or cols == 0) return;
        const params = DFlash2Q4ConvertParams{
            .total_rows = try checkedU32(rows),
            .cols = try checkedU32(cols),
            .groups = try checkedU32(cols / 64),
        };
        try enc.dispatchThreadgroups(
            &self.i8_to_q2_g64,
            .{ @intCast(rows), 1, 1 },
            .{ 128, 1, 1 },
            &.{ src_w.binding(0), src_s.binding(1), dst_w.binding(2), dst_sb.binding(3) },
            &.{BytesBinding.fromValue(DFlash2Q4ConvertParams, &params, 4)},
        );
    }

    pub fn encodeGemvQ4SmallM(
        self: *const DFlash2KernelLib,
        enc: *ComputeEncoder,
        x: BufferSlice,
        w_q4: BufferSlice,
        sb: BufferSlice,
        out: BufferSlice,
        m: usize,
        n: usize,
        k: usize,
    ) MetalError!void {
        if (m == 0 or n == 0 or k == 0) return;
        const params = DFlash2Q4MatmulParams{
            .m = try checkedU32(m),
            .n = try checkedU32(n),
            .k = try checkedU32(k),
            .groups = try checkedU32(k / 64),
        };
        const gx: u64 = @intCast((n + 7) / 8);
        try enc.dispatchThreadgroups(
            &self.gemv_q4g64_smallm_f32,
            .{ gx, 1, 1 },
            .{ 128, 1, 1 },
            &.{ x.binding(0), w_q4.binding(1), sb.binding(2), out.binding(3) },
            &.{BytesBinding.fromValue(DFlash2Q4MatmulParams, &params, 4)},
        );
    }

    pub fn encodeNaxQ4M16(
        self: *const DFlash2KernelLib,
        enc: *ComputeEncoder,
        x_f16: BufferSlice,
        w_q4: BufferSlice,
        sb: BufferSlice,
        out: BufferSlice,
        m: usize,
        n: usize,
        k: usize,
    ) MetalError!void {
        if (m == 0 or n == 0 or k == 0) return;
        const pipe = &(self.nax_f16_q4g64_16x64_f32 orelse return error.Metal4Unavailable);
        const params = DFlash2Q4MatmulParams{
            .m = try checkedU32(m),
            .n = try checkedU32(n),
            .k = try checkedU32(k),
            .groups = try checkedU32(k / 64),
        };
        try enc.dispatchThreadgroups(
            pipe,
            .{ @intCast((n + 31) / 32), @intCast((m + 15) / 16), 1 },
            .{ 256, 1, 1 },
            &.{ x_f16.binding(0), w_q4.binding(1), sb.binding(2), out.binding(3) },
            &.{BytesBinding.fromValue(DFlash2Q4MatmulParams, &params, 4)},
        );
    }

    pub fn encodeNaxQ4M32(
        self: *const DFlash2KernelLib,
        enc: *ComputeEncoder,
        x_f16: BufferSlice,
        w_q4: BufferSlice,
        sb: BufferSlice,
        out: BufferSlice,
        m: usize,
        n: usize,
        k: usize,
    ) MetalError!void {
        if (m == 0 or n == 0 or k == 0) return;
        const params = DFlash2Q4MatmulParams{
            .m = try checkedU32(m),
            .n = try checkedU32(n),
            .k = try checkedU32(k),
            .groups = try checkedU32(k / 64),
        };
        if (m > 32) {
            if (self.nax_f16_q4g64_64x32_f32) |*pipe64| {
                try enc.dispatchThreadgroups(
                    pipe64,
                    .{ @intCast((n + 31) / 32), @intCast((m + 63) / 64), 1 },
                    .{ 128, 1, 1 },
                    &.{ x_f16.binding(0), w_q4.binding(1), sb.binding(2), out.binding(3) },
                    &.{BytesBinding.fromValue(DFlash2Q4MatmulParams, &params, 4)},
                );
                return;
            }
        }
        const pipe = &(self.nax_f16_q4g64_32x64_f32 orelse return error.Metal4Unavailable);
        try enc.dispatchThreadgroups(
            pipe,
            .{ @intCast((n + 31) / 32), @intCast((m + 31) / 32), 1 },
            .{ 256, 1, 1 },
            &.{ x_f16.binding(0), w_q4.binding(1), sb.binding(2), out.binding(3) },
            &.{BytesBinding.fromValue(DFlash2Q4MatmulParams, &params, 4)},
        );
    }

    pub fn encodeNaxQ4QkvM16(
        self: *const DFlash2KernelLib,
        enc: *ComputeEncoder,
        x_f16: BufferSlice,
        w_q: BufferSlice,
        sb_q: BufferSlice,
        w_k: BufferSlice,
        sb_k: BufferSlice,
        w_v: BufferSlice,
        sb_v: BufferSlice,
        out_q: BufferSlice,
        out_k: BufferSlice,
        out_v: BufferSlice,
        m: usize,
        n_q: usize,
        n_kv: usize,
        k: usize,
    ) MetalError!void {
        if (m == 0 or k == 0) return;
        const pipe = &(self.nax_f16_q4g64_qkv_16x64_f32 orelse return error.Metal4Unavailable);
        const params = DFlash2Q4QkvParams{
            .m = try checkedU32(m),
            .n_q = try checkedU32(n_q),
            .n_kv = try checkedU32(n_kv),
            .k = try checkedU32(k),
            .groups = try checkedU32(k / 64),
        };
        const total_tiles = ((n_q + 31) / 32) + 2 * ((n_kv + 31) / 32);
        try enc.dispatchThreadgroups(
            pipe,
            .{ @intCast(total_tiles), @intCast((m + 15) / 16), 1 },
            .{ 256, 1, 1 },
            &.{
                x_f16.binding(0),
                w_q.binding(1),
                sb_q.binding(2),
                w_k.binding(3),
                sb_k.binding(4),
                w_v.binding(5),
                sb_v.binding(6),
                out_q.binding(7),
                out_k.binding(8),
                out_v.binding(9),
            },
            &.{BytesBinding.fromValue(DFlash2Q4QkvParams, &params, 10)},
        );
    }

    pub fn encodeNaxQ4QkvM32(
        self: *const DFlash2KernelLib,
        enc: *ComputeEncoder,
        x_f16: BufferSlice,
        w_q: BufferSlice,
        sb_q: BufferSlice,
        w_k: BufferSlice,
        sb_k: BufferSlice,
        w_v: BufferSlice,
        sb_v: BufferSlice,
        out_q: BufferSlice,
        out_k: BufferSlice,
        out_v: BufferSlice,
        m: usize,
        n_q: usize,
        n_kv: usize,
        k: usize,
    ) MetalError!void {
        if (m == 0 or k == 0) return;
        const params = DFlash2Q4QkvParams{
            .m = try checkedU32(m),
            .n_q = try checkedU32(n_q),
            .n_kv = try checkedU32(n_kv),
            .k = try checkedU32(k),
            .groups = try checkedU32(k / 64),
        };
        const total_tiles = ((n_q + 31) / 32) + 2 * ((n_kv + 31) / 32);
        if (m > 32) {
            if (self.nax_f16_q4g64_qkv_64x32_f32) |*pipe64| {
                try enc.dispatchThreadgroups(
                    pipe64,
                    .{ @intCast(total_tiles), @intCast((m + 63) / 64), 1 },
                    .{ 128, 1, 1 },
                    &.{
                        x_f16.binding(0),
                        w_q.binding(1),
                        sb_q.binding(2),
                        w_k.binding(3),
                        sb_k.binding(4),
                        w_v.binding(5),
                        sb_v.binding(6),
                        out_q.binding(7),
                        out_k.binding(8),
                        out_v.binding(9),
                    },
                    &.{BytesBinding.fromValue(DFlash2Q4QkvParams, &params, 10)},
                );
                return;
            }
        }
        const pipe = &(self.nax_f16_q4g64_qkv_32x64_f32 orelse return error.Metal4Unavailable);
        try enc.dispatchThreadgroups(
            pipe,
            .{ @intCast(total_tiles), @intCast((m + 31) / 32), 1 },
            .{ 256, 1, 1 },
            &.{
                x_f16.binding(0),
                w_q.binding(1),
                sb_q.binding(2),
                w_k.binding(3),
                sb_k.binding(4),
                w_v.binding(5),
                sb_v.binding(6),
                out_q.binding(7),
                out_k.binding(8),
                out_v.binding(9),
            },
            &.{BytesBinding.fromValue(DFlash2Q4QkvParams, &params, 10)},
        );
    }

    pub fn encodeNaxQ4SwigluM16F16(
        self: *const DFlash2KernelLib,
        enc: *ComputeEncoder,
        x_f16: BufferSlice,
        w_gate: BufferSlice,
        sb_gate: BufferSlice,
        w_up: BufferSlice,
        sb_up: BufferSlice,
        out_f16: BufferSlice,
        m: usize,
        n: usize,
        k: usize,
    ) MetalError!void {
        if (m == 0 or n == 0 or k == 0) return;
        const pipe = &(self.nax_f16_q4g64_swiglu_16x64_f16 orelse return error.Metal4Unavailable);
        const params = DFlash2Q4MatmulParams{
            .m = try checkedU32(m),
            .n = try checkedU32(n),
            .k = try checkedU32(k),
            .groups = try checkedU32(k / 64),
        };
        try enc.dispatchThreadgroups(
            pipe,
            .{ @intCast((n + 31) / 32), @intCast((m + 15) / 16), 1 },
            .{ 256, 1, 1 },
            &.{ x_f16.binding(0), w_gate.binding(1), sb_gate.binding(2), w_up.binding(3), sb_up.binding(4), out_f16.binding(5) },
            &.{BytesBinding.fromValue(DFlash2Q4MatmulParams, &params, 6)},
        );
    }

    pub fn encodeNaxQ4SwigluM32F16(
        self: *const DFlash2KernelLib,
        enc: *ComputeEncoder,
        x_f16: BufferSlice,
        w_gate: BufferSlice,
        sb_gate: BufferSlice,
        w_up: BufferSlice,
        sb_up: BufferSlice,
        out_f16: BufferSlice,
        m: usize,
        n: usize,
        k: usize,
    ) MetalError!void {
        if (m == 0 or n == 0 or k == 0) return;
        const params = DFlash2Q4MatmulParams{
            .m = try checkedU32(m),
            .n = try checkedU32(n),
            .k = try checkedU32(k),
            .groups = try checkedU32(k / 64),
        };
        if (m > 32) {
            if (self.nax_f16_q4g64_swiglu_64x32_f16) |*pipe64| {
                try enc.dispatchThreadgroups(
                    pipe64,
                    .{ @intCast((n + 31) / 32), @intCast((m + 63) / 64), 1 },
                    .{ 128, 1, 1 },
                    &.{ x_f16.binding(0), w_gate.binding(1), sb_gate.binding(2), w_up.binding(3), sb_up.binding(4), out_f16.binding(5) },
                    &.{BytesBinding.fromValue(DFlash2Q4MatmulParams, &params, 6)},
                );
                return;
            }
        }
        const pipe = &(self.nax_f16_q4g64_swiglu_32x64_f16 orelse return error.Metal4Unavailable);
        try enc.dispatchThreadgroups(
            pipe,
            .{ @intCast((n + 31) / 32), @intCast((m + 31) / 32), 1 },
            .{ 256, 1, 1 },
            &.{ x_f16.binding(0), w_gate.binding(1), sb_gate.binding(2), w_up.binding(3), sb_up.binding(4), out_f16.binding(5) },
            &.{BytesBinding.fromValue(DFlash2Q4MatmulParams, &params, 6)},
        );
    }

    pub fn encodeNaxQ2(
        self: *const DFlash2KernelLib,
        enc: *ComputeEncoder,
        x_f16: BufferSlice,
        w_q2: BufferSlice,
        sb: BufferSlice,
        out: BufferSlice,
        m: usize,
        n: usize,
        k: usize,
    ) MetalError!void {
        if (m == 0 or n == 0 or k == 0) return;
        const params = DFlash2Q4MatmulParams{
            .m = try checkedU32(m),
            .n = try checkedU32(n),
            .k = try checkedU32(k),
            .groups = try checkedU32(k / 64),
        };
        if (m > 32) {
            if (self.nax_f16_q2g64_64x32_f32) |*pipe64| {
                try enc.dispatchThreadgroups(
                    pipe64,
                    .{ @intCast((n + 31) / 32), @intCast((m + 63) / 64), 1 },
                    .{ 128, 1, 1 },
                    &.{ x_f16.binding(0), w_q2.binding(1), sb.binding(2), out.binding(3) },
                    &.{BytesBinding.fromValue(DFlash2Q4MatmulParams, &params, 4)},
                );
                return;
            }
        }
        const use_m32 = m > 16 and self.nax_f16_q2g64_32x64_f32 != null;
        const pipe = if (use_m32)
            &(self.nax_f16_q2g64_32x64_f32.?)
        else
            &(self.nax_f16_q2g64_16x64_f32 orelse return error.Metal4Unavailable);
        const gy: u64 = if (use_m32) @intCast((m + 31) / 32) else @intCast((m + 15) / 16);
        try enc.dispatchThreadgroups(
            pipe,
            .{ @intCast((n + 31) / 32), gy, 1 },
            .{ 256, 1, 1 },
            &.{ x_f16.binding(0), w_q2.binding(1), sb.binding(2), out.binding(3) },
            &.{BytesBinding.fromValue(DFlash2Q4MatmulParams, &params, 4)},
        );
    }

    pub fn encodeNaxQ4F16Out(
        self: *const DFlash2KernelLib,
        enc: *ComputeEncoder,
        x_f16: BufferSlice,
        w_q4: BufferSlice,
        sb: BufferSlice,
        out_f16: BufferSlice,
        m: usize,
        n: usize,
        k: usize,
    ) MetalError!void {
        if (m == 0 or n == 0 or k == 0) return;
        const params = DFlash2Q4MatmulParams{
            .m = try checkedU32(m),
            .n = try checkedU32(n),
            .k = try checkedU32(k),
            .groups = try checkedU32(k / 64),
        };
        if (m > 32) {
            if (self.nax_f16_q4g64_64x32_f16) |*pipe64| {
                try enc.dispatchThreadgroups(
                    pipe64,
                    .{ @intCast((n + 31) / 32), @intCast((m + 63) / 64), 1 },
                    .{ 128, 1, 1 },
                    &.{ x_f16.binding(0), w_q4.binding(1), sb.binding(2), out_f16.binding(3) },
                    &.{BytesBinding.fromValue(DFlash2Q4MatmulParams, &params, 4)},
                );
                return;
            }
        }
        const use_m32 = m > 16 and self.nax_f16_q4g64_32x64_f16 != null;
        const pipe: *const Pipeline = if (use_m32)
            &(self.nax_f16_q4g64_32x64_f16.?)
        else if (self.nax_f16_q4g64_16x64_f16) |*p|
            p
        else
            return error.Metal4Unavailable;
        const gy: u64 = if (use_m32) @intCast((m + 31) / 32) else @intCast((m + 15) / 16);
        try enc.dispatchThreadgroups(
            pipe,
            .{ @intCast((n + 31) / 32), gy, 1 },
            .{ 256, 1, 1 },
            &.{ x_f16.binding(0), w_q4.binding(1), sb.binding(2), out_f16.binding(3) },
            &.{BytesBinding.fromValue(DFlash2Q4MatmulParams, &params, 4)},
        );
    }

    pub fn encodeNaxQ2F16Out(
        self: *const DFlash2KernelLib,
        enc: *ComputeEncoder,
        x_f16: BufferSlice,
        w_q2: BufferSlice,
        sb: BufferSlice,
        out_f16: BufferSlice,
        m: usize,
        n: usize,
        k: usize,
    ) MetalError!void {
        if (m == 0 or n == 0 or k == 0) return;
        const params = DFlash2Q4MatmulParams{
            .m = try checkedU32(m),
            .n = try checkedU32(n),
            .k = try checkedU32(k),
            .groups = try checkedU32(k / 64),
        };
        if (m > 32) {
            if (self.nax_f16_q2g64_64x32_f16) |*pipe64| {
                try enc.dispatchThreadgroups(
                    pipe64,
                    .{ @intCast((n + 31) / 32), @intCast((m + 63) / 64), 1 },
                    .{ 128, 1, 1 },
                    &.{ x_f16.binding(0), w_q2.binding(1), sb.binding(2), out_f16.binding(3) },
                    &.{BytesBinding.fromValue(DFlash2Q4MatmulParams, &params, 4)},
                );
                return;
            }
        }
        const use_m32 = m > 16 and self.nax_f16_q2g64_32x64_f16 != null;
        const pipe: *const Pipeline = if (use_m32)
            &(self.nax_f16_q2g64_32x64_f16.?)
        else if (self.nax_f16_q2g64_16x64_f16) |*p|
            p
        else
            return error.Metal4Unavailable;
        const gy: u64 = if (use_m32) @intCast((m + 31) / 32) else @intCast((m + 15) / 16);
        try enc.dispatchThreadgroups(
            pipe,
            .{ @intCast((n + 31) / 32), gy, 1 },
            .{ 256, 1, 1 },
            &.{ x_f16.binding(0), w_q2.binding(1), sb.binding(2), out_f16.binding(3) },
            &.{BytesBinding.fromValue(DFlash2Q4MatmulParams, &params, 4)},
        );
    }

    pub fn encodeRotateHint8B256DualF32F16(
        self: *const DFlash2KernelLib,
        enc: *ComputeEncoder,
        x_f32: BufferSlice,
        out_f32: BufferSlice,
        out_f16: BufferSlice,
        rows: usize,
        k: usize,
        seed: u32,
    ) MetalError!void {
        if (rows == 0 or k == 0) return;
        if ((k % 256) != 0) return error.InvalidThreadgroupSize;
        const num_blocks = k / 256;
        const params = DFlash2RotateDualParams{
            .rows = try checkedU32(rows),
            .k = try checkedU32(k),
            .num_blocks = try checkedU32(num_blocks),
            .seed = seed,
        };
        try enc.dispatchThreadgroups(
            &self.rotate_hint8_b256_dual_f32_f16,
            .{ @intCast(num_blocks), @intCast(rows), 1 },
            .{ 32, 1, 1 },
            &.{ x_f32.binding(0), out_f32.binding(1), out_f16.binding(2) },
            &.{BytesBinding.fromValue(DFlash2RotateDualParams, &params, 3)},
        );
    }

    pub fn encodeI8RescoreBatch(
        self: *const DFlash2KernelLib,
        enc: *ComputeEncoder,
        x_f32: BufferSlice,
        w_i8: BufferSlice,
        w_scales: BufferSlice,
        cand_ids: BufferSlice,
        cand_scores: BufferSlice,
        rows: usize,
        k_dim: usize,
        cand_k: usize,
        vocab_size: usize,
    ) MetalError!void {
        if (rows == 0 or cand_k == 0 or k_dim == 0) return;
        const params = DFlash2RescoreTopKParams{
            .rows = try checkedU32(rows),
            .k_dim = try checkedU32(k_dim),
            .cand_k = try checkedU32(cand_k),
            .out_k = try checkedU32(cand_k),
            .vocab_size = try checkedU32(vocab_size),
        };
        try enc.dispatchThreadgroups(
            &self.i8_rescore_batch_f32,
            .{ @intCast(cand_k), @intCast(rows), 1 },
            .{ 128, 1, 1 },
            &.{ x_f32.binding(0), w_i8.binding(1), w_scales.binding(2), cand_ids.binding(3), cand_scores.binding(4) },
            &.{BytesBinding.fromValue(DFlash2RescoreTopKParams, &params, 5)},
        );
    }

    pub fn encodeRescoreSortTopK(
        self: *const DFlash2KernelLib,
        enc: *ComputeEncoder,
        cand_ids: BufferSlice,
        cand_scores: BufferSlice,
        out_ids: BufferSlice,
        out_vals: BufferSlice,
        rows: usize,
        cand_k: usize,
        out_k: usize,
    ) MetalError!void {
        if (rows == 0 or cand_k == 0 or out_k == 0) return;
        const params = DFlash2RescoreTopKParams{
            .rows = try checkedU32(rows),
            .k_dim = 0,
            .cand_k = try checkedU32(cand_k),
            .out_k = try checkedU32(out_k),
            .vocab_size = 0,
        };
        try enc.dispatchThreadgroups(
            &self.rescore_sort_topk_f32,
            .{ @intCast(rows), 1, 1 },
            .{ 32, 1, 1 },
            &.{ cand_ids.binding(0), cand_scores.binding(1), out_ids.binding(2), out_vals.binding(3) },
            &.{BytesBinding.fromValue(DFlash2RescoreTopKParams, &params, 4)},
        );
    }

    /// Fused 1-dispatch exact I8 rescore + Top-K extraction (eliminates 1 dispatch, 1 global barrier,
    /// and `cand_scores` DRAM round-trip while reusing `x[row]` across all `cand_k <= 32` candidates).
    pub fn encodeI8RescoreTopKFused(
        self: *const DFlash2KernelLib,
        enc: *ComputeEncoder,
        x_f32: BufferSlice,
        w_i8: BufferSlice,
        w_scales: BufferSlice,
        cand_ids: BufferSlice,
        out_ids: BufferSlice,
        out_vals: BufferSlice,
        rows: usize,
        k_dim: usize,
        cand_k: usize,
        out_k: usize,
        vocab_size: usize,
    ) MetalError!void {
        if (rows == 0 or cand_k == 0 or out_k == 0 or k_dim == 0) return;
        const params = DFlash2RescoreTopKParams{
            .rows = try checkedU32(rows),
            .k_dim = try checkedU32(k_dim),
            .cand_k = try checkedU32(cand_k),
            .out_k = try checkedU32(out_k),
            .vocab_size = try checkedU32(vocab_size),
        };
        const tg_threads: u64 = if (cand_k <= 16) 256 else 512;
        try enc.dispatchThreadgroups(
            &self.i8_rescore_topk_fused_f32,
            .{ @intCast(rows), 1, 1 },
            .{ tg_threads, 1, 1 },
            &.{
                x_f32.binding(0),
                w_i8.binding(1),
                w_scales.binding(2),
                cand_ids.binding(3),
                out_ids.binding(4),
                out_vals.binding(5),
            },
            &.{BytesBinding.fromValue(DFlash2RescoreTopKParams, &params, 6)},
        );
    }

    pub fn encodeDynConv2PreBatchF16(
        self: *const DFlash2KernelLib,
        enc: *ComputeEncoder,
        x: BufferSlice,
        base_kernel: BufferSlice,
        delta: BufferSlice,
        out_f16: BufferSlice,
        num_slots: usize,
        block_size: usize,
        hidden_size: usize,
        group_size: usize,
    ) MetalError!void {
        if (num_slots == 0 or block_size == 0 or hidden_size == 0) return;
        const vec4 = ((hidden_size % 4) == 0) and ((group_size % 4) == 0) and
            ((x.offset % 16) == 0) and ((base_kernel.offset % 16) == 0) and ((out_f16.offset % 8) == 0);
        const params = DFlash2BatchConvPreParams{
            .num_slots = try checkedU32(num_slots),
            .block_size = try checkedU32(block_size),
            .hidden_size = try checkedU32(hidden_size),
            .group_size = try checkedU32(group_size),
            .num_groups = try checkedU32(hidden_size / group_size),
            .vec4 = if (vec4) 1 else 0,
        };
        const grid_x: usize = if (vec4) (hidden_size / 4) else hidden_size;
        const tg_x: u64 = @min(@as(u64, @intCast(grid_x)), @as(u64, 256));
        try enc.dispatchThreads(
            &self.dyn_conv2_pre_batch_f16,
            .{ @intCast(grid_x), @intCast(num_slots * block_size), 1 },
            .{ tg_x, 1, 1 },
            &.{ x.binding(0), base_kernel.binding(1), delta.binding(2), out_f16.binding(3) },
            &.{BytesBinding.fromValue(DFlash2BatchConvPreParams, &params, 4)},
        );
    }

    pub fn encodeDynConv2PostRmsNormDualBatch(
        self: *const DFlash2KernelLib,
        enc: *ComputeEncoder,
        sub_out: BufferSlice,
        base_kernel: BufferSlice,
        delta: BufferSlice,
        x_buf: BufferSlice,
        norm_w: BufferSlice,
        normed_out: BufferSlice,
        out_f16: ?BufferSlice,
        noise_normed_out: ?BufferSlice,
        num_slots: usize,
        block_size: usize,
        hidden_size: usize,
        group_size: usize,
        eps: f32,
        f16_row_offset: usize,
        f16_row_count: usize,
    ) MetalError!void {
        if (num_slots == 0 or block_size == 0 or hidden_size == 0) return;
        const params = DFlash2BatchPostConvNormParams{
            .num_slots = try checkedU32(num_slots),
            .block_size = try checkedU32(block_size),
            .hidden_size = try checkedU32(hidden_size),
            .group_size = try checkedU32(group_size),
            .num_groups = try checkedU32(hidden_size / group_size),
            .eps = eps,
            .write_f16 = if (out_f16 != null and f16_row_count > 0) 1 else 0,
            .f16_row_offset = try checkedU32(f16_row_offset),
            .f16_row_count = try checkedU32(f16_row_count),
            .pack_noise_f32 = if (noise_normed_out != null and f16_row_count > 0) 1 else 0,
        };
        const f16_bind = out_f16 orelse normed_out;
        const noise_bind = noise_normed_out orelse normed_out;
        try enc.dispatchThreadgroups(
            &self.dyn_conv2_post_rmsnorm_dual_batch,
            .{ @intCast(num_slots * block_size), 1, 1 },
            .{ 256, 1, 1 },
            &.{
                sub_out.binding(0),
                base_kernel.binding(1),
                delta.binding(2),
                x_buf.binding(3),
                norm_w.binding(4),
                normed_out.binding(5),
                f16_bind.binding(6),
                noise_bind.binding(7),
            },
            &.{BytesBinding.fromValue(DFlash2BatchPostConvNormParams, &params, 8)},
        );
    }

    pub fn encodeQkRmsNormRopeHd128Batch(
        self: *const DFlash2KernelLib,
        enc: *ComputeEncoder,
        q: BufferSlice,
        k: BufferSlice,
        q_norm: BufferSlice,
        k_norm: BufferSlice,
        num_slots: usize,
        block_size: usize,
        n_heads: usize,
        n_kv_heads: usize,
        pos_offsets: []const usize,
        eps: f32,
        rope_theta: f32,
    ) MetalError!void {
        if (num_slots == 0 or block_size == 0) return;
        std.debug.assert(num_slots <= 8 and pos_offsets.len >= num_slots);
        var params = DFlash2QkNormRopeBatchParams{
            .num_slots = try checkedU32(num_slots),
            .block_size = try checkedU32(block_size),
            .n_heads = try checkedU32(n_heads),
            .n_kv_heads = try checkedU32(n_kv_heads),
            .head_dim = 128,
            .eps = eps,
            .rope_theta = rope_theta,
        };
        for (0..num_slots) |bi| {
            params.pos_offsets[bi] = try checkedU32(pos_offsets[bi]);
        }
        try enc.dispatchThreadgroups(
            &self.qk_rmsnorm_rope_hd128_batch_f32,
            .{ @intCast(n_heads + n_kv_heads), @intCast(num_slots * block_size), 1 },
            .{ 32, 1, 1 },
            &.{ q.binding(0), k.binding(1), q_norm.binding(2), k_norm.binding(3) },
            &.{BytesBinding.fromValue(DFlash2QkNormRopeBatchParams, &params, 4)},
        );
    }

    pub fn encodeNaxW8A8PcSg4K128(
        self: *const DFlash2KernelLib,
        enc: *ComputeEncoder,
        x_i8: BufferSlice,
        x_scales: BufferSlice,
        w_i8: BufferSlice,
        w_scales: BufferSlice,
        out_f32: BufferSlice,
        m: usize,
        n: usize,
        k: usize,
    ) MetalError!void {
        if (m == 0 or n == 0 or k == 0) return;
        const pipe = &(self.nax_i8_w8a8_pc_16x32_sg4_k128_f32 orelse return error.Metal4Unavailable);
        const params = DFlash2NaxM16Params{
            .m = try checkedU32(m),
            .n = try checkedU32(n),
            .k = try checkedU32(k),
        };
        const gx: u64 = @intCast((n + 31) / 32);
        const gy: u64 = @intCast((m + 15) / 16);
        try enc.dispatchThreadgroups(
            pipe,
            .{ gx, gy, 1 },
            .{ 128, 1, 1 },
            &.{ x_i8.binding(0), x_scales.binding(1), w_i8.binding(2), w_scales.binding(3), out_f32.binding(4) },
            &.{BytesBinding.fromValue(DFlash2NaxM16Params, &params, 5)},
        );
    }

    pub fn encodeNaxW8A8PcSg8K64(
        self: *const DFlash2KernelLib,
        enc: *ComputeEncoder,
        x_i8: BufferSlice,
        x_scales: BufferSlice,
        w_i8: BufferSlice,
        w_scales: BufferSlice,
        out_f32: BufferSlice,
        m: usize,
        n: usize,
        k: usize,
    ) MetalError!void {
        if (m == 0 or n == 0 or k == 0) return;
        const use_m32 = m > 16 and self.nax_i8_w8a8_pc_32x32_sg8_k64_f32 != null;
        const pipe = if (use_m32)
            &(self.nax_i8_w8a8_pc_32x32_sg8_k64_f32.?)
        else
            &(self.nax_i8_w8a8_pc_16x32_sg8_k64_f32 orelse return error.Metal4Unavailable);
        const params = DFlash2NaxM16Params{
            .m = try checkedU32(m),
            .n = try checkedU32(n),
            .k = try checkedU32(k),
        };
        const gx: u64 = @intCast((n + 31) / 32);
        const gy: u64 = if (use_m32) @intCast((m + 31) / 32) else @intCast((m + 15) / 16);
        try enc.dispatchThreadgroups(
            pipe,
            .{ gx, gy, 1 },
            .{ 256, 1, 1 },
            &.{ x_i8.binding(0), x_scales.binding(1), w_i8.binding(2), w_scales.binding(3), out_f32.binding(4) },
            &.{BytesBinding.fromValue(DFlash2NaxM16Params, &params, 5)},
        );
    }

    pub fn encodeGemvI8SmallM(
        self: *const DFlash2KernelLib,
        enc: *ComputeEncoder,
        x: BufferSlice,
        w_i8: BufferSlice,
        scales: BufferSlice,
        out: BufferSlice,
        m: usize,
        n: usize,
        k: usize,
    ) MetalError!void {
        if (m == 0 or n == 0 or k == 0) return;
        const params = DFlash2NaxM16Params{
            .m = try checkedU32(m),
            .n = try checkedU32(n),
            .k = try checkedU32(k),
        };
        const gx: u64 = @intCast((n + 3) / 4);
        try enc.dispatchThreadgroups(
            &self.gemv_i8_smallm_f32,
            .{ gx, 1, 1 },
            .{ 128, 1, 1 },
            &.{ x.binding(0), w_i8.binding(1), scales.binding(2), out.binding(3) },
            &.{BytesBinding.fromValue(DFlash2NaxM16Params, &params, 4)},
        );
    }

    pub fn encodeDynConv2(
        self: *const DFlash2KernelLib,
        enc: *ComputeEncoder,
        x: BufferSlice,
        base_kernel: BufferSlice,
        delta: BufferSlice,
        residual: ?BufferSlice,
        out: BufferSlice,
        seq_len: usize,
        hidden_size: usize,
        group_size: usize,
        stage: u32,
    ) MetalError!void {
        if (seq_len == 0 or hidden_size == 0) return;
        const params = DFlash2DynConv2Params{
            .seq_len = try checkedU32(seq_len),
            .hidden_size = try checkedU32(hidden_size),
            .group_size = try checkedU32(group_size),
            .num_groups = try checkedU32(hidden_size / group_size),
            .stage = stage,
            .add_residual = if (residual != null) 1 else 0,
        };
        const res_bind = residual orelse x;
        const tg_x: u64 = @min(@as(u64, @intCast(hidden_size)), @as(u64, 256));
        try enc.dispatchThreads(
            &self.dyn_conv2_f32,
            .{ @intCast(hidden_size), @intCast(seq_len), 1 },
            .{ tg_x, 1, 1 },
            &.{ x.binding(0), base_kernel.binding(1), delta.binding(2), res_bind.binding(3), out.binding(4) },
            &.{BytesBinding.fromValue(DFlash2DynConv2Params, &params, 5)},
        );
    }

    pub fn encodeDynConv2PreF16(
        self: *const DFlash2KernelLib,
        enc: *ComputeEncoder,
        x: BufferSlice,
        base_kernel: BufferSlice,
        delta: BufferSlice,
        out_f16: BufferSlice,
        seq_len: usize,
        hidden_size: usize,
        group_size: usize,
    ) MetalError!void {
        if (seq_len == 0 or hidden_size == 0) return;
        const vec4 = ((hidden_size % 4) == 0) and ((group_size % 4) == 0) and
            ((x.offset % 16) == 0) and ((base_kernel.offset % 16) == 0) and ((out_f16.offset % 8) == 0);
        const params = DFlash2DynConv2Params{
            .seq_len = try checkedU32(seq_len),
            .hidden_size = try checkedU32(hidden_size),
            .group_size = try checkedU32(group_size),
            .num_groups = try checkedU32(hidden_size / group_size),
            .stage = 0,
            .add_residual = 0,
            ._pad0 = if (vec4) 1 else 0,
        };
        const grid_x: usize = if (vec4) (hidden_size / 4) else hidden_size;
        const tg_x: u64 = @min(@as(u64, @intCast(grid_x)), @as(u64, 256));
        try enc.dispatchThreads(
            &self.dyn_conv2_pre_f16,
            .{ @intCast(grid_x), @intCast(seq_len), 1 },
            .{ tg_x, 1, 1 },
            &.{ x.binding(0), base_kernel.binding(1), delta.binding(2), out_f16.binding(3) },
            &.{BytesBinding.fromValue(DFlash2DynConv2Params, &params, 4)},
        );
    }

    pub fn encodeDynConv2PostRmsNormDual(
        self: *const DFlash2KernelLib,
        enc: *ComputeEncoder,
        sub_out: BufferSlice,
        base_kernel: BufferSlice,
        delta: BufferSlice,
        x_buf: BufferSlice,
        norm_w: BufferSlice,
        normed_out: BufferSlice,
        out_f16: ?BufferSlice,
        seq_len: usize,
        hidden_size: usize,
        group_size: usize,
        eps: f32,
        f16_row_offset: usize,
        f16_row_count: usize,
    ) MetalError!void {
        if (seq_len == 0 or hidden_size == 0) return;
        const params = DFlash2PostConvNormParams{
            .seq_len = try checkedU32(seq_len),
            .hidden_size = try checkedU32(hidden_size),
            .group_size = try checkedU32(group_size),
            .num_groups = try checkedU32(hidden_size / group_size),
            .eps = eps,
            .write_f16 = if (out_f16 != null and f16_row_count > 0) 1 else 0,
            .f16_row_offset = try checkedU32(f16_row_offset),
            .f16_row_count = try checkedU32(f16_row_count),
        };
        const f16_bind = out_f16 orelse normed_out;
        try enc.dispatchThreadgroups(
            &self.dyn_conv2_post_rmsnorm_dual,
            .{ @intCast(seq_len), 1, 1 },
            .{ 256, 1, 1 },
            &.{
                sub_out.binding(0),
                base_kernel.binding(1),
                delta.binding(2),
                x_buf.binding(3),
                norm_w.binding(4),
                normed_out.binding(5),
                f16_bind.binding(6),
            },
            &.{BytesBinding.fromValue(DFlash2PostConvNormParams, &params, 7)},
        );
    }

    pub fn encodeRmsNormDual(
        self: *const DFlash2KernelLib,
        enc: *ComputeEncoder,
        x_buf: BufferSlice,
        norm_w: BufferSlice,
        normed_out: BufferSlice,
        out_f16: ?BufferSlice,
        seq_len: usize,
        hidden_size: usize,
        eps: f32,
    ) MetalError!void {
        if (seq_len == 0 or hidden_size == 0) return;
        const params = DFlash2RmsNormDualParams{
            .seq_len = try checkedU32(seq_len),
            .hidden_size = try checkedU32(hidden_size),
            .eps = eps,
            .write_f16 = if (out_f16 != null) 1 else 0,
        };
        const f16_bind = out_f16 orelse normed_out;
        try enc.dispatchThreadgroups(
            &self.rmsnorm_dual,
            .{ @intCast(seq_len), 1, 1 },
            .{ 256, 1, 1 },
            &.{
                x_buf.binding(0),
                norm_w.binding(1),
                normed_out.binding(2),
                f16_bind.binding(3),
            },
            &.{BytesBinding.fromValue(DFlash2RmsNormDualParams, &params, 4)},
        );
    }

    pub fn encodeQkRmsNormRope(
        self: *const DFlash2KernelLib,
        enc: *ComputeEncoder,
        q: BufferSlice,
        k: BufferSlice,
        q_norm: BufferSlice,
        k_norm: BufferSlice,
        seq_len: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        pos_offset: usize,
        eps: f32,
        rope_theta: f32,
    ) MetalError!void {
        if (seq_len == 0) return;
        const params = DFlash2QkNormRopeParams{
            .seq_len = try checkedU32(seq_len),
            .n_heads = try checkedU32(n_heads),
            .n_kv_heads = try checkedU32(n_kv_heads),
            .head_dim = try checkedU32(head_dim),
            .pos_offset = try checkedU32(pos_offset),
            .eps = eps,
            .rope_theta = rope_theta,
        };
        if (head_dim == 128) {
            try enc.dispatchThreadgroups(
                &self.qk_rmsnorm_rope_hd128_f32,
                .{ @intCast(n_heads + n_kv_heads), @intCast(seq_len), 1 },
                .{ 32, 1, 1 },
                &.{ q.binding(0), k.binding(1), q_norm.binding(2), k_norm.binding(3) },
                &.{BytesBinding.fromValue(DFlash2QkNormRopeParams, &params, 4)},
            );
            return;
        }
        try enc.dispatchThreadgroups(
            &self.qk_rmsnorm_rope_f32,
            .{ @intCast(n_heads + n_kv_heads), @intCast(seq_len), 1 },
            .{ 128, 1, 1 },
            &.{ q.binding(0), k.binding(1), q_norm.binding(2), k_norm.binding(3) },
            &.{BytesBinding.fromValue(DFlash2QkNormRopeParams, &params, 4)},
        );
    }

    pub fn encodeIngestKnormRopeAppendF16(
        self: *const DFlash2KernelLib,
        enc: *ComputeEncoder,
        k_aux: BufferSlice,
        v_aux: BufferSlice,
        k_norm: BufferSlice,
        k_ring: BufferSlice,
        v_ring: BufferSlice,
        count: usize,
        n_kv_heads: usize,
        head_dim: usize,
        start_pos: usize,
        ring_cap: usize,
        eps: f32,
        rope_theta: f32,
    ) MetalError!void {
        if (count == 0) return;
        const params = DFlash2IngestKvAppendParams{
            .count = try checkedU32(count),
            .n_kv_heads = try checkedU32(n_kv_heads),
            .head_dim = try checkedU32(head_dim),
            .start_pos = try checkedU32(start_pos),
            .ring_cap = try checkedU32(ring_cap),
            .eps = eps,
            .rope_theta = rope_theta,
        };
        if (head_dim == 128) {
            try enc.dispatchThreadgroups(
                &self.ingest_knorm_rope_append_hd128_f16,
                .{ @intCast(n_kv_heads), @intCast(count), 1 },
                .{ 32, 1, 1 },
                &.{ k_aux.binding(0), v_aux.binding(1), k_norm.binding(2), k_ring.binding(3), v_ring.binding(4) },
                &.{BytesBinding.fromValue(DFlash2IngestKvAppendParams, &params, 5)},
            );
            return;
        }
        try enc.dispatchThreadgroups(
            &self.ingest_knorm_rope_append_f16,
            .{ @intCast(n_kv_heads), @intCast(count), 1 },
            .{ 128, 1, 1 },
            &.{ k_aux.binding(0), v_aux.binding(1), k_norm.binding(2), k_ring.binding(3), v_ring.binding(4) },
            &.{BytesBinding.fromValue(DFlash2IngestKvAppendParams, &params, 5)},
        );
    }

    pub fn encodeNaxM16(
        self: *const DFlash2KernelLib,
        enc: *ComputeEncoder,
        x_f16: BufferSlice,
        w_i8: BufferSlice,
        scales: BufferSlice,
        out: BufferSlice,
        m: usize,
        n: usize,
        k: usize,
    ) MetalError!void {
        if (m == 0 or n == 0 or k == 0) return;
        const pipe = &(self.nax_f16_i8_16x32_f32 orelse return error.Metal4Unavailable);
        const params = DFlash2NaxM16Params{
            .m = try checkedU32(m),
            .n = try checkedU32(n),
            .k = try checkedU32(k),
        };
        const n_tiles = (n + 31) / 32;
        const m_tiles = (m + 15) / 16;
        try enc.dispatchThreadgroups(
            pipe,
            .{ @intCast(n_tiles), @intCast(m_tiles), 1 },
            .{ 256, 1, 1 },
            &.{ x_f16.binding(0), w_i8.binding(1), scales.binding(2), out.binding(3) },
            &.{BytesBinding.fromValue(DFlash2NaxM16Params, &params, 4)},
        );
    }

    pub fn encodeNaxM32(
        self: *const DFlash2KernelLib,
        enc: *ComputeEncoder,
        x_f16: BufferSlice,
        w_i8: BufferSlice,
        scales: BufferSlice,
        out: BufferSlice,
        m: usize,
        n: usize,
        k: usize,
    ) MetalError!void {
        if (m == 0 or n == 0 or k == 0) return;
        const pipe = &(self.nax_f16_i8_32x32_f32 orelse return error.Metal4Unavailable);
        const params = DFlash2NaxM16Params{
            .m = try checkedU32(m),
            .n = try checkedU32(n),
            .k = try checkedU32(k),
        };
        const n_tiles = (n + 31) / 32;
        const m_tiles = (m + 31) / 32;
        try enc.dispatchThreadgroups(
            pipe,
            .{ @intCast(n_tiles), @intCast(m_tiles), 1 },
            .{ 256, 1, 1 },
            &.{ x_f16.binding(0), w_i8.binding(1), scales.binding(2), out.binding(3) },
            &.{BytesBinding.fromValue(DFlash2NaxM16Params, &params, 4)},
        );
    }

    pub fn encodeQuantizeRowF16ToI8Pc(
        self: *const DFlash2KernelLib,
        enc: *ComputeEncoder,
        x_f16: BufferSlice,
        out_i8: BufferSlice,
        out_scales: BufferSlice,
        rows: usize,
        cols: usize,
    ) MetalError!void {
        if (rows == 0 or cols == 0) return;
        const pipe = &(self.quantize_row_f16_to_i8_pc orelse return error.Metal4Unavailable);
        const params = DFlash2QuantRowParams{ .rows = try checkedU32(rows), .cols = try checkedU32(cols) };
        try enc.dispatchThreadgroups(
            pipe,
            .{ @intCast(rows), 1, 1 },
            .{ 256, 1, 1 },
            &.{ x_f16.binding(0), out_i8.binding(1), out_scales.binding(2) },
            &.{BytesBinding.fromValue(DFlash2QuantRowParams, &params, 3)},
        );
    }

    pub fn encodeNaxW8A8PcQkvM32(
        self: *const DFlash2KernelLib,
        enc: *ComputeEncoder,
        x_i8: BufferSlice,
        x_scales: BufferSlice,
        w_q: BufferSlice,
        s_q: BufferSlice,
        w_k: BufferSlice,
        s_k: BufferSlice,
        w_v: BufferSlice,
        s_v: BufferSlice,
        out_q: BufferSlice,
        out_k: BufferSlice,
        out_v: BufferSlice,
        m: usize,
        n_q: usize,
        n_kv: usize,
        k: usize,
    ) MetalError!void {
        if (m == 0 or k == 0) return;
        const pipe = &(self.nax_i8_w8a8_pc_qkv_32x32_sg8_k64_f32 orelse return error.Metal4Unavailable);
        const params = DFlash2NaxQkvM16Params{
            .m = try checkedU32(m),
            .n_q = try checkedU32(n_q),
            .n_kv = try checkedU32(n_kv),
            .k = try checkedU32(k),
        };
        const total_tiles = (n_q / 32) + 2 * (n_kv / 32);
        const m_tiles = (m + 31) / 32;
        try enc.dispatchThreadgroups(
            pipe,
            .{ @intCast(total_tiles), @intCast(m_tiles), 1 },
            .{ 256, 1, 1 },
            &.{
                x_i8.binding(0),
                x_scales.binding(1),
                w_q.binding(2),
                s_q.binding(3),
                w_k.binding(4),
                s_k.binding(5),
                w_v.binding(6),
                s_v.binding(7),
                out_q.binding(8),
                out_k.binding(9),
                out_v.binding(10),
            },
            &.{BytesBinding.fromValue(DFlash2NaxQkvM16Params, &params, 11)},
        );
    }

    pub fn encodeNaxW8A8PcSwigluM32F16(
        self: *const DFlash2KernelLib,
        enc: *ComputeEncoder,
        x_i8: BufferSlice,
        x_scales: BufferSlice,
        w_gate: BufferSlice,
        s_gate: BufferSlice,
        w_up: BufferSlice,
        s_up: BufferSlice,
        out_f16: BufferSlice,
        m: usize,
        n: usize,
        k: usize,
    ) MetalError!void {
        if (m == 0 or n == 0 or k == 0) return;
        const pipe = &(self.nax_i8_w8a8_pc_swiglu_32x32_sg8_k64_f16 orelse return error.Metal4Unavailable);
        const params = DFlash2NaxM16Params{ .m = try checkedU32(m), .n = try checkedU32(n), .k = try checkedU32(k) };
        try enc.dispatchThreadgroups(
            pipe,
            .{ @intCast((n + 31) / 32), @intCast((m + 31) / 32), 1 },
            .{ 256, 1, 1 },
            &.{
                x_i8.binding(0),
                x_scales.binding(1),
                w_gate.binding(2),
                s_gate.binding(3),
                w_up.binding(4),
                s_up.binding(5),
                out_f16.binding(6),
            },
            &.{BytesBinding.fromValue(DFlash2NaxM16Params, &params, 7)},
        );
    }

    pub fn encodeNaxQkvM16(
        self: *const DFlash2KernelLib,
        enc: *ComputeEncoder,
        x_f16: BufferSlice,
        w_q: BufferSlice,
        s_q: BufferSlice,
        w_k: BufferSlice,
        s_k: BufferSlice,
        w_v: BufferSlice,
        s_v: BufferSlice,
        out_q: BufferSlice,
        out_k: BufferSlice,
        out_v: BufferSlice,
        m: usize,
        n_q: usize,
        n_kv: usize,
        k: usize,
    ) MetalError!void {
        if (m == 0 or k == 0) return;
        const pipe = &(self.nax_f16_i8_qkv_16x32_f32 orelse return error.Metal4Unavailable);
        const params = DFlash2NaxQkvM16Params{
            .m = try checkedU32(m),
            .n_q = try checkedU32(n_q),
            .n_kv = try checkedU32(n_kv),
            .k = try checkedU32(k),
        };
        const total_tiles = (n_q / 32) + 2 * (n_kv / 32);
        const m_tiles = (m + 15) / 16;
        try enc.dispatchThreadgroups(
            pipe,
            .{ @intCast(total_tiles), @intCast(m_tiles), 1 },
            .{ 256, 1, 1 },
            &.{
                x_f16.binding(0),
                w_q.binding(1),
                s_q.binding(2),
                w_k.binding(3),
                s_k.binding(4),
                w_v.binding(5),
                s_v.binding(6),
                out_q.binding(7),
                out_k.binding(8),
                out_v.binding(9),
            },
            &.{BytesBinding.fromValue(DFlash2NaxQkvM16Params, &params, 10)},
        );
    }

    pub fn encodeNaxQkvM32(
        self: *const DFlash2KernelLib,
        enc: *ComputeEncoder,
        x_f16: BufferSlice,
        w_q: BufferSlice,
        s_q: BufferSlice,
        w_k: BufferSlice,
        s_k: BufferSlice,
        w_v: BufferSlice,
        s_v: BufferSlice,
        out_q: BufferSlice,
        out_k: BufferSlice,
        out_v: BufferSlice,
        m: usize,
        n_q: usize,
        n_kv: usize,
        k: usize,
    ) MetalError!void {
        if (m == 0 or k == 0) return;
        const pipe = &(self.nax_f16_i8_qkv_32x32_f32 orelse return error.Metal4Unavailable);
        const params = DFlash2NaxQkvM16Params{
            .m = try checkedU32(m),
            .n_q = try checkedU32(n_q),
            .n_kv = try checkedU32(n_kv),
            .k = try checkedU32(k),
        };
        const total_tiles = (n_q / 32) + 2 * (n_kv / 32);
        const m_tiles = (m + 31) / 32;
        try enc.dispatchThreadgroups(
            pipe,
            .{ @intCast(total_tiles), @intCast(m_tiles), 1 },
            .{ 256, 1, 1 },
            &.{
                x_f16.binding(0),
                w_q.binding(1),
                s_q.binding(2),
                w_k.binding(3),
                s_k.binding(4),
                w_v.binding(5),
                s_v.binding(6),
                out_q.binding(7),
                out_k.binding(8),
                out_v.binding(9),
            },
            &.{BytesBinding.fromValue(DFlash2NaxQkvM16Params, &params, 10)},
        );
    }

    pub fn encodeNaxSwigluM16F16(
        self: *const DFlash2KernelLib,
        enc: *ComputeEncoder,
        x_f16: BufferSlice,
        w_gate: BufferSlice,
        s_gate: BufferSlice,
        w_up: BufferSlice,
        s_up: BufferSlice,
        out_f16: BufferSlice,
        m: usize,
        n: usize,
        k: usize,
    ) MetalError!void {
        if (m == 0 or n == 0 or k == 0) return;
        const params = DFlash2NaxM16Params{
            .m = try checkedU32(m),
            .n = try checkedU32(n),
            .k = try checkedU32(k),
        };
        const m_tiles = (m + 15) / 16;
        if (self.nax_f16_i8_swiglu_16x32_sg8_f16) |*pipe| {
            const n_tiles = (n + 31) / 32;
            try enc.dispatchThreadgroups(
                pipe,
                .{ @intCast(n_tiles), @intCast(m_tiles), 1 },
                .{ 256, 1, 1 },
                &.{ x_f16.binding(0), w_gate.binding(1), s_gate.binding(2), w_up.binding(3), s_up.binding(4), out_f16.binding(5) },
                &.{BytesBinding.fromValue(DFlash2NaxM16Params, &params, 6)},
            );
            return;
        }
        const pipe = &(self.nax_f16_i8_swiglu_16x64_f16 orelse return error.Metal4Unavailable);
        const n_tiles = (n + 63) / 64;
        try enc.dispatchThreadgroups(
            pipe,
            .{ @intCast(n_tiles), @intCast(m_tiles), 1 },
            .{ 128, 1, 1 },
            &.{ x_f16.binding(0), w_gate.binding(1), s_gate.binding(2), w_up.binding(3), s_up.binding(4), out_f16.binding(5) },
            &.{BytesBinding.fromValue(DFlash2NaxM16Params, &params, 6)},
        );
    }

    pub fn encodeNaxSwigluM32F16(
        self: *const DFlash2KernelLib,
        enc: *ComputeEncoder,
        x_f16: BufferSlice,
        w_gate: BufferSlice,
        s_gate: BufferSlice,
        w_up: BufferSlice,
        s_up: BufferSlice,
        out_f16: BufferSlice,
        m: usize,
        n: usize,
        k: usize,
    ) MetalError!void {
        if (m == 0 or n == 0 or k == 0) return;
        const pipe = &(self.nax_f16_i8_swiglu_32x32_sg4_k128_f16 orelse return error.Metal4Unavailable);
        const params = DFlash2NaxM16Params{
            .m = try checkedU32(m),
            .n = try checkedU32(n),
            .k = try checkedU32(k),
        };
        const n_tiles = (n + 31) / 32;
        const m_tiles = (m + 31) / 32;
        try enc.dispatchThreadgroups(
            pipe,
            .{ @intCast(n_tiles), @intCast(m_tiles), 1 },
            .{ 128, 1, 1 },
            &.{ x_f16.binding(0), w_gate.binding(1), s_gate.binding(2), w_up.binding(3), s_up.binding(4), out_f16.binding(5) },
            &.{BytesBinding.fromValue(DFlash2NaxM16Params, &params, 6)},
        );
    }

    pub fn encodeKvRingOpF32(
        self: *const DFlash2KernelLib,
        enc: *ComputeEncoder,
        k_ring: BufferSlice,
        v_ring: BufferSlice,
        k_aux: BufferSlice,
        v_aux: BufferSlice,
        count: usize,
        n_kv_heads: usize,
        head_dim: usize,
        start_pos: usize,
        ring_cap: usize,
        mode: u32,
    ) MetalError!void {
        if (count == 0) return;
        const kv_dim = n_kv_heads * head_dim;
        const params = DFlash2KvRingParams{
            .count = try checkedU32(count),
            .n_kv_heads = try checkedU32(n_kv_heads),
            .head_dim = try checkedU32(head_dim),
            .start_pos = try checkedU32(start_pos),
            .ring_cap = try checkedU32(ring_cap),
            .mode = mode,
        };
        const tg_x: u64 = @min(@as(u64, @intCast(kv_dim)), @as(u64, 256));
        try enc.dispatchThreads(
            &self.kv_ring_op_f32,
            .{ @intCast(kv_dim), @intCast(count), 1 },
            .{ tg_x, 1, 1 },
            &.{ k_ring.binding(0), v_ring.binding(1), k_aux.binding(2), v_aux.binding(3) },
            &.{BytesBinding.fromValue(DFlash2KvRingParams, &params, 4)},
        );
    }

    pub fn encodeKvRingOp(
        self: *const DFlash2KernelLib,
        enc: *ComputeEncoder,
        k_ring: BufferSlice,
        v_ring: BufferSlice,
        k_aux: BufferSlice,
        v_aux: BufferSlice,
        count: usize,
        n_kv_heads: usize,
        head_dim: usize,
        start_pos: usize,
        ring_cap: usize,
        mode: u32,
    ) MetalError!void {
        if (count == 0) return;
        const kv_dim = n_kv_heads * head_dim;
        const params = DFlash2KvRingParams{
            .count = try checkedU32(count),
            .n_kv_heads = try checkedU32(n_kv_heads),
            .head_dim = try checkedU32(head_dim),
            .start_pos = try checkedU32(start_pos),
            .ring_cap = try checkedU32(ring_cap),
            .mode = mode,
        };
        const pipe = if (mode == 0) &self.kv_ring_append_f32_to_f16 else &self.kv_ring_copy_f16;
        const tg_x: u64 = @min(@as(u64, @intCast(kv_dim)), @as(u64, 256));
        try enc.dispatchThreads(
            pipe,
            .{ @intCast(kv_dim), @intCast(count), 1 },
            .{ tg_x, 1, 1 },
            &.{ k_ring.binding(0), v_ring.binding(1), k_aux.binding(2), v_aux.binding(3) },
            &.{BytesBinding.fromValue(DFlash2KvRingParams, &params, 4)},
        );
    }

    pub fn encodeNonCausalSwaSdpaF32(
        self: *const DFlash2KernelLib,
        enc: *ComputeEncoder,
        q: BufferSlice,
        k_ring: BufferSlice,
        v_ring: BufferSlice,
        k_noise: BufferSlice,
        v_noise: BufferSlice,
        out: BufferSlice,
        q_len: usize,
        ctx_len: usize,
        ring_cap: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
    ) MetalError!void {
        if (q_len == 0) return;
        const params = DFlash2NonCausalSwaParams{
            .q_len = try checkedU32(q_len),
            .ctx_len = try checkedU32(ctx_len),
            .ring_cap = try checkedU32(ring_cap),
            .n_heads = try checkedU32(n_heads),
            .n_kv_heads = try checkedU32(n_kv_heads),
            .head_dim = try checkedU32(head_dim),
            .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim))),
            .num_splits = 1,
        };
        try enc.dispatchThreadgroups(
            &self.noncausal_swa_sdpa_f32,
            .{ @intCast(n_heads), @intCast(q_len), 1 },
            .{ 128, 1, 1 },
            &.{ q.binding(0), k_ring.binding(1), v_ring.binding(2), k_noise.binding(3), v_noise.binding(4), out.binding(5) },
            &.{BytesBinding.fromValue(DFlash2NonCausalSwaParams, &params, 6)},
        );
    }

    pub fn encodeNonCausalSwaSdpa(
        self: *const DFlash2KernelLib,
        enc: *ComputeEncoder,
        q: BufferSlice,
        k_ring: BufferSlice,
        v_ring: BufferSlice,
        k_noise: BufferSlice,
        v_noise: BufferSlice,
        out: BufferSlice,
        q_len: usize,
        ctx_len: usize,
        ring_cap: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
    ) MetalError!void {
        if (q_len == 0) return;
        const params = DFlash2NonCausalSwaParams{
            .q_len = try checkedU32(q_len),
            .ctx_len = try checkedU32(ctx_len),
            .ring_cap = try checkedU32(ring_cap),
            .n_heads = try checkedU32(n_heads),
            .n_kv_heads = try checkedU32(n_kv_heads),
            .head_dim = try checkedU32(head_dim),
            .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim))),
            .num_splits = 1,
        };
        try enc.dispatchThreadgroups(
            &self.noncausal_swa_sdpa_f16kv,
            .{ @intCast(n_heads), @intCast(q_len), 1 },
            .{ 128, 1, 1 },
            &.{ q.binding(0), k_ring.binding(1), v_ring.binding(2), k_noise.binding(3), v_noise.binding(4), out.binding(5) },
            &.{BytesBinding.fromValue(DFlash2NonCausalSwaParams, &params, 6)},
        );
    }

    pub fn encodeNonCausalSwaSdpaNaxHd128Stage1(
        self: *const DFlash2KernelLib,
        enc: *ComputeEncoder,
        q: BufferSlice,
        k_ring: BufferSlice,
        v_ring: BufferSlice,
        k_noise: BufferSlice,
        v_noise: BufferSlice,
        out: BufferSlice,
        partial_o: ?BufferSlice,
        partial_ml: ?BufferSlice,
        q_len: usize,
        ctx_len: usize,
        ring_cap: usize,
        n_heads: usize,
        n_kv_heads: usize,
        requested_splits: usize,
        f16_out: bool,
    ) MetalError!usize {
        if (q_len == 0) return 0;
        const pipe = if (f16_out)
            &(self.noncausal_swa_sdpa_f16kv_nax_hd128_f16out orelse return error.Metal4Unavailable)
        else
            &(self.noncausal_swa_sdpa_f16kv_nax_hd128 orelse return error.Metal4Unavailable);

        const win_len: usize = if (ring_cap > 0) @min(ctx_len, ring_cap) else 0;
        const total_kv: usize = win_len + q_len;
        const num_tiles: usize = (total_kv + 31) / 32;
        const can_split = (partial_o != null and partial_ml != null);
        const eff_splits: usize = if (can_split)
            @max(@as(usize, 1), @min(@min(requested_splits, MAX_DFLASH2_SWA_SPLITS), num_tiles))
        else
            1;

        const gqa = n_heads / n_kv_heads;
        const total_m = q_len * gqa;
        const q_tiles = (total_m + 31) / 32;

        const params = DFlash2NonCausalSwaParams{
            .q_len = try checkedU32(q_len),
            .ctx_len = try checkedU32(ctx_len),
            .ring_cap = try checkedU32(ring_cap),
            .n_heads = try checkedU32(n_heads),
            .n_kv_heads = try checkedU32(n_kv_heads),
            .head_dim = 128,
            .scale = 1.0 / @sqrt(@as(f32, 128.0)),
            .num_splits = try checkedU32(eff_splits),
        };
        const po_bind = partial_o orelse out;
        const pml_bind = partial_ml orelse out;

        try enc.dispatchThreadgroups(
            pipe,
            .{ @intCast(n_kv_heads), @intCast(q_tiles), @intCast(eff_splits) },
            .{ 128, 1, 1 },
            &.{
                q.binding(0),
                k_ring.binding(1),
                v_ring.binding(2),
                k_noise.binding(3),
                v_noise.binding(4),
                out.binding(5),
                po_bind.binding(6),
                pml_bind.binding(7),
            },
            &.{BytesBinding.fromValue(DFlash2NonCausalSwaParams, &params, 8)},
        );
        return eff_splits;
    }

    pub fn encodeNonCausalSwaSdpaSplitCombine(
        self: *const DFlash2KernelLib,
        enc: *ComputeEncoder,
        partial_o: BufferSlice,
        partial_ml: BufferSlice,
        out: BufferSlice,
        q_len: usize,
        n_heads: usize,
        eff_splits: usize,
        f16_out: bool,
    ) MetalError!void {
        if (q_len == 0 or eff_splits <= 1) return;
        const combine_params = DFlash2SwaSplitCombineParams{
            .q_len = try checkedU32(q_len),
            .n_heads = try checkedU32(n_heads),
            .head_dim = 128,
            .num_splits = try checkedU32(eff_splits),
        };
        const pipe = if (f16_out)
            &self.noncausal_swa_sdpa_split_combine_f16out
        else
            &self.noncausal_swa_sdpa_split_combine_f32;
        try enc.dispatchThreadgroups(
            pipe,
            .{ @intCast(n_heads), @intCast(q_len), 1 },
            .{ 128, 1, 1 },
            &.{ partial_o.binding(0), partial_ml.binding(1), out.binding(2) },
            &.{BytesBinding.fromValue(DFlash2SwaSplitCombineParams, &combine_params, 3)},
        );
    }

    /// Dispatches Apple10+ NAX query/GQA-tiled Split-KV non-causal SWA SDPA for `head_dim == 128`.
    /// When `num_splits > 1`, `partial_o` and `partial_ml` must be provided and a split-combine
    /// pass is automatically encoded right after a memory barrier.
    pub fn encodeNonCausalSwaSdpaNaxHd128(
        self: *const DFlash2KernelLib,
        enc: *ComputeEncoder,
        q: BufferSlice,
        k_ring: BufferSlice,
        v_ring: BufferSlice,
        k_noise: BufferSlice,
        v_noise: BufferSlice,
        out: BufferSlice,
        partial_o: ?BufferSlice,
        partial_ml: ?BufferSlice,
        q_len: usize,
        ctx_len: usize,
        ring_cap: usize,
        n_heads: usize,
        n_kv_heads: usize,
        requested_splits: usize,
    ) MetalError!void {
        const eff_splits = try self.encodeNonCausalSwaSdpaNaxHd128Stage1(
            enc,
            q,
            k_ring,
            v_ring,
            k_noise,
            v_noise,
            out,
            partial_o,
            partial_ml,
            q_len,
            ctx_len,
            ring_cap,
            n_heads,
            n_kv_heads,
            requested_splits,
            false,
        );
        if (eff_splits > 1) {
            enc.memoryBarrier();
            try self.encodeNonCausalSwaSdpaSplitCombine(
                enc,
                partial_o.?,
                partial_ml.?,
                out,
                q_len,
                n_heads,
                eff_splits,
                false,
            );
        }
    }

    pub fn encodeNonCausalSwaSdpaNaxHd128F16Out(
        self: *const DFlash2KernelLib,
        enc: *ComputeEncoder,
        q: BufferSlice,
        k_ring: BufferSlice,
        v_ring: BufferSlice,
        k_noise: BufferSlice,
        v_noise: BufferSlice,
        out_f16: BufferSlice,
        partial_o: ?BufferSlice,
        partial_ml: ?BufferSlice,
        q_len: usize,
        ctx_len: usize,
        ring_cap: usize,
        n_heads: usize,
        n_kv_heads: usize,
        requested_splits: usize,
    ) MetalError!void {
        const eff_splits = try self.encodeNonCausalSwaSdpaNaxHd128Stage1(
            enc,
            q,
            k_ring,
            v_ring,
            k_noise,
            v_noise,
            out_f16,
            partial_o,
            partial_ml,
            q_len,
            ctx_len,
            ring_cap,
            n_heads,
            n_kv_heads,
            requested_splits,
            true,
        );
        if (eff_splits > 1) {
            enc.memoryBarrier();
            try self.encodeNonCausalSwaSdpaSplitCombine(
                enc,
                partial_o.?,
                partial_ml.?,
                out_f16,
                q_len,
                n_heads,
                eff_splits,
                true,
            );
        }
    }

    pub fn encodeTopK(
        self: *const DFlash2KernelLib,
        enc: *ComputeEncoder,
        logits: BufferSlice,
        out_ids: BufferSlice,
        out_vals: BufferSlice,
        rows: usize,
        vocab_size: usize,
        top_k: usize,
    ) MetalError!void {
        return self.encodeTopKWithTail(enc, logits, out_ids, out_vals, rows, vocab_size, top_k, 0, 0);
    }

    pub fn encodeTopKWithTail(
        self: *const DFlash2KernelLib,
        enc: *ComputeEncoder,
        logits: BufferSlice,
        out_ids: BufferSlice,
        out_vals: BufferSlice,
        rows: usize,
        vocab_size: usize,
        top_k: usize,
        tail_len: usize,
        tail_vocab_base: usize,
    ) MetalError!void {
        if (rows == 0) return;
        const params = DFlash2TopKParams{
            .rows = try checkedU32(rows),
            .vocab_size = try checkedU32(vocab_size),
            .top_k = try checkedU32(top_k),
            .num_splits = 1,
            .tail_len = try checkedU32(tail_len),
            .tail_vocab_base = try checkedU32(tail_vocab_base),
        };
        try enc.dispatchThreadgroups(
            &self.topk_f32,
            .{ @intCast(rows), 1, 1 },
            .{ 256, 1, 1 },
            &.{ logits.binding(0), out_ids.binding(1), out_vals.binding(2) },
            &.{BytesBinding.fromValue(DFlash2TopKParams, &params, 3)},
        );
    }

    pub fn encodeTopKSplitV(
        self: *const DFlash2KernelLib,
        enc: *ComputeEncoder,
        logits: BufferSlice,
        part_ids: BufferSlice,
        part_vals: BufferSlice,
        out_ids: BufferSlice,
        out_vals: BufferSlice,
        rows: usize,
        vocab_size: usize,
        top_k: usize,
    ) MetalError!void {
        return self.encodeTopKSplitVWithTail(enc, logits, part_ids, part_vals, out_ids, out_vals, rows, vocab_size, top_k, 0, 0);
    }

    pub fn encodeTopKSplitVWithTail(
        self: *const DFlash2KernelLib,
        enc: *ComputeEncoder,
        logits: BufferSlice,
        part_ids: BufferSlice,
        part_vals: BufferSlice,
        out_ids: BufferSlice,
        out_vals: BufferSlice,
        rows: usize,
        vocab_size: usize,
        top_k: usize,
        tail_len: usize,
        tail_vocab_base: usize,
    ) MetalError!void {
        if (rows == 0) return;
        const num_splits: usize = MAX_DFLASH2_TOPK_SPLITS;
        const params = DFlash2TopKParams{
            .rows = try checkedU32(rows),
            .vocab_size = try checkedU32(vocab_size),
            .top_k = try checkedU32(top_k),
            .num_splits = @intCast(num_splits),
            .tail_len = try checkedU32(tail_len),
            .tail_vocab_base = try checkedU32(tail_vocab_base),
        };
        try enc.dispatchThreadgroups(
            &self.topk_splitv_stage1_f32,
            .{ @intCast(num_splits), @intCast(rows), 1 },
            .{ 256, 1, 1 },
            &.{ logits.binding(0), part_ids.binding(1), part_vals.binding(2) },
            &.{BytesBinding.fromValue(DFlash2TopKParams, &params, 3)},
        );
        enc.memoryBarrier();
        try enc.dispatchThreadgroups(
            &self.topk_splitv_stage2_f32,
            .{ @intCast(rows), 1, 1 },
            .{ 256, 1, 1 },
            &.{ part_ids.binding(0), part_vals.binding(1), out_ids.binding(2), out_vals.binding(3) },
            &.{BytesBinding.fromValue(DFlash2TopKParams, &params, 4)},
        );
    }

    pub fn encodeTopKF16WithTail(
        self: *const DFlash2KernelLib,
        enc: *ComputeEncoder,
        logits_f16: BufferSlice,
        out_ids: BufferSlice,
        out_vals: BufferSlice,
        rows: usize,
        vocab_size: usize,
        top_k: usize,
        tail_len: usize,
        tail_vocab_base: usize,
    ) MetalError!void {
        if (rows == 0) return;
        const params = DFlash2TopKParams{
            .rows = try checkedU32(rows),
            .vocab_size = try checkedU32(vocab_size),
            .top_k = try checkedU32(top_k),
            .num_splits = 1,
            .tail_len = try checkedU32(tail_len),
            .tail_vocab_base = try checkedU32(tail_vocab_base),
        };
        try enc.dispatchThreadgroups(
            &self.topk_f16,
            .{ @intCast(rows), 1, 1 },
            .{ 256, 1, 1 },
            &.{ logits_f16.binding(0), out_ids.binding(1), out_vals.binding(2) },
            &.{BytesBinding.fromValue(DFlash2TopKParams, &params, 3)},
        );
    }

    pub fn encodeTopKSplitVF16WithTail(
        self: *const DFlash2KernelLib,
        enc: *ComputeEncoder,
        logits_f16: BufferSlice,
        part_ids: BufferSlice,
        part_vals: BufferSlice,
        out_ids: BufferSlice,
        out_vals: BufferSlice,
        rows: usize,
        vocab_size: usize,
        top_k: usize,
        tail_len: usize,
        tail_vocab_base: usize,
    ) MetalError!void {
        if (rows == 0) return;
        const num_splits: usize = MAX_DFLASH2_TOPK_SPLITS;
        const params = DFlash2TopKParams{
            .rows = try checkedU32(rows),
            .vocab_size = try checkedU32(vocab_size),
            .top_k = try checkedU32(top_k),
            .num_splits = @intCast(num_splits),
            .tail_len = try checkedU32(tail_len),
            .tail_vocab_base = try checkedU32(tail_vocab_base),
        };
        try enc.dispatchThreadgroups(
            &self.topk_splitv_stage1_f16,
            .{ @intCast(num_splits), @intCast(rows), 1 },
            .{ 256, 1, 1 },
            &.{ logits_f16.binding(0), part_ids.binding(1), part_vals.binding(2) },
            &.{BytesBinding.fromValue(DFlash2TopKParams, &params, 3)},
        );
        enc.memoryBarrier();
        try enc.dispatchThreadgroups(
            &self.topk_splitv_stage2_f32,
            .{ @intCast(rows), 1, 1 },
            .{ 256, 1, 1 },
            &.{ part_ids.binding(0), part_vals.binding(1), out_ids.binding(2), out_vals.binding(3) },
            &.{BytesBinding.fromValue(DFlash2TopKParams, &params, 4)},
        );
    }

    pub fn encodeConcatTaps(
        self: *const DFlash2KernelLib,
        enc: *ComputeEncoder,
        taps: BufferSlice,
        out: BufferSlice,
        count: usize,
        num_taps: usize,
        hidden_size: usize,
    ) MetalError!void {
        if (count == 0) return;
        const total_d = num_taps * hidden_size;
        const params = DFlash2ConcatTapsParams{
            .count = try checkedU32(count),
            .num_taps = try checkedU32(num_taps),
            .hidden_size = try checkedU32(hidden_size),
        };
        const tg_x: u64 = @min(@as(u64, @intCast(total_d)), @as(u64, 256));
        try enc.dispatchThreads(
            &self.concat_taps_f32,
            .{ @intCast(total_d), @intCast(count), 1 },
            .{ tg_x, 1, 1 },
            &.{ taps.binding(0), out.binding(1) },
            &.{BytesBinding.fromValue(DFlash2ConcatTapsParams, &params, 2)},
        );
    }

    pub fn encodeEmbedLookupA8G64(
        self: *const DFlash2KernelLib,
        enc: *ComputeEncoder,
        tokens: BufferSlice,
        w: BufferSlice,
        scales: BufferSlice,
        biases: BufferSlice,
        out: BufferSlice,
        seq_len: usize,
        d: usize,
    ) MetalError!void {
        if (seq_len == 0 or d == 0) return;
        const params = DFlash2EmbedA8G64Params{
            .seq_len = try checkedU32(seq_len),
            .d = try checkedU32(d),
            .groups = try checkedU32(d / 64),
        };
        const tg_x: u64 = @min(@as(u64, @intCast(d)), @as(u64, 256));
        try enc.dispatchThreads(
            &self.embed_lookup_a8g64,
            .{ @intCast(d), @intCast(seq_len), 1 },
            .{ tg_x, 1, 1 },
            &.{ tokens.binding(0), w.binding(1), scales.binding(2), biases.binding(3), out.binding(4) },
            &.{BytesBinding.fromValue(DFlash2EmbedA8G64Params, &params, 5)},
        );
    }
};

// ============================================================================
// 3. Host Weights (FP32) & Compact Host Codebook Table (`f32` or `i8`)
// ============================================================================

pub const DFlash2LayerHostWeights = struct {
    input_layernorm: []f32,
    post_attention_layernorm: []f32,
    attn_conv_base: []f32, // [2, 2, D]
    attn_conv_proj: []f32, // [convProjOutDim, D]
    q_proj: []f32, // [qDim, D]
    k_proj: []f32, // [kvDim, D]
    v_proj: []f32, // [kvDim, D]
    o_proj: []f32, // [D, qDim]
    q_norm: []f32, // [head_dim]
    k_norm: []f32, // [head_dim]
    mlp_conv_base: []f32, // [2, 2, D]
    mlp_conv_proj: []f32, // [convProjOutDim, D]
    gate_proj: []f32, // [FF, D]
    up_proj: []f32, // [FF, D]
    down_proj: []f32, // [D, FF]

    pub fn deinit(self: *DFlash2LayerHostWeights, allocator: std.mem.Allocator) void {
        allocator.free(self.down_proj);
        allocator.free(self.up_proj);
        allocator.free(self.gate_proj);
        allocator.free(self.mlp_conv_proj);
        allocator.free(self.mlp_conv_base);
        allocator.free(self.k_norm);
        allocator.free(self.q_norm);
        allocator.free(self.o_proj);
        allocator.free(self.v_proj);
        allocator.free(self.k_proj);
        allocator.free(self.q_proj);
        allocator.free(self.attn_conv_proj);
        allocator.free(self.attn_conv_base);
        allocator.free(self.post_attention_layernorm);
        allocator.free(self.input_layernorm);
    }
};

pub const DFlash2HostWeights = struct {
    allocator: std.mem.Allocator,
    config: DFlash2Config,
    fc: []f32, // [D, fcInDim]
    hidden_norm: []f32, // [D]
    norm: []f32, // [D]
    selector_hidden_proj: []f32, // [selector_rank, D]
    predecessor_codebook: []f32, // [vocab_size, selector_rank]
    successor_codebook: []f32, // [vocab_size, selector_rank]
    layers: []DFlash2LayerHostWeights,

    pub fn initSynthetic(
        allocator: std.mem.Allocator,
        cfg: DFlash2Config,
        seed: u64,
    ) DFlash2Error!DFlash2HostWeights {
        try cfg.validate();
        var rng = SplitMix64.init(seed);

        const d = cfg.hidden_size;
        const ff = cfg.intermediate_size;
        const q_dim = cfg.qDim();
        const kv_dim = cfg.kvDim();
        const hd = cfg.head_dim;
        const r = cfg.selector_rank;
        const cproj = cfg.convProjOutDim();

        const fc = try allocRandF32(allocator, d * cfg.fcInDim(), &rng, 0.08);
        errdefer allocator.free(fc);
        const hidden_norm = try allocNormF32(allocator, d, &rng, 0.9, 0.2);
        errdefer allocator.free(hidden_norm);
        const norm = try allocNormF32(allocator, d, &rng, 1.1, 0.2);
        errdefer allocator.free(norm);
        const selector_hidden_proj = try allocRandF32(allocator, r * d, &rng, 0.12);
        errdefer allocator.free(selector_hidden_proj);
        const predecessor_codebook = try allocRandF32(allocator, cfg.vocab_size * r, &rng, 0.25);
        errdefer allocator.free(predecessor_codebook);
        const successor_codebook = try allocRandF32(allocator, cfg.vocab_size * r, &rng, 0.25);
        errdefer allocator.free(successor_codebook);

        const layers = try allocator.alloc(DFlash2LayerHostWeights, cfg.num_hidden_layers);
        var built: usize = 0;
        errdefer {
            for (layers[0..built]) |*lw| lw.deinit(allocator);
            allocator.free(layers);
        }

        for (0..cfg.num_hidden_layers) |li| {
            const input_ln = try allocNormF32(allocator, d, &rng, 0.85, 0.15);
            errdefer allocator.free(input_ln);
            const post_ln = try allocNormF32(allocator, d, &rng, 0.85, 0.15);
            errdefer allocator.free(post_ln);
            const attn_cb = try allocConvBaseF32(allocator, d, &rng);
            errdefer allocator.free(attn_cb);
            const attn_cp = try allocRandF32(allocator, cproj * d, &rng, 0.08);
            errdefer allocator.free(attn_cp);
            const q_p = try allocRandF32(allocator, q_dim * d, &rng, 0.10);
            errdefer allocator.free(q_p);
            const k_p = try allocRandF32(allocator, kv_dim * d, &rng, 0.10);
            errdefer allocator.free(k_p);
            const v_p = try allocRandF32(allocator, kv_dim * d, &rng, 0.10);
            errdefer allocator.free(v_p);
            const o_p = try allocRandF32(allocator, d * q_dim, &rng, 0.10);
            errdefer allocator.free(o_p);
            const q_n = try allocNormF32(allocator, hd, &rng, 1.0, 0.2);
            errdefer allocator.free(q_n);
            const k_n = try allocNormF32(allocator, hd, &rng, 1.0, 0.2);
            errdefer allocator.free(k_n);
            const mlp_cb = try allocConvBaseF32(allocator, d, &rng);
            errdefer allocator.free(mlp_cb);
            const mlp_cp = try allocRandF32(allocator, cproj * d, &rng, 0.08);
            errdefer allocator.free(mlp_cp);
            const gate_p = try allocRandF32(allocator, ff * d, &rng, 0.09);
            errdefer allocator.free(gate_p);
            const up_p = try allocRandF32(allocator, ff * d, &rng, 0.09);
            errdefer allocator.free(up_p);
            const down_p = try allocRandF32(allocator, d * ff, &rng, 0.09);

            layers[li] = .{
                .input_layernorm = input_ln,
                .post_attention_layernorm = post_ln,
                .attn_conv_base = attn_cb,
                .attn_conv_proj = attn_cp,
                .q_proj = q_p,
                .k_proj = k_p,
                .v_proj = v_p,
                .o_proj = o_p,
                .q_norm = q_n,
                .k_norm = k_n,
                .mlp_conv_base = mlp_cb,
                .mlp_conv_proj = mlp_cp,
                .gate_proj = gate_p,
                .up_proj = up_p,
                .down_proj = down_p,
            };
            built += 1;
        }

        return .{
            .allocator = allocator,
            .config = cfg,
            .fc = fc,
            .hidden_norm = hidden_norm,
            .norm = norm,
            .selector_hidden_proj = selector_hidden_proj,
            .predecessor_codebook = predecessor_codebook,
            .successor_codebook = successor_codebook,
            .layers = layers,
        };
    }

    pub fn deinit(self: *DFlash2HostWeights) void {
        for (self.layers) |*lw| lw.deinit(self.allocator);
        self.allocator.free(self.layers);
        self.allocator.free(self.successor_codebook);
        self.allocator.free(self.predecessor_codebook);
        self.allocator.free(self.selector_hidden_proj);
        self.allocator.free(self.norm);
        self.allocator.free(self.hidden_norm);
        self.allocator.free(self.fc);
    }
};

fn allocRandF32(allocator: std.mem.Allocator, len: usize, rng: *SplitMix64, scale: f32) std.mem.Allocator.Error![]f32 {
    const out = try allocator.alloc(f32, len);
    for (out) |*v| {
        const u: f32 = @floatCast(rng.nextUnitF64() * 2.0 - 1.0);
        v.* = u * scale;
    }
    return out;
}

fn allocNormF32(allocator: std.mem.Allocator, len: usize, rng: *SplitMix64, center: f32, spread: f32) std.mem.Allocator.Error![]f32 {
    const out = try allocator.alloc(f32, len);
    for (out) |*v| {
        const u: f32 = @floatCast(rng.nextUnitF64() * 2.0 - 1.0);
        v.* = center + u * spread;
    }
    return out;
}

fn allocConvBaseF32(allocator: std.mem.Allocator, d: usize, rng: *SplitMix64) std.mem.Allocator.Error![]f32 {
    const out = try allocator.alloc(f32, 4 * d);
    // [stage 0 tap 0] ~ 1.0, [stage 0 tap 1] ~ 0.15, [stage 1 tap 0] ~ 1.0, [stage 1 tap 1] ~ 0.15
    for (0..2) |stage| {
        for (0..2) |tap| {
            const base = (stage * 2 + tap) * d;
            const center: f32 = if (tap == 0) 1.0 else 0.12;
            const spread: f32 = 0.12;
            for (0..d) |c| {
                const u: f32 = @floatCast(rng.nextUnitF64() * 2.0 - 1.0);
                out[base + c] = center + u * spread;
            }
        }
    }
    return out;
}

/// Host-accessible codebook (`[vocab_size, rank]`) in either exact FP32 or compact per-row INT8 (`~64 MB` at 248K x 256).
pub const CodebookTable = union(WeightPrecision) {
    f32: struct {
        data: []f32,
        rows: usize,
        cols: usize,
    },
    i8: struct {
        data: []i8,
        scales: []f32,
        rows: usize,
        cols: usize,
    },

    pub fn fromF32(
        allocator: std.mem.Allocator,
        src: []const f32,
        rows: usize,
        cols: usize,
        precision: WeightPrecision,
    ) DFlash2Error!CodebookTable {
        if (src.len != rows * cols) return error.InvalidShape;
        switch (precision) {
            .f32 => {
                const dup = try allocator.dupe(f32, src);
                return .{ .f32 = .{ .data = dup, .rows = rows, .cols = cols } };
            },
            .i8 => {
                const q = try core.quant.quantizeRowWiseI8(allocator, src, rows, cols);
                return .{ .i8 = .{ .data = q.data, .scales = q.scales, .rows = rows, .cols = cols } };
            },
        }
    }

    pub fn fromSafetensorsStreaming(
        allocator: std.mem.Allocator,
        st: *const StreamingSafetensors,
        name: []const u8,
        rows: usize,
        cols: usize,
        precision: WeightPrecision,
    ) DFlash2Error!CodebookTable {
        const loc = st.findTensor(name) orelse return error.TensorNotFound;
        if (loc.shape.len != 2 or loc.shape[0] != rows or loc.shape[1] != cols) {
            return error.TensorShapeMismatch;
        }
        switch (precision) {
            .f32 => {
                const buf = try allocator.alloc(f32, rows * cols);
                errdefer allocator.free(buf);
                try st.readTensorAsF32(name, buf);
                return .{ .f32 = .{ .data = buf, .rows = rows, .cols = cols } };
            },
            .i8 => {
                const q_data = try allocator.alloc(i8, rows * cols);
                errdefer allocator.free(q_data);
                const scales = try allocator.alloc(f32, rows);
                errdefer allocator.free(scales);

                const chunk_rows: usize = @min(rows, @as(usize, 8192));
                const tmp = try allocator.alloc(f32, chunk_rows * cols);
                defer allocator.free(tmp);

                var r0: usize = 0;
                while (r0 < rows) {
                    const take: usize = @min(chunk_rows, rows - r0);
                    try st.readTensorSliceAsF32(name, r0 * cols, tmp[0 .. take * cols]);
                    for (0..take) |ri| {
                        const row_src = tmp[ri * cols ..][0..cols];
                        const row_dst = q_data[(r0 + ri) * cols ..][0..cols];
                        var amax: f32 = 0.0;
                        for (row_src) |v| {
                            const av = @abs(v);
                            if (av > amax) amax = av;
                        }
                        const scale: f32 = amax / 127.0;
                        const inv: f32 = core.quant.safeInvScaleI8(amax);
                        scales[r0 + ri] = scale;
                        for (row_src, 0..) |v, ci| {
                            row_dst[ci] = core.quant.roundToNearestEvenI8(v * inv);
                        }
                    }
                    r0 += take;
                }
                return .{ .i8 = .{ .data = q_data, .scales = scales, .rows = rows, .cols = cols } };
            },
        }
    }

    pub fn fromQ38pStreaming(
        allocator: std.mem.Allocator,
        reader: *const q38p_io.Q38pReader,
        name: []const u8,
        rows: usize,
        cols: usize,
        precision: WeightPrecision,
    ) (DFlash2Error || q38p_io.Q38pError || Io.File.ReadPositionalError)!CodebookTable {
        return fromQ38pStreamingWithPool(allocator, reader, name, rows, cols, precision, null);
    }

    fn fromQ38pStreamingWithPool(
        allocator: std.mem.Allocator,
        reader: *const q38p_io.Q38pReader,
        name: []const u8,
        rows: usize,
        cols: usize,
        precision: WeightPrecision,
        pool: ?*QuantWorkerPool,
    ) (DFlash2Error || q38p_io.Q38pError || Io.File.ReadPositionalError)!CodebookTable {
        const entry = reader.findTensor(name) orelse return error.MissingTensor;
        if (entry.dtype != .f16 and entry.dtype != .f32) return error.TensorDTypeMismatch;
        if (entry.ndim != 2 or entry.shape[0] != rows or entry.shape[1] != cols) {
            return error.TensorShapeMismatch;
        }
        switch (precision) {
            .f32 => {
                const buf = try allocator.alloc(f32, rows * cols);
                errdefer allocator.free(buf);
                try reader.readTensorAsF32(name, buf);
                return .{ .f32 = .{ .data = buf, .rows = rows, .cols = cols } };
            },
            .i8 => {
                const q_data = try allocator.alloc(i8, rows * cols);
                errdefer allocator.free(q_data);
                const scales = try allocator.alloc(f32, rows);
                errdefer allocator.free(scales);

                try quantizeQ38pRowsToI8Parallel(allocator, reader, entry, rows, cols, q_data, scales, pool);
                return .{ .i8 = .{ .data = q_data, .scales = scales, .rows = rows, .cols = cols } };
            },
        }
    }

    pub fn deinit(self: *CodebookTable, allocator: std.mem.Allocator) void {
        switch (self.*) {
            .f32 => |t| allocator.free(t.data),
            .i8 => |t| {
                allocator.free(t.scales);
                allocator.free(t.data);
            },
        }
    }

    pub fn byteLen(self: *const CodebookTable) usize {
        return switch (self.*) {
            .f32 => |t| t.data.len * @sizeOf(f32),
            .i8 => |t| t.data.len * @sizeOf(i8) + t.scales.len * @sizeOf(f32),
        };
    }

    pub fn rowCount(self: *const CodebookTable) usize {
        return switch (self.*) {
            .f32 => |t| t.rows,
            .i8 => |t| t.rows,
        };
    }

    pub fn colCount(self: *const CodebookTable) usize {
        return switch (self.*) {
            .f32 => |t| t.cols,
            .i8 => |t| t.cols,
        };
    }

    pub fn readRowF64(self: *const CodebookTable, row: usize, dst: []f64) void {
        const V8f64 = @Vector(8, f64);
        switch (self.*) {
            .f32 => |t| {
                const src = t.data[row * t.cols ..][0..t.cols];
                var i: usize = 0;
                while (i + 8 <= t.cols) : (i += 8) {
                    const vf: @Vector(8, f32) = src[i..][0..8].*;
                    const vd: V8f64 = vf;
                    dst[i..][0..8].* = vd;
                }
                while (i < t.cols) : (i += 1) dst[i] = src[i];
            },
            .i8 => |t| {
                const src = t.data[row * t.cols ..][0..t.cols];
                const sc: f64 = t.scales[row];
                const vsc: V8f64 = @splat(sc);
                var i: usize = 0;
                while (i + 8 <= t.cols) : (i += 8) {
                    const vi: @Vector(8, i8) = src[i..][0..8].*;
                    const vd: V8f64 = @floatFromInt(vi);
                    dst[i..][0..8].* = vd * vsc;
                }
                while (i < t.cols) : (i += 1) dst[i] = @as(f64, @floatFromInt(src[i])) * sc;
            },
        }
    }

    pub fn dotRowF64(self: *const CodebookTable, row: usize, vec: []const f64) f64 {
        const V8f64 = @Vector(8, f64);
        switch (self.*) {
            .f32 => |t| {
                const src = t.data[row * t.cols ..][0..t.cols];
                var vacc: V8f64 = @splat(0.0);
                var i: usize = 0;
                while (i + 8 <= t.cols) : (i += 8) {
                    const vf: @Vector(8, f32) = src[i..][0..8].*;
                    const vd: V8f64 = vf;
                    const vv: V8f64 = vec[i..][0..8].*;
                    vacc += vd * vv;
                }
                var acc: f64 = @reduce(.Add, vacc);
                while (i < t.cols) : (i += 1) acc += @as(f64, src[i]) * vec[i];
                return acc;
            },
            .i8 => |t| {
                const src = t.data[row * t.cols ..][0..t.cols];
                const sc: f64 = t.scales[row];
                var vacc: V8f64 = @splat(0.0);
                var i: usize = 0;
                while (i + 8 <= t.cols) : (i += 8) {
                    const vi: @Vector(8, i8) = src[i..][0..8].*;
                    const vd: V8f64 = @floatFromInt(vi);
                    const vv: V8f64 = vec[i..][0..8].*;
                    vacc += vd * vv;
                }
                var acc: f64 = @reduce(.Add, vacc);
                while (i < t.cols) : (i += 1) acc += @as(f64, @floatFromInt(src[i])) * vec[i];
                return acc * sc;
            },
        }
    }
};

// ============================================================================
// 4. Device-Resident DFlash-2 Weights (`f32` parity OR `i8-nax16` ~1.92 GB)
// ============================================================================

pub const DFlash2LayerMetalWeights = struct {
    input_layernorm: Buffer,
    post_attention_layernorm: Buffer,
    attn_conv_base: Buffer,
    attn_conv_proj: MetalLinearWeight,
    q_proj: MetalLinearWeight,
    k_proj: MetalLinearWeight,
    v_proj: MetalLinearWeight,
    o_proj: MetalLinearWeight,
    q_norm: Buffer,
    k_norm: Buffer,
    mlp_conv_base: Buffer,
    mlp_conv_proj: MetalLinearWeight,
    gate_proj: MetalLinearWeight,
    up_proj: MetalLinearWeight,
    down_proj: MetalLinearWeight,

    pub fn deinit(self: *DFlash2LayerMetalWeights) void {
        self.down_proj.deinit();
        self.up_proj.deinit();
        self.gate_proj.deinit();
        self.mlp_conv_proj.deinit();
        self.mlp_conv_base.deinit();
        self.k_norm.deinit();
        self.q_norm.deinit();
        self.o_proj.deinit();
        self.v_proj.deinit();
        self.k_proj.deinit();
        self.q_proj.deinit();
        self.attn_conv_proj.deinit();
        self.attn_conv_base.deinit();
        self.post_attention_layernorm.deinit();
        self.input_layernorm.deinit();
    }

    pub fn gpuByteLen(self: *const DFlash2LayerMetalWeights) usize {
        return @as(usize, @intCast(self.input_layernorm.logical_bytes)) +
            @as(usize, @intCast(self.post_attention_layernorm.logical_bytes)) +
            @as(usize, @intCast(self.attn_conv_base.logical_bytes)) +
            self.attn_conv_proj.byteLen() +
            self.q_proj.byteLen() +
            self.k_proj.byteLen() +
            self.v_proj.byteLen() +
            self.o_proj.byteLen() +
            @as(usize, @intCast(self.q_norm.logical_bytes)) +
            @as(usize, @intCast(self.k_norm.logical_bytes)) +
            @as(usize, @intCast(self.mlp_conv_base.logical_bytes)) +
            self.mlp_conv_proj.byteLen() +
            self.gate_proj.byteLen() +
            self.up_proj.byteLen() +
            self.down_proj.byteLen();
    }
};

pub const DFlash2MetalWeights = struct {
    allocator: std.mem.Allocator,
    config: DFlash2Config,
    precision: WeightPrecision,
    fc: MetalLinearWeight,
    hidden_norm: Buffer,
    norm: Buffer,
    selector_hidden_proj: MetalLinearWeight,
    predecessor_codebook: CodebookTable,
    successor_codebook: CodebookTable,
    layers: []DFlash2LayerMetalWeights,
    loaded_tensor_count: usize = 0,
    total_params: usize = 0,

    pub fn deinit(self: *DFlash2MetalWeights) void {
        for (self.layers) |*lw| lw.deinit();
        self.allocator.free(self.layers);
        self.successor_codebook.deinit(self.allocator);
        self.predecessor_codebook.deinit(self.allocator);
        self.selector_hidden_proj.deinit();
        self.norm.deinit();
        self.hidden_norm.deinit();
        self.fc.deinit();
    }

    pub fn gpuByteLen(self: *const DFlash2MetalWeights) usize {
        var total: usize = self.fc.byteLen() +
            @as(usize, @intCast(self.hidden_norm.logical_bytes)) +
            @as(usize, @intCast(self.norm.logical_bytes)) +
            self.selector_hidden_proj.byteLen();
        for (self.layers) |*lw| total += lw.gpuByteLen();
        return total;
    }

    pub fn totalMemoryBytes(self: *const DFlash2MetalWeights) usize {
        return self.gpuByteLen() + self.predecessor_codebook.byteLen() + self.successor_codebook.byteLen();
    }

    pub fn uploadFromHost(
        allocator: std.mem.Allocator,
        device: *Device,
        host: *const DFlash2HostWeights,
        precision: WeightPrecision,
        mode: StorageMode,
    ) DFlash2Error!DFlash2MetalWeights {
        const cfg = host.config;
        try cfg.validate();

        const d = cfg.hidden_size;
        const ff = cfg.intermediate_size;
        const q_dim = cfg.qDim();
        const kv_dim = cfg.kvDim();
        const r = cfg.selector_rank;
        const cproj = cfg.convProjOutDim();

        var fc = try MetalLinearWeight.upload(allocator, device, host.fc, d, cfg.fcInDim(), precision, mode);
        errdefer fc.deinit();
        var hidden_norm = try gdn_metal.uploadF32Buffer(device, host.hidden_norm, mode);
        errdefer hidden_norm.deinit();
        var norm = try gdn_metal.uploadF32Buffer(device, host.norm, mode);
        errdefer norm.deinit();
        var selector_hidden_proj = try MetalLinearWeight.upload(allocator, device, host.selector_hidden_proj, r, d, precision, mode);
        errdefer selector_hidden_proj.deinit();
        var pred_cb = try CodebookTable.fromF32(allocator, host.predecessor_codebook, cfg.vocab_size, r, precision);
        errdefer pred_cb.deinit(allocator);
        var succ_cb = try CodebookTable.fromF32(allocator, host.successor_codebook, cfg.vocab_size, r, precision);
        errdefer succ_cb.deinit(allocator);

        const layers = try allocator.alloc(DFlash2LayerMetalWeights, cfg.num_hidden_layers);
        var built: usize = 0;
        errdefer {
            for (layers[0..built]) |*lw| lw.deinit();
            allocator.free(layers);
        }

        for (host.layers, 0..) |*src, li| {
            var input_ln = try gdn_metal.uploadF32Buffer(device, src.input_layernorm, mode);
            errdefer input_ln.deinit();
            var post_ln = try gdn_metal.uploadF32Buffer(device, src.post_attention_layernorm, mode);
            errdefer post_ln.deinit();
            var attn_cb = try gdn_metal.uploadF32Buffer(device, src.attn_conv_base, mode);
            errdefer attn_cb.deinit();
            var attn_cp = try MetalLinearWeight.upload(allocator, device, src.attn_conv_proj, cproj, d, precision, mode);
            errdefer attn_cp.deinit();
            var q_p = try MetalLinearWeight.upload(allocator, device, src.q_proj, q_dim, d, precision, mode);
            errdefer q_p.deinit();
            var k_p = try MetalLinearWeight.upload(allocator, device, src.k_proj, kv_dim, d, precision, mode);
            errdefer k_p.deinit();
            var v_p = try MetalLinearWeight.upload(allocator, device, src.v_proj, kv_dim, d, precision, mode);
            errdefer v_p.deinit();
            var o_p = try MetalLinearWeight.upload(allocator, device, src.o_proj, d, q_dim, precision, mode);
            errdefer o_p.deinit();
            var q_n = try gdn_metal.uploadF32Buffer(device, src.q_norm, mode);
            errdefer q_n.deinit();
            var k_n = try gdn_metal.uploadF32Buffer(device, src.k_norm, mode);
            errdefer k_n.deinit();
            var mlp_cb = try gdn_metal.uploadF32Buffer(device, src.mlp_conv_base, mode);
            errdefer mlp_cb.deinit();
            var mlp_cp = try MetalLinearWeight.upload(allocator, device, src.mlp_conv_proj, cproj, d, precision, mode);
            errdefer mlp_cp.deinit();
            var gate_p = try MetalLinearWeight.upload(allocator, device, src.gate_proj, ff, d, precision, mode);
            errdefer gate_p.deinit();
            var up_p = try MetalLinearWeight.upload(allocator, device, src.up_proj, ff, d, precision, mode);
            errdefer up_p.deinit();
            const down_p = try MetalLinearWeight.upload(allocator, device, src.down_proj, d, ff, precision, mode);

            layers[li] = .{
                .input_layernorm = input_ln,
                .post_attention_layernorm = post_ln,
                .attn_conv_base = attn_cb,
                .attn_conv_proj = attn_cp,
                .q_proj = q_p,
                .k_proj = k_p,
                .v_proj = v_p,
                .o_proj = o_p,
                .q_norm = q_n,
                .k_norm = k_n,
                .mlp_conv_base = mlp_cb,
                .mlp_conv_proj = mlp_cp,
                .gate_proj = gate_p,
                .up_proj = up_p,
                .down_proj = down_p,
            };
            built += 1;
        }

        return .{
            .allocator = allocator,
            .config = cfg,
            .precision = precision,
            .fc = fc,
            .hidden_norm = hidden_norm,
            .norm = norm,
            .selector_hidden_proj = selector_hidden_proj,
            .predecessor_codebook = pred_cb,
            .successor_codebook = succ_cb,
            .layers = layers,
            .loaded_tensor_count = cfg.expectedTensorCount(),
        };
    }

    /// Streams Apache-2.0 `incoai/Qwen3.8-27B-DFlash2` directly from Hugging Face safetensors
    /// (`config.json` + `model.safetensors`) into GPU `i8-nax16` (or `f32`) 1 tensor at a time!
    /// Verifies exact tensor count (81) and exact shapes for every tensor.
    pub fn loadFromSafetensorsDir(
        allocator: std.mem.Allocator,
        io: Io,
        device: *Device,
        dir_path: []const u8,
        precision: WeightPrecision,
        mode: StorageMode,
    ) DFlash2Error!DFlash2MetalWeights {
        var dir = try Io.Dir.cwd().openDir(io, dir_path, .{});
        defer dir.close(io);

        const cfg_bytes = try dir.readFileAlloc(io, "config.json", allocator, .limited(4 * 1024 * 1024));
        defer allocator.free(cfg_bytes);
        const cfg = try DFlash2Config.parseFromConfigJson(allocator, cfg_bytes);

        var st = try StreamingSafetensors.openDirPath(allocator, io, dir_path);
        defer st.deinit();

        const expected_tensors = cfg.expectedTensorCount();
        if (st.locs.len != expected_tensors) return error.TensorCountMismatch;

        var total_params: usize = 0;
        for (st.locs) |loc| total_params += loc.num_elements;

        const d = cfg.hidden_size;
        const ff = cfg.intermediate_size;
        const q_dim = cfg.qDim();
        const kv_dim = cfg.kvDim();
        const hd = cfg.head_dim;
        const r = cfg.selector_rank;
        const cproj = cfg.convProjOutDim();

        var fc = try streamLinear2d(allocator, device, &st, "fc.weight", d, cfg.fcInDim(), precision, mode);
        errdefer fc.deinit();
        var hidden_norm = try streamF321d(allocator, device, &st, "hidden_norm.weight", d, mode);
        errdefer hidden_norm.deinit();
        var norm = try streamF321d(allocator, device, &st, "norm.weight", d, mode);
        errdefer norm.deinit();
        var selector_hidden_proj = try streamLinear2d(
            allocator,
            device,
            &st,
            "candidate_selector.hidden_projection.weight",
            r,
            d,
            precision,
            mode,
        );
        errdefer selector_hidden_proj.deinit();
        var pred_cb = try CodebookTable.fromSafetensorsStreaming(
            allocator,
            &st,
            "candidate_selector.predecessor_codebook",
            cfg.vocab_size,
            r,
            precision,
        );
        errdefer pred_cb.deinit(allocator);
        var succ_cb = try CodebookTable.fromSafetensorsStreaming(
            allocator,
            &st,
            "candidate_selector.successor_codebook",
            cfg.vocab_size,
            r,
            precision,
        );
        errdefer succ_cb.deinit(allocator);

        const layers = try allocator.alloc(DFlash2LayerMetalWeights, cfg.num_hidden_layers);
        var built: usize = 0;
        errdefer {
            for (layers[0..built]) |*lw| lw.deinit();
            allocator.free(layers);
        }

        var name_buf: [128]u8 = undefined;
        for (0..cfg.num_hidden_layers) |li| {
            var input_ln = try streamF321d(allocator, device, &st, fmtName(&name_buf, "layers.{d}.input_layernorm.weight", .{li}), d, mode);
            errdefer input_ln.deinit();
            var post_ln = try streamF321d(allocator, device, &st, fmtName(&name_buf, "layers.{d}.post_attention_layernorm.weight", .{li}), d, mode);
            errdefer post_ln.deinit();
            var attn_cb = try streamConvBase3d(allocator, device, &st, fmtName(&name_buf, "layers.{d}.attention_conv.base_kernel", .{li}), d, mode);
            errdefer attn_cb.deinit();
            var attn_cp = try streamLinear2d(allocator, device, &st, fmtName(&name_buf, "layers.{d}.attention_conv.kernel_projection.weight", .{li}), cproj, d, precision, mode);
            errdefer attn_cp.deinit();
            var q_p = try streamLinear2d(allocator, device, &st, fmtName(&name_buf, "layers.{d}.self_attn.q_proj.weight", .{li}), q_dim, d, precision, mode);
            errdefer q_p.deinit();
            var k_p = try streamLinear2d(allocator, device, &st, fmtName(&name_buf, "layers.{d}.self_attn.k_proj.weight", .{li}), kv_dim, d, precision, mode);
            errdefer k_p.deinit();
            var v_p = try streamLinear2d(allocator, device, &st, fmtName(&name_buf, "layers.{d}.self_attn.v_proj.weight", .{li}), kv_dim, d, precision, mode);
            errdefer v_p.deinit();
            var o_p = try streamLinear2d(allocator, device, &st, fmtName(&name_buf, "layers.{d}.self_attn.o_proj.weight", .{li}), d, q_dim, precision, mode);
            errdefer o_p.deinit();
            var q_n = try streamF321d(allocator, device, &st, fmtName(&name_buf, "layers.{d}.self_attn.q_norm.weight", .{li}), hd, mode);
            errdefer q_n.deinit();
            var k_n = try streamF321d(allocator, device, &st, fmtName(&name_buf, "layers.{d}.self_attn.k_norm.weight", .{li}), hd, mode);
            errdefer k_n.deinit();
            var mlp_cb = try streamConvBase3d(allocator, device, &st, fmtName(&name_buf, "layers.{d}.mlp_conv.base_kernel", .{li}), d, mode);
            errdefer mlp_cb.deinit();
            var mlp_cp = try streamLinear2d(allocator, device, &st, fmtName(&name_buf, "layers.{d}.mlp_conv.kernel_projection.weight", .{li}), cproj, d, precision, mode);
            errdefer mlp_cp.deinit();
            var gate_p = try streamLinear2d(allocator, device, &st, fmtName(&name_buf, "layers.{d}.mlp.gate_proj.weight", .{li}), ff, d, precision, mode);
            errdefer gate_p.deinit();
            var up_p = try streamLinear2d(allocator, device, &st, fmtName(&name_buf, "layers.{d}.mlp.up_proj.weight", .{li}), ff, d, precision, mode);
            errdefer up_p.deinit();
            const down_p = try streamLinear2d(allocator, device, &st, fmtName(&name_buf, "layers.{d}.mlp.down_proj.weight", .{li}), d, ff, precision, mode);

            layers[li] = .{
                .input_layernorm = input_ln,
                .post_attention_layernorm = post_ln,
                .attn_conv_base = attn_cb,
                .attn_conv_proj = attn_cp,
                .q_proj = q_p,
                .k_proj = k_p,
                .v_proj = v_p,
                .o_proj = o_p,
                .q_norm = q_n,
                .k_norm = k_n,
                .mlp_conv_base = mlp_cb,
                .mlp_conv_proj = mlp_cp,
                .gate_proj = gate_p,
                .up_proj = up_p,
                .down_proj = down_p,
            };
            built += 1;
        }

        return .{
            .allocator = allocator,
            .config = cfg,
            .precision = precision,
            .fc = fc,
            .hidden_norm = hidden_norm,
            .norm = norm,
            .selector_hidden_proj = selector_hidden_proj,
            .predecessor_codebook = pred_cb,
            .successor_codebook = succ_cb,
            .layers = layers,
            .loaded_tensor_count = st.locs.len,
            .total_params = total_params,
        };
    }

    /// Streams embedded DFlash-2 drafter weights (`dflash2.*`) directly from an open `Q38pReader`
    /// into GPU `i8-nax16` or `f32` without external safetensors files.
    pub fn loadFromQ38pReader(
        allocator: std.mem.Allocator,
        device: *Device,
        reader: *const q38p_io.Q38pReader,
        precision_override: ?WeightPrecision,
        mode: StorageMode,
    ) (DFlash2Error || q38p_io.Q38pError || Io.File.ReadPositionalError)!DFlash2MetalWeights {
        const cfg = reader.header.toDFlash2Config() orelse return error.InvalidConfig;
        try cfg.validate();

        const fc_entry = reader.findTensor("dflash2.fc.weight") orelse return error.MissingTensor;
        if (fc_entry.dtype != .f16 and fc_entry.dtype != .f32) return error.TensorDTypeMismatch;
        const precision: WeightPrecision = precision_override orelse (if (fc_entry.dtype == .f32) .f32 else .i8);

        var drafter_tensors: usize = 0;
        var total_params: usize = 0;
        for (reader.entries) |*e| {
            if (std.mem.startsWith(u8, e.name(), "dflash2.")) {
                drafter_tensors += 1;
                const elems = try e.numElements();
                const elems_usize = std.math.cast(usize, elems) orelse return error.ByteSizeOverflow;
                total_params = std.math.add(usize, total_params, elems_usize) catch return error.ByteSizeOverflow;
            }
        }
        if (drafter_tensors != cfg.expectedTensorCount()) return error.TensorCountMismatch;

        const d = cfg.hidden_size;
        const ff = cfg.intermediate_size;
        const q_dim = cfg.qDim();
        const kv_dim = cfg.kvDim();
        const hd = cfg.head_dim;
        const r = cfg.selector_rank;
        const cproj = cfg.convProjOutDim();

        var quant_pool_storage = QuantWorkerPool.init(allocator);
        defer quant_pool_storage.deinit();
        const qpool: ?*QuantWorkerPool = if (precision == .i8) &quant_pool_storage else null;

        var fc = try streamQ38pLinear2d(allocator, device, reader, "dflash2.fc.weight", d, cfg.fcInDim(), precision, mode, qpool);
        errdefer fc.deinit();
        var hidden_norm = try streamQ38pF321d(allocator, device, reader, "dflash2.hidden_norm.weight", d, mode);
        errdefer hidden_norm.deinit();
        var norm = try streamQ38pF321d(allocator, device, reader, "dflash2.norm.weight", d, mode);
        errdefer norm.deinit();
        var selector_hidden_proj = try streamQ38pLinear2d(
            allocator,
            device,
            reader,
            "dflash2.candidate_selector.hidden_projection.weight",
            r,
            d,
            precision,
            mode,
            qpool,
        );
        errdefer selector_hidden_proj.deinit();
        var pred_cb = try CodebookTable.fromQ38pStreamingWithPool(
            allocator,
            reader,
            "dflash2.candidate_selector.predecessor_codebook",
            cfg.vocab_size,
            r,
            precision,
            qpool,
        );
        errdefer pred_cb.deinit(allocator);
        var succ_cb = try CodebookTable.fromQ38pStreamingWithPool(
            allocator,
            reader,
            "dflash2.candidate_selector.successor_codebook",
            cfg.vocab_size,
            r,
            precision,
            qpool,
        );
        errdefer succ_cb.deinit(allocator);

        const layers = try allocator.alloc(DFlash2LayerMetalWeights, cfg.num_hidden_layers);
        var built: usize = 0;
        errdefer {
            for (layers[0..built]) |*lw| lw.deinit();
            allocator.free(layers);
        }

        var name_buf: [128]u8 = undefined;
        for (0..cfg.num_hidden_layers) |li| {
            var input_ln = try streamQ38pF321d(allocator, device, reader, fmtName(&name_buf, "dflash2.layers.{d}.input_layernorm.weight", .{li}), d, mode);
            errdefer input_ln.deinit();
            var post_ln = try streamQ38pF321d(allocator, device, reader, fmtName(&name_buf, "dflash2.layers.{d}.post_attention_layernorm.weight", .{li}), d, mode);
            errdefer post_ln.deinit();
            var attn_cb = try streamQ38pConvBase3d(allocator, device, reader, fmtName(&name_buf, "dflash2.layers.{d}.attention_conv.base_kernel", .{li}), d, mode);
            errdefer attn_cb.deinit();
            var attn_cp = try streamQ38pLinear2d(allocator, device, reader, fmtName(&name_buf, "dflash2.layers.{d}.attention_conv.kernel_projection.weight", .{li}), cproj, d, precision, mode, qpool);
            errdefer attn_cp.deinit();
            var q_p = try streamQ38pLinear2d(allocator, device, reader, fmtName(&name_buf, "dflash2.layers.{d}.self_attn.q_proj.weight", .{li}), q_dim, d, precision, mode, qpool);
            errdefer q_p.deinit();
            var k_p = try streamQ38pLinear2d(allocator, device, reader, fmtName(&name_buf, "dflash2.layers.{d}.self_attn.k_proj.weight", .{li}), kv_dim, d, precision, mode, qpool);
            errdefer k_p.deinit();
            var v_p = try streamQ38pLinear2d(allocator, device, reader, fmtName(&name_buf, "dflash2.layers.{d}.self_attn.v_proj.weight", .{li}), kv_dim, d, precision, mode, qpool);
            errdefer v_p.deinit();
            var o_p = try streamQ38pLinear2d(allocator, device, reader, fmtName(&name_buf, "dflash2.layers.{d}.self_attn.o_proj.weight", .{li}), d, q_dim, precision, mode, qpool);
            errdefer o_p.deinit();
            var q_n = try streamQ38pF321d(allocator, device, reader, fmtName(&name_buf, "dflash2.layers.{d}.self_attn.q_norm.weight", .{li}), hd, mode);
            errdefer q_n.deinit();
            var k_n = try streamQ38pF321d(allocator, device, reader, fmtName(&name_buf, "dflash2.layers.{d}.self_attn.k_norm.weight", .{li}), hd, mode);
            errdefer k_n.deinit();
            var mlp_cb = try streamQ38pConvBase3d(allocator, device, reader, fmtName(&name_buf, "dflash2.layers.{d}.mlp_conv.base_kernel", .{li}), d, mode);
            errdefer mlp_cb.deinit();
            var mlp_cp = try streamQ38pLinear2d(allocator, device, reader, fmtName(&name_buf, "dflash2.layers.{d}.mlp_conv.kernel_projection.weight", .{li}), cproj, d, precision, mode, qpool);
            errdefer mlp_cp.deinit();
            var gate_p = try streamQ38pLinear2d(allocator, device, reader, fmtName(&name_buf, "dflash2.layers.{d}.mlp.gate_proj.weight", .{li}), ff, d, precision, mode, qpool);
            errdefer gate_p.deinit();
            var up_p = try streamQ38pLinear2d(allocator, device, reader, fmtName(&name_buf, "dflash2.layers.{d}.mlp.up_proj.weight", .{li}), ff, d, precision, mode, qpool);
            errdefer up_p.deinit();
            const down_p = try streamQ38pLinear2d(allocator, device, reader, fmtName(&name_buf, "dflash2.layers.{d}.mlp.down_proj.weight", .{li}), d, ff, precision, mode, qpool);

            layers[li] = .{
                .input_layernorm = input_ln,
                .post_attention_layernorm = post_ln,
                .attn_conv_base = attn_cb,
                .attn_conv_proj = attn_cp,
                .q_proj = q_p,
                .k_proj = k_p,
                .v_proj = v_p,
                .o_proj = o_p,
                .q_norm = q_n,
                .k_norm = k_n,
                .mlp_conv_base = mlp_cb,
                .mlp_conv_proj = mlp_cp,
                .gate_proj = gate_p,
                .up_proj = up_p,
                .down_proj = down_p,
            };
            built += 1;
        }

        return .{
            .allocator = allocator,
            .config = cfg,
            .precision = precision,
            .fc = fc,
            .hidden_norm = hidden_norm,
            .norm = norm,
            .selector_hidden_proj = selector_hidden_proj,
            .predecessor_codebook = pred_cb,
            .successor_codebook = succ_cb,
            .layers = layers,
            .loaded_tensor_count = drafter_tensors,
            .total_params = total_params,
        };
    }

    /// Loads pre-quantized per-row INT8 DFlash-2 drafter weights (`dflash2.*` + `dflash2.config.json`)
    /// directly from an open Qwen4 `.rfrt` file (`Q4RfrtFile`) with zero load-time quantization!
    pub fn loadFromQ4Rfrt(
        allocator: std.mem.Allocator,
        device: *Device,
        rfrt: anytype,
        mode: StorageMode,
    ) !DFlash2MetalWeights {
        if (!rfrt.header.hasDFlash2()) return error.InvalidConfig;

        const cfg_entry = try rfrt.require("dflash2.config.json");
        if (cfg_entry.dtype != .u8 or cfg_entry.rank != 1 or cfg_entry.byte_len == 0 or cfg_entry.byte_len > 4 * 1024 * 1024) {
            return error.InvalidConfig;
        }
        const cfg_bytes = try allocator.alloc(u8, @intCast(cfg_entry.byte_len));
        defer allocator.free(cfg_bytes);
        try rfrt.readEntryInto(cfg_entry, cfg_bytes);
        const cfg = try DFlash2Config.parseFromConfigJson(allocator, cfg_bytes);

        var drafter_tensors: usize = 0;
        var total_params: usize = 0;
        for (rfrt.entries) |*e| {
            if (std.mem.startsWith(u8, e.name(), "dflash2.")) {
                drafter_tensors += 1;
                if (e.dtype != .u8 and !std.mem.endsWith(u8, e.name(), ".scales")) {
                    var elems: usize = 1;
                    for (0..e.rank) |ri| elems *= e.dims[ri];
                    total_params += elems;
                }
            }
        }
        if (drafter_tensors != cfg.expectedQ4RfrtTensorCount()) return error.TensorCountMismatch;

        const d = cfg.hidden_size;
        const ff = cfg.intermediate_size;
        const q_dim = cfg.qDim();
        const kv_dim = cfg.kvDim();
        const hd = cfg.head_dim;
        const r = cfg.selector_rank;
        const cproj = cfg.convProjOutDim();

        var fc = try readQ4LinearI8(allocator, device, rfrt, "dflash2.fc.weight", d, cfg.fcInDim(), mode);
        errdefer fc.deinit();
        var hidden_norm = try readQ4F321d(allocator, device, rfrt, "dflash2.hidden_norm.weight", d, mode);
        errdefer hidden_norm.deinit();
        var norm = try readQ4F321d(allocator, device, rfrt, "dflash2.norm.weight", d, mode);
        errdefer norm.deinit();
        var selector_hidden_proj = try readQ4LinearI8(
            allocator,
            device,
            rfrt,
            "dflash2.candidate_selector.hidden_projection.weight",
            r,
            d,
            mode,
        );
        errdefer selector_hidden_proj.deinit();
        var pred_cb = try readQ4CodebookI8(allocator, rfrt, "dflash2.candidate_selector.predecessor_codebook", cfg.vocab_size, r);
        errdefer pred_cb.deinit(allocator);
        var succ_cb = try readQ4CodebookI8(allocator, rfrt, "dflash2.candidate_selector.successor_codebook", cfg.vocab_size, r);
        errdefer succ_cb.deinit(allocator);

        const layers = try allocator.alloc(DFlash2LayerMetalWeights, cfg.num_hidden_layers);
        var built: usize = 0;
        errdefer {
            for (layers[0..built]) |*lw| lw.deinit();
            allocator.free(layers);
        }

        var name_buf: [128]u8 = undefined;
        for (0..cfg.num_hidden_layers) |li| {
            var input_ln = try readQ4F321d(allocator, device, rfrt, fmtName(&name_buf, "dflash2.layers.{d}.input_layernorm.weight", .{li}), d, mode);
            errdefer input_ln.deinit();
            var post_ln = try readQ4F321d(allocator, device, rfrt, fmtName(&name_buf, "dflash2.layers.{d}.post_attention_layernorm.weight", .{li}), d, mode);
            errdefer post_ln.deinit();
            var attn_cb = try readQ4ConvBase3d(allocator, device, rfrt, fmtName(&name_buf, "dflash2.layers.{d}.attention_conv.base_kernel", .{li}), d, mode);
            errdefer attn_cb.deinit();
            var attn_cp = try readQ4LinearI8(allocator, device, rfrt, fmtName(&name_buf, "dflash2.layers.{d}.attention_conv.kernel_projection.weight", .{li}), cproj, d, mode);
            errdefer attn_cp.deinit();
            var q_p = try readQ4LinearI8(allocator, device, rfrt, fmtName(&name_buf, "dflash2.layers.{d}.self_attn.q_proj.weight", .{li}), q_dim, d, mode);
            errdefer q_p.deinit();
            var k_p = try readQ4LinearI8(allocator, device, rfrt, fmtName(&name_buf, "dflash2.layers.{d}.self_attn.k_proj.weight", .{li}), kv_dim, d, mode);
            errdefer k_p.deinit();
            var v_p = try readQ4LinearI8(allocator, device, rfrt, fmtName(&name_buf, "dflash2.layers.{d}.self_attn.v_proj.weight", .{li}), kv_dim, d, mode);
            errdefer v_p.deinit();
            var o_p = try readQ4LinearI8(allocator, device, rfrt, fmtName(&name_buf, "dflash2.layers.{d}.self_attn.o_proj.weight", .{li}), d, q_dim, mode);
            errdefer o_p.deinit();
            var q_n = try readQ4F321d(allocator, device, rfrt, fmtName(&name_buf, "dflash2.layers.{d}.self_attn.q_norm.weight", .{li}), hd, mode);
            errdefer q_n.deinit();
            var k_n = try readQ4F321d(allocator, device, rfrt, fmtName(&name_buf, "dflash2.layers.{d}.self_attn.k_norm.weight", .{li}), hd, mode);
            errdefer k_n.deinit();
            var mlp_cb = try readQ4ConvBase3d(allocator, device, rfrt, fmtName(&name_buf, "dflash2.layers.{d}.mlp_conv.base_kernel", .{li}), d, mode);
            errdefer mlp_cb.deinit();
            var mlp_cp = try readQ4LinearI8(allocator, device, rfrt, fmtName(&name_buf, "dflash2.layers.{d}.mlp_conv.kernel_projection.weight", .{li}), cproj, d, mode);
            errdefer mlp_cp.deinit();
            var gate_p = try readQ4LinearI8(allocator, device, rfrt, fmtName(&name_buf, "dflash2.layers.{d}.mlp.gate_proj.weight", .{li}), ff, d, mode);
            errdefer gate_p.deinit();
            var up_p = try readQ4LinearI8(allocator, device, rfrt, fmtName(&name_buf, "dflash2.layers.{d}.mlp.up_proj.weight", .{li}), ff, d, mode);
            errdefer up_p.deinit();
            const down_p = try readQ4LinearI8(allocator, device, rfrt, fmtName(&name_buf, "dflash2.layers.{d}.mlp.down_proj.weight", .{li}), d, ff, mode);

            layers[li] = .{
                .input_layernorm = input_ln,
                .post_attention_layernorm = post_ln,
                .attn_conv_base = attn_cb,
                .attn_conv_proj = attn_cp,
                .q_proj = q_p,
                .k_proj = k_p,
                .v_proj = v_p,
                .o_proj = o_p,
                .q_norm = q_n,
                .k_norm = k_n,
                .mlp_conv_base = mlp_cb,
                .mlp_conv_proj = mlp_cp,
                .gate_proj = gate_p,
                .up_proj = up_p,
                .down_proj = down_p,
            };
            built += 1;
        }

        return .{
            .allocator = allocator,
            .config = cfg,
            .precision = .i8,
            .fc = fc,
            .hidden_norm = hidden_norm,
            .norm = norm,
            .selector_hidden_proj = selector_hidden_proj,
            .predecessor_codebook = pred_cb,
            .successor_codebook = succ_cb,
            .layers = layers,
            .loaded_tensor_count = drafter_tensors,
            .total_params = total_params,
        };
    }
};

/// Quantizes `rows x cols` FP32 values into symmetric per-row INT8 (`[-127, 127]`) + FP32 row scales.
pub fn quantizeRowsToI8(src: []const f32, rows: usize, cols: usize, q_dst: []i8, scales_dst: []f32) void {
    std.debug.assert(src.len == rows * cols and q_dst.len == rows * cols and scales_dst.len == rows);
    for (0..rows) |ri| {
        const row_src = src[ri * cols ..][0..cols];
        const row_dst = q_dst[ri * cols ..][0..cols];
        var amax: f32 = 0.0;
        for (row_src) |v| {
            const av = @abs(v);
            if (av > amax) amax = av;
        }
        const scale: f32 = amax / 127.0;
        const inv: f32 = core.quant.safeInvScaleI8(amax);
        scales_dst[ri] = scale;
        for (row_src, 0..) |v, ci| {
            row_dst[ci] = core.quant.roundToNearestEvenI8(v * inv);
        }
    }
}

fn readQ4F321d(
    allocator: std.mem.Allocator,
    device: *Device,
    rfrt: anytype,
    name: []const u8,
    expected_len: usize,
    mode: StorageMode,
) !Buffer {
    const e = try rfrt.require(name);
    if (e.dtype != .f32) return error.TensorDTypeMismatch;
    if (e.rank != 1 or e.dims[0] != expected_len) return error.TensorShapeMismatch;
    const data = try allocator.alloc(f32, expected_len);
    defer allocator.free(data);
    try rfrt.readEntryInto(e, std.mem.sliceAsBytes(data));
    return try gdn_metal.uploadF32Buffer(device, data, mode);
}

fn readQ4ConvBase3d(
    allocator: std.mem.Allocator,
    device: *Device,
    rfrt: anytype,
    name: []const u8,
    d: usize,
    mode: StorageMode,
) !Buffer {
    const e = try rfrt.require(name);
    if (e.dtype != .f32) return error.TensorDTypeMismatch;
    if (e.rank != 3 or e.dims[0] != 2 or e.dims[1] != 2 or e.dims[2] != d) return error.TensorShapeMismatch;
    const data = try allocator.alloc(f32, 4 * d);
    defer allocator.free(data);
    try rfrt.readEntryInto(e, std.mem.sliceAsBytes(data));
    return try gdn_metal.uploadF32Buffer(device, data, mode);
}

fn readQ4LinearI8(
    allocator: std.mem.Allocator,
    device: *Device,
    rfrt: anytype,
    name: []const u8,
    rows: usize,
    cols: usize,
    mode: StorageMode,
) !MetalLinearWeight {
    const we = try rfrt.require(name);
    if (we.dtype != .i8) return error.TensorDTypeMismatch;
    if (we.rank != 2 or we.dims[0] != rows or we.dims[1] != cols) return error.TensorShapeMismatch;
    var sb: [128]u8 = undefined;
    const sname = std.fmt.bufPrint(&sb, "{s}.scales", .{name}) catch return error.InvalidConfig;
    const se = try rfrt.require(sname);
    if (se.dtype != .f32) return error.TensorDTypeMismatch;
    if (se.rank != 1 or se.dims[0] != rows) return error.TensorShapeMismatch;

    const q_data = try allocator.alloc(i8, rows * cols);
    defer allocator.free(q_data);
    const scales = try allocator.alloc(f32, rows);
    defer allocator.free(scales);
    try rfrt.readEntryInto(we, std.mem.sliceAsBytes(q_data));
    try rfrt.readEntryInto(se, std.mem.sliceAsBytes(scales));
    return try MetalLinearWeight.uploadRawI8(device, q_data, scales, rows, cols, mode);
}

fn readQ4CodebookI8(
    allocator: std.mem.Allocator,
    rfrt: anytype,
    name: []const u8,
    rows: usize,
    cols: usize,
) !CodebookTable {
    const we = try rfrt.require(name);
    if (we.dtype != .i8) return error.TensorDTypeMismatch;
    if (we.rank != 2 or we.dims[0] != rows or we.dims[1] != cols) return error.TensorShapeMismatch;
    var sb: [128]u8 = undefined;
    const sname = std.fmt.bufPrint(&sb, "{s}.scales", .{name}) catch return error.InvalidConfig;
    const se = try rfrt.require(sname);
    if (se.dtype != .f32) return error.TensorDTypeMismatch;
    if (se.rank != 1 or se.dims[0] != rows) return error.TensorShapeMismatch;

    const q_data = try allocator.alloc(i8, rows * cols);
    errdefer allocator.free(q_data);
    const scales = try allocator.alloc(f32, rows);
    errdefer allocator.free(scales);
    try rfrt.readEntryInto(we, std.mem.sliceAsBytes(q_data));
    try rfrt.readEntryInto(se, std.mem.sliceAsBytes(scales));
    return .{ .i8 = .{ .data = q_data, .scales = scales, .rows = rows, .cols = cols } };
}

fn fmtName(buf: []u8, comptime fmt: []const u8, args: anytype) []const u8 {
    return std.fmt.bufPrint(buf, fmt, args) catch unreachable;
}

fn streamF321d(
    allocator: std.mem.Allocator,
    device: *Device,
    st: *const StreamingSafetensors,
    name: []const u8,
    expected_len: usize,
    mode: StorageMode,
) DFlash2Error!Buffer {
    const loc = st.findTensor(name) orelse return error.TensorNotFound;
    if (loc.shape.len != 1 or loc.shape[0] != expected_len) return error.TensorShapeMismatch;
    const data = try allocator.alloc(f32, expected_len);
    defer allocator.free(data);
    try st.readTensorAsF32(name, data);
    return try gdn_metal.uploadF32Buffer(device, data, mode);
}

fn streamConvBase3d(
    allocator: std.mem.Allocator,
    device: *Device,
    st: *const StreamingSafetensors,
    name: []const u8,
    d: usize,
    mode: StorageMode,
) DFlash2Error!Buffer {
    const loc = st.findTensor(name) orelse return error.TensorNotFound;
    if (loc.shape.len != 3 or loc.shape[0] != 2 or loc.shape[1] != 2 or loc.shape[2] != d) {
        return error.TensorShapeMismatch;
    }
    const data = try allocator.alloc(f32, 4 * d);
    defer allocator.free(data);
    try st.readTensorAsF32(name, data);
    return try gdn_metal.uploadF32Buffer(device, data, mode);
}

/// Streams a 2D weight `[rows, cols]` row-chunked from safetensors -> per-row `i8` (or `f32`)
/// directly to Metal GPU, keeping peak host RAM small even for `fc.weight [5120, 25600]`!
fn streamLinear2d(
    allocator: std.mem.Allocator,
    device: *Device,
    st: *const StreamingSafetensors,
    name: []const u8,
    rows: usize,
    cols: usize,
    precision: WeightPrecision,
    mode: StorageMode,
) DFlash2Error!MetalLinearWeight {
    const loc = st.findTensor(name) orelse return error.TensorNotFound;
    if (loc.shape.len != 2 or loc.shape[0] != rows or loc.shape[1] != cols) {
        return error.TensorShapeMismatch;
    }

    if (precision == .f32) {
        const data = try allocator.alloc(f32, rows * cols);
        defer allocator.free(data);
        try st.readTensorAsF32(name, data);
        return try MetalLinearWeight.upload(allocator, device, data, rows, cols, .f32, mode);
    }

    // Stream in chunks of <= 16M floats (~64 MiB temporary host scratch) directly into i8 + scales.
    const q_data = try allocator.alloc(i8, rows * cols);
    defer allocator.free(q_data);
    const scales = try allocator.alloc(f32, rows);
    defer allocator.free(scales);

    const max_chunk_elems: usize = 16 * 1024 * 1024;
    const chunk_rows: usize = @max(@as(usize, 1), @min(rows, max_chunk_elems / @max(cols, @as(usize, 1))));
    const tmp = try allocator.alloc(f32, chunk_rows * cols);
    defer allocator.free(tmp);

    var r0: usize = 0;
    while (r0 < rows) {
        const take: usize = @min(chunk_rows, rows - r0);
        try st.readTensorSliceAsF32(name, r0 * cols, tmp[0 .. take * cols]);
        for (0..take) |ri| {
            const row_src = tmp[ri * cols ..][0..cols];
            const row_dst = q_data[(r0 + ri) * cols ..][0..cols];
            var amax: f32 = 0.0;
            for (row_src) |v| {
                const av = @abs(v);
                if (av > amax) amax = av;
            }
            const scale: f32 = amax / 127.0;
            const inv: f32 = core.quant.safeInvScaleI8(amax);
            scales[r0 + ri] = scale;
            for (row_src, 0..) |v, ci| {
                row_dst[ci] = core.quant.roundToNearestEvenI8(v * inv);
            }
        }
        r0 += take;
    }

    return try MetalLinearWeight.uploadRawI8(device, q_data, scales, rows, cols, mode);
}

fn streamQ38pF321d(
    allocator: std.mem.Allocator,
    device: *Device,
    reader: *const q38p_io.Q38pReader,
    name: []const u8,
    expected_len: usize,
    mode: StorageMode,
) (DFlash2Error || q38p_io.Q38pError || Io.File.ReadPositionalError)!Buffer {
    const entry = reader.findTensor(name) orelse return error.MissingTensor;
    if (entry.dtype != .f32) return error.TensorDTypeMismatch;
    if (entry.ndim != 1 or entry.shape[0] != expected_len) return error.TensorShapeMismatch;
    const data = try allocator.alloc(f32, expected_len);
    defer allocator.free(data);
    try reader.readTensorAsF32(name, data);
    return try gdn_metal.uploadF32Buffer(device, data, mode);
}

fn streamQ38pConvBase3d(
    allocator: std.mem.Allocator,
    device: *Device,
    reader: *const q38p_io.Q38pReader,
    name: []const u8,
    d: usize,
    mode: StorageMode,
) (DFlash2Error || q38p_io.Q38pError || Io.File.ReadPositionalError)!Buffer {
    const entry = reader.findTensor(name) orelse return error.MissingTensor;
    if (entry.dtype != .f32 and entry.dtype != .f16) return error.TensorDTypeMismatch;
    if (entry.ndim != 3 or entry.shape[0] != 2 or entry.shape[1] != 2 or entry.shape[2] != d) {
        return error.TensorShapeMismatch;
    }
    const data = try allocator.alloc(f32, 4 * d);
    defer allocator.free(data);
    try reader.readTensorAsF32(name, data);
    return try gdn_metal.uploadF32Buffer(device, data, mode);
}

/// Exact IEEE-754 round-to-nearest-even SIMD vectorization matching `core.quant.roundToNearestEvenI8`.
fn quantizeF32RowToI8Simd(src: []const f32, inv: f32, dst: []i8) void {
    const V8f32 = @Vector(8, f32);
    const V8i32 = @Vector(8, i32);
    const vinv: V8f32 = @splat(inv);
    const zero_f: V8f32 = @splat(0.0);
    const half_f: V8f32 = @splat(0.5);
    const one_f: V8f32 = @splat(1.0);
    const min_f: V8f32 = @splat(-127.0);
    const max_f: V8f32 = @splat(127.0);
    const fmax_f: V8f32 = @splat(std.math.floatMax(f32));
    const one_i: V8i32 = @splat(1);
    const zero_i: V8i32 = @splat(0);

    var c: usize = 0;
    while (c + 8 <= src.len) : (c += 8) {
        const vx: V8f32 = @as(V8f32, src[c..][0..8].*) * vinv;
        const is_fin = (vx == vx) & (@abs(vx) <= fmax_f);
        const clamped = @select(f32, is_fin, @min(@max(vx, min_f), max_f), zero_f);
        const floor_v = @floor(clamped);
        const frac = clamped - floor_v;
        const fi: V8i32 = @intFromFloat(floor_v);
        const is_odd = (fi & one_i) != zero_i;
        const round_up = (frac > half_f) | ((frac == half_f) & is_odd);
        const rounded = @min(@max(@select(f32, round_up, floor_v + one_f, floor_v), min_f), max_f);
        const qi: V8i32 = @intFromFloat(rounded);
        dst[c..][0..8].* = @as(@Vector(8, i8), @intCast(qi));
    }
    while (c < src.len) : (c += 1) {
        dst[c] = core.quant.roundToNearestEvenI8(src[c] * inv);
    }
}

/// Reusable worker pool spawned once per `loadFromQ38pReader`, avoiding ~47x repeated OS thread spawns.
const QuantWorkerPool = struct {
    const MAX_WORKERS: usize = 11;
    const QuantErr = DFlash2Error || q38p_io.Q38pError || Io.File.ReadPositionalError;

    allocator: std.mem.Allocator,
    mu: std.c.pthread_mutex_t = .{},
    job_cond: std.c.pthread_cond_t = .{},
    done_cond: std.c.pthread_cond_t = .{},
    threads: [MAX_WORKERS]?std.Thread = @splat(null),
    spawned: usize = 0,
    epoch: u64 = 0,
    shutdown: bool = false,
    active_workers: usize = 0,

    // Active job descriptor (immutable while workers execute)
    job_reader: ?*const q38p_io.Q38pReader = null,
    job_entry: ?*const q38p_io.Q38pTensorEntry = null,
    job_rows: usize = 0,
    job_cols: usize = 0,
    job_q_data: []i8 = &.{},
    job_scales: []f32 = &.{},
    job_n_slices: usize = 1,
    err_claimed: std.atomic.Value(bool) = .init(false),
    first_err: ?QuantErr = null,

    fn init(allocator: std.mem.Allocator) QuantWorkerPool {
        return .{ .allocator = allocator };
    }

    fn ensureSpawned(self: *QuantWorkerPool, want_helpers: usize) void {
        const target = @min(want_helpers, MAX_WORKERS);
        while (self.spawned < target) {
            const wid = self.spawned + 1;
            self.threads[self.spawned] = std.Thread.spawn(.{}, workerMain, .{ self, wid }) catch break;
            self.spawned += 1;
        }
    }

    fn workerMain(self: *QuantWorkerPool, wid: usize) void {
        var seen_epoch: u64 = 0;
        while (true) {
            _ = pthread_mutex_lock(&self.mu);
            while (self.epoch == seen_epoch and !self.shutdown) {
                _ = pthread_cond_wait(&self.job_cond, &self.mu);
            }
            if (self.shutdown) {
                _ = pthread_mutex_unlock(&self.mu);
                return;
            }
            seen_epoch = self.epoch;
            const n_slices = self.job_n_slices;
            _ = pthread_mutex_unlock(&self.mu);

            if (wid < n_slices) {
                const r_start = (wid * self.job_rows) / n_slices;
                const r_end = ((wid + 1) * self.job_rows) / n_slices;
                quantizeQ38pRowSlice(
                    self.allocator,
                    self.job_reader.?,
                    self.job_entry.?,
                    r_start,
                    r_end,
                    self.job_cols,
                    self.job_q_data,
                    self.job_scales,
                ) catch |err| {
                    if (!self.err_claimed.swap(true, .acq_rel)) {
                        self.first_err = err;
                    }
                };
            }

            _ = pthread_mutex_lock(&self.mu);
            self.active_workers -= 1;
            if (self.active_workers == 0) {
                _ = pthread_cond_signal(&self.done_cond);
            }
            _ = pthread_mutex_unlock(&self.mu);
        }
    }

    fn run(
        self: *QuantWorkerPool,
        reader: *const q38p_io.Q38pReader,
        entry: *const q38p_io.Q38pTensorEntry,
        rows: usize,
        cols: usize,
        q_data: []i8,
        scales: []f32,
        n_threads: usize,
    ) QuantErr!void {
        if (n_threads <= 1) {
            return quantizeQ38pRowSlice(self.allocator, reader, entry, 0, rows, cols, q_data, scales);
        }
        self.ensureSpawned(n_threads - 1);
        const eff_slices = @min(n_threads, self.spawned + 1);
        if (eff_slices <= 1) {
            return quantizeQ38pRowSlice(self.allocator, reader, entry, 0, rows, cols, q_data, scales);
        }

        _ = pthread_mutex_lock(&self.mu);
        self.job_reader = reader;
        self.job_entry = entry;
        self.job_rows = rows;
        self.job_cols = cols;
        self.job_q_data = q_data;
        self.job_scales = scales;
        self.job_n_slices = eff_slices;
        self.err_claimed.store(false, .monotonic);
        self.first_err = null;
        self.active_workers = self.spawned;
        self.epoch += 1;
        _ = pthread_cond_broadcast(&self.job_cond);
        _ = pthread_mutex_unlock(&self.mu);

        // Main thread handles slice 0 concurrently
        const r_end0 = rows / eff_slices;
        quantizeQ38pRowSlice(self.allocator, reader, entry, 0, r_end0, cols, q_data, scales) catch |err| {
            if (!self.err_claimed.swap(true, .acq_rel)) {
                self.first_err = err;
            }
        };

        _ = pthread_mutex_lock(&self.mu);
        while (self.active_workers > 0) {
            _ = pthread_cond_wait(&self.done_cond, &self.mu);
        }
        _ = pthread_mutex_unlock(&self.mu);

        if (self.first_err) |err| return err;
    }

    fn deinit(self: *QuantWorkerPool) void {
        if (self.spawned == 0) return;
        _ = pthread_mutex_lock(&self.mu);
        self.shutdown = true;
        _ = pthread_cond_broadcast(&self.job_cond);
        _ = pthread_mutex_unlock(&self.mu);
        for (0..self.spawned) |i| {
            if (self.threads[i]) |t| t.join();
            self.threads[i] = null;
        }
        self.spawned = 0;
    }
};

fn quantizeQ38pRowSlice(
    allocator: std.mem.Allocator,
    reader: *const q38p_io.Q38pReader,
    entry: *const q38p_io.Q38pTensorEntry,
    r_start: usize,
    r_end: usize,
    cols: usize,
    q_data: []i8,
    scales: []f32,
) (DFlash2Error || q38p_io.Q38pError || Io.File.ReadPositionalError)!void {
    if (r_start >= r_end or cols == 0) return;
    const elem_bytes: usize = switch (entry.dtype) {
        .f16 => @sizeOf(u16),
        .f32 => @sizeOf(f32),
        else => return error.TensorDTypeMismatch,
    };
    const row_bytes = cols * elem_bytes;
    const chunk_target_bytes: usize = 4 * 1024 * 1024;
    const chunk_rows: usize = @max(@as(usize, 1), @min(r_end - r_start, chunk_target_bytes / @max(row_bytes, @as(usize, 1))));
    const raw_buf = try allocator.alloc(u8, chunk_rows * row_bytes);
    defer allocator.free(raw_buf);

    const f32_row: []f32 = try allocator.alloc(f32, cols);
    defer allocator.free(f32_row);

    var r = r_start;
    while (r < r_end) {
        const take: usize = @min(chunk_rows, r_end - r);
        const raw_len = take * row_bytes;
        const byte_off = std.math.mul(u64, @as(u64, @intCast(r)), @as(u64, @intCast(row_bytes))) catch return error.ByteSizeOverflow;
        try reader.readTensorRawSlice(entry, byte_off, raw_buf[0..raw_len]);

        switch (entry.dtype) {
            .f16 => {
                const V8f16 = @Vector(8, f16);
                const V8f32 = @Vector(8, f32);
                for (0..take) |ri| {
                    const src_bytes = raw_buf[ri * row_bytes ..][0..row_bytes];
                    var vmax: V8f32 = @splat(0.0);
                    var c: usize = 0;
                    while (c + 8 <= cols) : (c += 8) {
                        var h8: [8]f16 = undefined;
                        @memcpy(std.mem.sliceAsBytes(&h8), src_bytes[c * 2 ..][0..16]);
                        const vh: V8f16 = h8;
                        const vf: V8f32 = vh;
                        f32_row[c..][0..8].* = vf;
                        vmax = @max(vmax, @abs(vf));
                    }
                    var amax: f32 = @reduce(.Max, vmax);
                    while (c < cols) : (c += 1) {
                        const bits = std.mem.readInt(u16, src_bytes[c * 2 ..][0..2], .little);
                        const h: f16 = @bitCast(bits);
                        const v: f32 = @floatCast(h);
                        f32_row[c] = v;
                        const av = @abs(v);
                        if (av > amax) amax = av;
                    }
                    const scale: f32 = amax / 127.0;
                    const inv: f32 = core.quant.safeInvScaleI8(amax);
                    scales[r + ri] = scale;
                    const row_dst = q_data[(r + ri) * cols ..][0..cols];
                    quantizeF32RowToI8Simd(f32_row, inv, row_dst);
                }
            },
            .f32 => {
                const V8f32 = @Vector(8, f32);
                for (0..take) |ri| {
                    const src_bytes = raw_buf[ri * row_bytes ..][0..row_bytes];
                    var vmax: V8f32 = @splat(0.0);
                    var c: usize = 0;
                    while (c + 8 <= cols) : (c += 8) {
                        var f8: [8]f32 = undefined;
                        @memcpy(std.mem.sliceAsBytes(&f8), src_bytes[c * 4 ..][0..32]);
                        const vf: V8f32 = f8;
                        f32_row[c..][0..8].* = vf;
                        vmax = @max(vmax, @abs(vf));
                    }
                    var amax: f32 = @reduce(.Max, vmax);
                    while (c < cols) : (c += 1) {
                        const bits = std.mem.readInt(u32, src_bytes[c * 4 ..][0..4], .little);
                        const v: f32 = @bitCast(bits);
                        f32_row[c] = v;
                        const av = @abs(v);
                        if (av > amax) amax = av;
                    }
                    const scale: f32 = amax / 127.0;
                    const inv: f32 = core.quant.safeInvScaleI8(amax);
                    scales[r + ri] = scale;
                    const row_dst = q_data[(r + ri) * cols ..][0..cols];
                    quantizeF32RowToI8Simd(f32_row, inv, row_dst);
                }
            },
            else => return error.TensorDTypeMismatch,
        }
        r += take;
    }
}

fn quantizeQ38pRowsToI8Parallel(
    allocator: std.mem.Allocator,
    reader: *const q38p_io.Q38pReader,
    entry: *const q38p_io.Q38pTensorEntry,
    rows: usize,
    cols: usize,
    q_data: []i8,
    scales: []f32,
    pool: ?*QuantWorkerPool,
) (DFlash2Error || q38p_io.Q38pError || Io.File.ReadPositionalError)!void {
    if (rows == 0 or cols == 0) return;
    const max_workers: usize = 12;
    const cpu_count = std.Thread.getCpuCount() catch 4;
    const n_threads: usize = if (rows >= 32 and rows * cols >= 131_072)
        @min(max_workers, @min(@max(@as(usize, 1), cpu_count), rows / 16))
    else
        1;
    if (n_threads <= 1) {
        return quantizeQ38pRowSlice(allocator, reader, entry, 0, rows, cols, q_data, scales);
    }
    if (pool) |p| {
        return p.run(reader, entry, rows, cols, q_data, scales, n_threads);
    }
    var local_pool = QuantWorkerPool.init(allocator);
    defer local_pool.deinit();
    return local_pool.run(reader, entry, rows, cols, q_data, scales, n_threads);
}

fn streamQ38pLinear2d(
    allocator: std.mem.Allocator,
    device: *Device,
    reader: *const q38p_io.Q38pReader,
    name: []const u8,
    rows: usize,
    cols: usize,
    precision: WeightPrecision,
    mode: StorageMode,
    pool: ?*QuantWorkerPool,
) (DFlash2Error || q38p_io.Q38pError || Io.File.ReadPositionalError)!MetalLinearWeight {
    const entry = reader.findTensor(name) orelse return error.MissingTensor;
    if (entry.dtype != .f16 and entry.dtype != .f32) return error.TensorDTypeMismatch;
    if (entry.ndim != 2 or entry.shape[0] != rows or entry.shape[1] != cols) {
        return error.TensorShapeMismatch;
    }

    if (precision == .f32) {
        const data = try allocator.alloc(f32, rows * cols);
        defer allocator.free(data);
        try reader.readTensorAsF32(name, data);
        return try MetalLinearWeight.upload(allocator, device, data, rows, cols, .f32, mode);
    }

    if (mode == .shared) {
        var w_buf = try device.allocShared(rows * cols);
        errdefer w_buf.deinit();
        var s_buf = try device.allocShared(rows * @sizeOf(f32));
        errdefer s_buf.deinit();
        const q_data = try w_buf.asSliceMut(i8);
        const scales = try s_buf.asSliceMut(f32);
        try quantizeQ38pRowsToI8Parallel(allocator, reader, entry, rows, cols, q_data[0 .. rows * cols], scales[0..rows], pool);
        return .{ .i8 = .{
            .weights = w_buf,
            .scales = s_buf,
            .rows = rows,
            .cols = cols,
            .scheme = .per_row,
            .group_size = cols,
            .num_groups_per_row = 1,
        } };
    }

    const q_data = try allocator.alloc(i8, rows * cols);
    defer allocator.free(q_data);
    const scales = try allocator.alloc(f32, rows);
    defer allocator.free(scales);

    try quantizeQ38pRowsToI8Parallel(allocator, reader, entry, rows, cols, q_data, scales, pool);
    return try MetalLinearWeight.uploadRawI8(device, q_data, scales, rows, cols, mode);
}

// ============================================================================
// 5. Shared Pairwise Candidate Selector Walk (Exact FP64)
// ============================================================================

pub const DFlash2DraftResult = struct {
    tokens: [MAX_DFLASH2_BLOCK]u32 = @splat(0),
    len: usize = 0,
    scores: [MAX_DFLASH2_BLOCK]f32 = @splat(0.0),
    slot_probs: [MAX_DFLASH2_BLOCK]f32 = @splat(0.0),
    top_k: usize = 0,
    topk_ids: [MAX_DFLASH2_BLOCK][MAX_DFLASH2_TOP_K]u32 = @splat(@splat(0)),
    topk_probs: [MAX_DFLASH2_BLOCK][MAX_DFLASH2_TOP_K]f64 = @splat(@splat(0.0)),
    gpu_ns: u64 = 0,
    selector_ns: u64 = 0,

    pub fn slice(self: *const DFlash2DraftResult) []const u32 {
        return self.tokens[0..self.len];
    }

    pub fn slotProbs(self: *const DFlash2DraftResult) []const f32 {
        return self.slot_probs[0..self.len];
    }
};

/// Executes DFlash-2's sequential low-rank pairwise candidate path walk:
/// `S_j(a, b) = U_j(b) + <A(a) ⊙ H(h_j), B(b)>` over the `top_k` candidates at each draft slot `j`,
/// tracing 1 coherent linear chain of `draft_len = B - 1` tokens starting from `anchor_tok`.
pub fn runPairwisePathSelector(
    allocator: std.mem.Allocator,
    anchor_tok: u32,
    draft_len: usize,
    top_k: usize,
    rank: usize,
    topk_ids: []const u32, // [draft_len, top_k]
    topk_vals: []const f32, // [draft_len, top_k]
    sel_h: []const f32, // [draft_len, rank]
    pred_cb: *const CodebookTable,
    succ_cb: *const CodebookTable,
    sampling: ?SamplingConfig,
    rng: ?*SplitMix64,
) DFlash2Error!DFlash2DraftResult {
    if (draft_len == 0 or draft_len > MAX_DFLASH2_BLOCK) return error.InvalidBlockSize;
    if (top_k == 0 or top_k > MAX_DFLASH2_TOP_K) return error.InvalidConfig;
    if (topk_ids.len != draft_len * top_k or topk_vals.len != draft_len * top_k or sel_h.len != draft_len * rank) {
        return error.InvalidShape;
    }
    if (pred_cb.colCount() != rank or succ_cb.colCount() != rank) return error.InvalidShape;
    if (anchor_tok >= pred_cb.rowCount()) return error.InvalidTokenId;
    if (sampling) |sc| try sc.validate();

    var a_stack: [256]f64 = undefined;
    const a_heap: ?[]f64 = if (rank > a_stack.len) try allocator.alloc(f64, rank) else null;
    defer if (a_heap) |h| allocator.free(h);
    const a_vec: []f64 = if (a_heap) |h| h else a_stack[0..rank];

    var out = DFlash2DraftResult{ .len = draft_len };
    var prev_tok: u32 = anchor_tok;

    const stochastic = if (sampling) |sc| (sc.mode == .stochastic and rng != null) else false;
    const inv_temp: f64 = if (sampling) |sc| (if (sc.mode == .stochastic) 1.0 / @as(f64, sc.temperature) else 1.0) else 1.0;

    var step_scores: [MAX_DFLASH2_TOP_K]f64 = undefined;

    for (0..draft_len) |j| {
        pred_cb.readRowF64(prev_tok, a_vec);
        const h_row = sel_h[j * rank ..][0..rank];
        for (0..rank) |d| {
            a_vec[d] *= @as(f64, h_row[d]);
        }

        const ids_row = topk_ids[j * top_k ..][0..top_k];
        const vals_row = topk_vals[j * top_k ..][0..top_k];

        var best_idx: usize = 0;
        var best_score: f64 = -std.math.inf(f64);
        var best_tok: u32 = ids_row[0];

        for (0..top_k) |k| {
            const cand_tok = ids_row[k];
            if (cand_tok >= succ_cb.rowCount() or cand_tok >= pred_cb.rowCount()) return error.InvalidTokenId;
            if (!std.math.isFinite(vals_row[k])) return error.NonFiniteLogits;
            const pair_dot = succ_cb.dotRowF64(cand_tok, a_vec);
            const score = @as(f64, vals_row[k]) + pair_dot;
            step_scores[k] = score;
            if (score > best_score or (score == best_score and cand_tok < best_tok)) {
                best_score = score;
                best_idx = k;
                best_tok = cand_tok;
            }
        }

        if (!stochastic) {
            var denom: f64 = 0.0;
            for (0..top_k) |k| {
                denom += @exp(step_scores[k] - best_score);
            }
            const best_prob: f64 = if (denom > 0.0 and std.math.isFinite(denom)) 1.0 / denom else 0.0;
            out.tokens[j] = best_tok;
            out.scores[j] = @floatCast(best_score);
            out.slot_probs[j] = @floatCast(std.math.clamp(best_prob, 0.0, 1.0));
            prev_tok = best_tok;
        } else {
            const sc = sampling.?;
            const SelCand = struct {
                id: u32,
                score: f64,
                p: f64,
            };
            var cands: [MAX_DFLASH2_TOP_K]SelCand = undefined;
            for (0..top_k) |k| {
                cands[k] = .{
                    .id = ids_row[k],
                    .score = step_scores[k],
                    .p = 0.0,
                };
            }
            // Tiny insertion sort (`top_k <= MAX_DFLASH2_TOP_K`): descending by `(score, lowest id)`.
            for (1..top_k) |k| {
                const cur = cands[k];
                var pos: usize = k;
                while (pos > 0 and (cur.score > cands[pos - 1].score or
                    (cur.score == cands[pos - 1].score and cur.id < cands[pos - 1].id))) : (pos -= 1)
                {
                    cands[pos] = cands[pos - 1];
                }
                cands[pos] = cur;
            }

            // Align candidate support with `top_k`, `min_p`, and `top_p` (always keeping >= top-1).
            var keep_n: usize = if (sc.top_k) |tk| @min(tk, top_k) else top_k;
            if (keep_n == 0) keep_n = 1;

            const max_score = cands[0].score;
            for (0..keep_n) |k| {
                cands[k].p = @exp((cands[k].score - max_score) * inv_temp);
            }

            if (sc.min_p > 0.0 and keep_n > 1) {
                const thresh = @as(f64, @floatCast(sc.min_p)) * cands[0].p;
                var m_keep: usize = 1;
                while (m_keep < keep_n and cands[m_keep].p >= thresh) : (m_keep += 1) {}
                keep_n = m_keep;
            }

            if (sc.top_p < 1.0 and keep_n > 1) {
                var pre_mass: f64 = 0.0;
                for (0..keep_n) |k| pre_mass += cands[k].p;
                const tp = @as(f64, @floatCast(sc.top_p)) * pre_mass;
                var cum_p: f64 = 0.0;
                var p_keep: usize = 0;
                while (p_keep < keep_n) : (p_keep += 1) {
                    cum_p += cands[p_keep].p;
                    if (cum_p >= tp) {
                        p_keep += 1;
                        break;
                    }
                }
                keep_n = @max(@as(usize, 1), @min(p_keep, keep_n));
            }

            var renorm: f64 = 0.0;
            for (0..keep_n) |k| renorm += cands[k].p;
            out.top_k = top_k;
            const inv_renorm: f64 = if (renorm > 0.0) 1.0 / renorm else 0.0;
            for (0..keep_n) |k| {
                out.topk_ids[j][k] = cands[k].id;
                out.topk_probs[j][k] = if (renorm > 0.0)
                    cands[k].p * inv_renorm
                else
                    (if (k == 0) 1.0 else 0.0);
            }
            for (keep_n..top_k) |k| {
                out.topk_ids[j][k] = cands[k].id;
                out.topk_probs[j][k] = 0.0;
            }

            const u = rng.?.nextUnitF64();
            var cum: f64 = 0.0;
            var picked: usize = keep_n - 1;
            for (0..keep_n) |k| {
                cum += out.topk_probs[j][k];
                if (u < cum) {
                    picked = k;
                    break;
                }
            }
            // In stochastic rejection sampling (`min(1, p_t(x) / p_d(x))`), expected acceptance tracks
            // distribution overlap (1 - TV) rather than raw `p_d(picked)`, which drops with temperature
            // even when drafter and target agree closely. Estimate slot acceptance smoothly from the
            // maximum of `p_d(picked)` and unscaled top-1 sharpness with zero artificial floor so
            // low-confidence novel steps can cleanly trigger `K* == 0` early-exit.
            var unscaled_denom: f64 = 0.0;
            for (0..top_k) |k| {
                unscaled_denom += @exp(cands[k].score - max_score);
            }
            const unscaled_top1: f64 = if (unscaled_denom > 0.0 and std.math.isFinite(unscaled_denom))
                1.0 / unscaled_denom
            else
                0.0;
            const stoch_conf: f64 = @max(out.topk_probs[j][picked], unscaled_top1);
            out.tokens[j] = cands[picked].id;
            out.scores[j] = @floatCast(cands[picked].score);
            out.slot_probs[j] = @floatCast(std.math.clamp(stoch_conf, 0.0, 1.0));
            prev_tok = cands[picked].id;
        }
    }

    return out;
}

// ============================================================================
// 6. CPU FP64 Reference Oracle (`DFlash2CpuSession`)
// ============================================================================

const CpuKvRing = struct {
    k_ring: []f32, // [ring_cap, kv_dim]
    v_ring: []f32, // [ring_cap, kv_dim]
    k_backup: []f32, // [max_undo, kv_dim]
    v_backup: []f32, // [max_undo, kv_dim]

    fn init(allocator: std.mem.Allocator, ring_cap: usize, kv_dim: usize, max_undo: usize) std.mem.Allocator.Error!CpuKvRing {
        const k_ring = try allocator.alloc(f32, ring_cap * kv_dim);
        errdefer allocator.free(k_ring);
        @memset(k_ring, 0.0);
        const v_ring = try allocator.alloc(f32, ring_cap * kv_dim);
        errdefer allocator.free(v_ring);
        @memset(v_ring, 0.0);
        const k_backup = try allocator.alloc(f32, max_undo * kv_dim);
        errdefer allocator.free(k_backup);
        @memset(k_backup, 0.0);
        const v_backup = try allocator.alloc(f32, max_undo * kv_dim);
        @memset(v_backup, 0.0);
        return .{
            .k_ring = k_ring,
            .v_ring = v_ring,
            .k_backup = k_backup,
            .v_backup = v_backup,
        };
    }

    fn deinit(self: *CpuKvRing, allocator: std.mem.Allocator) void {
        allocator.free(self.v_backup);
        allocator.free(self.k_backup);
        allocator.free(self.v_ring);
        allocator.free(self.k_ring);
    }

    fn reset(self: *CpuKvRing) void {
        @memset(self.k_ring, 0.0);
        @memset(self.v_ring, 0.0);
    }
};

pub const DFlash2CpuSession = struct {
    allocator: std.mem.Allocator,
    weights: *const DFlash2HostWeights,
    ring_cap: usize,
    ctx_len: usize = 0,
    undo_base_ctx_len: ?usize = null,
    undo_count: usize = 0,
    kv_rings: []CpuKvRing,

    // Reusable scratch for B = block_size forward
    x_buf: []f32, // [B, D]
    normed: []f32, // [B, D]
    conv_delta: []f32, // [B, convProjOutDim]
    conv_pre: []f32, // [B, D]
    q_buf: []f32, // [B, qDim]
    k_noise: []f32, // [B, kvDim]
    v_noise: []f32, // [B, kvDim]
    attn_out: []f32, // [B, qDim]
    sub_out: []f32, // [B, D]
    ffn_gate: []f32, // [B, FF]
    ffn_up: []f32, // [B, FF]
    final_hidden: []f32, // [B, D]
    unary_logits: []f32, // [B - 1, vocab_size]
    topk_ids: []u32, // [B - 1, top_k]
    topk_vals: []f32, // [B - 1, top_k]
    sel_h: []f32, // [B - 1, selector_rank]

    pub fn init(allocator: std.mem.Allocator, weights: *const DFlash2HostWeights) DFlash2Error!DFlash2CpuSession {
        const cfg = weights.config;
        try cfg.validate();

        const b = cfg.block_size;
        const d = cfg.hidden_size;
        const ff = cfg.intermediate_size;
        const q_dim = cfg.qDim();
        const kv_dim = cfg.kvDim();
        const cproj = cfg.convProjOutDim();
        const dl = cfg.draftLen();

        const kv_rings = try allocator.alloc(CpuKvRing, cfg.num_hidden_layers);
        var built: usize = 0;
        errdefer {
            for (kv_rings[0..built]) |*r| r.deinit(allocator);
            allocator.free(kv_rings);
        }
        for (0..cfg.num_hidden_layers) |li| {
            kv_rings[li] = try CpuKvRing.init(allocator, cfg.sliding_window, kv_dim, b);
            built += 1;
        }

        const x_buf = try allocator.alloc(f32, b * d);
        errdefer allocator.free(x_buf);
        const normed = try allocator.alloc(f32, b * d);
        errdefer allocator.free(normed);
        const conv_delta = try allocator.alloc(f32, b * cproj);
        errdefer allocator.free(conv_delta);
        const conv_pre = try allocator.alloc(f32, b * d);
        errdefer allocator.free(conv_pre);
        const q_buf = try allocator.alloc(f32, b * q_dim);
        errdefer allocator.free(q_buf);
        const k_noise = try allocator.alloc(f32, b * kv_dim);
        errdefer allocator.free(k_noise);
        const v_noise = try allocator.alloc(f32, b * kv_dim);
        errdefer allocator.free(v_noise);
        const attn_out = try allocator.alloc(f32, b * q_dim);
        errdefer allocator.free(attn_out);
        const sub_out = try allocator.alloc(f32, b * d);
        errdefer allocator.free(sub_out);
        const ffn_gate = try allocator.alloc(f32, b * ff);
        errdefer allocator.free(ffn_gate);
        const ffn_up = try allocator.alloc(f32, b * ff);
        errdefer allocator.free(ffn_up);
        const final_hidden = try allocator.alloc(f32, b * d);
        errdefer allocator.free(final_hidden);
        const unary_logits = try allocator.alloc(f32, dl * cfg.vocab_size);
        errdefer allocator.free(unary_logits);
        const topk_ids = try allocator.alloc(u32, dl * cfg.selector_top_k);
        errdefer allocator.free(topk_ids);
        const topk_vals = try allocator.alloc(f32, dl * cfg.selector_top_k);
        errdefer allocator.free(topk_vals);
        const sel_h = try allocator.alloc(f32, dl * cfg.selector_rank);

        return .{
            .allocator = allocator,
            .weights = weights,
            .ring_cap = cfg.sliding_window,
            .kv_rings = kv_rings,
            .x_buf = x_buf,
            .normed = normed,
            .conv_delta = conv_delta,
            .conv_pre = conv_pre,
            .q_buf = q_buf,
            .k_noise = k_noise,
            .v_noise = v_noise,
            .attn_out = attn_out,
            .sub_out = sub_out,
            .ffn_gate = ffn_gate,
            .ffn_up = ffn_up,
            .final_hidden = final_hidden,
            .unary_logits = unary_logits,
            .topk_ids = topk_ids,
            .topk_vals = topk_vals,
            .sel_h = sel_h,
        };
    }

    pub fn deinit(self: *DFlash2CpuSession) void {
        self.allocator.free(self.sel_h);
        self.allocator.free(self.topk_vals);
        self.allocator.free(self.topk_ids);
        self.allocator.free(self.unary_logits);
        self.allocator.free(self.final_hidden);
        self.allocator.free(self.ffn_up);
        self.allocator.free(self.ffn_gate);
        self.allocator.free(self.sub_out);
        self.allocator.free(self.attn_out);
        self.allocator.free(self.v_noise);
        self.allocator.free(self.k_noise);
        self.allocator.free(self.q_buf);
        self.allocator.free(self.conv_pre);
        self.allocator.free(self.conv_delta);
        self.allocator.free(self.normed);
        self.allocator.free(self.x_buf);
        for (self.kv_rings) |*r| r.deinit(self.allocator);
        self.allocator.free(self.kv_rings);
    }

    pub fn reset(self: *DFlash2CpuSession) void {
        self.ctx_len = 0;
        self.undo_base_ctx_len = null;
        self.undo_count = 0;
        for (self.kv_rings) |*r| r.reset();
    }

    /// Ingests `count` newly committed target hidden-state taps `[count, num_taps * D]` into
    /// all 5 draft KV ring buffers (`fc` -> `hidden_norm` -> per-layer `k_proj/v_proj` -> `k_norm` -> RoPE -> ring).
    /// When `save_undo` is true (`count <= block_size`), backs up overwritten ring slots for exact rollback!
    pub fn ingestTargetContext(
        self: *DFlash2CpuSession,
        tapped_hidden: []const f32,
        count: usize,
        save_undo: bool,
    ) DFlash2Error!void {
        if (count == 0) return;
        const cfg = self.weights.config;
        const d = cfg.hidden_size;
        const fc_in = cfg.fcInDim();
        const kv_dim = cfg.kvDim();
        const n_kv = cfg.num_key_value_heads;
        const hd = cfg.head_dim;

        if (tapped_hidden.len != count * fc_in) return error.InvalidShape;
        if (save_undo and (count > cfg.block_size or count > self.ring_cap)) return error.InvalidBlockSize;

        if (save_undo) {
            self.undo_base_ctx_len = self.ctx_len;
            self.undo_count = count;
            for (0..cfg.num_hidden_layers) |li| {
                const ring = &self.kv_rings[li];
                for (0..count) |t| {
                    const slot = (self.ctx_len + t) % self.ring_cap;
                    @memcpy(ring.k_backup[t * kv_dim ..][0..kv_dim], ring.k_ring[slot * kv_dim ..][0..kv_dim]);
                    @memcpy(ring.v_backup[t * kv_dim ..][0..kv_dim], ring.v_ring[slot * kv_dim ..][0..kv_dim]);
                }
            }
        } else {
            self.undo_base_ctx_len = null;
            self.undo_count = 0;
        }

        const ctx_proj = try self.allocator.alloc(f32, d);
        defer self.allocator.free(ctx_proj);
        const ctx_norm = try self.allocator.alloc(f32, d);
        defer self.allocator.free(ctx_norm);
        const k_tmp = try self.allocator.alloc(f32, kv_dim);
        defer self.allocator.free(k_tmp);
        const v_tmp = try self.allocator.alloc(f32, kv_dim);
        defer self.allocator.free(v_tmp);

        for (0..count) |t| {
            const tap_row = tapped_hidden[t * fc_in ..][0..fc_in];
            gdn_cpu.matvecF64(tap_row, self.weights.fc, ctx_proj, d, fc_in);
            gdn_cpu.rmsNormF64(ctx_proj, self.weights.hidden_norm, ctx_norm, cfg.rms_norm_eps);

            const pos = self.ctx_len + t;
            const slot = pos % self.ring_cap;

            for (self.weights.layers, 0..) |*lw, li| {
                gdn_cpu.matvecF64(ctx_norm, lw.k_proj, k_tmp, kv_dim, d);
                gdn_cpu.matvecF64(ctx_norm, lw.v_proj, v_tmp, kv_dim, d);
                for (0..n_kv) |h| {
                    gdn_cpu.rmsNormF64(k_tmp[h * hd ..][0..hd], lw.k_norm, k_tmp[h * hd ..][0..hd], cfg.rms_norm_eps);
                }
                gdn_cpu.applyPartialRopeInPlace(k_tmp, n_kv, hd, hd, pos, cfg.rope_theta);

                const ring = &self.kv_rings[li];
                @memcpy(ring.k_ring[slot * kv_dim ..][0..kv_dim], k_tmp);
                @memcpy(ring.v_ring[slot * kv_dim ..][0..kv_dim], v_tmp);
            }
        }

        self.ctx_len += count;
    }

    /// Commits the first `keep_count` tokens (`keep_count in [0..undo_count]`) of the most recent
    /// `save_undo=true` ingestion and restores any overwritten ring slots beyond `base + keep_count`!
    pub fn rollbackToAccepted(self: *DFlash2CpuSession, keep_count: usize) DFlash2Error!void {
        const base = self.undo_base_ctx_len orelse return error.InvalidRollback;
        if (keep_count > self.undo_count) return error.InvalidRollback;

        const kv_dim = self.weights.config.kvDim();
        for (self.kv_rings) |*ring| {
            var t: usize = keep_count;
            while (t < self.undo_count) : (t += 1) {
                const slot = (base + t) % self.ring_cap;
                @memcpy(ring.k_ring[slot * kv_dim ..][0..kv_dim], ring.k_backup[t * kv_dim ..][0..kv_dim]);
                @memcpy(ring.v_ring[slot * kv_dim ..][0..kv_dim], ring.v_backup[t * kv_dim ..][0..kv_dim]);
            }
        }
        self.ctx_len = base + keep_count;
        self.undo_base_ctx_len = null;
        self.undo_count = 0;
    }

    pub fn draftStep(
        self: *DFlash2CpuSession,
        anchor_tok: u32,
        target_embed_f32: []const f32,
        target_lm_head_f32: []const f32,
        sampling: ?SamplingConfig,
        rng: ?*SplitMix64,
    ) DFlash2Error!DFlash2DraftResult {
        const cfg = self.weights.config;
        if (anchor_tok >= cfg.vocab_size) return error.InvalidTokenId;
        const b = cfg.block_size;
        const d = cfg.hidden_size;
        const ff = cfg.intermediate_size;
        const n_heads = cfg.num_attention_heads;
        const n_kv = cfg.num_key_value_heads;
        const hd = cfg.head_dim;
        const q_dim = cfg.qDim();
        const kv_dim = cfg.kvDim();
        const cproj = cfg.convProjOutDim();
        const dl = cfg.draftLen();

        // 1. Embed block [anchor_tok, mask, ..., mask]
        for (0..b) |t| {
            const tok: u32 = if (t == 0) anchor_tok else cfg.mask_token_id;
            @memcpy(self.x_buf[t * d ..][0..d], target_embed_f32[@as(usize, tok) * d ..][0..d]);
        }

        // 2. 5-layer Qwen3 non-causal sliding-window stack with 2-tap grouped dynamic causal conv
        const gqa = n_heads / n_kv;
        const scale: f64 = 1.0 / @sqrt(@as(f64, @floatFromInt(hd)));
        const win_len: usize = @min(self.ctx_len, self.ring_cap);
        const win_start = self.ctx_len - win_len;
        const total_kv = win_len + b;

        for (self.weights.layers, 0..) |*lw, li| {
            // 2a. input_layernorm -> attention_conv pre
            for (0..b) |t| {
                gdn_cpu.rmsNormF64(self.x_buf[t * d ..][0..d], lw.input_layernorm, self.normed[t * d ..][0..d], cfg.rms_norm_eps);
                gdn_cpu.matvecF64(self.normed[t * d ..][0..d], lw.attn_conv_proj, self.conv_delta[t * cproj ..][0..cproj], cproj, d);
            }
            applyDynConv2Cpu(self.normed, lw.attn_conv_base, self.conv_delta, null, self.conv_pre, b, d, cfg.conv_group_size, 0);

            // 2b. Q/K/V proj + QK-RMSNorm + full-dim RoPE at [ctx_len .. ctx_len + B)
            for (0..b) |t| {
                const xp = self.conv_pre[t * d ..][0..d];
                const q_row = self.q_buf[t * q_dim ..][0..q_dim];
                const k_row = self.k_noise[t * kv_dim ..][0..kv_dim];
                const v_row = self.v_noise[t * kv_dim ..][0..kv_dim];
                gdn_cpu.matvecF64(xp, lw.q_proj, q_row, q_dim, d);
                gdn_cpu.matvecF64(xp, lw.k_proj, k_row, kv_dim, d);
                gdn_cpu.matvecF64(xp, lw.v_proj, v_row, kv_dim, d);
                for (0..n_heads) |h| gdn_cpu.rmsNormF64(q_row[h * hd ..][0..hd], lw.q_norm, q_row[h * hd ..][0..hd], cfg.rms_norm_eps);
                for (0..n_kv) |h| gdn_cpu.rmsNormF64(k_row[h * hd ..][0..hd], lw.k_norm, k_row[h * hd ..][0..hd], cfg.rms_norm_eps);
                gdn_cpu.applyPartialRopeInPlace(q_row, n_heads, hd, hd, self.ctx_len + t, cfg.rope_theta);
                gdn_cpu.applyPartialRopeInPlace(k_row, n_kv, hd, hd, self.ctx_len + t, cfg.rope_theta);
            }

            // 2c. Non-causal GQA SDPA over [ctx_kv_ring, noise_kv]
            const ring = &self.kv_rings[li];
            for (0..b) |q_pos| {
                for (0..n_heads) |h_q| {
                    const h_kv = h_q / gqa;
                    const q_h = self.q_buf[(q_pos * n_heads + h_q) * hd ..][0..hd];
                    const out_h = self.attn_out[(q_pos * n_heads + h_q) * hd ..][0..hd];

                    var max_s: f64 = -std.math.inf(f64);
                    var sum_e: f64 = 0.0;
                    var acc: [256]f64 = undefined;
                    @memset(acc[0..hd], 0.0);

                    for (0..total_kv) |t| {
                        const k_t = if (t < win_len) blk: {
                            const slot = (win_start + t) % self.ring_cap;
                            break :blk ring.k_ring[(slot * n_kv + h_kv) * hd ..][0..hd];
                        } else self.k_noise[((t - win_len) * n_kv + h_kv) * hd ..][0..hd];

                        const v_t = if (t < win_len) blk: {
                            const slot = (win_start + t) % self.ring_cap;
                            break :blk ring.v_ring[(slot * n_kv + h_kv) * hd ..][0..hd];
                        } else self.v_noise[((t - win_len) * n_kv + h_kv) * hd ..][0..hd];

                        var dot: f64 = 0.0;
                        for (0..hd) |i| dot += @as(f64, q_h[i]) * @as(f64, k_t[i]);
                        const s = dot * scale;
                        if (s > max_s) {
                            const corr = if (std.math.isFinite(max_s)) @exp(max_s - s) else 0.0;
                            sum_e = sum_e * corr + 1.0;
                            for (0..hd) |i| acc[i] = acc[i] * corr + @as(f64, v_t[i]);
                            max_s = s;
                        } else {
                            const wt = @exp(s - max_s);
                            sum_e += wt;
                            for (0..hd) |i| acc[i] += wt * @as(f64, v_t[i]);
                        }
                    }
                    const inv_s = 1.0 / sum_e;
                    for (0..hd) |i| out_h[i] = @floatCast(acc[i] * inv_s);
                }
            }

            // 2d. o_proj -> attention_conv post + residual
            for (0..b) |t| {
                gdn_cpu.matvecF64(self.attn_out[t * q_dim ..][0..q_dim], lw.o_proj, self.sub_out[t * d ..][0..d], d, q_dim);
            }
            applyDynConv2Cpu(self.sub_out, lw.attn_conv_base, self.conv_delta, self.x_buf, self.x_buf, b, d, cfg.conv_group_size, 1);

            // 2e. post_attention_layernorm -> mlp_conv pre -> SwiGLU -> mlp_conv post + residual
            for (0..b) |t| {
                gdn_cpu.rmsNormF64(self.x_buf[t * d ..][0..d], lw.post_attention_layernorm, self.normed[t * d ..][0..d], cfg.rms_norm_eps);
                gdn_cpu.matvecF64(self.normed[t * d ..][0..d], lw.mlp_conv_proj, self.conv_delta[t * cproj ..][0..cproj], cproj, d);
            }
            applyDynConv2Cpu(self.normed, lw.mlp_conv_base, self.conv_delta, null, self.conv_pre, b, d, cfg.conv_group_size, 0);

            for (0..b) |t| {
                const xp = self.conv_pre[t * d ..][0..d];
                const fg = self.ffn_gate[t * ff ..][0..ff];
                const fu = self.ffn_up[t * ff ..][0..ff];
                gdn_cpu.matvecF64(xp, lw.gate_proj, fg, ff, d);
                gdn_cpu.matvecF64(xp, lw.up_proj, fu, ff, d);
                for (0..ff) |i| fg[i] = @floatCast(gdn_cpu.siluF64(@as(f64, fg[i])) * @as(f64, fu[i]));
                gdn_cpu.matvecF64(fg, lw.down_proj, self.sub_out[t * d ..][0..d], d, ff);
            }
            applyDynConv2Cpu(self.sub_out, lw.mlp_conv_base, self.conv_delta, self.x_buf, self.x_buf, b, d, cfg.conv_group_size, 1);
        }

        // 3. Final RMSNorm
        for (0..b) |t| {
            gdn_cpu.rmsNormF64(self.x_buf[t * d ..][0..d], self.weights.norm, self.final_hidden[t * d ..][0..d], cfg.rms_norm_eps);
        }

        // 4. Shared lm_head + top_k + selector hidden_projection over noise positions [1..B-1]
        for (0..dl) |j| {
            const h_row = self.final_hidden[(j + 1) * d ..][0..d];
            const log_row = self.unary_logits[j * cfg.vocab_size ..][0..cfg.vocab_size];
            gdn_cpu.matvecF64(h_row, target_lm_head_f32, log_row, cfg.vocab_size, d);
            extractTopKCpu(
                log_row,
                self.topk_ids[j * cfg.selector_top_k ..][0..cfg.selector_top_k],
                self.topk_vals[j * cfg.selector_top_k ..][0..cfg.selector_top_k],
                cfg.selector_top_k,
            );
            gdn_cpu.matvecF64(
                h_row,
                self.weights.selector_hidden_proj,
                self.sel_h[j * cfg.selector_rank ..][0..cfg.selector_rank],
                cfg.selector_rank,
                d,
            );
        }

        // 5. Pairwise path selector walk
        const pred_cb = CodebookTable{ .f32 = .{
            .data = self.weights.predecessor_codebook,
            .rows = cfg.vocab_size,
            .cols = cfg.selector_rank,
        } };
        const succ_cb = CodebookTable{ .f32 = .{
            .data = self.weights.successor_codebook,
            .rows = cfg.vocab_size,
            .cols = cfg.selector_rank,
        } };
        return runPairwisePathSelector(
            self.allocator,
            anchor_tok,
            dl,
            cfg.selector_top_k,
            cfg.selector_rank,
            self.topk_ids,
            self.topk_vals,
            self.sel_h,
            &pred_cb,
            &succ_cb,
            sampling,
            rng,
        );
    }
};

fn applyDynConv2Cpu(
    x: []const f32,
    base_kernel: []const f32,
    delta: []const f32,
    residual: ?[]const f32,
    out: []f32,
    seq_len: usize,
    hidden_size: usize,
    group_size: usize,
    stage: usize,
) void {
    const num_groups = hidden_size / group_size;
    const base_s = stage * 2 * hidden_size;
    // Iterate backwards over t if aliasing `out == residual` (safe since `x` never aliases `out`).
    for (0..seq_len) |t| {
        const delta_s = (t * 4 + stage * 2) * num_groups;
        const row_off = t * hidden_size;
        for (0..hidden_size) |c| {
            const g = c / group_size;
            const w0: f64 = @as(f64, base_kernel[base_s + c]) + @as(f64, delta[delta_s + g]);
            const w1: f64 = @as(f64, base_kernel[base_s + hidden_size + c]) + @as(f64, delta[delta_s + num_groups + g]);
            var acc: f64 = w0 * @as(f64, x[row_off + c]);
            if (t > 0) {
                acc += w1 * @as(f64, x[row_off - hidden_size + c]);
            }
            if (residual) |res| {
                acc += @as(f64, res[row_off + c]);
            }
            out[row_off + c] = @floatCast(acc);
        }
    }
}

fn extractTopKCpu(logits: []const f32, out_ids: []u32, out_vals: []f32, top_k: usize) void {
    for (0..top_k) |i| {
        out_vals[i] = -std.math.inf(f32);
        out_ids[i] = std.math.maxInt(u32);
    }
    for (logits, 0..) |lv, idx| {
        const v: u32 = @intCast(idx);
        const tail_v = out_vals[top_k - 1];
        const tail_id = out_ids[top_k - 1];
        if (lv < tail_v or (lv == tail_v and v >= tail_id)) continue;

        var pos: usize = top_k - 1;
        while (pos > 0) {
            const pv = out_vals[pos - 1];
            const pid = out_ids[pos - 1];
            if (lv > pv or (lv == pv and v < pid)) {
                out_vals[pos] = pv;
                out_ids[pos] = pid;
                pos -= 1;
            } else {
                break;
            }
        }
        out_vals[pos] = lv;
        out_ids[pos] = v;
    }
}

// ============================================================================
// 7. Metal 4 GPU Engine (`DFlash2MetalSession`) — Single-CommandBuffer B = 8
// ============================================================================

pub const TargetEmbedRef = union(enum) {
    f32: BufferSlice,
    f16: BufferSlice,
    affine_u8_g64: struct {
        weight: BufferSlice,
        scales: BufferSlice,
        biases: BufferSlice,
    },
};

pub const TargetSharedRef = struct {
    embed_tokens: TargetEmbedRef,
    lm_head: ?*const MetalLinearWeight,
};

pub const MAX_DFLASH2_PREFIX_CHECKPOINTS: usize = 8;

const MetalKvRing = struct {
    k_ring: Buffer, // [ring_cap, kv_dim] f16 (or f32 in strict parity mode)
    v_ring: Buffer, // [ring_cap, kv_dim] f16 (or f32 in strict parity mode)
    k_backup: Buffer, // [block_size, kv_dim] f16 (or f32 in strict parity mode)
    v_backup: Buffer, // [block_size, kv_dim] f16 (or f32 in strict parity mode)
    k_ckpts: [MAX_DFLASH2_PREFIX_CHECKPOINTS]?Buffer = @splat(null), // lazy prefix checkpoints [ring_cap, kv_dim]
    v_ckpts: [MAX_DFLASH2_PREFIX_CHECKPOINTS]?Buffer = @splat(null), // lazy prefix checkpoints [ring_cap, kv_dim]

    fn init(device: *Device, ring_cap: usize, kv_dim: usize, max_undo: usize, kv_elem_bytes: usize) MetalError!MetalKvRing {
        const ring_bytes = ring_cap * kv_dim * kv_elem_bytes;
        const undo_bytes = max_undo * kv_dim * kv_elem_bytes;
        var k_ring = try device.allocPrivate(ring_bytes);
        errdefer k_ring.deinit();
        var v_ring = try device.allocPrivate(ring_bytes);
        errdefer v_ring.deinit();
        var k_backup = try device.allocPrivate(undo_bytes);
        errdefer k_backup.deinit();
        const v_backup = try device.allocPrivate(undo_bytes);
        return .{
            .k_ring = k_ring,
            .v_ring = v_ring,
            .k_backup = k_backup,
            .v_backup = v_backup,
        };
    }

    fn deinit(self: *MetalKvRing) void {
        for (&self.v_ckpts) |*b| {
            if (b.*) |*buf| buf.deinit();
        }
        for (&self.k_ckpts) |*b| {
            if (b.*) |*buf| buf.deinit();
        }
        self.v_backup.deinit();
        self.k_backup.deinit();
        self.v_ring.deinit();
        self.k_ring.deinit();
    }
};

pub const DFlash2PrefixCheckpoint = struct {
    saved_ctx_len: usize = 0,
    valid: bool = false,
};

/// Active vocabulary subset for DFlash-2's *draft* `lm_head` + GPU `TopK`.
/// Target verification always runs over the full vocabulary, so truncating the draft head
/// is 100% lossless for both greedy and stochastic speculative decoding.
/// When `prefix_len > 0 and prefix_len < vocab_size`, DFlash-2 scores rows `[0 .. prefix_len)`
/// and optionally a compact special-token tail `[tail_start .. vocab_size)` (e.g. EOS/chat/think
/// tags at `247808..248320`) concurrently in the same compute encoder.
pub const DFlash2DraftVocabWindow = struct {
    prefix_len: usize = 0,
    tail_start: usize = 0,

    pub const full: DFlash2DraftVocabWindow = .{};
};

/// 4-tier adaptive draft-vocab controller (`32,768` -> `65,536` -> `131,072` -> full `vocab_size`)
/// with a 256-aligned special-token tail (`[247808..248320)` on 248K Qwen3.8/Qwen4, `[199936..202048)`
/// on 202K Muse) so EOS, chat, and thinking tags remain draftable even in tight/compact modes.
pub const AdaptiveDraftVocabController = struct {
    pub const TIGHT_PREFIX: usize = 32_768;
    pub const COMPACT_PREFIX: usize = 65_536;
    pub const MEDIUM_PREFIX: usize = 131_072;
    pub const MIN_SUBSET_VOCAB: usize = 98_304;
    pub const DEFAULT_TAIL_ROWS: usize = 512;
    pub const MAX_TAIL_ROWS: usize = 4_096;
    pub const PROMPT_TAIL_WINDOW: usize = 64;
    pub const SHRINK_STREAK: usize = 6;
    pub const TIGHT_SHRINK_STREAK: usize = 8;

    pub const Tier = enum(u8) {
        tight = 0,
        compact = 1,
        medium = 2,
        full = 3,
    };

    vocab_size: usize,
    tight_prefix: usize,
    compact_prefix: usize,
    medium_prefix: usize,
    tail_start: usize,
    tier: Tier = .full,
    clean_streak: usize = 0,

    pub fn init(vocab_size: usize, special_tokens: []const u32) AdaptiveDraftVocabController {
        if (vocab_size < MIN_SUBSET_VOCAB) {
            return .{
                .vocab_size = vocab_size,
                .tight_prefix = vocab_size,
                .compact_prefix = vocab_size,
                .medium_prefix = vocab_size,
                .tail_start = vocab_size,
                .tier = .full,
            };
        }
        const compact_prefix: usize = COMPACT_PREFIX;
        var tail_start: usize = std.mem.alignBackward(usize, vocab_size -| DEFAULT_TAIL_ROWS, 256);
        for (special_tokens) |sp| {
            const sp_u: usize = sp;
            if (sp_u >= compact_prefix and sp_u < vocab_size and (vocab_size - sp_u) <= MAX_TAIL_ROWS) {
                tail_start = @min(tail_start, std.mem.alignBackward(usize, sp_u, 256));
            }
        }
        if (tail_start < compact_prefix or tail_start >= vocab_size or (vocab_size - tail_start) > MAX_TAIL_ROWS) {
            tail_start = vocab_size;
        }
        const medium_prefix: usize = if (MEDIUM_PREFIX < tail_start and MEDIUM_PREFIX + DEFAULT_TAIL_ROWS < vocab_size)
            MEDIUM_PREFIX
        else
            vocab_size;
        return .{
            .vocab_size = vocab_size,
            .tight_prefix = TIGHT_PREFIX,
            .compact_prefix = compact_prefix,
            .medium_prefix = medium_prefix,
            .tail_start = tail_start,
            .tier = .compact,
        };
    }

    pub fn observePromptTail(self: *AdaptiveDraftVocabController, prompt: []const u32) void {
        if (self.compact_prefix >= self.vocab_size) return;
        self.tier = .compact;
        self.clean_streak = 0;
        const start = if (prompt.len > PROMPT_TAIL_WINDOW) prompt.len - PROMPT_TAIL_WINDOW else 0;
        for (prompt[start..]) |tok| {
            self.observeToken(tok);
        }
    }

    pub fn observeToken(self: *AdaptiveDraftVocabController, tok: u32) void {
        if (self.compact_prefix >= self.vocab_size) return;
        const t: usize = tok;
        const in_tail = (self.tail_start < self.vocab_size) and (t >= self.tail_start and t < self.vocab_size);
        const in_tight = (t < self.tight_prefix) or in_tail;
        const in_compact = (t < self.compact_prefix) or in_tail;
        const has_medium = self.medium_prefix < self.vocab_size;
        const in_medium = (t < self.medium_prefix) or in_tail;

        switch (self.tier) {
            .tight => {
                if (in_tight) {
                    self.clean_streak = @min(self.clean_streak + 1, 1024);
                } else if (in_compact) {
                    self.tier = .compact;
                    self.clean_streak = 0;
                } else if (has_medium and in_medium) {
                    self.tier = .medium;
                    self.clean_streak = 0;
                } else {
                    self.tier = .full;
                    self.clean_streak = 0;
                }
            },
            .compact => {
                if (in_tight) {
                    self.clean_streak += 1;
                    if (self.clean_streak >= TIGHT_SHRINK_STREAK) {
                        self.tier = .tight;
                        self.clean_streak = 0;
                    }
                } else if (in_compact) {
                    self.clean_streak = 0;
                } else if (has_medium and in_medium) {
                    self.tier = .medium;
                    self.clean_streak = 0;
                } else {
                    self.tier = .full;
                    self.clean_streak = 0;
                }
            },
            .medium => {
                if (!in_medium) {
                    self.tier = .full;
                    self.clean_streak = 0;
                } else if (in_compact) {
                    self.clean_streak += 1;
                    if (self.clean_streak >= SHRINK_STREAK) {
                        self.tier = .compact;
                        self.clean_streak = 0;
                    }
                } else {
                    self.clean_streak = 0;
                }
            },
            .full => {
                if (in_compact or (has_medium and in_medium)) {
                    self.clean_streak += 1;
                    if (self.clean_streak >= SHRINK_STREAK) {
                        self.tier = if (has_medium) .medium else .compact;
                        self.clean_streak = 0;
                    }
                } else {
                    self.clean_streak = 0;
                }
            },
        }
    }

    pub fn currentWindow(self: AdaptiveDraftVocabController) DFlash2DraftVocabWindow {
        if (self.compact_prefix >= self.vocab_size) return .full;
        return switch (self.tier) {
            .tight => .{ .prefix_len = self.tight_prefix, .tail_start = self.tail_start },
            .compact => .{ .prefix_len = self.compact_prefix, .tail_start = self.tail_start },
            .medium => if (self.medium_prefix < self.vocab_size)
                .{ .prefix_len = self.medium_prefix, .tail_start = self.tail_start }
            else
                .full,
            .full => .full,
        };
    }
};

pub const FastLmHeadMode = enum(u8) {
    /// Automatically enables compressed fast `lm_head` when `hidden_size >= 1024`, `vocab_size >= 65_536`,
    /// and the active vocab window widens to medium/full (`prefix >= 98_304`), keeping tiny unit-test
    /// configs and compact/tight tiers on exact I8.
    auto = 0,
    disabled = 1,
    q4_rescore = 2,
    q2_rescore = 3,
    q4_direct = 4,
};

pub const DFlash2Q4Weight = struct {
    w: Buffer, // private [rows, cols / 2] u8
    sb: Buffer, // private [rows, cols / 64] half2 (u32)
    rows: usize,
    cols: usize,
    groups: usize,

    pub fn alloc(device: *Device, rows: usize, cols: usize) MetalError!DFlash2Q4Weight {
        std.debug.assert((cols % 64) == 0);
        const groups = cols / 64;
        var w = try device.allocPrivate(rows * (cols / 2));
        errdefer w.deinit();
        const sb = try device.allocPrivate(rows * groups * @sizeOf(u32));
        return .{
            .w = w,
            .sb = sb,
            .rows = rows,
            .cols = cols,
            .groups = groups,
        };
    }

    pub fn deinit(self: *DFlash2Q4Weight) void {
        self.sb.deinit();
        self.w.deinit();
    }

    pub fn byteLen(self: *const DFlash2Q4Weight) usize {
        return @as(usize, @intCast(self.w.logical_bytes)) + @as(usize, @intCast(self.sb.logical_bytes));
    }

    pub fn wSlice(self: *const DFlash2Q4Weight) BufferSlice {
        return BufferSlice.whole(&self.w);
    }

    pub fn sbSlice(self: *const DFlash2Q4Weight) BufferSlice {
        return BufferSlice.whole(&self.sb);
    }
};

pub const DFlash2Q4Layer = struct {
    attn_conv_proj: DFlash2Q4Weight,
    q_proj: DFlash2Q4Weight,
    k_proj: DFlash2Q4Weight,
    v_proj: DFlash2Q4Weight,
    o_proj: DFlash2Q4Weight,
    mlp_conv_proj: DFlash2Q4Weight,
    gate_proj: DFlash2Q4Weight,
    up_proj: DFlash2Q4Weight,
    down_proj: DFlash2Q4Weight,

    pub fn deinit(self: *DFlash2Q4Layer) void {
        self.down_proj.deinit();
        self.up_proj.deinit();
        self.gate_proj.deinit();
        self.mlp_conv_proj.deinit();
        self.o_proj.deinit();
        self.v_proj.deinit();
        self.k_proj.deinit();
        self.q_proj.deinit();
        self.attn_conv_proj.deinit();
    }

    pub fn byteLen(self: *const DFlash2Q4Layer) usize {
        return self.attn_conv_proj.byteLen() +
            self.q_proj.byteLen() +
            self.k_proj.byteLen() +
            self.v_proj.byteLen() +
            self.o_proj.byteLen() +
            self.mlp_conv_proj.byteLen() +
            self.gate_proj.byteLen() +
            self.up_proj.byteLen() +
            self.down_proj.byteLen();
    }
};

pub const DFlash2Q4Body = struct {
    allocator: std.mem.Allocator,
    fc: DFlash2Q4Weight,
    selector_hidden_proj: DFlash2Q4Weight,
    layers: []DFlash2Q4Layer,

    fn encodeConvert(
        kernels: *const DFlash2KernelLib,
        enc: *ComputeEncoder,
        src: *const MetalLinearWeight,
        dst: *const DFlash2Q4Weight,
    ) MetalError!void {
        try kernels.encodeI8ToQ4G64(
            enc,
            src.i8.weightsSlice(),
            src.i8.scalesSlice(),
            dst.wSlice(),
            dst.sbSlice(),
            dst.rows,
            dst.cols,
        );
    }

    pub fn buildFromI8Weights(
        allocator: std.mem.Allocator,
        device: *Device,
        kernels: *const DFlash2KernelLib,
        weights: *const DFlash2MetalWeights,
    ) DFlash2Error!DFlash2Q4Body {
        const cfg = weights.config;
        const d = cfg.hidden_size;
        const ff = cfg.intermediate_size;
        const q_dim = cfg.qDim();
        const kv_dim = cfg.kvDim();
        const cproj = cfg.convProjOutDim();

        var fc = try DFlash2Q4Weight.alloc(device, d, cfg.fcInDim());
        errdefer fc.deinit();
        var sel_proj = try DFlash2Q4Weight.alloc(device, cfg.selector_rank, d);
        errdefer sel_proj.deinit();

        const layers = try allocator.alloc(DFlash2Q4Layer, weights.layers.len);
        var built: usize = 0;
        errdefer {
            for (layers[0..built]) |*l| l.deinit();
            allocator.free(layers);
        }

        for (0..weights.layers.len) |li| {
            var acp = try DFlash2Q4Weight.alloc(device, cproj, d);
            errdefer acp.deinit();
            var qp = try DFlash2Q4Weight.alloc(device, q_dim, d);
            errdefer qp.deinit();
            var kp = try DFlash2Q4Weight.alloc(device, kv_dim, d);
            errdefer kp.deinit();
            var vp = try DFlash2Q4Weight.alloc(device, kv_dim, d);
            errdefer vp.deinit();
            var op = try DFlash2Q4Weight.alloc(device, d, q_dim);
            errdefer op.deinit();
            var mcp = try DFlash2Q4Weight.alloc(device, cproj, d);
            errdefer mcp.deinit();
            var gp = try DFlash2Q4Weight.alloc(device, ff, d);
            errdefer gp.deinit();
            var up = try DFlash2Q4Weight.alloc(device, ff, d);
            errdefer up.deinit();
            const dp = try DFlash2Q4Weight.alloc(device, d, ff);

            layers[li] = .{
                .attn_conv_proj = acp,
                .q_proj = qp,
                .k_proj = kp,
                .v_proj = vp,
                .o_proj = op,
                .mlp_conv_proj = mcp,
                .gate_proj = gp,
                .up_proj = up,
                .down_proj = dp,
            };
            built += 1;
        }

        // Convert all 47 per-row I8 linear matrices to Clip-MSE Affine Q4-G64 in ONE concurrent GPU CB.
        var cmd = try device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoderConcurrent();
        errdefer enc.end();

        try encodeConvert(kernels, &enc, &weights.fc, &fc);
        try encodeConvert(kernels, &enc, &weights.selector_hidden_proj, &sel_proj);
        for (weights.layers, 0..) |*src_l, li| {
            const dst_l = &layers[li];
            try encodeConvert(kernels, &enc, &src_l.attn_conv_proj, &dst_l.attn_conv_proj);
            try encodeConvert(kernels, &enc, &src_l.q_proj, &dst_l.q_proj);
            try encodeConvert(kernels, &enc, &src_l.k_proj, &dst_l.k_proj);
            try encodeConvert(kernels, &enc, &src_l.v_proj, &dst_l.v_proj);
            try encodeConvert(kernels, &enc, &src_l.o_proj, &dst_l.o_proj);
            try encodeConvert(kernels, &enc, &src_l.mlp_conv_proj, &dst_l.mlp_conv_proj);
            try encodeConvert(kernels, &enc, &src_l.gate_proj, &dst_l.gate_proj);
            try encodeConvert(kernels, &enc, &src_l.up_proj, &dst_l.up_proj);
            try encodeConvert(kernels, &enc, &src_l.down_proj, &dst_l.down_proj);
        }

        enc.end();
        _ = try cmd.commitAndWait(null, "dflash2_build_q4_body");

        return .{
            .allocator = allocator,
            .fc = fc,
            .selector_hidden_proj = sel_proj,
            .layers = layers,
        };
    }

    pub fn deinit(self: *DFlash2Q4Body) void {
        for (self.layers) |*l| l.deinit();
        self.allocator.free(self.layers);
        self.selector_hidden_proj.deinit();
        self.fc.deinit();
    }

    pub fn byteLen(self: *const DFlash2Q4Body) usize {
        var total = self.fc.byteLen() + self.selector_hidden_proj.byteLen();
        for (self.layers) |*l| total += l.byteLen();
        return total;
    }
};

const FAST_LM_CAND_K: usize = 32;

const DFlash2FastLmHeadCache = struct {
    key_handle: ?*anyopaque,
    key_offset: u64,
    rows: usize,
    cols: usize,
    is_q2: bool,
    w: ?Buffer,
    sb: ?Buffer,
    shared_w: ?*const Buffer = null,
    shared_sb: ?*const Buffer = null,
    max_rows: usize,
    lm_x_f16: Buffer,
    cand_part_ids: Buffer,
    cand_part_vals: Buffer,
    cand_ids: Buffer,
    cand_scores: Buffer,

    fn wBuf(self: *const DFlash2FastLmHeadCache) *const Buffer {
        if (self.shared_w) |sw| return sw;
        return &self.w.?;
    }

    fn sbBuf(self: *const DFlash2FastLmHeadCache) *const Buffer {
        if (self.shared_sb) |ssb| return ssb;
        return &self.sb.?;
    }

    fn matches(self: *const DFlash2FastLmHeadCache, handle: ?*anyopaque, offset: u64, rows: usize, cols: usize, is_q2: bool) bool {
        return self.key_handle == handle and self.key_offset == offset and self.rows == rows and self.cols == cols and self.is_q2 == is_q2;
    }

    fn build(
        device: *Device,
        kernels: *const DFlash2KernelLib,
        lm_w: *const MetalLinearWeight,
        is_q2: bool,
        min_rows: usize,
    ) MetalError!DFlash2FastLmHeadCache {
        const rows = lm_w.i8.rows;
        const cols = lm_w.i8.cols;
        const groups = cols / 64;
        const w_bytes = rows * (if (is_q2) (cols / 4) else (cols / 2));
        const sb_bytes = rows * groups * @sizeOf(u32);
        const cap_rows = @max(@as(usize, 16), min_rows);
        const f16_rows = std.mem.alignForward(usize, @max(@as(usize, 64), cap_rows), 64);

        var w = try device.allocPrivate(w_bytes);
        errdefer w.deinit();
        var sb = try device.allocPrivate(sb_bytes);
        errdefer sb.deinit();
        var lm_x_f16 = try device.allocPrivate(f16_rows * cols * @sizeOf(u16));
        errdefer lm_x_f16.deinit();
        var cand_part_ids = try device.allocPrivate(cap_rows * MAX_DFLASH2_TOPK_SPLITS * FAST_LM_CAND_K * @sizeOf(u32));
        errdefer cand_part_ids.deinit();
        var cand_part_vals = try device.allocPrivate(cap_rows * MAX_DFLASH2_TOPK_SPLITS * FAST_LM_CAND_K * @sizeOf(f32));
        errdefer cand_part_vals.deinit();
        var cand_ids = try device.allocPrivate(cap_rows * FAST_LM_CAND_K * @sizeOf(u32));
        errdefer cand_ids.deinit();
        const cand_scores = try device.allocPrivate(cap_rows * FAST_LM_CAND_K * @sizeOf(f32));

        var cmd = try device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoder();
        errdefer enc.end();

        if (is_q2) {
            try kernels.encodeI8ToQ2G64(&enc, lm_w.i8.weightsSlice(), lm_w.i8.scalesSlice(), BufferSlice.whole(&w), BufferSlice.whole(&sb), rows, cols);
        } else {
            try kernels.encodeI8ToQ4G64(&enc, lm_w.i8.weightsSlice(), lm_w.i8.scalesSlice(), BufferSlice.whole(&w), BufferSlice.whole(&sb), rows, cols);
        }

        enc.end();
        _ = try cmd.commitAndWait(null, if (is_q2) "dflash2_build_q2_lm_head" else "dflash2_build_q4_lm_head");

        return .{
            .key_handle = lm_w.i8.weights.handle,
            .key_offset = lm_w.i8.weights_offset,
            .rows = rows,
            .cols = cols,
            .is_q2 = is_q2,
            .w = w,
            .sb = sb,
            .max_rows = cap_rows,
            .lm_x_f16 = lm_x_f16,
            .cand_part_ids = cand_part_ids,
            .cand_part_vals = cand_part_vals,
            .cand_ids = cand_ids,
            .cand_scores = cand_scores,
        };
    }

    fn initBorrowed(
        device: *Device,
        donor: *const DFlash2FastLmHeadCache,
        min_rows: usize,
    ) MetalError!DFlash2FastLmHeadCache {
        const cap_rows = @max(@as(usize, 16), min_rows);
        const f16_rows = std.mem.alignForward(usize, @max(@as(usize, 64), cap_rows), 64);

        var lm_x_f16 = try device.allocPrivate(f16_rows * donor.cols * @sizeOf(u16));
        errdefer lm_x_f16.deinit();
        var cand_part_ids = try device.allocPrivate(cap_rows * MAX_DFLASH2_TOPK_SPLITS * FAST_LM_CAND_K * @sizeOf(u32));
        errdefer cand_part_ids.deinit();
        var cand_part_vals = try device.allocPrivate(cap_rows * MAX_DFLASH2_TOPK_SPLITS * FAST_LM_CAND_K * @sizeOf(f32));
        errdefer cand_part_vals.deinit();
        var cand_ids = try device.allocPrivate(cap_rows * FAST_LM_CAND_K * @sizeOf(u32));
        errdefer cand_ids.deinit();
        const cand_scores = try device.allocPrivate(cap_rows * FAST_LM_CAND_K * @sizeOf(f32));

        return .{
            .key_handle = donor.key_handle,
            .key_offset = donor.key_offset,
            .rows = donor.rows,
            .cols = donor.cols,
            .is_q2 = donor.is_q2,
            .w = null,
            .sb = null,
            .shared_w = donor.wBuf(),
            .shared_sb = donor.sbBuf(),
            .max_rows = cap_rows,
            .lm_x_f16 = lm_x_f16,
            .cand_part_ids = cand_part_ids,
            .cand_part_vals = cand_part_vals,
            .cand_ids = cand_ids,
            .cand_scores = cand_scores,
        };
    }

    fn ensureScratchRows(self: *DFlash2FastLmHeadCache, device: *Device, need_rows: usize) MetalError!void {
        if (need_rows <= self.max_rows) return;
        const cap_rows = @max(need_rows, self.max_rows * 2);
        const f16_rows = std.mem.alignForward(usize, @max(@as(usize, 64), cap_rows), 64);

        var new_f16 = try device.allocPrivate(f16_rows * self.cols * @sizeOf(u16));
        errdefer new_f16.deinit();
        var new_pids = try device.allocPrivate(cap_rows * MAX_DFLASH2_TOPK_SPLITS * FAST_LM_CAND_K * @sizeOf(u32));
        errdefer new_pids.deinit();
        var new_pvals = try device.allocPrivate(cap_rows * MAX_DFLASH2_TOPK_SPLITS * FAST_LM_CAND_K * @sizeOf(f32));
        errdefer new_pvals.deinit();
        var new_cids = try device.allocPrivate(cap_rows * FAST_LM_CAND_K * @sizeOf(u32));
        errdefer new_cids.deinit();
        const new_cscores = try device.allocPrivate(cap_rows * FAST_LM_CAND_K * @sizeOf(f32));

        self.cand_scores.deinit();
        self.cand_ids.deinit();
        self.cand_part_vals.deinit();
        self.cand_part_ids.deinit();
        self.lm_x_f16.deinit();

        self.lm_x_f16 = new_f16;
        self.cand_part_ids = new_pids;
        self.cand_part_vals = new_pvals;
        self.cand_ids = new_cids;
        self.cand_scores = new_cscores;
        self.max_rows = cap_rows;
    }

    fn deinit(self: *DFlash2FastLmHeadCache) void {
        self.cand_scores.deinit();
        self.cand_ids.deinit();
        self.cand_part_vals.deinit();
        self.cand_part_ids.deinit();
        self.lm_x_f16.deinit();
        if (self.sb) |*b| b.deinit();
        if (self.w) |*b| b.deinit();
    }
};

/// Persistent worker pool for parallel `finishDraftBatchSelectors` across `B=2..8` slots.
/// Heap-allocated lazily on first batched draft so its mutex/cond addresses never move.
const SelectorWorkerPool = struct {
    const MAX_HELPERS: usize = DFlash2MetalSession.MAX_BATCH_SLOTS - 1;

    allocator: std.mem.Allocator,
    mu: std.c.pthread_mutex_t = .{},
    job_cond: std.c.pthread_cond_t = .{},
    done_cond: std.c.pthread_cond_t = .{},
    threads: [MAX_HELPERS]?std.Thread = @splat(null),
    spawned: usize = 0,
    epoch: u64 = 0,
    shutdown: bool = false,
    active_workers: usize = 0,

    // Active batch job descriptor
    b_len: usize = 0,
    dl: usize = 0,
    top_k: usize = 0,
    rank: usize = 0,
    gpu_ns: u64 = 0,
    anchor_toks: []const u32 = &.{},
    all_topk_ids: []const u32 = &.{},
    all_topk_vals: []const f32 = &.{},
    all_sel_h: []const f32 = &.{},
    pred_cb: ?*const CodebookTable = null,
    succ_cb: ?*const CodebookTable = null,
    samplings: []const ?SamplingConfig = &.{},
    rngs: []const ?*SplitMix64 = &.{},
    results_out: []DFlash2DraftResult = &.{},
    next_slot: std.atomic.Value(usize) = .init(0),
    err_claimed: std.atomic.Value(bool) = .init(false),
    first_err: ?DFlash2Error = null,

    fn create(allocator: std.mem.Allocator) std.mem.Allocator.Error!*SelectorWorkerPool {
        const self = try allocator.create(SelectorWorkerPool);
        self.* = .{ .allocator = allocator };
        return self;
    }

    fn ensureSpawned(self: *SelectorWorkerPool, want_helpers: usize) void {
        const target = @min(want_helpers, MAX_HELPERS);
        while (self.spawned < target) {
            self.threads[self.spawned] = std.Thread.spawn(.{}, workerMain, .{self}) catch break;
            self.spawned += 1;
        }
    }

    fn runSlot(self: *SelectorWorkerPool, bi: usize) void {
        const tk_stride = self.dl * self.top_k;
        const sh_stride = self.dl * self.rank;
        const t0_sel = metal.profiler.hostTimeNs();
        var res = runPairwisePathSelector(
            self.allocator,
            self.anchor_toks[bi],
            self.dl,
            self.top_k,
            self.rank,
            self.all_topk_ids[bi * tk_stride ..][0..tk_stride],
            self.all_topk_vals[bi * tk_stride ..][0..tk_stride],
            self.all_sel_h[bi * sh_stride ..][0..sh_stride],
            self.pred_cb.?,
            self.succ_cb.?,
            self.samplings[bi],
            self.rngs[bi],
        ) catch |err| {
            if (!self.err_claimed.swap(true, .acq_rel)) {
                self.first_err = err;
            }
            return;
        };
        const t1_sel = metal.profiler.hostTimeNs();
        res.gpu_ns = self.gpu_ns;
        res.selector_ns = if (t1_sel >= t0_sel) t1_sel - t0_sel else 0;
        self.results_out[bi] = res;
    }

    fn stealLoop(self: *SelectorWorkerPool) void {
        while (true) {
            const bi = self.next_slot.fetchAdd(1, .monotonic);
            if (bi >= self.b_len) break;
            self.runSlot(bi);
        }
    }

    fn workerMain(self: *SelectorWorkerPool) void {
        var seen_epoch: u64 = 0;
        while (true) {
            _ = pthread_mutex_lock(&self.mu);
            while (self.epoch == seen_epoch and !self.shutdown) {
                _ = pthread_cond_wait(&self.job_cond, &self.mu);
            }
            if (self.shutdown) {
                _ = pthread_mutex_unlock(&self.mu);
                return;
            }
            seen_epoch = self.epoch;
            _ = pthread_mutex_unlock(&self.mu);

            self.stealLoop();

            _ = pthread_mutex_lock(&self.mu);
            self.active_workers -= 1;
            if (self.active_workers == 0) {
                _ = pthread_cond_signal(&self.done_cond);
            }
            _ = pthread_mutex_unlock(&self.mu);
        }
    }

    fn runBatch(
        self: *SelectorWorkerPool,
        b_len: usize,
        dl: usize,
        top_k: usize,
        rank: usize,
        gpu_ns: u64,
        anchor_toks: []const u32,
        all_topk_ids: []const u32,
        all_topk_vals: []const f32,
        all_sel_h: []const f32,
        pred_cb: *const CodebookTable,
        succ_cb: *const CodebookTable,
        samplings: []const ?SamplingConfig,
        rngs: []const ?*SplitMix64,
        results_out: []DFlash2DraftResult,
    ) DFlash2Error!void {
        self.ensureSpawned(b_len - 1);

        _ = pthread_mutex_lock(&self.mu);
        self.b_len = b_len;
        self.dl = dl;
        self.top_k = top_k;
        self.rank = rank;
        self.gpu_ns = gpu_ns;
        self.anchor_toks = anchor_toks;
        self.all_topk_ids = all_topk_ids;
        self.all_topk_vals = all_topk_vals;
        self.all_sel_h = all_sel_h;
        self.pred_cb = pred_cb;
        self.succ_cb = succ_cb;
        self.samplings = samplings;
        self.rngs = rngs;
        self.results_out = results_out;
        self.next_slot.store(0, .monotonic);
        self.err_claimed.store(false, .monotonic);
        self.first_err = null;
        self.active_workers = self.spawned;
        self.epoch += 1;
        _ = pthread_cond_broadcast(&self.job_cond);
        _ = pthread_mutex_unlock(&self.mu);

        self.stealLoop();

        _ = pthread_mutex_lock(&self.mu);
        while (self.active_workers > 0) {
            _ = pthread_cond_wait(&self.done_cond, &self.mu);
        }
        _ = pthread_mutex_unlock(&self.mu);

        if (self.first_err) |err| return err;
    }

    fn destroy(self: *SelectorWorkerPool) void {
        if (self.spawned > 0) {
            _ = pthread_mutex_lock(&self.mu);
            self.shutdown = true;
            _ = pthread_cond_broadcast(&self.job_cond);
            _ = pthread_mutex_unlock(&self.mu);
            for (0..self.spawned) |i| {
                if (self.threads[i]) |t| t.join();
                self.threads[i] = null;
            }
            self.spawned = 0;
        }
        self.allocator.destroy(self);
    }
};

pub const DFlash2SessionOptions = struct {
    /// Override KV ring capacity (defaults to `config.sliding_window`, e.g. `2048`).
    ring_cap_override: ?usize = null,
    /// Override runtime draft block size (`2..MAX_DFLASH2_BLOCK`, defaults to `config.block_size`).
    block_size_override: ?usize = null,
    /// Maximum context tokens processed per GPU chunk in `ingestTargetContext`.
    max_ctx_chunk: usize = 256,
    /// Allocate full `[B - 1, vocab_size]` logits buffer for `draftStep` with target `lm_head`.
    allocate_logits_buffer: bool = true,
    /// Store DFlash-2's KV ring & prefix checkpoint in FP16 (`null` defaults to `true` for `.i8`
    /// production sessions and `false` for strict `.f32` parity tests).
    kv_f16: ?bool = null,
    /// Opt-in Clip-MSE Affine Q4-G64 compression of DFlash-2's 5-layer I8 body + `fc`
    /// (`null` defaults to `false`: full per-row I8 body preserves higher long-chain acceptance
    /// on 27B dense, saves ~964 MiB duplicate VRAM, and runs faster on batched B=8 `M=64`).
    use_q4_body: ?bool = null,
    /// Accelerated `lm_head` path when vocab widens to medium/full (`131K`/`248K`).
    fast_lm_head_mode: FastLmHeadMode = .auto,
};

pub const DFlash2MetalSession = struct {
    pub const MAX_BATCH_SLOTS: usize = 8;

    const BatchSlotState = struct {
        kv_rings: []MetalKvRing,
        ctx_len: usize = 0,

        fn deinit(self: *BatchSlotState, allocator: std.mem.Allocator) void {
            for (self.kv_rings) |*r| r.deinit();
            if (self.kv_rings.len > 0) allocator.free(self.kv_rings);
        }
    };

    const BatchScratch = struct {
        max_slots: usize,
        max_total_b: usize,
        max_total_dl: usize,
        tok_buf: Buffer, // shared [max_total_b] u32
        x_buf: Buffer, // private [max_total_b, D] f32
        normed_buf: Buffer, // private [max_total_b, D] f32
        noise_normed_buf: Buffer, // private [max_total_dl, D] f32
        core_f16: ?Buffer, // private [align128(max_total_b), max(D, qDim, FF)] f16
        core_ff_f16: ?Buffer, // private [align128(max_total_b), FF] f16 (fused SwiGLU -> down_proj)
        core_i8: ?Buffer, // private [align128(max_total_b), max(D, qDim, FF)] i8 (batched W8A8 NAX)
        core_i8_scales: ?Buffer, // private [align128(max_total_b)] f32 (batched W8A8 NAX)
        conv_delta_buf: Buffer, // private [max_total_b, convProjOutDim] f32
        conv_pre_buf: Buffer, // private [max_total_b, D] f32
        q_buf: Buffer, // private [max_total_b, qDim] f32
        k_noise_buf: Buffer, // private [max_total_b, kvDim] f32
        v_noise_buf: Buffer, // private [max_total_b, kvDim] f32
        attn_out_buf: Buffer, // private [max_total_b, qDim] f32
        swa_partial_o: ?Buffer, // private [max_slots, MAX_DFLASH2_SWA_SPLITS, B, qDim] f32
        swa_partial_ml: ?Buffer, // private [max_slots, MAX_DFLASH2_SWA_SPLITS, B, n_heads, 2] f32
        sub_out_buf: Buffer, // private [max_total_b, D] f32
        ffn_gate_buf: Buffer, // private [max_total_b, FF] f32
        ffn_up_buf: Buffer, // private [max_total_b, FF] f32
        lm_x_rot: ?Buffer, // private [max_total_dl, D] f32
        lm_x_i8: ?Buffer, // private [align32(max_total_dl), D] i8
        lm_x_scales: ?Buffer, // private [D / 256, align32(max_total_dl)] f32
        logits_buf: ?Buffer = null, // private [logits_cap_elems] f32
        logits_cap_elems: usize = 0,
        topk_part_ids_buf: Buffer, // private [max_total_dl, MAX_DFLASH2_TOPK_SPLITS, top_k] u32
        topk_part_vals_buf: Buffer, // private [max_total_dl, MAX_DFLASH2_TOPK_SPLITS, top_k] f32
        topk_ids_buf: Buffer, // shared [max_total_dl, top_k] u32
        topk_vals_buf: Buffer, // shared [max_total_dl, top_k] f32
        sel_h_buf: Buffer, // shared [max_total_dl, selector_rank] f32

        fn init(self_sess: *const DFlash2MetalSession) DFlash2Error!BatchScratch {
            const device = self_sess.device;
            const cfg = self_sess.weights.config;
            const max_slots = MAX_BATCH_SLOTS;
            const max_total_b = max_slots * self_sess.block_size;
            const max_total_dl = max_slots * (self_sess.block_size - 1);
            const d = cfg.hidden_size;
            const ff = cfg.intermediate_size;
            const q_dim = cfg.qDim();
            const kv_dim = cfg.kvDim();
            const cproj = cfg.convProjOutDim();
            const use_nax_f16 = self_sess.weights.precision == .i8 and if (self_sess.int8_kernels) |ik| ik.hasNaxF16() else false;
            const use_nax_swa = self_sess.kv_f16 and (cfg.head_dim == 128) and self_sess.dflash2_kernels.hasNaxSdpa();

            var tok_buf = try device.allocShared(max_total_b * @sizeOf(u32));
            errdefer tok_buf.deinit();
            var x_buf = try device.allocPrivate(max_total_b * d * @sizeOf(f32));
            errdefer x_buf.deinit();
            var normed_buf = try device.allocPrivate(max_total_b * d * @sizeOf(f32));
            errdefer normed_buf.deinit();
            var noise_normed_buf = try device.allocPrivate(max_total_dl * d * @sizeOf(f32));
            errdefer noise_normed_buf.deinit();
            const core_f16_rows = std.mem.alignForward(usize, @max(@as(usize, 64), max_total_b), 128);
            var core_f16: ?Buffer = if (use_nax_f16)
                try device.allocPrivate(core_f16_rows * @max(@max(d, q_dim), ff) * @sizeOf(u16))
            else
                null;
            errdefer if (core_f16) |*b| b.deinit();
            var core_ff_f16: ?Buffer = if (use_nax_f16)
                try device.allocPrivate(core_f16_rows * ff * @sizeOf(u16))
            else
                null;
            errdefer if (core_ff_f16) |*b| b.deinit();
            const use_w8a8_batch = use_nax_f16 and self_sess.dflash2_kernels.hasNaxW8A8Batch();
            var core_i8: ?Buffer = if (use_w8a8_batch)
                try device.allocPrivate(core_f16_rows * @max(@max(d, q_dim), ff) * @sizeOf(i8))
            else
                null;
            errdefer if (core_i8) |*b| b.deinit();
            var core_i8_scales: ?Buffer = if (use_w8a8_batch)
                try device.allocPrivate(core_f16_rows * @sizeOf(f32))
            else
                null;
            errdefer if (core_i8_scales) |*b| b.deinit();
            var conv_delta_buf = try device.allocPrivate(max_total_b * cproj * @sizeOf(f32));
            errdefer conv_delta_buf.deinit();
            var conv_pre_buf = try device.allocPrivate(max_total_b * d * @sizeOf(f32));
            errdefer conv_pre_buf.deinit();
            var q_buf = try device.allocPrivate(max_total_b * q_dim * @sizeOf(f32));
            errdefer q_buf.deinit();
            var k_noise_buf = try device.allocPrivate(max_total_b * kv_dim * @sizeOf(f32));
            errdefer k_noise_buf.deinit();
            var v_noise_buf = try device.allocPrivate(max_total_b * kv_dim * @sizeOf(f32));
            errdefer v_noise_buf.deinit();
            var attn_out_buf = try device.allocPrivate(max_total_b * q_dim * @sizeOf(f32));
            errdefer attn_out_buf.deinit();
            var swa_partial_o: ?Buffer = if (use_nax_swa)
                try device.allocPrivate(max_slots * MAX_DFLASH2_SWA_SPLITS * self_sess.block_size * q_dim * @sizeOf(f32))
            else
                null;
            errdefer if (swa_partial_o) |*b| b.deinit();
            var swa_partial_ml: ?Buffer = if (use_nax_swa)
                try device.allocPrivate(max_slots * MAX_DFLASH2_SWA_SPLITS * self_sess.block_size * cfg.num_attention_heads * 2 * @sizeOf(f32))
            else
                null;
            errdefer if (swa_partial_ml) |*b| b.deinit();
            var sub_out_buf = try device.allocPrivate(max_total_b * d * @sizeOf(f32));
            errdefer sub_out_buf.deinit();
            var ffn_gate_buf = try device.allocPrivate(max_total_b * ff * @sizeOf(f32));
            errdefer ffn_gate_buf.deinit();
            var ffn_up_buf = try device.allocPrivate(max_total_b * ff * @sizeOf(f32));
            errdefer ffn_up_buf.deinit();

            const has_hint8_scratch = (d % metal.int8_kernels.w8a8_hadamard_block_size) == 0 and self_sess.int8_kernels != null;
            const padded_dl = std.mem.alignForward(usize, @max(@as(usize, 32), max_total_dl), 32);
            var lm_x_rot: ?Buffer = if (has_hint8_scratch)
                try device.allocPrivate(max_total_dl * d * @sizeOf(f32))
            else
                null;
            errdefer if (lm_x_rot) |*b| b.deinit();
            var lm_x_i8: ?Buffer = if (has_hint8_scratch and self_sess.int8_kernels.?.hasW8A8Nax())
                try device.allocPrivate(padded_dl * d * @sizeOf(i8))
            else
                null;
            errdefer if (lm_x_i8) |*b| b.deinit();
            var lm_x_scales: ?Buffer = if (has_hint8_scratch and self_sess.int8_kernels.?.hasW8A8Nax())
                try device.allocPrivate((d / metal.int8_kernels.w8a8_hadamard_block_size) * padded_dl * @sizeOf(f32))
            else
                null;
            errdefer if (lm_x_scales) |*b| b.deinit();

            var topk_part_ids_buf = try device.allocPrivate(max_total_dl * MAX_DFLASH2_TOPK_SPLITS * cfg.selector_top_k * @sizeOf(u32));
            errdefer topk_part_ids_buf.deinit();
            var topk_part_vals_buf = try device.allocPrivate(max_total_dl * MAX_DFLASH2_TOPK_SPLITS * cfg.selector_top_k * @sizeOf(f32));
            errdefer topk_part_vals_buf.deinit();
            var topk_ids_buf = try device.allocShared(max_total_dl * cfg.selector_top_k * @sizeOf(u32));
            errdefer topk_ids_buf.deinit();
            var topk_vals_buf = try device.allocShared(max_total_dl * cfg.selector_top_k * @sizeOf(f32));
            errdefer topk_vals_buf.deinit();
            const sel_h_buf = try device.allocShared(max_total_dl * cfg.selector_rank * @sizeOf(f32));

            return .{
                .max_slots = max_slots,
                .max_total_b = max_total_b,
                .max_total_dl = max_total_dl,
                .tok_buf = tok_buf,
                .x_buf = x_buf,
                .normed_buf = normed_buf,
                .noise_normed_buf = noise_normed_buf,
                .core_f16 = core_f16,
                .core_ff_f16 = core_ff_f16,
                .core_i8 = core_i8,
                .core_i8_scales = core_i8_scales,
                .conv_delta_buf = conv_delta_buf,
                .conv_pre_buf = conv_pre_buf,
                .q_buf = q_buf,
                .k_noise_buf = k_noise_buf,
                .v_noise_buf = v_noise_buf,
                .attn_out_buf = attn_out_buf,
                .swa_partial_o = swa_partial_o,
                .swa_partial_ml = swa_partial_ml,
                .sub_out_buf = sub_out_buf,
                .ffn_gate_buf = ffn_gate_buf,
                .ffn_up_buf = ffn_up_buf,
                .lm_x_rot = lm_x_rot,
                .lm_x_i8 = lm_x_i8,
                .lm_x_scales = lm_x_scales,
                .topk_part_ids_buf = topk_part_ids_buf,
                .topk_part_vals_buf = topk_part_vals_buf,
                .topk_ids_buf = topk_ids_buf,
                .topk_vals_buf = topk_vals_buf,
                .sel_h_buf = sel_h_buf,
            };
        }

        fn ensureLogitsElems(self: *BatchScratch, device: *Device, need_elems: usize) MetalError!void {
            if (need_elems <= self.logits_cap_elems and self.logits_buf != null) return;
            const cap = @max(need_elems, self.logits_cap_elems * 2);
            const new_buf = try device.allocPrivate(cap * @sizeOf(f32));
            if (self.logits_buf) |*old| old.deinit();
            self.logits_buf = new_buf;
            self.logits_cap_elems = cap;
        }

        fn deinit(self: *BatchScratch) void {
            self.sel_h_buf.deinit();
            self.topk_vals_buf.deinit();
            self.topk_ids_buf.deinit();
            self.topk_part_vals_buf.deinit();
            self.topk_part_ids_buf.deinit();
            if (self.logits_buf) |*b| b.deinit();
            if (self.lm_x_scales) |*b| b.deinit();
            if (self.lm_x_i8) |*b| b.deinit();
            if (self.lm_x_rot) |*b| b.deinit();
            self.ffn_up_buf.deinit();
            self.ffn_gate_buf.deinit();
            self.sub_out_buf.deinit();
            if (self.swa_partial_ml) |*b| b.deinit();
            if (self.swa_partial_o) |*b| b.deinit();
            self.attn_out_buf.deinit();
            self.v_noise_buf.deinit();
            self.k_noise_buf.deinit();
            self.q_buf.deinit();
            self.conv_pre_buf.deinit();
            self.conv_delta_buf.deinit();
            if (self.core_i8_scales) |*b| b.deinit();
            if (self.core_i8) |*b| b.deinit();
            if (self.core_ff_f16) |*b| b.deinit();
            if (self.core_f16) |*b| b.deinit();
            self.noise_normed_buf.deinit();
            self.normed_buf.deinit();
            self.x_buf.deinit();
            self.tok_buf.deinit();
        }
    };
    allocator: std.mem.Allocator,
    device: *Device,
    photon_kernels: *const PhotonKernelLib,
    qwen38_kernels: *const Qwen38KernelLib,
    int8_kernels: ?*const Int8KernelLib,
    dflash2_kernels: *const DFlash2KernelLib,
    weights: *const DFlash2MetalWeights,
    block_size: usize,
    ring_cap: usize,
    max_ctx_chunk: usize,
    kv_f16: bool,
    ctx_len: usize = 0,
    stashed_tap_count: usize = 0,
    in_flight_stash_cmd: ?metal.CommandBuffer = null,
    undo_base_ctx_len: ?usize = null,
    undo_count: usize = 0,
    draft_vocab_window: DFlash2DraftVocabWindow = .full,
    prefix_checkpoints: [MAX_DFLASH2_PREFIX_CHECKPOINTS]DFlash2PrefixCheckpoint = @splat(.{}),

    kv_rings: []MetalKvRing,

    // Context ingestion scratch (for up to `max_ctx_chunk` tokens)
    ctx_taps_buf: Buffer, // shared [max_ctx_chunk, fcInDim] f32
    ctx_taps_f16: ?Buffer, // private [max_ctx_chunk, fcInDim] f16 (NAX W8A16)
    ctx_proj_buf: Buffer, // private [max_ctx_chunk, D] f32
    ctx_norm_buf: Buffer, // private [max_ctx_chunk, D] f32
    ctx_norm_f16: ?Buffer, // private [max_ctx_chunk, D] f16 (NAX W8A16)
    ctx_k_buf: Buffer, // private [max_ctx_chunk, kvDim] f32
    ctx_v_buf: Buffer, // private [max_ctx_chunk, kvDim] f32

    // Draft block B = block_size scratch (shared for small I/O, private for intermediates)
    tok_buf: Buffer, // shared [B] u32
    x_buf: Buffer, // shared [B, D] f32 (also allows direct pre-embedded smoke forward)
    normed_buf: Buffer, // shared [B, D] f32 (final_hidden readable after forward)
    core_f16: ?Buffer, // private [max(16, B), max(D, qDim, FF)] f16 (static-slice NAX W8A16)
    core_ff_f16: ?Buffer, // private [max(16, B), FF] f16 (fused SwiGLU -> down_proj NAX W8A16)
    conv_delta_buf: Buffer, // private [B, convProjOutDim] f32
    conv_pre_buf: Buffer, // private [B, D] f32
    q_buf: Buffer, // private [B, qDim] f32
    k_noise_buf: Buffer, // private [B, kvDim] f32
    v_noise_buf: Buffer, // private [B, kvDim] f32
    attn_out_buf: Buffer, // private [B, qDim] f32
    swa_partial_o: ?Buffer, // private [MAX_DFLASH2_SWA_SPLITS, B, qDim] f32 (NAX Split-KV)
    swa_partial_ml: ?Buffer, // private [MAX_DFLASH2_SWA_SPLITS, B, n_heads, 2] f32 (NAX Split-KV)
    sub_out_buf: Buffer, // private [B, D] f32
    ffn_gate_buf: Buffer, // private [B, FF] f32
    ffn_up_buf: Buffer, // private [B, FF] f32
    logits_buf: ?Buffer, // shared [B - 1, vocab_size] f32 (optional)
    lm_x_rot: ?Buffer, // private [B - 1, D] f32 (pre-rotated HINT8 lm_head scratch)
    lm_x_i8: ?Buffer, // private [align16(B - 1), D] i8 (W8A8 NAX HINT8 lm_head scratch)
    lm_x_scales: ?Buffer, // private [D / 256, align16(B - 1)] f32
    topk_part_ids_buf: Buffer, // private [B - 1, MAX_DFLASH2_TOPK_SPLITS, top_k] u32
    topk_part_vals_buf: Buffer, // private [B - 1, MAX_DFLASH2_TOPK_SPLITS, top_k] f32
    topk_ids_buf: Buffer, // shared [B - 1, top_k] u32
    topk_vals_buf: Buffer, // shared [B - 1, top_k] f32
    sel_h_buf: Buffer, // shared [B - 1, selector_rank] f32

    // Lazy multi-slot batch pool (zero VRAM and zero overhead during single-stream serving)
    batch_slots: [MAX_BATCH_SLOTS]?BatchSlotState = @splat(null),
    batch_scratch: ?BatchScratch = null,

    // Lazy Q4-G64 body, fast compressed lm_head cache, and parallel batched selector worker pool
    use_q4_body: bool = false,
    fast_lm_head_mode: FastLmHeadMode = .auto,
    q4_body: ?DFlash2Q4Body = null,
    fast_lm_head: ?DFlash2FastLmHeadCache = null,
    selector_pool: ?*SelectorWorkerPool = null,

    pub fn init(
        allocator: std.mem.Allocator,
        device: *Device,
        photon_kernels: *const PhotonKernelLib,
        qwen38_kernels: *const Qwen38KernelLib,
        int8_kernels: ?*const Int8KernelLib,
        dflash2_kernels: *const DFlash2KernelLib,
        weights: *const DFlash2MetalWeights,
        opts: DFlash2SessionOptions,
    ) DFlash2Error!DFlash2MetalSession {
        const cfg = weights.config;
        try cfg.validate();

        const b = opts.block_size_override orelse cfg.block_size;
        if (b < 2 or b > MAX_DFLASH2_BLOCK) return error.InvalidBlockSize;
        const ring_cap = opts.ring_cap_override orelse cfg.sliding_window;
        if (ring_cap < b) return error.InvalidConfig;
        const max_ctx_chunk: usize = @min(@max(opts.max_ctx_chunk, b), ring_cap);

        const d = cfg.hidden_size;
        const ff = cfg.intermediate_size;
        const q_dim = cfg.qDim();
        const kv_dim = cfg.kvDim();
        const cproj = cfg.convProjOutDim();
        const dl = b - 1;

        const kv_f16 = opts.kv_f16 orelse (weights.precision != .f32);
        const kv_elem_bytes: usize = if (kv_f16) @sizeOf(u16) else @sizeOf(f32);

        const kv_rings = try allocator.alloc(MetalKvRing, cfg.num_hidden_layers);
        var built: usize = 0;
        errdefer {
            for (kv_rings[0..built]) |*r| r.deinit();
            allocator.free(kv_rings);
        }
        for (0..cfg.num_hidden_layers) |li| {
            kv_rings[li] = try MetalKvRing.init(device, ring_cap, kv_dim, b, kv_elem_bytes);
            built += 1;
        }

        const use_nax_f16 = weights.precision == .i8 and if (int8_kernels) |ik| ik.hasNaxF16() else false;

        const ctx_f16_rows = std.mem.alignForward(usize, @max(@as(usize, 64), max_ctx_chunk), 64);
        var ctx_taps_buf = try device.allocShared(max_ctx_chunk * cfg.fcInDim() * @sizeOf(f32));
        errdefer ctx_taps_buf.deinit();
        var ctx_taps_f16: ?Buffer = if (use_nax_f16)
            try device.allocPrivate(ctx_f16_rows * cfg.fcInDim() * @sizeOf(u16))
        else
            null;
        errdefer if (ctx_taps_f16) |*buf| buf.deinit();
        var ctx_proj_buf = try device.allocPrivate(max_ctx_chunk * d * @sizeOf(f32));
        errdefer ctx_proj_buf.deinit();
        var ctx_norm_buf = try device.allocPrivate(max_ctx_chunk * d * @sizeOf(f32));
        errdefer ctx_norm_buf.deinit();
        var ctx_norm_f16: ?Buffer = if (use_nax_f16)
            try device.allocPrivate(ctx_f16_rows * d * @sizeOf(u16))
        else
            null;
        errdefer if (ctx_norm_f16) |*buf| buf.deinit();
        var ctx_k_buf = try device.allocPrivate(cfg.num_hidden_layers * max_ctx_chunk * kv_dim * @sizeOf(f32));
        errdefer ctx_k_buf.deinit();
        var ctx_v_buf = try device.allocPrivate(cfg.num_hidden_layers * max_ctx_chunk * kv_dim * @sizeOf(f32));
        errdefer ctx_v_buf.deinit();

        var tok_buf = try device.allocShared(b * @sizeOf(u32));
        errdefer tok_buf.deinit();
        {
            const tok_init = try tok_buf.asSliceMut(u32);
            tok_init[0] = 0;
            for (1..b) |t| tok_init[t] = cfg.mask_token_id;
        }
        var x_buf = try device.allocShared(b * d * @sizeOf(f32));
        errdefer x_buf.deinit();
        var normed_buf = try device.allocShared(b * d * @sizeOf(f32));
        errdefer normed_buf.deinit();
        const core_f16_rows = @max(@as(usize, 16), b);
        var core_f16: ?Buffer = if (use_nax_f16)
            try device.allocPrivate(core_f16_rows * @max(@max(d, q_dim), ff) * @sizeOf(u16))
        else
            null;
        errdefer if (core_f16) |*buf| buf.deinit();
        var core_ff_f16: ?Buffer = if (use_nax_f16)
            try device.allocPrivate(core_f16_rows * ff * @sizeOf(u16))
        else
            null;
        errdefer if (core_ff_f16) |*buf| buf.deinit();
        var conv_delta_buf = try device.allocPrivate(b * cproj * @sizeOf(f32));
        errdefer conv_delta_buf.deinit();
        var conv_pre_buf = try device.allocPrivate(b * d * @sizeOf(f32));
        errdefer conv_pre_buf.deinit();
        var q_buf = try device.allocPrivate(b * q_dim * @sizeOf(f32));
        errdefer q_buf.deinit();
        var k_noise_buf = try device.allocPrivate(b * kv_dim * @sizeOf(f32));
        errdefer k_noise_buf.deinit();
        var v_noise_buf = try device.allocPrivate(b * kv_dim * @sizeOf(f32));
        errdefer v_noise_buf.deinit();
        var attn_out_buf = try device.allocPrivate(b * q_dim * @sizeOf(f32));
        errdefer attn_out_buf.deinit();
        const use_nax_swa = kv_f16 and (cfg.head_dim == 128) and dflash2_kernels.hasNaxSdpa();
        var swa_partial_o: ?Buffer = if (use_nax_swa)
            try device.allocPrivate(MAX_DFLASH2_SWA_SPLITS * b * q_dim * @sizeOf(f32))
        else
            null;
        errdefer if (swa_partial_o) |*buf| buf.deinit();
        var swa_partial_ml: ?Buffer = if (use_nax_swa)
            try device.allocPrivate(MAX_DFLASH2_SWA_SPLITS * b * cfg.num_attention_heads * 2 * @sizeOf(f32))
        else
            null;
        errdefer if (swa_partial_ml) |*buf| buf.deinit();
        var sub_out_buf = try device.allocPrivate(b * d * @sizeOf(f32));
        errdefer sub_out_buf.deinit();
        var ffn_gate_buf = try device.allocPrivate(b * ff * @sizeOf(f32));
        errdefer ffn_gate_buf.deinit();
        var ffn_up_buf = try device.allocPrivate(b * ff * @sizeOf(f32));
        errdefer ffn_up_buf.deinit();

        var logits_buf: ?Buffer = if (opts.allocate_logits_buffer)
            try device.allocShared(dl * cfg.vocab_size * @sizeOf(f32))
        else
            null;
        errdefer if (logits_buf) |*lb| lb.deinit();

        const has_hint8_scratch = opts.allocate_logits_buffer and
            (d % metal.int8_kernels.w8a8_hadamard_block_size) == 0 and
            int8_kernels != null;
        const padded_dl = std.mem.alignForward(usize, dl, 16);
        var lm_x_rot: ?Buffer = if (has_hint8_scratch)
            try device.allocPrivate(dl * d * @sizeOf(f32))
        else
            null;
        errdefer if (lm_x_rot) |*buf| buf.deinit();
        var lm_x_i8: ?Buffer = if (has_hint8_scratch and int8_kernels.?.hasW8A8Nax())
            try device.allocPrivate(padded_dl * d * @sizeOf(i8))
        else
            null;
        errdefer if (lm_x_i8) |*buf| buf.deinit();
        var lm_x_scales: ?Buffer = if (has_hint8_scratch and int8_kernels.?.hasW8A8Nax())
            try device.allocPrivate((d / metal.int8_kernels.w8a8_hadamard_block_size) * padded_dl * @sizeOf(f32))
        else
            null;
        errdefer if (lm_x_scales) |*buf| buf.deinit();

        var topk_part_ids_buf = try device.allocPrivate(dl * MAX_DFLASH2_TOPK_SPLITS * cfg.selector_top_k * @sizeOf(u32));
        errdefer topk_part_ids_buf.deinit();
        var topk_part_vals_buf = try device.allocPrivate(dl * MAX_DFLASH2_TOPK_SPLITS * cfg.selector_top_k * @sizeOf(f32));
        errdefer topk_part_vals_buf.deinit();
        var topk_ids_buf = try device.allocShared(dl * cfg.selector_top_k * @sizeOf(u32));
        errdefer topk_ids_buf.deinit();
        var topk_vals_buf = try device.allocShared(dl * cfg.selector_top_k * @sizeOf(f32));
        errdefer topk_vals_buf.deinit();
        const sel_h_buf = try device.allocShared(dl * cfg.selector_rank * @sizeOf(f32));

        const q4_dims_ok = weights.precision == .i8 and
            dflash2_kernels.hasNaxQ4M16() and
            (d % 64) == 0 and
            (ff % 64) == 0 and
            (q_dim % 64) == 0 and
            (kv_dim % 64) == 0;
        const use_q4_body = if (opts.use_q4_body) |explicit|
            (explicit and q4_dims_ok)
        else
            false;

        return .{
            .allocator = allocator,
            .device = device,
            .photon_kernels = photon_kernels,
            .qwen38_kernels = qwen38_kernels,
            .int8_kernels = int8_kernels,
            .dflash2_kernels = dflash2_kernels,
            .weights = weights,
            .block_size = b,
            .ring_cap = ring_cap,
            .max_ctx_chunk = max_ctx_chunk,
            .kv_f16 = kv_f16,
            .kv_rings = kv_rings,
            .ctx_taps_buf = ctx_taps_buf,
            .ctx_taps_f16 = ctx_taps_f16,
            .ctx_proj_buf = ctx_proj_buf,
            .ctx_norm_buf = ctx_norm_buf,
            .ctx_norm_f16 = ctx_norm_f16,
            .ctx_k_buf = ctx_k_buf,
            .ctx_v_buf = ctx_v_buf,
            .tok_buf = tok_buf,
            .x_buf = x_buf,
            .normed_buf = normed_buf,
            .core_f16 = core_f16,
            .core_ff_f16 = core_ff_f16,
            .conv_delta_buf = conv_delta_buf,
            .conv_pre_buf = conv_pre_buf,
            .q_buf = q_buf,
            .k_noise_buf = k_noise_buf,
            .v_noise_buf = v_noise_buf,
            .attn_out_buf = attn_out_buf,
            .swa_partial_o = swa_partial_o,
            .swa_partial_ml = swa_partial_ml,
            .sub_out_buf = sub_out_buf,
            .ffn_gate_buf = ffn_gate_buf,
            .ffn_up_buf = ffn_up_buf,
            .logits_buf = logits_buf,
            .lm_x_rot = lm_x_rot,
            .lm_x_i8 = lm_x_i8,
            .lm_x_scales = lm_x_scales,
            .topk_part_ids_buf = topk_part_ids_buf,
            .topk_part_vals_buf = topk_part_vals_buf,
            .topk_ids_buf = topk_ids_buf,
            .topk_vals_buf = topk_vals_buf,
            .sel_h_buf = sel_h_buf,
            .use_q4_body = use_q4_body,
            .fast_lm_head_mode = opts.fast_lm_head_mode,
        };
    }

    pub fn deinit(self: *DFlash2MetalSession) void {
        self.waitInFlightStash() catch {};
        if (self.selector_pool) |pool| {
            pool.destroy();
            self.selector_pool = null;
        }
        if (self.fast_lm_head) |*flm| {
            flm.deinit();
            self.fast_lm_head = null;
        }
        if (self.q4_body) |*q4| {
            q4.deinit();
            self.q4_body = null;
        }
        if (self.batch_scratch) |*bs| bs.deinit();
        for (&self.batch_slots) |*slot| {
            if (slot.*) |*sl| sl.deinit(self.allocator);
            slot.* = null;
        }
        self.sel_h_buf.deinit();
        self.topk_vals_buf.deinit();
        self.topk_ids_buf.deinit();
        self.topk_part_vals_buf.deinit();
        self.topk_part_ids_buf.deinit();
        if (self.lm_x_scales) |*b| b.deinit();
        if (self.lm_x_i8) |*b| b.deinit();
        if (self.lm_x_rot) |*b| b.deinit();
        if (self.logits_buf) |*lb| lb.deinit();
        self.ffn_up_buf.deinit();
        self.ffn_gate_buf.deinit();
        self.sub_out_buf.deinit();
        if (self.swa_partial_ml) |*buf| buf.deinit();
        if (self.swa_partial_o) |*buf| buf.deinit();
        self.attn_out_buf.deinit();
        self.v_noise_buf.deinit();
        self.k_noise_buf.deinit();
        self.q_buf.deinit();
        self.conv_pre_buf.deinit();
        self.conv_delta_buf.deinit();
        if (self.core_ff_f16) |*buf| buf.deinit();
        if (self.core_f16) |*buf| buf.deinit();
        self.normed_buf.deinit();
        self.x_buf.deinit();
        self.tok_buf.deinit();
        self.ctx_v_buf.deinit();
        self.ctx_k_buf.deinit();
        if (self.ctx_norm_f16) |*buf| buf.deinit();
        self.ctx_norm_buf.deinit();
        self.ctx_proj_buf.deinit();
        if (self.ctx_taps_f16) |*buf| buf.deinit();
        self.ctx_taps_buf.deinit();
        for (self.kv_rings) |*r| r.deinit();
        self.allocator.free(self.kv_rings);
    }

    /// Resets live streaming context (`ctx_len`, stashed taps, undo state, vocab window)
    /// WITHOUT invalidating saved `prefix_checkpoints[0..MAX_DFLASH2_PREFIX_CHECKPOINTS]`.
    pub fn resetLiveContext(self: *DFlash2MetalSession) void {
        self.waitInFlightStash() catch {};
        self.ctx_len = 0;
        self.stashed_tap_count = 0;
        self.undo_base_ctx_len = null;
        self.undo_count = 0;
        self.draft_vocab_window = .full;
    }

    pub fn reset(self: *DFlash2MetalSession) void {
        self.resetLiveContext();
        for (&self.prefix_checkpoints) |*ckpt| {
            ckpt.valid = false;
            ckpt.saved_ctx_len = 0;
        }
    }

    pub fn setDraftVocabWindow(self: *DFlash2MetalSession, window: DFlash2DraftVocabWindow) void {
        self.draft_vocab_window = window;
    }

    pub fn prefixCheckpointPos(self: *const DFlash2MetalSession) ?usize {
        return self.prefixCheckpointPosAt(0);
    }

    pub fn prefixCheckpointPosAt(self: *const DFlash2MetalSession, slot: usize) ?usize {
        if (slot >= MAX_DFLASH2_PREFIX_CHECKPOINTS) return null;
        if (!self.prefix_checkpoints[slot].valid) return null;
        return self.prefix_checkpoints[slot].saved_ctx_len;
    }

    pub fn savePrefixCheckpoint(self: *DFlash2MetalSession) MetalError!bool {
        return self.savePrefixCheckpointAt(0);
    }

    /// Lazily allocates private backup rings for `slot` (40 MiB in FP16 at 5L x 2048 x 1024)
    /// and blits all layers' live KV rings in ONE GPU command buffer (`< 0.15 ms`).
    pub fn savePrefixCheckpointAt(self: *DFlash2MetalSession, slot: usize) MetalError!bool {
        if (slot >= MAX_DFLASH2_PREFIX_CHECKPOINTS) return false;
        self.prefix_checkpoints[slot].valid = false;
        self.prefix_checkpoints[slot].saved_ctx_len = 0;
        if (self.ctx_len == 0) {
            return false;
        }
        const kv_dim = self.weights.config.kvDim();
        const elem_bytes: usize = if (self.kv_f16) @sizeOf(u16) else @sizeOf(f32);
        const ring_bytes: u64 = @intCast(self.ring_cap * kv_dim * elem_bytes);
        const copy_slots = @min(self.ctx_len, self.ring_cap);
        const copy_bytes: u64 = @intCast(copy_slots * kv_dim * elem_bytes);

        for (self.kv_rings) |*ring| {
            if (ring.k_ckpts[slot] == null) {
                ring.k_ckpts[slot] = try self.device.allocPrivateTransient(ring_bytes);
            }
            if (ring.v_ckpts[slot] == null) {
                ring.v_ckpts[slot] = try self.device.allocPrivateTransient(ring_bytes);
            }
        }

        var cmd = try self.device.beginCommandBuffer();
        defer cmd.deinit();
        {
            var blit = try cmd.beginBlitEncoder();
            errdefer blit.end();
            for (self.kv_rings) |*ring| {
                try blit.copy(&ring.k_ring, 0, &ring.k_ckpts[slot].?, 0, copy_bytes);
                try blit.copy(&ring.v_ring, 0, &ring.v_ckpts[slot].?, 0, copy_bytes);
            }
            blit.end();
        }
        _ = try cmd.commitAndWait(null, "dflash2_save_prefix_ckpt");

        self.prefix_checkpoints[slot].saved_ctx_len = self.ctx_len;
        self.prefix_checkpoints[slot].valid = true;
        return true;
    }

    pub fn restorePrefixCheckpoint(self: *DFlash2MetalSession) DFlash2Error!void {
        return self.restorePrefixCheckpointAt(0);
    }

    /// Blits saved KV rings from `slot` back to live rings in ONE GPU command buffer (`< 0.15 ms`),
    /// restoring `self.ctx_len = saved_ctx_len` and clearing any pending undo state.
    pub fn restorePrefixCheckpointAt(self: *DFlash2MetalSession, slot: usize) DFlash2Error!void {
        if (slot >= MAX_DFLASH2_PREFIX_CHECKPOINTS) return error.InvalidConfig;
        if (!self.prefix_checkpoints[slot].valid or self.prefix_checkpoints[slot].saved_ctx_len == 0) {
            return error.InvalidConfig;
        }
        const saved_len = self.prefix_checkpoints[slot].saved_ctx_len;
        const kv_dim = self.weights.config.kvDim();
        const elem_bytes: usize = if (self.kv_f16) @sizeOf(u16) else @sizeOf(f32);
        const copy_slots = @min(saved_len, self.ring_cap);
        const copy_bytes: u64 = @intCast(copy_slots * kv_dim * elem_bytes);

        var cmd = try self.device.beginCommandBuffer();
        defer cmd.deinit();
        {
            var blit = try cmd.beginBlitEncoder();
            errdefer blit.end();
            for (self.kv_rings) |*ring| {
                const kc = &(ring.k_ckpts[slot] orelse return error.InvalidConfig);
                const vc = &(ring.v_ckpts[slot] orelse return error.InvalidConfig);
                try blit.copy(kc, 0, &ring.k_ring, 0, copy_bytes);
                try blit.copy(vc, 0, &ring.v_ring, 0, copy_bytes);
            }
            blit.end();
        }
        _ = try cmd.commitAndWait(null, "dflash2_restore_prefix_ckpt");

        self.ctx_len = saved_len;
        self.stashed_tap_count = 0;
        self.undo_base_ctx_len = null;
        self.undo_count = 0;
    }

    fn waitInFlightStash(self: *DFlash2MetalSession) MetalError!void {
        if (self.in_flight_stash_cmd) |*cmd| {
            defer {
                cmd.deinit();
                self.in_flight_stash_cmd = null;
            }
            _ = try cmd.wait(null, "dflash2_stash_taps");
        }
    }

    pub fn freePrefixCheckpointAt(self: *DFlash2MetalSession, slot: usize) void {
        if (slot >= MAX_DFLASH2_PREFIX_CHECKPOINTS) return;
        for (self.kv_rings) |*ring| {
            if (ring.k_ckpts[slot]) |*b| {
                b.deinit();
                ring.k_ckpts[slot] = null;
            }
            if (ring.v_ckpts[slot]) |*b| {
                b.deinit();
                ring.v_ckpts[slot] = null;
            }
        }
        self.prefix_checkpoints[slot].valid = false;
        self.prefix_checkpoints[slot].saved_ctx_len = 0;
    }

    /// Ensures checkpoint backup rings for `slot` are allocated and encodes KV ring copy blits
    /// onto a caller-owned `BlitEncoder` so target + DFlash-2 saves can share ONE command buffer.
    pub fn encodeSavePrefixCheckpointAt(
        self: *DFlash2MetalSession,
        slot: usize,
        blit: *metal.BlitEncoder,
    ) MetalError!bool {
        if (slot >= MAX_DFLASH2_PREFIX_CHECKPOINTS) return false;
        self.prefix_checkpoints[slot].valid = false;
        self.prefix_checkpoints[slot].saved_ctx_len = 0;
        if (self.ctx_len == 0) return false;
        const kv_dim = self.weights.config.kvDim();
        const elem_bytes: usize = if (self.kv_f16) @sizeOf(u16) else @sizeOf(f32);
        const ring_bytes: u64 = @intCast(self.ring_cap * kv_dim * elem_bytes);
        const copy_slots = @min(self.ctx_len, self.ring_cap);
        const copy_bytes: u64 = @intCast(copy_slots * kv_dim * elem_bytes);

        for (self.kv_rings) |*ring| {
            if (ring.k_ckpts[slot] == null) {
                ring.k_ckpts[slot] = try self.device.allocPrivateTransient(ring_bytes);
            }
            if (ring.v_ckpts[slot] == null) {
                ring.v_ckpts[slot] = try self.device.allocPrivateTransient(ring_bytes);
            }
        }
        for (self.kv_rings) |*ring| {
            try blit.copy(&ring.k_ring, 0, &ring.k_ckpts[slot].?, 0, copy_bytes);
            try blit.copy(&ring.v_ring, 0, &ring.v_ckpts[slot].?, 0, copy_bytes);
        }
        return true;
    }

    pub fn finishSavePrefixCheckpointAt(self: *DFlash2MetalSession, slot: usize) void {
        if (slot >= MAX_DFLASH2_PREFIX_CHECKPOINTS) return;
        self.prefix_checkpoints[slot].saved_ctx_len = self.ctx_len;
        self.prefix_checkpoints[slot].valid = true;
    }

    /// Encodes KV ring restore blits from `slot` onto a caller-owned `BlitEncoder` so target +
    /// DFlash-2 restores can share ONE command buffer.
    pub fn encodeRestorePrefixCheckpointAt(
        self: *DFlash2MetalSession,
        slot: usize,
        blit: *metal.BlitEncoder,
    ) DFlash2Error!void {
        if (slot >= MAX_DFLASH2_PREFIX_CHECKPOINTS) return error.InvalidConfig;
        if (!self.prefix_checkpoints[slot].valid or self.prefix_checkpoints[slot].saved_ctx_len == 0) {
            return error.InvalidConfig;
        }
        const saved_len = self.prefix_checkpoints[slot].saved_ctx_len;
        const kv_dim = self.weights.config.kvDim();
        const elem_bytes: usize = if (self.kv_f16) @sizeOf(u16) else @sizeOf(f32);
        const copy_slots = @min(saved_len, self.ring_cap);
        const copy_bytes: u64 = @intCast(copy_slots * kv_dim * elem_bytes);

        for (self.kv_rings) |*ring| {
            const kc = &(ring.k_ckpts[slot] orelse return error.InvalidConfig);
            const vc = &(ring.v_ckpts[slot] orelse return error.InvalidConfig);
            try blit.copy(kc, 0, &ring.k_ring, 0, copy_bytes);
            try blit.copy(vc, 0, &ring.v_ring, 0, copy_bytes);
        }
    }

    pub fn finishRestorePrefixCheckpointAt(self: *DFlash2MetalSession, slot: usize) void {
        if (slot >= MAX_DFLASH2_PREFIX_CHECKPOINTS) return;
        self.waitInFlightStash() catch {};
        self.ctx_len = self.prefix_checkpoints[slot].saved_ctx_len;
        self.stashed_tap_count = 0;
        self.undo_base_ctx_len = null;
        self.undo_count = 0;
    }

    /// Stashes `count` device-resident tapped target hidden rows into `ctx_taps_buf` via an
    /// asynchronous GPU blit (zero CPU wait!) so Suffix hits and skipped `M=1` steps defer
    /// DFlash-2 KV ring ingestion until DFlash-2 actually runs.
    pub fn stashTargetContextGpu(
        self: *DFlash2MetalSession,
        taps_slice: BufferSlice,
        count: usize,
    ) DFlash2Error!void {
        if (count == 0) return;
        const cfg = self.weights.config;
        const row_bytes: u64 = @intCast(cfg.fcInDim() * @sizeOf(f32));
        if (count > self.max_ctx_chunk or count > self.ring_cap) {
            try self.flushStashedTargetContextGpu();
            try self.ingestTargetContextGpu(taps_slice, count, false);
            return;
        }
        if (self.stashed_tap_count + count > self.max_ctx_chunk or self.stashed_tap_count + count > self.ring_cap) {
            try self.flushStashedTargetContextGpu();
        }
        // Release any prior in-flight stash slot (already completed by the preceding target verify CB).
        try self.waitInFlightStash();
        const dst_off: u64 = @as(u64, @intCast(self.stashed_tap_count)) * row_bytes;
        const copy_bytes: u64 = @as(u64, @intCast(count)) * row_bytes;
        var cmd = try self.device.beginCommandBuffer();
        errdefer cmd.deinit();
        try cmd.encodeBlitCopy(taps_slice.buffer, taps_slice.offset, &self.ctx_taps_buf, dst_off, copy_bytes);
        try cmd.commit();
        self.in_flight_stash_cmd = cmd;
        self.stashed_tap_count += count;
    }

    /// Ingests any stashed target hidden rows into DFlash-2's KV rings in chronological order.
    pub fn flushStashedTargetContextGpu(self: *DFlash2MetalSession) DFlash2Error!void {
        if (self.stashed_tap_count == 0) {
            try self.waitInFlightStash();
            return;
        }
        const n = self.stashed_tap_count;
        self.stashed_tap_count = 0;
        errdefer self.stashed_tap_count = n;
        try self.ingestTargetContextGpu(BufferSlice.whole(&self.ctx_taps_buf), n, false);
        try self.waitInFlightStash();
    }

    /// Advances `ctx_len` past tokens that will be overwritten before the sliding window ends
    /// (used for `prompt.len > ring_cap` prefill so earlier tokens skip tap ingestion cleanly).
    pub fn advanceContextLen(self: *DFlash2MetalSession, skip: usize) void {
        if (skip == 0) return;
        self.ctx_len += skip;
        self.undo_base_ctx_len = null;
        self.undo_count = 0;
    }

    pub fn draftLen(self: *const DFlash2MetalSession) usize {
        return self.block_size - 1;
    }

    /// Ingests host-side tapped target hidden states `[count, num_taps * D]` into the 5-layer GPU KV ring.
    pub fn ingestTargetContextHost(
        self: *DFlash2MetalSession,
        tapped_hidden: []const f32,
        count: usize,
        save_undo: bool,
    ) DFlash2Error!void {
        if (count == 0) return;
        const cfg = self.weights.config;
        const fc_in = cfg.fcInDim();
        if (tapped_hidden.len != count * fc_in) return error.InvalidShape;
        if (save_undo and (count > self.block_size or count > self.ring_cap)) return error.InvalidBlockSize;

        // When not saving undo and count > ring_cap, earlier tokens would be completely overwritten
        // before the sliding window ends; advance ctx_len directly and ingest only the live tail.
        var offset: usize = 0;
        if (!save_undo and count > self.ring_cap) {
            const skip = count - self.ring_cap;
            self.ctx_len += skip;
            self.undo_base_ctx_len = null;
            self.undo_count = 0;
            offset = skip;
        }
        const step_cap: usize = @min(self.max_ctx_chunk, self.ring_cap);
        try self.waitInFlightStash();
        while (offset < count) {
            const take: usize = @min(step_cap, count - offset);
            const dst = try self.ctx_taps_buf.asSliceMut(f32);
            @memcpy(dst[0 .. take * fc_in], tapped_hidden[offset * fc_in .. (offset + take) * fc_in]);
            try self.ingestTargetContextGpu(BufferSlice.whole(&self.ctx_taps_buf), take, save_undo and offset == 0);
            offset += take;
        }
    }

    /// Ingests device-resident tapped target hidden states `[count, num_taps * D]` into the 5-layer KV ring.
    /// Automatically chunks across `min(max_ctx_chunk, ring_cap)` when `save_undo == false` (and skips
    /// evicted prefix rows when `count > ring_cap`) so full prefill chunks ingest in zero-copy GPU passes!
    /// Lazily compresses DFlash-2's 5-layer per-row I8 body + `fc` + `selector_hidden_proj`
    /// to Clip-MSE Affine Q4-G64 on GPU in one CommandBuffer (`~1.8 GB -> ~1.0 GB`).
    pub fn prewarmQ4(self: *DFlash2MetalSession) DFlash2Error!void {
        try self.ensureQ4Body();
    }

    /// Pre-builds the Q2/Q4 fast `lm_head` rescore cache off Request 1's critical path
    /// so compact/medium/full draft tiers hit pre-quantized GPU weights immediately.
    pub fn prewarmFastLmHead(self: *DFlash2MetalSession, target_shared: TargetSharedRef) MetalError!void {
        const cfg = self.weights.config;
        const d = cfg.hidden_size;
        const full_range = resolveDraftVocabRange(cfg.vocab_size, cfg.selector_top_k, d, target_shared, .full);
        const min_rows = @max(@as(usize, 16), cfg.block_size);
        try self.ensureFastLmHead(target_shared, full_range, min_rows, self.lm_x_rot != null);
    }

    /// Borrows `donor`'s prewarmed read-only Q2/Q4 `lm_head` weight buffers (`w` + `sb`) with zero
    /// duplicate weight VRAM and zero quantization stall, allocating only tiny per-session scratch.
    /// Caller must ensure `donor` outlives `self` (e.g. `guest_df_session` destroyed before `df_session`).
    pub fn shareFastLmHeadFrom(self: *DFlash2MetalSession, donor: *const DFlash2MetalSession) MetalError!bool {
        const donor_flm = &(donor.fast_lm_head orelse return false);
        const min_rows = @max(@as(usize, 16), self.block_size);
        if (self.fast_lm_head) |*cur| {
            if (cur.matches(donor_flm.key_handle, donor_flm.key_offset, donor_flm.rows, donor_flm.cols, donor_flm.is_q2) and
                cur.shared_w == donor_flm.wBuf())
            {
                try cur.ensureScratchRows(self.device, min_rows);
                return true;
            }
            cur.deinit();
            self.fast_lm_head = null;
        }
        self.fast_lm_head = try DFlash2FastLmHeadCache.initBorrowed(self.device, donor_flm, min_rows);
        return true;
    }

    fn ensureQ4Body(self: *DFlash2MetalSession) DFlash2Error!void {
        if (!self.use_q4_body or self.q4_body != null) return;
        self.q4_body = try DFlash2Q4Body.buildFromI8Weights(self.allocator, self.device, self.dflash2_kernels, self.weights);
    }

    fn resolvedFastLmHeadMode(
        self: *const DFlash2MetalSession,
        target_shared: TargetSharedRef,
        v_range: ResolvedVocabRange,
        has_rot_scratch: bool,
    ) FastLmHeadMode {
        if (self.fast_lm_head_mode == .disabled) return .disabled;
        const lm_h = target_shared.lm_head orelse return .disabled;
        if (lm_h.* != .i8 or lm_h.i8.scheme != .per_row) return .disabled;
        const cfg = self.weights.config;
        const d = cfg.hidden_size;
        if ((d % 64) != 0) return .disabled;
        if (lm_h.i8.is_hint8 and (!has_rot_scratch or self.int8_kernels == null or !self.int8_kernels.?.hasHint8Decode())) {
            return .disabled;
        }
        return switch (self.fast_lm_head_mode) {
            .disabled => .disabled,
            .auto => blk: {
                if (d < 1024 or cfg.vocab_size < 65_536 or v_range.prefix < 32_768) break :blk .disabled;
                if (self.dflash2_kernels.hasNaxQ2()) break :blk .q2_rescore;
                if (self.dflash2_kernels.hasNaxQ4M16()) break :blk .q4_rescore;
                break :blk .disabled;
            },
            .q2_rescore => if (self.dflash2_kernels.hasNaxQ2()) .q2_rescore else .disabled,
            .q4_rescore => if (self.dflash2_kernels.hasNaxQ4M16()) .q4_rescore else .disabled,
            .q4_direct => if (self.dflash2_kernels.hasNaxQ4M16()) .q4_direct else .disabled,
        };
    }

    fn ensureFastLmHead(
        self: *DFlash2MetalSession,
        target_shared: TargetSharedRef,
        v_range: ResolvedVocabRange,
        min_rows: usize,
        has_rot_scratch: bool,
    ) MetalError!void {
        const eff_mode = self.resolvedFastLmHeadMode(target_shared, v_range, has_rot_scratch);
        if (eff_mode == .disabled) return;
        const lm_h = target_shared.lm_head.?;
        const is_q2 = (eff_mode == .q2_rescore);
        if (self.fast_lm_head) |*flm| {
            if (flm.matches(lm_h.i8.weights.handle, lm_h.i8.weights_offset, lm_h.i8.rows, lm_h.i8.cols, is_q2)) {
                try flm.ensureScratchRows(self.device, min_rows);
                return;
            }
            flm.deinit();
            self.fast_lm_head = null;
        }
        self.fast_lm_head = try DFlash2FastLmHeadCache.build(self.device, self.dflash2_kernels, lm_h, is_q2, min_rows);
    }

    fn encodeFastLmHeadAndTopK(
        self: *const DFlash2MetalSession,
        enc: *ComputeEncoder,
        flm: *const DFlash2FastLmHeadCache,
        eff_mode: FastLmHeadMode,
        lm_h: *const MetalLinearWeight,
        x_f32: BufferSlice,
        x_f16: ?BufferSlice,
        lm_x_rot: ?BufferSlice,
        logits_b: *const Buffer,
        topk_part_ids_buf: *const Buffer,
        topk_part_vals_buf: *const Buffer,
        topk_ids_buf: *const Buffer,
        topk_vals_buf: *const Buffer,
        rows: usize,
        v_range: ResolvedVocabRange,
    ) MetalError!void {
        const cfg = self.weights.config;
        const d = cfg.hidden_size;
        const use_f16_screen = (eff_mode != .q4_direct);
        const out_prefix = BufferSlice.whole(logits_b);
        const out_tail = BufferSlice.at(logits_b, @as(u64, @intCast(rows * v_range.prefix)) * @as(u64, if (use_f16_screen) @sizeOf(u16) else @sizeOf(f32)));

        var x_for_rescore = x_f32;
        var x_for_nax: BufferSlice = undefined;
        if (lm_h.i8.is_hint8) {
            const rot_sl = lm_x_rot orelse return error.Metal4Unavailable;
            if ((d % 256) == 0) {
                try self.dflash2_kernels.encodeRotateHint8B256DualF32F16(enc, x_f32, rot_sl, BufferSlice.whole(&flm.lm_x_f16), rows, d, lm_h.i8.hint8_seed);
                enc.memoryBarrier();
            } else {
                const ik = self.int8_kernels orelse return error.Metal4Unavailable;
                try ik.encodeRotateHint8B256(enc, x_f32, rot_sl, rows, d, lm_h.i8.hint8_seed);
                enc.memoryBarrier();
                try ik.encodeCastF32ToF16(enc, rot_sl, BufferSlice.whole(&flm.lm_x_f16), rows * d);
                enc.memoryBarrier();
            }
            x_for_rescore = rot_sl;
            x_for_nax = BufferSlice.whole(&flm.lm_x_f16);
        } else if (x_f16) |xf| {
            x_for_nax = xf;
        } else {
            const ik = self.int8_kernels orelse return error.Metal4Unavailable;
            try ik.encodeCastF32ToF16(enc, x_f32, BufferSlice.whole(&flm.lm_x_f16), rows * d);
            enc.memoryBarrier();
            x_for_nax = BufferSlice.whole(&flm.lm_x_f16);
        }

        if (flm.is_q2) {
            if (use_f16_screen) {
                try self.dflash2_kernels.encodeNaxQ2F16Out(enc, x_for_nax, BufferSlice.whole(flm.wBuf()), BufferSlice.whole(flm.sbBuf()), out_prefix, rows, v_range.prefix, d);
                if (v_range.tail_len > 0) {
                    const w_tail = BufferSlice.at(flm.wBuf(), @as(u64, @intCast(v_range.tail_start * (d / 4))));
                    const sb_tail = BufferSlice.at(flm.sbBuf(), @as(u64, @intCast(v_range.tail_start * (d / 64) * @sizeOf(u32))));
                    try self.dflash2_kernels.encodeNaxQ2F16Out(enc, x_for_nax, w_tail, sb_tail, out_tail, rows, v_range.tail_len, d);
                }
            } else {
                try self.dflash2_kernels.encodeNaxQ2(enc, x_for_nax, BufferSlice.whole(flm.wBuf()), BufferSlice.whole(flm.sbBuf()), out_prefix, rows, v_range.prefix, d);
                if (v_range.tail_len > 0) {
                    const w_tail = BufferSlice.at(flm.wBuf(), @as(u64, @intCast(v_range.tail_start * (d / 4))));
                    const sb_tail = BufferSlice.at(flm.sbBuf(), @as(u64, @intCast(v_range.tail_start * (d / 64) * @sizeOf(u32))));
                    try self.dflash2_kernels.encodeNaxQ2(enc, x_for_nax, w_tail, sb_tail, out_tail, rows, v_range.tail_len, d);
                }
            }
        } else if (use_f16_screen) {
            try self.dflash2_kernels.encodeNaxQ4F16Out(enc, x_for_nax, BufferSlice.whole(flm.wBuf()), BufferSlice.whole(flm.sbBuf()), out_prefix, rows, v_range.prefix, d);
            if (v_range.tail_len > 0) {
                const w_tail = BufferSlice.at(flm.wBuf(), @as(u64, @intCast(v_range.tail_start * (d / 2))));
                const sb_tail = BufferSlice.at(flm.sbBuf(), @as(u64, @intCast(v_range.tail_start * (d / 64) * @sizeOf(u32))));
                try self.dflash2_kernels.encodeNaxQ4F16Out(enc, x_for_nax, w_tail, sb_tail, out_tail, rows, v_range.tail_len, d);
            }
        } else {
            if (rows <= 16) {
                try self.dflash2_kernels.encodeNaxQ4M16(enc, x_for_nax, BufferSlice.whole(flm.wBuf()), BufferSlice.whole(flm.sbBuf()), out_prefix, rows, v_range.prefix, d);
                if (v_range.tail_len > 0) {
                    const w_tail = BufferSlice.at(flm.wBuf(), @as(u64, @intCast(v_range.tail_start * (d / 2))));
                    const sb_tail = BufferSlice.at(flm.sbBuf(), @as(u64, @intCast(v_range.tail_start * (d / 64) * @sizeOf(u32))));
                    try self.dflash2_kernels.encodeNaxQ4M16(enc, x_for_nax, w_tail, sb_tail, out_tail, rows, v_range.tail_len, d);
                }
            } else {
                try self.dflash2_kernels.encodeNaxQ4M32(enc, x_for_nax, BufferSlice.whole(flm.wBuf()), BufferSlice.whole(flm.sbBuf()), out_prefix, rows, v_range.prefix, d);
                if (v_range.tail_len > 0) {
                    const w_tail = BufferSlice.at(flm.wBuf(), @as(u64, @intCast(v_range.tail_start * (d / 2))));
                    const sb_tail = BufferSlice.at(flm.sbBuf(), @as(u64, @intCast(v_range.tail_start * (d / 64) * @sizeOf(u32))));
                    try self.dflash2_kernels.encodeNaxQ4M32(enc, x_for_nax, w_tail, sb_tail, out_tail, rows, v_range.tail_len, d);
                }
            }
        }
        enc.memoryBarrier();

        if (eff_mode == .q4_direct) {
            if (v_range.prefix >= 4096 and cfg.selector_top_k <= 32) {
                try self.dflash2_kernels.encodeTopKSplitVWithTail(
                    enc,
                    out_prefix,
                    BufferSlice.whole(topk_part_ids_buf),
                    BufferSlice.whole(topk_part_vals_buf),
                    BufferSlice.whole(topk_ids_buf),
                    BufferSlice.whole(topk_vals_buf),
                    rows,
                    v_range.prefix,
                    cfg.selector_top_k,
                    v_range.tail_len,
                    v_range.tail_start,
                );
            } else {
                try self.dflash2_kernels.encodeTopKWithTail(
                    enc,
                    out_prefix,
                    BufferSlice.whole(topk_ids_buf),
                    BufferSlice.whole(topk_vals_buf),
                    rows,
                    v_range.prefix,
                    cfg.selector_top_k,
                    v_range.tail_len,
                    v_range.tail_start,
                );
            }
            return;
        }

        const cand_k: usize = @min(@max(cfg.selector_top_k, FAST_LM_CAND_K), @min(@as(usize, 32), v_range.prefix));
        if (v_range.prefix >= 4096) {
            try self.dflash2_kernels.encodeTopKSplitVF16WithTail(
                enc,
                out_prefix,
                BufferSlice.whole(&flm.cand_part_ids),
                BufferSlice.whole(&flm.cand_part_vals),
                BufferSlice.whole(&flm.cand_ids),
                BufferSlice.whole(&flm.cand_scores),
                rows,
                v_range.prefix,
                cand_k,
                v_range.tail_len,
                v_range.tail_start,
            );
        } else {
            try self.dflash2_kernels.encodeTopKF16WithTail(
                enc,
                out_prefix,
                BufferSlice.whole(&flm.cand_ids),
                BufferSlice.whole(&flm.cand_scores),
                rows,
                v_range.prefix,
                cand_k,
                v_range.tail_len,
                v_range.tail_start,
            );
        }
        enc.memoryBarrier();

        try self.dflash2_kernels.encodeI8RescoreTopKFused(
            enc,
            x_for_rescore,
            lm_h.i8.weightsSlice(),
            lm_h.i8.scalesSlice(),
            BufferSlice.whole(&flm.cand_ids),
            BufferSlice.whole(topk_ids_buf),
            BufferSlice.whole(topk_vals_buf),
            rows,
            d,
            cand_k,
            cfg.selector_top_k,
            cfg.vocab_size,
        );
    }

    pub fn ingestTargetContextGpu(
        self: *DFlash2MetalSession,
        taps_slice: BufferSlice,
        count: usize,
        save_undo: bool,
    ) DFlash2Error!void {
        if (count == 0) return;
        try self.ensureQ4Body();
        const cfg = self.weights.config;
        if (save_undo) {
            if (count > self.block_size or count > self.ring_cap) return error.InvalidBlockSize;
            if (count > self.max_ctx_chunk) return error.InvalidShape;
            return self.ingestTargetContextGpuChunk(taps_slice, count, true);
        }

        const fc_in = cfg.fcInDim();
        const row_bytes: u64 = @intCast(fc_in * @sizeOf(f32));
        var offset: usize = 0;
        if (count > self.ring_cap) {
            const skip = count - self.ring_cap;
            self.advanceContextLen(skip);
            offset = skip;
        }
        const step_cap: usize = @min(self.max_ctx_chunk, self.ring_cap);
        if (offset < count) {
            const prev_ctx_len = self.ctx_len;
            const prev_undo_base = self.undo_base_ctx_len;
            const prev_undo_count = self.undo_count;

            var cmd = try self.device.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoderConcurrent();
            errdefer enc.end();
            errdefer {
                self.ctx_len = prev_ctx_len;
                self.undo_base_ctx_len = prev_undo_base;
                self.undo_count = prev_undo_count;
            }

            while (offset < count) {
                const take: usize = @min(step_cap, count - offset);
                const sub_slice = BufferSlice.at(taps_slice.buffer, taps_slice.offset + @as(u64, @intCast(offset)) * row_bytes);
                try self.encodeIngestTargetContextChunk(&enc, sub_slice, take, false);
                self.ctx_len += take;
                offset += take;
            }

            enc.end();
            _ = try cmd.commitAndWait(null, "dflash2_ingest_ctx");
            self.undo_base_ctx_len = null;
            self.undo_count = 0;
        }
    }

    fn ingestMinNaxM(self: *const DFlash2MetalSession) usize {
        if (self.q4_body != null) return 5;
        const cfg = self.weights.config;
        // M=3..4 NAX16 wins on large-hidden drafters (e.g. Muse-30B fc 6656x33280 = 221 MB);
        // smaller-hidden drafters (e.g. Qwen4 D=2048 fc = 21 MB) stay faster on zero-cast smallm.
        const can_dflash2_nax16 = self.dflash2_kernels.hasNaxM16() and
            cfg.hidden_size >= 4096 and
            (cfg.hidden_size % 64) == 0 and
            (cfg.fcInDim() % 64) == 0 and
            (cfg.kvDim() % 32) == 0 and
            self.weights.fc == .i8 and !self.weights.fc.i8.is_hint8 and self.weights.fc.i8.scheme == .per_row;
        return if (can_dflash2_nax16) 3 else Int8KernelLib.nax_f16_min_m;
    }

    fn encodeIngestLinear(
        self: *const DFlash2MetalSession,
        enc: *ComputeEncoder,
        x: BufferSlice,
        x_f16: ?BufferSlice,
        w: *const MetalLinearWeight,
        q4_w: ?*const DFlash2Q4Weight,
        out: BufferSlice,
        count: usize,
        n: usize,
        k: usize,
        use_small_m: bool,
    ) MetalError!void {
        if (q4_w) |qw| {
            if (count >= 1 and count <= 4 and (k % 64) == 0 and (x.offset % 16) == 0) {
                return self.dflash2_kernels.encodeGemvQ4SmallM(enc, x, qw.wSlice(), qw.sbSlice(), out, count, n, k);
            }
            if (x_f16 != null and (k % 64) == 0) {
                if (count >= 5 and count <= 16 and self.dflash2_kernels.hasNaxQ4M16()) {
                    return self.dflash2_kernels.encodeNaxQ4M16(enc, x_f16.?, qw.wSlice(), qw.sbSlice(), out, count, n, k);
                }
                if (count >= 17 and self.dflash2_kernels.hasNaxQ4M32()) {
                    return self.dflash2_kernels.encodeNaxQ4M32(enc, x_f16.?, qw.wSlice(), qw.sbSlice(), out, count, n, k);
                }
            }
        }
        // Empirically tuned on M5 Max (Muse-30B fc 6656x33280 + 5L k/v):
        // M=1..2 -> uint4 `gemv_i8_smallm` (0.60-0.66 ms); M>=3 -> NAX 16x32 (0.71 ms vs 1.04-1.52 ms!).
        // When `x_f16 == null` (non-NAX or non-64-aligned shapes), allow M<=4 on `gemv_i8_smallm`.
        const smallm_max: usize = if (x_f16 == null) 4 else 2;
        if (count >= 1 and count <= smallm_max and
            w.* == .i8 and !w.i8.is_hint8 and w.i8.scheme == .per_row and
            (k % 4) == 0 and (x.offset % 16) == 0)
        {
            return self.dflash2_kernels.encodeGemvI8SmallM(
                enc,
                x,
                w.i8.weightsSlice(),
                w.i8.scalesSlice(),
                out,
                count,
                n,
                k,
            );
        }
        if (use_small_m and w.* == .i8 and !w.i8.is_hint8 and w.i8.scheme == .per_row) {
            return self.int8_kernels.?.encodeMatvecPerRowSmallM(
                enc,
                x,
                w.i8.weightsSlice(),
                w.i8.scalesSlice(),
                null,
                out,
                count,
                n,
                k,
            );
        }
        if (x_f16 != null and
            w.* == .i8 and !w.i8.is_hint8 and w.i8.scheme == .per_row and
            (n % 32) == 0 and (k % 64) == 0)
        {
            if (count >= 3 and count <= 16 and self.dflash2_kernels.hasNaxM16()) {
                return self.dflash2_kernels.encodeNaxM16(
                    enc,
                    x_f16.?,
                    w.i8.weightsSlice(),
                    w.i8.scalesSlice(),
                    out,
                    count,
                    n,
                    k,
                );
            }
            if (count >= 17 and count <= 64 and self.dflash2_kernels.hasNaxM32()) {
                return self.dflash2_kernels.encodeNaxM32(
                    enc,
                    x_f16.?,
                    w.i8.weightsSlice(),
                    w.i8.scalesSlice(),
                    out,
                    count,
                    n,
                    k,
                );
            }
        }
        return gdn_metal.encodeLinearDispatch(
            self.photon_kernels,
            self.qwen38_kernels,
            self.int8_kernels,
            enc,
            x,
            x_f16,
            w,
            out,
            count,
            n,
            k,
        );
    }

    const IngestStepper = struct {
        session: *DFlash2MetalSession,
        taps_slice: BufferSlice,
        count: usize,
        save_undo: bool,
        ctx_len_at_ingest: usize,
        use_nax_f16: bool,
        use_small_m: bool,
        stage: u8,

        fn init(
            session: *DFlash2MetalSession,
            taps_slice: BufferSlice,
            count: usize,
            save_undo: bool,
            ctx_len_at_ingest: usize,
        ) DFlash2Error!IngestStepper {
            if (count > session.max_ctx_chunk or count > session.ring_cap) return error.InvalidShape;
            if (save_undo and (count > session.block_size or count > session.ring_cap)) return error.InvalidBlockSize;

            // M=1..2 -> `gemv_i8_smallm` (zero f16 cast, 0.60-0.66 ms); M>=3 -> NAX FP16 GEMM when
            // DFlash-2 NAX16 shape/capability guards hold (else M>=4 / Q4 M>=5 so FP32 `ctx_norm_buf`
            // is never skipped when falling back to `gdn_metal.encodeLinearDispatch`).
            const min_nax_m = session.ingestMinNaxM();
            const use_nax_f16 = session.weights.precision == .i8 and
                count >= min_nax_m and
                session.int8_kernels != null and
                session.int8_kernels.?.hasNaxF16() and
                session.ctx_taps_f16 != null and
                session.ctx_norm_f16 != null;
            const use_small_m = session.weights.precision == .i8 and
                !use_nax_f16 and
                count >= 2 and
                count < min_nax_m and
                session.int8_kernels != null;
            const start_stage: u8 = if (count == 0)
                7
            else if (use_nax_f16 or save_undo)
                0
            else
                1;
            return .{
                .session = session,
                .taps_slice = taps_slice,
                .count = count,
                .save_undo = save_undo,
                .ctx_len_at_ingest = ctx_len_at_ingest,
                .use_nax_f16 = use_nax_f16,
                .use_small_m = use_small_m,
                .stage = start_stage,
            };
        }

        fn layerSlice(self: *const IngestStepper, buf: *const Buffer, li: usize) BufferSlice {
            const kv_dim = self.session.weights.config.kvDim();
            const stride_bytes: u64 = @intCast(self.session.max_ctx_chunk * kv_dim * @sizeOf(f32));
            return BufferSlice.at(buf, @as(u64, @intCast(li)) * stride_bytes);
        }

        /// Encodes one barrier-free concurrent wave of context ingestion and advances `stage`.
        /// Caller emits `enc.memoryBarrier()` after pairing with any disjoint draft dispatches.
        fn encodeOneStage(self: *IngestStepper, enc: *ComputeEncoder) MetalError!bool {
            if (self.stage >= 7) return false;
            const s = self.session;
            const cfg = s.weights.config;
            const d = cfg.hidden_size;
            const fc_in = cfg.fcInDim();
            const kv_dim = cfg.kvDim();
            const n_kv = cfg.num_key_value_heads;
            const hd = cfg.head_dim;
            const ctx_taps_f16_slice: ?BufferSlice = if (self.use_nax_f16) BufferSlice.whole(&s.ctx_taps_f16.?) else null;
            const ctx_norm_f16_slice: ?BufferSlice = if (self.use_nax_f16) BufferSlice.whole(&s.ctx_norm_f16.?) else null;

            switch (self.stage) {
                0 => {
                    if (self.use_nax_f16) {
                        try s.int8_kernels.?.encodeCastF32ToF16(enc, self.taps_slice, ctx_taps_f16_slice.?, self.count * fc_in);
                    }
                    if (self.save_undo) {
                        for (s.kv_rings) |*ring| {
                            if (s.kv_f16) {
                                try s.dflash2_kernels.encodeKvRingOp(
                                    enc,
                                    BufferSlice.whole(&ring.k_ring),
                                    BufferSlice.whole(&ring.v_ring),
                                    BufferSlice.whole(&ring.k_backup),
                                    BufferSlice.whole(&ring.v_backup),
                                    self.count,
                                    n_kv,
                                    hd,
                                    self.ctx_len_at_ingest,
                                    s.ring_cap,
                                    1, // backup f16 ring -> f16 aux
                                );
                            } else {
                                try s.dflash2_kernels.encodeKvRingOpF32(
                                    enc,
                                    BufferSlice.whole(&ring.k_ring),
                                    BufferSlice.whole(&ring.v_ring),
                                    BufferSlice.whole(&ring.k_backup),
                                    BufferSlice.whole(&ring.v_backup),
                                    self.count,
                                    n_kv,
                                    hd,
                                    self.ctx_len_at_ingest,
                                    s.ring_cap,
                                    1,
                                );
                            }
                        }
                    }
                },
                1 => {
                    const q4_fc: ?*const DFlash2Q4Weight = if (s.q4_body) |*q| &q.fc else null;
                    try s.encodeIngestLinear(
                        enc,
                        self.taps_slice,
                        ctx_taps_f16_slice,
                        &s.weights.fc,
                        q4_fc,
                        BufferSlice.whole(&s.ctx_proj_buf),
                        self.count,
                        d,
                        fc_in,
                        self.use_small_m,
                    );
                },
                2 => {
                    if (self.use_nax_f16) {
                        try s.photon_kernels.encodeRmsNormToF16(
                            enc,
                            BufferSlice.whole(&s.ctx_proj_buf),
                            BufferSlice.whole(&s.weights.hidden_norm),
                            ctx_norm_f16_slice.?,
                            self.count,
                            d,
                            cfg.rms_norm_eps,
                        );
                    } else {
                        try s.photon_kernels.encodeRmsNorm(
                            enc,
                            BufferSlice.whole(&s.ctx_proj_buf),
                            BufferSlice.whole(&s.weights.hidden_norm),
                            BufferSlice.whole(&s.ctx_norm_buf),
                            self.count,
                            d,
                            cfg.rms_norm_eps,
                        );
                    }
                },
                3 => {
                    // All layers' K/V projections execute in parallel into per-layer scratch slices.
                    for (s.weights.layers, 0..) |*lw, li| {
                        const q4_k: ?*const DFlash2Q4Weight = if (s.q4_body) |*q| &q.layers[li].k_proj else null;
                        const q4_v: ?*const DFlash2Q4Weight = if (s.q4_body) |*q| &q.layers[li].v_proj else null;
                        try s.encodeIngestLinear(
                            enc,
                            BufferSlice.whole(&s.ctx_norm_buf),
                            ctx_norm_f16_slice,
                            &lw.k_proj,
                            q4_k,
                            self.layerSlice(&s.ctx_k_buf, li),
                            self.count,
                            kv_dim,
                            d,
                            self.use_small_m,
                        );
                        try s.encodeIngestLinear(
                            enc,
                            BufferSlice.whole(&s.ctx_norm_buf),
                            ctx_norm_f16_slice,
                            &lw.v_proj,
                            q4_v,
                            self.layerSlice(&s.ctx_v_buf, li),
                            self.count,
                            kv_dim,
                            d,
                            self.use_small_m,
                        );
                    }
                },
                4 => {
                    if (s.kv_f16 and hd <= 256) {
                        for (s.weights.layers, 0..) |*lw, li| {
                            const ring = &s.kv_rings[li];
                            try s.dflash2_kernels.encodeIngestKnormRopeAppendF16(
                                enc,
                                self.layerSlice(&s.ctx_k_buf, li),
                                self.layerSlice(&s.ctx_v_buf, li),
                                BufferSlice.whole(&lw.k_norm),
                                BufferSlice.whole(&ring.k_ring),
                                BufferSlice.whole(&ring.v_ring),
                                self.count,
                                n_kv,
                                hd,
                                self.ctx_len_at_ingest,
                                s.ring_cap,
                                cfg.rms_norm_eps,
                                cfg.rope_theta,
                            );
                        }
                        self.stage = 7;
                        return true;
                    }
                    for (s.weights.layers, 0..) |*lw, li| {
                        const k_sl = self.layerSlice(&s.ctx_k_buf, li);
                        try s.photon_kernels.encodeRmsNorm(
                            enc,
                            k_sl,
                            BufferSlice.whole(&lw.k_norm),
                            k_sl,
                            self.count * n_kv,
                            hd,
                            cfg.rms_norm_eps,
                        );
                    }
                },
                5 => {
                    for (0..s.weights.layers.len) |li| {
                        try s.photon_kernels.encodeRopeInPlace(
                            enc,
                            self.layerSlice(&s.ctx_k_buf, li),
                            self.count,
                            n_kv,
                            hd,
                            self.ctx_len_at_ingest,
                            cfg.rope_theta,
                        );
                    }
                },
                6 => {
                    for (s.kv_rings, 0..) |*ring, li| {
                        const k_sl = self.layerSlice(&s.ctx_k_buf, li);
                        const v_sl = self.layerSlice(&s.ctx_v_buf, li);
                        if (s.kv_f16) {
                            try s.dflash2_kernels.encodeKvRingOp(
                                enc,
                                BufferSlice.whole(&ring.k_ring),
                                BufferSlice.whole(&ring.v_ring),
                                k_sl,
                                v_sl,
                                self.count,
                                n_kv,
                                hd,
                                self.ctx_len_at_ingest,
                                s.ring_cap,
                                0, // append f32 aux -> f16 ring
                            );
                        } else {
                            try s.dflash2_kernels.encodeKvRingOpF32(
                                enc,
                                BufferSlice.whole(&ring.k_ring),
                                BufferSlice.whole(&ring.v_ring),
                                k_sl,
                                v_sl,
                                self.count,
                                n_kv,
                                hd,
                                self.ctx_len_at_ingest,
                                s.ring_cap,
                                0,
                            );
                        }
                    }
                },
                else => return false,
            }
            self.stage += 1;
            return true;
        }

        fn flushRemaining(self: *IngestStepper, enc: *ComputeEncoder) MetalError!void {
            while (try self.encodeOneStage(enc)) {
                enc.memoryBarrier();
            }
        }
    };

    fn encodeIngestTargetContextChunk(
        self: *DFlash2MetalSession,
        enc: *ComputeEncoder,
        taps_slice: BufferSlice,
        count: usize,
        save_undo: bool,
    ) DFlash2Error!void {
        if (count == 0) return;
        var stepper = try IngestStepper.init(self, taps_slice, count, save_undo, self.ctx_len);
        try stepper.flushRemaining(enc);
    }

    fn ingestTargetContextGpuChunk(
        self: *DFlash2MetalSession,
        taps_slice: BufferSlice,
        count: usize,
        save_undo: bool,
    ) DFlash2Error!void {
        if (count == 0) return;
        try self.ensureQ4Body();

        var cmd = try self.device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoderConcurrent();
        errdefer enc.end();

        try self.encodeIngestTargetContextChunk(&enc, taps_slice, count, save_undo);

        enc.end();
        _ = try cmd.commitAndWait(null, "dflash2_ingest_ctx");

        if (save_undo) {
            self.undo_base_ctx_len = self.ctx_len;
            self.undo_count = count;
        } else {
            self.undo_base_ctx_len = null;
            self.undo_count = 0;
        }
        self.ctx_len += count;
    }

    /// Restores KV ring slots beyond `base + keep_count` cleanly on GPU (bit-exact even across wraparound!).
    pub fn rollbackToAccepted(self: *DFlash2MetalSession, keep_count: usize) DFlash2Error!void {
        const base = self.undo_base_ctx_len orelse return error.InvalidRollback;
        if (keep_count > self.undo_count) return error.InvalidRollback;

        const restore_cnt = self.undo_count - keep_count;
        if (restore_cnt > 0) {
            const cfg = self.weights.config;
            const n_kv = cfg.num_key_value_heads;
            const hd = cfg.head_dim;
            const kv_dim = cfg.kvDim();
            const elem_bytes: usize = if (self.kv_f16) @sizeOf(u16) else @sizeOf(f32);
            const backup_byte_off: u64 = @intCast(keep_count * kv_dim * elem_bytes);

            var cmd = try self.device.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoderConcurrent();
            errdefer enc.end();

            for (self.kv_rings) |*ring| {
                if (self.kv_f16) {
                    try self.dflash2_kernels.encodeKvRingOp(
                        &enc,
                        BufferSlice.whole(&ring.k_ring),
                        BufferSlice.whole(&ring.v_ring),
                        BufferSlice.at(&ring.k_backup, backup_byte_off),
                        BufferSlice.at(&ring.v_backup, backup_byte_off),
                        restore_cnt,
                        n_kv,
                        hd,
                        base + keep_count,
                        self.ring_cap,
                        2, // restore f16 aux -> f16 ring
                    );
                } else {
                    try self.dflash2_kernels.encodeKvRingOpF32(
                        &enc,
                        BufferSlice.whole(&ring.k_ring),
                        BufferSlice.whole(&ring.v_ring),
                        BufferSlice.at(&ring.k_backup, backup_byte_off),
                        BufferSlice.at(&ring.v_backup, backup_byte_off),
                        restore_cnt,
                        n_kv,
                        hd,
                        base + keep_count,
                        self.ring_cap,
                        2,
                    );
                }
            }

            enc.end();
            _ = try cmd.commitAndWait(null, "dflash2_kv_rollback");
        }

        self.ctx_len = base + keep_count;
        self.undo_base_ctx_len = null;
        self.undo_count = 0;
    }

    /// Encodes the 5-layer DFlash-2 stack + final `norm` + `candidate_selector.hidden_projection`
    /// onto an active `ComputeEncoder` assuming `self.x_buf` holds `[B, D]` initial embeddings.
    /// When `ingest_stepper` is non-null, its disjoint context-ingestion waves execute in lockstep
    /// with Layer 0's pre-SDPA waves (adding zero extra GPU barriers before Layer 0 SDPA).
    fn encodeCoreStack(
        self: *DFlash2MetalSession,
        enc: *ComputeEncoder,
        active_block_size: usize,
        eff_dl: usize,
        ingest_stepper: ?*IngestStepper,
    ) MetalError!void {
        const cfg = self.weights.config;
        const b = active_block_size;
        const d = cfg.hidden_size;
        const ff = cfg.intermediate_size;
        const n_heads = cfg.num_attention_heads;
        const n_kv = cfg.num_key_value_heads;
        const hd = cfg.head_dim;
        const q_dim = cfg.qDim();
        const kv_dim = cfg.kvDim();
        const cproj = cfg.convProjOutDim();

        const dl = @max(@as(usize, 1), @min(eff_dl, b - 1));
        const noise_off: u64 = @intCast(d * @sizeOf(f32));
        const use_nax_f16 = self.weights.precision == .i8 and
            b >= Int8KernelLib.nax_f16_min_m and
            self.int8_kernels != null and
            self.int8_kernels.?.hasNaxF16() and
            self.core_f16 != null;
        const core_f16_slice: ?BufferSlice = if (use_nax_f16) BufferSlice.whole(&self.core_f16.?) else null;
        const core_ff_f16_slice: ?BufferSlice = if (use_nax_f16 and self.core_ff_f16 != null) BufferSlice.whole(&self.core_ff_f16.?) else null;
        const use_noise_f16 = self.weights.precision == .i8 and
            dl >= Int8KernelLib.nax_f16_min_m and
            self.int8_kernels != null and
            self.int8_kernels.?.hasNaxF16() and
            self.core_f16 != null;
        const noise_f16_slice: ?BufferSlice = if (use_noise_f16) BufferSlice.whole(&self.core_f16.?) else null;
        const use_dflash2_nax = use_nax_f16 and
            self.dflash2_kernels.hasNaxM16() and
            b <= 16 and
            (d % 64) == 0 and
            (q_dim % 64) == 0 and
            (kv_dim % 64) == 0 and
            (ff % 64) == 0 and
            (cproj % 32) == 0;
        const q4_body_opt: ?*const DFlash2Q4Body = if (self.q4_body) |*q| q else null;
        const use_dflash2_q4 = use_nax_f16 and
            q4_body_opt != null and
            self.dflash2_kernels.hasNaxQ4M16() and
            b <= 16 and
            (d % 64) == 0 and
            (q_dim % 64) == 0 and
            (kv_dim % 64) == 0 and
            (ff % 64) == 0;

        // Layer 0 input_layernorm (single-pass dual FP32 + optional FP16; subsequent layers fuse into post-MLP conv2!)
        try self.dflash2_kernels.encodeRmsNormDual(
            enc,
            BufferSlice.whole(&self.x_buf),
            BufferSlice.whole(&self.weights.layers[0].input_layernorm),
            BufferSlice.whole(&self.normed_buf),
            core_f16_slice,
            b,
            d,
            cfg.rms_norm_eps,
        );
        if (ingest_stepper) |st| _ = try st.encodeOneStage(enc);
        enc.memoryBarrier();

        for (self.weights.layers, 0..) |*lw, li| {
            const ring = &self.kv_rings[li];
            const q4_l: ?*const DFlash2Q4Layer = if (q4_body_opt) |qb| &qb.layers[li] else null;

            // 1. attention_conv.kernel_projection -> pre-conv (direct FP16 when NAX is active!)
            if (use_dflash2_q4) {
                const ql = q4_l.?;
                try self.dflash2_kernels.encodeNaxQ4M16(
                    enc,
                    core_f16_slice.?,
                    ql.attn_conv_proj.wSlice(),
                    ql.attn_conv_proj.sbSlice(),
                    BufferSlice.whole(&self.conv_delta_buf),
                    b,
                    cproj,
                    d,
                );
            } else if (use_dflash2_nax) {
                try self.dflash2_kernels.encodeNaxM16(
                    enc,
                    core_f16_slice.?,
                    lw.attn_conv_proj.i8.weightsSlice(),
                    lw.attn_conv_proj.i8.scalesSlice(),
                    BufferSlice.whole(&self.conv_delta_buf),
                    b,
                    cproj,
                    d,
                );
            } else {
                try gdn_metal.encodeLinearDispatch(
                    self.photon_kernels,
                    self.qwen38_kernels,
                    self.int8_kernels,
                    enc,
                    BufferSlice.whole(&self.normed_buf),
                    core_f16_slice,
                    &lw.attn_conv_proj,
                    BufferSlice.whole(&self.conv_delta_buf),
                    b,
                    cproj,
                    d,
                );
            }
            if (li == 0) {
                if (ingest_stepper) |st| _ = try st.encodeOneStage(enc);
            }
            enc.memoryBarrier();

            if (use_nax_f16) {
                try self.dflash2_kernels.encodeDynConv2PreF16(
                    enc,
                    BufferSlice.whole(&self.normed_buf),
                    BufferSlice.whole(&lw.attn_conv_base),
                    BufferSlice.whole(&self.conv_delta_buf),
                    core_f16_slice.?,
                    b,
                    d,
                    cfg.conv_group_size,
                );
            } else {
                try self.dflash2_kernels.encodeDynConv2(
                    enc,
                    BufferSlice.whole(&self.normed_buf),
                    BufferSlice.whole(&lw.attn_conv_base),
                    BufferSlice.whole(&self.conv_delta_buf),
                    null,
                    BufferSlice.whole(&self.conv_pre_buf),
                    b,
                    d,
                    cfg.conv_group_size,
                    0,
                );
            }
            if (li == 0) {
                if (ingest_stepper) |st| _ = try st.encodeOneStage(enc);
            }
            enc.memoryBarrier();

            // 2. Q/K/V proj + fused QK-RMSNorm & full-dim RoPE at [ctx_len .. ctx_len + B)
            if (use_dflash2_q4) {
                const ql = q4_l.?;
                try self.dflash2_kernels.encodeNaxQ4QkvM16(
                    enc,
                    core_f16_slice.?,
                    ql.q_proj.wSlice(),
                    ql.q_proj.sbSlice(),
                    ql.k_proj.wSlice(),
                    ql.k_proj.sbSlice(),
                    ql.v_proj.wSlice(),
                    ql.v_proj.sbSlice(),
                    BufferSlice.whole(&self.q_buf),
                    BufferSlice.whole(&self.k_noise_buf),
                    BufferSlice.whole(&self.v_noise_buf),
                    b,
                    q_dim,
                    kv_dim,
                    d,
                );
            } else if (use_dflash2_nax) {
                try self.dflash2_kernels.encodeNaxQkvM16(
                    enc,
                    core_f16_slice.?,
                    lw.q_proj.i8.weightsSlice(),
                    lw.q_proj.i8.scalesSlice(),
                    lw.k_proj.i8.weightsSlice(),
                    lw.k_proj.i8.scalesSlice(),
                    lw.v_proj.i8.weightsSlice(),
                    lw.v_proj.i8.scalesSlice(),
                    BufferSlice.whole(&self.q_buf),
                    BufferSlice.whole(&self.k_noise_buf),
                    BufferSlice.whole(&self.v_noise_buf),
                    b,
                    q_dim,
                    kv_dim,
                    d,
                );
            } else {
                try gdn_metal.encodeLinearDispatch(
                    self.photon_kernels,
                    self.qwen38_kernels,
                    self.int8_kernels,
                    enc,
                    BufferSlice.whole(&self.conv_pre_buf),
                    core_f16_slice,
                    &lw.q_proj,
                    BufferSlice.whole(&self.q_buf),
                    b,
                    q_dim,
                    d,
                );
                try gdn_metal.encodeLinearDispatch(
                    self.photon_kernels,
                    self.qwen38_kernels,
                    self.int8_kernels,
                    enc,
                    BufferSlice.whole(&self.conv_pre_buf),
                    core_f16_slice,
                    &lw.k_proj,
                    BufferSlice.whole(&self.k_noise_buf),
                    b,
                    kv_dim,
                    d,
                );
                try gdn_metal.encodeLinearDispatch(
                    self.photon_kernels,
                    self.qwen38_kernels,
                    self.int8_kernels,
                    enc,
                    BufferSlice.whole(&self.conv_pre_buf),
                    core_f16_slice,
                    &lw.v_proj,
                    BufferSlice.whole(&self.v_noise_buf),
                    b,
                    kv_dim,
                    d,
                );
            }
            if (li == 0) {
                if (ingest_stepper) |st| _ = try st.encodeOneStage(enc);
            }
            enc.memoryBarrier();

            if (hd <= 256) {
                try self.dflash2_kernels.encodeQkRmsNormRope(
                    enc,
                    BufferSlice.whole(&self.q_buf),
                    BufferSlice.whole(&self.k_noise_buf),
                    BufferSlice.whole(&lw.q_norm),
                    BufferSlice.whole(&lw.k_norm),
                    b,
                    n_heads,
                    n_kv,
                    hd,
                    self.ctx_len,
                    cfg.rms_norm_eps,
                    cfg.rope_theta,
                );
                if (li == 0) {
                    if (ingest_stepper) |st| _ = try st.encodeOneStage(enc);
                }
                enc.memoryBarrier();
            } else {
                try self.photon_kernels.encodeRmsNorm(
                    enc,
                    BufferSlice.whole(&self.q_buf),
                    BufferSlice.whole(&lw.q_norm),
                    BufferSlice.whole(&self.q_buf),
                    b * n_heads,
                    hd,
                    cfg.rms_norm_eps,
                );
                try self.photon_kernels.encodeRmsNorm(
                    enc,
                    BufferSlice.whole(&self.k_noise_buf),
                    BufferSlice.whole(&lw.k_norm),
                    BufferSlice.whole(&self.k_noise_buf),
                    b * n_kv,
                    hd,
                    cfg.rms_norm_eps,
                );
                if (li == 0) {
                    if (ingest_stepper) |st| _ = try st.encodeOneStage(enc);
                }
                enc.memoryBarrier();

                try self.photon_kernels.encodeRopeInPlace(
                    enc,
                    BufferSlice.whole(&self.q_buf),
                    b,
                    n_heads,
                    hd,
                    self.ctx_len,
                    cfg.rope_theta,
                );
                try self.photon_kernels.encodeRopeInPlace(
                    enc,
                    BufferSlice.whole(&self.k_noise_buf),
                    b,
                    n_kv,
                    hd,
                    self.ctx_len,
                    cfg.rope_theta,
                );
                if (li == 0) {
                    if (ingest_stepper) |st| _ = try st.encodeOneStage(enc);
                }
                enc.memoryBarrier();
            }

            if (li == 0) {
                if (ingest_stepper) |st| try st.flushRemaining(enc);
            }

            // 3. Non-causal sliding-window SDPA over [ctx_kv_ring, noise_kv] (direct FP16 output when NAX!)
            var sdpa_wrote_f16 = false;
            if (!self.kv_f16) {
                try self.dflash2_kernels.encodeNonCausalSwaSdpaF32(
                    enc,
                    BufferSlice.whole(&self.q_buf),
                    BufferSlice.whole(&ring.k_ring),
                    BufferSlice.whole(&ring.v_ring),
                    BufferSlice.whole(&self.k_noise_buf),
                    BufferSlice.whole(&self.v_noise_buf),
                    BufferSlice.whole(&self.attn_out_buf),
                    b,
                    self.ctx_len,
                    self.ring_cap,
                    n_heads,
                    n_kv,
                    hd,
                );
            } else if (hd == 128 and use_nax_f16 and self.dflash2_kernels.hasNaxSdpaF16Out()) {
                const win_len = @min(self.ctx_len, self.ring_cap);
                const total_kv = win_len + b;
                const req_splits: usize = if (total_kv <= 128) 1 else if (total_kv <= 512) 4 else 16;
                const po_slice: ?BufferSlice = if (self.swa_partial_o) |*buf| BufferSlice.whole(buf) else null;
                const pml_slice: ?BufferSlice = if (self.swa_partial_ml) |*buf| BufferSlice.whole(buf) else null;
                try self.dflash2_kernels.encodeNonCausalSwaSdpaNaxHd128F16Out(
                    enc,
                    BufferSlice.whole(&self.q_buf),
                    BufferSlice.whole(&ring.k_ring),
                    BufferSlice.whole(&ring.v_ring),
                    BufferSlice.whole(&self.k_noise_buf),
                    BufferSlice.whole(&self.v_noise_buf),
                    core_f16_slice.?,
                    po_slice,
                    pml_slice,
                    b,
                    self.ctx_len,
                    self.ring_cap,
                    n_heads,
                    n_kv,
                    req_splits,
                );
                sdpa_wrote_f16 = true;
            } else if (hd == 128 and self.dflash2_kernels.hasNaxSdpa()) {
                const win_len = @min(self.ctx_len, self.ring_cap);
                const total_kv = win_len + b;
                const req_splits: usize = if (total_kv <= 128) 1 else if (total_kv <= 512) 4 else 16;
                const po_slice: ?BufferSlice = if (self.swa_partial_o) |*buf| BufferSlice.whole(buf) else null;
                const pml_slice: ?BufferSlice = if (self.swa_partial_ml) |*buf| BufferSlice.whole(buf) else null;
                try self.dflash2_kernels.encodeNonCausalSwaSdpaNaxHd128(
                    enc,
                    BufferSlice.whole(&self.q_buf),
                    BufferSlice.whole(&ring.k_ring),
                    BufferSlice.whole(&ring.v_ring),
                    BufferSlice.whole(&self.k_noise_buf),
                    BufferSlice.whole(&self.v_noise_buf),
                    BufferSlice.whole(&self.attn_out_buf),
                    po_slice,
                    pml_slice,
                    b,
                    self.ctx_len,
                    self.ring_cap,
                    n_heads,
                    n_kv,
                    req_splits,
                );
            } else {
                try self.dflash2_kernels.encodeNonCausalSwaSdpa(
                    enc,
                    BufferSlice.whole(&self.q_buf),
                    BufferSlice.whole(&ring.k_ring),
                    BufferSlice.whole(&ring.v_ring),
                    BufferSlice.whole(&self.k_noise_buf),
                    BufferSlice.whole(&self.v_noise_buf),
                    BufferSlice.whole(&self.attn_out_buf),
                    b,
                    self.ctx_len,
                    self.ring_cap,
                    n_heads,
                    n_kv,
                    hd,
                );
            }
            enc.memoryBarrier();

            // 4. o_proj -> fused post-attn conv2 + residual + post_attention_layernorm (FP32 + FP16)
            if (use_nax_f16 and !sdpa_wrote_f16) {
                try self.int8_kernels.?.encodeCastF32ToF16(enc, BufferSlice.whole(&self.attn_out_buf), core_f16_slice.?, b * q_dim);
                enc.memoryBarrier();
            }
            if (use_dflash2_q4) {
                const ql = q4_l.?;
                try self.dflash2_kernels.encodeNaxQ4M16(
                    enc,
                    core_f16_slice.?,
                    ql.o_proj.wSlice(),
                    ql.o_proj.sbSlice(),
                    BufferSlice.whole(&self.sub_out_buf),
                    b,
                    d,
                    q_dim,
                );
            } else if (use_dflash2_nax) {
                try self.dflash2_kernels.encodeNaxM16(
                    enc,
                    core_f16_slice.?,
                    lw.o_proj.i8.weightsSlice(),
                    lw.o_proj.i8.scalesSlice(),
                    BufferSlice.whole(&self.sub_out_buf),
                    b,
                    d,
                    q_dim,
                );
            } else {
                try gdn_metal.encodeLinearDispatch(
                    self.photon_kernels,
                    self.qwen38_kernels,
                    self.int8_kernels,
                    enc,
                    BufferSlice.whole(&self.attn_out_buf),
                    core_f16_slice,
                    &lw.o_proj,
                    BufferSlice.whole(&self.sub_out_buf),
                    b,
                    d,
                    q_dim,
                );
            }
            enc.memoryBarrier();

            try self.dflash2_kernels.encodeDynConv2PostRmsNormDual(
                enc,
                BufferSlice.whole(&self.sub_out_buf),
                BufferSlice.whole(&lw.attn_conv_base),
                BufferSlice.whole(&self.conv_delta_buf),
                BufferSlice.whole(&self.x_buf),
                BufferSlice.whole(&lw.post_attention_layernorm),
                BufferSlice.whole(&self.normed_buf),
                core_f16_slice,
                b,
                d,
                cfg.conv_group_size,
                cfg.rms_norm_eps,
                0,
                b,
            );
            enc.memoryBarrier();

            // 5. mlp_conv_proj -> pre-conv (direct FP16) -> fused SwiGLU -> down_proj -> fused post-MLP conv2 + next norm
            if (use_dflash2_q4) {
                const ql = q4_l.?;
                try self.dflash2_kernels.encodeNaxQ4M16(
                    enc,
                    core_f16_slice.?,
                    ql.mlp_conv_proj.wSlice(),
                    ql.mlp_conv_proj.sbSlice(),
                    BufferSlice.whole(&self.conv_delta_buf),
                    b,
                    cproj,
                    d,
                );
            } else if (use_dflash2_nax) {
                try self.dflash2_kernels.encodeNaxM16(
                    enc,
                    core_f16_slice.?,
                    lw.mlp_conv_proj.i8.weightsSlice(),
                    lw.mlp_conv_proj.i8.scalesSlice(),
                    BufferSlice.whole(&self.conv_delta_buf),
                    b,
                    cproj,
                    d,
                );
            } else {
                try gdn_metal.encodeLinearDispatch(
                    self.photon_kernels,
                    self.qwen38_kernels,
                    self.int8_kernels,
                    enc,
                    BufferSlice.whole(&self.normed_buf),
                    core_f16_slice,
                    &lw.mlp_conv_proj,
                    BufferSlice.whole(&self.conv_delta_buf),
                    b,
                    cproj,
                    d,
                );
            }
            enc.memoryBarrier();

            if (use_nax_f16) {
                try self.dflash2_kernels.encodeDynConv2PreF16(
                    enc,
                    BufferSlice.whole(&self.normed_buf),
                    BufferSlice.whole(&lw.mlp_conv_base),
                    BufferSlice.whole(&self.conv_delta_buf),
                    core_f16_slice.?,
                    b,
                    d,
                    cfg.conv_group_size,
                );
            } else {
                try self.dflash2_kernels.encodeDynConv2(
                    enc,
                    BufferSlice.whole(&self.normed_buf),
                    BufferSlice.whole(&lw.mlp_conv_base),
                    BufferSlice.whole(&self.conv_delta_buf),
                    null,
                    BufferSlice.whole(&self.conv_pre_buf),
                    b,
                    d,
                    cfg.conv_group_size,
                    0,
                );
            }
            enc.memoryBarrier();

            if (use_dflash2_q4 and core_ff_f16_slice != null) {
                const ql = q4_l.?;
                try self.dflash2_kernels.encodeNaxQ4SwigluM16F16(
                    enc,
                    core_f16_slice.?,
                    ql.gate_proj.wSlice(),
                    ql.gate_proj.sbSlice(),
                    ql.up_proj.wSlice(),
                    ql.up_proj.sbSlice(),
                    core_ff_f16_slice.?,
                    b,
                    ff,
                    d,
                );
                enc.memoryBarrier();

                try self.dflash2_kernels.encodeNaxQ4M16(
                    enc,
                    core_ff_f16_slice.?,
                    ql.down_proj.wSlice(),
                    ql.down_proj.sbSlice(),
                    BufferSlice.whole(&self.sub_out_buf),
                    b,
                    d,
                    ff,
                );
                enc.memoryBarrier();
            } else if (use_dflash2_nax and core_ff_f16_slice != null) {
                try self.dflash2_kernels.encodeNaxSwigluM16F16(
                    enc,
                    core_f16_slice.?,
                    lw.gate_proj.i8.weightsSlice(),
                    lw.gate_proj.i8.scalesSlice(),
                    lw.up_proj.i8.weightsSlice(),
                    lw.up_proj.i8.scalesSlice(),
                    core_ff_f16_slice.?,
                    b,
                    ff,
                    d,
                );
                enc.memoryBarrier();

                try self.dflash2_kernels.encodeNaxM16(
                    enc,
                    core_ff_f16_slice.?,
                    lw.down_proj.i8.weightsSlice(),
                    lw.down_proj.i8.scalesSlice(),
                    BufferSlice.whole(&self.sub_out_buf),
                    b,
                    d,
                    ff,
                );
                enc.memoryBarrier();
            } else {
                try gdn_metal.encodeLinearDispatch(
                    self.photon_kernels,
                    self.qwen38_kernels,
                    self.int8_kernels,
                    enc,
                    BufferSlice.whole(&self.conv_pre_buf),
                    core_f16_slice,
                    &lw.gate_proj,
                    BufferSlice.whole(&self.ffn_gate_buf),
                    b,
                    ff,
                    d,
                );
                try gdn_metal.encodeLinearDispatch(
                    self.photon_kernels,
                    self.qwen38_kernels,
                    self.int8_kernels,
                    enc,
                    BufferSlice.whole(&self.conv_pre_buf),
                    core_f16_slice,
                    &lw.up_proj,
                    BufferSlice.whole(&self.ffn_up_buf),
                    b,
                    ff,
                    d,
                );
                enc.memoryBarrier();

                if (use_nax_f16) {
                    try self.photon_kernels.encodeSiluMulToF16(
                        enc,
                        BufferSlice.whole(&self.ffn_gate_buf),
                        BufferSlice.whole(&self.ffn_up_buf),
                        core_f16_slice.?,
                        b * ff,
                    );
                } else {
                    try self.photon_kernels.encodeSiluMul(
                        enc,
                        BufferSlice.whole(&self.ffn_gate_buf),
                        BufferSlice.whole(&self.ffn_up_buf),
                        BufferSlice.whole(&self.ffn_gate_buf),
                        b * ff,
                    );
                }
                enc.memoryBarrier();

                try gdn_metal.encodeLinearDispatch(
                    self.photon_kernels,
                    self.qwen38_kernels,
                    self.int8_kernels,
                    enc,
                    BufferSlice.whole(&self.ffn_gate_buf),
                    core_f16_slice,
                    &lw.down_proj,
                    BufferSlice.whole(&self.sub_out_buf),
                    b,
                    d,
                    ff,
                );
                enc.memoryBarrier();
            }

            if (li + 1 < self.weights.layers.len) {
                try self.dflash2_kernels.encodeDynConv2PostRmsNormDual(
                    enc,
                    BufferSlice.whole(&self.sub_out_buf),
                    BufferSlice.whole(&lw.mlp_conv_base),
                    BufferSlice.whole(&self.conv_delta_buf),
                    BufferSlice.whole(&self.x_buf),
                    BufferSlice.whole(&self.weights.layers[li + 1].input_layernorm),
                    BufferSlice.whole(&self.normed_buf),
                    core_f16_slice,
                    b,
                    d,
                    cfg.conv_group_size,
                    cfg.rms_norm_eps,
                    0,
                    b,
                );
            } else {
                try self.dflash2_kernels.encodeDynConv2PostRmsNormDual(
                    enc,
                    BufferSlice.whole(&self.sub_out_buf),
                    BufferSlice.whole(&lw.mlp_conv_base),
                    BufferSlice.whole(&self.conv_delta_buf),
                    BufferSlice.whole(&self.x_buf),
                    BufferSlice.whole(&self.weights.norm),
                    BufferSlice.whole(&self.normed_buf),
                    noise_f16_slice,
                    b,
                    d,
                    cfg.conv_group_size,
                    cfg.rms_norm_eps,
                    1,
                    dl,
                );
            }
            enc.memoryBarrier();
        }

        if (use_noise_f16 and use_dflash2_q4) {
            const qb = q4_body_opt.?;
            try self.dflash2_kernels.encodeNaxQ4M16(
                enc,
                noise_f16_slice.?,
                qb.selector_hidden_proj.wSlice(),
                qb.selector_hidden_proj.sbSlice(),
                BufferSlice.whole(&self.sel_h_buf),
                dl,
                cfg.selector_rank,
                d,
            );
        } else if (use_noise_f16 and use_dflash2_nax and (cfg.selector_rank % 32) == 0) {
            try self.dflash2_kernels.encodeNaxM16(
                enc,
                noise_f16_slice.?,
                self.weights.selector_hidden_proj.i8.weightsSlice(),
                self.weights.selector_hidden_proj.i8.scalesSlice(),
                BufferSlice.whole(&self.sel_h_buf),
                dl,
                cfg.selector_rank,
                d,
            );
        } else {
            try gdn_metal.encodeLinearDispatch(
                self.photon_kernels,
                self.qwen38_kernels,
                self.int8_kernels,
                enc,
                BufferSlice.at(&self.normed_buf, noise_off),
                noise_f16_slice,
                &self.weights.selector_hidden_proj,
                BufferSlice.whole(&self.sel_h_buf),
                dl,
                cfg.selector_rank,
                d,
            );
        }
    }

    const ResolvedVocabRange = struct {
        prefix: usize,
        tail_start: usize,
        tail_len: usize,
    };

    fn canSubsetLmHead(target_shared: TargetSharedRef) bool {
        if (target_shared.lm_head) |lm_h| {
            return switch (lm_h.*) {
                .f32 => true,
                // Only per-row scales (`w_scales[row]`) are row-independent; block-256 scales
                // are block-major `[num_blocks, full_N]` and require the full `N` stride.
                .i8 => |qw| qw.scheme == .per_row,
            };
        }
        return target_shared.embed_tokens == .f32;
    }

    fn resolveDraftVocabRange(
        vocab_size: usize,
        top_k: usize,
        d: usize,
        target_shared: TargetSharedRef,
        window: DFlash2DraftVocabWindow,
    ) ResolvedVocabRange {
        if (!canSubsetLmHead(target_shared) or window.prefix_len == 0 or window.prefix_len >= vocab_size or window.prefix_len < top_k) {
            return .{ .prefix = vocab_size, .tail_start = vocab_size, .tail_len = 0 };
        }
        const prefix = window.prefix_len;
        if (window.tail_start >= prefix and window.tail_start < vocab_size) {
            const tail_len = vocab_size - window.tail_start;
            const aligned_offsets = ((prefix % 4) == 0) and ((window.tail_start % 4) == 0) and (((window.tail_start * d) % 16) == 0);
            if (prefix + tail_len < vocab_size and aligned_offsets) {
                return .{ .prefix = prefix, .tail_start = window.tail_start, .tail_len = tail_len };
            }
            if (prefix + tail_len >= vocab_size) {
                return .{ .prefix = vocab_size, .tail_start = vocab_size, .tail_len = 0 };
            }
        }
        return .{ .prefix = prefix, .tail_start = vocab_size, .tail_len = 0 };
    }

    /// Resolves the active diffusion block size for a draft request of `dl` tokens across `batch_len` streams.
    /// Shrinks extended blocks back to `cfg.block_size` when `dl < cfg.block_size`. Never truncates
    /// below a drafter's trained `cfg.block_size` on single-stream or small batches (`BM=16`/`BM=32`
    /// NAX launches one tile either way, and truncating a trained 16-token bidirectional block down
    /// to 8 degrades acceptance); only truncates on heavy large-hidden batches (`B >= 4`, `D >= 4096`).
    fn activeBlockSizeForBatch(self: *const DFlash2MetalSession, dl: usize, batch_len: usize) usize {
        const cfg = self.weights.config;
        if (self.block_size > cfg.block_size and dl < cfg.block_size) {
            return cfg.block_size;
        }
        if (batch_len >= 4 and cfg.hidden_size >= 4096 and self.block_size > 8 and dl <= 7) {
            return 8;
        }
        return self.block_size;
    }

    /// Encodes embed lookup -> 5-layer core stack -> batched `lm_head` (`M = eff_dl`) -> GPU `top_k`
    /// onto an active `ComputeEncoder` assuming `self.tok_buf` holds `[anchor_tok, mask, ..., mask]`
    /// and `self.ctx_len` reflects all ingested context tokens.
    fn encodeDraftBody(
        self: *DFlash2MetalSession,
        enc: *ComputeEncoder,
        target_shared: TargetSharedRef,
        logits_b: *const Buffer,
        eff_dl: usize,
        ingest_stepper: ?*IngestStepper,
    ) DFlash2Error!void {
        const cfg = self.weights.config;
        const dl = @max(@as(usize, 1), @min(eff_dl, self.draftLen()));
        const b: usize = self.activeBlockSizeForBatch(dl, 1);
        const d = cfg.hidden_size;

        // 1. Target embed_tokens lookup [anchor, mask, ..., mask] (concurrent with ingest stage 0/1)
        switch (target_shared.embed_tokens) {
            .f32 => |emb| try self.photon_kernels.encodeEmbedLookup(
                enc,
                BufferSlice.whole(&self.tok_buf),
                emb,
                BufferSlice.whole(&self.x_buf),
                b,
                cfg.vocab_size,
                d,
            ),
            .f16 => |emb| try self.qwen38_kernels.encodeEmbedLookupF16(
                enc,
                BufferSlice.whole(&self.tok_buf),
                emb,
                BufferSlice.whole(&self.x_buf),
                b,
                cfg.vocab_size,
                d,
            ),
            .affine_u8_g64 => |emb| try self.dflash2_kernels.encodeEmbedLookupA8G64(
                enc,
                BufferSlice.whole(&self.tok_buf),
                emb.weight,
                emb.scales,
                emb.biases,
                BufferSlice.whole(&self.x_buf),
                b,
                d,
            ),
        }
        if (ingest_stepper) |st| _ = try st.encodeOneStage(enc);
        enc.memoryBarrier();

        // 2. 5-layer DFlash-2 core stack + final norm + selector hidden_projection
        try self.encodeCoreStack(enc, b, dl, ingest_stepper);

        // 3. Shared target lm_head batched over B - 1 noise positions + GPU top_k
        //    Supports adaptive frequent-vocab prefix + concurrent special-token tail, plus
        //    compressed Q2/Q4 NAX prefilter + exact I8 Top-32 rescore on medium/full vocab.
        const v_range = resolveDraftVocabRange(cfg.vocab_size, cfg.selector_top_k, d, target_shared, self.draft_vocab_window);
        const out_prefix = BufferSlice.whole(logits_b);
        const out_tail = BufferSlice.at(logits_b, @as(u64, @intCast(dl * v_range.prefix)) * @sizeOf(f32));
        const noise_off: u64 = @intCast(d * @sizeOf(f32));
        const noise_f16_slice: ?BufferSlice = if (self.weights.precision == .i8 and
            dl >= Int8KernelLib.nax_f16_min_m and
            self.int8_kernels != null and
            self.int8_kernels.?.hasNaxF16() and
            self.core_f16 != null)
            BufferSlice.whole(&self.core_f16.?)
        else
            null;
        const fast_lm_mode = self.resolvedFastLmHeadMode(target_shared, v_range, self.lm_x_rot != null);
        if (fast_lm_mode != .disabled and self.fast_lm_head != null) {
            const lm_rot_sl: ?BufferSlice = if (self.lm_x_rot) |*b_rot| BufferSlice.whole(b_rot) else null;
            try self.encodeFastLmHeadAndTopK(
                enc,
                &self.fast_lm_head.?,
                fast_lm_mode,
                target_shared.lm_head.?,
                BufferSlice.at(&self.normed_buf, noise_off),
                noise_f16_slice,
                lm_rot_sl,
                logits_b,
                &self.topk_part_ids_buf,
                &self.topk_part_vals_buf,
                &self.topk_ids_buf,
                &self.topk_vals_buf,
                dl,
                v_range,
            );
            return;
        }
        if (target_shared.lm_head) |lm_h| {
            if (lm_h.* == .i8 and lm_h.i8.is_hint8) {
                const ik = self.int8_kernels orelse return error.Metal4Unavailable;
                const is_pc = (lm_h.i8.scheme == .per_row);
                // Use zero-imbalance 8-SG static-slice W8A8 NAX (`sg8_k64`) for HINT8-PC `dl >= 2`
                // (avoids slow pre-rotated FP32 GEMV at `dl = 2..4` on Muse/Qwen!).
                const use_w8a8_nax = (if (is_pc) dl >= 2 else dl > 4) and
                    ik.hasW8A8Nax() and self.lm_x_i8 != null and self.lm_x_scales != null;
                if (use_w8a8_nax) {
                    if (is_pc) {
                        try ik.encodeFwhtQuantizeI8Pc(
                            enc,
                            BufferSlice.at(&self.normed_buf, noise_off),
                            BufferSlice.whole(&self.lm_x_i8.?),
                            BufferSlice.whole(&self.lm_x_scales.?),
                            dl,
                            d,
                            lm_h.i8.hint8_seed,
                        );
                        enc.memoryBarrier();
                        if ((d % 64) == 0 and (v_range.prefix % 32) == 0 and self.dflash2_kernels.hasNaxW8A8PcSg8K64()) {
                            try self.dflash2_kernels.encodeNaxW8A8PcSg8K64(
                                enc,
                                BufferSlice.whole(&self.lm_x_i8.?),
                                BufferSlice.whole(&self.lm_x_scales.?),
                                lm_h.i8.weightsSlice(),
                                lm_h.i8.scalesSlice(),
                                out_prefix,
                                dl,
                                v_range.prefix,
                                d,
                            );
                        } else if (dl < 48 and (d % 512) == 0 and (d % 1024) != 0 and (v_range.prefix % 32) == 0 and self.dflash2_kernels.hasNaxW8A8PcSg4K128()) {
                            try self.dflash2_kernels.encodeNaxW8A8PcSg4K128(
                                enc,
                                BufferSlice.whole(&self.lm_x_i8.?),
                                BufferSlice.whole(&self.lm_x_scales.?),
                                lm_h.i8.weightsSlice(),
                                lm_h.i8.scalesSlice(),
                                out_prefix,
                                dl,
                                v_range.prefix,
                                d,
                            );
                        } else {
                            try ik.encodeMatmulI8W8A8Pc(
                                enc,
                                BufferSlice.whole(&self.lm_x_i8.?),
                                BufferSlice.whole(&self.lm_x_scales.?),
                                lm_h.i8.weightsSlice(),
                                lm_h.i8.scalesSlice(),
                                null,
                                out_prefix,
                                dl,
                                v_range.prefix,
                                d,
                            );
                        }
                        if (v_range.tail_len > 0) {
                            const w_tail = BufferSlice.at(&lm_h.i8.weights, lm_h.i8.weights_offset + @as(u64, @intCast(v_range.tail_start * d)));
                            const s_tail = BufferSlice.at(&lm_h.i8.scales, lm_h.i8.scales_offset + @as(u64, @intCast(v_range.tail_start)) * @sizeOf(f32));
                            if ((d % 64) == 0 and (v_range.tail_len % 32) == 0 and self.dflash2_kernels.hasNaxW8A8PcSg8K64()) {
                                try self.dflash2_kernels.encodeNaxW8A8PcSg8K64(
                                    enc,
                                    BufferSlice.whole(&self.lm_x_i8.?),
                                    BufferSlice.whole(&self.lm_x_scales.?),
                                    w_tail,
                                    s_tail,
                                    out_tail,
                                    dl,
                                    v_range.tail_len,
                                    d,
                                );
                            } else if (dl < 48 and (d % 512) == 0 and (d % 1024) != 0 and (v_range.tail_len % 32) == 0 and self.dflash2_kernels.hasNaxW8A8PcSg4K128()) {
                                try self.dflash2_kernels.encodeNaxW8A8PcSg4K128(
                                    enc,
                                    BufferSlice.whole(&self.lm_x_i8.?),
                                    BufferSlice.whole(&self.lm_x_scales.?),
                                    w_tail,
                                    s_tail,
                                    out_tail,
                                    dl,
                                    v_range.tail_len,
                                    d,
                                );
                            } else {
                                try ik.encodeMatmulI8W8A8Pc(
                                    enc,
                                    BufferSlice.whole(&self.lm_x_i8.?),
                                    BufferSlice.whole(&self.lm_x_scales.?),
                                    w_tail,
                                    s_tail,
                                    null,
                                    out_tail,
                                    dl,
                                    v_range.tail_len,
                                    d,
                                );
                            }
                        }
                    } else {
                        try ik.encodeFwhtQuantizeI8B256(
                            enc,
                            BufferSlice.at(&self.normed_buf, noise_off),
                            BufferSlice.whole(&self.lm_x_i8.?),
                            BufferSlice.whole(&self.lm_x_scales.?),
                            dl,
                            d,
                            lm_h.i8.hint8_seed,
                        );
                        enc.memoryBarrier();
                        try ik.encodeMatmulI8W8A8HadamardB256(
                            enc,
                            BufferSlice.whole(&self.lm_x_i8.?),
                            BufferSlice.whole(&self.lm_x_scales.?),
                            lm_h.i8.weightsSlice(),
                            lm_h.i8.scalesSlice(),
                            null,
                            out_prefix,
                            dl,
                            cfg.vocab_size,
                            d,
                        );
                    }
                } else if (ik.hasHint8Decode() and self.lm_x_rot != null) {
                    try ik.encodeRotateHint8B256(
                        enc,
                        BufferSlice.at(&self.normed_buf, noise_off),
                        BufferSlice.whole(&self.lm_x_rot.?),
                        dl,
                        d,
                        lm_h.i8.hint8_seed,
                    );
                    enc.memoryBarrier();
                    if (is_pc) {
                        try ik.encodeGemvHint8PcPreRotated(
                            enc,
                            BufferSlice.whole(&self.lm_x_rot.?),
                            lm_h.i8.weightsSlice(),
                            lm_h.i8.scalesSlice(),
                            null,
                            out_prefix,
                            dl,
                            v_range.prefix,
                            d,
                        );
                        if (v_range.tail_len > 0) {
                            const w_tail = BufferSlice.at(&lm_h.i8.weights, lm_h.i8.weights_offset + @as(u64, @intCast(v_range.tail_start * d)));
                            const s_tail = BufferSlice.at(&lm_h.i8.scales, lm_h.i8.scales_offset + @as(u64, @intCast(v_range.tail_start)) * @sizeOf(f32));
                            try ik.encodeGemvHint8PcPreRotated(
                                enc,
                                BufferSlice.whole(&self.lm_x_rot.?),
                                w_tail,
                                s_tail,
                                null,
                                out_tail,
                                dl,
                                v_range.tail_len,
                                d,
                            );
                        }
                    } else {
                        try ik.encodeGemvHint8PreRotated(
                            enc,
                            BufferSlice.whole(&self.lm_x_rot.?),
                            lm_h.i8.weightsSlice(),
                            lm_h.i8.scalesSlice(),
                            null,
                            out_prefix,
                            dl,
                            cfg.vocab_size,
                            d,
                        );
                    }
                } else {
                    try gdn_metal.encodeLinearDispatch(
                        self.photon_kernels,
                        self.qwen38_kernels,
                        self.int8_kernels,
                        enc,
                        BufferSlice.at(&self.normed_buf, noise_off),
                        noise_f16_slice,
                        lm_h,
                        out_prefix,
                        dl,
                        v_range.prefix,
                        d,
                    );
                    if (v_range.tail_len > 0) {
                        var tail_w = lm_h.*;
                        tail_w.i8.weights_offset += @as(u64, @intCast(v_range.tail_start * d));
                        tail_w.i8.scales_offset += @as(u64, @intCast(v_range.tail_start)) * @sizeOf(f32);
                        tail_w.i8.rows = v_range.tail_len;
                        tail_w.i8.owns_buffers = false;
                        try gdn_metal.encodeLinearDispatch(
                            self.photon_kernels,
                            self.qwen38_kernels,
                            self.int8_kernels,
                            enc,
                            BufferSlice.at(&self.normed_buf, noise_off),
                            noise_f16_slice,
                            &tail_w,
                            out_tail,
                            dl,
                            v_range.tail_len,
                            d,
                        );
                    }
                }
            } else if (noise_f16_slice != null and lm_h.* == .i8 and !lm_h.i8.is_hint8 and lm_h.i8.scheme == .per_row) {
                try self.int8_kernels.?.encodeMatmulNaxPerRowF16(
                    enc,
                    noise_f16_slice.?,
                    lm_h.i8.weightsSlice(),
                    lm_h.i8.scalesSlice(),
                    null,
                    out_prefix,
                    dl,
                    v_range.prefix,
                    d,
                );
                if (v_range.tail_len > 0) {
                    const w_tail = BufferSlice.at(&lm_h.i8.weights, lm_h.i8.weights_offset + @as(u64, @intCast(v_range.tail_start * d)));
                    const s_tail = BufferSlice.at(&lm_h.i8.scales, lm_h.i8.scales_offset + @as(u64, @intCast(v_range.tail_start)) * @sizeOf(f32));
                    try self.int8_kernels.?.encodeMatmulNaxPerRowF16(
                        enc,
                        noise_f16_slice.?,
                        w_tail,
                        s_tail,
                        null,
                        out_tail,
                        dl,
                        v_range.tail_len,
                        d,
                    );
                }
            } else {
                try gdn_metal.encodeLinearDispatch(
                    self.photon_kernels,
                    self.qwen38_kernels,
                    self.int8_kernels,
                    enc,
                    BufferSlice.at(&self.normed_buf, noise_off),
                    noise_f16_slice,
                    lm_h,
                    out_prefix,
                    dl,
                    v_range.prefix,
                    d,
                );
                if (v_range.tail_len > 0) {
                    switch (lm_h.*) {
                        .f32 => |*buf| try self.photon_kernels.encodeLinear(
                            enc,
                            BufferSlice.at(&self.normed_buf, noise_off),
                            BufferSlice.at(buf, @as(u64, @intCast(v_range.tail_start * d)) * @sizeOf(f32)),
                            null,
                            out_tail,
                            dl,
                            v_range.tail_len,
                            d,
                        ),
                        .i8 => {
                            var tail_w = lm_h.*;
                            tail_w.i8.weights_offset += @as(u64, @intCast(v_range.tail_start * d));
                            tail_w.i8.scales_offset += @as(u64, @intCast(v_range.tail_start)) * @sizeOf(f32);
                            tail_w.i8.rows = v_range.tail_len;
                            tail_w.i8.owns_buffers = false;
                            try gdn_metal.encodeLinearDispatch(
                                self.photon_kernels,
                                self.qwen38_kernels,
                                self.int8_kernels,
                                enc,
                                BufferSlice.at(&self.normed_buf, noise_off),
                                noise_f16_slice,
                                &tail_w,
                                out_tail,
                                dl,
                                v_range.tail_len,
                                d,
                            );
                        },
                    }
                }
            }
        } else switch (target_shared.embed_tokens) {
            .f32 => |emb| {
                try self.photon_kernels.encodeLinear(
                    enc,
                    BufferSlice.at(&self.normed_buf, noise_off),
                    emb,
                    null,
                    out_prefix,
                    dl,
                    v_range.prefix,
                    d,
                );
                if (v_range.tail_len > 0) {
                    try self.photon_kernels.encodeLinear(
                        enc,
                        BufferSlice.at(&self.normed_buf, noise_off),
                        BufferSlice.at(emb.buffer, emb.offset + @as(u64, @intCast(v_range.tail_start * d)) * @sizeOf(f32)),
                        null,
                        out_tail,
                        dl,
                        v_range.tail_len,
                        d,
                    );
                }
            },
            .f16, .affine_u8_g64 => return error.InvalidConfig,
        }
        enc.memoryBarrier();

        if (v_range.prefix >= 4096 and cfg.selector_top_k <= 32) {
            try self.dflash2_kernels.encodeTopKSplitVWithTail(
                enc,
                out_prefix,
                BufferSlice.whole(&self.topk_part_ids_buf),
                BufferSlice.whole(&self.topk_part_vals_buf),
                BufferSlice.whole(&self.topk_ids_buf),
                BufferSlice.whole(&self.topk_vals_buf),
                dl,
                v_range.prefix,
                cfg.selector_top_k,
                v_range.tail_len,
                v_range.tail_start,
            );
        } else {
            try self.dflash2_kernels.encodeTopKWithTail(
                enc,
                out_prefix,
                BufferSlice.whole(&self.topk_ids_buf),
                BufferSlice.whole(&self.topk_vals_buf),
                dl,
                v_range.prefix,
                cfg.selector_top_k,
                v_range.tail_len,
                v_range.tail_start,
            );
        }
    }

    fn finishDraftSelector(
        self: *DFlash2MetalSession,
        anchor_tok: u32,
        eff_dl: usize,
        gpu_ns: u64,
        sampling: ?SamplingConfig,
        rng: ?*SplitMix64,
    ) DFlash2Error!DFlash2DraftResult {
        const cfg = self.weights.config;
        const dl = @max(@as(usize, 1), @min(eff_dl, self.draftLen()));
        const topk_ids = (try self.topk_ids_buf.asSliceConst(u32))[0 .. dl * cfg.selector_top_k];
        const topk_vals = (try self.topk_vals_buf.asSliceConst(f32))[0 .. dl * cfg.selector_top_k];
        const sel_h = (try self.sel_h_buf.asSliceConst(f32))[0 .. dl * cfg.selector_rank];

        const t0_sel = metal.profiler.hostTimeNs();
        var res = try runPairwisePathSelector(
            self.allocator,
            anchor_tok,
            dl,
            cfg.selector_top_k,
            cfg.selector_rank,
            topk_ids,
            topk_vals,
            sel_h,
            &self.weights.predecessor_codebook,
            &self.weights.successor_codebook,
            sampling,
            rng,
        );
        const t1_sel = metal.profiler.hostTimeNs();
        res.gpu_ns = gpu_ns;
        res.selector_ns = if (t1_sel >= t0_sel) t1_sel - t0_sel else 0;
        return res;
    }

    /// Runs ONE single GPU CommandBuffer for the complete DFlash-2 `B = 8` forward pass:
    /// embed -> 5-layer stack -> final norm -> batched `lm_head` (`M = B - 1`) -> GPU `top_k`
    /// -> `candidate_selector.hidden_projection`, followed by the `< 0.05 ms` pairwise path walk!
    pub fn draftStep(
        self: *DFlash2MetalSession,
        anchor_tok: u32,
        target_shared: TargetSharedRef,
        sampling: ?SamplingConfig,
        rng: ?*SplitMix64,
    ) DFlash2Error!DFlash2DraftResult {
        return self.draftStepWithLimit(anchor_tok, target_shared, sampling, rng, self.draftLen());
    }

    /// Like `draftStep`, but limits shared `lm_head` + `TopK` + pairwise path walk to
    /// `eff_dl = clamp(max_draft_len, 1, B - 1)` rows (keeping full `B` core block context).
    pub fn draftStepWithLimit(
        self: *DFlash2MetalSession,
        anchor_tok: u32,
        target_shared: TargetSharedRef,
        sampling: ?SamplingConfig,
        rng: ?*SplitMix64,
        max_draft_len: usize,
    ) DFlash2Error!DFlash2DraftResult {
        if (self.stashed_tap_count > 0) {
            return self.ingestAndDraftStepWithLimit(
                BufferSlice.whole(&self.ctx_taps_buf),
                0,
                anchor_tok,
                target_shared,
                sampling,
                rng,
                max_draft_len,
            );
        }
        const cfg = self.weights.config;
        if (anchor_tok >= cfg.vocab_size) return error.InvalidTokenId;
        const logits_b = &(self.logits_buf orelse return error.InvalidConfig);
        const eff_dl = @max(@as(usize, 1), @min(max_draft_len, self.draftLen()));

        try self.ensureQ4Body();
        const v_range = resolveDraftVocabRange(cfg.vocab_size, cfg.selector_top_k, cfg.hidden_size, target_shared, self.draft_vocab_window);
        try self.ensureFastLmHead(target_shared, v_range, eff_dl, self.lm_x_rot != null);

        const tok_slice = try self.tok_buf.asSliceMut(u32);
        tok_slice[0] = anchor_tok;

        const t0_gpu = metal.profiler.hostTimeNs();
        {
            var cmd = try self.device.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoderConcurrent();
            errdefer enc.end();

            try self.encodeDraftBody(&enc, target_shared, logits_b, eff_dl, null);

            enc.end();
            _ = try cmd.commitAndWait(null, "dflash2_draft_step");
        }
        const t1_gpu = metal.profiler.hostTimeNs();
        const gpu_ns = if (t1_gpu >= t0_gpu) t1_gpu - t0_gpu else 0;

        return self.finishDraftSelector(anchor_tok, eff_dl, gpu_ns, sampling, rng);
    }

    /// Fuses post-verify `ingestTargetContextGpu(taps_slice, count, false)` + `draftStep()`
    /// into ONE single GPU CommandBuffer with ONE `commitAndWait()` sync!
    pub fn ingestAndDraftStep(
        self: *DFlash2MetalSession,
        taps_slice: BufferSlice,
        count: usize,
        anchor_tok: u32,
        target_shared: TargetSharedRef,
        sampling: ?SamplingConfig,
        rng: ?*SplitMix64,
    ) DFlash2Error!DFlash2DraftResult {
        return self.ingestAndDraftStepWithLimit(
            taps_slice,
            count,
            anchor_tok,
            target_shared,
            sampling,
            rng,
            self.draftLen(),
        );
    }

    /// Like `ingestAndDraftStep`, but limits shared `lm_head` + `TopK` + pairwise path walk to
    /// `eff_dl = clamp(max_draft_len, 1, B - 1)` rows.
    pub fn ingestAndDraftStepWithLimit(
        self: *DFlash2MetalSession,
        taps_slice: BufferSlice,
        count: usize,
        anchor_tok: u32,
        target_shared: TargetSharedRef,
        sampling: ?SamplingConfig,
        rng: ?*SplitMix64,
        max_draft_len: usize,
    ) DFlash2Error!DFlash2DraftResult {
        const cfg = self.weights.config;
        const eff_dl = @max(@as(usize, 1), @min(max_draft_len, self.draftLen()));
        const stashed = self.stashed_tap_count;
        const total_count = stashed + count;
        if (total_count == 0) {
            return self.draftStepWithLimit(anchor_tok, target_shared, sampling, rng, eff_dl);
        }
        if (total_count > self.max_ctx_chunk or total_count > self.ring_cap) {
            if (stashed > 0) try self.flushStashedTargetContextGpu();
            if (count > 0) try self.ingestTargetContextGpu(taps_slice, count, false);
            return self.draftStepWithLimit(anchor_tok, target_shared, sampling, rng, eff_dl);
        }

        if (anchor_tok >= cfg.vocab_size) return error.InvalidTokenId;
        const logits_b = &(self.logits_buf orelse return error.InvalidConfig);

        try self.ensureQ4Body();
        const v_range = resolveDraftVocabRange(cfg.vocab_size, cfg.selector_top_k, cfg.hidden_size, target_shared, self.draft_vocab_window);
        try self.ensureFastLmHead(target_shared, v_range, eff_dl, self.lm_x_rot != null);

        const tok_slice = try self.tok_buf.asSliceMut(u32);
        tok_slice[0] = anchor_tok;

        const prev_ctx_len = self.ctx_len;
        const prev_undo_base = self.undo_base_ctx_len;
        const prev_undo_count = self.undo_count;

        const eff_taps = if (stashed > 0) BufferSlice.whole(&self.ctx_taps_buf) else taps_slice;
        var ingest_stepper = try IngestStepper.init(self, eff_taps, total_count, false, prev_ctx_len);

        const t0_gpu = metal.profiler.hostTimeNs();
        {
            var cmd = try self.device.beginCommandBuffer();
            defer cmd.deinit();

            if (stashed > 0 and count > 0) {
                const row_bytes: u64 = @intCast(cfg.fcInDim() * @sizeOf(f32));
                try cmd.encodeBlitCopy(
                    taps_slice.buffer,
                    taps_slice.offset,
                    &self.ctx_taps_buf,
                    @as(u64, @intCast(stashed)) * row_bytes,
                    @as(u64, @intCast(count)) * row_bytes,
                );
            }

            var enc = try cmd.beginComputeEncoderConcurrent();
            errdefer enc.end();

            self.ctx_len = prev_ctx_len + total_count;
            self.stashed_tap_count = 0;
            self.undo_base_ctx_len = null;
            self.undo_count = 0;
            errdefer {
                self.ctx_len = prev_ctx_len;
                self.stashed_tap_count = stashed;
                self.undo_base_ctx_len = prev_undo_base;
                self.undo_count = prev_undo_count;
            }

            try self.encodeDraftBody(&enc, target_shared, logits_b, eff_dl, &ingest_stepper);

            enc.end();
            _ = try cmd.commitAndWait(null, "dflash2_ingest_and_draft_step");
        }
        try self.waitInFlightStash();
        const t1_gpu = metal.profiler.hostTimeNs();
        const gpu_ns = if (t1_gpu >= t0_gpu) t1_gpu - t0_gpu else 0;

        return self.finishDraftSelector(anchor_tok, eff_dl, gpu_ns, sampling, rng);
    }

    /// Standalone single-pass `B = 8` forward from caller-provided `[B, D]` initial block embeddings
    /// (5 layers + convs + SWA SDPA + final norm + `candidate_selector.hidden_projection`), returning GPU time in ns.
    /// Useful for standalone live `incoai/Qwen3.8-27B-DFlash2` benchmarking without loading target's `lm_head`.
    pub fn forwardBlockEmbeddingsOnly(self: *DFlash2MetalSession, block_embeds: []const f32) DFlash2Error!u64 {
        const cfg = self.weights.config;
        const need = self.block_size * cfg.hidden_size;
        if (block_embeds.len != need) return error.InvalidShape;
        try self.ensureQ4Body();
        @memcpy((try self.x_buf.asSliceMut(f32))[0..need], block_embeds);

        const t0 = metal.profiler.hostTimeNs();
        var cmd = try self.device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoderConcurrent();
        errdefer enc.end();

        try self.encodeCoreStack(&enc, self.block_size, self.draftLen(), null);

        enc.end();
        _ = try cmd.commitAndWait(null, "dflash2_core_forward");
        const t1 = metal.profiler.hostTimeNs();
        return if (t1 >= t0) t1 - t0 else 0;
    }

    pub fn finalHiddenConst(self: *const DFlash2MetalSession) (MetalError || CoreError)![]const f32 {
        return self.normed_buf.asSliceConst(f32);
    }

    pub fn unaryLogitsConst(self: *const DFlash2MetalSession) (MetalError || CoreError)!?[]const f32 {
        if (self.logits_buf) |*lb| return try lb.asSliceConst(f32);
        return null;
    }

    pub fn topkIdsConst(self: *const DFlash2MetalSession) (MetalError || CoreError)![]const u32 {
        return self.topk_ids_buf.asSliceConst(u32);
    }

    pub fn topkValsConst(self: *const DFlash2MetalSession) (MetalError || CoreError)![]const f32 {
        return self.topk_vals_buf.asSliceConst(f32);
    }

    pub fn selectorHiddenConst(self: *const DFlash2MetalSession) (MetalError || CoreError)![]const f32 {
        return self.sel_h_buf.asSliceConst(f32);
    }

    // =========================================================================
    // Multi-Slot Batched DFlash-2 Ingest & Parallel Draft (`B in 1..MAX_BATCH_SLOTS`)
    // =========================================================================

    pub fn ensureBatchSlot(self: *DFlash2MetalSession, slot_idx: usize) DFlash2Error!void {
        if (slot_idx >= MAX_BATCH_SLOTS) return error.InvalidConfig;
        if (self.batch_slots[slot_idx] != null) return;

        const cfg = self.weights.config;
        const kv_dim = cfg.kvDim();
        const elem_bytes: usize = if (self.kv_f16) @sizeOf(u16) else @sizeOf(f32);

        const rings = try self.allocator.alloc(MetalKvRing, cfg.num_hidden_layers);
        var built: usize = 0;
        errdefer {
            for (rings[0..built]) |*r| r.deinit();
            self.allocator.free(rings);
        }
        for (0..cfg.num_hidden_layers) |li| {
            rings[li] = try MetalKvRing.init(self.device, self.ring_cap, kv_dim, 1, elem_bytes);
            built += 1;
        }
        self.batch_slots[slot_idx] = .{
            .kv_rings = rings,
            .ctx_len = 0,
        };
    }

    pub fn resetBatchSlot(self: *DFlash2MetalSession, slot_idx: usize) DFlash2Error!void {
        try self.ensureBatchSlot(slot_idx);
        self.batch_slots[slot_idx].?.ctx_len = 0;
    }

    pub fn releaseBatchSlot(self: *DFlash2MetalSession, slot_idx: usize) void {
        if (slot_idx >= MAX_BATCH_SLOTS) return;
        if (self.batch_slots[slot_idx]) |*sl| {
            sl.ctx_len = 0;
            if (slot_idx != 0) {
                sl.deinit(self.allocator);
                self.batch_slots[slot_idx] = null;
            }
        }
    }

    pub fn batchSlotCtxLen(self: *const DFlash2MetalSession, slot_idx: usize) usize {
        if (slot_idx >= MAX_BATCH_SLOTS) return 0;
        if (self.batch_slots[slot_idx]) |*sl| return sl.ctx_len;
        return 0;
    }

    /// Advances `batch_slots[slot_idx].ctx_len` past early prefill chunks outside `ring_cap`
    /// so callers can skip redundant tap capture/ingestion cleanly.
    pub fn advanceBatchSlotContextLen(self: *DFlash2MetalSession, slot_idx: usize, skip: usize) DFlash2Error!void {
        try self.ensureBatchSlot(slot_idx);
        if (skip == 0) return;
        self.batch_slots[slot_idx].?.ctx_len += skip;
    }

    pub fn encodeHandoverMainToBatchSlot(
        self: *DFlash2MetalSession,
        slot_idx: usize,
        blit: *metal.BlitEncoder,
    ) DFlash2Error!void {
        try self.ensureBatchSlot(slot_idx);
        const sl = &self.batch_slots[slot_idx].?;
        if (self.ctx_len == 0) return;

        const kv_dim = self.weights.config.kvDim();
        const elem_bytes: usize = if (self.kv_f16) @sizeOf(u16) else @sizeOf(f32);
        const copy_slots = @min(self.ctx_len, self.ring_cap);
        const copy_bytes: u64 = @intCast(copy_slots * kv_dim * elem_bytes);
        for (self.kv_rings, 0..) |*src_r, li| {
            const dst_r = &sl.kv_rings[li];
            try blit.copy(&src_r.k_ring, 0, &dst_r.k_ring, 0, copy_bytes);
            try blit.copy(&src_r.v_ring, 0, &dst_r.v_ring, 0, copy_bytes);
        }
    }

    pub fn finishHandoverMainToBatchSlot(self: *DFlash2MetalSession, slot_idx: usize) void {
        if (slot_idx >= MAX_BATCH_SLOTS) return;
        if (self.batch_slots[slot_idx]) |*sl| {
            sl.ctx_len = self.ctx_len;
        }
    }

    /// Copies the main single-stream DFlash-2 KV ring into `batch_slots[slot_idx]` in ONE blit CB.
    pub fn handoverMainToBatchSlot(self: *DFlash2MetalSession, slot_idx: usize) DFlash2Error!void {
        try self.flushStashedTargetContextGpu();
        var cmd = try self.device.beginCommandBuffer();
        defer cmd.deinit();
        var blit = try cmd.beginBlitEncoder();
        errdefer blit.end();
        try self.encodeHandoverMainToBatchSlot(slot_idx, &blit);
        blit.end();
        _ = try cmd.commitAndWait(null, "dflash2_handover_to_batch");
        self.finishHandoverMainToBatchSlot(slot_idx);
    }

    pub fn encodeRestorePrefixCheckpointToBatchSlot(
        self: *DFlash2MetalSession,
        ckpt_slot: usize,
        batch_slot: usize,
        blit: *metal.BlitEncoder,
    ) DFlash2Error!bool {
        if (ckpt_slot >= MAX_DFLASH2_PREFIX_CHECKPOINTS) return false;
        if (!self.prefix_checkpoints[ckpt_slot].valid or self.prefix_checkpoints[ckpt_slot].saved_ctx_len == 0) {
            return false;
        }
        try self.ensureBatchSlot(batch_slot);
        const saved_len = self.prefix_checkpoints[ckpt_slot].saved_ctx_len;
        const sl = &self.batch_slots[batch_slot].?;
        const kv_dim = self.weights.config.kvDim();
        const elem_bytes: usize = if (self.kv_f16) @sizeOf(u16) else @sizeOf(f32);
        const copy_slots = @min(saved_len, self.ring_cap);
        const copy_bytes: u64 = @intCast(copy_slots * kv_dim * elem_bytes);
        for (self.kv_rings, 0..) |*ring, li| {
            const kc = &(ring.k_ckpts[ckpt_slot] orelse return false);
            const vc = &(ring.v_ckpts[ckpt_slot] orelse return false);
            const dst_r = &sl.kv_rings[li];
            try blit.copy(kc, 0, &dst_r.k_ring, 0, copy_bytes);
            try blit.copy(vc, 0, &dst_r.v_ring, 0, copy_bytes);
        }
        return true;
    }

    pub fn finishRestorePrefixCheckpointToBatchSlot(
        self: *DFlash2MetalSession,
        ckpt_slot: usize,
        batch_slot: usize,
    ) void {
        if (ckpt_slot >= MAX_DFLASH2_PREFIX_CHECKPOINTS or batch_slot >= MAX_BATCH_SLOTS) return;
        if (!self.prefix_checkpoints[ckpt_slot].valid) return;
        if (self.batch_slots[batch_slot]) |*sl| {
            sl.ctx_len = self.prefix_checkpoints[ckpt_slot].saved_ctx_len;
        }
    }

    /// Blits a saved prefix checkpoint (`ckpt_slot`) directly into `batch_slots[batch_slot]`
    /// in ONE GPU command buffer without disturbing the main live session.
    pub fn restorePrefixCheckpointToBatchSlot(
        self: *DFlash2MetalSession,
        ckpt_slot: usize,
        batch_slot: usize,
    ) DFlash2Error!void {
        var cmd = try self.device.beginCommandBuffer();
        defer cmd.deinit();
        var blit = try cmd.beginBlitEncoder();
        errdefer blit.end();
        const ok = try self.encodeRestorePrefixCheckpointToBatchSlot(ckpt_slot, batch_slot, &blit);
        blit.end();
        if (!ok) return error.InvalidConfig;
        _ = try cmd.commitAndWait(null, "dflash2_restore_ckpt_to_batch");
        self.finishRestorePrefixCheckpointToBatchSlot(ckpt_slot, batch_slot);
    }

    pub fn encodeSavePrefixCheckpointFromBatchSlot(
        self: *DFlash2MetalSession,
        batch_slot: usize,
        ckpt_slot: usize,
        blit: *metal.BlitEncoder,
    ) MetalError!bool {
        if (batch_slot >= MAX_BATCH_SLOTS or ckpt_slot >= MAX_DFLASH2_PREFIX_CHECKPOINTS) return false;
        self.prefix_checkpoints[ckpt_slot].valid = false;
        self.prefix_checkpoints[ckpt_slot].saved_ctx_len = 0;
        const sl = &(self.batch_slots[batch_slot] orelse return false);
        if (sl.ctx_len == 0) return false;

        const kv_dim = self.weights.config.kvDim();
        const elem_bytes: usize = if (self.kv_f16) @sizeOf(u16) else @sizeOf(f32);
        const ring_bytes: u64 = @intCast(self.ring_cap * kv_dim * elem_bytes);
        const copy_slots = @min(sl.ctx_len, self.ring_cap);
        const copy_bytes: u64 = @intCast(copy_slots * kv_dim * elem_bytes);

        for (self.kv_rings) |*ring| {
            if (ring.k_ckpts[ckpt_slot] == null) {
                ring.k_ckpts[ckpt_slot] = try self.device.allocPrivateTransient(ring_bytes);
            }
            if (ring.v_ckpts[ckpt_slot] == null) {
                ring.v_ckpts[ckpt_slot] = try self.device.allocPrivateTransient(ring_bytes);
            }
        }

        for (self.kv_rings, 0..) |*ring, li| {
            const src_r = &sl.kv_rings[li];
            try blit.copy(&src_r.k_ring, 0, &ring.k_ckpts[ckpt_slot].?, 0, copy_bytes);
            try blit.copy(&src_r.v_ring, 0, &ring.v_ckpts[ckpt_slot].?, 0, copy_bytes);
        }
        self.prefix_checkpoints[ckpt_slot].saved_ctx_len = sl.ctx_len;
        return true;
    }

    pub fn finishSavePrefixCheckpointFromBatchSlot(
        self: *DFlash2MetalSession,
        ckpt_slot: usize,
    ) void {
        if (ckpt_slot >= MAX_DFLASH2_PREFIX_CHECKPOINTS) return;
        self.prefix_checkpoints[ckpt_slot].valid = true;
    }

    /// Blits `batch_slots[batch_slot]`'s live KV rings into `prefix_checkpoints[ckpt_slot]`
    /// in ONE GPU command buffer without disturbing the main live session.
    pub fn savePrefixCheckpointFromBatchSlot(
        self: *DFlash2MetalSession,
        batch_slot: usize,
        ckpt_slot: usize,
    ) MetalError!bool {
        var cmd = try self.device.beginCommandBuffer();
        defer cmd.deinit();
        var blit = try cmd.beginBlitEncoder();
        errdefer blit.end();
        const ok = try self.encodeSavePrefixCheckpointFromBatchSlot(batch_slot, ckpt_slot, &blit);
        blit.end();
        if (!ok) return false;
        _ = try cmd.commitAndWait(null, "dflash2_save_ckpt_from_batch");
        self.finishSavePrefixCheckpointFromBatchSlot(ckpt_slot);
        return true;
    }

    fn ensureBatchScratch(self: *DFlash2MetalSession) DFlash2Error!*BatchScratch {
        if (self.batch_scratch == null) {
            self.batch_scratch = try BatchScratch.init(self);
        }
        return &self.batch_scratch.?;
    }

    fn encodeIngestBatchWaves(
        self: *DFlash2MetalSession,
        enc: *ComputeEncoder,
        slot_indices: []const usize,
        tap_buf: *const Buffer,
        row_offsets: []const usize,
        counts: []const usize,
    ) DFlash2Error!void {
        const b_len = slot_indices.len;
        if (b_len == 0) return;

        const cfg = self.weights.config;
        const d = cfg.hidden_size;
        const fc_in = cfg.fcInDim();
        const kv_dim = cfg.kvDim();
        const n_kv = cfg.num_key_value_heads;
        const hd = cfg.head_dim;
        const tap_row_bytes: u64 = @intCast(fc_in * @sizeOf(f32));
        const kv_layer_stride: u64 = @intCast(self.max_ctx_chunk * kv_dim * @sizeOf(f32));

        var rem_off: [MAX_BATCH_SLOTS]usize = undefined;
        var rem_cnt: [MAX_BATCH_SLOTS]usize = undefined;
        var total_rem: usize = 0;

        for (slot_indices, 0..) |si, bi| {
            var cnt = counts[bi];
            var ro = row_offsets[bi];
            if (cnt > self.ring_cap) {
                const skip = cnt - self.ring_cap;
                self.batch_slots[si].?.ctx_len += skip;
                ro += skip;
                cnt = self.ring_cap;
            }
            rem_off[bi] = ro;
            rem_cnt[bi] = cnt;
            total_rem += cnt;
        }
        if (total_rem == 0) return;

        const step_cap: usize = @min(self.max_ctx_chunk, self.ring_cap);
        while (total_rem > 0) {
            var wave_slots: [MAX_BATCH_SLOTS]usize = undefined;
            var wave_pack_off: [MAX_BATCH_SLOTS]usize = undefined;
            var wave_take: [MAX_BATCH_SLOTS]usize = undefined;
            var wave_ctx_len: [MAX_BATCH_SLOTS]usize = undefined;
            var wave_n: usize = 0;
            var wave_m: usize = 0;

            for (slot_indices, 0..) |si, bi| {
                if (rem_cnt[bi] == 0 or wave_m >= step_cap) continue;
                const take = @min(rem_cnt[bi], step_cap - wave_m);
                wave_slots[wave_n] = si;
                wave_pack_off[wave_n] = wave_m;
                wave_take[wave_n] = take;
                wave_ctx_len[wave_n] = self.batch_slots[si].?.ctx_len;

                try self.qwen38_kernels.encodeCopyF32(
                    enc,
                    BufferSlice.at(tap_buf, @as(u64, @intCast(rem_off[bi])) * tap_row_bytes),
                    BufferSlice.at(&self.ctx_taps_buf, @as(u64, @intCast(wave_m)) * tap_row_bytes),
                    take * fc_in,
                );
                rem_off[bi] += take;
                rem_cnt[bi] -= take;
                total_rem -= take;
                self.batch_slots[si].?.ctx_len += take;
                wave_m += take;
                wave_n += 1;
            }
            enc.memoryBarrier();

            const min_nax_m = self.ingestMinNaxM();
            const use_nax_f16 = self.weights.precision == .i8 and
                wave_m >= min_nax_m and
                self.int8_kernels != null and
                self.int8_kernels.?.hasNaxF16() and
                self.ctx_taps_f16 != null and
                self.ctx_norm_f16 != null;
            const use_small_m = self.weights.precision == .i8 and
                !use_nax_f16 and
                wave_m >= 2 and
                wave_m < min_nax_m and
                self.int8_kernels != null;
            const taps_f16_sl: ?BufferSlice = if (use_nax_f16) BufferSlice.whole(&self.ctx_taps_f16.?) else null;
            const norm_f16_sl: ?BufferSlice = if (use_nax_f16) BufferSlice.whole(&self.ctx_norm_f16.?) else null;

            if (use_nax_f16) {
                try self.int8_kernels.?.encodeCastF32ToF16(enc, BufferSlice.whole(&self.ctx_taps_buf), taps_f16_sl.?, wave_m * fc_in);
                enc.memoryBarrier();
            }
            const q4_fc: ?*const DFlash2Q4Weight = if (self.q4_body) |*q| &q.fc else null;
            try self.encodeIngestLinear(enc, BufferSlice.whole(&self.ctx_taps_buf), taps_f16_sl, &self.weights.fc, q4_fc, BufferSlice.whole(&self.ctx_proj_buf), wave_m, d, fc_in, use_small_m);
            enc.memoryBarrier();
            if (use_nax_f16) {
                try self.photon_kernels.encodeRmsNormToF16(enc, BufferSlice.whole(&self.ctx_proj_buf), BufferSlice.whole(&self.weights.hidden_norm), norm_f16_sl.?, wave_m, d, cfg.rms_norm_eps);
            } else {
                try self.photon_kernels.encodeRmsNorm(enc, BufferSlice.whole(&self.ctx_proj_buf), BufferSlice.whole(&self.weights.hidden_norm), BufferSlice.whole(&self.ctx_norm_buf), wave_m, d, cfg.rms_norm_eps);
            }
            enc.memoryBarrier();

            for (self.weights.layers, 0..) |*lw, li| {
                const k_layer = BufferSlice.at(&self.ctx_k_buf, @as(u64, @intCast(li)) * kv_layer_stride);
                const v_layer = BufferSlice.at(&self.ctx_v_buf, @as(u64, @intCast(li)) * kv_layer_stride);
                const q4_k: ?*const DFlash2Q4Weight = if (self.q4_body) |*q| &q.layers[li].k_proj else null;
                const q4_v: ?*const DFlash2Q4Weight = if (self.q4_body) |*q| &q.layers[li].v_proj else null;
                try self.encodeIngestLinear(enc, BufferSlice.whole(&self.ctx_norm_buf), norm_f16_sl, &lw.k_proj, q4_k, k_layer, wave_m, kv_dim, d, use_small_m);
                try self.encodeIngestLinear(enc, BufferSlice.whole(&self.ctx_norm_buf), norm_f16_sl, &lw.v_proj, q4_v, v_layer, wave_m, kv_dim, d, use_small_m);
            }
            enc.memoryBarrier();

            if (self.kv_f16 and hd <= 256) {
                for (self.weights.layers, 0..) |*lw, li| {
                    const k_layer_off: u64 = @as(u64, @intCast(li)) * kv_layer_stride;
                    for (0..wave_n) |wi| {
                        const ring = &self.batch_slots[wave_slots[wi]].?.kv_rings[li];
                        const row_off_b: u64 = @as(u64, @intCast(wave_pack_off[wi] * kv_dim * @sizeOf(f32)));
                        try self.dflash2_kernels.encodeIngestKnormRopeAppendF16(
                            enc,
                            BufferSlice.at(&self.ctx_k_buf, k_layer_off + row_off_b),
                            BufferSlice.at(&self.ctx_v_buf, k_layer_off + row_off_b),
                            BufferSlice.whole(&lw.k_norm),
                            BufferSlice.whole(&ring.k_ring),
                            BufferSlice.whole(&ring.v_ring),
                            wave_take[wi],
                            n_kv,
                            hd,
                            wave_ctx_len[wi],
                            self.ring_cap,
                            cfg.rms_norm_eps,
                            cfg.rope_theta,
                        );
                    }
                }
                enc.memoryBarrier();
            } else {
                for (self.weights.layers, 0..) |*lw, li| {
                    const k_layer = BufferSlice.at(&self.ctx_k_buf, @as(u64, @intCast(li)) * kv_layer_stride);
                    try self.photon_kernels.encodeRmsNorm(enc, k_layer, BufferSlice.whole(&lw.k_norm), k_layer, wave_m * n_kv, hd, cfg.rms_norm_eps);
                }
                enc.memoryBarrier();
                for (0..self.weights.layers.len) |li| {
                    const k_layer_off: u64 = @as(u64, @intCast(li)) * kv_layer_stride;
                    for (0..wave_n) |wi| {
                        const row_off_b: u64 = @as(u64, @intCast(wave_pack_off[wi] * kv_dim * @sizeOf(f32)));
                        try self.photon_kernels.encodeRopeInPlace(
                            enc,
                            BufferSlice.at(&self.ctx_k_buf, k_layer_off + row_off_b),
                            wave_take[wi],
                            n_kv,
                            hd,
                            wave_ctx_len[wi],
                            cfg.rope_theta,
                        );
                    }
                }
                enc.memoryBarrier();
                for (0..self.weights.layers.len) |li| {
                    const k_layer_off: u64 = @as(u64, @intCast(li)) * kv_layer_stride;
                    for (0..wave_n) |wi| {
                        const ring = &self.batch_slots[wave_slots[wi]].?.kv_rings[li];
                        const row_off_b: u64 = @as(u64, @intCast(wave_pack_off[wi] * kv_dim * @sizeOf(f32)));
                        const k_sl = BufferSlice.at(&self.ctx_k_buf, k_layer_off + row_off_b);
                        const v_sl = BufferSlice.at(&self.ctx_v_buf, k_layer_off + row_off_b);
                        if (self.kv_f16) {
                            try self.dflash2_kernels.encodeKvRingOp(enc, BufferSlice.whole(&ring.k_ring), BufferSlice.whole(&ring.v_ring), k_sl, v_sl, wave_take[wi], n_kv, hd, wave_ctx_len[wi], self.ring_cap, 0);
                        } else {
                            try self.dflash2_kernels.encodeKvRingOpF32(enc, BufferSlice.whole(&ring.k_ring), BufferSlice.whole(&ring.v_ring), k_sl, v_sl, wave_take[wi], n_kv, hd, wave_ctx_len[wi], self.ring_cap, 0);
                        }
                    }
                }
                enc.memoryBarrier();
            }
        }
    }

    /// Batched context ingestion across `B` active slots from a shared device-resident tap buffer
    /// `[*, num_taps * D]`. Packs all slots' slices into chunks of `<= max_ctx_chunk`, reading
    /// DFlash-2's `fc` and 5L `k_proj`/`v_proj` weights ONCE per chunk, then scatters into per-slot
    /// KV rings concurrently with each slot's own `ctx_len` RoPE offset!
    pub fn ingestBatchTargetContextGpu(
        self: *DFlash2MetalSession,
        slot_indices: []const usize,
        tap_buf: *const Buffer,
        row_offsets: []const usize,
        counts: []const usize,
    ) DFlash2Error!void {
        const b_len = slot_indices.len;
        if (b_len == 0) return;
        if (b_len > MAX_BATCH_SLOTS or row_offsets.len != b_len or counts.len != b_len) return error.InvalidConfig;

        var has_work = false;
        var prev_ctx: [MAX_BATCH_SLOTS]usize = undefined;
        for (slot_indices, 0..) |si, bi| {
            try self.ensureBatchSlot(si);
            prev_ctx[bi] = self.batch_slots[si].?.ctx_len;
            if (counts[bi] > 0) has_work = true;
        }
        if (!has_work) return;
        try self.ensureQ4Body();

        var cmd = try self.device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoderConcurrent();
        errdefer enc.end();
        errdefer {
            for (slot_indices, 0..) |si, bi| {
                self.batch_slots[si].?.ctx_len = prev_ctx[bi];
            }
        }

        try self.encodeIngestBatchWaves(&enc, slot_indices, tap_buf, row_offsets, counts);

        enc.end();
        _ = try cmd.commitAndWait(null, "dflash2_ingest_batch_ctx");
    }

    fn encodeBatchCoreLinear(
        self: *const DFlash2MetalSession,
        enc: *ComputeEncoder,
        x_f32: BufferSlice,
        x_f16: ?BufferSlice,
        w: *const MetalLinearWeight,
        q4_w: ?*const DFlash2Q4Weight,
        out: BufferSlice,
        m: usize,
        n: usize,
        k: usize,
    ) MetalError!void {
        // Roofline crossover on Apple10 NAX: for M <= 32, Q4-G64 (0.53 B/weight) is memory-BW bound
        // and 1.3x-1.9x faster than I8; for M > 32, zero-SRAM direct I8 NAX (32x32_sg4_k128) is
        // compute-bound and beats Q4 software nibble unpacking.
        if (x_f16 != null and q4_w != null and m <= 32 and (k % 64) == 0) {
            const qw = q4_w.?;
            if (m <= 16 and self.dflash2_kernels.hasNaxQ4M16()) {
                return self.dflash2_kernels.encodeNaxQ4M16(enc, x_f16.?, qw.wSlice(), qw.sbSlice(), out, m, n, k);
            }
            if (m > 16 and self.dflash2_kernels.hasNaxQ4M32()) {
                return self.dflash2_kernels.encodeNaxQ4M32(enc, x_f16.?, qw.wSlice(), qw.sbSlice(), out, m, n, k);
            }
        }
        if (x_f16 != null and w.* == .i8 and !w.i8.is_hint8 and w.i8.scheme == .per_row and (n % 32) == 0 and (k % 64) == 0) {
            if (m <= 16 and self.dflash2_kernels.hasNaxM16()) {
                return self.dflash2_kernels.encodeNaxM16(enc, x_f16.?, w.i8.weightsSlice(), w.i8.scalesSlice(), out, m, n, k);
            }
            if (m > 16 and self.dflash2_kernels.hasNaxM32()) {
                return self.dflash2_kernels.encodeNaxM32(enc, x_f16.?, w.i8.weightsSlice(), w.i8.scalesSlice(), out, m, n, k);
            }
        }
        return gdn_metal.encodeLinearDispatch(self.photon_kernels, self.qwen38_kernels, self.int8_kernels, enc, x_f32, x_f16, w, out, m, n, k);
    }

    fn encodeBatchCoreLinearW8A8(
        self: *const DFlash2MetalSession,
        enc: *ComputeEncoder,
        x_i8: BufferSlice,
        x_scales: BufferSlice,
        w: *const MetalLinearWeight,
        out: BufferSlice,
        m: usize,
        n: usize,
        k: usize,
    ) MetalError!void {
        return self.dflash2_kernels.encodeNaxW8A8PcSg8K64(enc, x_i8, x_scales, w.i8.weightsSlice(), w.i8.scalesSlice(), out, m, n, k);
    }

    fn encodeDraftBatchBody(
        self: *DFlash2MetalSession,
        enc: *ComputeEncoder,
        bs: *BatchScratch,
        slot_indices: []const usize,
        b: usize,
        dl: usize,
        target_shared: TargetSharedRef,
        logits_b: *const Buffer,
        v_range: ResolvedVocabRange,
    ) DFlash2Error!void {
        const b_len = slot_indices.len;
        const cfg = self.weights.config;
        const total_b = b_len * b;
        const total_dl = b_len * dl;
        const d = cfg.hidden_size;
        const ff = cfg.intermediate_size;
        const n_heads = cfg.num_attention_heads;
        const n_kv = cfg.num_key_value_heads;
        const hd = cfg.head_dim;
        const q_dim = cfg.qDim();
        const kv_dim = cfg.kvDim();
        const cproj = cfg.convProjOutDim();

        const use_nax_f16 = self.weights.precision == .i8 and
            total_b >= Int8KernelLib.nax_f16_min_m and
            self.int8_kernels != null and
            self.int8_kernels.?.hasNaxF16() and
            bs.core_f16 != null;
        const core_f16_sl: ?BufferSlice = if (use_nax_f16) BufferSlice.whole(&bs.core_f16.?) else null;
        const core_ff_f16_sl: ?BufferSlice = if (use_nax_f16 and bs.core_ff_f16 != null) BufferSlice.whole(&bs.core_ff_f16.?) else null;
        const use_noise_f16 = self.weights.precision == .i8 and
            total_dl >= Int8KernelLib.nax_f16_min_m and
            self.int8_kernels != null and
            self.int8_kernels.?.hasNaxF16() and
            bs.core_f16 != null;
        const noise_f16_sl: ?BufferSlice = if (use_noise_f16) BufferSlice.whole(&bs.core_f16.?) else null;
        const use_dflash2_nax_batch = use_nax_f16 and
            (d % 64) == 0 and
            (q_dim % 64) == 0 and
            (kv_dim % 64) == 0 and
            (ff % 64) == 0 and
            (cproj % 32) == 0 and
            (if (total_b <= 16) self.dflash2_kernels.hasNaxM16() else self.dflash2_kernels.hasNaxM32());
        const q4_body_opt: ?*const DFlash2Q4Body = if (self.q4_body) |*q| q else null;
        const use_dflash2_q4_batch = use_nax_f16 and
            q4_body_opt != null and
            total_b <= 32 and
            (d % 64) == 0 and
            (q_dim % 64) == 0 and
            (kv_dim % 64) == 0 and
            (ff % 64) == 0 and
            (if (total_b <= 16) self.dflash2_kernels.hasNaxQ4M16() else self.dflash2_kernels.hasNaxQ4M32());
        // For M > 32 (B>=3..8 heavy batched drafting), Apple10 INT8xINT8 NAX runs at ~1.07x-1.42x the
        // throughput of FP16xINT8 while halving activation bandwidth (1 B vs 2 B). Keep M <= 32 on
        // W8A16 to avoid 25 extra per-layer quantize dispatches/barriers and activation rounding.
        const use_dflash2_w8a8_batch = use_dflash2_nax_batch and
            !use_dflash2_q4_batch and
            total_b > 32 and
            bs.core_i8 != null and
            bs.core_i8_scales != null and
            self.dflash2_kernels.hasNaxW8A8Batch();
        const core_i8_sl: ?BufferSlice = if (use_dflash2_w8a8_batch) BufferSlice.whole(&bs.core_i8.?) else null;
        const core_i8_sc_sl: ?BufferSlice = if (use_dflash2_w8a8_batch) BufferSlice.whole(&bs.core_i8_scales.?) else null;

        var slot_ctx_lens: [MAX_BATCH_SLOTS]usize = @splat(0);
        for (slot_indices, 0..) |si, bi| {
            slot_ctx_lens[bi] = self.batch_slots[si].?.ctx_len;
        }

        const slot_po_bytes: u64 = @intCast(MAX_DFLASH2_SWA_SPLITS * self.block_size * q_dim * @sizeOf(f32));
        const slot_pml_bytes: u64 = @intCast(MAX_DFLASH2_SWA_SPLITS * self.block_size * n_heads * 2 * @sizeOf(f32));

        // 1. Batched target embed_tokens lookup across all `B * b` rows
        switch (target_shared.embed_tokens) {
            .f32 => |emb| try self.photon_kernels.encodeEmbedLookup(enc, BufferSlice.whole(&bs.tok_buf), emb, BufferSlice.whole(&bs.x_buf), total_b, cfg.vocab_size, d),
            .f16 => |emb| try self.qwen38_kernels.encodeEmbedLookupF16(enc, BufferSlice.whole(&bs.tok_buf), emb, BufferSlice.whole(&bs.x_buf), total_b, cfg.vocab_size, d),
            .affine_u8_g64 => |emb| try self.dflash2_kernels.encodeEmbedLookupA8G64(enc, BufferSlice.whole(&bs.tok_buf), emb.weight, emb.scales, emb.biases, BufferSlice.whole(&bs.x_buf), total_b, d),
        }
        enc.memoryBarrier();

        // 2. Layer 0 input_layernorm across all `total_b` rows
        try self.dflash2_kernels.encodeRmsNormDual(
            enc,
            BufferSlice.whole(&bs.x_buf),
            BufferSlice.whole(&self.weights.layers[0].input_layernorm),
            BufferSlice.whole(&bs.normed_buf),
            core_f16_sl,
            total_b,
            d,
            cfg.rms_norm_eps,
        );
        enc.memoryBarrier();

        // 3. 5-layer DFlash-2 stack: ALL GEMMs read weights ONCE across `total_b` rows,
        //    and conv2 / QK-RoPE / post-conv-norm each execute as ONE single batched dispatch!
        for (self.weights.layers, 0..) |*lw, li| {
            const q4_l: ?*const DFlash2Q4Layer = if (q4_body_opt) |qb| &qb.layers[li] else null;
            const q4_acp: ?*const DFlash2Q4Weight = if (q4_l) |ql| &ql.attn_conv_proj else null;
            if (use_dflash2_w8a8_batch) {
                try self.dflash2_kernels.encodeQuantizeRowF16ToI8Pc(enc, core_f16_sl.?, core_i8_sl.?, core_i8_sc_sl.?, total_b, d);
                enc.memoryBarrier();
                try self.encodeBatchCoreLinearW8A8(enc, core_i8_sl.?, core_i8_sc_sl.?, &lw.attn_conv_proj, BufferSlice.whole(&bs.conv_delta_buf), total_b, cproj, d);
            } else {
                try self.encodeBatchCoreLinear(enc, BufferSlice.whole(&bs.normed_buf), core_f16_sl, &lw.attn_conv_proj, q4_acp, BufferSlice.whole(&bs.conv_delta_buf), total_b, cproj, d);
            }
            enc.memoryBarrier();

            if (use_nax_f16) {
                try self.dflash2_kernels.encodeDynConv2PreBatchF16(
                    enc,
                    BufferSlice.whole(&bs.normed_buf),
                    BufferSlice.whole(&lw.attn_conv_base),
                    BufferSlice.whole(&bs.conv_delta_buf),
                    core_f16_sl.?,
                    b_len,
                    b,
                    d,
                    cfg.conv_group_size,
                );
            } else {
                for (0..b_len) |bi| {
                    const n_off: u64 = @intCast(bi * b * d * @sizeOf(f32));
                    const cd_off: u64 = @intCast(bi * b * cproj * @sizeOf(f32));
                    try self.dflash2_kernels.encodeDynConv2(
                        enc,
                        BufferSlice.at(&bs.normed_buf, n_off),
                        BufferSlice.whole(&lw.attn_conv_base),
                        BufferSlice.at(&bs.conv_delta_buf, cd_off),
                        null,
                        BufferSlice.at(&bs.conv_pre_buf, n_off),
                        b,
                        d,
                        cfg.conv_group_size,
                        0,
                    );
                }
            }
            enc.memoryBarrier();

            if (use_dflash2_q4_batch) {
                const ql = q4_l.?;
                if (total_b <= 16) {
                    try self.dflash2_kernels.encodeNaxQ4QkvM16(enc, core_f16_sl.?, ql.q_proj.wSlice(), ql.q_proj.sbSlice(), ql.k_proj.wSlice(), ql.k_proj.sbSlice(), ql.v_proj.wSlice(), ql.v_proj.sbSlice(), BufferSlice.whole(&bs.q_buf), BufferSlice.whole(&bs.k_noise_buf), BufferSlice.whole(&bs.v_noise_buf), total_b, q_dim, kv_dim, d);
                } else {
                    try self.dflash2_kernels.encodeNaxQ4QkvM32(enc, core_f16_sl.?, ql.q_proj.wSlice(), ql.q_proj.sbSlice(), ql.k_proj.wSlice(), ql.k_proj.sbSlice(), ql.v_proj.wSlice(), ql.v_proj.sbSlice(), BufferSlice.whole(&bs.q_buf), BufferSlice.whole(&bs.k_noise_buf), BufferSlice.whole(&bs.v_noise_buf), total_b, q_dim, kv_dim, d);
                }
            } else if (use_dflash2_w8a8_batch) {
                try self.dflash2_kernels.encodeQuantizeRowF16ToI8Pc(enc, core_f16_sl.?, core_i8_sl.?, core_i8_sc_sl.?, total_b, d);
                enc.memoryBarrier();
                try self.dflash2_kernels.encodeNaxW8A8PcQkvM32(enc, core_i8_sl.?, core_i8_sc_sl.?, lw.q_proj.i8.weightsSlice(), lw.q_proj.i8.scalesSlice(), lw.k_proj.i8.weightsSlice(), lw.k_proj.i8.scalesSlice(), lw.v_proj.i8.weightsSlice(), lw.v_proj.i8.scalesSlice(), BufferSlice.whole(&bs.q_buf), BufferSlice.whole(&bs.k_noise_buf), BufferSlice.whole(&bs.v_noise_buf), total_b, q_dim, kv_dim, d);
            } else if (use_dflash2_nax_batch) {
                if (total_b <= 16) {
                    try self.dflash2_kernels.encodeNaxQkvM16(enc, core_f16_sl.?, lw.q_proj.i8.weightsSlice(), lw.q_proj.i8.scalesSlice(), lw.k_proj.i8.weightsSlice(), lw.k_proj.i8.scalesSlice(), lw.v_proj.i8.weightsSlice(), lw.v_proj.i8.scalesSlice(), BufferSlice.whole(&bs.q_buf), BufferSlice.whole(&bs.k_noise_buf), BufferSlice.whole(&bs.v_noise_buf), total_b, q_dim, kv_dim, d);
                } else {
                    try self.dflash2_kernels.encodeNaxQkvM32(enc, core_f16_sl.?, lw.q_proj.i8.weightsSlice(), lw.q_proj.i8.scalesSlice(), lw.k_proj.i8.weightsSlice(), lw.k_proj.i8.scalesSlice(), lw.v_proj.i8.weightsSlice(), lw.v_proj.i8.scalesSlice(), BufferSlice.whole(&bs.q_buf), BufferSlice.whole(&bs.k_noise_buf), BufferSlice.whole(&bs.v_noise_buf), total_b, q_dim, kv_dim, d);
                }
            } else {
                try gdn_metal.encodeLinearDispatch(self.photon_kernels, self.qwen38_kernels, self.int8_kernels, enc, BufferSlice.whole(&bs.conv_pre_buf), core_f16_sl, &lw.q_proj, BufferSlice.whole(&bs.q_buf), total_b, q_dim, d);
                try gdn_metal.encodeLinearDispatch(self.photon_kernels, self.qwen38_kernels, self.int8_kernels, enc, BufferSlice.whole(&bs.conv_pre_buf), core_f16_sl, &lw.k_proj, BufferSlice.whole(&bs.k_noise_buf), total_b, kv_dim, d);
                try gdn_metal.encodeLinearDispatch(self.photon_kernels, self.qwen38_kernels, self.int8_kernels, enc, BufferSlice.whole(&bs.conv_pre_buf), core_f16_sl, &lw.v_proj, BufferSlice.whole(&bs.v_noise_buf), total_b, kv_dim, d);
            }
            enc.memoryBarrier();

            if (hd == 128) {
                try self.dflash2_kernels.encodeQkRmsNormRopeHd128Batch(
                    enc,
                    BufferSlice.whole(&bs.q_buf),
                    BufferSlice.whole(&bs.k_noise_buf),
                    BufferSlice.whole(&lw.q_norm),
                    BufferSlice.whole(&lw.k_norm),
                    b_len,
                    b,
                    n_heads,
                    n_kv,
                    slot_ctx_lens[0..b_len],
                    cfg.rms_norm_eps,
                    cfg.rope_theta,
                );
                enc.memoryBarrier();
            } else {
                for (slot_indices, 0..) |si, bi| {
                    const ctx_len = self.batch_slots[si].?.ctx_len;
                    const q_sl = BufferSlice.at(&bs.q_buf, @intCast(bi * b * q_dim * @sizeOf(f32)));
                    const k_sl = BufferSlice.at(&bs.k_noise_buf, @intCast(bi * b * kv_dim * @sizeOf(f32)));
                    if (hd <= 256) {
                        try self.dflash2_kernels.encodeQkRmsNormRope(enc, q_sl, k_sl, BufferSlice.whole(&lw.q_norm), BufferSlice.whole(&lw.k_norm), b, n_heads, n_kv, hd, ctx_len, cfg.rms_norm_eps, cfg.rope_theta);
                    } else {
                        try self.photon_kernels.encodeRmsNorm(enc, q_sl, BufferSlice.whole(&lw.q_norm), q_sl, b * n_heads, hd, cfg.rms_norm_eps);
                        try self.photon_kernels.encodeRmsNorm(enc, k_sl, BufferSlice.whole(&lw.k_norm), k_sl, b * n_kv, hd, cfg.rms_norm_eps);
                    }
                }
                enc.memoryBarrier();
                if (hd > 256) {
                    for (slot_indices, 0..) |si, bi| {
                        const ctx_len = self.batch_slots[si].?.ctx_len;
                        try self.photon_kernels.encodeRopeInPlace(enc, BufferSlice.at(&bs.q_buf, @intCast(bi * b * q_dim * @sizeOf(f32))), b, n_heads, hd, ctx_len, cfg.rope_theta);
                        try self.photon_kernels.encodeRopeInPlace(enc, BufferSlice.at(&bs.k_noise_buf, @intCast(bi * b * kv_dim * @sizeOf(f32))), b, n_kv, hd, ctx_len, cfg.rope_theta);
                    }
                    enc.memoryBarrier();
                }
            }

            // Concurrent Per-Slot Non-Causal SWA SDPA: all `B` slots run Stage 1 concurrently into
            // disjoint per-slot `swa_partial_o/ml`, share ONE barrier, then run Stage 2 combine concurrently!
            var sdpa_wrote_f16 = false;
            if (!self.kv_f16) {
                for (slot_indices, 0..) |si, bi| {
                    const sl = &self.batch_slots[si].?;
                    const ring = &sl.kv_rings[li];
                    const q_sl = BufferSlice.at(&bs.q_buf, @intCast(bi * b * q_dim * @sizeOf(f32)));
                    const k_sl = BufferSlice.at(&bs.k_noise_buf, @intCast(bi * b * kv_dim * @sizeOf(f32)));
                    const v_sl = BufferSlice.at(&bs.v_noise_buf, @intCast(bi * b * kv_dim * @sizeOf(f32)));
                    const ao_sl = BufferSlice.at(&bs.attn_out_buf, @intCast(bi * b * q_dim * @sizeOf(f32)));
                    try self.dflash2_kernels.encodeNonCausalSwaSdpaF32(enc, q_sl, BufferSlice.whole(&ring.k_ring), BufferSlice.whole(&ring.v_ring), k_sl, v_sl, ao_sl, b, sl.ctx_len, self.ring_cap, n_heads, n_kv, hd);
                }
            } else if (hd == 128 and ((use_nax_f16 and self.dflash2_kernels.hasNaxSdpaF16Out()) or self.dflash2_kernels.hasNaxSdpa())) {
                const f16_out = use_nax_f16 and self.dflash2_kernels.hasNaxSdpaF16Out();
                sdpa_wrote_f16 = f16_out;
                var slot_eff_splits: [MAX_BATCH_SLOTS]usize = @splat(1);
                var any_split = false;

                for (slot_indices, 0..) |si, bi| {
                    const sl = &self.batch_slots[si].?;
                    const ring = &sl.kv_rings[li];
                    const q_sl = BufferSlice.at(&bs.q_buf, @intCast(bi * b * q_dim * @sizeOf(f32)));
                    const k_sl = BufferSlice.at(&bs.k_noise_buf, @intCast(bi * b * kv_dim * @sizeOf(f32)));
                    const v_sl = BufferSlice.at(&bs.v_noise_buf, @intCast(bi * b * kv_dim * @sizeOf(f32)));
                    const out_sl = if (f16_out)
                        BufferSlice.at(&bs.core_f16.?, @intCast(bi * b * q_dim * @sizeOf(u16)))
                    else
                        BufferSlice.at(&bs.attn_out_buf, @intCast(bi * b * q_dim * @sizeOf(f32)));
                    const po_sl: ?BufferSlice = if (bs.swa_partial_o) |*buf| BufferSlice.at(buf, @as(u64, @intCast(bi)) * slot_po_bytes) else null;
                    const pml_sl: ?BufferSlice = if (bs.swa_partial_ml) |*buf| BufferSlice.at(buf, @as(u64, @intCast(bi)) * slot_pml_bytes) else null;
                    const win_len = @min(sl.ctx_len, self.ring_cap);
                    const total_kv = win_len + b;
                    const req_splits: usize = if (total_kv <= 128) 1 else if (total_kv <= 512) 4 else 16;
                    const eff_splits = try self.dflash2_kernels.encodeNonCausalSwaSdpaNaxHd128Stage1(
                        enc,
                        q_sl,
                        BufferSlice.whole(&ring.k_ring),
                        BufferSlice.whole(&ring.v_ring),
                        k_sl,
                        v_sl,
                        out_sl,
                        po_sl,
                        pml_sl,
                        b,
                        sl.ctx_len,
                        self.ring_cap,
                        n_heads,
                        n_kv,
                        req_splits,
                        f16_out,
                    );
                    slot_eff_splits[bi] = eff_splits;
                    if (eff_splits > 1) any_split = true;
                }
                if (any_split) {
                    enc.memoryBarrier();
                    for (0..b_len) |bi| {
                        if (slot_eff_splits[bi] <= 1) continue;
                        const out_sl = if (f16_out)
                            BufferSlice.at(&bs.core_f16.?, @intCast(bi * b * q_dim * @sizeOf(u16)))
                        else
                            BufferSlice.at(&bs.attn_out_buf, @intCast(bi * b * q_dim * @sizeOf(f32)));
                        try self.dflash2_kernels.encodeNonCausalSwaSdpaSplitCombine(
                            enc,
                            BufferSlice.at(&bs.swa_partial_o.?, @as(u64, @intCast(bi)) * slot_po_bytes),
                            BufferSlice.at(&bs.swa_partial_ml.?, @as(u64, @intCast(bi)) * slot_pml_bytes),
                            out_sl,
                            b,
                            n_heads,
                            slot_eff_splits[bi],
                            f16_out,
                        );
                    }
                }
            } else {
                for (slot_indices, 0..) |si, bi| {
                    const sl = &self.batch_slots[si].?;
                    const ring = &sl.kv_rings[li];
                    const q_sl = BufferSlice.at(&bs.q_buf, @intCast(bi * b * q_dim * @sizeOf(f32)));
                    const k_sl = BufferSlice.at(&bs.k_noise_buf, @intCast(bi * b * kv_dim * @sizeOf(f32)));
                    const v_sl = BufferSlice.at(&bs.v_noise_buf, @intCast(bi * b * kv_dim * @sizeOf(f32)));
                    const ao_sl = BufferSlice.at(&bs.attn_out_buf, @intCast(bi * b * q_dim * @sizeOf(f32)));
                    try self.dflash2_kernels.encodeNonCausalSwaSdpa(enc, q_sl, BufferSlice.whole(&ring.k_ring), BufferSlice.whole(&ring.v_ring), k_sl, v_sl, ao_sl, b, sl.ctx_len, self.ring_cap, n_heads, n_kv, hd);
                }
            }
            enc.memoryBarrier();

            if (use_nax_f16 and !sdpa_wrote_f16) {
                try self.int8_kernels.?.encodeCastF32ToF16(enc, BufferSlice.whole(&bs.attn_out_buf), core_f16_sl.?, total_b * q_dim);
                enc.memoryBarrier();
            }
            const q4_o: ?*const DFlash2Q4Weight = if (q4_l) |ql| &ql.o_proj else null;
            if (use_dflash2_w8a8_batch) {
                try self.dflash2_kernels.encodeQuantizeRowF16ToI8Pc(enc, core_f16_sl.?, core_i8_sl.?, core_i8_sc_sl.?, total_b, q_dim);
                enc.memoryBarrier();
                try self.encodeBatchCoreLinearW8A8(enc, core_i8_sl.?, core_i8_sc_sl.?, &lw.o_proj, BufferSlice.whole(&bs.sub_out_buf), total_b, d, q_dim);
            } else {
                try self.encodeBatchCoreLinear(enc, BufferSlice.whole(&bs.attn_out_buf), core_f16_sl, &lw.o_proj, q4_o, BufferSlice.whole(&bs.sub_out_buf), total_b, d, q_dim);
            }
            enc.memoryBarrier();

            try self.dflash2_kernels.encodeDynConv2PostRmsNormDualBatch(
                enc,
                BufferSlice.whole(&bs.sub_out_buf),
                BufferSlice.whole(&lw.attn_conv_base),
                BufferSlice.whole(&bs.conv_delta_buf),
                BufferSlice.whole(&bs.x_buf),
                BufferSlice.whole(&lw.post_attention_layernorm),
                BufferSlice.whole(&bs.normed_buf),
                core_f16_sl,
                null,
                b_len,
                b,
                d,
                cfg.conv_group_size,
                cfg.rms_norm_eps,
                0,
                b,
            );
            enc.memoryBarrier();

            const q4_mcp: ?*const DFlash2Q4Weight = if (q4_l) |ql| &ql.mlp_conv_proj else null;
            if (use_dflash2_w8a8_batch) {
                try self.dflash2_kernels.encodeQuantizeRowF16ToI8Pc(enc, core_f16_sl.?, core_i8_sl.?, core_i8_sc_sl.?, total_b, d);
                enc.memoryBarrier();
                try self.encodeBatchCoreLinearW8A8(enc, core_i8_sl.?, core_i8_sc_sl.?, &lw.mlp_conv_proj, BufferSlice.whole(&bs.conv_delta_buf), total_b, cproj, d);
            } else {
                try self.encodeBatchCoreLinear(enc, BufferSlice.whole(&bs.normed_buf), core_f16_sl, &lw.mlp_conv_proj, q4_mcp, BufferSlice.whole(&bs.conv_delta_buf), total_b, cproj, d);
            }
            enc.memoryBarrier();

            if (use_nax_f16) {
                try self.dflash2_kernels.encodeDynConv2PreBatchF16(
                    enc,
                    BufferSlice.whole(&bs.normed_buf),
                    BufferSlice.whole(&lw.mlp_conv_base),
                    BufferSlice.whole(&bs.conv_delta_buf),
                    core_f16_sl.?,
                    b_len,
                    b,
                    d,
                    cfg.conv_group_size,
                );
            } else {
                for (0..b_len) |bi| {
                    const n_off: u64 = @intCast(bi * b * d * @sizeOf(f32));
                    const cd_off: u64 = @intCast(bi * b * cproj * @sizeOf(f32));
                    try self.dflash2_kernels.encodeDynConv2(enc, BufferSlice.at(&bs.normed_buf, n_off), BufferSlice.whole(&lw.mlp_conv_base), BufferSlice.at(&bs.conv_delta_buf, cd_off), null, BufferSlice.at(&bs.conv_pre_buf, n_off), b, d, cfg.conv_group_size, 0);
                }
            }
            enc.memoryBarrier();

            const q4_down: ?*const DFlash2Q4Weight = if (q4_l) |ql| &ql.down_proj else null;
            if (use_dflash2_q4_batch and core_ff_f16_sl != null) {
                const ql = q4_l.?;
                if (total_b > 16) {
                    try self.dflash2_kernels.encodeNaxQ4SwigluM32F16(enc, core_f16_sl.?, ql.gate_proj.wSlice(), ql.gate_proj.sbSlice(), ql.up_proj.wSlice(), ql.up_proj.sbSlice(), core_ff_f16_sl.?, total_b, ff, d);
                } else {
                    try self.dflash2_kernels.encodeNaxQ4SwigluM16F16(enc, core_f16_sl.?, ql.gate_proj.wSlice(), ql.gate_proj.sbSlice(), ql.up_proj.wSlice(), ql.up_proj.sbSlice(), core_ff_f16_sl.?, total_b, ff, d);
                }
                enc.memoryBarrier();

                try self.encodeBatchCoreLinear(enc, BufferSlice.whole(&bs.ffn_gate_buf), core_ff_f16_sl, &lw.down_proj, q4_down, BufferSlice.whole(&bs.sub_out_buf), total_b, d, ff);
                enc.memoryBarrier();
            } else if (use_dflash2_w8a8_batch and core_ff_f16_sl != null) {
                try self.dflash2_kernels.encodeQuantizeRowF16ToI8Pc(enc, core_f16_sl.?, core_i8_sl.?, core_i8_sc_sl.?, total_b, d);
                enc.memoryBarrier();
                try self.dflash2_kernels.encodeNaxW8A8PcSwigluM32F16(enc, core_i8_sl.?, core_i8_sc_sl.?, lw.gate_proj.i8.weightsSlice(), lw.gate_proj.i8.scalesSlice(), lw.up_proj.i8.weightsSlice(), lw.up_proj.i8.scalesSlice(), core_ff_f16_sl.?, total_b, ff, d);
                enc.memoryBarrier();
                try self.dflash2_kernels.encodeQuantizeRowF16ToI8Pc(enc, core_ff_f16_sl.?, core_i8_sl.?, core_i8_sc_sl.?, total_b, ff);
                enc.memoryBarrier();
                try self.encodeBatchCoreLinearW8A8(enc, core_i8_sl.?, core_i8_sc_sl.?, &lw.down_proj, BufferSlice.whole(&bs.sub_out_buf), total_b, d, ff);
                enc.memoryBarrier();
            } else if (use_dflash2_nax_batch and core_ff_f16_sl != null) {
                if (total_b > 16 and (d % 128) == 0 and self.dflash2_kernels.hasNaxM32()) {
                    try self.dflash2_kernels.encodeNaxSwigluM32F16(enc, core_f16_sl.?, lw.gate_proj.i8.weightsSlice(), lw.gate_proj.i8.scalesSlice(), lw.up_proj.i8.weightsSlice(), lw.up_proj.i8.scalesSlice(), core_ff_f16_sl.?, total_b, ff, d);
                } else {
                    try self.dflash2_kernels.encodeNaxSwigluM16F16(enc, core_f16_sl.?, lw.gate_proj.i8.weightsSlice(), lw.gate_proj.i8.scalesSlice(), lw.up_proj.i8.weightsSlice(), lw.up_proj.i8.scalesSlice(), core_ff_f16_sl.?, total_b, ff, d);
                }
                enc.memoryBarrier();

                try self.encodeBatchCoreLinear(enc, BufferSlice.whole(&bs.ffn_gate_buf), core_ff_f16_sl, &lw.down_proj, null, BufferSlice.whole(&bs.sub_out_buf), total_b, d, ff);
                enc.memoryBarrier();
            } else {
                try gdn_metal.encodeLinearDispatch(self.photon_kernels, self.qwen38_kernels, self.int8_kernels, enc, BufferSlice.whole(&bs.conv_pre_buf), core_f16_sl, &lw.gate_proj, BufferSlice.whole(&bs.ffn_gate_buf), total_b, ff, d);
                try gdn_metal.encodeLinearDispatch(self.photon_kernels, self.qwen38_kernels, self.int8_kernels, enc, BufferSlice.whole(&bs.conv_pre_buf), core_f16_sl, &lw.up_proj, BufferSlice.whole(&bs.ffn_up_buf), total_b, ff, d);
                enc.memoryBarrier();

                if (use_nax_f16) {
                    try self.photon_kernels.encodeSiluMulToF16(enc, BufferSlice.whole(&bs.ffn_gate_buf), BufferSlice.whole(&bs.ffn_up_buf), core_f16_sl.?, total_b * ff);
                } else {
                    try self.photon_kernels.encodeSiluMul(enc, BufferSlice.whole(&bs.ffn_gate_buf), BufferSlice.whole(&bs.ffn_up_buf), BufferSlice.whole(&bs.ffn_gate_buf), total_b * ff);
                }
                enc.memoryBarrier();

                try self.encodeBatchCoreLinear(enc, BufferSlice.whole(&bs.ffn_gate_buf), core_f16_sl, &lw.down_proj, q4_down, BufferSlice.whole(&bs.sub_out_buf), total_b, d, ff);
                enc.memoryBarrier();
            }

            if (li + 1 < self.weights.layers.len) {
                try self.dflash2_kernels.encodeDynConv2PostRmsNormDualBatch(
                    enc,
                    BufferSlice.whole(&bs.sub_out_buf),
                    BufferSlice.whole(&lw.mlp_conv_base),
                    BufferSlice.whole(&bs.conv_delta_buf),
                    BufferSlice.whole(&bs.x_buf),
                    BufferSlice.whole(&self.weights.layers[li + 1].input_layernorm),
                    BufferSlice.whole(&bs.normed_buf),
                    core_f16_sl,
                    null,
                    b_len,
                    b,
                    d,
                    cfg.conv_group_size,
                    cfg.rms_norm_eps,
                    0,
                    b,
                );
            } else {
                // Last layer: pack contiguous FP32 `noise_normed_buf` + FP16 `core_f16` simultaneously
                // in ONE dispatch (eliminating B `encodeCopyF32` dispatches + barrier!).
                try self.dflash2_kernels.encodeDynConv2PostRmsNormDualBatch(
                    enc,
                    BufferSlice.whole(&bs.sub_out_buf),
                    BufferSlice.whole(&lw.mlp_conv_base),
                    BufferSlice.whole(&bs.conv_delta_buf),
                    BufferSlice.whole(&bs.x_buf),
                    BufferSlice.whole(&self.weights.norm),
                    BufferSlice.whole(&bs.normed_buf),
                    noise_f16_sl,
                    BufferSlice.whole(&bs.noise_normed_buf),
                    b_len,
                    b,
                    d,
                    cfg.conv_group_size,
                    cfg.rms_norm_eps,
                    1,
                    dl,
                );
            }
            enc.memoryBarrier();
        }

        // 4. Batched `selector_hidden_proj` (runs concurrently with shared `lm_head` below!)
        const q4_sel: ?*const DFlash2Q4Weight = if (q4_body_opt) |qb| &qb.selector_hidden_proj else null;
        try self.encodeBatchCoreLinear(enc, BufferSlice.whole(&bs.noise_normed_buf), noise_f16_sl, &self.weights.selector_hidden_proj, q4_sel, BufferSlice.whole(&bs.sel_h_buf), total_dl, cfg.selector_rank, d);

        // 5. Batched shared target `lm_head` across all `total_dl` noise rows
        const fast_lm_mode = self.resolvedFastLmHeadMode(target_shared, v_range, bs.lm_x_rot != null);
        if (fast_lm_mode != .disabled and self.fast_lm_head != null) {
            const lm_rot_sl: ?BufferSlice = if (bs.lm_x_rot) |*b_rot| BufferSlice.whole(b_rot) else null;
            try self.encodeFastLmHeadAndTopK(
                enc,
                &self.fast_lm_head.?,
                fast_lm_mode,
                target_shared.lm_head.?,
                BufferSlice.whole(&bs.noise_normed_buf),
                noise_f16_sl,
                lm_rot_sl,
                logits_b,
                &bs.topk_part_ids_buf,
                &bs.topk_part_vals_buf,
                &bs.topk_ids_buf,
                &bs.topk_vals_buf,
                total_dl,
                v_range,
            );
            return;
        }
        const out_prefix = BufferSlice.whole(logits_b);
        const out_tail = BufferSlice.at(logits_b, @as(u64, @intCast(total_dl * v_range.prefix)) * @sizeOf(f32));
        if (target_shared.lm_head) |lm_h| {
            if (lm_h.* == .i8 and lm_h.i8.is_hint8) {
                const ik = self.int8_kernels orelse return error.Metal4Unavailable;
                const is_pc = (lm_h.i8.scheme == .per_row);
                const use_w8a8_nax = (if (is_pc) total_dl >= 2 else total_dl > 4) and
                    ik.hasW8A8Nax() and bs.lm_x_i8 != null and bs.lm_x_scales != null;
                if (use_w8a8_nax) {
                    if (is_pc) {
                        try ik.encodeFwhtQuantizeI8Pc(enc, BufferSlice.whole(&bs.noise_normed_buf), BufferSlice.whole(&bs.lm_x_i8.?), BufferSlice.whole(&bs.lm_x_scales.?), total_dl, d, lm_h.i8.hint8_seed);
                        enc.memoryBarrier();
                        if ((d % 64) == 0 and (v_range.prefix % 32) == 0 and self.dflash2_kernels.hasNaxW8A8PcSg8K64()) {
                            try self.dflash2_kernels.encodeNaxW8A8PcSg8K64(enc, BufferSlice.whole(&bs.lm_x_i8.?), BufferSlice.whole(&bs.lm_x_scales.?), lm_h.i8.weightsSlice(), lm_h.i8.scalesSlice(), out_prefix, total_dl, v_range.prefix, d);
                        } else if (total_dl < 48 and (d % 512) == 0 and (d % 1024) != 0 and (v_range.prefix % 32) == 0 and self.dflash2_kernels.hasNaxW8A8PcSg4K128()) {
                            try self.dflash2_kernels.encodeNaxW8A8PcSg4K128(enc, BufferSlice.whole(&bs.lm_x_i8.?), BufferSlice.whole(&bs.lm_x_scales.?), lm_h.i8.weightsSlice(), lm_h.i8.scalesSlice(), out_prefix, total_dl, v_range.prefix, d);
                        } else {
                            try ik.encodeMatmulI8W8A8Pc(enc, BufferSlice.whole(&bs.lm_x_i8.?), BufferSlice.whole(&bs.lm_x_scales.?), lm_h.i8.weightsSlice(), lm_h.i8.scalesSlice(), null, out_prefix, total_dl, v_range.prefix, d);
                        }
                        if (v_range.tail_len > 0) {
                            const w_tail = BufferSlice.at(&lm_h.i8.weights, lm_h.i8.weights_offset + @as(u64, @intCast(v_range.tail_start * d)));
                            const s_tail = BufferSlice.at(&lm_h.i8.scales, lm_h.i8.scales_offset + @as(u64, @intCast(v_range.tail_start)) * @sizeOf(f32));
                            if ((d % 64) == 0 and (v_range.tail_len % 32) == 0 and self.dflash2_kernels.hasNaxW8A8PcSg8K64()) {
                                try self.dflash2_kernels.encodeNaxW8A8PcSg8K64(enc, BufferSlice.whole(&bs.lm_x_i8.?), BufferSlice.whole(&bs.lm_x_scales.?), w_tail, s_tail, out_tail, total_dl, v_range.tail_len, d);
                            } else if (total_dl < 48 and (d % 512) == 0 and (d % 1024) != 0 and (v_range.tail_len % 32) == 0 and self.dflash2_kernels.hasNaxW8A8PcSg4K128()) {
                                try self.dflash2_kernels.encodeNaxW8A8PcSg4K128(enc, BufferSlice.whole(&bs.lm_x_i8.?), BufferSlice.whole(&bs.lm_x_scales.?), w_tail, s_tail, out_tail, total_dl, v_range.tail_len, d);
                            } else {
                                try ik.encodeMatmulI8W8A8Pc(enc, BufferSlice.whole(&bs.lm_x_i8.?), BufferSlice.whole(&bs.lm_x_scales.?), w_tail, s_tail, null, out_tail, total_dl, v_range.tail_len, d);
                            }
                        }
                    } else {
                        try ik.encodeFwhtQuantizeI8B256(enc, BufferSlice.whole(&bs.noise_normed_buf), BufferSlice.whole(&bs.lm_x_i8.?), BufferSlice.whole(&bs.lm_x_scales.?), total_dl, d, lm_h.i8.hint8_seed);
                        enc.memoryBarrier();
                        try ik.encodeMatmulI8W8A8HadamardB256(enc, BufferSlice.whole(&bs.lm_x_i8.?), BufferSlice.whole(&bs.lm_x_scales.?), lm_h.i8.weightsSlice(), lm_h.i8.scalesSlice(), null, out_prefix, total_dl, cfg.vocab_size, d);
                    }
                } else if (ik.hasHint8Decode() and bs.lm_x_rot != null) {
                    try ik.encodeRotateHint8B256(enc, BufferSlice.whole(&bs.noise_normed_buf), BufferSlice.whole(&bs.lm_x_rot.?), total_dl, d, lm_h.i8.hint8_seed);
                    enc.memoryBarrier();
                    if (is_pc) {
                        try ik.encodeGemvHint8PcPreRotated(enc, BufferSlice.whole(&bs.lm_x_rot.?), lm_h.i8.weightsSlice(), lm_h.i8.scalesSlice(), null, out_prefix, total_dl, v_range.prefix, d);
                        if (v_range.tail_len > 0) {
                            const w_tail = BufferSlice.at(&lm_h.i8.weights, lm_h.i8.weights_offset + @as(u64, @intCast(v_range.tail_start * d)));
                            const s_tail = BufferSlice.at(&lm_h.i8.scales, lm_h.i8.scales_offset + @as(u64, @intCast(v_range.tail_start)) * @sizeOf(f32));
                            try ik.encodeGemvHint8PcPreRotated(enc, BufferSlice.whole(&bs.lm_x_rot.?), w_tail, s_tail, null, out_tail, total_dl, v_range.tail_len, d);
                        }
                    } else {
                        try ik.encodeGemvHint8PreRotated(enc, BufferSlice.whole(&bs.lm_x_rot.?), lm_h.i8.weightsSlice(), lm_h.i8.scalesSlice(), null, out_prefix, total_dl, cfg.vocab_size, d);
                    }
                } else {
                    try gdn_metal.encodeLinearDispatch(self.photon_kernels, self.qwen38_kernels, self.int8_kernels, enc, BufferSlice.whole(&bs.noise_normed_buf), noise_f16_sl, lm_h, out_prefix, total_dl, v_range.prefix, d);
                }
            } else if (noise_f16_sl != null and lm_h.* == .i8 and !lm_h.i8.is_hint8 and lm_h.i8.scheme == .per_row) {
                try self.int8_kernels.?.encodeMatmulNaxPerRowF16(enc, noise_f16_sl.?, lm_h.i8.weightsSlice(), lm_h.i8.scalesSlice(), null, out_prefix, total_dl, v_range.prefix, d);
                if (v_range.tail_len > 0) {
                    const w_tail = BufferSlice.at(&lm_h.i8.weights, lm_h.i8.weights_offset + @as(u64, @intCast(v_range.tail_start * d)));
                    const s_tail = BufferSlice.at(&lm_h.i8.scales, lm_h.i8.scales_offset + @as(u64, @intCast(v_range.tail_start)) * @sizeOf(f32));
                    try self.int8_kernels.?.encodeMatmulNaxPerRowF16(enc, noise_f16_sl.?, w_tail, s_tail, null, out_tail, total_dl, v_range.tail_len, d);
                }
            } else {
                try gdn_metal.encodeLinearDispatch(self.photon_kernels, self.qwen38_kernels, self.int8_kernels, enc, BufferSlice.whole(&bs.noise_normed_buf), noise_f16_sl, lm_h, out_prefix, total_dl, v_range.prefix, d);
                if (v_range.tail_len > 0 and lm_h.* == .f32) {
                    try self.photon_kernels.encodeLinear(enc, BufferSlice.whole(&bs.noise_normed_buf), BufferSlice.at(&lm_h.f32, @as(u64, @intCast(v_range.tail_start * d)) * @sizeOf(f32)), null, out_tail, total_dl, v_range.tail_len, d);
                }
            }
        } else switch (target_shared.embed_tokens) {
            .f32 => |emb| {
                try self.photon_kernels.encodeLinear(enc, BufferSlice.whole(&bs.noise_normed_buf), emb, null, out_prefix, total_dl, v_range.prefix, d);
                if (v_range.tail_len > 0) {
                    try self.photon_kernels.encodeLinear(enc, BufferSlice.whole(&bs.noise_normed_buf), BufferSlice.at(emb.buffer, emb.offset + @as(u64, @intCast(v_range.tail_start * d)) * @sizeOf(f32)), null, out_tail, total_dl, v_range.tail_len, d);
                }
            },
            .f16, .affine_u8_g64 => return error.InvalidConfig,
        }
        enc.memoryBarrier();

        // 6. Batched GPU Top-K across all `total_dl` noise rows
        if (v_range.prefix >= 4096 and cfg.selector_top_k <= 32) {
            try self.dflash2_kernels.encodeTopKSplitVWithTail(enc, out_prefix, BufferSlice.whole(&bs.topk_part_ids_buf), BufferSlice.whole(&bs.topk_part_vals_buf), BufferSlice.whole(&bs.topk_ids_buf), BufferSlice.whole(&bs.topk_vals_buf), total_dl, v_range.prefix, cfg.selector_top_k, v_range.tail_len, v_range.tail_start);
        } else {
            try self.dflash2_kernels.encodeTopKWithTail(enc, out_prefix, BufferSlice.whole(&bs.topk_ids_buf), BufferSlice.whole(&bs.topk_vals_buf), total_dl, v_range.prefix, cfg.selector_top_k, v_range.tail_len, v_range.tail_start);
        }
    }

    fn finishDraftBatchSelectors(
        self: *DFlash2MetalSession,
        bs: *const BatchScratch,
        b_len: usize,
        dl: usize,
        anchor_toks: []const u32,
        samplings: []const ?SamplingConfig,
        rngs: []const ?*SplitMix64,
        gpu_ns: u64,
        results_out: []DFlash2DraftResult,
    ) DFlash2Error!void {
        const cfg = self.weights.config;
        const total_dl = b_len * dl;
        const all_topk_ids = (try bs.topk_ids_buf.asSliceConst(u32))[0 .. total_dl * cfg.selector_top_k];
        const all_topk_vals = (try bs.topk_vals_buf.asSliceConst(f32))[0 .. total_dl * cfg.selector_top_k];
        const all_sel_h = (try bs.sel_h_buf.asSliceConst(f32))[0 .. total_dl * cfg.selector_rank];
        const tk_stride = dl * cfg.selector_top_k;
        const sh_stride = dl * cfg.selector_rank;

        if (b_len >= 2) {
            if (self.selector_pool == null) {
                self.selector_pool = SelectorWorkerPool.create(self.allocator) catch null;
            }
            if (self.selector_pool) |pool| {
                return pool.runBatch(
                    b_len,
                    dl,
                    cfg.selector_top_k,
                    cfg.selector_rank,
                    gpu_ns,
                    anchor_toks,
                    all_topk_ids,
                    all_topk_vals,
                    all_sel_h,
                    &self.weights.predecessor_codebook,
                    &self.weights.successor_codebook,
                    samplings,
                    rngs,
                    results_out,
                );
            }
        }

        for (0..b_len) |bi| {
            const t0_sel = metal.profiler.hostTimeNs();
            var res = try runPairwisePathSelector(
                self.allocator,
                anchor_toks[bi],
                dl,
                cfg.selector_top_k,
                cfg.selector_rank,
                all_topk_ids[bi * tk_stride ..][0..tk_stride],
                all_topk_vals[bi * tk_stride ..][0..tk_stride],
                all_sel_h[bi * sh_stride ..][0..sh_stride],
                &self.weights.predecessor_codebook,
                &self.weights.successor_codebook,
                samplings[bi],
                rngs[bi],
            );
            const t1_sel = metal.profiler.hostTimeNs();
            res.gpu_ns = gpu_ns;
            res.selector_ns = if (t1_sel >= t0_sel) t1_sel - t0_sel else 0;
            results_out[bi] = res;
        }
    }

    /// Batched DFlash-2 draft across `B in 1..MAX_BATCH_SLOTS` active slots in ONE GPU CommandBuffer!
    /// Packs `B` draft blocks (`B * b` rows) so all 5 layers' weights, `selector_hidden_proj`, and
    /// shared `lm_head` are read ONCE across all `B` concurrent streams, while per-slot dynamic conv2
    /// and non-causal SWA SDPA run concurrently over each slot's own `kv_rings` & `ctx_len`.
    pub fn draftBatchStep(
        self: *DFlash2MetalSession,
        slot_indices: []const usize,
        anchor_toks: []const u32,
        max_draft_len: usize,
        target_shared: TargetSharedRef,
        samplings: []const ?SamplingConfig,
        rngs: []const ?*SplitMix64,
        results_out: []DFlash2DraftResult,
    ) DFlash2Error!void {
        const b_len = slot_indices.len;
        if (b_len == 0) return;
        if (b_len > MAX_BATCH_SLOTS or anchor_toks.len != b_len or samplings.len != b_len or rngs.len != b_len or results_out.len < b_len) {
            return error.InvalidConfig;
        }
        const cfg = self.weights.config;
        const dl = @max(@as(usize, 1), @min(max_draft_len, self.draftLen()));
        const b: usize = self.activeBlockSizeForBatch(dl, b_len);
        const total_dl = b_len * dl;

        for (slot_indices, 0..) |si, bi| {
            try self.ensureBatchSlot(si);
            if (anchor_toks[bi] >= cfg.vocab_size) return error.InvalidTokenId;
        }

        const bs = try self.ensureBatchScratch();
        const v_range = resolveDraftVocabRange(cfg.vocab_size, cfg.selector_top_k, cfg.hidden_size, target_shared, self.draft_vocab_window);
        try self.ensureQ4Body();
        try self.ensureFastLmHead(target_shared, v_range, total_dl, bs.lm_x_rot != null);
        try bs.ensureLogitsElems(self.device, total_dl * (v_range.prefix + v_range.tail_len));
        const logits_b = &bs.logits_buf.?;

        const tok_dst = try bs.tok_buf.asSliceMut(u32);
        for (0..b_len) |bi| {
            const base = bi * b;
            tok_dst[base] = anchor_toks[bi];
            for (1..b) |t| tok_dst[base + t] = cfg.mask_token_id;
        }

        const t0_gpu = metal.profiler.hostTimeNs();
        {
            var cmd = try self.device.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoderConcurrent();
            errdefer enc.end();

            try self.encodeDraftBatchBody(&enc, bs, slot_indices, b, dl, target_shared, logits_b, v_range);

            enc.end();
            _ = try cmd.commitAndWait(null, "dflash2_draft_batch_step");
        }
        const t1_gpu = metal.profiler.hostTimeNs();
        const gpu_ns = if (t1_gpu >= t0_gpu) t1_gpu - t0_gpu else 0;

        try self.finishDraftBatchSelectors(bs, b_len, dl, anchor_toks, samplings, rngs, gpu_ns, results_out);
    }

    /// Fuses batched post-verify `ingestBatchTargetContextGpu` + `draftBatchStep` into ONE single
    /// GPU CommandBuffer with ONE `commitAndWait()` sync! Handles empty `ing_slots` or `draft_slots`
    /// and multi-wave ingestion cleanly.
    pub fn ingestAndDraftBatchStep(
        self: *DFlash2MetalSession,
        ing_slots: []const usize,
        tap_buf: *const Buffer,
        ing_row_offsets: []const usize,
        ing_counts: []const usize,
        draft_slots: []const usize,
        anchor_toks: []const u32,
        max_draft_len: usize,
        target_shared: TargetSharedRef,
        samplings: []const ?SamplingConfig,
        rngs: []const ?*SplitMix64,
        results_out: []DFlash2DraftResult,
    ) DFlash2Error!void {
        if (ing_slots.len == 0) {
            return self.draftBatchStep(draft_slots, anchor_toks, max_draft_len, target_shared, samplings, rngs, results_out);
        }
        if (draft_slots.len == 0) {
            return self.ingestBatchTargetContextGpu(ing_slots, tap_buf, ing_row_offsets, ing_counts);
        }
        if (ing_slots.len > MAX_BATCH_SLOTS or ing_row_offsets.len != ing_slots.len or ing_counts.len != ing_slots.len) {
            return error.InvalidConfig;
        }
        const b_len = draft_slots.len;
        if (b_len > MAX_BATCH_SLOTS or anchor_toks.len != b_len or samplings.len != b_len or rngs.len != b_len or results_out.len < b_len) {
            return error.InvalidConfig;
        }

        const cfg = self.weights.config;
        const dl = @max(@as(usize, 1), @min(max_draft_len, self.draftLen()));
        const b: usize = self.activeBlockSizeForBatch(dl, b_len);
        const total_dl = b_len * dl;

        var prev_ctx: [MAX_BATCH_SLOTS]usize = undefined;
        for (ing_slots, 0..) |si, bi| {
            try self.ensureBatchSlot(si);
            prev_ctx[bi] = self.batch_slots[si].?.ctx_len;
        }
        for (draft_slots, 0..) |si, bi| {
            try self.ensureBatchSlot(si);
            if (anchor_toks[bi] >= cfg.vocab_size) return error.InvalidTokenId;
        }

        const bs = try self.ensureBatchScratch();
        const v_range = resolveDraftVocabRange(cfg.vocab_size, cfg.selector_top_k, cfg.hidden_size, target_shared, self.draft_vocab_window);
        try self.ensureQ4Body();
        try self.ensureFastLmHead(target_shared, v_range, total_dl, bs.lm_x_rot != null);
        try bs.ensureLogitsElems(self.device, total_dl * (v_range.prefix + v_range.tail_len));
        const logits_b = &bs.logits_buf.?;

        const tok_dst = try bs.tok_buf.asSliceMut(u32);
        for (0..b_len) |bi| {
            const base = bi * b;
            tok_dst[base] = anchor_toks[bi];
            for (1..b) |t| tok_dst[base + t] = cfg.mask_token_id;
        }

        const t0_gpu = metal.profiler.hostTimeNs();
        {
            var cmd = try self.device.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoderConcurrent();
            errdefer enc.end();
            errdefer {
                for (ing_slots, 0..) |si, bi| {
                    self.batch_slots[si].?.ctx_len = prev_ctx[bi];
                }
            }

            try self.encodeIngestBatchWaves(&enc, ing_slots, tap_buf, ing_row_offsets, ing_counts);
            try self.encodeDraftBatchBody(&enc, bs, draft_slots, b, dl, target_shared, logits_b, v_range);

            enc.end();
            _ = try cmd.commitAndWait(null, "dflash2_ingest_and_draft_batch_step");
        }
        const t1_gpu = metal.profiler.hostTimeNs();
        const gpu_ns = if (t1_gpu >= t0_gpu) t1_gpu - t0_gpu else 0;

        try self.finishDraftBatchSelectors(bs, b_len, dl, anchor_toks, samplings, rngs, gpu_ns, results_out);
    }
};

// ============================================================================
// 8. Cascade Drafter (`SuffixThenDFlash2`)
// ============================================================================

pub const CascadeSource = enum {
    suffix,
    dflash2,
};

pub const CascadeProposal = struct {
    source: CascadeSource,
    tokens: [generation.suffix_draft.MAX_SUFFIX_DRAFT]u32 = @splat(0),
    len: usize = 0,
    latency_ns: u64 = 0,

    pub fn slice(self: *const CascadeProposal) []const u32 {
        return self.tokens[0..self.len];
    }
};

pub const CascadeStats = struct {
    suffix_hits: usize = 0,
    dflash2_calls: usize = 0,
    suffix_proposed: usize = 0,
    suffix_accepted: usize = 0,
    dflash2_proposed: usize = 0,
    dflash2_accepted: usize = 0,
};

/// Two-stage Pareto speculative cascade:
/// 1. Try zero-weight `AdaptiveSuffixDrafter` (`< 0.2 ms` CPU); if it returns `>= min_suffix_draft`
///    high-confidence tokens, emit them directly with zero GPU draft cost!
/// 2. Otherwise fall back cleanly to single-pass `DFlash-2` (`B = 8` linear chain on Metal 4).
pub const SuffixThenDFlash2 = struct {
    suffix: *AdaptiveSuffixDrafter,
    dflash2: *DFlash2MetalSession,
    min_suffix_draft: usize = 2,
    max_suffix_draft: usize = 12,
    stats: CascadeStats = .{},

    pub fn propose(
        self: *SuffixThenDFlash2,
        anchor_tok: u32,
        target_shared: TargetSharedRef,
        sampling: ?SamplingConfig,
        rng: ?*SplitMix64,
    ) DFlash2Error!CascadeProposal {
        const sp: SuffixProposal = self.suffix.propose(self.max_suffix_draft);
        if (sp.shouldUse() and sp.len >= self.min_suffix_draft) {
            var out = CascadeProposal{
                .source = .suffix,
                .len = sp.len,
                .latency_ns = sp.query_ns,
            };
            @memcpy(out.tokens[0..sp.len], sp.slice());
            self.stats.suffix_hits += 1;
            self.stats.suffix_proposed += sp.len;
            return out;
        }

        const df = try self.dflash2.draftStep(anchor_tok, target_shared, sampling, rng);
        var out = CascadeProposal{
            .source = .dflash2,
            .len = df.len,
            .latency_ns = df.gpu_ns + df.selector_ns,
        };
        @memcpy(out.tokens[0..df.len], df.slice());
        self.stats.dflash2_calls += 1;
        self.stats.dflash2_proposed += df.len;
        return out;
    }

    pub fn recordOutcome(self: *SuffixThenDFlash2, source: CascadeSource, proposed: usize, accepted: usize) void {
        switch (source) {
            .suffix => {
                self.suffix.recordOutcome(proposed, accepted);
                self.stats.suffix_accepted += @min(accepted, proposed);
            },
            .dflash2 => {
                self.stats.dflash2_accepted += @min(accepted, proposed);
            },
        }
    }
};

test "AdaptiveDraftVocabController tiers, special-token tail, and prompt-tail seeding" {
    const specials = [_]u32{ 248_044, 248_046, 248_070 };
    var ctrl = AdaptiveDraftVocabController.init(248_320, &specials);
    try std.testing.expectEqual(@as(usize, 65_536), ctrl.compact_prefix);
    try std.testing.expectEqual(@as(usize, 131_072), ctrl.medium_prefix);
    try std.testing.expectEqual(@as(usize, 247_808), ctrl.tail_start);
    try std.testing.expectEqual(AdaptiveDraftVocabController.Tier.compact, ctrl.tier);

    // Chat prompt ending in <|im_end|>\n<|im_start|>assistant\n<think> stays compact.
    const chat_en = [_]u32{ 120, 450, 9000, 65535, 248_046, 198, 248_045, 512, 198, 248_068 };
    ctrl.observePromptTail(&chat_en);
    try std.testing.expectEqual(AdaptiveDraftVocabController.Tier.compact, ctrl.tier);
    const w0 = ctrl.currentWindow();
    try std.testing.expectEqual(@as(usize, 65_536), w0.prefix_len);
    try std.testing.expectEqual(@as(usize, 247_808), w0.tail_start);

    // Token in [65536, 131072) escalates immediately to medium, not full.
    ctrl.observeToken(82_000);
    try std.testing.expectEqual(AdaptiveDraftVocabController.Tier.medium, ctrl.tier);
    try std.testing.expectEqual(@as(usize, 131_072), ctrl.currentWindow().prefix_len);

    // Clean streak (including </think> special token) shrinks back to compact.
    for (0..AdaptiveDraftVocabController.SHRINK_STREAK - 1) |i| {
        ctrl.observeToken(if (i == 5) 248_069 else @intCast(100 + i));
        try std.testing.expectEqual(AdaptiveDraftVocabController.Tier.medium, ctrl.tier);
    }
    ctrl.observeToken(42);
    try std.testing.expectEqual(AdaptiveDraftVocabController.Tier.compact, ctrl.tier);

    // CJK/rare token in [131072, 247808) escalates immediately to full.
    ctrl.observeToken(185_000);
    try std.testing.expectEqual(AdaptiveDraftVocabController.Tier.full, ctrl.tier);
    try std.testing.expectEqual(@as(usize, 0), ctrl.currentWindow().prefix_len);

    // Full steps down cleanly through medium -> compact after clean streaks.
    for (0..AdaptiveDraftVocabController.SHRINK_STREAK) |i| {
        ctrl.observeToken(@intCast(500 + i));
    }
    try std.testing.expectEqual(AdaptiveDraftVocabController.Tier.medium, ctrl.tier);
    for (0..AdaptiveDraftVocabController.SHRINK_STREAK) |i| {
        ctrl.observeToken(@intCast(600 + i));
    }
    try std.testing.expectEqual(AdaptiveDraftVocabController.Tier.compact, ctrl.tier);

    // Small vocab stays full (disabled).
    var small = AdaptiveDraftVocabController.init(32_000, &.{});
    try std.testing.expectEqual(AdaptiveDraftVocabController.Tier.full, small.tier);
    small.observeToken(10);
    try std.testing.expectEqual(@as(usize, 0), small.currentWindow().prefix_len);
}

test "dflash2 SIMD quantizeF32RowToI8Simd bit-exact parity with scalar roundToNearestEvenI8" {
    const cases = [_]f32{
        0.0, -0.0, 0.4999, 0.5, 0.5001, 1.5, 2.5, 3.5,
        -0.5, -1.5, -2.5, -3.5, 126.5, -126.5, 127.0, -127.0,
        127.5, -127.5, 999.0, -999.0, std.math.nan(f32), std.math.inf(f32), -std.math.inf(f32), 42.25,
        -42.75, 0.125, -0.125, 63.5, -63.5, 64.5, -64.5, 12.0,
        13.0,
    };
    var dst_simd: [cases.len]i8 = undefined;
    quantizeF32RowToI8Simd(&cases, 1.0, &dst_simd);
    for (cases, 0..) |v, i| {
        const expected = core.quant.roundToNearestEvenI8(v);
        try std.testing.expectEqual(expected, dst_simd[i]);
    }
}

fn testCosineSim(a: []const f32, b: []const f32) f64 {
    var dot_ab: f64 = 0.0;
    var na: f64 = 0.0;
    var nb: f64 = 0.0;
    for (a, b) |av, bv| {
        const af: f64 = av;
        const bf: f64 = bv;
        dot_ab += af * bf;
        na += af * af;
        nb += bf * bf;
    }
    if (na <= 0.0 or nb <= 0.0) return 0.0;
    return dot_ab / (@sqrt(na) * @sqrt(nb));
}

fn makeSyntheticTiledI8(device: *Device, rows: usize, cols: usize, seed: u64) !MetalLinearWeight {
    var rng = SplitMix64.init(seed);
    var w_buf = try device.allocShared(rows * cols);
    errdefer w_buf.deinit();
    var s_buf = try device.allocShared(rows * @sizeOf(f32));
    errdefer s_buf.deinit();

    const w_dst = try w_buf.asSliceMut(i8);
    const s_dst = try s_buf.asSliceMut(f32);
    const seed_rows: usize = @min(rows, @as(usize, 64));
    for (0..seed_rows) |r| {
        s_dst[r] = @floatCast(0.004 + 0.008 * rng.nextUnitF64());
        const row_sl = w_dst[r * cols ..][0..cols];
        for (row_sl) |*v| {
            // Roughly bell-shaped in [-127, 127] via sum of 3 uniforms
            const u = (rng.nextUnitF64() + rng.nextUnitF64() + rng.nextUnitF64()) / 3.0;
            const q: i32 = @intFromFloat(std.math.clamp(@round((u * 2.0 - 1.0) * 127.0), -127.0, 127.0));
            v.* = @intCast(q);
        }
    }
    var r_off: usize = seed_rows;
    while (r_off < rows) {
        const take = @min(r_off, rows - r_off);
        @memcpy(w_dst[r_off * cols .. (r_off + take) * cols], w_dst[0 .. take * cols]);
        @memcpy(s_dst[r_off .. r_off + take], s_dst[0..take]);
        r_off += take;
    }
    return .{ .i8 = .{
        .weights = w_buf,
        .scales = s_buf,
        .rows = rows,
        .cols = cols,
        .scheme = .per_row,
        .group_size = cols,
        .num_groups_per_row = 1,
    } };
}

test "dflash2 Q4-G64 body, fast lm_head rescore, batched single-dispatch kernels, parallel selector, and 0 leaks" {
    const allocator = std.testing.allocator;
    var device = try metal.Device.initDefault();
    defer device.deinit();
    if (!device.info.supports_apple10 or !device.info.supports_metal4) return error.SkipZigTest;

    const base_bufs = device.accounting.live_buffer_count;
    const base_bytes = device.accounting.totalAllocatedBytes();
    {
        var photon_k = try PhotonKernelLib.init(&device);
        defer photon_k.deinit();
        var q38_k = try Qwen38KernelLib.init(&device);
        defer q38_k.deinit();
        var int8_k = try Int8KernelLib.init(&device);
        defer int8_k.deinit();
        var df_k = try DFlash2KernelLib.init(&device);
        defer df_k.deinit();
        try std.testing.expect(df_k.hasNaxQ4M16());
        try std.testing.expect(df_k.hasNaxQ4M32());
        try std.testing.expect(df_k.hasNaxQ2());

        const cfg = DFlash2Config{
            .vocab_size = 512,
            .hidden_size = 256,
            .intermediate_size = 512,
            .num_hidden_layers = 2,
            .num_attention_heads = 2,
            .num_key_value_heads = 2,
            .head_dim = 128,
            .sliding_window = 64,
            .num_target_layers = 16,
            .block_size = 8,
            .conv_group_size = 16,
            .conv_kernel_size = 2,
            .mask_token_id = 511,
            .selector_rank = 64,
            .selector_top_k = 16,
            .num_target_taps = 2,
            .target_layer_ids = .{ 2, 10, 0, 0, 0, 0, 0, 0 },
        };

        var rng = SplitMix64.init(0xDF15_9401);
        var host = try DFlash2HostWeights.initSynthetic(allocator, cfg, 0xDF15_9402);
        defer host.deinit();
        const fillRand = struct {
            fn f(r: *SplitMix64, s: []f32, scale: f64) void {
                for (s) |*v| {
                    const u = (r.nextUnitF64() + r.nextUnitF64() + r.nextUnitF64()) / 3.0;
                    v.* = @floatCast((u * 2.0 - 1.0) * scale);
                }
            }
        }.f;

        var weights = try DFlash2MetalWeights.uploadFromHost(allocator, &device, &host, .i8, .shared);
        defer weights.deinit();

        const emb_host = try allocator.alloc(f32, cfg.vocab_size * cfg.hidden_size);
        defer allocator.free(emb_host);
        fillRand(&rng, emb_host, 0.3);
        var emb_buf = try gdn_metal.uploadF32Buffer(&device, emb_host, .shared);
        defer emb_buf.deinit();

        const lm_host = try allocator.alloc(f32, cfg.vocab_size * cfg.hidden_size);
        defer allocator.free(lm_host);
        fillRand(&rng, lm_host, 0.3);
        var lm_i8 = try MetalLinearWeight.upload(allocator, &device, lm_host, cfg.vocab_size, cfg.hidden_size, .i8, .shared);
        defer lm_i8.deinit();

        const target_shared = TargetSharedRef{
            .embed_tokens = .{ .f32 = BufferSlice.whole(&emb_buf) },
            .lm_head = &lm_i8,
        };

        var ref_sess = try DFlash2MetalSession.init(allocator, &device, &photon_k, &q38_k, &int8_k, &df_k, &weights, .{
            .use_q4_body = false,
            .fast_lm_head_mode = .disabled,
        });
        defer ref_sess.deinit();

        var q4_sess = try DFlash2MetalSession.init(allocator, &device, &photon_k, &q38_k, &int8_k, &df_k, &weights, .{
            .use_q4_body = true,
            .fast_lm_head_mode = .q4_rescore,
        });
        defer q4_sess.deinit();
        try q4_sess.prewarmQ4();

        // Ingest small-M (count=4) + NAX (count=12) on both sessions
        var taps_buf = try device.allocShared(16 * cfg.fcInDim() * @sizeOf(f32));
        defer taps_buf.deinit();
        fillRand(&rng, try taps_buf.asSliceMut(f32), 0.4);

        try ref_sess.ingestTargetContextGpu(BufferSlice.whole(&taps_buf), 4, false);
        try q4_sess.ingestTargetContextGpu(BufferSlice.whole(&taps_buf), 4, false);
        const row4_off: u64 = @intCast(4 * cfg.fcInDim() * @sizeOf(f32));
        try ref_sess.ingestTargetContextGpu(BufferSlice.at(&taps_buf, row4_off), 12, false);
        try q4_sess.ingestTargetContextGpu(BufferSlice.at(&taps_buf, row4_off), 12, false);

        const ref_res = try ref_sess.draftStep(17, target_shared, null, null);
        const q4_res = try q4_sess.draftStep(17, target_shared, null, null);

        const cos_h = testCosineSim(try ref_sess.finalHiddenConst(), try q4_sess.finalHiddenConst());
        const cos_sel = testCosineSim(try ref_sess.selectorHiddenConst(), try q4_sess.selectorHiddenConst());
        // Also check single-layer linear Q4 vs I8 cosine directly on weights.fc (M=4 GEMV and M=8 NAX)
        var fc_out_i8 = try device.allocShared(8 * cfg.hidden_size * @sizeOf(f32));
        defer fc_out_i8.deinit();
        var fc_out_q4 = try device.allocShared(8 * cfg.hidden_size * @sizeOf(f32));
        defer fc_out_q4.deinit();
        var x_tmp_f16 = try device.allocPrivate(16 * cfg.fcInDim() * @sizeOf(u16));
        defer x_tmp_f16.deinit();
        {
            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoder();
            try df_k.encodeGemvI8SmallM(&enc, BufferSlice.whole(&taps_buf), weights.fc.i8.weightsSlice(), weights.fc.i8.scalesSlice(), BufferSlice.whole(&fc_out_i8), 4, cfg.hidden_size, cfg.fcInDim());
            try df_k.encodeGemvQ4SmallM(&enc, BufferSlice.whole(&taps_buf), q4_sess.q4_body.?.fc.wSlice(), q4_sess.q4_body.?.fc.sbSlice(), BufferSlice.whole(&fc_out_q4), 4, cfg.hidden_size, cfg.fcInDim());
            enc.end();
            _ = try cmd.commitAndWait(null, "diag_gemv4");
        }
        const cos_gemv4 = testCosineSim((try fc_out_i8.asSliceConst(f32))[0 .. 4 * cfg.hidden_size], (try fc_out_q4.asSliceConst(f32))[0 .. 4 * cfg.hidden_size]);
        {
            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoder();
            try int8_k.encodeCastF32ToF16(&enc, BufferSlice.whole(&taps_buf), BufferSlice.whole(&x_tmp_f16), 8 * cfg.fcInDim());
            try df_k.encodeNaxM16(&enc, BufferSlice.whole(&x_tmp_f16), weights.fc.i8.weightsSlice(), weights.fc.i8.scalesSlice(), BufferSlice.whole(&fc_out_i8), 8, cfg.hidden_size, cfg.fcInDim());
            try df_k.encodeNaxQ4M16(&enc, BufferSlice.whole(&x_tmp_f16), q4_sess.q4_body.?.fc.wSlice(), q4_sess.q4_body.?.fc.sbSlice(), BufferSlice.whole(&fc_out_q4), 8, cfg.hidden_size, cfg.fcInDim());
            enc.end();
            _ = try cmd.commitAndWait(null, "diag_nax8");
        }
        const cos_nax8 = testCosineSim(try fc_out_i8.asSliceConst(f32), try fc_out_q4.asSliceConst(f32));
        std.debug.print("\n[DFLASH2-Q4 PARITY] single-stream cos_h={d:.5} cos_sel={d:.5} gemv4={d:.5} nax8={d:.5} ref_tok0={d} q4_tok0={d}\n", .{
            cos_h, cos_sel, cos_gemv4, cos_nax8, ref_res.tokens[0], q4_res.tokens[0],
        });
        try std.testing.expect(cos_gemv4 >= 0.995);
        try std.testing.expect(cos_nax8 >= 0.995);
        try std.testing.expect(cos_h >= 0.90);
        try std.testing.expect(cos_sel >= 0.88);
        try std.testing.expectEqual(ref_res.tokens[0], q4_res.tokens[0]);

        // Also test .q2_rescore and .q4_direct modes
        var q2_sess = try DFlash2MetalSession.init(allocator, &device, &photon_k, &q38_k, &int8_k, &df_k, &weights, .{
            .use_q4_body = true,
            .fast_lm_head_mode = .q2_rescore,
        });
        defer q2_sess.deinit();
        try q2_sess.ingestTargetContextGpu(BufferSlice.whole(&taps_buf), 16, false);
        const q2_res = try q2_sess.draftStep(17, target_shared, null, null);
        try std.testing.expectEqual(@as(usize, 7), q2_res.len);

        // Batched B=4 Q4 + single-dispatch conv/post-norm/QK-RoPE + parallel SelectorWorkerPool parity
        const slots = [_]usize{ 0, 1, 2, 3 };
        const offsets = [_]usize{ 0, 4, 8, 12 };
        const counts = [_]usize{ 4, 4, 4, 4 };
        const anchors = [_]u32{ 11, 29, 73, 145 };
        const samps = [_]?SamplingConfig{ null, null, null, null };
        const rngs = [_]?*SplitMix64{ null, null, null, null };
        var ref_batch: [4]DFlash2DraftResult = undefined;
        var q4_batch: [4]DFlash2DraftResult = undefined;

        try ref_sess.ingestAndDraftBatchStep(&slots, &taps_buf, &offsets, &counts, &slots, &anchors, 7, target_shared, &samps, &rngs, &ref_batch);
        try q4_sess.ingestAndDraftBatchStep(&slots, &taps_buf, &offsets, &counts, &slots, &anchors, 7, target_shared, &samps, &rngs, &q4_batch);
        for (0..4) |bi| {
            try std.testing.expectEqual(@as(usize, 7), ref_batch[bi].len);
            try std.testing.expectEqual(@as(usize, 7), q4_batch[bi].len);
        }
        // Verify exact match between serial batch selector and parallel SelectorWorkerPool on identical inputs
        var serial_out: [4]DFlash2DraftResult = undefined;
        const bs = &ref_sess.batch_scratch.?;
        const all_ids = (try bs.topk_ids_buf.asSliceConst(u32))[0 .. 4 * 7 * cfg.selector_top_k];
        const all_vals = (try bs.topk_vals_buf.asSliceConst(f32))[0 .. 4 * 7 * cfg.selector_top_k];
        const all_sh = (try bs.sel_h_buf.asSliceConst(f32))[0 .. 4 * 7 * cfg.selector_rank];
        for (0..4) |bi| {
            serial_out[bi] = try runPairwisePathSelector(
                allocator,
                anchors[bi],
                7,
                cfg.selector_top_k,
                cfg.selector_rank,
                all_ids[bi * 7 * cfg.selector_top_k ..][0 .. 7 * cfg.selector_top_k],
                all_vals[bi * 7 * cfg.selector_top_k ..][0 .. 7 * cfg.selector_top_k],
                all_sh[bi * 7 * cfg.selector_rank ..][0 .. 7 * cfg.selector_rank],
                &weights.predecessor_codebook,
                &weights.successor_codebook,
                null,
                null,
            );
            try std.testing.expectEqualSlices(u32, serial_out[bi].slice(), ref_batch[bi].slice());
        }
    }
    try std.testing.expectEqual(base_bufs, device.accounting.live_buffer_count);
    try std.testing.expectEqual(base_bytes, device.accounting.totalAllocatedBytes());
}

test "dflash2 27B M5 Max microbenchmark: Q4-G64 body vs I8 NAX, Q2/Q4 fast lm_head recall & timing, batched B=8" {
    const allocator = std.testing.allocator;
    var device = try metal.Device.initDefault();
    defer device.deinit();
    if (!device.info.supports_apple10 or !device.info.supports_metal4) return error.SkipZigTest;

    const base_bufs = device.accounting.live_buffer_count;
    const base_bytes = device.accounting.totalAllocatedBytes();
    {
        var int8_k = try Int8KernelLib.init(&device);
        defer int8_k.deinit();
        var df_k = try DFlash2KernelLib.init(&device);
        defer df_k.deinit();
        if (!df_k.hasNaxQ4M16() or !df_k.hasNaxQ4M32() or !df_k.hasNaxQ2()) return error.SkipZigTest;

        const d: usize = 5120;
        const fc_in: usize = 25600;
        const q_dim: usize = 4096;
        const kv_dim: usize = 1024;
        const ff: usize = 17408;
        const cproj: usize = 1280;
        const sel_r: usize = 256;
        const vocab: usize = 248_320;
        const med_vocab: usize = 131_072;
        const n_layers: usize = 5;

        // Helper to convert one synthetic I8 matrix to Q4-G64
        const toQ4 = struct {
            fn f(dev: *Device, klib: *const DFlash2KernelLib, src: *const MetalLinearWeight) !DFlash2Q4Weight {
                var dst = try DFlash2Q4Weight.alloc(dev, src.i8.rows, src.i8.cols);
                errdefer dst.deinit();
                var cmd = try dev.beginCommandBuffer();
                defer cmd.deinit();
                var enc = try cmd.beginComputeEncoder();
                errdefer enc.end();
                try klib.encodeI8ToQ4G64(&enc, src.i8.weightsSlice(), src.i8.scalesSlice(), dst.wSlice(), dst.sbSlice(), dst.rows, dst.cols);
                enc.end();
                _ = try cmd.commitAndWait(null, "bench_to_q4");
                return dst;
            }
        }.f;

        // 1. Ingest (count=256 and count=4): fc [5120, 25600] + 5L k/v [1024, 5120]
        var w_fc = try makeSyntheticTiledI8(&device, d, fc_in, 0xDF27_0001);
        defer w_fc.deinit();
        var q4_fc = try toQ4(&device, &df_k, &w_fc);
        defer q4_fc.deinit();
        var w_kv = try makeSyntheticTiledI8(&device, kv_dim, d, 0xDF27_0002);
        defer w_kv.deinit();
        var q4_kv = try toQ4(&device, &df_k, &w_kv);
        defer q4_kv.deinit();

        var x_ing_f32 = try device.allocShared(256 * fc_in * @sizeOf(f32));
        defer x_ing_f32.deinit();
        {
            var rng = SplitMix64.init(0xDF27_1001);
            const s = try x_ing_f32.asSliceMut(f32);
            const seed_n: usize = @min(s.len, 4 * fc_in);
            for (0..seed_n) |i| s[i] = @floatCast((rng.nextUnitF64() * 2.0 - 1.0) * 0.5);
            var off: usize = seed_n;
            while (off < s.len) {
                const take: usize = @min(off, s.len - off);
                @memcpy(s[off .. off + take], s[0..take]);
                off += take;
            }
        }
        var x_ing_f16 = try device.allocPrivate(256 * fc_in * @sizeOf(u16));
        defer x_ing_f16.deinit();
        var out_ing_d = try device.allocPrivate(256 * d * @sizeOf(f32));
        defer out_ing_d.deinit();
        var out_ing_kv = try device.allocPrivate(256 * kv_dim * @sizeOf(f32));
        defer out_ing_kv.deinit();

        {
            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoder();
            try int8_k.encodeCastF32ToF16(&enc, BufferSlice.whole(&x_ing_f32), BufferSlice.whole(&x_ing_f16), 256 * fc_in);
            enc.end();
            _ = try cmd.commitAndWait(null, "bench_cast");
        }

        const median5 = struct {
            fn m(arr: *[5]f64) f64 {
                std.mem.sort(f64, arr, {}, std.sort.asc(f64));
                return arr[2];
            }
        }.m;

        // Time ingest4 (I8 smallm vs Q4 smallm)
        var ing4_i8_ms: f64 = 0.0;
        var ing4_q4_ms: f64 = 0.0;
        inline for (.{ false, true }) |use_q4| {
            var times: [5]f64 = undefined;
            for (0..6) |it| {
                const t0 = metal.profiler.hostTimeNs();
                var cmd = try device.beginCommandBuffer();
                defer cmd.deinit();
                var enc = try cmd.beginComputeEncoder();
                if (use_q4) {
                    try df_k.encodeGemvQ4SmallM(&enc, BufferSlice.whole(&x_ing_f32), q4_fc.wSlice(), q4_fc.sbSlice(), BufferSlice.whole(&out_ing_d), 4, d, fc_in);
                    for (0..n_layers) |_| {
                        try df_k.encodeGemvQ4SmallM(&enc, BufferSlice.whole(&out_ing_d), q4_kv.wSlice(), q4_kv.sbSlice(), BufferSlice.whole(&out_ing_kv), 4, kv_dim, d);
                        try df_k.encodeGemvQ4SmallM(&enc, BufferSlice.whole(&out_ing_d), q4_kv.wSlice(), q4_kv.sbSlice(), BufferSlice.whole(&out_ing_kv), 4, kv_dim, d);
                    }
                } else {
                    try df_k.encodeGemvI8SmallM(&enc, BufferSlice.whole(&x_ing_f32), w_fc.i8.weightsSlice(), w_fc.i8.scalesSlice(), BufferSlice.whole(&out_ing_d), 4, d, fc_in);
                    for (0..n_layers) |_| {
                        try df_k.encodeGemvI8SmallM(&enc, BufferSlice.whole(&out_ing_d), w_kv.i8.weightsSlice(), w_kv.i8.scalesSlice(), BufferSlice.whole(&out_ing_kv), 4, kv_dim, d);
                        try df_k.encodeGemvI8SmallM(&enc, BufferSlice.whole(&out_ing_d), w_kv.i8.weightsSlice(), w_kv.i8.scalesSlice(), BufferSlice.whole(&out_ing_kv), 4, kv_dim, d);
                    }
                }
                enc.end();
                _ = try cmd.commitAndWait(null, "bench_ing4");
                const dt = @as(f64, @floatFromInt(metal.profiler.hostTimeNs() - t0)) / 1e6;
                if (it >= 1) times[it - 1] = dt;
            }
            if (use_q4) ing4_q4_ms = median5(&times) else ing4_i8_ms = median5(&times);
        }

        // Time ingest256 (I8 NAX vs Q4 NAX 32x64)
        var ing256_i8_ms: f64 = 0.0;
        var ing256_q4_ms: f64 = 0.0;
        inline for (.{ false, true }) |use_q4| {
            var times: [5]f64 = undefined;
            for (0..6) |it| {
                const t0 = metal.profiler.hostTimeNs();
                var cmd = try device.beginCommandBuffer();
                defer cmd.deinit();
                var enc = try cmd.beginComputeEncoder();
                if (use_q4) {
                    try df_k.encodeNaxQ4M32(&enc, BufferSlice.whole(&x_ing_f16), q4_fc.wSlice(), q4_fc.sbSlice(), BufferSlice.whole(&out_ing_d), 256, d, fc_in);
                    for (0..n_layers) |_| {
                        try df_k.encodeNaxQ4M32(&enc, BufferSlice.whole(&x_ing_f16), q4_kv.wSlice(), q4_kv.sbSlice(), BufferSlice.whole(&out_ing_kv), 256, kv_dim, d);
                        try df_k.encodeNaxQ4M32(&enc, BufferSlice.whole(&x_ing_f16), q4_kv.wSlice(), q4_kv.sbSlice(), BufferSlice.whole(&out_ing_kv), 256, kv_dim, d);
                    }
                } else {
                    try int8_k.encodeMatmulNaxPerRowF16(&enc, BufferSlice.whole(&x_ing_f16), w_fc.i8.weightsSlice(), w_fc.i8.scalesSlice(), null, BufferSlice.whole(&out_ing_d), 256, d, fc_in);
                    for (0..n_layers) |_| {
                        try int8_k.encodeMatmulNaxPerRowF16(&enc, BufferSlice.whole(&x_ing_f16), w_kv.i8.weightsSlice(), w_kv.i8.scalesSlice(), null, BufferSlice.whole(&out_ing_kv), 256, kv_dim, d);
                        try int8_k.encodeMatmulNaxPerRowF16(&enc, BufferSlice.whole(&x_ing_f16), w_kv.i8.weightsSlice(), w_kv.i8.scalesSlice(), null, BufferSlice.whole(&out_ing_kv), 256, kv_dim, d);
                    }
                }
                enc.end();
                _ = try cmd.commitAndWait(null, "bench_ing256");
                const dt = @as(f64, @floatFromInt(metal.profiler.hostTimeNs() - t0)) / 1e6;
                if (it >= 1) times[it - 1] = dt;
            }
            if (use_q4) ing256_q4_ms = median5(&times) else ing256_i8_ms = median5(&times);
        }

        // 2. 5-layer Core Body: B=8 (M=8) and Batched B=8x8 (M=64)
        var w_cproj = try makeSyntheticTiledI8(&device, cproj, d, 0xDF27_0010);
        defer w_cproj.deinit();
        var q4_cproj = try toQ4(&device, &df_k, &w_cproj);
        defer q4_cproj.deinit();
        var w_q = try makeSyntheticTiledI8(&device, q_dim, d, 0xDF27_0011);
        defer w_q.deinit();
        var q4_q = try toQ4(&device, &df_k, &w_q);
        defer q4_q.deinit();
        var w_o = try makeSyntheticTiledI8(&device, d, q_dim, 0xDF27_0012);
        defer w_o.deinit();
        var q4_o = try toQ4(&device, &df_k, &w_o);
        defer q4_o.deinit();
        var w_gate = try makeSyntheticTiledI8(&device, ff, d, 0xDF27_0013);
        defer w_gate.deinit();
        var q4_gate = try toQ4(&device, &df_k, &w_gate);
        defer q4_gate.deinit();
        var w_up = try makeSyntheticTiledI8(&device, ff, d, 0xDF27_0014);
        defer w_up.deinit();
        var q4_up = try toQ4(&device, &df_k, &w_up);
        defer q4_up.deinit();
        var w_down = try makeSyntheticTiledI8(&device, d, ff, 0xDF27_0015);
        defer w_down.deinit();
        var q4_down = try toQ4(&device, &df_k, &w_down);
        defer q4_down.deinit();
        var w_sel = try makeSyntheticTiledI8(&device, sel_r, d, 0xDF27_0016);
        defer w_sel.deinit();
        var q4_sel = try toQ4(&device, &df_k, &w_sel);
        defer q4_sel.deinit();

        var core_x_f16 = try device.allocPrivate(64 * ff * @sizeOf(u16));
        defer core_x_f16.deinit();
        var core_ff_f16 = try device.allocPrivate(64 * ff * @sizeOf(u16));
        defer core_ff_f16.deinit();
        var core_out_a = try device.allocPrivate(64 * q_dim * @sizeOf(f32));
        defer core_out_a.deinit();
        var core_out_b = try device.allocPrivate(64 * kv_dim * @sizeOf(f32));
        defer core_out_b.deinit();
        var core_out_c = try device.allocPrivate(64 * d * @sizeOf(f32));
        defer core_out_c.deinit();

        var core8_i8_ms: f64 = 0.0;
        var core8_q4_ms: f64 = 0.0;
        var core64_i8_ms: f64 = 0.0;
        var core64_q4_ms: f64 = 0.0;
        inline for (.{ 8, 64 }) |m_val| {
            inline for (.{ false, true }) |use_q4| {
                var times: [5]f64 = undefined;
                for (0..6) |it| {
                    const t0 = metal.profiler.hostTimeNs();
                    var cmd = try device.beginCommandBuffer();
                    defer cmd.deinit();
                    var enc = try cmd.beginComputeEncoder();
                    for (0..n_layers) |_| {
                        if (use_q4) {
                            if (m_val <= 16) {
                                try df_k.encodeNaxQ4M16(&enc, BufferSlice.whole(&core_x_f16), q4_cproj.wSlice(), q4_cproj.sbSlice(), BufferSlice.whole(&core_out_c), m_val, cproj, d);
                                try df_k.encodeNaxQ4QkvM16(&enc, BufferSlice.whole(&core_x_f16), q4_q.wSlice(), q4_q.sbSlice(), q4_kv.wSlice(), q4_kv.sbSlice(), q4_kv.wSlice(), q4_kv.sbSlice(), BufferSlice.whole(&core_out_a), BufferSlice.whole(&core_out_b), BufferSlice.whole(&core_out_b), m_val, q_dim, kv_dim, d);
                                try df_k.encodeNaxQ4M16(&enc, BufferSlice.whole(&core_x_f16), q4_o.wSlice(), q4_o.sbSlice(), BufferSlice.whole(&core_out_c), m_val, d, q_dim);
                                try df_k.encodeNaxQ4M16(&enc, BufferSlice.whole(&core_x_f16), q4_cproj.wSlice(), q4_cproj.sbSlice(), BufferSlice.whole(&core_out_c), m_val, cproj, d);
                                try df_k.encodeNaxQ4SwigluM16F16(&enc, BufferSlice.whole(&core_x_f16), q4_gate.wSlice(), q4_gate.sbSlice(), q4_up.wSlice(), q4_up.sbSlice(), BufferSlice.whole(&core_ff_f16), m_val, ff, d);
                                try df_k.encodeNaxQ4M16(&enc, BufferSlice.whole(&core_ff_f16), q4_down.wSlice(), q4_down.sbSlice(), BufferSlice.whole(&core_out_c), m_val, d, ff);
                            } else {
                                try df_k.encodeNaxQ4M32(&enc, BufferSlice.whole(&core_x_f16), q4_cproj.wSlice(), q4_cproj.sbSlice(), BufferSlice.whole(&core_out_c), m_val, cproj, d);
                                try df_k.encodeNaxQ4QkvM32(&enc, BufferSlice.whole(&core_x_f16), q4_q.wSlice(), q4_q.sbSlice(), q4_kv.wSlice(), q4_kv.sbSlice(), q4_kv.wSlice(), q4_kv.sbSlice(), BufferSlice.whole(&core_out_a), BufferSlice.whole(&core_out_b), BufferSlice.whole(&core_out_b), m_val, q_dim, kv_dim, d);
                                try df_k.encodeNaxQ4M32(&enc, BufferSlice.whole(&core_x_f16), q4_o.wSlice(), q4_o.sbSlice(), BufferSlice.whole(&core_out_c), m_val, d, q_dim);
                                try df_k.encodeNaxQ4M32(&enc, BufferSlice.whole(&core_x_f16), q4_cproj.wSlice(), q4_cproj.sbSlice(), BufferSlice.whole(&core_out_c), m_val, cproj, d);
                                try df_k.encodeNaxQ4SwigluM32F16(&enc, BufferSlice.whole(&core_x_f16), q4_gate.wSlice(), q4_gate.sbSlice(), q4_up.wSlice(), q4_up.sbSlice(), BufferSlice.whole(&core_ff_f16), m_val, ff, d);
                                try df_k.encodeNaxQ4M32(&enc, BufferSlice.whole(&core_ff_f16), q4_down.wSlice(), q4_down.sbSlice(), BufferSlice.whole(&core_out_c), m_val, d, ff);
                            }
                        } else {
                            if (m_val <= 16) {
                                try df_k.encodeNaxM16(&enc, BufferSlice.whole(&core_x_f16), w_cproj.i8.weightsSlice(), w_cproj.i8.scalesSlice(), BufferSlice.whole(&core_out_c), m_val, cproj, d);
                                try df_k.encodeNaxQkvM16(&enc, BufferSlice.whole(&core_x_f16), w_q.i8.weightsSlice(), w_q.i8.scalesSlice(), w_kv.i8.weightsSlice(), w_kv.i8.scalesSlice(), w_kv.i8.weightsSlice(), w_kv.i8.scalesSlice(), BufferSlice.whole(&core_out_a), BufferSlice.whole(&core_out_b), BufferSlice.whole(&core_out_b), m_val, q_dim, kv_dim, d);
                                try df_k.encodeNaxM16(&enc, BufferSlice.whole(&core_x_f16), w_o.i8.weightsSlice(), w_o.i8.scalesSlice(), BufferSlice.whole(&core_out_c), m_val, d, q_dim);
                                try df_k.encodeNaxM16(&enc, BufferSlice.whole(&core_x_f16), w_cproj.i8.weightsSlice(), w_cproj.i8.scalesSlice(), BufferSlice.whole(&core_out_c), m_val, cproj, d);
                                try df_k.encodeNaxSwigluM16F16(&enc, BufferSlice.whole(&core_x_f16), w_gate.i8.weightsSlice(), w_gate.i8.scalesSlice(), w_up.i8.weightsSlice(), w_up.i8.scalesSlice(), BufferSlice.whole(&core_ff_f16), m_val, ff, d);
                                try df_k.encodeNaxM16(&enc, BufferSlice.whole(&core_ff_f16), w_down.i8.weightsSlice(), w_down.i8.scalesSlice(), BufferSlice.whole(&core_out_c), m_val, d, ff);
                            } else {
                                try df_k.encodeNaxM32(&enc, BufferSlice.whole(&core_x_f16), w_cproj.i8.weightsSlice(), w_cproj.i8.scalesSlice(), BufferSlice.whole(&core_out_c), m_val, cproj, d);
                                try df_k.encodeNaxQkvM32(&enc, BufferSlice.whole(&core_x_f16), w_q.i8.weightsSlice(), w_q.i8.scalesSlice(), w_kv.i8.weightsSlice(), w_kv.i8.scalesSlice(), w_kv.i8.weightsSlice(), w_kv.i8.scalesSlice(), BufferSlice.whole(&core_out_a), BufferSlice.whole(&core_out_b), BufferSlice.whole(&core_out_b), m_val, q_dim, kv_dim, d);
                                try df_k.encodeNaxM32(&enc, BufferSlice.whole(&core_x_f16), w_o.i8.weightsSlice(), w_o.i8.scalesSlice(), BufferSlice.whole(&core_out_c), m_val, d, q_dim);
                                try df_k.encodeNaxM32(&enc, BufferSlice.whole(&core_x_f16), w_cproj.i8.weightsSlice(), w_cproj.i8.scalesSlice(), BufferSlice.whole(&core_out_c), m_val, cproj, d);
                                try df_k.encodeNaxSwigluM32F16(&enc, BufferSlice.whole(&core_x_f16), w_gate.i8.weightsSlice(), w_gate.i8.scalesSlice(), w_up.i8.weightsSlice(), w_up.i8.scalesSlice(), BufferSlice.whole(&core_ff_f16), m_val, ff, d);
                                try df_k.encodeNaxM32(&enc, BufferSlice.whole(&core_ff_f16), w_down.i8.weightsSlice(), w_down.i8.scalesSlice(), BufferSlice.whole(&core_out_c), m_val, d, ff);
                            }
                        }
                    }
                    if (use_q4) {
                        if (m_val <= 16) {
                            try df_k.encodeNaxQ4M16(&enc, BufferSlice.whole(&core_x_f16), q4_sel.wSlice(), q4_sel.sbSlice(), BufferSlice.whole(&core_out_c), m_val, sel_r, d);
                        } else {
                            try df_k.encodeNaxQ4M32(&enc, BufferSlice.whole(&core_x_f16), q4_sel.wSlice(), q4_sel.sbSlice(), BufferSlice.whole(&core_out_c), m_val, sel_r, d);
                        }
                    } else {
                        if (m_val <= 16) {
                            try df_k.encodeNaxM16(&enc, BufferSlice.whole(&core_x_f16), w_sel.i8.weightsSlice(), w_sel.i8.scalesSlice(), BufferSlice.whole(&core_out_c), m_val, sel_r, d);
                        } else {
                            try df_k.encodeNaxM32(&enc, BufferSlice.whole(&core_x_f16), w_sel.i8.weightsSlice(), w_sel.i8.scalesSlice(), BufferSlice.whole(&core_out_c), m_val, sel_r, d);
                        }
                    }
                    enc.end();
                    _ = try cmd.commitAndWait(null, "bench_core5L");
                    const dt = @as(f64, @floatFromInt(metal.profiler.hostTimeNs() - t0)) / 1e6;
                    if (it >= 1) times[it - 1] = dt;
                }
                if (m_val == 8) {
                    if (use_q4) core8_q4_ms = median5(&times) else core8_i8_ms = median5(&times);
                } else {
                    if (use_q4) core64_q4_ms = median5(&times) else core64_i8_ms = median5(&times);
                }
            }
        }

        // 3. Full & Medium Vocab lm_head (dl=7, 248320x5120 & 131072x5120):
        //    Exact I8 NAX vs Q4-G64 NAX + Top-32 Rescore vs Q2-G64 NAX + Top-32 Rescore (speed + Top-1/Top-16 recall!)
        var w_lm = try makeSyntheticTiledI8(&device, vocab, d, 0xDF27_0020);
        defer w_lm.deinit();

        // Plant realistic LLM hidden states (dl=7) aligned with 7 distinct target rows so logits have true peaks
        const dl: usize = 7;
        var x_lm_f32 = try device.allocShared(16 * d * @sizeOf(f32));
        defer x_lm_f32.deinit();
        var x_lm_f16 = try device.allocPrivate(16 * d * @sizeOf(u16));
        defer x_lm_f16.deinit();
        const peak_rows = [dl]usize{ 13, 1021, 14_500, 65_100, 99_200, 145_000, 247_900 };
        {
            const w_sl = try w_lm.i8.weights.asSliceConst(i8);
            const x_sl = try x_lm_f32.asSliceMut(f32);
            @memset(x_sl, 0.0);
            var rng = SplitMix64.init(0xDF27_2002);
            for (0..dl) |ri| {
                const pr = peak_rows[ri];
                for (0..d) |ci| {
                    const signal: f32 = @as(f32, @floatFromInt(w_sl[pr * d + ci])) * 0.0025;
                    const noise: f32 = @floatCast((rng.nextUnitF64() * 2.0 - 1.0) * 0.15);
                    x_sl[ri * d + ci] = signal + noise;
                }
            }
            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoder();
            try int8_k.encodeCastF32ToF16(&enc, BufferSlice.whole(&x_lm_f32), BufferSlice.whole(&x_lm_f16), 16 * d);
            enc.end();
            _ = try cmd.commitAndWait(null, "bench_lm_cast");
        }

        var flm_q4 = try DFlash2FastLmHeadCache.build(&device, &df_k, &w_lm, false, dl);
        defer flm_q4.deinit();
        var flm_q2 = try DFlash2FastLmHeadCache.build(&device, &df_k, &w_lm, true, dl);
        defer flm_q2.deinit();

        var logits_buf = try device.allocPrivate(dl * vocab * @sizeOf(f32));
        defer logits_buf.deinit();
        var topk_pids = try device.allocPrivate(dl * MAX_DFLASH2_TOPK_SPLITS * 32 * @sizeOf(u32));
        defer topk_pids.deinit();
        var topk_pvals = try device.allocPrivate(dl * MAX_DFLASH2_TOPK_SPLITS * 32 * @sizeOf(f32));
        defer topk_pvals.deinit();
        var ref_ids_buf = try device.allocShared(dl * 16 * @sizeOf(u32));
        defer ref_ids_buf.deinit();
        var ref_vals_buf = try device.allocShared(dl * 16 * @sizeOf(f32));
        defer ref_vals_buf.deinit();
        var q4_ids_buf = try device.allocShared(dl * 16 * @sizeOf(u32));
        defer q4_ids_buf.deinit();
        var q4_vals_buf = try device.allocShared(dl * 16 * @sizeOf(f32));
        defer q4_vals_buf.deinit();
        var q2_ids_buf = try device.allocShared(dl * 16 * @sizeOf(u32));
        defer q2_ids_buf.deinit();
        var q2_vals_buf = try device.allocShared(dl * 16 * @sizeOf(f32));
        defer q2_vals_buf.deinit();

        const benchLm = struct {
            fn run(
                dev: *Device,
                ik: *const Int8KernelLib,
                dk: *const DFlash2KernelLib,
                mode: u8, // 0=I8, 1=Q4+rescore, 2=Q2+rescore
                x32: *const Buffer,
                x16: *const Buffer,
                w_i8: *const MetalLinearWeight,
                flm_opt: ?*const DFlash2FastLmHeadCache,
                lbuf: *const Buffer,
                pids: *const Buffer,
                pvals: *const Buffer,
                out_ids: *const Buffer,
                out_vals: *const Buffer,
                vlen: usize,
            ) !f64 {
                var times: [5]f64 = undefined;
                for (0..6) |it| {
                    const t0 = metal.profiler.hostTimeNs();
                    var cmd = try dev.beginCommandBuffer();
                    defer cmd.deinit();
                    var enc = try cmd.beginComputeEncoder();
                    if (mode == 0) {
                        try ik.encodeMatmulNaxPerRowF16(&enc, BufferSlice.whole(x16), w_i8.i8.weightsSlice(), w_i8.i8.scalesSlice(), null, BufferSlice.whole(lbuf), dl, vlen, d);
                        try dk.encodeTopKSplitVWithTail(&enc, BufferSlice.whole(lbuf), BufferSlice.whole(pids), BufferSlice.whole(pvals), BufferSlice.whole(out_ids), BufferSlice.whole(out_vals), dl, vlen, 16, 0, vlen);
                    } else {
                        const flm = flm_opt.?;
                        if (mode == 1) {
                            try dk.encodeNaxQ4M16(&enc, BufferSlice.whole(x16), BufferSlice.whole(flm.wBuf()), BufferSlice.whole(flm.sbBuf()), BufferSlice.whole(lbuf), dl, vlen, d);
                        } else {
                            try dk.encodeNaxQ2(&enc, BufferSlice.whole(x16), BufferSlice.whole(flm.wBuf()), BufferSlice.whole(flm.sbBuf()), BufferSlice.whole(lbuf), dl, vlen, d);
                        }
                        try dk.encodeTopKSplitVWithTail(&enc, BufferSlice.whole(lbuf), BufferSlice.whole(&flm.cand_part_ids), BufferSlice.whole(&flm.cand_part_vals), BufferSlice.whole(&flm.cand_ids), BufferSlice.whole(&flm.cand_scores), dl, vlen, 32, 0, vlen);
                        try dk.encodeI8RescoreBatch(&enc, BufferSlice.whole(x32), w_i8.i8.weightsSlice(), w_i8.i8.scalesSlice(), BufferSlice.whole(&flm.cand_ids), BufferSlice.whole(&flm.cand_scores), dl, d, 32, vocab);
                        try dk.encodeRescoreSortTopK(&enc, BufferSlice.whole(&flm.cand_ids), BufferSlice.whole(&flm.cand_scores), BufferSlice.whole(out_ids), BufferSlice.whole(out_vals), dl, 32, 16);
                    }
                    enc.end();
                    _ = try cmd.commitAndWait(null, "bench_lm");
                    const dt = @as(f64, @floatFromInt(metal.profiler.hostTimeNs() - t0)) / 1e6;
                    if (it >= 1) times[it - 1] = dt;
                }
                std.mem.sort(f64, &times, {}, std.sort.asc(f64));
                return times[2];
            }
        }.run;

        const lm_full_i8_ms = try benchLm(&device, &int8_k, &df_k, 0, &x_lm_f32, &x_lm_f16, &w_lm, null, &logits_buf, &topk_pids, &topk_pvals, &ref_ids_buf, &ref_vals_buf, vocab);
        const lm_full_q4_ms = try benchLm(&device, &int8_k, &df_k, 1, &x_lm_f32, &x_lm_f16, &w_lm, &flm_q4, &logits_buf, &topk_pids, &topk_pvals, &q4_ids_buf, &q4_vals_buf, vocab);
        const lm_full_q2_ms = try benchLm(&device, &int8_k, &df_k, 2, &x_lm_f32, &x_lm_f16, &w_lm, &flm_q2, &logits_buf, &topk_pids, &topk_pvals, &q2_ids_buf, &q2_vals_buf, vocab);

        const ref_ids = try ref_ids_buf.asSliceConst(u32);
        const q4_ids = try q4_ids_buf.asSliceConst(u32);
        const q2_ids = try q2_ids_buf.asSliceConst(u32);
        var q4_top1_hits: usize = 0;
        var q2_top1_hits: usize = 0;
        var q4_top16_hits: usize = 0;
        var q2_top16_hits: usize = 0;
        for (0..dl) |ri| {
            const r0 = ref_ids[ri * 16];
            if (q4_ids[ri * 16] == r0) q4_top1_hits += 1;
            if (q2_ids[ri * 16] == r0) q2_top1_hits += 1;
            for (0..16) |k| {
                const target_id = ref_ids[ri * 16 + k];
                for (0..16) |j| {
                    if (q4_ids[ri * 16 + j] == target_id) {
                        q4_top16_hits += 1;
                        break;
                    }
                }
                for (0..16) |j| {
                    if (q2_ids[ri * 16 + j] == target_id) {
                        q2_top16_hits += 1;
                        break;
                    }
                }
            }
        }

        const lm_med_i8_ms = try benchLm(&device, &int8_k, &df_k, 0, &x_lm_f32, &x_lm_f16, &w_lm, null, &logits_buf, &topk_pids, &topk_pvals, &ref_ids_buf, &ref_vals_buf, med_vocab);
        const lm_med_q4_ms = try benchLm(&device, &int8_k, &df_k, 1, &x_lm_f32, &x_lm_f16, &w_lm, &flm_q4, &logits_buf, &topk_pids, &topk_pvals, &q4_ids_buf, &q4_vals_buf, med_vocab);
        const lm_med_q2_ms = try benchLm(&device, &int8_k, &df_k, 2, &x_lm_f32, &x_lm_f16, &w_lm, &flm_q2, &logits_buf, &topk_pids, &topk_pvals, &q2_ids_buf, &q2_vals_buf, med_vocab);

        // 4. Batched B=8 Selector CPU timing (serial vs parallel SelectorWorkerPool)
        const cb_rows: usize = 4096;
        const cb_rank: usize = 256;
        const cb_data = try allocator.alloc(i8, cb_rows * cb_rank);
        defer allocator.free(cb_data);
        const cb_scales = try allocator.alloc(f32, cb_rows);
        defer allocator.free(cb_scales);
        {
            var rng = SplitMix64.init(0xDF27_3003);
            for (cb_data) |*v| v.* = @intCast(@as(i32, @intFromFloat((rng.nextUnitF64() * 2.0 - 1.0) * 120.0)));
            for (cb_scales) |*v| v.* = 0.005;
        }
        const cb = CodebookTable{ .i8 = .{ .data = cb_data, .scales = cb_scales, .rows = cb_rows, .cols = cb_rank } };
        var sel_ids: [8 * dl * 16]u32 = undefined;
        var sel_vals: [8 * dl * 16]f32 = undefined;
        var sel_h: [8 * dl * cb_rank]f32 = undefined;
        for (0..8 * dl) |row| {
            for (0..16) |k| {
                sel_ids[row * 16 + k] = @intCast((row * 19 + k * 7) % cb_rows);
                sel_vals[row * 16 + k] = 10.0 - @as(f32, @floatFromInt(k)) * 0.2;
            }
        }
        for (&sel_h, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 17)) - 8)) * 0.1;
        const b_anchors = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8 };
        const b_samps = [_]?SamplingConfig{ null, null, null, null, null, null, null, null };
        const b_rngs = [_]?*SplitMix64{ null, null, null, null, null, null, null, null };
        var b_res_ser: [8]DFlash2DraftResult = undefined;
        var b_res_par: [8]DFlash2DraftResult = undefined;

        const t0_ser = metal.profiler.hostTimeNs();
        for (0..10) |_| {
            for (0..8) |bi| {
                b_res_ser[bi] = try runPairwisePathSelector(
                    allocator,
                    b_anchors[bi],
                    dl,
                    16,
                    cb_rank,
                    sel_ids[bi * dl * 16 ..][0 .. dl * 16],
                    sel_vals[bi * dl * 16 ..][0 .. dl * 16],
                    sel_h[bi * dl * cb_rank ..][0 .. dl * cb_rank],
                    &cb,
                    &cb,
                    null,
                    null,
                );
            }
        }
        const sel_ser_us = @as(f64, @floatFromInt(metal.profiler.hostTimeNs() - t0_ser)) / 10_000.0;

        const spool = try SelectorWorkerPool.create(allocator);
        defer spool.destroy();
        // Warmup
        try spool.runBatch(8, dl, 16, cb_rank, 0, &b_anchors, &sel_ids, &sel_vals, &sel_h, &cb, &cb, &b_samps, &b_rngs, &b_res_par);
        const t0_par = metal.profiler.hostTimeNs();
        for (0..10) |_| {
            try spool.runBatch(8, dl, 16, cb_rank, 0, &b_anchors, &sel_ids, &sel_vals, &sel_h, &cb, &cb, &b_samps, &b_rngs, &b_res_par);
        }
        const sel_par_us = @as(f64, @floatFromInt(metal.profiler.hostTimeNs() - t0_par)) / 10_000.0;
        for (0..8) |bi| {
            try std.testing.expectEqualSlices(u32, b_res_ser[bi].slice(), b_res_par[bi].slice());
        }

        std.debug.print(
            \\
            \\[DFLASH2-27B BENCH] ingest4:     I8={d:.2}ms -> Q4={d:.2}ms ({d:.2}x)
            \\[DFLASH2-27B BENCH] ingest256:   I8={d:.2}ms -> Q4={d:.2}ms ({d:.2}x)
            \\[DFLASH2-27B BENCH] core5L(B=8): I8={d:.2}ms -> Q4={d:.2}ms ({d:.2}x)
            \\[DFLASH2-27B BENCH] core5L(M64): I8={d:.2}ms -> Q4={d:.2}ms ({d:.2}x)
            \\
        , .{
            ing4_i8_ms,   ing4_q4_ms,   ing4_i8_ms / ing4_q4_ms,
            ing256_i8_ms, ing256_q4_ms, ing256_i8_ms / ing256_q4_ms,
            core8_i8_ms,  core8_q4_ms,  core8_i8_ms / core8_q4_ms,
            core64_i8_ms, core64_q4_ms, core64_i8_ms / core64_q4_ms,
        });
        std.debug.print(
            \\[DFLASH2-27B BENCH] lm_full248K: I8={d:.2}ms | Q4+rescore={d:.2}ms ({d:.2}x, top1={d}/{d}, top16={d}/{d}) | Q2+rescore={d:.2}ms ({d:.2}x, top1={d}/{d}, top16={d}/{d})
            \\[DFLASH2-27B BENCH] lm_med131K:  I8={d:.2}ms | Q4+rescore={d:.2}ms ({d:.2}x) | Q2+rescore={d:.2}ms ({d:.2}x)
            \\[DFLASH2-27B BENCH] total(B=8+full248K): I8={d:.2}ms -> Q4+Q2rescore={d:.2}ms ({d:.2}x) | Q4+Q4rescore={d:.2}ms ({d:.2}x)
            \\[DFLASH2-27B BENCH] selector(B=8): serial={d:.1}us -> parallel={d:.1}us ({d:.2}x)
            \\
        , .{
            lm_full_i8_ms,  lm_full_q4_ms,  lm_full_i8_ms / lm_full_q4_ms,
            q4_top1_hits,   dl,             q4_top16_hits,
            dl * 16,        lm_full_q2_ms,  lm_full_i8_ms / lm_full_q2_ms,
            q2_top1_hits,   dl,             q2_top16_hits,
            dl * 16,        lm_med_i8_ms,   lm_med_q4_ms,
            lm_med_i8_ms / lm_med_q4_ms,    lm_med_q2_ms,
            lm_med_i8_ms / lm_med_q2_ms,    core8_i8_ms + lm_full_i8_ms,
            core8_q4_ms + lm_full_q2_ms,    (core8_i8_ms + lm_full_i8_ms) / (core8_q4_ms + lm_full_q2_ms),
            core8_q4_ms + lm_full_q4_ms,    (core8_i8_ms + lm_full_i8_ms) / (core8_q4_ms + lm_full_q4_ms),
            sel_ser_us,     sel_par_us,     sel_ser_us / @max(sel_par_us, 1.0),
        });

        try std.testing.expectEqual(dl, q4_top1_hits);
        try std.testing.expect(q2_top1_hits >= dl - 1);
        try std.testing.expect(core8_q4_ms < core8_i8_ms);
        try std.testing.expect(lm_full_q2_ms < lm_full_i8_ms);
    }
    try std.testing.expectEqual(base_bufs, device.accounting.live_buffer_count);
    try std.testing.expectEqual(base_bytes, device.accounting.totalAllocatedBytes());
}

test "dflash2 fast lm_head FP16 screening, 16-split Top-K & dual HINT8 rotate parity" {
    var device = try metal.Device.initDefault();
    defer device.deinit();
    if (!device.info.supports_apple10 or !device.info.supports_metal4) return error.SkipZigTest;

    const base_bufs = device.accounting.live_buffer_count;
    const base_bytes = device.accounting.totalAllocatedBytes();
    {
        var int8_k = try Int8KernelLib.init(&device);
        defer int8_k.deinit();
        var df_k = try DFlash2KernelLib.init(&device);
        defer df_k.deinit();

        const median7 = struct {
            fn m(arr: *[7]f64) f64 {
                std.mem.sort(f64, arr, {}, std.sort.asc(f64));
                return arr[3];
            }
        }.m;

        // 1. Parity + timing: rotate_hint8_b256 + cast vs fused rotate_hint8_b256_dual_f32_f16 (Muse K=6656, rows=15)
        {
            const rows: usize = 15;
            const k: usize = 6656;
            const seed: u32 = 0x51A7_9001;
            var x_in = try device.allocShared(rows * k * @sizeOf(f32));
            defer x_in.deinit();
            var ref_f32 = try device.allocShared(rows * k * @sizeOf(f32));
            defer ref_f32.deinit();
            var ref_f16 = try device.allocShared(rows * k * @sizeOf(u16));
            defer ref_f16.deinit();
            var dual_f32 = try device.allocShared(rows * k * @sizeOf(f32));
            defer dual_f32.deinit();
            var dual_f16 = try device.allocShared(rows * k * @sizeOf(u16));
            defer dual_f16.deinit();
            {
                var rng = SplitMix64.init(0xA1B2_0001);
                const sl = try x_in.asSliceMut(f32);
                for (sl) |*v| v.* = @floatCast((rng.nextUnitF64() * 2.0 - 1.0) * 1.5);
            }
            {
                var cmd = try device.beginCommandBuffer();
                defer cmd.deinit();
                var enc = try cmd.beginComputeEncoder();
                try int8_k.encodeRotateHint8B256(&enc, BufferSlice.whole(&x_in), BufferSlice.whole(&ref_f32), rows, k, seed);
                enc.memoryBarrier();
                try int8_k.encodeCastF32ToF16(&enc, BufferSlice.whole(&ref_f32), BufferSlice.whole(&ref_f16), rows * k);
                try df_k.encodeRotateHint8B256DualF32F16(&enc, BufferSlice.whole(&x_in), BufferSlice.whole(&dual_f32), BufferSlice.whole(&dual_f16), rows, k, seed);
                enc.end();
                _ = try cmd.commitAndWait(null, "parity_rot_dual");
            }
            const r32 = try ref_f32.asSliceConst(f32);
            const d32 = try dual_f32.asSliceConst(f32);
            const r16 = try ref_f16.asSliceConst(u16);
            const d16 = try dual_f16.asSliceConst(u16);
            var max_diff_f32: f32 = 0.0;
            for (r32, d32) |a, b| max_diff_f32 = @max(max_diff_f32, @abs(a - b));
            var f16_mismatches: usize = 0;
            for (r16, d16) |a, b| {
                if (a != b) f16_mismatches += 1;
            }
            try std.testing.expect(max_diff_f32 < 1e-6);
            try std.testing.expectEqual(@as(usize, 0), f16_mismatches);

            var t_old: [7]f64 = undefined;
            var t_new: [7]f64 = undefined;
            for (0..9) |it| {
                const ta0 = metal.profiler.hostTimeNs();
                {
                    var cmd = try device.beginCommandBuffer();
                    defer cmd.deinit();
                    var enc = try cmd.beginComputeEncoder();
                    for (0..10) |_| {
                        try int8_k.encodeRotateHint8B256(&enc, BufferSlice.whole(&x_in), BufferSlice.whole(&ref_f32), rows, k, seed);
                        enc.memoryBarrier();
                        try int8_k.encodeCastF32ToF16(&enc, BufferSlice.whole(&ref_f32), BufferSlice.whole(&ref_f16), rows * k);
                        enc.memoryBarrier();
                    }
                    enc.end();
                    _ = try cmd.commitAndWait(null, "bench_rot_old");
                }
                const dt_old = @as(f64, @floatFromInt(metal.profiler.hostTimeNs() - ta0)) / 10_000.0;

                const tb0 = metal.profiler.hostTimeNs();
                {
                    var cmd = try device.beginCommandBuffer();
                    defer cmd.deinit();
                    var enc = try cmd.beginComputeEncoder();
                    for (0..10) |_| {
                        try df_k.encodeRotateHint8B256DualF32F16(&enc, BufferSlice.whole(&x_in), BufferSlice.whole(&dual_f32), BufferSlice.whole(&dual_f16), rows, k, seed);
                        enc.memoryBarrier();
                    }
                    enc.end();
                    _ = try cmd.commitAndWait(null, "bench_rot_new");
                }
                const dt_new = @as(f64, @floatFromInt(metal.profiler.hostTimeNs() - tb0)) / 10_000.0;
                if (it >= 2) {
                    t_old[it - 2] = dt_old;
                    t_new[it - 2] = dt_new;
                }
            }
            std.debug.print(
                "\n[AB ROTATE_DUAL 15x6656] old(rot+cast)={d:.1}us vs dual={d:.1}us ({d:.2}x) max_diff={e:.2}\n",
                .{ median7(&t_old), median7(&t_new), median7(&t_old) / median7(&t_new), max_diff_f32 },
            );
        }

        // 2. Fast lm_head A/B: Q2/Q4 F32 vs F16 screening (+ 16-split TopK + tail-slice parity)
        //    Qwen3.8 (K=5120, V=248320/131072/65536/32768, dl=7 & B=8 dl=56) & Muse (K=6656, V=202048/65536/32768, dl=15)
        const LmCase = struct { name: []const u8, k: usize, vocab: usize, rows: usize, tail: usize };
        const lm_cases = [_]LmCase{
            .{ .name = "Q38-248K-dl7", .k = 5120, .vocab = 248_320, .rows = 7, .tail = 0 },
            .{ .name = "Q38-131K+tail-dl7", .k = 5120, .vocab = 131_072, .rows = 7, .tail = 512 },
            .{ .name = "Q38-65K-dl7", .k = 5120, .vocab = 65_536, .rows = 7, .tail = 0 },
            .{ .name = "Q38-32K-dl7", .k = 5120, .vocab = 32_768, .rows = 7, .tail = 0 },
            .{ .name = "Q38-248K-B8(dl56)", .k = 5120, .vocab = 248_320, .rows = 56, .tail = 0 },
            .{ .name = "Muse-202K-dl15", .k = 6656, .vocab = 202_048, .rows = 15, .tail = 0 },
            .{ .name = "Muse-65K+tail-dl15", .k = 6656, .vocab = 65_536, .rows = 15, .tail = 512 },
            .{ .name = "Muse-32K-dl15", .k = 6656, .vocab = 32_768, .rows = 15, .tail = 0 },
        };

        var w_lm_5120 = try makeSyntheticTiledI8(&device, 248_320, 5120, 0xAB03_0001);
        defer w_lm_5120.deinit();
        var flm_q2_5120 = try DFlash2FastLmHeadCache.build(&device, &df_k, &w_lm_5120, true, 56);
        defer flm_q2_5120.deinit();

        var w_lm_6656 = try makeSyntheticTiledI8(&device, 202_048, 6656, 0xAB03_0002);
        defer w_lm_6656.deinit();
        var flm_q2_6656 = try DFlash2FastLmHeadCache.build(&device, &df_k, &w_lm_6656, true, 16);
        defer flm_q2_6656.deinit();

        var lm_x32 = try device.allocShared(56 * 6656 * @sizeOf(f32));
        defer lm_x32.deinit();
        var lm_x16 = try device.allocPrivate(56 * 6656 * @sizeOf(u16));
        defer lm_x16.deinit();
        var lm_logits = try device.allocPrivate(56 * 248_320 * @sizeOf(f32));
        defer lm_logits.deinit();
        var lm_pids = try device.allocPrivate(56 * MAX_DFLASH2_TOPK_SPLITS * 32 * @sizeOf(u32));
        defer lm_pids.deinit();
        var lm_pvals = try device.allocPrivate(56 * MAX_DFLASH2_TOPK_SPLITS * 32 * @sizeOf(f32));
        defer lm_pvals.deinit();
        var lm_out_ids_a = try device.allocShared(56 * 16 * @sizeOf(u32));
        defer lm_out_ids_a.deinit();
        var lm_out_vals_a = try device.allocShared(56 * 16 * @sizeOf(f32));
        defer lm_out_vals_a.deinit();
        var lm_out_ids_b = try device.allocShared(56 * 16 * @sizeOf(u32));
        defer lm_out_ids_b.deinit();
        var lm_out_vals_b = try device.allocShared(56 * 16 * @sizeOf(f32));
        defer lm_out_vals_b.deinit();

        {
            var rng = SplitMix64.init(0xAB04_0001);
            const sl = try lm_x32.asSliceMut(f32);
            const w_sl = try w_lm_5120.i8.weights.asSliceConst(i8);
            for (0..56) |r| {
                const pr = (r * 3571 + 17) % 32000;
                for (0..5120) |c| {
                    sl[r * 5120 + c] = @as(f32, @floatFromInt(w_sl[pr * 5120 + c])) * 0.0025 + @as(f32, @floatCast((rng.nextUnitF64() * 2.0 - 1.0) * 0.15));
                }
            }
            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoder();
            try int8_k.encodeCastF32ToF16(&enc, BufferSlice.whole(&lm_x32), BufferSlice.whole(&lm_x16), 56 * 6656);
            enc.end();
            _ = try cmd.commitAndWait(null, "ab_lm_cast");
        }

        for (lm_cases) |lc| {
            const w_i8: *const MetalLinearWeight = if (lc.k == 5120) &w_lm_5120 else &w_lm_6656;
            const flm_q2: *const DFlash2FastLmHeadCache = if (lc.k == 5120) &flm_q2_5120 else &flm_q2_6656;
            const full_v: usize = if (lc.k == 5120) 248_320 else 202_048;
            const tail_start: usize = full_v - lc.tail;

            var t_i8: [7]f64 = undefined;
            var t_f32: [7]f64 = undefined;
            var t_f16: [7]f64 = undefined;
            var t_tk32: [7]f64 = undefined;
            var t_tk16: [7]f64 = undefined;

            for (0..9) |it| {
                // 0: I8 NAX + F32 TopK
                const t0 = metal.profiler.hostTimeNs();
                {
                    var cmd = try device.beginCommandBuffer();
                    defer cmd.deinit();
                    var enc = try cmd.beginComputeEncoder();
                    try int8_k.encodeMatmulNaxPerRowF16(&enc, BufferSlice.whole(&lm_x16), w_i8.i8.weightsSlice(), w_i8.i8.scalesSlice(), null, BufferSlice.whole(&lm_logits), lc.rows, lc.vocab, lc.k);
                    enc.memoryBarrier();
                    try df_k.encodeTopKSplitVWithTail(&enc, BufferSlice.whole(&lm_logits), BufferSlice.whole(&lm_pids), BufferSlice.whole(&lm_pvals), BufferSlice.whole(&lm_out_ids_a), BufferSlice.whole(&lm_out_vals_a), lc.rows, lc.vocab, 16, 0, lc.vocab);
                    enc.end();
                    _ = try cmd.commitAndWait(null, "ab_lm_i8");
                }
                const dt_i8 = @as(f64, @floatFromInt(metal.profiler.hostTimeNs() - t0)) / 1e6;

                // 1: Q2 F32 + F32 TopK + rescore
                const t1 = metal.profiler.hostTimeNs();
                {
                    var cmd = try device.beginCommandBuffer();
                    defer cmd.deinit();
                    var enc = try cmd.beginComputeEncoder();
                    try df_k.encodeNaxQ2(&enc, BufferSlice.whole(&lm_x16), BufferSlice.whole(flm_q2.wBuf()), BufferSlice.whole(flm_q2.sbBuf()), BufferSlice.whole(&lm_logits), lc.rows, lc.vocab, lc.k);
                    if (lc.tail > 0) {
                        const w_tail = BufferSlice.at(flm_q2.wBuf(), @as(u64, @intCast(tail_start * (lc.k / 4))));
                        const sb_tail = BufferSlice.at(flm_q2.sbBuf(), @as(u64, @intCast(tail_start * (lc.k / 64) * @sizeOf(u32))));
                        const out_tail = BufferSlice.at(&lm_logits, @as(u64, @intCast(lc.rows * lc.vocab)) * @sizeOf(f32));
                        try df_k.encodeNaxQ2(&enc, BufferSlice.whole(&lm_x16), w_tail, sb_tail, out_tail, lc.rows, lc.tail, lc.k);
                    }
                    enc.memoryBarrier();
                    try df_k.encodeTopKSplitVWithTail(&enc, BufferSlice.whole(&lm_logits), BufferSlice.whole(&flm_q2.cand_part_ids), BufferSlice.whole(&flm_q2.cand_part_vals), BufferSlice.whole(&flm_q2.cand_ids), BufferSlice.whole(&flm_q2.cand_scores), lc.rows, lc.vocab, 32, lc.tail, tail_start);
                    enc.memoryBarrier();
                    try df_k.encodeI8RescoreBatch(&enc, BufferSlice.whole(&lm_x32), w_i8.i8.weightsSlice(), w_i8.i8.scalesSlice(), BufferSlice.whole(&flm_q2.cand_ids), BufferSlice.whole(&flm_q2.cand_scores), lc.rows, lc.k, 32, full_v);
                    enc.memoryBarrier();
                    try df_k.encodeRescoreSortTopK(&enc, BufferSlice.whole(&flm_q2.cand_ids), BufferSlice.whole(&flm_q2.cand_scores), BufferSlice.whole(&lm_out_ids_a), BufferSlice.whole(&lm_out_vals_a), lc.rows, 32, 16);
                    enc.end();
                    _ = try cmd.commitAndWait(null, "ab_lm_q2_f32");
                }
                const dt_f32 = @as(f64, @floatFromInt(metal.profiler.hostTimeNs() - t1)) / 1e6;

                // Isolated TopK F32 timing
                const tk0 = metal.profiler.hostTimeNs();
                {
                    var cmd = try device.beginCommandBuffer();
                    defer cmd.deinit();
                    var enc = try cmd.beginComputeEncoder();
                    try df_k.encodeTopKSplitVWithTail(&enc, BufferSlice.whole(&lm_logits), BufferSlice.whole(&flm_q2.cand_part_ids), BufferSlice.whole(&flm_q2.cand_part_vals), BufferSlice.whole(&flm_q2.cand_ids), BufferSlice.whole(&flm_q2.cand_scores), lc.rows, lc.vocab, 32, lc.tail, tail_start);
                    enc.end();
                    _ = try cmd.commitAndWait(null, "ab_tk_f32");
                }
                const dt_tk32 = @as(f64, @floatFromInt(metal.profiler.hostTimeNs() - tk0)) / 1e3;

                // 2: Q2 F16 + F16 TopK + rescore
                const t2 = metal.profiler.hostTimeNs();
                {
                    var cmd = try device.beginCommandBuffer();
                    defer cmd.deinit();
                    var enc = try cmd.beginComputeEncoder();
                    try df_k.encodeNaxQ2F16Out(&enc, BufferSlice.whole(&lm_x16), BufferSlice.whole(flm_q2.wBuf()), BufferSlice.whole(flm_q2.sbBuf()), BufferSlice.whole(&lm_logits), lc.rows, lc.vocab, lc.k);
                    if (lc.tail > 0) {
                        const w_tail = BufferSlice.at(flm_q2.wBuf(), @as(u64, @intCast(tail_start * (lc.k / 4))));
                        const sb_tail = BufferSlice.at(flm_q2.sbBuf(), @as(u64, @intCast(tail_start * (lc.k / 64) * @sizeOf(u32))));
                        const out_tail = BufferSlice.at(&lm_logits, @as(u64, @intCast(lc.rows * lc.vocab)) * @sizeOf(u16));
                        try df_k.encodeNaxQ2F16Out(&enc, BufferSlice.whole(&lm_x16), w_tail, sb_tail, out_tail, lc.rows, lc.tail, lc.k);
                    }
                    enc.memoryBarrier();
                    try df_k.encodeTopKSplitVF16WithTail(&enc, BufferSlice.whole(&lm_logits), BufferSlice.whole(&flm_q2.cand_part_ids), BufferSlice.whole(&flm_q2.cand_part_vals), BufferSlice.whole(&flm_q2.cand_ids), BufferSlice.whole(&flm_q2.cand_scores), lc.rows, lc.vocab, 32, lc.tail, tail_start);
                    enc.memoryBarrier();
                    try df_k.encodeI8RescoreTopKFused(&enc, BufferSlice.whole(&lm_x32), w_i8.i8.weightsSlice(), w_i8.i8.scalesSlice(), BufferSlice.whole(&flm_q2.cand_ids), BufferSlice.whole(&lm_out_ids_b), BufferSlice.whole(&lm_out_vals_b), lc.rows, lc.k, 32, 16, full_v);
                    enc.end();
                    _ = try cmd.commitAndWait(null, "ab_lm_q2_f16");
                }
                const dt_f16 = @as(f64, @floatFromInt(metal.profiler.hostTimeNs() - t2)) / 1e6;

                // Isolated TopK F16 timing
                const tk1 = metal.profiler.hostTimeNs();
                {
                    var cmd = try device.beginCommandBuffer();
                    defer cmd.deinit();
                    var enc = try cmd.beginComputeEncoder();
                    try df_k.encodeTopKSplitVF16WithTail(&enc, BufferSlice.whole(&lm_logits), BufferSlice.whole(&flm_q2.cand_part_ids), BufferSlice.whole(&flm_q2.cand_part_vals), BufferSlice.whole(&flm_q2.cand_ids), BufferSlice.whole(&flm_q2.cand_scores), lc.rows, lc.vocab, 32, lc.tail, tail_start);
                    enc.end();
                    _ = try cmd.commitAndWait(null, "ab_tk_f16");
                }
                const dt_tk16 = @as(f64, @floatFromInt(metal.profiler.hostTimeNs() - tk1)) / 1e3;

                if (it >= 2) {
                    t_i8[it - 2] = dt_i8;
                    t_f32[it - 2] = dt_f32;
                    t_f16[it - 2] = dt_f16;
                    t_tk32[it - 2] = dt_tk32;
                    t_tk16[it - 2] = dt_tk16;
                }
            }
            const ids_a = (try lm_out_ids_a.asSliceConst(u32))[0 .. lc.rows * 16];
            const ids_b = (try lm_out_ids_b.asSliceConst(u32))[0 .. lc.rows * 16];
            var top1_eq: usize = 0;
            for (0..lc.rows) |r| {
                if (ids_a[r * 16] == ids_b[r * 16]) top1_eq += 1;
            }
            std.debug.print(
                "[AB LM {s}] I8={d:.2}ms | Q2_f32={d:.2}ms (tk={d:.0}us) -> Q2_f16={d:.2}ms (tk={d:.0}us, {d:.2}x total, {d:.2}x tk, top1_eq={d}/{d})\n",
                .{
                    lc.name,
                    median7(&t_i8),
                    median7(&t_f32),
                    median7(&t_tk32),
                    median7(&t_f16),
                    median7(&t_tk16),
                    median7(&t_f32) / median7(&t_f16),
                    median7(&t_tk32) / median7(&t_tk16),
                    top1_eq,
                    lc.rows,
                },
            );
            try std.testing.expectEqual(lc.rows, top1_eq);
        }
    }
    try std.testing.expectEqual(base_bufs, device.accounting.live_buffer_count);
    try std.testing.expectEqual(base_bytes, device.accounting.totalAllocatedBytes());
}

test "dflash2 Muse-30B batched W8A8 NAX, bitonic Top-K, fused rescore, and shared Q2 cache" {
    const allocator = std.testing.allocator;
    var device = try metal.Device.initDefault();
    defer device.deinit();
    if (!device.info.supports_apple10 or !device.info.supports_metal4) return error.SkipZigTest;

    const base_bufs = device.accounting.live_buffer_count;
    const base_bytes = device.accounting.totalAllocatedBytes();
    {
        var photon_k = try PhotonKernelLib.init(&device);
        defer photon_k.deinit();
        var q38_k = try Qwen38KernelLib.init(&device);
        defer q38_k.deinit();
        var int8_k = try Int8KernelLib.init(&device);
        defer int8_k.deinit();
        var df_k = try DFlash2KernelLib.init(&device);
        defer df_k.deinit();
        try std.testing.expect(df_k.hasNaxW8A8Batch());

        // 1. Strict numerical parity of W8A8 batched QKV, W8A8 SwiGLU, quantize_row_f16_to_i8_pc,
        //    and silu_mul_quantize_row_f32_to_i8_pc vs W8A16 reference (including non-multiple M=95!)
        {
            const k: usize = 256;
            const n_q: usize = 128;
            const n_kv: usize = 64;
            const m_test: usize = 95;
            const m_pad: usize = 128;

            var xf16 = try device.allocShared(m_pad * k * @sizeOf(u16));
            defer xf16.deinit();
            var xi8 = try device.allocPrivate(m_pad * k);
            defer xi8.deinit();
            var xsc = try device.allocPrivate(m_pad * @sizeOf(f32));
            defer xsc.deinit();
            var wq = try makeSyntheticTiledI8(&device, n_q, k, 0xDF88_0001);
            defer wq.deinit();
            var wk = try makeSyntheticTiledI8(&device, n_kv, k, 0xDF88_0002);
            defer wk.deinit();
            var wv = try makeSyntheticTiledI8(&device, n_kv, k, 0xDF88_0003);
            defer wv.deinit();
            var wu = try makeSyntheticTiledI8(&device, n_q, k, 0xDF88_0004);
            defer wu.deinit();
            {
                var rng = SplitMix64.init(0xDF88_1001);
                const s = try xf16.asSliceMut(u16);
                @memset(s, 0);
                for (0..m_test * k) |i| {
                    const f: f16 = @floatCast((rng.nextUnitF64() * 2.0 - 1.0) * 0.5);
                    s[i] = @bitCast(f);
                }
            }

            var ref_q = try device.allocShared(m_test * n_q * @sizeOf(f32));
            defer ref_q.deinit();
            var ref_k = try device.allocShared(m_test * n_kv * @sizeOf(f32));
            defer ref_k.deinit();
            var ref_v = try device.allocShared(m_test * n_kv * @sizeOf(f32));
            defer ref_v.deinit();
            var got_q = try device.allocShared(m_test * n_q * @sizeOf(f32));
            defer got_q.deinit();
            var got_k = try device.allocShared(m_test * n_kv * @sizeOf(f32));
            defer got_k.deinit();
            var got_v = try device.allocShared(m_test * n_kv * @sizeOf(f32));
            defer got_v.deinit();
            var ref_sw = try device.allocShared(m_test * n_q * @sizeOf(u16));
            defer ref_sw.deinit();
            var got_sw = try device.allocShared(m_test * n_q * @sizeOf(u16));
            defer got_sw.deinit();

            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoder();
            try df_k.encodeQuantizeRowF16ToI8Pc(&enc, BufferSlice.whole(&xf16), BufferSlice.whole(&xi8), BufferSlice.whole(&xsc), m_test, k);
            try df_k.encodeNaxQkvM32(&enc, BufferSlice.whole(&xf16), wq.i8.weightsSlice(), wq.i8.scalesSlice(), wk.i8.weightsSlice(), wk.i8.scalesSlice(), wv.i8.weightsSlice(), wv.i8.scalesSlice(), BufferSlice.whole(&ref_q), BufferSlice.whole(&ref_k), BufferSlice.whole(&ref_v), m_test, n_q, n_kv, k);
            try df_k.encodeNaxW8A8PcQkvM32(&enc, BufferSlice.whole(&xi8), BufferSlice.whole(&xsc), wq.i8.weightsSlice(), wq.i8.scalesSlice(), wk.i8.weightsSlice(), wk.i8.scalesSlice(), wv.i8.weightsSlice(), wv.i8.scalesSlice(), BufferSlice.whole(&got_q), BufferSlice.whole(&got_k), BufferSlice.whole(&got_v), m_test, n_q, n_kv, k);
            try df_k.encodeNaxSwigluM32F16(&enc, BufferSlice.whole(&xf16), wq.i8.weightsSlice(), wq.i8.scalesSlice(), wu.i8.weightsSlice(), wu.i8.scalesSlice(), BufferSlice.whole(&ref_sw), m_test, n_q, k);
            try df_k.encodeNaxW8A8PcSwigluM32F16(&enc, BufferSlice.whole(&xi8), BufferSlice.whole(&xsc), wq.i8.weightsSlice(), wq.i8.scalesSlice(), wu.i8.weightsSlice(), wu.i8.scalesSlice(), BufferSlice.whole(&got_sw), m_test, n_q, k);
            enc.end();
            _ = try cmd.commitAndWait(null, "muse_w8a8_parity");

            try std.testing.expect(testCosineSim(try ref_q.asSliceConst(f32), try got_q.asSliceConst(f32)) >= 0.9999);
            try std.testing.expect(testCosineSim(try ref_k.asSliceConst(f32), try got_k.asSliceConst(f32)) >= 0.9999);
            try std.testing.expect(testCosineSim(try ref_v.asSliceConst(f32), try got_v.asSliceConst(f32)) >= 0.9999);
            const sw_a = try ref_sw.asSliceConst(u16);
            const sw_b = try got_sw.asSliceConst(u16);
            var dot_sw: f64 = 0;
            var na_sw: f64 = 0;
            var nb_sw: f64 = 0;
            for (sw_a, sw_b) |xa, xb| {
                const fa: f64 = @floatCast(@as(f16, @bitCast(xa)));
                const fb: f64 = @floatCast(@as(f16, @bitCast(xb)));
                dot_sw += fa * fb;
                na_sw += fa * fa;
                nb_sw += fb * fb;
            }
            const cos_sw = dot_sw / @sqrt(na_sw * nb_sw);
            try std.testing.expect(cos_sw >= 0.9998);
        }

        // 2. Muse-30B Exact Dimensions (D=6656, FF=19968, Q=4096, KV=1024, cproj=1664, fc_in=33280, 5L)
        //    Microbenchmark: W8A16 32x32 vs W8A8 32x32 vs W8A8 Hybrid (64x128 for large N) at M=64 & M=128
        {
            const d: usize = 6656;
            const fc_in: usize = 33_280;
            const q_dim: usize = 4096;
            const kv_dim: usize = 1024;
            const ff: usize = 19_968;
            const cproj: usize = 1664;
            const n_layers: usize = 5;

            var w_fc = try makeSyntheticTiledI8(&device, d, fc_in, 0xDF99_0001);
            defer w_fc.deinit();
            var w_cproj = try makeSyntheticTiledI8(&device, cproj, d, 0xDF99_0002);
            defer w_cproj.deinit();
            var w_q = try makeSyntheticTiledI8(&device, q_dim, d, 0xDF99_0003);
            defer w_q.deinit();
            var w_kv = try makeSyntheticTiledI8(&device, kv_dim, d, 0xDF99_0004);
            defer w_kv.deinit();
            var w_o = try makeSyntheticTiledI8(&device, d, q_dim, 0xDF99_0005);
            defer w_o.deinit();
            var w_gate = try makeSyntheticTiledI8(&device, ff, d, 0xDF99_0006);
            defer w_gate.deinit();
            var w_up = try makeSyntheticTiledI8(&device, ff, d, 0xDF99_0007);
            defer w_up.deinit();
            var w_down = try makeSyntheticTiledI8(&device, d, ff, 0xDF99_0008);
            defer w_down.deinit();

            var x_f16 = try device.allocPrivate(128 * ff * @sizeOf(u16));
            defer x_f16.deinit();
            var ff_f16 = try device.allocPrivate(128 * ff * @sizeOf(u16));
            defer ff_f16.deinit();
            var x_i8 = try device.allocPrivate(128 * ff);
            defer x_i8.deinit();
            var x_sc = try device.allocPrivate(128 * @sizeOf(f32));
            defer x_sc.deinit();
            var out_a = try device.allocPrivate(128 * q_dim * @sizeOf(f32));
            defer out_a.deinit();
            var out_b = try device.allocPrivate(128 * kv_dim * @sizeOf(f32));
            defer out_b.deinit();
            var out_c = try device.allocPrivate(128 * d * @sizeOf(f32));
            defer out_c.deinit();
            var x_ing = try device.allocPrivate(16 * fc_in * @sizeOf(f32));
            defer x_ing.deinit();
            var x_ing16 = try device.allocPrivate(16 * fc_in * @sizeOf(u16));
            defer x_ing16.deinit();

            const median5 = struct {
                fn f(a: *[5]f64) f64 {
                    std.mem.sort(f64, a, {}, std.sort.asc(f64));
                    return a[2];
                }
            }.f;

            // mode 0=W8A16_16x32, 1=W8A16_32x32, 2=W8A8_32x32(fused QKV + fused SwiGLU)
            const runCore5L = struct {
                fn f(
                    dev: *Device,
                    dk: *const DFlash2KernelLib,
                    mode: u8,
                    m_val: usize,
                    xf: *const Buffer,
                    fff: *const Buffer,
                    xi: *const Buffer,
                    xs: *const Buffer,
                    oa: *const Buffer,
                    ob: *const Buffer,
                    oc: *const Buffer,
                    wc: *const MetalLinearWeight,
                    wq_m: *const MetalLinearWeight,
                    wkv_m: *const MetalLinearWeight,
                    wo_m: *const MetalLinearWeight,
                    wg_m: *const MetalLinearWeight,
                    wu_m: *const MetalLinearWeight,
                    wd_m: *const MetalLinearWeight,
                ) !f64 {
                    var times: [5]f64 = undefined;
                    for (0..6) |it| {
                        const t0 = metal.profiler.hostTimeNs();
                        var cmd = try dev.beginCommandBuffer();
                        defer cmd.deinit();
                        var enc = try cmd.beginComputeEncoder();
                        for (0..n_layers) |_| {
                            switch (mode) {
                                0 => {
                                    try dk.encodeNaxM16(&enc, BufferSlice.whole(xf), wc.i8.weightsSlice(), wc.i8.scalesSlice(), BufferSlice.whole(oc), m_val, cproj, d);
                                    try dk.encodeNaxQkvM16(&enc, BufferSlice.whole(xf), wq_m.i8.weightsSlice(), wq_m.i8.scalesSlice(), wkv_m.i8.weightsSlice(), wkv_m.i8.scalesSlice(), wkv_m.i8.weightsSlice(), wkv_m.i8.scalesSlice(), BufferSlice.whole(oa), BufferSlice.whole(ob), BufferSlice.whole(ob), m_val, q_dim, kv_dim, d);
                                    try dk.encodeNaxM16(&enc, BufferSlice.whole(xf), wo_m.i8.weightsSlice(), wo_m.i8.scalesSlice(), BufferSlice.whole(oc), m_val, d, q_dim);
                                    try dk.encodeNaxM16(&enc, BufferSlice.whole(xf), wc.i8.weightsSlice(), wc.i8.scalesSlice(), BufferSlice.whole(oc), m_val, cproj, d);
                                    try dk.encodeNaxSwigluM16F16(&enc, BufferSlice.whole(xf), wg_m.i8.weightsSlice(), wg_m.i8.scalesSlice(), wu_m.i8.weightsSlice(), wu_m.i8.scalesSlice(), BufferSlice.whole(fff), m_val, ff, d);
                                    try dk.encodeNaxM16(&enc, BufferSlice.whole(fff), wd_m.i8.weightsSlice(), wd_m.i8.scalesSlice(), BufferSlice.whole(oc), m_val, d, ff);
                                },
                                1 => {
                                    try dk.encodeNaxM32(&enc, BufferSlice.whole(xf), wc.i8.weightsSlice(), wc.i8.scalesSlice(), BufferSlice.whole(oc), m_val, cproj, d);
                                    try dk.encodeNaxQkvM32(&enc, BufferSlice.whole(xf), wq_m.i8.weightsSlice(), wq_m.i8.scalesSlice(), wkv_m.i8.weightsSlice(), wkv_m.i8.scalesSlice(), wkv_m.i8.weightsSlice(), wkv_m.i8.scalesSlice(), BufferSlice.whole(oa), BufferSlice.whole(ob), BufferSlice.whole(ob), m_val, q_dim, kv_dim, d);
                                    try dk.encodeNaxM32(&enc, BufferSlice.whole(xf), wo_m.i8.weightsSlice(), wo_m.i8.scalesSlice(), BufferSlice.whole(oc), m_val, d, q_dim);
                                    try dk.encodeNaxM32(&enc, BufferSlice.whole(xf), wc.i8.weightsSlice(), wc.i8.scalesSlice(), BufferSlice.whole(oc), m_val, cproj, d);
                                    try dk.encodeNaxSwigluM32F16(&enc, BufferSlice.whole(xf), wg_m.i8.weightsSlice(), wg_m.i8.scalesSlice(), wu_m.i8.weightsSlice(), wu_m.i8.scalesSlice(), BufferSlice.whole(fff), m_val, ff, d);
                                    try dk.encodeNaxM32(&enc, BufferSlice.whole(fff), wd_m.i8.weightsSlice(), wd_m.i8.scalesSlice(), BufferSlice.whole(oc), m_val, d, ff);
                                },
                                2 => {
                                    try dk.encodeQuantizeRowF16ToI8Pc(&enc, BufferSlice.whole(xf), BufferSlice.whole(xi), BufferSlice.whole(xs), m_val, d);
                                    try dk.encodeNaxW8A8PcSg8K64(&enc, BufferSlice.whole(xi), BufferSlice.whole(xs), wc.i8.weightsSlice(), wc.i8.scalesSlice(), BufferSlice.whole(oc), m_val, cproj, d);
                                    try dk.encodeQuantizeRowF16ToI8Pc(&enc, BufferSlice.whole(xf), BufferSlice.whole(xi), BufferSlice.whole(xs), m_val, d);
                                    try dk.encodeNaxW8A8PcQkvM32(&enc, BufferSlice.whole(xi), BufferSlice.whole(xs), wq_m.i8.weightsSlice(), wq_m.i8.scalesSlice(), wkv_m.i8.weightsSlice(), wkv_m.i8.scalesSlice(), wkv_m.i8.weightsSlice(), wkv_m.i8.scalesSlice(), BufferSlice.whole(oa), BufferSlice.whole(ob), BufferSlice.whole(ob), m_val, q_dim, kv_dim, d);
                                    try dk.encodeQuantizeRowF16ToI8Pc(&enc, BufferSlice.whole(xf), BufferSlice.whole(xi), BufferSlice.whole(xs), m_val, q_dim);
                                    try dk.encodeNaxW8A8PcSg8K64(&enc, BufferSlice.whole(xi), BufferSlice.whole(xs), wo_m.i8.weightsSlice(), wo_m.i8.scalesSlice(), BufferSlice.whole(oc), m_val, d, q_dim);
                                    try dk.encodeQuantizeRowF16ToI8Pc(&enc, BufferSlice.whole(xf), BufferSlice.whole(xi), BufferSlice.whole(xs), m_val, d);
                                    try dk.encodeNaxW8A8PcSg8K64(&enc, BufferSlice.whole(xi), BufferSlice.whole(xs), wc.i8.weightsSlice(), wc.i8.scalesSlice(), BufferSlice.whole(oc), m_val, cproj, d);
                                    try dk.encodeQuantizeRowF16ToI8Pc(&enc, BufferSlice.whole(xf), BufferSlice.whole(xi), BufferSlice.whole(xs), m_val, d);
                                    try dk.encodeNaxW8A8PcSwigluM32F16(&enc, BufferSlice.whole(xi), BufferSlice.whole(xs), wg_m.i8.weightsSlice(), wg_m.i8.scalesSlice(), wu_m.i8.weightsSlice(), wu_m.i8.scalesSlice(), BufferSlice.whole(fff), m_val, ff, d);
                                    try dk.encodeQuantizeRowF16ToI8Pc(&enc, BufferSlice.whole(fff), BufferSlice.whole(xi), BufferSlice.whole(xs), m_val, ff);
                                    try dk.encodeNaxW8A8PcSg8K64(&enc, BufferSlice.whole(xi), BufferSlice.whole(xs), wd_m.i8.weightsSlice(), wd_m.i8.scalesSlice(), BufferSlice.whole(oc), m_val, d, ff);
                                },
                                else => unreachable,
                            }
                        }
                        enc.end();
                        _ = try cmd.commitAndWait(null, "muse_core5L");
                        const dt = @as(f64, @floatFromInt(metal.profiler.hostTimeNs() - t0)) / 1e6;
                        if (it >= 1) times[it - 1] = dt;
                    }
                    return median5(&times);
                }
            }.f;

            const m16_w8a16 = try runCore5L(&device, &df_k, 0, 16, &x_f16, &ff_f16, &x_i8, &x_sc, &out_a, &out_b, &out_c, &w_cproj, &w_q, &w_kv, &w_o, &w_gate, &w_up, &w_down);
            const m32_w8a16 = try runCore5L(&device, &df_k, 1, 32, &x_f16, &ff_f16, &x_i8, &x_sc, &out_a, &out_b, &out_c, &w_cproj, &w_q, &w_kv, &w_o, &w_gate, &w_up, &w_down);
            const m32_w8a8 = try runCore5L(&device, &df_k, 2, 32, &x_f16, &ff_f16, &x_i8, &x_sc, &out_a, &out_b, &out_c, &w_cproj, &w_q, &w_kv, &w_o, &w_gate, &w_up, &w_down);
            const m64_w8a16 = try runCore5L(&device, &df_k, 1, 64, &x_f16, &ff_f16, &x_i8, &x_sc, &out_a, &out_b, &out_c, &w_cproj, &w_q, &w_kv, &w_o, &w_gate, &w_up, &w_down);
            const m64_w8a8 = try runCore5L(&device, &df_k, 2, 64, &x_f16, &ff_f16, &x_i8, &x_sc, &out_a, &out_b, &out_c, &w_cproj, &w_q, &w_kv, &w_o, &w_gate, &w_up, &w_down);
            const m128_w8a16 = try runCore5L(&device, &df_k, 1, 128, &x_f16, &ff_f16, &x_i8, &x_sc, &out_a, &out_b, &out_c, &w_cproj, &w_q, &w_kv, &w_o, &w_gate, &w_up, &w_down);
            const m128_w8a8 = try runCore5L(&device, &df_k, 2, 128, &x_f16, &ff_f16, &x_i8, &x_sc, &out_a, &out_b, &out_c, &w_cproj, &w_q, &w_kv, &w_o, &w_gate, &w_up, &w_down);

            // Ingest M=1,2,3,4 (gemv_i8_smallm vs NAX 16x32) on fc(6656x33280) + 5L k/v
            var ing_gemv_ms: [4]f64 = undefined;
            var ing_nax_ms: [4]f64 = undefined;
            for (0..4) |mi| {
                const m_i = mi + 1;
                inline for (.{ false, true }) |use_nax| {
                    var times: [5]f64 = undefined;
                    for (0..6) |it| {
                        const t0 = metal.profiler.hostTimeNs();
                        var cmd = try device.beginCommandBuffer();
                        defer cmd.deinit();
                        var enc = try cmd.beginComputeEncoder();
                        if (!use_nax) {
                            try df_k.encodeGemvI8SmallM(&enc, BufferSlice.whole(&x_ing), w_fc.i8.weightsSlice(), w_fc.i8.scalesSlice(), BufferSlice.whole(&out_c), m_i, d, fc_in);
                            for (0..n_layers) |_| {
                                try df_k.encodeGemvI8SmallM(&enc, BufferSlice.whole(&out_c), w_kv.i8.weightsSlice(), w_kv.i8.scalesSlice(), BufferSlice.whole(&out_b), m_i, kv_dim, d);
                                try df_k.encodeGemvI8SmallM(&enc, BufferSlice.whole(&out_c), w_kv.i8.weightsSlice(), w_kv.i8.scalesSlice(), BufferSlice.whole(&out_b), m_i, kv_dim, d);
                            }
                        } else {
                            try int8_k.encodeCastF32ToF16(&enc, BufferSlice.whole(&x_ing), BufferSlice.whole(&x_ing16), m_i * fc_in);
                            try df_k.encodeNaxM16(&enc, BufferSlice.whole(&x_ing16), w_fc.i8.weightsSlice(), w_fc.i8.scalesSlice(), BufferSlice.whole(&out_c), m_i, d, fc_in);
                            for (0..n_layers) |_| {
                                try df_k.encodeNaxM16(&enc, BufferSlice.whole(&x_f16), w_kv.i8.weightsSlice(), w_kv.i8.scalesSlice(), BufferSlice.whole(&out_b), m_i, kv_dim, d);
                                try df_k.encodeNaxM16(&enc, BufferSlice.whole(&x_f16), w_kv.i8.weightsSlice(), w_kv.i8.scalesSlice(), BufferSlice.whole(&out_b), m_i, kv_dim, d);
                            }
                        }
                        enc.end();
                        _ = try cmd.commitAndWait(null, "muse_ing");
                        const dt = @as(f64, @floatFromInt(metal.profiler.hostTimeNs() - t0)) / 1e6;
                        if (it >= 1) times[it - 1] = dt;
                    }
                    if (!use_nax) ing_gemv_ms[mi] = median5(&times) else ing_nax_ms[mi] = median5(&times);
                }
            }

            // 5L SWA SDPA at Muse ctx=2048, b=8 vs b=16 (n_heads=32, n_kv=8, hd=128)
            var swa_k_ring = try device.allocPrivate(2048 * kv_dim * @sizeOf(u16));
            defer swa_k_ring.deinit();
            var swa_v_ring = try device.allocPrivate(2048 * kv_dim * @sizeOf(u16));
            defer swa_v_ring.deinit();
            var swa_po = try device.allocPrivate(MAX_DFLASH2_SWA_SPLITS * 16 * q_dim * @sizeOf(f32));
            defer swa_po.deinit();
            var swa_pml = try device.allocPrivate(MAX_DFLASH2_SWA_SPLITS * 16 * 32 * 2 * @sizeOf(f32));
            defer swa_pml.deinit();
            var swa_b8_ms: f64 = 0;
            var swa_b16_ms: f64 = 0;
            inline for (.{ 8, 16 }) |b_swa| {
                var times: [5]f64 = undefined;
                for (0..6) |it| {
                    const t0 = metal.profiler.hostTimeNs();
                    var cmd = try device.beginCommandBuffer();
                    defer cmd.deinit();
                    var enc = try cmd.beginComputeEncoder();
                    for (0..n_layers) |_| {
                        try df_k.encodeNonCausalSwaSdpaNaxHd128F16Out(&enc, BufferSlice.whole(&out_a), BufferSlice.whole(&swa_k_ring), BufferSlice.whole(&swa_v_ring), BufferSlice.whole(&out_b), BufferSlice.whole(&out_b), BufferSlice.whole(&x_f16), BufferSlice.whole(&swa_po), BufferSlice.whole(&swa_pml), b_swa, 2048, 2048, 32, 8, 16);
                    }
                    enc.end();
                    _ = try cmd.commitAndWait(null, "muse_swa");
                    const dt = @as(f64, @floatFromInt(metal.profiler.hostTimeNs() - t0)) / 1e6;
                    if (it >= 1) times[it - 1] = dt;
                }
                if (b_swa == 8) swa_b8_ms = median5(&times) else swa_b16_ms = median5(&times);
            }

            std.debug.print(
                \\
                \\[MUSE-30B DFLASH2 BENCH] core5L M=16:  w8a16={d:.2}ms
                \\[MUSE-30B DFLASH2 BENCH] core5L M=32:  w8a16={d:.2}ms | w8a8_32x32={d:.2}ms ({d:.2}x)
                \\[MUSE-30B DFLASH2 BENCH] core5L M=64:  w8a16={d:.2}ms | w8a8_32x32={d:.2}ms ({d:.2}x)
                \\[MUSE-30B DFLASH2 BENCH] core5L M=128: w8a16={d:.2}ms | w8a8_32x32={d:.2}ms ({d:.2}x)
                \\[MUSE-30B DFLASH2 BENCH] ingest M=1..4 gemv=[{d:.2},{d:.2},{d:.2},{d:.2}]ms vs nax16=[{d:.2},{d:.2},{d:.2},{d:.2}]ms
                \\[MUSE-30B DFLASH2 BENCH] 5L SWA SDPA(ctx=2048): b=8={d:.2}ms vs b=16={d:.2}ms
                \\
            , .{
                m16_w8a16,
                m32_w8a16,      m32_w8a8,  m32_w8a16 / m32_w8a8,
                m64_w8a16,      m64_w8a8,  m64_w8a16 / m64_w8a8,
                m128_w8a16,     m128_w8a8, m128_w8a16 / m128_w8a8,
                ing_gemv_ms[0], ing_gemv_ms[1], ing_gemv_ms[2], ing_gemv_ms[3],
                ing_nax_ms[0],  ing_nax_ms[1],  ing_nax_ms[2],  ing_nax_ms[3],
                swa_b8_ms,      swa_b16_ms,
            });
            try std.testing.expect(m64_w8a8 < m64_w8a16);
            try std.testing.expect(m128_w8a8 < m128_w8a16);
        }

        // 3. End-to-end batched B=4, b=16 (total_b=64 -> W8A8 batched path!) vs single-stream W8A16
        //    + shared prewarmed fast lm_head cache (zero duplicate weight alloc, 0 leaks)
        {
            const cfg = DFlash2Config{
                .vocab_size = 512,
                .hidden_size = 256,
                .intermediate_size = 512,
                .num_hidden_layers = 2,
                .num_attention_heads = 2,
                .num_key_value_heads = 2,
                .head_dim = 128,
                .sliding_window = 64,
                .num_target_layers = 16,
                .block_size = 16,
                .conv_group_size = 16,
                .conv_kernel_size = 2,
                .mask_token_id = 511,
                .selector_rank = 64,
                .selector_top_k = 16,
                .num_target_taps = 2,
                .target_layer_ids = .{ 2, 10, 0, 0, 0, 0, 0, 0 },
            };
            var host = try DFlash2HostWeights.initSynthetic(allocator, cfg, 0xDF77_0001);
            defer host.deinit();
            var weights = try DFlash2MetalWeights.uploadFromHost(allocator, &device, &host, .i8, .private);
            defer weights.deinit();

            var emb_buf = try device.allocShared(cfg.vocab_size * cfg.hidden_size * @sizeOf(f32));
            defer emb_buf.deinit();
            {
                var rng = SplitMix64.init(0xDF77_0002);
                for (try emb_buf.asSliceMut(f32)) |*v| v.* = @floatCast((rng.nextUnitF64() * 2.0 - 1.0) * 0.25);
            }
            var lm_i8 = try MetalLinearWeight.upload(allocator, &device, try emb_buf.asSliceConst(f32), cfg.vocab_size, cfg.hidden_size, .i8, .private);
            defer lm_i8.deinit();
            const target_shared = TargetSharedRef{
                .embed_tokens = .{ .f32 = BufferSlice.whole(&emb_buf) },
                .lm_head = &lm_i8,
            };

            var donor = try DFlash2MetalSession.init(allocator, &device, &photon_k, &q38_k, &int8_k, &df_k, &weights, .{
                .fast_lm_head_mode = .q2_rescore,
            });
            defer donor.deinit();
            try donor.prewarmFastLmHead(target_shared);
            try std.testing.expect(donor.fast_lm_head != null);

            var guest = try DFlash2MetalSession.init(allocator, &device, &photon_k, &q38_k, &int8_k, &df_k, &weights, .{
                .fast_lm_head_mode = .q2_rescore,
            });
            defer guest.deinit();
            const bufs_before_share = device.accounting.live_buffer_count;
            const shared_ok = try guest.shareFastLmHeadFrom(&donor);
            try std.testing.expect(shared_ok);
            try std.testing.expectEqual(bufs_before_share + 5, device.accounting.live_buffer_count);

            const res_donor = try donor.draftStepWithLimit(13, target_shared, null, null, 7);
            const res_guest = try guest.draftStepWithLimit(13, target_shared, null, null, 7);
            try std.testing.expectEqual(@as(usize, 7), res_donor.len);
            try std.testing.expectEqualSlices(u32, res_donor.slice(), res_guest.slice());
            try std.testing.expectEqual(@as(usize, 16), donor.activeBlockSizeForBatch(7, 1));
            try std.testing.expectEqual(@as(usize, 16), donor.activeBlockSizeForBatch(8, 1));

            // End-to-end B=4, dl=15 (total_b=64 -> W8A8 batched path) vs single-stream W8A16 reference!
            const ref15 = try donor.draftStepWithLimit(13, target_shared, null, null, 15);
            const b_slots = [_]usize{ 0, 1, 2, 3 };
            const b_anchors = [_]u32{ 13, 13, 13, 13 };
            const b_samps = [_]?SamplingConfig{ null, null, null, null };
            const b_rngs = [_]?*SplitMix64{ null, null, null, null };
            var b_out: [4]DFlash2DraftResult = undefined;
            for (b_slots) |si| try donor.resetBatchSlot(si);
            try donor.draftBatchStep(&b_slots, &b_anchors, 15, target_shared, &b_samps, &b_rngs, &b_out);
            var exact_matches: usize = 0;
            for (0..15) |j| {
                if (b_out[0].tokens[j] == ref15.tokens[j]) exact_matches += 1;
            }
            std.debug.print("[MUSE-30B W8A8 E2E PARITY B=4 M=64] exact_tok_match={d}/15\n", .{exact_matches});
            try std.testing.expect(exact_matches >= 14);
        }
    }
    try std.testing.expectEqual(base_bufs, device.accounting.live_buffer_count);
    try std.testing.expectEqual(base_bytes, device.accounting.totalAllocatedBytes());
}
