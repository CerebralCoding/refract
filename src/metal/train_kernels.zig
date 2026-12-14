const std = @import("std");
const core = @import("../core/mod.zig");
const Device = @import("device.zig").Device;
const pipeline_mod = @import("pipeline.zig");
const profiler_mod = @import("profiler.zig");
const photon_kernels = @import("photon_kernels.zig");

const MetalError = core.MetalError;
const Library = pipeline_mod.Library;
const Pipeline = pipeline_mod.Pipeline;
const CommandBuffer = pipeline_mod.CommandBuffer;
const ComputeEncoder = pipeline_mod.ComputeEncoder;
const BytesBinding = pipeline_mod.BytesBinding;
const Profiler = profiler_mod.Profiler;
const TimingSample = profiler_mod.TimingSample;
pub const BufferSlice = photon_kernels.BufferSlice;

/// Precompiled Metal library bytes for `kernels/photon_train.metal`, built by `build.zig`.
pub const photon_train_metallib_bytes: []const u8 = @embedFile("photon_train_metallib");

// ---------------------------------------------------------------------------
// Extern parameter structs matching kernels/photon_train.metal ABI exactly
// ---------------------------------------------------------------------------

pub const TrainMatmulParams = extern struct {
    m: u32,
    n: u32,
    k: u32,
    flags: u32,
};

pub const TrainSplitKMatmulParams = extern struct {
    m: u32,
    n: u32,
    k: u32,
    flags: u32,
    split_k: u32,
    k_chunk: u32,
    _pad0: u32 = 0,
    _pad1: u32 = 0,
};

pub const TrainSplitKReduceParams = extern struct {
    rows: u32,
    cols: u32,
    split_k: u32,
    flags: u32,
    _pad0: u32 = 0,
    _pad1: u32 = 0,
    _pad2: u32 = 0,
    _pad3: u32 = 0,
};

pub const BiasGradParams = extern struct {
    m: u32,
    n: u32,
    accumulate: u32,
    _pad: u32 = 0,
};

pub const TrainRmsNormParams = extern struct {
    rows: u32,
    dim: u32,
    eps: f32,
    accumulate: u32,
};

pub const TrainElemParams = extern struct {
    count: u32,
    flag: u32,
};

pub const BatchedRopeParams = extern struct {
    num_seqs: u32,
    seq_len: u32,
    n_heads: u32,
    head_dim: u32,
    pos_offset: u32,
    rope_theta: f32,
    dir: f32,
    _pad: u32 = 0,
};

pub const BatchedAttnParams = extern struct {
    num_seqs: u32,
    seq_len: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    save_probs: u32,
    scale: f32,
    _pad: u32 = 0,
};

pub const CrossEntropyKlParams = extern struct {
    num_seqs: u32,
    seq_len: u32,
    valid_len: u32,
    vocab_size: u32,
    top_k: u32,
    do_backward: u32,
    scale_ce: f32,
    scale_kl: f32,
    inv_tau: f32,
    use_row_weights: u32 = 0,
    row_offset: u32 = 0,
    chunk_rows: u32 = 0,
};

pub const GradNormParams = extern struct {
    count: u32,
    _pad: u32 = 0,
};

pub const AdamWStepParams = extern struct {
    count: u32,
    lr: f32,
    beta1: f32,
    beta2: f32,
    inv_bc1: f32,
    inv_bc2: f32,
    eps: f32,
    weight_decay: f32,
    clip_scale: f32,
    zero_grad: u32,
    _pad0: u32 = 0,
    _pad1: u32 = 0,
};

pub const HiddenLossParams = extern struct {
    num_seqs: u32,
    s_seq_len: u32,
    t_seq_len: u32,
    valid_len: u32,
    start_pos: u32,
    t_stride: u32,
    t_offset: i32,
    dim: u32,
    w_mse: f32,
    w_cos: f32,
    grad_scale: f32,
    eps: f32,
    do_backward: u32,
    accumulate: u32,
    _pad0: u32 = 0,
    _pad1: u32 = 0,
};

pub const TopKExtractParams = extern struct {
    num_seqs: u32,
    seq_len: u32,
    vocab_size: u32,
    top_k: u32,
    skip_last_pos: u32,
    output_probs: u32,
    inv_tau: f32,
    _pad: u32 = 0,
};

pub const BatchedSwaRopeParams = extern struct {
    num_seqs: u32,
    num_chunks: u32,
    prefix_len: u32,
    chunk_size: u32,
    num_tokens: u32,
    n_heads: u32,
    head_dim: u32,
    rope_theta: f32,
    dir: f32,
    _pad0: u32 = 0,
    _pad1: u32 = 0,
    _pad2: u32 = 0,
};

pub const BatchedSwaAttnParams = extern struct {
    num_seqs: u32,
    num_chunks: u32,
    prefix_len: u32,
    chunk_size: u32,
    num_tokens: u32,
    swa_window: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    save_probs: u32,
    scale: f32,
    _pad: u32 = 0,
};

pub const BatchedRecallRopeParams = extern struct {
    num_seqs: u32,
    num_blocks: u32,
    block_len: u32,
    block_stride: u32,
    rope_base: u32,
    n_heads: u32,
    head_dim: u32,
    rope_theta: f32,
    dir: f32,
    pad0: u32 = 0,
    pad1: u32 = 0,
    pad2: u32 = 0,
};

pub const BatchedSwaRecallAttnParams = extern struct {
    num_seqs: u32,
    num_chunks: u32,
    prefix_len: u32,
    chunk_size: u32,
    num_tokens: u32,
    swa_window: u32,
    meta_stride: u32,
    num_metas: u32,
    max_k: u32,
    max_elig_blocks: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    save_probs: u32,
    scale: f32,
    _pad: u32 = 0,
};

pub const TeacherBlockAttnParams = extern struct {
    num_seqs: u32,
    seq_len: u32,
    n_heads: u32,
    meta_stride: u32,
    num_metas: u32,
    accumulate: u32,
    weight: f32,
    _pad: u32 = 0,
};

pub const GdnConvTrainParams = extern struct {
    num_seqs: u32,
    seq_len: u32,
    conv_dim: u32,
    kernel_size: u32,
    accumulate_dx: u32,
    accumulate_dw: u32,
    _pad0: u32 = 0,
    _pad1: u32 = 0,
};

pub const GdnGatePrepParams = extern struct {
    rows: u32,
    num_v_heads: u32,
    accumulate_dx: u32,
    flags: u32,
};

pub const GdnRecurrenceParams = extern struct {
    num_seqs: u32,
    seq_len: u32,
    num_k_heads: u32,
    num_v_heads: u32,
    key_head_dim: u32,
    val_head_dim: u32,
    chunk_size: u32,
    sub_chunk_size: u32,
    save_ckpt: u32,
    eps: f32,
    q_scale: f32,
    _pad: u32 = 0,
};

pub const GdnGatedRmsNormParams = extern struct {
    total_heads: u32,
    head_dim: u32,
    eps: f32,
    accumulate: u32,
};

pub const SplitQGateTrainParams = extern struct {
    rows: u32,
    n_heads: u32,
    head_dim: u32,
    _pad: u32 = 0,
};

pub const BatchedPartialRopeParams = extern struct {
    num_seqs: u32,
    seq_len: u32,
    n_heads: u32,
    head_dim: u32,
    rotary_dim: u32,
    pos_offset: u32,
    rope_theta: f32,
    dir: f32,
};

pub const BatchedSwaPartialRopeParams = extern struct {
    num_seqs: u32,
    num_chunks: u32,
    prefix_len: u32,
    chunk_size: u32,
    num_tokens: u32,
    n_heads: u32,
    head_dim: u32,
    rotary_dim: u32,
    rope_theta: f32,
    dir: f32,
    _pad0: u32 = 0,
    _pad1: u32 = 0,
};

pub const BatchedRecallPartialRopeParams = extern struct {
    num_seqs: u32,
    num_blocks: u32,
    block_len: u32,
    block_stride: u32,
    rope_base: u32,
    n_heads: u32,
    head_dim: u32,
    rotary_dim: u32,
    rope_theta: f32,
    dir: f32,
    _pad0: u32 = 0,
    _pad1: u32 = 0,
};

comptime {
    std.debug.assert(@sizeOf(TrainMatmulParams) == 16);
    std.debug.assert(@sizeOf(TrainSplitKMatmulParams) == 32);
    std.debug.assert(@sizeOf(TrainSplitKReduceParams) == 32);
    std.debug.assert(@sizeOf(BiasGradParams) == 16);
    std.debug.assert(@sizeOf(TrainRmsNormParams) == 16);
    std.debug.assert(@sizeOf(TrainElemParams) == 8);
    std.debug.assert(@sizeOf(BatchedRopeParams) == 32);
    std.debug.assert(@sizeOf(BatchedAttnParams) == 32);
    std.debug.assert(@sizeOf(CrossEntropyKlParams) == 48);
    std.debug.assert(@sizeOf(GradNormParams) == 8);
    std.debug.assert(@sizeOf(AdamWStepParams) == 48);
    std.debug.assert(@sizeOf(HiddenLossParams) == 64);
    std.debug.assert(@sizeOf(TopKExtractParams) == 32);
    std.debug.assert(@sizeOf(BatchedSwaRopeParams) == 48);
    std.debug.assert(@sizeOf(BatchedSwaAttnParams) == 48);
    std.debug.assert(@sizeOf(BatchedRecallRopeParams) == 48);
    std.debug.assert(@sizeOf(BatchedSwaRecallAttnParams) == 64);
    std.debug.assert(@sizeOf(TeacherBlockAttnParams) == 32);
    std.debug.assert(@sizeOf(GdnConvTrainParams) == 32);
    std.debug.assert(@sizeOf(GdnGatePrepParams) == 16);
    std.debug.assert(@sizeOf(GdnRecurrenceParams) == 48);
    std.debug.assert(@sizeOf(GdnGatedRmsNormParams) == 16);
    std.debug.assert(@sizeOf(SplitQGateTrainParams) == 16);
    std.debug.assert(@sizeOf(BatchedPartialRopeParams) == 32);
    std.debug.assert(@sizeOf(BatchedSwaPartialRopeParams) == 48);
    std.debug.assert(@sizeOf(BatchedRecallPartialRopeParams) == 48);
}

fn checkedU32(val: usize) MetalError!u32 {
    return std.math.cast(u32, val) orelse error.InvalidThreadgroupSize;
}

fn divCeilU64(num: u64, den: u64) u64 {
    return (num + den - 1) / den;
}

/// Cached Metal compute pipeline library for FP32 PHOTON training GEMM kernels:
/// - `matmul_f32`: `Y[M, N] = X[M, K] @ W[N, K]^T + optional bias[N]`
/// - `matmul_grad_x_f32`: `dX[M, K] (+)= dY[M, N] @ W[N, K]`
/// - `matmul_grad_w_f32`: `dW[N, K] (+)= dY[M, N]^T @ X[M, K]`
/// - `bias_grad_f32`: `db[N] (+)= sum_m dY[m, N]`
pub const TrainKernelLib = struct {
    library: Library,
    matmul_f32: Pipeline,
    matmul_grad_x_f32: Pipeline,
    matmul_grad_w_f32: Pipeline,
    bias_grad_f32: Pipeline,
    rmsnorm_fwd_train_f32: Pipeline,
    rmsnorm_bwd_dx_f32: Pipeline,
    rmsnorm_bwd_dw_f32: Pipeline,
    silu_mul_bwd_f32: Pipeline,
    batched_rope_f32: Pipeline,
    residual_add_save_f32: Pipeline,
    batched_causal_attn_fwd_f32: Pipeline,
    batched_causal_attn_fwd_d128_f32: Pipeline,
    batched_causal_attn_bwd_dq_f32: Pipeline,
    batched_causal_attn_bwd_dkv_f32: Pipeline,
    cross_entropy_topk_kl_f32: Pipeline,
    cross_entropy_full_kl_f32: Pipeline,
    grad_norm_sq_f32: Pipeline,
    adamw_step_f32: Pipeline,
    zero_f32: Pipeline,
    hidden_mse_cosine_loss_f32: Pipeline,
    topk_extract_f32: Pipeline,
    batched_swa_rope_f32: Pipeline,
    batched_swa_prefix_attn_fwd_f32: Pipeline,
    batched_swa_prefix_attn_bwd_dq_f32: Pipeline,
    batched_swa_prefix_attn_bwd_dkv_f32: Pipeline,
    batched_recall_block_rope_f32: Pipeline,
    batched_swa_recall_attn_fwd_f32: Pipeline,
    batched_swa_recall_attn_bwd_dq_f32: Pipeline,
    batched_swa_recall_attn_bwd_dkv_f32: Pipeline,
    batched_swa_recall_attn_bwd_drecall_kv_f32: Pipeline,
    teacher_block_attn_reduce_f32: Pipeline,
    gdn_conv1d_silu_fwd_f32: Pipeline,
    gdn_conv1d_silu_bwd_dx_f32: Pipeline,
    gdn_conv1d_silu_bwd_dw_f32: Pipeline,
    gdn_gate_prep_fwd_f32: Pipeline,
    gdn_gate_prep_bwd_f32: Pipeline,
    gdn_recurrence_fwd_f32: Pipeline,
    gdn_recurrence_bwd_heads_f32: Pipeline,
    gdn_recurrence_bwd_qk_norm_f32: Pipeline,
    gdn_gated_rmsnorm_fwd_f32: Pipeline,
    gdn_gated_rmsnorm_bwd_dx_f32: Pipeline,
    gdn_gated_rmsnorm_bwd_dw_f32: Pipeline,
    split_q_gate_f32: Pipeline,
    merge_dq_dgate_f32: Pipeline,
    attn_output_gate_fwd_f32: Pipeline,
    attn_output_gate_bwd_f32: Pipeline,
    batched_partial_rope_f32: Pipeline,
    batched_swa_partial_rope_f32: Pipeline,
    batched_recall_block_partial_rope_f32: Pipeline,
    cast_f32_to_bf16: ?Pipeline,
    matmul_bf16_nax_f32: ?Pipeline,
    matmul_grad_x_bf16_nax_f32: ?Pipeline,
    matmul_grad_w_bf16_nax_f32: ?Pipeline,
    matmul_bf16_nax_splitk_f32: ?Pipeline,
    matmul_grad_x_bf16_nax_splitk_f32: ?Pipeline,
    matmul_grad_w_bf16_nax_splitk_f32: ?Pipeline,
    splitk_reduce_f32: ?Pipeline,
    device_supports_bf16_nax: bool,

    pub fn init(device: *Device) MetalError!TrainKernelLib {
        return initFromData(device, photon_train_metallib_bytes);
    }

    pub fn initFromData(device: *Device, metallib_bytes: []const u8) MetalError!TrainKernelLib {
        var library = try device.loadLibraryFromData(metallib_bytes);
        errdefer library.deinit();

        var matmul_f32 = try library.createPipeline("matmul_f32");
        errdefer matmul_f32.deinit();

        var matmul_grad_x_f32 = try library.createPipeline("matmul_grad_x_f32");
        errdefer matmul_grad_x_f32.deinit();

        var matmul_grad_w_f32 = try library.createPipeline("matmul_grad_w_f32");
        errdefer matmul_grad_w_f32.deinit();

        var bias_grad_f32 = try library.createPipeline("bias_grad_f32");
        errdefer bias_grad_f32.deinit();

        var rmsnorm_fwd_train_f32 = try library.createPipeline("rmsnorm_fwd_train_f32");
        errdefer rmsnorm_fwd_train_f32.deinit();

        var rmsnorm_bwd_dx_f32 = try library.createPipeline("rmsnorm_bwd_dx_f32");
        errdefer rmsnorm_bwd_dx_f32.deinit();

        var rmsnorm_bwd_dw_f32 = try library.createPipeline("rmsnorm_bwd_dw_f32");
        errdefer rmsnorm_bwd_dw_f32.deinit();

        var silu_mul_bwd_f32 = try library.createPipeline("silu_mul_bwd_f32");
        errdefer silu_mul_bwd_f32.deinit();

        var batched_rope_f32 = try library.createPipeline("batched_rope_f32");
        errdefer batched_rope_f32.deinit();

        var residual_add_save_f32 = try library.createPipeline("residual_add_save_f32");
        errdefer residual_add_save_f32.deinit();

        var batched_causal_attn_fwd_f32 = try library.createPipeline("batched_causal_attn_fwd_f32");
        errdefer batched_causal_attn_fwd_f32.deinit();

        var batched_causal_attn_fwd_d128_f32 = try library.createPipeline("batched_causal_attn_fwd_d128_f32");
        errdefer batched_causal_attn_fwd_d128_f32.deinit();

        var batched_causal_attn_bwd_dq_f32 = try library.createPipeline("batched_causal_attn_bwd_dq_f32");
        errdefer batched_causal_attn_bwd_dq_f32.deinit();

        var batched_causal_attn_bwd_dkv_f32 = try library.createPipeline("batched_causal_attn_bwd_dkv_f32");
        errdefer batched_causal_attn_bwd_dkv_f32.deinit();

        var cross_entropy_topk_kl_f32 = try library.createPipeline("cross_entropy_topk_kl_f32");
        errdefer cross_entropy_topk_kl_f32.deinit();

        var cross_entropy_full_kl_f32 = try library.createPipeline("cross_entropy_full_kl_f32");
        errdefer cross_entropy_full_kl_f32.deinit();

        var grad_norm_sq_f32 = try library.createPipeline("grad_norm_sq_f32");
        errdefer grad_norm_sq_f32.deinit();

        var adamw_step_f32 = try library.createPipeline("adamw_step_f32");
        errdefer adamw_step_f32.deinit();

        var zero_f32 = try library.createPipeline("zero_f32");
        errdefer zero_f32.deinit();

        var hidden_mse_cosine_loss_f32 = try library.createPipeline("hidden_mse_cosine_loss_f32");
        errdefer hidden_mse_cosine_loss_f32.deinit();

        var topk_extract_f32 = try library.createPipeline("topk_extract_f32");
        errdefer topk_extract_f32.deinit();

        var batched_swa_rope_f32 = try library.createPipeline("batched_swa_rope_f32");
        errdefer batched_swa_rope_f32.deinit();

        var batched_swa_prefix_attn_fwd_f32 = try library.createPipeline("batched_swa_prefix_attn_fwd_f32");
        errdefer batched_swa_prefix_attn_fwd_f32.deinit();

        var batched_swa_prefix_attn_bwd_dq_f32 = try library.createPipeline("batched_swa_prefix_attn_bwd_dq_f32");
        errdefer batched_swa_prefix_attn_bwd_dq_f32.deinit();

        var batched_swa_prefix_attn_bwd_dkv_f32 = try library.createPipeline("batched_swa_prefix_attn_bwd_dkv_f32");
        errdefer batched_swa_prefix_attn_bwd_dkv_f32.deinit();

        var batched_recall_block_rope_f32 = try library.createPipeline("batched_recall_block_rope_f32");
        errdefer batched_recall_block_rope_f32.deinit();

        var batched_swa_recall_attn_fwd_f32 = try library.createPipeline("batched_swa_recall_attn_fwd_f32");
        errdefer batched_swa_recall_attn_fwd_f32.deinit();

        var batched_swa_recall_attn_bwd_dq_f32 = try library.createPipeline("batched_swa_recall_attn_bwd_dq_f32");
        errdefer batched_swa_recall_attn_bwd_dq_f32.deinit();

        var batched_swa_recall_attn_bwd_dkv_f32 = try library.createPipeline("batched_swa_recall_attn_bwd_dkv_f32");
        errdefer batched_swa_recall_attn_bwd_dkv_f32.deinit();

        var batched_swa_recall_attn_bwd_drecall_kv_f32 = try library.createPipeline("batched_swa_recall_attn_bwd_drecall_kv_f32");
        errdefer batched_swa_recall_attn_bwd_drecall_kv_f32.deinit();

        var teacher_block_attn_reduce_f32 = try library.createPipeline("teacher_block_attn_reduce_f32");
        errdefer teacher_block_attn_reduce_f32.deinit();

        var gdn_conv1d_silu_fwd_f32 = try library.createPipeline("gdn_conv1d_silu_fwd_f32");
        errdefer gdn_conv1d_silu_fwd_f32.deinit();

        var gdn_conv1d_silu_bwd_dx_f32 = try library.createPipeline("gdn_conv1d_silu_bwd_dx_f32");
        errdefer gdn_conv1d_silu_bwd_dx_f32.deinit();

        var gdn_conv1d_silu_bwd_dw_f32 = try library.createPipeline("gdn_conv1d_silu_bwd_dw_f32");
        errdefer gdn_conv1d_silu_bwd_dw_f32.deinit();

        var gdn_gate_prep_fwd_f32 = try library.createPipeline("gdn_gate_prep_fwd_f32");
        errdefer gdn_gate_prep_fwd_f32.deinit();

        var gdn_gate_prep_bwd_f32 = try library.createPipeline("gdn_gate_prep_bwd_f32");
        errdefer gdn_gate_prep_bwd_f32.deinit();

        var gdn_recurrence_fwd_f32 = try library.createPipeline("gdn_recurrence_fwd_f32");
        errdefer gdn_recurrence_fwd_f32.deinit();

        var gdn_recurrence_bwd_heads_f32 = try library.createPipeline("gdn_recurrence_bwd_heads_f32");
        errdefer gdn_recurrence_bwd_heads_f32.deinit();

        var gdn_recurrence_bwd_qk_norm_f32 = try library.createPipeline("gdn_recurrence_bwd_qk_norm_f32");
        errdefer gdn_recurrence_bwd_qk_norm_f32.deinit();

        var gdn_gated_rmsnorm_fwd_f32 = try library.createPipeline("gdn_gated_rmsnorm_fwd_f32");
        errdefer gdn_gated_rmsnorm_fwd_f32.deinit();

        var gdn_gated_rmsnorm_bwd_dx_f32 = try library.createPipeline("gdn_gated_rmsnorm_bwd_dx_f32");
        errdefer gdn_gated_rmsnorm_bwd_dx_f32.deinit();

        var gdn_gated_rmsnorm_bwd_dw_f32 = try library.createPipeline("gdn_gated_rmsnorm_bwd_dw_f32");
        errdefer gdn_gated_rmsnorm_bwd_dw_f32.deinit();

        var split_q_gate_f32 = try library.createPipeline("split_q_gate_f32");
        errdefer split_q_gate_f32.deinit();

        var merge_dq_dgate_f32 = try library.createPipeline("merge_dq_dgate_f32");
        errdefer merge_dq_dgate_f32.deinit();

        var attn_output_gate_fwd_f32 = try library.createPipeline("attn_output_gate_fwd_f32");
        errdefer attn_output_gate_fwd_f32.deinit();

        var attn_output_gate_bwd_f32 = try library.createPipeline("attn_output_gate_bwd_f32");
        errdefer attn_output_gate_bwd_f32.deinit();

        var batched_partial_rope_f32 = try library.createPipeline("batched_partial_rope_f32");
        errdefer batched_partial_rope_f32.deinit();

        var batched_swa_partial_rope_f32 = try library.createPipeline("batched_swa_partial_rope_f32");
        errdefer batched_swa_partial_rope_f32.deinit();

        var batched_recall_block_partial_rope_f32 = try library.createPipeline("batched_recall_block_partial_rope_f32");
        errdefer batched_recall_block_partial_rope_f32.deinit();

        const hw_bf16_nax = device.info.supports_apple10 and device.info.supports_metal4 and device.info.supports_bfloat16;
        var cast_f32_to_bf16: ?Pipeline = null;
        errdefer if (cast_f32_to_bf16) |*p| p.deinit();
        var matmul_bf16_nax_f32: ?Pipeline = null;
        errdefer if (matmul_bf16_nax_f32) |*p| p.deinit();
        var matmul_grad_x_bf16_nax_f32: ?Pipeline = null;
        errdefer if (matmul_grad_x_bf16_nax_f32) |*p| p.deinit();
        var matmul_grad_w_bf16_nax_f32: ?Pipeline = null;
        errdefer if (matmul_grad_w_bf16_nax_f32) |*p| p.deinit();
        var matmul_bf16_nax_splitk_f32: ?Pipeline = null;
        errdefer if (matmul_bf16_nax_splitk_f32) |*p| p.deinit();
        var matmul_grad_x_bf16_nax_splitk_f32: ?Pipeline = null;
        errdefer if (matmul_grad_x_bf16_nax_splitk_f32) |*p| p.deinit();
        var matmul_grad_w_bf16_nax_splitk_f32: ?Pipeline = null;
        errdefer if (matmul_grad_w_bf16_nax_splitk_f32) |*p| p.deinit();
        var splitk_reduce_f32: ?Pipeline = null;
        errdefer if (splitk_reduce_f32) |*p| p.deinit();

        if (hw_bf16_nax) {
            cast_f32_to_bf16 = library.createPipeline("cast_f32_to_bf16") catch |err| switch (err) {
                error.FunctionNotFound => null,
                else => return err,
            };
            matmul_bf16_nax_f32 = library.createPipeline("matmul_bf16_nax_f32") catch |err| switch (err) {
                error.FunctionNotFound => null,
                else => return err,
            };
            matmul_grad_x_bf16_nax_f32 = library.createPipeline("matmul_grad_x_bf16_nax_f32") catch |err| switch (err) {
                error.FunctionNotFound => null,
                else => return err,
            };
            matmul_grad_w_bf16_nax_f32 = library.createPipeline("matmul_grad_w_bf16_nax_f32") catch |err| switch (err) {
                error.FunctionNotFound => null,
                else => return err,
            };
            matmul_bf16_nax_splitk_f32 = library.createPipeline("matmul_bf16_nax_splitk_f32") catch |err| switch (err) {
                error.FunctionNotFound => null,
                else => return err,
            };
            matmul_grad_x_bf16_nax_splitk_f32 = library.createPipeline("matmul_grad_x_bf16_nax_splitk_f32") catch |err| switch (err) {
                error.FunctionNotFound => null,
                else => return err,
            };
            matmul_grad_w_bf16_nax_splitk_f32 = library.createPipeline("matmul_grad_w_bf16_nax_splitk_f32") catch |err| switch (err) {
                error.FunctionNotFound => null,
                else => return err,
            };
            splitk_reduce_f32 = library.createPipeline("splitk_reduce_f32") catch |err| switch (err) {
                error.FunctionNotFound => null,
                else => return err,
            };
        }

        return .{
            .library = library,
            .matmul_f32 = matmul_f32,
            .matmul_grad_x_f32 = matmul_grad_x_f32,
            .matmul_grad_w_f32 = matmul_grad_w_f32,
            .bias_grad_f32 = bias_grad_f32,
            .rmsnorm_fwd_train_f32 = rmsnorm_fwd_train_f32,
            .rmsnorm_bwd_dx_f32 = rmsnorm_bwd_dx_f32,
            .rmsnorm_bwd_dw_f32 = rmsnorm_bwd_dw_f32,
            .silu_mul_bwd_f32 = silu_mul_bwd_f32,
            .batched_rope_f32 = batched_rope_f32,
            .residual_add_save_f32 = residual_add_save_f32,
            .batched_causal_attn_fwd_f32 = batched_causal_attn_fwd_f32,
            .batched_causal_attn_fwd_d128_f32 = batched_causal_attn_fwd_d128_f32,
            .batched_causal_attn_bwd_dq_f32 = batched_causal_attn_bwd_dq_f32,
            .batched_causal_attn_bwd_dkv_f32 = batched_causal_attn_bwd_dkv_f32,
            .cross_entropy_topk_kl_f32 = cross_entropy_topk_kl_f32,
            .cross_entropy_full_kl_f32 = cross_entropy_full_kl_f32,
            .grad_norm_sq_f32 = grad_norm_sq_f32,
            .adamw_step_f32 = adamw_step_f32,
            .zero_f32 = zero_f32,
            .hidden_mse_cosine_loss_f32 = hidden_mse_cosine_loss_f32,
            .topk_extract_f32 = topk_extract_f32,
            .batched_swa_rope_f32 = batched_swa_rope_f32,
            .batched_swa_prefix_attn_fwd_f32 = batched_swa_prefix_attn_fwd_f32,
            .batched_swa_prefix_attn_bwd_dq_f32 = batched_swa_prefix_attn_bwd_dq_f32,
            .batched_swa_prefix_attn_bwd_dkv_f32 = batched_swa_prefix_attn_bwd_dkv_f32,
            .batched_recall_block_rope_f32 = batched_recall_block_rope_f32,
            .batched_swa_recall_attn_fwd_f32 = batched_swa_recall_attn_fwd_f32,
            .batched_swa_recall_attn_bwd_dq_f32 = batched_swa_recall_attn_bwd_dq_f32,
            .batched_swa_recall_attn_bwd_dkv_f32 = batched_swa_recall_attn_bwd_dkv_f32,
            .batched_swa_recall_attn_bwd_drecall_kv_f32 = batched_swa_recall_attn_bwd_drecall_kv_f32,
            .teacher_block_attn_reduce_f32 = teacher_block_attn_reduce_f32,
            .gdn_conv1d_silu_fwd_f32 = gdn_conv1d_silu_fwd_f32,
            .gdn_conv1d_silu_bwd_dx_f32 = gdn_conv1d_silu_bwd_dx_f32,
            .gdn_conv1d_silu_bwd_dw_f32 = gdn_conv1d_silu_bwd_dw_f32,
            .gdn_gate_prep_fwd_f32 = gdn_gate_prep_fwd_f32,
            .gdn_gate_prep_bwd_f32 = gdn_gate_prep_bwd_f32,
            .gdn_recurrence_fwd_f32 = gdn_recurrence_fwd_f32,
            .gdn_recurrence_bwd_heads_f32 = gdn_recurrence_bwd_heads_f32,
            .gdn_recurrence_bwd_qk_norm_f32 = gdn_recurrence_bwd_qk_norm_f32,
            .gdn_gated_rmsnorm_fwd_f32 = gdn_gated_rmsnorm_fwd_f32,
            .gdn_gated_rmsnorm_bwd_dx_f32 = gdn_gated_rmsnorm_bwd_dx_f32,
            .gdn_gated_rmsnorm_bwd_dw_f32 = gdn_gated_rmsnorm_bwd_dw_f32,
            .split_q_gate_f32 = split_q_gate_f32,
            .merge_dq_dgate_f32 = merge_dq_dgate_f32,
            .attn_output_gate_fwd_f32 = attn_output_gate_fwd_f32,
            .attn_output_gate_bwd_f32 = attn_output_gate_bwd_f32,
            .batched_partial_rope_f32 = batched_partial_rope_f32,
            .batched_swa_partial_rope_f32 = batched_swa_partial_rope_f32,
            .batched_recall_block_partial_rope_f32 = batched_recall_block_partial_rope_f32,
            .cast_f32_to_bf16 = cast_f32_to_bf16,
            .matmul_bf16_nax_f32 = matmul_bf16_nax_f32,
            .matmul_grad_x_bf16_nax_f32 = matmul_grad_x_bf16_nax_f32,
            .matmul_grad_w_bf16_nax_f32 = matmul_grad_w_bf16_nax_f32,
            .matmul_bf16_nax_splitk_f32 = matmul_bf16_nax_splitk_f32,
            .matmul_grad_x_bf16_nax_splitk_f32 = matmul_grad_x_bf16_nax_splitk_f32,
            .matmul_grad_w_bf16_nax_splitk_f32 = matmul_grad_w_bf16_nax_splitk_f32,
            .splitk_reduce_f32 = splitk_reduce_f32,
            .device_supports_bf16_nax = hw_bf16_nax,
        };
    }

    pub fn deinit(self: *TrainKernelLib) void {
        if (self.splitk_reduce_f32) |*p| p.deinit();
        if (self.matmul_grad_w_bf16_nax_splitk_f32) |*p| p.deinit();
        if (self.matmul_grad_x_bf16_nax_splitk_f32) |*p| p.deinit();
        if (self.matmul_bf16_nax_splitk_f32) |*p| p.deinit();
        if (self.matmul_grad_w_bf16_nax_f32) |*p| p.deinit();
        if (self.matmul_grad_x_bf16_nax_f32) |*p| p.deinit();
        if (self.matmul_bf16_nax_f32) |*p| p.deinit();
        if (self.cast_f32_to_bf16) |*p| p.deinit();
        self.batched_recall_block_partial_rope_f32.deinit();
        self.batched_swa_partial_rope_f32.deinit();
        self.batched_partial_rope_f32.deinit();
        self.attn_output_gate_bwd_f32.deinit();
        self.attn_output_gate_fwd_f32.deinit();
        self.merge_dq_dgate_f32.deinit();
        self.split_q_gate_f32.deinit();
        self.gdn_gated_rmsnorm_bwd_dw_f32.deinit();
        self.gdn_gated_rmsnorm_bwd_dx_f32.deinit();
        self.gdn_gated_rmsnorm_fwd_f32.deinit();
        self.gdn_recurrence_bwd_qk_norm_f32.deinit();
        self.gdn_recurrence_bwd_heads_f32.deinit();
        self.gdn_recurrence_fwd_f32.deinit();
        self.gdn_gate_prep_bwd_f32.deinit();
        self.gdn_gate_prep_fwd_f32.deinit();
        self.gdn_conv1d_silu_bwd_dw_f32.deinit();
        self.gdn_conv1d_silu_bwd_dx_f32.deinit();
        self.gdn_conv1d_silu_fwd_f32.deinit();
        self.teacher_block_attn_reduce_f32.deinit();
        self.batched_swa_recall_attn_bwd_drecall_kv_f32.deinit();
        self.batched_swa_recall_attn_bwd_dkv_f32.deinit();
        self.batched_swa_recall_attn_bwd_dq_f32.deinit();
        self.batched_swa_recall_attn_fwd_f32.deinit();
        self.batched_recall_block_rope_f32.deinit();
        self.batched_swa_prefix_attn_bwd_dkv_f32.deinit();
        self.batched_swa_prefix_attn_bwd_dq_f32.deinit();
        self.batched_swa_prefix_attn_fwd_f32.deinit();
        self.batched_swa_rope_f32.deinit();
        self.topk_extract_f32.deinit();
        self.hidden_mse_cosine_loss_f32.deinit();
        self.zero_f32.deinit();
        self.adamw_step_f32.deinit();
        self.grad_norm_sq_f32.deinit();
        self.cross_entropy_full_kl_f32.deinit();
        self.cross_entropy_topk_kl_f32.deinit();
        self.batched_causal_attn_bwd_dkv_f32.deinit();
        self.batched_causal_attn_bwd_dq_f32.deinit();
        self.batched_causal_attn_fwd_d128_f32.deinit();
        self.batched_causal_attn_fwd_f32.deinit();
        self.residual_add_save_f32.deinit();
        self.batched_rope_f32.deinit();
        self.silu_mul_bwd_f32.deinit();
        self.rmsnorm_bwd_dw_f32.deinit();
        self.rmsnorm_bwd_dx_f32.deinit();
        self.rmsnorm_fwd_train_f32.deinit();
        self.bias_grad_f32.deinit();
        self.matmul_grad_w_f32.deinit();
        self.matmul_grad_x_f32.deinit();
        self.matmul_f32.deinit();
        self.library.deinit();
    }

    /// Commits a batched `CommandBuffer`, waits for completion, and records timing in `profiler`.
    pub fn submitAndProfile(
        cmd: *CommandBuffer,
        profiler: ?*Profiler,
        label: []const u8,
    ) MetalError!TimingSample {
        return cmd.commitAndWait(profiler, label);
    }

    /// Encodes forward tiled SIMD-group GEMM: `Y[m, n] = X[m, k] @ W[n, k]^T + optional bias[n]`.
    pub fn encodeMatmul(
        self: *const TrainKernelLib,
        enc: *ComputeEncoder,
        x: BufferSlice,
        w: BufferSlice,
        bias: ?BufferSlice,
        out: BufferSlice,
        m: usize,
        n: usize,
        k: usize,
    ) MetalError!void {
        if (m == 0 or n == 0) return;
        if (k == 0) return error.InvalidThreadgroupSize;
        if (self.matmul_f32.thread_execution_width != 32) return error.InvalidThreadgroupSize;

        const params = TrainMatmulParams{
            .m = try checkedU32(m),
            .n = try checkedU32(n),
            .k = try checkedU32(k),
            .flags = if (bias != null) 1 else 0,
        };

        const tg_grid_x: u64 = divCeilU64(@intCast(n), 32);
        const tg_grid_y: u64 = divCeilU64(@intCast(m), 32);
        const bias_slice = bias orelse x;

        try enc.dispatchThreadgroups(
            &self.matmul_f32,
            .{ tg_grid_x, tg_grid_y, 1 },
            .{ 128, 1, 1 },
            &.{ x.binding(0), w.binding(1), bias_slice.binding(2), out.binding(3) },
            &.{BytesBinding.fromValue(TrainMatmulParams, &params, 4)},
        );
    }

    /// Encodes backward input gradient GEMM: `dX[m, k] (+)= dY[m, n] @ W[n, k]`.
    pub fn encodeMatmulGradX(
        self: *const TrainKernelLib,
        enc: *ComputeEncoder,
        dy: BufferSlice,
        w: BufferSlice,
        dx: BufferSlice,
        m: usize,
        n: usize,
        k: usize,
        accumulate: bool,
    ) MetalError!void {
        if (m == 0 or k == 0) return;
        if (n == 0) return error.InvalidThreadgroupSize;
        if (self.matmul_grad_x_f32.thread_execution_width != 32) return error.InvalidThreadgroupSize;

        const params = TrainMatmulParams{
            .m = try checkedU32(m),
            .n = try checkedU32(n),
            .k = try checkedU32(k),
            .flags = if (accumulate) 1 else 0,
        };

        const tg_grid_x: u64 = divCeilU64(@intCast(k), 32);
        const tg_grid_y: u64 = divCeilU64(@intCast(m), 32);

        try enc.dispatchThreadgroups(
            &self.matmul_grad_x_f32,
            .{ tg_grid_x, tg_grid_y, 1 },
            .{ 128, 1, 1 },
            &.{ dy.binding(0), w.binding(1), dx.binding(2) },
            &.{BytesBinding.fromValue(TrainMatmulParams, &params, 3)},
        );
    }

    /// Encodes backward weight gradient GEMM: `dW[n, k] (+)= dY[m, n]^T @ X[m, k]`.
    pub fn encodeMatmulGradW(
        self: *const TrainKernelLib,
        enc: *ComputeEncoder,
        dy: BufferSlice,
        x: BufferSlice,
        dw: BufferSlice,
        m: usize,
        n: usize,
        k: usize,
        accumulate: bool,
    ) MetalError!void {
        if (n == 0 or k == 0) return;
        if (m == 0) return error.InvalidThreadgroupSize;
        if (self.matmul_grad_w_f32.thread_execution_width != 32) return error.InvalidThreadgroupSize;

        const params = TrainMatmulParams{
            .m = try checkedU32(m),
            .n = try checkedU32(n),
            .k = try checkedU32(k),
            .flags = if (accumulate) 1 else 0,
        };

        const tg_grid_x: u64 = divCeilU64(@intCast(k), 32);
        const tg_grid_y: u64 = divCeilU64(@intCast(n), 32);

        try enc.dispatchThreadgroups(
            &self.matmul_grad_w_f32,
            .{ tg_grid_x, tg_grid_y, 1 },
            .{ 128, 1, 1 },
            &.{ dy.binding(0), x.binding(1), dw.binding(2) },
            &.{BytesBinding.fromValue(TrainMatmulParams, &params, 3)},
        );
    }

    /// Encodes backward bias gradient reduction: `db[n] (+)= sum_{m=0..M-1} dY[m, n]`.
    pub fn encodeBiasGrad(
        self: *const TrainKernelLib,
        enc: *ComputeEncoder,
        dy: BufferSlice,
        db: BufferSlice,
        m: usize,
        n: usize,
        accumulate: bool,
    ) MetalError!void {
        if (m == 0 or n == 0) return;
        if (self.bias_grad_f32.thread_execution_width != 32) return error.InvalidThreadgroupSize;

        const params = BiasGradParams{
            .m = try checkedU32(m),
            .n = try checkedU32(n),
            .accumulate = if (accumulate) 1 else 0,
        };

        const tg_grid_x: u64 = divCeilU64(@intCast(n), 32);

        try enc.dispatchThreadgroups(
            &self.bias_grad_f32,
            .{ tg_grid_x, 1, 1 },
            .{ 128, 1, 1 },
            &.{ dy.binding(0), db.binding(1) },
            &.{BytesBinding.fromValue(BiasGradParams, &params, 2)},
        );
    }

    /// Encodes training RMSNorm forward saving per-row `inv_rms[rows]`.
    pub fn encodeRmsNormFwdTrain(
        self: *const TrainKernelLib,
        enc: *ComputeEncoder,
        x: BufferSlice,
        weight: BufferSlice,
        out: BufferSlice,
        inv_rms_out: BufferSlice,
        rows: usize,
        dim: usize,
        eps: f32,
    ) MetalError!void {
        if (rows == 0) return;
        if (dim == 0) return error.InvalidThreadgroupSize;

        const params = TrainRmsNormParams{
            .rows = try checkedU32(rows),
            .dim = try checkedU32(dim),
            .eps = eps,
            .accumulate = 0,
        };

        const simd_w: u64 = @max(@as(u64, 1), self.rmsnorm_fwd_train_f32.thread_execution_width);
        const max_tg: u64 = @min(@as(u64, 256), self.rmsnorm_fwd_train_f32.max_total_threads_per_threadgroup);
        const aligned_dim = divCeilU64(@intCast(dim), simd_w) * simd_w;
        const tg_x: u64 = @min(max_tg, @max(simd_w, aligned_dim));

        try enc.dispatchThreadgroups(
            &self.rmsnorm_fwd_train_f32,
            .{ @intCast(rows), 1, 1 },
            .{ tg_x, 1, 1 },
            &.{ x.binding(0), weight.binding(1), out.binding(2), inv_rms_out.binding(3) },
            &.{BytesBinding.fromValue(TrainRmsNormParams, &params, 4)},
        );
    }

    /// Encodes training RMSNorm backward input gradient `dx` and optional weight gradient `dw`.
    pub fn encodeRmsNormBwdOptionalWeight(
        self: *const TrainKernelLib,
        enc: *ComputeEncoder,
        x: BufferSlice,
        weight: BufferSlice,
        inv_rms_buf: BufferSlice,
        dy: BufferSlice,
        dx: BufferSlice,
        dw: ?BufferSlice,
        rows: usize,
        dim: usize,
        accumulate_dx: bool,
        accumulate_dw: bool,
    ) MetalError!void {
        if (rows == 0) return;
        if (dim == 0) return error.InvalidThreadgroupSize;

        const dx_params = TrainRmsNormParams{
            .rows = try checkedU32(rows),
            .dim = try checkedU32(dim),
            .eps = 0.0,
            .accumulate = if (accumulate_dx) 1 else 0,
        };

        const simd_w: u64 = @max(@as(u64, 1), self.rmsnorm_bwd_dx_f32.thread_execution_width);
        const max_tg: u64 = @min(@as(u64, 256), self.rmsnorm_bwd_dx_f32.max_total_threads_per_threadgroup);
        const aligned_dim = divCeilU64(@intCast(dim), simd_w) * simd_w;
        const tg_x: u64 = @min(max_tg, @max(simd_w, aligned_dim));

        try enc.dispatchThreadgroups(
            &self.rmsnorm_bwd_dx_f32,
            .{ @intCast(rows), 1, 1 },
            .{ tg_x, 1, 1 },
            &.{ x.binding(0), weight.binding(1), inv_rms_buf.binding(2), dy.binding(3), dx.binding(4) },
            &.{BytesBinding.fromValue(TrainRmsNormParams, &dx_params, 5)},
        );

        if (dw) |dw_slice| {
            const dw_params = TrainRmsNormParams{
                .rows = try checkedU32(rows),
                .dim = try checkedU32(dim),
                .eps = 0.0,
                .accumulate = if (accumulate_dw) 1 else 0,
            };
            const dw_grid_x: u64 = divCeilU64(@intCast(dim), 32);
            try enc.dispatchThreadgroups(
                &self.rmsnorm_bwd_dw_f32,
                .{ dw_grid_x, 1, 1 },
                .{ 128, 1, 1 },
                &.{ x.binding(0), inv_rms_buf.binding(1), dy.binding(2), dw_slice.binding(3) },
                &.{BytesBinding.fromValue(TrainRmsNormParams, &dw_params, 4)},
            );
        }
    }

    /// Encodes training RMSNorm backward input gradient `dx` and weight gradient `dw`.
    pub fn encodeRmsNormBwd(
        self: *const TrainKernelLib,
        enc: *ComputeEncoder,
        x: BufferSlice,
        weight: BufferSlice,
        inv_rms_buf: BufferSlice,
        dy: BufferSlice,
        dx: BufferSlice,
        dw: BufferSlice,
        rows: usize,
        dim: usize,
        accumulate_dx: bool,
        accumulate_dw: bool,
    ) MetalError!void {
        return self.encodeRmsNormBwdOptionalWeight(
            enc,
            x,
            weight,
            inv_rms_buf,
            dy,
            dx,
            dw,
            rows,
            dim,
            accumulate_dx,
            accumulate_dw,
        );
    }

    /// Encodes SwiGLU backward: `d_up = d_fh * silu(gate)`, `d_gate = d_fh * up * dsilu(gate)`.
    pub fn encodeSiluMulBwd(
        self: *const TrainKernelLib,
        enc: *ComputeEncoder,
        gate: BufferSlice,
        up: BufferSlice,
        d_fh: BufferSlice,
        d_gate: BufferSlice,
        d_up: BufferSlice,
        count: usize,
    ) MetalError!void {
        if (count == 0) return;
        const params = TrainElemParams{
            .count = try checkedU32(count),
            .flag = 0,
        };
        const tg_x: u64 = @min(@as(u64, @intCast(count)), @min(@as(u64, 256), self.silu_mul_bwd_f32.max_total_threads_per_threadgroup));
        try enc.dispatchThreads(
            &self.silu_mul_bwd_f32,
            .{ @intCast(count), 1, 1 },
            .{ tg_x, 1, 1 },
            &.{ gate.binding(0), up.binding(1), d_fh.binding(2), d_gate.binding(3), d_up.binding(4) },
            &.{BytesBinding.fromValue(TrainElemParams, &params, 5)},
        );
    }

    /// Encodes batched in-place RoPE (`forward = true` -> `+theta`, `forward = false` -> `-theta`).
    pub fn encodeBatchedRope(
        self: *const TrainKernelLib,
        enc: *ComputeEncoder,
        data: BufferSlice,
        num_seqs: usize,
        seq_len: usize,
        n_heads: usize,
        head_dim: usize,
        pos_offset: usize,
        rope_theta: f32,
        forward: bool,
    ) MetalError!void {
        if (num_seqs == 0 or seq_len == 0) return;
        if (n_heads == 0 or head_dim == 0 or (head_dim % 2) != 0) return error.InvalidThreadgroupSize;

        const total_rows = std.math.mul(usize, num_seqs, seq_len) catch return error.InvalidThreadgroupSize;
        const params = BatchedRopeParams{
            .num_seqs = try checkedU32(num_seqs),
            .seq_len = try checkedU32(seq_len),
            .n_heads = try checkedU32(n_heads),
            .head_dim = try checkedU32(head_dim),
            .pos_offset = try checkedU32(pos_offset),
            .rope_theta = rope_theta,
            .dir = if (forward) 1.0 else -1.0,
        };

        const half_dim: u64 = @intCast(head_dim / 2);
        const tg_x: u64 = @min(half_dim, @as(u64, 64));
        const tg_y: u64 = @min(@as(u64, @intCast(n_heads)), @as(u64, 4));
        try enc.dispatchThreads(
            &self.batched_rope_f32,
            .{ half_dim, @intCast(n_heads), @intCast(total_rows) },
            .{ tg_x, tg_y, 1 },
            &.{data.binding(0)},
            &.{BytesBinding.fromValue(BatchedRopeParams, &params, 1)},
        );
    }

    /// Encodes in-place `h[i] += sub[i]` with optional copy `saved[i] = h[i]`.
    pub fn encodeResidualAddSave(
        self: *const TrainKernelLib,
        enc: *ComputeEncoder,
        h: BufferSlice,
        sub: BufferSlice,
        saved: ?BufferSlice,
        count: usize,
    ) MetalError!void {
        if (count == 0) return;
        const params = TrainElemParams{
            .count = try checkedU32(count),
            .flag = if (saved != null) 1 else 0,
        };
        const saved_slice = saved orelse h;
        const tg_x: u64 = @min(@as(u64, @intCast(count)), @min(@as(u64, 256), self.residual_add_save_f32.max_total_threads_per_threadgroup));
        try enc.dispatchThreads(
            &self.residual_add_save_f32,
            .{ @intCast(count), 1, 1 },
            .{ tg_x, 1, 1 },
            &.{ h.binding(0), sub.binding(1), saved_slice.binding(2) },
            &.{BytesBinding.fromValue(TrainElemParams, &params, 3)},
        );
    }

    /// Encodes GPU batched causal GQA attention forward:
    /// - `head_dim <= 64`: `B_r=32, B_c=32` `simdgroup_float8x8` Causal FlashAttention-2 (4 SIMD-groups).
    /// - `head_dim > 64`: exact 1-SIMD-group fallback per `(q_pos, head, seq)`.
    pub fn encodeBatchedCausalAttnFwd(
        self: *const TrainKernelLib,
        enc: *ComputeEncoder,
        q_rot: BufferSlice,
        k_rot: BufferSlice,
        v_buf: BufferSlice,
        ctx_buf: BufferSlice,
        attn_probs: ?BufferSlice,
        num_seqs: usize,
        seq_len: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
    ) MetalError!void {
        if (num_seqs == 0 or seq_len == 0) return;
        if (n_heads == 0 or n_kv_heads == 0 or head_dim == 0 or (n_heads % n_kv_heads) != 0) {
            return error.InvalidThreadgroupSize;
        }
        if (self.batched_causal_attn_fwd_f32.thread_execution_width != 32) return error.InvalidThreadgroupSize;

        const params = BatchedAttnParams{
            .num_seqs = try checkedU32(num_seqs),
            .seq_len = try checkedU32(seq_len),
            .n_heads = try checkedU32(n_heads),
            .n_kv_heads = try checkedU32(n_kv_heads),
            .head_dim = try checkedU32(head_dim),
            .save_probs = if (attn_probs != null) 1 else 0,
            .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim))),
        };
        const probs_slice = attn_probs orelse ctx_buf;

        if (head_dim <= 64) {
            const grid_x = divCeilU64(@intCast(seq_len), 32);
            try enc.dispatchThreadgroups(
                &self.batched_causal_attn_fwd_f32,
                .{ grid_x, @intCast(n_heads), @intCast(num_seqs) },
                .{ 128, 1, 1 },
                &.{ q_rot.binding(0), k_rot.binding(1), v_buf.binding(2), ctx_buf.binding(3), probs_slice.binding(4) },
                &.{BytesBinding.fromValue(BatchedAttnParams, &params, 5)},
            );
        } else if (head_dim <= 128) {
            const grid_x = divCeilU64(@intCast(seq_len), 32);
            try enc.dispatchThreadgroups(
                &self.batched_causal_attn_fwd_d128_f32,
                .{ grid_x, @intCast(n_heads), @intCast(num_seqs) },
                .{ 128, 1, 1 },
                &.{ q_rot.binding(0), k_rot.binding(1), v_buf.binding(2), ctx_buf.binding(3), probs_slice.binding(4) },
                &.{BytesBinding.fromValue(BatchedAttnParams, &params, 5)},
            );
        } else {
            try enc.dispatchThreadgroups(
                &self.batched_causal_attn_fwd_f32,
                .{ @intCast(seq_len), @intCast(n_heads), @intCast(num_seqs) },
                .{ 32, 1, 1 },
                &.{ q_rot.binding(0), k_rot.binding(1), v_buf.binding(2), ctx_buf.binding(3), probs_slice.binding(4) },
                &.{BytesBinding.fromValue(BatchedAttnParams, &params, 5)},
            );
        }
    }

    /// Encodes GPU batched causal GQA attention backward (two race-free dispatches: `dQ + dot_pd`, barrier, `dK + dV`).
    pub fn encodeBatchedCausalAttnBwd(
        self: *const TrainKernelLib,
        enc: *ComputeEncoder,
        q_rot: BufferSlice,
        k_rot: BufferSlice,
        v_buf: BufferSlice,
        attn_probs: BufferSlice,
        ctx_buf: BufferSlice,
        d_ctx: BufferSlice,
        dot_pd_scratch: BufferSlice,
        dq: BufferSlice,
        dk: BufferSlice,
        dv: BufferSlice,
        num_seqs: usize,
        seq_len: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
    ) MetalError!void {
        if (num_seqs == 0 or seq_len == 0) return;
        if (n_heads == 0 or n_kv_heads == 0 or head_dim == 0 or (n_heads % n_kv_heads) != 0) {
            return error.InvalidThreadgroupSize;
        }
        if (self.batched_causal_attn_bwd_dq_f32.thread_execution_width != 32) return error.InvalidThreadgroupSize;

        const params = BatchedAttnParams{
            .num_seqs = try checkedU32(num_seqs),
            .seq_len = try checkedU32(seq_len),
            .n_heads = try checkedU32(n_heads),
            .n_kv_heads = try checkedU32(n_kv_heads),
            .head_dim = try checkedU32(head_dim),
            .save_probs = 1,
            .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim))),
        };

        try enc.dispatchThreadgroups(
            &self.batched_causal_attn_bwd_dq_f32,
            .{ @intCast(seq_len), @intCast(n_heads), @intCast(num_seqs) },
            .{ 32, 1, 1 },
            &.{
                k_rot.binding(0),
                v_buf.binding(1),
                attn_probs.binding(2),
                ctx_buf.binding(3),
                d_ctx.binding(4),
                dq.binding(5),
                dot_pd_scratch.binding(6),
            },
            &.{BytesBinding.fromValue(BatchedAttnParams, &params, 7)},
        );
        enc.memoryBarrier();
        try enc.dispatchThreadgroups(
            &self.batched_causal_attn_bwd_dkv_f32,
            .{ @intCast(seq_len), @intCast(n_kv_heads), @intCast(num_seqs) },
            .{ 32, 1, 1 },
            &.{
                q_rot.binding(0),
                v_buf.binding(1),
                attn_probs.binding(2),
                d_ctx.binding(3),
                dot_pd_scratch.binding(4),
                dk.binding(5),
                dv.binding(6),
            },
            &.{BytesBinding.fromValue(BatchedAttnParams, &params, 7)},
        );
    }

    /// Encodes fused GPU softmax + cross-entropy + optional top-K teacher KL distillation.
    pub fn encodeCrossEntropyTopKKl(
        self: *const TrainKernelLib,
        enc: *ComputeEncoder,
        logits: BufferSlice,
        tokens: BufferSlice,
        distill_ids: ?BufferSlice,
        distill_probs: ?BufferSlice,
        d_logits: BufferSlice,
        row_nll_out: BufferSlice,
        row_kl_out: BufferSlice,
        num_seqs: usize,
        seq_len: usize,
        valid_len: usize,
        vocab_size: usize,
        top_k: usize,
        do_backward: bool,
        scale_ce: f32,
        scale_kl: f32,
        inv_tau: f32,
    ) MetalError!void {
        return self.encodeCrossEntropyTopKKlWeighted(
            enc,
            logits,
            tokens,
            distill_ids,
            distill_probs,
            d_logits,
            row_nll_out,
            row_kl_out,
            null,
            num_seqs,
            seq_len,
            valid_len,
            vocab_size,
            top_k,
            do_backward,
            scale_ce,
            scale_kl,
            inv_tau,
        );
    }

    /// Encodes fused GPU softmax + cross-entropy + optional top-K teacher KL distillation
    /// with optional per-token loss weight mask `row_weights [num_seqs * seq_len]`.
    pub fn encodeCrossEntropyTopKKlWeighted(
        self: *const TrainKernelLib,
        enc: *ComputeEncoder,
        logits: BufferSlice,
        tokens: BufferSlice,
        distill_ids: ?BufferSlice,
        distill_probs: ?BufferSlice,
        d_logits: BufferSlice,
        row_nll_out: BufferSlice,
        row_kl_out: BufferSlice,
        row_weights: ?BufferSlice,
        num_seqs: usize,
        seq_len: usize,
        valid_len: usize,
        vocab_size: usize,
        top_k: usize,
        do_backward: bool,
        scale_ce: f32,
        scale_kl: f32,
        inv_tau: f32,
    ) MetalError!void {
        const total_rows = std.math.mul(usize, num_seqs, seq_len) catch return error.InvalidThreadgroupSize;
        return self.encodeCrossEntropyTopKKlChunked(
            enc,
            logits,
            tokens,
            distill_ids,
            distill_probs,
            d_logits,
            row_nll_out,
            row_kl_out,
            row_weights,
            num_seqs,
            seq_len,
            valid_len,
            vocab_size,
            top_k,
            do_backward,
            scale_ce,
            scale_kl,
            inv_tau,
            0,
            total_rows,
        );
    }

    /// Chunked variant of `encodeCrossEntropyTopKKlWeighted` operating on global rows
    /// `[row_offset .. row_offset + chunk_rows)` with local `logits` / `d_logits` of shape `[chunk_rows, vocab_size]`.
    pub fn encodeCrossEntropyTopKKlChunked(
        self: *const TrainKernelLib,
        enc: *ComputeEncoder,
        logits: BufferSlice,
        tokens: BufferSlice,
        distill_ids: ?BufferSlice,
        distill_probs: ?BufferSlice,
        d_logits: BufferSlice,
        row_nll_out: BufferSlice,
        row_kl_out: BufferSlice,
        row_weights: ?BufferSlice,
        num_seqs: usize,
        seq_len: usize,
        valid_len: usize,
        vocab_size: usize,
        top_k: usize,
        do_backward: bool,
        scale_ce: f32,
        scale_kl: f32,
        inv_tau: f32,
        row_offset: usize,
        chunk_rows: usize,
    ) MetalError!void {
        if (chunk_rows == 0 or vocab_size == 0) return;

        const params = CrossEntropyKlParams{
            .num_seqs = try checkedU32(num_seqs),
            .seq_len = try checkedU32(seq_len),
            .valid_len = try checkedU32(valid_len),
            .vocab_size = try checkedU32(vocab_size),
            .top_k = try checkedU32(top_k),
            .do_backward = if (do_backward) 1 else 0,
            .scale_ce = scale_ce,
            .scale_kl = scale_kl,
            .inv_tau = inv_tau,
            .use_row_weights = if (row_weights != null) 1 else 0,
            .row_offset = try checkedU32(row_offset),
            .chunk_rows = try checkedU32(chunk_rows),
        };

        const simd_w: u64 = @max(@as(u64, 1), self.cross_entropy_topk_kl_f32.thread_execution_width);
        const max_tg: u64 = @min(@as(u64, 256), self.cross_entropy_topk_kl_f32.max_total_threads_per_threadgroup);
        const aligned_v = divCeilU64(@intCast(vocab_size), simd_w) * simd_w;
        const tg_x: u64 = @min(max_tg, @max(simd_w, aligned_v));

        const ids_slice = distill_ids orelse tokens;
        const probs_slice = distill_probs orelse logits;
        const weights_slice = row_weights orelse row_nll_out;

        try enc.dispatchThreadgroups(
            &self.cross_entropy_topk_kl_f32,
            .{ @intCast(chunk_rows), 1, 1 },
            .{ tg_x, 1, 1 },
            &.{
                logits.binding(0),
                tokens.binding(1),
                ids_slice.binding(2),
                probs_slice.binding(3),
                d_logits.binding(4),
                row_nll_out.binding(5),
                row_kl_out.binding(6),
                weights_slice.binding(8),
            },
            &.{BytesBinding.fromValue(CrossEntropyKlParams, &params, 7)},
        );
    }

    /// Encodes fused GPU exact full-vocab cross-entropy + online dense teacher KL distillation.
    pub fn encodeCrossEntropyFullKl(
        self: *const TrainKernelLib,
        enc: *ComputeEncoder,
        student_logits: BufferSlice,
        tokens: BufferSlice,
        teacher_logits: BufferSlice,
        d_logits: BufferSlice,
        row_nll_out: BufferSlice,
        row_kl_out: BufferSlice,
        num_seqs: usize,
        seq_len: usize,
        valid_len: usize,
        vocab_size: usize,
        do_backward: bool,
        scale_ce: f32,
        scale_kl: f32,
        inv_tau: f32,
    ) MetalError!void {
        return self.encodeCrossEntropyFullKlWeighted(
            enc,
            student_logits,
            tokens,
            teacher_logits,
            d_logits,
            row_nll_out,
            row_kl_out,
            null,
            num_seqs,
            seq_len,
            valid_len,
            vocab_size,
            do_backward,
            scale_ce,
            scale_kl,
            inv_tau,
        );
    }

    /// Encodes fused GPU exact full-vocab cross-entropy + online dense teacher KL distillation
    /// with optional per-token loss weight mask `row_weights [num_seqs * seq_len]`.
    pub fn encodeCrossEntropyFullKlWeighted(
        self: *const TrainKernelLib,
        enc: *ComputeEncoder,
        student_logits: BufferSlice,
        tokens: BufferSlice,
        teacher_logits: BufferSlice,
        d_logits: BufferSlice,
        row_nll_out: BufferSlice,
        row_kl_out: BufferSlice,
        row_weights: ?BufferSlice,
        num_seqs: usize,
        seq_len: usize,
        valid_len: usize,
        vocab_size: usize,
        do_backward: bool,
        scale_ce: f32,
        scale_kl: f32,
        inv_tau: f32,
    ) MetalError!void {
        const total_rows = std.math.mul(usize, num_seqs, seq_len) catch return error.InvalidThreadgroupSize;
        return self.encodeCrossEntropyFullKlChunked(
            enc,
            student_logits,
            tokens,
            teacher_logits,
            d_logits,
            row_nll_out,
            row_kl_out,
            row_weights,
            num_seqs,
            seq_len,
            valid_len,
            vocab_size,
            do_backward,
            scale_ce,
            scale_kl,
            inv_tau,
            0,
            total_rows,
        );
    }

    /// Chunked variant of `encodeCrossEntropyFullKlWeighted` operating on global rows
    /// `[row_offset .. row_offset + chunk_rows)` with local `student_logits` / `d_logits` of shape `[chunk_rows, vocab_size]`.
    pub fn encodeCrossEntropyFullKlChunked(
        self: *const TrainKernelLib,
        enc: *ComputeEncoder,
        student_logits: BufferSlice,
        tokens: BufferSlice,
        teacher_logits: BufferSlice,
        d_logits: BufferSlice,
        row_nll_out: BufferSlice,
        row_kl_out: BufferSlice,
        row_weights: ?BufferSlice,
        num_seqs: usize,
        seq_len: usize,
        valid_len: usize,
        vocab_size: usize,
        do_backward: bool,
        scale_ce: f32,
        scale_kl: f32,
        inv_tau: f32,
        row_offset: usize,
        chunk_rows: usize,
    ) MetalError!void {
        if (chunk_rows == 0 or vocab_size == 0) return;

        const params = CrossEntropyKlParams{
            .num_seqs = try checkedU32(num_seqs),
            .seq_len = try checkedU32(seq_len),
            .valid_len = try checkedU32(valid_len),
            .vocab_size = try checkedU32(vocab_size),
            .top_k = 0,
            .do_backward = if (do_backward) 1 else 0,
            .scale_ce = scale_ce,
            .scale_kl = scale_kl,
            .inv_tau = inv_tau,
            .use_row_weights = if (row_weights != null) 1 else 0,
            .row_offset = try checkedU32(row_offset),
            .chunk_rows = try checkedU32(chunk_rows),
        };

        const simd_w: u64 = @max(@as(u64, 1), self.cross_entropy_full_kl_f32.thread_execution_width);
        const max_tg: u64 = @min(@as(u64, 256), self.cross_entropy_full_kl_f32.max_total_threads_per_threadgroup);
        const aligned_v = divCeilU64(@intCast(vocab_size), simd_w) * simd_w;
        const tg_x: u64 = @min(max_tg, @max(simd_w, aligned_v));
        const weights_slice = row_weights orelse row_nll_out;

        try enc.dispatchThreadgroups(
            &self.cross_entropy_full_kl_f32,
            .{ @intCast(chunk_rows), 1, 1 },
            .{ tg_x, 1, 1 },
            &.{
                student_logits.binding(0),
                tokens.binding(1),
                teacher_logits.binding(2),
                d_logits.binding(3),
                row_nll_out.binding(4),
                row_kl_out.binding(5),
                weights_slice.binding(7),
            },
            &.{BytesBinding.fromValue(CrossEntropyKlParams, &params, 6)},
        );
    }

    /// Encodes GPU gradient squared-norm partial reduction into `partial_sums[0..num_tgs)`.
    pub fn encodeGradNormSq(
        self: *const TrainKernelLib,
        enc: *ComputeEncoder,
        grad: BufferSlice,
        partial_sums: BufferSlice,
        count: usize,
        num_tgs: usize,
    ) MetalError!void {
        if (count == 0 or num_tgs == 0) return;
        const params = GradNormParams{
            .count = try checkedU32(count),
        };
        const tg_x: u64 = @min(@as(u64, 256), self.grad_norm_sq_f32.max_total_threads_per_threadgroup);
        try enc.dispatchThreadgroups(
            &self.grad_norm_sq_f32,
            .{ @intCast(num_tgs), 1, 1 },
            .{ tg_x, 1, 1 },
            &.{ grad.binding(0), partial_sums.binding(1) },
            &.{BytesBinding.fromValue(GradNormParams, &params, 2)},
        );
    }

    /// Encodes GPU decoupled AdamW update for a single parameter tensor slice.
    pub fn encodeAdamWStep(
        self: *const TrainKernelLib,
        enc: *ComputeEncoder,
        param: BufferSlice,
        grad: BufferSlice,
        m_buf: BufferSlice,
        v_buf: BufferSlice,
        count: usize,
        lr: f32,
        beta1: f32,
        beta2: f32,
        inv_bc1: f32,
        inv_bc2: f32,
        eps: f32,
        weight_decay: f32,
        clip_scale: f32,
        zero_grad: bool,
    ) MetalError!void {
        if (count == 0) return;
        const params = AdamWStepParams{
            .count = try checkedU32(count),
            .lr = lr,
            .beta1 = beta1,
            .beta2 = beta2,
            .inv_bc1 = inv_bc1,
            .inv_bc2 = inv_bc2,
            .eps = eps,
            .weight_decay = weight_decay,
            .clip_scale = clip_scale,
            .zero_grad = if (zero_grad) 1 else 0,
        };
        const tg_x: u64 = @min(@as(u64, @intCast(count)), @min(@as(u64, 256), self.adamw_step_f32.max_total_threads_per_threadgroup));
        try enc.dispatchThreads(
            &self.adamw_step_f32,
            .{ @intCast(count), 1, 1 },
            .{ tg_x, 1, 1 },
            &.{ param.binding(0), grad.binding(1), m_buf.binding(2), v_buf.binding(3) },
            &.{BytesBinding.fromValue(AdamWStepParams, &params, 4)},
        );
    }

    /// Returns true if the active device supports Apple10 + Metal 4 + BF16 NAX
    /// and all BF16 NAX training pipelines loaded cleanly.
    pub fn hasBf16Nax(self: *const TrainKernelLib) bool {
        return self.device_supports_bf16_nax and
            self.cast_f32_to_bf16 != null and
            self.matmul_bf16_nax_f32 != null and
            self.matmul_grad_x_bf16_nax_f32 != null and
            self.matmul_grad_w_bf16_nax_f32 != null;
    }

    /// Returns true if Split-K BF16 NAX pipelines and deterministic slice reduction loaded cleanly.
    pub fn hasBf16NaxSplitK(self: *const TrainKernelLib) bool {
        return self.device_supports_bf16_nax and
            self.matmul_bf16_nax_splitk_f32 != null and
            self.matmul_grad_x_bf16_nax_splitk_f32 != null and
            self.matmul_grad_w_bf16_nax_splitk_f32 != null and
            self.splitk_reduce_f32 != null;
    }

    /// Selects Split-K factor (`1` or `2..4`) for `64x128` BF16 NAX GEMMs.
    /// Automatically activates when `ceil(out_m/64) * ceil(out_n/128) < 40` and `red_k >= 512`
    /// to saturate all 40 Apple M5 Max GPU cores on small-M / narrow shapes.
    pub fn chooseBf16NaxSplitK(out_m: usize, out_n: usize, red_k: usize) u32 {
        if (out_m == 0 or out_n == 0 or red_k < 512) return 1;
        const tiles_m: usize = (out_m + 63) / 64;
        const tiles_n: usize = (out_n + 127) / 128;
        const total_tiles: usize = tiles_m * tiles_n;
        if (total_tiles >= 40) return 1;
        const needed: usize = (40 + total_tiles - 1) / total_tiles;
        const max_by_k: usize = red_k / 256;
        const raw: usize = @min(@as(usize, 4), @min(needed, max_by_k));
        return @intCast(@max(@as(usize, 2), raw));
    }

    /// Required FP32 scratch buffer byte size for Split-K partials.
    pub fn splitKScratchBytes(out_rows: usize, out_cols: usize, split_k: u32) usize {
        return out_rows * out_cols * @as(usize, split_k) * @sizeOf(f32);
    }

    fn splitKChunkSize(red_k: usize, split_k: u32) MetalError!u32 {
        const sk: usize = @intCast(split_k);
        const base: usize = (red_k + sk - 1) / sk;
        const aligned: usize = ((base + 31) / 32) * 32;
        return checkedU32(@max(@as(usize, 32), aligned));
    }

    fn encodeSplitKReduce(
        self: *const TrainKernelLib,
        enc: *ComputeEncoder,
        partials: BufferSlice,
        bias: ?BufferSlice,
        out: BufferSlice,
        rows: usize,
        cols: usize,
        split_k: u32,
        accumulate: bool,
    ) MetalError!void {
        const reduce_pipe = &(self.splitk_reduce_f32 orelse return error.Metal4Unavailable);
        var flags: u32 = 0;
        if (bias != null) flags |= 1;
        if (accumulate) flags |= 2;
        const rparams = TrainSplitKReduceParams{
            .rows = try checkedU32(rows),
            .cols = try checkedU32(cols),
            .split_k = split_k,
            .flags = flags,
        };
        const bias_slice = bias orelse out;
        const tg_x: u64 = @min(@as(u64, @intCast(cols)), @as(u64, 32));
        const tg_y: u64 = @min(@as(u64, @intCast(rows)), @as(u64, 8));
        try enc.dispatchThreads(
            reduce_pipe,
            .{ @intCast(cols), @intCast(rows), 1 },
            .{ tg_x, tg_y, 1 },
            &.{ partials.binding(0), bias_slice.binding(1), out.binding(2) },
            &.{BytesBinding.fromValue(TrainSplitKReduceParams, &rparams, 3)},
        );
    }

    /// Encodes GPU zero-fill over `count` FP32 elements.
    pub fn encodeZero(
        self: *const TrainKernelLib,
        enc: *ComputeEncoder,
        dst: BufferSlice,
        count: usize,
    ) MetalError!void {
        if (count == 0) return;
        const params = GradNormParams{
            .count = try checkedU32(count),
        };
        const tg_x: u64 = @min(@as(u64, @intCast(count)), @min(@as(u64, 256), self.zero_f32.max_total_threads_per_threadgroup));
        try enc.dispatchThreads(
            &self.zero_f32,
            .{ @intCast(count), 1, 1 },
            .{ tg_x, 1, 1 },
            &.{dst.binding(0)},
            &.{BytesBinding.fromValue(GradNormParams, &params, 1)},
        );
    }

    /// Encodes Stage-0 direct hidden-state alignment loss (`w_mse * MSE + w_cos * (1 - cos)`)
    /// and exact analytical `d_h_s` directly on GPU (respects Convention P & chunk-boundary taps).
    pub fn encodeHiddenMseCosineLoss(
        self: *const TrainKernelLib,
        enc: *ComputeEncoder,
        h_s: BufferSlice,
        h_t: BufferSlice,
        d_h_s: BufferSlice,
        row_mse_out: BufferSlice,
        row_cos_out: BufferSlice,
        num_seqs: usize,
        s_seq_len: usize,
        t_seq_len: usize,
        valid_len: usize,
        start_pos: usize,
        t_stride: usize,
        t_offset: i32,
        dim: usize,
        w_mse: f32,
        w_cos: f32,
        grad_scale: f32,
        eps: f32,
        do_backward: bool,
        accumulate: bool,
    ) MetalError!void {
        const total_rows = std.math.mul(usize, num_seqs, s_seq_len) catch return error.InvalidThreadgroupSize;
        if (total_rows == 0 or dim == 0) return;

        const params = HiddenLossParams{
            .num_seqs = try checkedU32(num_seqs),
            .s_seq_len = try checkedU32(s_seq_len),
            .t_seq_len = try checkedU32(t_seq_len),
            .valid_len = try checkedU32(valid_len),
            .start_pos = try checkedU32(start_pos),
            .t_stride = try checkedU32(t_stride),
            .t_offset = t_offset,
            .dim = try checkedU32(dim),
            .w_mse = w_mse,
            .w_cos = w_cos,
            .grad_scale = grad_scale,
            .eps = eps,
            .do_backward = if (do_backward) 1 else 0,
            .accumulate = if (accumulate) 1 else 0,
        };

        const simd_w: u64 = @max(@as(u64, 1), self.hidden_mse_cosine_loss_f32.thread_execution_width);
        const max_tg: u64 = @min(@as(u64, 256), self.hidden_mse_cosine_loss_f32.max_total_threads_per_threadgroup);
        const aligned_dim = divCeilU64(@intCast(dim), simd_w) * simd_w;
        const tg_x: u64 = @min(max_tg, @max(simd_w, aligned_dim));

        try enc.dispatchThreadgroups(
            &self.hidden_mse_cosine_loss_f32,
            .{ @intCast(total_rows), 1, 1 },
            .{ tg_x, 1, 1 },
            &.{
                h_s.binding(0),
                h_t.binding(1),
                d_h_s.binding(2),
                row_mse_out.binding(3),
                row_cos_out.binding(4),
            },
            &.{BytesBinding.fromValue(HiddenLossParams, &params, 5)},
        );
    }

    /// Encodes exact GPU Top-K extraction (`1 <= top_k <= 64`) over `[num_seqs, seq_len, vocab_size]`.
    /// When `skip_last_pos == true`, packs teacher rows `0..seq_len-2` into `[num_seqs * (seq_len - 1), top_k]`.
    /// When `output_probs == true`, normalizes top-K softmax probabilities at `inv_tau = 1/tau`.
    pub fn encodeTopKExtract(
        self: *const TrainKernelLib,
        enc: *ComputeEncoder,
        logits: BufferSlice,
        out_ids: BufferSlice,
        out_vals: BufferSlice,
        num_seqs: usize,
        seq_len: usize,
        vocab_size: usize,
        top_k: usize,
        skip_last_pos: bool,
        output_probs: bool,
        inv_tau: f32,
    ) MetalError!void {
        if (num_seqs == 0 or seq_len == 0 or vocab_size == 0) return;
        if (top_k == 0 or top_k > 64) return error.InvalidThreadgroupSize;
        if (skip_last_pos and seq_len < 2) return error.InvalidThreadgroupSize;
        if (self.topk_extract_f32.thread_execution_width != 32) return error.InvalidThreadgroupSize;

        const rows_per_seq = if (skip_last_pos) seq_len - 1 else seq_len;
        const total_out_rows = std.math.mul(usize, num_seqs, rows_per_seq) catch return error.InvalidThreadgroupSize;

        const params = TopKExtractParams{
            .num_seqs = try checkedU32(num_seqs),
            .seq_len = try checkedU32(seq_len),
            .vocab_size = try checkedU32(vocab_size),
            .top_k = try checkedU32(top_k),
            .skip_last_pos = if (skip_last_pos) 1 else 0,
            .output_probs = if (output_probs) 1 else 0,
            .inv_tau = inv_tau,
        };

        try enc.dispatchThreadgroups(
            &self.topk_extract_f32,
            .{ @intCast(total_out_rows), 1, 1 },
            .{ 256, 1, 1 },
            &.{ logits.binding(0), out_ids.binding(1), out_vals.binding(2) },
            &.{BytesBinding.fromValue(TopKExtractParams, &params, 3)},
        );
    }

    /// Encodes vectorized FP32 -> BF16 RNE cast (`4` elements per thread).
    pub fn encodeCastF32ToBf16(
        self: *const TrainKernelLib,
        enc: *ComputeEncoder,
        src_f32: BufferSlice,
        dst_bf16: BufferSlice,
        count: usize,
    ) MetalError!void {
        if (count == 0) return;
        if (!self.device_supports_bf16_nax) return error.Metal4Unavailable;
        const pipe = &(self.cast_f32_to_bf16 orelse return error.Metal4Unavailable);
        const params = GradNormParams{
            .count = try checkedU32(count),
        };
        const vec_threads: u64 = divCeilU64(@intCast(count), 4);
        const tg_x: u64 = @min(vec_threads, @min(@as(u64, 256), pipe.max_total_threads_per_threadgroup));
        try enc.dispatchThreads(
            pipe,
            .{ vec_threads, 1, 1 },
            .{ tg_x, 1, 1 },
            &.{ src_f32.binding(0), dst_bf16.binding(1) },
            &.{BytesBinding.fromValue(GradNormParams, &params, 2)},
        );
    }

    /// Encodes Apple M5+ BF16 NAX forward GEMM (`64x128` tile, `8x8` L2 tile swizzle, auto Split-K):
    /// `Y_f32[m, n] = X_bf16[m, k] @ W_bf16[n, k]^T + optional bias_f32[n]`.
    pub fn encodeMatmulBf16Nax(
        self: *const TrainKernelLib,
        enc: *ComputeEncoder,
        x_bf16: BufferSlice,
        w_bf16: BufferSlice,
        bias: ?BufferSlice,
        out_f32: BufferSlice,
        m: usize,
        n: usize,
        k: usize,
    ) MetalError!void {
        if (m == 0 or n == 0) return;
        if (k == 0) return error.InvalidThreadgroupSize;
        if (!self.device_supports_bf16_nax) return error.Metal4Unavailable;

        const split_k = chooseBf16NaxSplitK(m, n, k);
        if (split_k > 1 and self.hasBf16NaxSplitK()) {
            var scratch = try enc.cmd.device.allocPrivate(splitKScratchBytes(m, n, split_k));
            defer scratch.deinit();
            return self.encodeMatmulBf16NaxSplitK(enc, x_bf16, w_bf16, bias, out_f32, BufferSlice.whole(&scratch), m, n, k, split_k);
        }

        const pipe = &(self.matmul_bf16_nax_f32 orelse return error.Metal4Unavailable);
        const simd_w: u64 = pipe.thread_execution_width;
        if (simd_w == 0) return error.InvalidThreadgroupSize;

        const params = TrainMatmulParams{
            .m = try checkedU32(m),
            .n = try checkedU32(n),
            .k = try checkedU32(k),
            .flags = if (bias != null) 1 else 0,
        };
        const tg_grid_x: u64 = divCeilU64(@intCast(n), 128);
        const tg_grid_y: u64 = divCeilU64(@intCast(m), 64);
        const bias_slice = bias orelse out_f32;

        try enc.dispatchThreadgroups(
            pipe,
            .{ tg_grid_x, tg_grid_y, 1 },
            .{ simd_w * 4, 1, 1 },
            &.{ x_bf16.binding(0), w_bf16.binding(1), bias_slice.binding(2), out_f32.binding(3) },
            &.{BytesBinding.fromValue(TrainMatmulParams, &params, 4)},
        );
    }

    /// Encodes Split-K BF16 NAX forward GEMM with caller-supplied FP32 partial scratch (`>= m * n * split_k * 4` bytes).
    pub fn encodeMatmulBf16NaxSplitK(
        self: *const TrainKernelLib,
        enc: *ComputeEncoder,
        x_bf16: BufferSlice,
        w_bf16: BufferSlice,
        bias: ?BufferSlice,
        out_f32: BufferSlice,
        scratch_f32: BufferSlice,
        m: usize,
        n: usize,
        k: usize,
        split_k: u32,
    ) MetalError!void {
        if (m == 0 or n == 0) return;
        if (k == 0 or split_k < 2) return error.InvalidThreadgroupSize;
        if (!self.device_supports_bf16_nax) return error.Metal4Unavailable;
        const pipe = &(self.matmul_bf16_nax_splitk_f32 orelse return error.Metal4Unavailable);
        const simd_w: u64 = pipe.thread_execution_width;
        if (simd_w == 0) return error.InvalidThreadgroupSize;

        const params = TrainSplitKMatmulParams{
            .m = try checkedU32(m),
            .n = try checkedU32(n),
            .k = try checkedU32(k),
            .flags = if (bias != null) 1 else 0,
            .split_k = split_k,
            .k_chunk = try splitKChunkSize(k, split_k),
        };
        const tg_grid_x: u64 = divCeilU64(@intCast(n), 128);
        const tg_grid_y: u64 = divCeilU64(@intCast(m), 64);

        try enc.dispatchThreadgroups(
            pipe,
            .{ tg_grid_x, tg_grid_y, @intCast(split_k) },
            .{ simd_w * 4, 1, 1 },
            &.{ x_bf16.binding(0), w_bf16.binding(1), scratch_f32.binding(2) },
            &.{BytesBinding.fromValue(TrainSplitKMatmulParams, &params, 3)},
        );
        enc.memoryBarrier();
        try self.encodeSplitKReduce(enc, scratch_f32, bias, out_f32, m, n, split_k, false);
    }

    /// Encodes Apple M5+ BF16 NAX backward input gradient GEMM (`64x128` tile, `8x8` L2 tile swizzle, auto Split-K):
    /// `dX_f32[m, k] (+)= dY_bf16[m, n] @ W_bf16[n, k]`.
    pub fn encodeMatmulGradXBf16Nax(
        self: *const TrainKernelLib,
        enc: *ComputeEncoder,
        dy_bf16: BufferSlice,
        w_bf16: BufferSlice,
        dx_f32: BufferSlice,
        m: usize,
        n: usize,
        k: usize,
        accumulate: bool,
    ) MetalError!void {
        if (m == 0 or k == 0) return;
        if (n == 0) return error.InvalidThreadgroupSize;
        if (!self.device_supports_bf16_nax) return error.Metal4Unavailable;

        const split_k = chooseBf16NaxSplitK(m, k, n);
        if (split_k > 1 and self.hasBf16NaxSplitK()) {
            var scratch = try enc.cmd.device.allocPrivate(splitKScratchBytes(m, k, split_k));
            defer scratch.deinit();
            return self.encodeMatmulGradXBf16NaxSplitK(enc, dy_bf16, w_bf16, dx_f32, BufferSlice.whole(&scratch), m, n, k, accumulate, split_k);
        }

        const pipe = &(self.matmul_grad_x_bf16_nax_f32 orelse return error.Metal4Unavailable);
        const simd_w: u64 = pipe.thread_execution_width;
        if (simd_w == 0) return error.InvalidThreadgroupSize;

        const params = TrainMatmulParams{
            .m = try checkedU32(m),
            .n = try checkedU32(n),
            .k = try checkedU32(k),
            .flags = if (accumulate) 1 else 0,
        };
        const tg_grid_x: u64 = divCeilU64(@intCast(k), 128);
        const tg_grid_y: u64 = divCeilU64(@intCast(m), 64);

        try enc.dispatchThreadgroups(
            pipe,
            .{ tg_grid_x, tg_grid_y, 1 },
            .{ simd_w * 4, 1, 1 },
            &.{ dy_bf16.binding(0), w_bf16.binding(1), dx_f32.binding(2) },
            &.{BytesBinding.fromValue(TrainMatmulParams, &params, 3)},
        );
    }

    /// Encodes Split-K BF16 NAX backward input gradient GEMM with caller-supplied FP32 scratch (`>= m * k * split_k * 4` bytes).
    pub fn encodeMatmulGradXBf16NaxSplitK(
        self: *const TrainKernelLib,
        enc: *ComputeEncoder,
        dy_bf16: BufferSlice,
        w_bf16: BufferSlice,
        dx_f32: BufferSlice,
        scratch_f32: BufferSlice,
        m: usize,
        n: usize,
        k: usize,
        accumulate: bool,
        split_k: u32,
    ) MetalError!void {
        if (m == 0 or k == 0) return;
        if (n == 0 or split_k < 2) return error.InvalidThreadgroupSize;
        if (!self.device_supports_bf16_nax) return error.Metal4Unavailable;
        const pipe = &(self.matmul_grad_x_bf16_nax_splitk_f32 orelse return error.Metal4Unavailable);
        const simd_w: u64 = pipe.thread_execution_width;
        if (simd_w == 0) return error.InvalidThreadgroupSize;

        const params = TrainSplitKMatmulParams{
            .m = try checkedU32(m),
            .n = try checkedU32(n),
            .k = try checkedU32(k),
            .flags = if (accumulate) 1 else 0,
            .split_k = split_k,
            .k_chunk = try splitKChunkSize(n, split_k),
        };
        const tg_grid_x: u64 = divCeilU64(@intCast(k), 128);
        const tg_grid_y: u64 = divCeilU64(@intCast(m), 64);

        try enc.dispatchThreadgroups(
            pipe,
            .{ tg_grid_x, tg_grid_y, @intCast(split_k) },
            .{ simd_w * 4, 1, 1 },
            &.{ dy_bf16.binding(0), w_bf16.binding(1), scratch_f32.binding(2) },
            &.{BytesBinding.fromValue(TrainSplitKMatmulParams, &params, 3)},
        );
        enc.memoryBarrier();
        try self.encodeSplitKReduce(enc, scratch_f32, null, dx_f32, m, k, split_k, accumulate);
    }

    /// Encodes Apple M5+ BF16 NAX backward weight gradient GEMM (`64x128` tile, `8x8` L2 tile swizzle, auto Split-K):
    /// `dW_f32[n, k] (+)= dY_bf16[m, n]^T @ X_bf16[m, k]`.
    pub fn encodeMatmulGradWBf16Nax(
        self: *const TrainKernelLib,
        enc: *ComputeEncoder,
        dy_bf16: BufferSlice,
        x_bf16: BufferSlice,
        dw_f32: BufferSlice,
        m: usize,
        n: usize,
        k: usize,
        accumulate: bool,
    ) MetalError!void {
        if (n == 0 or k == 0) return;
        if (m == 0) return error.InvalidThreadgroupSize;
        if (!self.device_supports_bf16_nax) return error.Metal4Unavailable;

        const split_k = chooseBf16NaxSplitK(n, k, m);
        if (split_k > 1 and self.hasBf16NaxSplitK()) {
            var scratch = try enc.cmd.device.allocPrivate(splitKScratchBytes(n, k, split_k));
            defer scratch.deinit();
            return self.encodeMatmulGradWBf16NaxSplitK(enc, dy_bf16, x_bf16, dw_f32, BufferSlice.whole(&scratch), m, n, k, accumulate, split_k);
        }

        const pipe = &(self.matmul_grad_w_bf16_nax_f32 orelse return error.Metal4Unavailable);
        const simd_w: u64 = pipe.thread_execution_width;
        if (simd_w == 0) return error.InvalidThreadgroupSize;

        const params = TrainMatmulParams{
            .m = try checkedU32(m),
            .n = try checkedU32(n),
            .k = try checkedU32(k),
            .flags = if (accumulate) 1 else 0,
        };
        const tg_grid_x: u64 = divCeilU64(@intCast(k), 128);
        const tg_grid_y: u64 = divCeilU64(@intCast(n), 64);

        try enc.dispatchThreadgroups(
            pipe,
            .{ tg_grid_x, tg_grid_y, 1 },
            .{ simd_w * 4, 1, 1 },
            &.{ dy_bf16.binding(0), x_bf16.binding(1), dw_f32.binding(2) },
            &.{BytesBinding.fromValue(TrainMatmulParams, &params, 3)},
        );
    }

    /// Encodes Split-K BF16 NAX backward weight gradient GEMM with caller-supplied FP32 scratch (`>= n * k * split_k * 4` bytes).
    pub fn encodeMatmulGradWBf16NaxSplitK(
        self: *const TrainKernelLib,
        enc: *ComputeEncoder,
        dy_bf16: BufferSlice,
        x_bf16: BufferSlice,
        dw_f32: BufferSlice,
        scratch_f32: BufferSlice,
        m: usize,
        n: usize,
        k: usize,
        accumulate: bool,
        split_k: u32,
    ) MetalError!void {
        if (n == 0 or k == 0) return;
        if (m == 0 or split_k < 2) return error.InvalidThreadgroupSize;
        if (!self.device_supports_bf16_nax) return error.Metal4Unavailable;
        const pipe = &(self.matmul_grad_w_bf16_nax_splitk_f32 orelse return error.Metal4Unavailable);
        const simd_w: u64 = pipe.thread_execution_width;
        if (simd_w == 0) return error.InvalidThreadgroupSize;

        const params = TrainSplitKMatmulParams{
            .m = try checkedU32(m),
            .n = try checkedU32(n),
            .k = try checkedU32(k),
            .flags = if (accumulate) 1 else 0,
            .split_k = split_k,
            .k_chunk = try splitKChunkSize(m, split_k),
        };
        const tg_grid_x: u64 = divCeilU64(@intCast(k), 128);
        const tg_grid_y: u64 = divCeilU64(@intCast(n), 64);

        try enc.dispatchThreadgroups(
            pipe,
            .{ tg_grid_x, tg_grid_y, @intCast(split_k) },
            .{ simd_w * 4, 1, 1 },
            &.{ dy_bf16.binding(0), x_bf16.binding(1), scratch_f32.binding(2) },
            &.{BytesBinding.fromValue(TrainSplitKMatmulParams, &params, 3)},
        );
        enc.memoryBarrier();
        try self.encodeSplitKReduce(enc, scratch_f32, null, dw_f32, n, k, split_k, accumulate);
    }

    /// Encodes split-region SWA batched RoPE (forward `forward_dir == true` or backward `false`)
    /// over `[num_seqs, num_chunks * prefix_len + num_tokens, n_heads, head_dim]`.
    pub fn encodeBatchedSwaRope(
        self: *const TrainKernelLib,
        enc: *ComputeEncoder,
        data: BufferSlice,
        num_seqs: usize,
        num_chunks: usize,
        prefix_len: usize,
        chunk_size: usize,
        num_tokens: usize,
        n_heads: usize,
        head_dim: usize,
        rope_theta: f32,
        forward_dir: bool,
    ) MetalError!void {
        const seq_rows = num_chunks * prefix_len + num_tokens;
        const total_rows = num_seqs * seq_rows;
        if (total_rows == 0) return;
        if (n_heads == 0 or head_dim == 0 or (head_dim % 2) != 0) return error.InvalidThreadgroupSize;

        const params = BatchedSwaRopeParams{
            .num_seqs = try checkedU32(num_seqs),
            .num_chunks = try checkedU32(num_chunks),
            .prefix_len = try checkedU32(prefix_len),
            .chunk_size = try checkedU32(chunk_size),
            .num_tokens = try checkedU32(num_tokens),
            .n_heads = try checkedU32(n_heads),
            .head_dim = try checkedU32(head_dim),
            .rope_theta = rope_theta,
            .dir = if (forward_dir) 1.0 else -1.0,
        };
        const half_dim: u64 = @intCast(head_dim / 2);
        const tg_x: u64 = @min(half_dim, @as(u64, 64));
        const tg_y: u64 = @min(@as(u64, @intCast(n_heads)), @as(u64, 4));
        try enc.dispatchThreads(
            &self.batched_swa_rope_f32,
            .{ half_dim, @intCast(n_heads), @intCast(total_rows) },
            .{ tg_x, tg_y, 1 },
            &.{data.binding(0)},
            &.{BytesBinding.fromValue(BatchedSwaRopeParams, &params, 1)},
        );
    }

    /// Encodes split-region SWA attention forward (`batched_swa_prefix_attn_fwd_f32`).
    pub fn encodeBatchedSwaPrefixAttnFwd(
        self: *const TrainKernelLib,
        enc: *ComputeEncoder,
        q_rot: BufferSlice,
        k_rot: BufferSlice,
        v_buf: BufferSlice,
        ctx_buf: BufferSlice,
        attn_probs: ?BufferSlice,
        num_seqs: usize,
        num_chunks: usize,
        prefix_len: usize,
        chunk_size: usize,
        num_tokens: usize,
        swa_window: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
    ) MetalError!void {
        const seq_rows = num_chunks * prefix_len + num_tokens;
        if (num_seqs == 0 or seq_rows == 0) return;
        if (n_heads == 0 or n_kv_heads == 0 or head_dim == 0 or (n_heads % n_kv_heads) != 0) {
            return error.InvalidThreadgroupSize;
        }
        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim)));
        const params = BatchedSwaAttnParams{
            .num_seqs = try checkedU32(num_seqs),
            .num_chunks = try checkedU32(num_chunks),
            .prefix_len = try checkedU32(prefix_len),
            .chunk_size = try checkedU32(chunk_size),
            .num_tokens = try checkedU32(num_tokens),
            .swa_window = try checkedU32(swa_window),
            .n_heads = try checkedU32(n_heads),
            .n_kv_heads = try checkedU32(n_kv_heads),
            .head_dim = try checkedU32(head_dim),
            .save_probs = if (attn_probs != null) 1 else 0,
            .scale = scale,
        };
        const probs_slice = attn_probs orelse ctx_buf;
        try enc.dispatchThreadgroups(
            &self.batched_swa_prefix_attn_fwd_f32,
            .{ @intCast(seq_rows), @intCast(n_heads), @intCast(num_seqs) },
            .{ 32, 1, 1 },
            &.{ q_rot.binding(0), k_rot.binding(1), v_buf.binding(2), ctx_buf.binding(3), probs_slice.binding(4) },
            &.{BytesBinding.fromValue(BatchedSwaAttnParams, &params, 5)},
        );
    }

    /// Encodes split-region SWA attention backward (`dq` + `dot_pd`, then deterministic zero-atomic `dk` + `dv`).
    pub fn encodeBatchedSwaPrefixAttnBwd(
        self: *const TrainKernelLib,
        enc: *ComputeEncoder,
        q_rot: BufferSlice,
        k_rot: BufferSlice,
        v_buf: BufferSlice,
        attn_probs: BufferSlice,
        ctx_buf: BufferSlice,
        d_ctx: BufferSlice,
        dot_pd_scratch: BufferSlice,
        dq: BufferSlice,
        dk: BufferSlice,
        dv: BufferSlice,
        num_seqs: usize,
        num_chunks: usize,
        prefix_len: usize,
        chunk_size: usize,
        num_tokens: usize,
        swa_window: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
    ) MetalError!void {
        const seq_rows = num_chunks * prefix_len + num_tokens;
        if (num_seqs == 0 or seq_rows == 0) return;
        if (n_heads == 0 or n_kv_heads == 0 or head_dim == 0 or (n_heads % n_kv_heads) != 0) {
            return error.InvalidThreadgroupSize;
        }
        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim)));
        const params = BatchedSwaAttnParams{
            .num_seqs = try checkedU32(num_seqs),
            .num_chunks = try checkedU32(num_chunks),
            .prefix_len = try checkedU32(prefix_len),
            .chunk_size = try checkedU32(chunk_size),
            .num_tokens = try checkedU32(num_tokens),
            .swa_window = try checkedU32(swa_window),
            .n_heads = try checkedU32(n_heads),
            .n_kv_heads = try checkedU32(n_kv_heads),
            .head_dim = try checkedU32(head_dim),
            .save_probs = 1,
            .scale = scale,
        };
        try enc.dispatchThreadgroups(
            &self.batched_swa_prefix_attn_bwd_dq_f32,
            .{ @intCast(seq_rows), @intCast(n_heads), @intCast(num_seqs) },
            .{ 32, 1, 1 },
            &.{
                k_rot.binding(0),
                v_buf.binding(1),
                attn_probs.binding(2),
                ctx_buf.binding(3),
                d_ctx.binding(4),
                dq.binding(5),
                dot_pd_scratch.binding(6),
            },
            &.{BytesBinding.fromValue(BatchedSwaAttnParams, &params, 7)},
        );
        enc.memoryBarrier();
        try enc.dispatchThreadgroups(
            &self.batched_swa_prefix_attn_bwd_dkv_f32,
            .{ @intCast(seq_rows), @intCast(n_kv_heads), @intCast(num_seqs) },
            .{ 32, 1, 1 },
            &.{
                q_rot.binding(0),
                v_buf.binding(1),
                attn_probs.binding(2),
                d_ctx.binding(3),
                dot_pd_scratch.binding(4),
                dk.binding(5),
                dv.binding(6),
            },
            &.{BytesBinding.fromValue(BatchedSwaAttnParams, &params, 7)},
        );
    }

    /// Encodes batched recall-block RoPE forward (`forward = true`) or backward (`forward = false`).
    pub fn encodeBatchedRecallBlockRope(
        self: *const TrainKernelLib,
        enc: *ComputeEncoder,
        data: BufferSlice,
        num_seqs: usize,
        num_blocks: usize,
        block_len: usize,
        block_stride: usize,
        rope_base: usize,
        n_heads: usize,
        head_dim: usize,
        rope_theta: f32,
        forward: bool,
    ) MetalError!void {
        const total_rows = num_seqs * num_blocks * block_len;
        if (total_rows == 0) return;
        if (n_heads == 0 or head_dim == 0 or (head_dim % 2) != 0) return error.InvalidThreadgroupSize;
        const params = BatchedRecallRopeParams{
            .num_seqs = try checkedU32(num_seqs),
            .num_blocks = try checkedU32(num_blocks),
            .block_len = try checkedU32(block_len),
            .block_stride = try checkedU32(block_stride),
            .rope_base = try checkedU32(rope_base),
            .n_heads = try checkedU32(n_heads),
            .head_dim = try checkedU32(head_dim),
            .rope_theta = rope_theta,
            .dir = if (forward) 1.0 else -1.0,
        };
        const half_dim: u64 = @intCast(head_dim / 2);
        const tg_x: u64 = @min(half_dim, @as(u64, 64));
        const tg_y: u64 = @min(@as(u64, @intCast(n_heads)), @as(u64, 4));
        try enc.dispatchThreads(
            &self.batched_recall_block_rope_f32,
            .{ half_dim, @intCast(n_heads), @intCast(total_rows) },
            .{ tg_x, tg_y, 1 },
            &.{data.binding(0)},
            &.{BytesBinding.fromValue(BatchedRecallRopeParams, &params, 1)},
        );
    }

    /// Encodes 3-region split-attention SWA + sparse fine-block recall forward (`batched_swa_recall_attn_fwd_f32`).
    pub fn encodeBatchedSwaRecallAttnFwd(
        self: *const TrainKernelLib,
        enc: *ComputeEncoder,
        q_rot: BufferSlice,
        k_rot: BufferSlice,
        v_buf: BufferSlice,
        recall_k: BufferSlice,
        recall_v: BufferSlice,
        meta_sel_counts: BufferSlice,
        meta_sel_blocks: BufferSlice,
        ctx_buf: BufferSlice,
        attn_probs: ?BufferSlice,
        num_seqs: usize,
        num_chunks: usize,
        prefix_len: usize,
        chunk_size: usize,
        num_tokens: usize,
        swa_window: usize,
        meta_stride: usize,
        num_metas: usize,
        max_k: usize,
        max_elig_blocks: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
    ) MetalError!void {
        const seq_rows = num_chunks * prefix_len + num_tokens;
        if (num_seqs == 0 or seq_rows == 0) return;
        if (n_heads == 0 or n_kv_heads == 0 or head_dim == 0 or (n_heads % n_kv_heads) != 0) {
            return error.InvalidThreadgroupSize;
        }
        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim)));
        const params = BatchedSwaRecallAttnParams{
            .num_seqs = try checkedU32(num_seqs),
            .num_chunks = try checkedU32(num_chunks),
            .prefix_len = try checkedU32(prefix_len),
            .chunk_size = try checkedU32(chunk_size),
            .num_tokens = try checkedU32(num_tokens),
            .swa_window = try checkedU32(swa_window),
            .meta_stride = try checkedU32(meta_stride),
            .num_metas = try checkedU32(num_metas),
            .max_k = try checkedU32(max_k),
            .max_elig_blocks = try checkedU32(max_elig_blocks),
            .n_heads = try checkedU32(n_heads),
            .n_kv_heads = try checkedU32(n_kv_heads),
            .head_dim = try checkedU32(head_dim),
            .save_probs = if (attn_probs != null) 1 else 0,
            .scale = scale,
        };
        const probs_slice = attn_probs orelse ctx_buf;
        try enc.dispatchThreadgroups(
            &self.batched_swa_recall_attn_fwd_f32,
            .{ @intCast(seq_rows), @intCast(n_heads), @intCast(num_seqs) },
            .{ 32, 1, 1 },
            &.{
                q_rot.binding(0),
                k_rot.binding(1),
                v_buf.binding(2),
                recall_k.binding(3),
                recall_v.binding(4),
                meta_sel_counts.binding(5),
                meta_sel_blocks.binding(6),
                ctx_buf.binding(7),
                probs_slice.binding(8),
            },
            &.{BytesBinding.fromValue(BatchedSwaRecallAttnParams, &params, 9)},
        );
    }

    /// Encodes 3-region split-attention SWA + sparse fine-block recall backward
    /// (`dq` + `dot_pd`, then deterministic zero-atomic `dk/dv` and `d_recall_k/d_recall_v`).
    pub fn encodeBatchedSwaRecallAttnBwd(
        self: *const TrainKernelLib,
        enc: *ComputeEncoder,
        q_rot: BufferSlice,
        k_rot: BufferSlice,
        v_buf: BufferSlice,
        recall_k: BufferSlice,
        recall_v: BufferSlice,
        meta_sel_counts: BufferSlice,
        meta_sel_blocks: BufferSlice,
        attn_probs: BufferSlice,
        ctx_buf: BufferSlice,
        d_ctx: BufferSlice,
        dot_pd_scratch: BufferSlice,
        dq: BufferSlice,
        dk: BufferSlice,
        dv: BufferSlice,
        d_recall_k: BufferSlice,
        d_recall_v: BufferSlice,
        num_seqs: usize,
        num_chunks: usize,
        prefix_len: usize,
        chunk_size: usize,
        num_tokens: usize,
        swa_window: usize,
        meta_stride: usize,
        num_metas: usize,
        max_k: usize,
        max_elig_blocks: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
    ) MetalError!void {
        const seq_rows = num_chunks * prefix_len + num_tokens;
        const recall_seq_rows = max_elig_blocks * meta_stride;
        if (num_seqs == 0 or seq_rows == 0) return;
        if (n_heads == 0 or n_kv_heads == 0 or head_dim == 0 or (n_heads % n_kv_heads) != 0) {
            return error.InvalidThreadgroupSize;
        }
        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim)));
        const params = BatchedSwaRecallAttnParams{
            .num_seqs = try checkedU32(num_seqs),
            .num_chunks = try checkedU32(num_chunks),
            .prefix_len = try checkedU32(prefix_len),
            .chunk_size = try checkedU32(chunk_size),
            .num_tokens = try checkedU32(num_tokens),
            .swa_window = try checkedU32(swa_window),
            .meta_stride = try checkedU32(meta_stride),
            .num_metas = try checkedU32(num_metas),
            .max_k = try checkedU32(max_k),
            .max_elig_blocks = try checkedU32(max_elig_blocks),
            .n_heads = try checkedU32(n_heads),
            .n_kv_heads = try checkedU32(n_kv_heads),
            .head_dim = try checkedU32(head_dim),
            .save_probs = 1,
            .scale = scale,
        };
        try enc.dispatchThreadgroups(
            &self.batched_swa_recall_attn_bwd_dq_f32,
            .{ @intCast(seq_rows), @intCast(n_heads), @intCast(num_seqs) },
            .{ 32, 1, 1 },
            &.{
                k_rot.binding(0),
                v_buf.binding(1),
                recall_k.binding(2),
                recall_v.binding(3),
                meta_sel_counts.binding(4),
                meta_sel_blocks.binding(5),
                attn_probs.binding(6),
                ctx_buf.binding(7),
                d_ctx.binding(8),
                dq.binding(9),
                dot_pd_scratch.binding(10),
            },
            &.{BytesBinding.fromValue(BatchedSwaRecallAttnParams, &params, 11)},
        );
        enc.memoryBarrier();
        try enc.dispatchThreadgroups(
            &self.batched_swa_recall_attn_bwd_dkv_f32,
            .{ @intCast(seq_rows), @intCast(n_kv_heads), @intCast(num_seqs) },
            .{ 32, 1, 1 },
            &.{
                q_rot.binding(0),
                v_buf.binding(1),
                meta_sel_counts.binding(2),
                attn_probs.binding(3),
                d_ctx.binding(4),
                dot_pd_scratch.binding(5),
                dk.binding(6),
                dv.binding(7),
            },
            &.{BytesBinding.fromValue(BatchedSwaRecallAttnParams, &params, 8)},
        );
        if (recall_seq_rows > 0) {
            try enc.dispatchThreadgroups(
                &self.batched_swa_recall_attn_bwd_drecall_kv_f32,
                .{ @intCast(recall_seq_rows), @intCast(n_kv_heads), @intCast(num_seqs) },
                .{ 32, 1, 1 },
                &.{
                    q_rot.binding(0),
                    recall_v.binding(1),
                    meta_sel_counts.binding(2),
                    meta_sel_blocks.binding(3),
                    attn_probs.binding(4),
                    d_ctx.binding(5),
                    dot_pd_scratch.binding(6),
                    d_recall_k.binding(7),
                    d_recall_v.binding(8),
                },
                &.{BytesBinding.fromValue(BatchedSwaRecallAttnParams, &params, 9)},
            );
        }
    }

    /// Reduces dense teacher causal attention probabilities `[B, H, T*(T+1)/2]` into block-level
    /// attention weights `[B, num_metas, num_metas]` for Lightning Indexer KL supervision (ADR-0007).
    pub fn encodeTeacherBlockAttnReduce(
        self: *const TrainKernelLib,
        enc: *ComputeEncoder,
        attn_probs: BufferSlice,
        out_block_attn: BufferSlice,
        num_seqs: usize,
        seq_len: usize,
        n_heads: usize,
        meta_stride: usize,
        num_metas: usize,
        accumulate: bool,
        weight: f32,
    ) MetalError!void {
        if (num_seqs == 0 or seq_len == 0 or num_metas == 0 or meta_stride == 0 or n_heads == 0) return;
        const params = TeacherBlockAttnParams{
            .num_seqs = try checkedU32(num_seqs),
            .seq_len = try checkedU32(seq_len),
            .n_heads = try checkedU32(n_heads),
            .meta_stride = try checkedU32(meta_stride),
            .num_metas = try checkedU32(num_metas),
            .accumulate = if (accumulate) 1 else 0,
            .weight = weight,
        };
        const tg_x: u64 = @min(@as(u64, @intCast(num_metas)), 16);
        const tg_y: u64 = @min(@as(u64, @intCast(num_metas)), 16);
        try enc.dispatchThreads(
            &self.teacher_block_attn_reduce_f32,
            .{ @intCast(num_metas), @intCast(num_metas), @intCast(num_seqs) },
            .{ tg_x, tg_y, 1 },
            &.{
                attn_probs.binding(0),
                out_block_attn.binding(1),
            },
            &.{BytesBinding.fromValue(TeacherBlockAttnParams, &params, 2)},
        );
    }

    // =========================================================================
    // Heterogeneous PHOTON Training Kernels (GDN + Output Gate + Partial RoPE)
    // =========================================================================

    pub const gdn_default_chunk_size: usize = 32;
    pub const gdn_max_sub_chunk_size: usize = 8;

    pub fn gdnNumChunks(seq_len: usize, chunk_size: usize) usize {
        if (seq_len == 0 or chunk_size == 0) return 0;
        return (seq_len + chunk_size - 1) / chunk_size;
    }

    pub fn gdnSubChunkSize(chunk_size: usize) usize {
        return @min(chunk_size, gdn_max_sub_chunk_size);
    }

    /// Number of FP32 elements required for `s_ckpt [B, ceil(T/C), H_v, d_k, d_v]`.
    pub fn gdnRecurrenceCkptElems(
        num_seqs: usize,
        seq_len: usize,
        num_v_heads: usize,
        key_head_dim: usize,
        val_head_dim: usize,
        chunk_size: usize,
    ) usize {
        return num_seqs * gdnNumChunks(seq_len, chunk_size) * num_v_heads * key_head_dim * val_head_dim;
    }

    /// Number of FP32 elements required for `state_scratch [B, H_v, min(C, 8), d_k, d_v]` in recurrence backward.
    pub fn gdnRecurrenceBwdStateScratchElems(
        num_seqs: usize,
        num_v_heads: usize,
        key_head_dim: usize,
        val_head_dim: usize,
        chunk_size: usize,
    ) usize {
        return num_seqs * num_v_heads * gdnSubChunkSize(chunk_size) * key_head_dim * val_head_dim;
    }

    /// Number of FP32 elements required for each of `dq_hat_scratch` and `dk_hat_scratch` (`[B, T, H_v, d_k]`).
    pub fn gdnRecurrenceBwdQkScratchElems(
        num_seqs: usize,
        seq_len: usize,
        num_v_heads: usize,
        key_head_dim: usize,
    ) usize {
        return num_seqs * seq_len * num_v_heads * key_head_dim;
    }

    /// Encodes GDN causal depthwise Conv1D + SiLU forward:
    /// `qkv_raw [B, T, conv_dim]`, `conv_w [conv_dim, K]` (`1 <= K <= 8`) ->
    /// `qkv_silu [B, T, conv_dim]` and `conv_pre [B, T, conv_dim]`.
    pub fn encodeGdnConv1dSiluFwd(
        self: *const TrainKernelLib,
        enc: *ComputeEncoder,
        qkv_raw: BufferSlice,
        conv_w: BufferSlice,
        qkv_silu: BufferSlice,
        conv_pre: BufferSlice,
        num_seqs: usize,
        seq_len: usize,
        conv_dim: usize,
        kernel_size: usize,
    ) MetalError!void {
        if (num_seqs == 0 or seq_len == 0 or conv_dim == 0) return;
        if (kernel_size == 0 or kernel_size > 8) return error.InvalidThreadgroupSize;

        const params = GdnConvTrainParams{
            .num_seqs = try checkedU32(num_seqs),
            .seq_len = try checkedU32(seq_len),
            .conv_dim = try checkedU32(conv_dim),
            .kernel_size = try checkedU32(kernel_size),
            .accumulate_dx = 0,
            .accumulate_dw = 0,
        };
        const tg_x: u64 = @min(@as(u64, @intCast(conv_dim)), 64);
        const tg_y: u64 = @min(@as(u64, @intCast(seq_len)), 4);
        try enc.dispatchThreads(
            &self.gdn_conv1d_silu_fwd_f32,
            .{ @intCast(conv_dim), @intCast(seq_len), @intCast(num_seqs) },
            .{ tg_x, tg_y, 1 },
            &.{
                qkv_raw.binding(0),
                conv_w.binding(1),
                qkv_silu.binding(2),
                conv_pre.binding(3),
            },
            &.{BytesBinding.fromValue(GdnConvTrainParams, &params, 4)},
        );
    }

    /// Encodes GDN causal depthwise Conv1D + SiLU exact deterministic backward:
    /// computes `d_qkv_raw [B, T, conv_dim]` and optionally reduces `d_conv_w [conv_dim, K]`.
    pub fn encodeGdnConv1dSiluBwd(
        self: *const TrainKernelLib,
        enc: *ComputeEncoder,
        qkv_raw: BufferSlice,
        conv_pre: BufferSlice,
        conv_w: BufferSlice,
        d_qkv_silu: BufferSlice,
        d_qkv_raw: BufferSlice,
        d_conv_w: ?BufferSlice,
        num_seqs: usize,
        seq_len: usize,
        conv_dim: usize,
        kernel_size: usize,
        accumulate_dx: bool,
        accumulate_dw: bool,
    ) MetalError!void {
        if (num_seqs == 0 or seq_len == 0 or conv_dim == 0) return;
        if (kernel_size == 0 or kernel_size > 8) return error.InvalidThreadgroupSize;
        if (self.gdn_conv1d_silu_bwd_dw_f32.thread_execution_width != 32) return error.InvalidThreadgroupSize;

        const params = GdnConvTrainParams{
            .num_seqs = try checkedU32(num_seqs),
            .seq_len = try checkedU32(seq_len),
            .conv_dim = try checkedU32(conv_dim),
            .kernel_size = try checkedU32(kernel_size),
            .accumulate_dx = if (accumulate_dx) 1 else 0,
            .accumulate_dw = if (accumulate_dw) 1 else 0,
        };
        const tg_x: u64 = @min(@as(u64, @intCast(conv_dim)), 64);
        const tg_y: u64 = @min(@as(u64, @intCast(seq_len)), 4);
        try enc.dispatchThreads(
            &self.gdn_conv1d_silu_bwd_dx_f32,
            .{ @intCast(conv_dim), @intCast(seq_len), @intCast(num_seqs) },
            .{ tg_x, tg_y, 1 },
            &.{
                conv_pre.binding(0),
                conv_w.binding(1),
                d_qkv_silu.binding(2),
                d_qkv_raw.binding(3),
            },
            &.{BytesBinding.fromValue(GdnConvTrainParams, &params, 4)},
        );

        if (d_conv_w) |dw_slice| {
            const dw_grid_x: u64 = divCeilU64(@intCast(conv_dim), 32);
            try enc.dispatchThreadgroups(
                &self.gdn_conv1d_silu_bwd_dw_f32,
                .{ dw_grid_x, @intCast(kernel_size), 1 },
                .{ 128, 1, 1 },
                &.{
                    qkv_raw.binding(0),
                    conv_pre.binding(1),
                    d_qkv_silu.binding(2),
                    dw_slice.binding(3),
                },
                &.{BytesBinding.fromValue(GdnConvTrainParams, &params, 4)},
            );
        }
    }

    /// Encodes GDN Gate Prep forward over `[rows, num_v_heads]`:
    /// `g = -exp(a_log) * softplus(a + dt_bias)`, `beta = sigmoid(b)`.
    pub fn encodeGdnGatePrepFwd(
        self: *const TrainKernelLib,
        enc: *ComputeEncoder,
        a_in: BufferSlice,
        b_in: BufferSlice,
        a_log: BufferSlice,
        dt_bias: BufferSlice,
        g_out: BufferSlice,
        beta_out: BufferSlice,
        rows: usize,
        num_v_heads: usize,
    ) MetalError!void {
        if (rows == 0 or num_v_heads == 0) return;
        const params = GdnGatePrepParams{
            .rows = try checkedU32(rows),
            .num_v_heads = try checkedU32(num_v_heads),
            .accumulate_dx = 0,
            .flags = 0,
        };
        const tg_x: u64 = @min(@as(u64, @intCast(num_v_heads)), 32);
        const tg_y: u64 = @min(@as(u64, @intCast(rows)), 8);
        try enc.dispatchThreads(
            &self.gdn_gate_prep_fwd_f32,
            .{ @intCast(num_v_heads), @intCast(rows), 1 },
            .{ tg_x, tg_y, 1 },
            &.{
                a_in.binding(0),
                b_in.binding(1),
                a_log.binding(2),
                dt_bias.binding(3),
                g_out.binding(4),
                beta_out.binding(5),
            },
            &.{BytesBinding.fromValue(GdnGatePrepParams, &params, 6)},
        );
    }

    /// Encodes GDN Gate Prep exact deterministic backward:
    /// writes `d_a`, `d_b` and optionally reduces `d_a_log [H_v]`, `d_dt_bias [H_v]`.
    pub fn encodeGdnGatePrepBwd(
        self: *const TrainKernelLib,
        enc: *ComputeEncoder,
        a_in: BufferSlice,
        b_in: BufferSlice,
        a_log: BufferSlice,
        dt_bias: BufferSlice,
        d_g: BufferSlice,
        d_beta: BufferSlice,
        d_a: BufferSlice,
        d_b: BufferSlice,
        d_a_log: ?BufferSlice,
        d_dt_bias: ?BufferSlice,
        rows: usize,
        num_v_heads: usize,
        accumulate_dx: bool,
        accumulate_dw: bool,
    ) MetalError!void {
        if (rows == 0 or num_v_heads == 0) return;
        var flags: u32 = 0;
        if (accumulate_dw) flags |= 1;
        if (d_a_log != null) flags |= 2;
        if (d_dt_bias != null) flags |= 4;

        const params = GdnGatePrepParams{
            .rows = try checkedU32(rows),
            .num_v_heads = try checkedU32(num_v_heads),
            .accumulate_dx = if (accumulate_dx) 1 else 0,
            .flags = flags,
        };
        const simd_w: u64 = @max(@as(u64, 1), self.gdn_gate_prep_bwd_f32.thread_execution_width);
        const max_tg: u64 = @min(@as(u64, 256), self.gdn_gate_prep_bwd_f32.max_total_threads_per_threadgroup);
        const aligned_rows = divCeilU64(@intCast(rows), simd_w) * simd_w;
        const tg_x: u64 = @min(max_tg, @max(simd_w, aligned_rows));

        const alog_slice = d_a_log orelse d_a;
        const dt_slice = d_dt_bias orelse d_b;
        try enc.dispatchThreadgroups(
            &self.gdn_gate_prep_bwd_f32,
            .{ @intCast(num_v_heads), 1, 1 },
            .{ tg_x, 1, 1 },
            &.{
                a_in.binding(0),
                b_in.binding(1),
                a_log.binding(2),
                dt_bias.binding(3),
                d_g.binding(4),
                d_beta.binding(5),
                d_a.binding(6),
                d_b.binding(7),
                alog_slice.binding(8),
                dt_slice.binding(9),
            },
            &.{BytesBinding.fromValue(GdnGatePrepParams, &params, 10)},
        );
    }

    /// Encodes GDN DeltaNet recurrence forward (`1 <= d_k <= 128`, `1 <= d_v <= 128`, `H_v % H_k == 0`).
    /// Optionally saves chunk-boundary checkpoints `s_ckpt [B, ceil(T/C), H_v, d_k, d_v]` every `chunk_size` steps.
    pub fn encodeGdnRecurrenceFwd(
        self: *const TrainKernelLib,
        enc: *ComputeEncoder,
        qkv_silu: BufferSlice,
        g_in: BufferSlice,
        beta_in: BufferSlice,
        o_out: BufferSlice,
        s_ckpt: ?BufferSlice,
        num_seqs: usize,
        seq_len: usize,
        num_k_heads: usize,
        num_v_heads: usize,
        key_head_dim: usize,
        val_head_dim: usize,
        chunk_size: usize,
        eps: f32,
    ) MetalError!void {
        if (num_seqs == 0 or seq_len == 0) return;
        if (num_k_heads == 0 or num_v_heads == 0 or (num_v_heads % num_k_heads) != 0) {
            return error.InvalidThreadgroupSize;
        }
        if (key_head_dim == 0 or key_head_dim > 128 or val_head_dim == 0 or val_head_dim > 128) {
            return error.InvalidThreadgroupSize;
        }
        if (chunk_size == 0) return error.InvalidThreadgroupSize;
        if (self.gdn_recurrence_fwd_f32.thread_execution_width != 32) return error.InvalidThreadgroupSize;

        const params = GdnRecurrenceParams{
            .num_seqs = try checkedU32(num_seqs),
            .seq_len = try checkedU32(seq_len),
            .num_k_heads = try checkedU32(num_k_heads),
            .num_v_heads = try checkedU32(num_v_heads),
            .key_head_dim = try checkedU32(key_head_dim),
            .val_head_dim = try checkedU32(val_head_dim),
            .chunk_size = try checkedU32(chunk_size),
            .sub_chunk_size = try checkedU32(gdnSubChunkSize(chunk_size)),
            .save_ckpt = if (s_ckpt != null) 1 else 0,
            .eps = eps,
            .q_scale = 1.0 / @sqrt(@as(f32, @floatFromInt(key_head_dim))),
        };
        const ckpt_slice = s_ckpt orelse o_out;
        try enc.dispatchThreadgroups(
            &self.gdn_recurrence_fwd_f32,
            .{ @intCast(num_v_heads), @intCast(num_seqs), 1 },
            .{ 512, 1, 1 },
            &.{
                qkv_silu.binding(0),
                g_in.binding(1),
                beta_in.binding(2),
                o_out.binding(3),
                ckpt_slice.binding(4),
            },
            &.{BytesBinding.fromValue(GdnRecurrenceParams, &params, 5)},
        );
    }

    /// Encodes GDN DeltaNet recurrence exact deterministic backward (two zero-atomic passes):
    /// 1. `gdn_recurrence_bwd_heads_f32`: reverse adjoint over chunks using `s_ckpt` + `state_scratch`,
    ///    emitting `d_v` (into `d_qkv_silu`), `d_g`, `d_beta`, `dq_hat_scratch`, `dk_hat_scratch`.
    /// 2. `enc.memoryBarrier()` + `gdn_recurrence_bwd_qk_norm_f32`: deterministic GQA reduction +
    ///    exact L2-norm & `1/sqrt(d_k)` Jacobian writing `d_q_raw` and `d_k_raw` into `d_qkv_silu`.
    pub fn encodeGdnRecurrenceBwd(
        self: *const TrainKernelLib,
        enc: *ComputeEncoder,
        qkv_silu: BufferSlice,
        g_in: BufferSlice,
        beta_in: BufferSlice,
        s_ckpt: BufferSlice,
        d_o: BufferSlice,
        state_scratch: BufferSlice,
        dq_hat_scratch: BufferSlice,
        dk_hat_scratch: BufferSlice,
        d_qkv_silu: BufferSlice,
        d_g: BufferSlice,
        d_beta: BufferSlice,
        num_seqs: usize,
        seq_len: usize,
        num_k_heads: usize,
        num_v_heads: usize,
        key_head_dim: usize,
        val_head_dim: usize,
        chunk_size: usize,
        eps: f32,
    ) MetalError!void {
        if (num_seqs == 0 or seq_len == 0) return;
        if (num_k_heads == 0 or num_v_heads == 0 or (num_v_heads % num_k_heads) != 0) {
            return error.InvalidThreadgroupSize;
        }
        if (key_head_dim == 0 or key_head_dim > 128 or val_head_dim == 0 or val_head_dim > 128) {
            return error.InvalidThreadgroupSize;
        }
        if (chunk_size == 0) return error.InvalidThreadgroupSize;
        if (self.gdn_recurrence_bwd_heads_f32.thread_execution_width != 32 or
            self.gdn_recurrence_bwd_qk_norm_f32.thread_execution_width != 32)
        {
            return error.InvalidThreadgroupSize;
        }

        const params = GdnRecurrenceParams{
            .num_seqs = try checkedU32(num_seqs),
            .seq_len = try checkedU32(seq_len),
            .num_k_heads = try checkedU32(num_k_heads),
            .num_v_heads = try checkedU32(num_v_heads),
            .key_head_dim = try checkedU32(key_head_dim),
            .val_head_dim = try checkedU32(val_head_dim),
            .chunk_size = try checkedU32(chunk_size),
            .sub_chunk_size = try checkedU32(gdnSubChunkSize(chunk_size)),
            .save_ckpt = 1,
            .eps = eps,
            .q_scale = 1.0 / @sqrt(@as(f32, @floatFromInt(key_head_dim))),
        };

        try enc.dispatchThreadgroups(
            &self.gdn_recurrence_bwd_heads_f32,
            .{ @intCast(num_v_heads), @intCast(num_seqs), 1 },
            .{ 512, 1, 1 },
            &.{
                qkv_silu.binding(0),
                g_in.binding(1),
                beta_in.binding(2),
                s_ckpt.binding(3),
                d_o.binding(4),
                state_scratch.binding(5),
                dq_hat_scratch.binding(6),
                dk_hat_scratch.binding(7),
                d_qkv_silu.binding(8),
                d_g.binding(9),
                d_beta.binding(10),
            },
            &.{BytesBinding.fromValue(GdnRecurrenceParams, &params, 11)},
        );
        enc.memoryBarrier();
        try enc.dispatchThreadgroups(
            &self.gdn_recurrence_bwd_qk_norm_f32,
            .{ @intCast(num_k_heads), @intCast(seq_len), @intCast(num_seqs) },
            .{ 128, 1, 1 },
            &.{
                qkv_silu.binding(0),
                dq_hat_scratch.binding(1),
                dk_hat_scratch.binding(2),
                d_qkv_silu.binding(3),
            },
            &.{BytesBinding.fromValue(GdnRecurrenceParams, &params, 4)},
        );
    }

    /// Encodes GDN per-head Gated RMSNorm forward:
    /// `out[r, j] = rmsnorm(o_in[r, :], weight[:], eps)[j] * silu(z_in[r, j])` over `r in [0..total_heads)`.
    /// Saves per-head `inv_rms_out [total_heads]` for exact backward.
    pub fn encodeGdnGatedRmsNormFwd(
        self: *const TrainKernelLib,
        enc: *ComputeEncoder,
        o_in: BufferSlice,
        z_in: BufferSlice,
        weight: BufferSlice,
        out: BufferSlice,
        inv_rms_out: BufferSlice,
        total_heads: usize,
        head_dim: usize,
        eps: f32,
    ) MetalError!void {
        if (total_heads == 0) return;
        if (head_dim == 0) return error.InvalidThreadgroupSize;

        const params = GdnGatedRmsNormParams{
            .total_heads = try checkedU32(total_heads),
            .head_dim = try checkedU32(head_dim),
            .eps = eps,
            .accumulate = 0,
        };
        const simd_w: u64 = @max(@as(u64, 1), self.gdn_gated_rmsnorm_fwd_f32.thread_execution_width);
        const max_tg: u64 = @min(@as(u64, 256), self.gdn_gated_rmsnorm_fwd_f32.max_total_threads_per_threadgroup);
        const aligned_dim = divCeilU64(@intCast(head_dim), simd_w) * simd_w;
        const tg_x: u64 = @min(max_tg, @max(simd_w, aligned_dim));

        try enc.dispatchThreadgroups(
            &self.gdn_gated_rmsnorm_fwd_f32,
            .{ @intCast(total_heads), 1, 1 },
            .{ tg_x, 1, 1 },
            &.{
                o_in.binding(0),
                z_in.binding(1),
                weight.binding(2),
                out.binding(3),
                inv_rms_out.binding(4),
            },
            &.{BytesBinding.fromValue(GdnGatedRmsNormParams, &params, 5)},
        );
    }

    /// Encodes GDN per-head Gated RMSNorm exact deterministic backward:
    /// computes `d_o`, `d_z` and optionally reduces shared `d_w [head_dim]`.
    pub fn encodeGdnGatedRmsNormBwd(
        self: *const TrainKernelLib,
        enc: *ComputeEncoder,
        o_in: BufferSlice,
        z_in: BufferSlice,
        weight: BufferSlice,
        inv_rms_buf: BufferSlice,
        dy: BufferSlice,
        d_o: BufferSlice,
        d_z: BufferSlice,
        d_w: ?BufferSlice,
        total_heads: usize,
        head_dim: usize,
        accumulate_dx: bool,
        accumulate_dw: bool,
    ) MetalError!void {
        if (total_heads == 0) return;
        if (head_dim == 0) return error.InvalidThreadgroupSize;

        const dx_params = GdnGatedRmsNormParams{
            .total_heads = try checkedU32(total_heads),
            .head_dim = try checkedU32(head_dim),
            .eps = 0.0,
            .accumulate = if (accumulate_dx) 1 else 0,
        };
        const simd_w: u64 = @max(@as(u64, 1), self.gdn_gated_rmsnorm_bwd_dx_f32.thread_execution_width);
        const max_tg: u64 = @min(@as(u64, 256), self.gdn_gated_rmsnorm_bwd_dx_f32.max_total_threads_per_threadgroup);
        const aligned_dim = divCeilU64(@intCast(head_dim), simd_w) * simd_w;
        const tg_x: u64 = @min(max_tg, @max(simd_w, aligned_dim));

        try enc.dispatchThreadgroups(
            &self.gdn_gated_rmsnorm_bwd_dx_f32,
            .{ @intCast(total_heads), 1, 1 },
            .{ tg_x, 1, 1 },
            &.{
                o_in.binding(0),
                z_in.binding(1),
                weight.binding(2),
                inv_rms_buf.binding(3),
                dy.binding(4),
                d_o.binding(5),
                d_z.binding(6),
            },
            &.{BytesBinding.fromValue(GdnGatedRmsNormParams, &dx_params, 7)},
        );

        if (d_w) |dw_slice| {
            if (self.gdn_gated_rmsnorm_bwd_dw_f32.thread_execution_width != 32) return error.InvalidThreadgroupSize;
            const dw_params = GdnGatedRmsNormParams{
                .total_heads = try checkedU32(total_heads),
                .head_dim = try checkedU32(head_dim),
                .eps = 0.0,
                .accumulate = if (accumulate_dw) 1 else 0,
            };
            const dw_grid_x: u64 = divCeilU64(@intCast(head_dim), 32);
            try enc.dispatchThreadgroups(
                &self.gdn_gated_rmsnorm_bwd_dw_f32,
                .{ dw_grid_x, 1, 1 },
                .{ 128, 1, 1 },
                &.{
                    o_in.binding(0),
                    z_in.binding(1),
                    inv_rms_buf.binding(2),
                    dy.binding(3),
                    dw_slice.binding(4),
                },
                &.{BytesBinding.fromValue(GdnGatedRmsNormParams, &dw_params, 5)},
            );
        }
    }

    /// Splits interleaved `[rows, n_heads, 2 * head_dim]` into `q [rows, n_heads, head_dim]` and `gate [rows, n_heads, head_dim]`.
    pub fn encodeSplitQGate(
        self: *const TrainKernelLib,
        enc: *ComputeEncoder,
        q_proj_out: BufferSlice,
        q_out: BufferSlice,
        gate_out: BufferSlice,
        rows: usize,
        n_heads: usize,
        head_dim: usize,
    ) MetalError!void {
        if (rows == 0 or n_heads == 0 or head_dim == 0) return;
        const params = SplitQGateTrainParams{
            .rows = try checkedU32(rows),
            .n_heads = try checkedU32(n_heads),
            .head_dim = try checkedU32(head_dim),
        };
        const tg_x: u64 = @min(@as(u64, @intCast(head_dim)), 64);
        const tg_y: u64 = @min(@as(u64, @intCast(n_heads)), 4);
        try enc.dispatchThreads(
            &self.split_q_gate_f32,
            .{ @intCast(head_dim), @intCast(n_heads), @intCast(rows) },
            .{ tg_x, tg_y, 1 },
            &.{ q_proj_out.binding(0), q_out.binding(1), gate_out.binding(2) },
            &.{BytesBinding.fromValue(SplitQGateTrainParams, &params, 3)},
        );
    }

    /// Inverse of `encodeSplitQGate`: merges `dq` and `dgate` (`[rows, n_heads, head_dim]`) into `d_q_proj_out [rows, n_heads, 2 * head_dim]`.
    pub fn encodeMergeDqDgate(
        self: *const TrainKernelLib,
        enc: *ComputeEncoder,
        dq: BufferSlice,
        dgate: BufferSlice,
        d_q_proj_out: BufferSlice,
        rows: usize,
        n_heads: usize,
        head_dim: usize,
    ) MetalError!void {
        if (rows == 0 or n_heads == 0 or head_dim == 0) return;
        const params = SplitQGateTrainParams{
            .rows = try checkedU32(rows),
            .n_heads = try checkedU32(n_heads),
            .head_dim = try checkedU32(head_dim),
        };
        const tg_x: u64 = @min(@as(u64, @intCast(head_dim)), 64);
        const tg_y: u64 = @min(@as(u64, @intCast(n_heads)), 4);
        try enc.dispatchThreads(
            &self.merge_dq_dgate_f32,
            .{ @intCast(head_dim), @intCast(n_heads), @intCast(rows) },
            .{ tg_x, tg_y, 1 },
            &.{ dq.binding(0), dgate.binding(1), d_q_proj_out.binding(2) },
            &.{BytesBinding.fromValue(SplitQGateTrainParams, &params, 3)},
        );
    }

    /// Encodes full-attention output sigmoid gate forward: `out[i] = ctx[i] * sigmoid(gate[i])`.
    pub fn encodeAttnOutputGateFwd(
        self: *const TrainKernelLib,
        enc: *ComputeEncoder,
        ctx: BufferSlice,
        gate: BufferSlice,
        out: BufferSlice,
        count: usize,
    ) MetalError!void {
        if (count == 0) return;
        const params = TrainElemParams{
            .count = try checkedU32(count),
            .flag = 0,
        };
        const tg_x: u64 = @min(@as(u64, @intCast(count)), @min(@as(u64, 256), self.attn_output_gate_fwd_f32.max_total_threads_per_threadgroup));
        try enc.dispatchThreads(
            &self.attn_output_gate_fwd_f32,
            .{ @intCast(count), 1, 1 },
            .{ tg_x, 1, 1 },
            &.{ ctx.binding(0), gate.binding(1), out.binding(2) },
            &.{BytesBinding.fromValue(TrainElemParams, &params, 3)},
        );
    }

    /// Encodes full-attention output sigmoid gate backward:
    /// `d_ctx = d_out * sigmoid(gate)`, `d_gate = d_out * ctx * sig * (1 - sig)`.
    pub fn encodeAttnOutputGateBwd(
        self: *const TrainKernelLib,
        enc: *ComputeEncoder,
        d_out: BufferSlice,
        ctx: BufferSlice,
        gate: BufferSlice,
        d_ctx: BufferSlice,
        d_gate: BufferSlice,
        count: usize,
    ) MetalError!void {
        if (count == 0) return;
        const params = TrainElemParams{
            .count = try checkedU32(count),
            .flag = 0,
        };
        const tg_x: u64 = @min(@as(u64, @intCast(count)), @min(@as(u64, 256), self.attn_output_gate_bwd_f32.max_total_threads_per_threadgroup));
        try enc.dispatchThreads(
            &self.attn_output_gate_bwd_f32,
            .{ @intCast(count), 1, 1 },
            .{ tg_x, 1, 1 },
            &.{ d_out.binding(0), ctx.binding(1), gate.binding(2), d_ctx.binding(3), d_gate.binding(4) },
            &.{BytesBinding.fromValue(TrainElemParams, &params, 5)},
        );
    }

    /// Encodes batched in-place Partial RoPE rotating `[0..rotary_dim)` inside `[0..head_dim)`
    /// (`forward = true` -> `+theta`, `forward = false` -> `-theta`).
    pub fn encodeBatchedPartialRope(
        self: *const TrainKernelLib,
        enc: *ComputeEncoder,
        data: BufferSlice,
        num_seqs: usize,
        seq_len: usize,
        n_heads: usize,
        head_dim: usize,
        rotary_dim: usize,
        pos_offset: usize,
        rope_theta: f32,
        forward: bool,
    ) MetalError!void {
        if (num_seqs == 0 or seq_len == 0) return;
        if (n_heads == 0 or head_dim == 0 or rotary_dim == 0 or rotary_dim > head_dim or (rotary_dim % 2) != 0) {
            return error.InvalidThreadgroupSize;
        }
        const total_rows = std.math.mul(usize, num_seqs, seq_len) catch return error.InvalidThreadgroupSize;
        const params = BatchedPartialRopeParams{
            .num_seqs = try checkedU32(num_seqs),
            .seq_len = try checkedU32(seq_len),
            .n_heads = try checkedU32(n_heads),
            .head_dim = try checkedU32(head_dim),
            .rotary_dim = try checkedU32(rotary_dim),
            .pos_offset = try checkedU32(pos_offset),
            .rope_theta = rope_theta,
            .dir = if (forward) 1.0 else -1.0,
        };
        const half_rot: u64 = @intCast(rotary_dim / 2);
        const tg_x: u64 = @min(half_rot, @as(u64, 64));
        const tg_y: u64 = @min(@as(u64, @intCast(n_heads)), @as(u64, 4));
        try enc.dispatchThreads(
            &self.batched_partial_rope_f32,
            .{ half_rot, @intCast(n_heads), @intCast(total_rows) },
            .{ tg_x, tg_y, 1 },
            &.{data.binding(0)},
            &.{BytesBinding.fromValue(BatchedPartialRopeParams, &params, 1)},
        );
    }

    /// Encodes split-region SWA batched Partial RoPE rotating `[0..rotary_dim)` inside `[0..head_dim)`
    /// (`forward_dir = true` -> `+theta`, `false` -> `-theta`).
    pub fn encodeBatchedSwaPartialRope(
        self: *const TrainKernelLib,
        enc: *ComputeEncoder,
        data: BufferSlice,
        num_seqs: usize,
        num_chunks: usize,
        prefix_len: usize,
        chunk_size: usize,
        num_tokens: usize,
        n_heads: usize,
        head_dim: usize,
        rotary_dim: usize,
        rope_theta: f32,
        forward_dir: bool,
    ) MetalError!void {
        const seq_rows = num_chunks * prefix_len + num_tokens;
        const total_rows = num_seqs * seq_rows;
        if (total_rows == 0) return;
        if (n_heads == 0 or head_dim == 0 or rotary_dim == 0 or rotary_dim > head_dim or (rotary_dim % 2) != 0) {
            return error.InvalidThreadgroupSize;
        }
        const params = BatchedSwaPartialRopeParams{
            .num_seqs = try checkedU32(num_seqs),
            .num_chunks = try checkedU32(num_chunks),
            .prefix_len = try checkedU32(prefix_len),
            .chunk_size = try checkedU32(chunk_size),
            .num_tokens = try checkedU32(num_tokens),
            .n_heads = try checkedU32(n_heads),
            .head_dim = try checkedU32(head_dim),
            .rotary_dim = try checkedU32(rotary_dim),
            .rope_theta = rope_theta,
            .dir = if (forward_dir) 1.0 else -1.0,
        };
        const half_rot: u64 = @intCast(rotary_dim / 2);
        const tg_x: u64 = @min(half_rot, @as(u64, 64));
        const tg_y: u64 = @min(@as(u64, @intCast(n_heads)), @as(u64, 4));
        try enc.dispatchThreads(
            &self.batched_swa_partial_rope_f32,
            .{ half_rot, @intCast(n_heads), @intCast(total_rows) },
            .{ tg_x, tg_y, 1 },
            &.{data.binding(0)},
            &.{BytesBinding.fromValue(BatchedSwaPartialRopeParams, &params, 1)},
        );
    }

    /// Encodes batched recall-block Partial RoPE rotating `[0..rotary_dim)` inside `[0..head_dim)`
    /// (`forward = true` -> `+theta`, `false` -> `-theta`).
    pub fn encodeBatchedRecallBlockPartialRope(
        self: *const TrainKernelLib,
        enc: *ComputeEncoder,
        data: BufferSlice,
        num_seqs: usize,
        num_blocks: usize,
        block_len: usize,
        block_stride: usize,
        rope_base: usize,
        n_heads: usize,
        head_dim: usize,
        rotary_dim: usize,
        rope_theta: f32,
        forward: bool,
    ) MetalError!void {
        const total_rows = num_seqs * num_blocks * block_len;
        if (total_rows == 0) return;
        if (n_heads == 0 or head_dim == 0 or rotary_dim == 0 or rotary_dim > head_dim or (rotary_dim % 2) != 0) {
            return error.InvalidThreadgroupSize;
        }
        const params = BatchedRecallPartialRopeParams{
            .num_seqs = try checkedU32(num_seqs),
            .num_blocks = try checkedU32(num_blocks),
            .block_len = try checkedU32(block_len),
            .block_stride = try checkedU32(block_stride),
            .rope_base = try checkedU32(rope_base),
            .n_heads = try checkedU32(n_heads),
            .head_dim = try checkedU32(head_dim),
            .rotary_dim = try checkedU32(rotary_dim),
            .rope_theta = rope_theta,
            .dir = if (forward) 1.0 else -1.0,
        };
        const half_rot: u64 = @intCast(rotary_dim / 2);
        const tg_x: u64 = @min(half_rot, @as(u64, 64));
        const tg_y: u64 = @min(@as(u64, @intCast(n_heads)), @as(u64, 4));
        try enc.dispatchThreads(
            &self.batched_recall_block_partial_rope_f32,
            .{ half_rot, @intCast(n_heads), @intCast(total_rows) },
            .{ tg_x, tg_y, 1 },
            &.{data.binding(0)},
            &.{BytesBinding.fromValue(BatchedRecallPartialRopeParams, &params, 1)},
        );
    }
};
