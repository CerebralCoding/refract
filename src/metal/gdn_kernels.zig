const std = @import("std");
const core = @import("../core/mod.zig");
const Device = @import("device.zig").Device;
const pipeline_mod = @import("pipeline.zig");
const photon_kernels = @import("photon_kernels.zig");

const MetalError = core.MetalError;
const Library = pipeline_mod.Library;
const Pipeline = pipeline_mod.Pipeline;
const ComputeEncoder = pipeline_mod.ComputeEncoder;
const BytesBinding = pipeline_mod.BytesBinding;
const BufferSlice = photon_kernels.BufferSlice;

/// Precompiled Metal library bytes for `kernels/qwen38_gdn.metal`, built by `build.zig`.
pub const qwen38_gdn_metallib_bytes: []const u8 = @embedFile("qwen38_gdn_metallib");

// ---------------------------------------------------------------------------
// Extern parameter structs matching kernels/qwen38_gdn.metal ABI byte-for-byte
// ---------------------------------------------------------------------------

pub const GdnConvParams = extern struct {
    seq_len: u32,
    conv_dim: u32,
    kernel_size: u32,
    _pad: u32 = 0,
};

pub const GdnStepParams = extern struct {
    seq_len: u32,
    num_k_heads: u32,
    num_v_heads: u32,
    key_head_dim: u32,
    val_head_dim: u32,
    eps: f32,
    norm_eps: f32,
    q_scale: f32,
    gate_mode: u32 = 0, // 0 = silu (Qwen3.8), 1 = sigmoid (Qwen4)
};

pub const PartialRopeParams = extern struct {
    seq_len: u32,
    n_heads: u32,
    head_dim: u32,
    rotary_dim: u32,
    pos_offset: u32,
    rope_theta: f32,
    yarn_factor: f32 = 1.0,
    yarn_orig_max_pos: u32 = 262144,
    yarn_beta_fast: f32 = 32.0,
    yarn_beta_slow: f32 = 1.0,
    log_theta_hi: f32 = 0.0,
    log_theta_lo: f32 = 0.0,
};

pub const FullQPrepParams = extern struct {
    seq_len: u32,
    n_heads: u32,
    head_dim: u32,
    rotary_dim: u32,
    pos_offset: u32,
    attn_output_gate: u32,
    eps: f32,
    rope_theta: f32,
    yarn_factor: f32 = 1.0,
    yarn_orig_max_pos: u32 = 262144,
    yarn_beta_fast: f32 = 32.0,
    yarn_beta_slow: f32 = 1.0,
    log_theta_hi: f32 = 0.0,
    log_theta_lo: f32 = 0.0,
    step: u32 = 1,
    half: u32 = 0,
};

pub const FullKvPrepParams = extern struct {
    seq_len: u32,
    n_kv_heads: u32,
    head_dim: u32,
    rotary_dim: u32,
    pos_offset: u32,
    rope_pos_offset: u32,
    max_seq: u32,
    eps: f32,
    rope_theta: f32,
    yarn_factor: f32 = 1.0,
    yarn_orig_max_pos: u32 = 262144,
    yarn_beta_fast: f32 = 32.0,
    yarn_beta_slow: f32 = 1.0,
    log_theta_hi: f32 = 0.0,
    log_theta_lo: f32 = 0.0,
    _pad: u32 = 0,
    step: u32 = 1,
    half: u32 = 0,
};

pub const PartialRopeChunkedPrefixParams = extern struct {
    num_chunks: u32,
    prefix_len: u32,
    chunk_size: u32,
    n_heads: u32,
    head_dim: u32,
    rotary_dim: u32,
    start_chunk_idx: u32,
    rope_theta: f32,
};

pub const SplitQGateParams = extern struct {
    seq_len: u32,
    n_heads: u32,
    head_dim: u32,
    _pad: u32 = 0,
};

pub const GateElemParams = extern struct {
    count: u32,
    _pad: u32 = 0,
};

pub const SwaPrefillParams = extern struct {
    q_len: u32,
    prefix_len: u32,
    chunk_size: u32,
    swa_window: u32,
    start_tok_pos: u32,
    ring_cap: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    scale: f32,
    _pad0: u32 = 0,
    _pad1: u32 = 0,
};

pub const SdpaPrefillHd256Params = extern struct {
    q_len: u32,
    kv_len: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    q_pos_offset: u32,
    scale: f32,
    _pad: u32 = 0,
};

comptime {
    std.debug.assert(@sizeOf(GdnConvParams) == 16);
    std.debug.assert(@sizeOf(GdnStepParams) == 36);
    std.debug.assert(@sizeOf(PartialRopeParams) == 48);
    std.debug.assert(@sizeOf(FullQPrepParams) == 64);
    std.debug.assert(@offsetOf(FullQPrepParams, "step") == 56);
    std.debug.assert(@sizeOf(FullKvPrepParams) == 72);
    std.debug.assert(@offsetOf(FullKvPrepParams, "step") == 64);
    std.debug.assert(@sizeOf(PartialRopeChunkedPrefixParams) == 32);
    std.debug.assert(@sizeOf(SplitQGateParams) == 16);
    std.debug.assert(@sizeOf(GateElemParams) == 8);
    std.debug.assert(@sizeOf(SwaPrefillParams) == 48);
    std.debug.assert(@sizeOf(SdpaPrefillHd256Params) == 32);
}

fn checkedU32(val: usize) MetalError!u32 {
    return std.math.cast(u32, val) orelse error.InvalidThreadgroupSize;
}

fn splitLogTheta(rope_theta: f32) struct { hi: f32, lo: f32 } {
    const log_theta_f64: f64 = @log(@as(f64, rope_theta));
    const hi: f32 = @floatCast(log_theta_f64);
    const lo: f32 = @floatCast(log_theta_f64 - @as(f64, hi));
    return .{ .hi = hi, .lo = lo };
}

/// Reusable, circular-import-free Metal 4 inference kernel library for Gated DeltaNet
/// (`linear_attention`) and gated partial-RoPE (`full_attention`) layers.
/// Loads precompiled `qwen38_gdn_metallib` without importing `src/qwen38/`.
pub const GdnKernelLib = struct {
    library: Library,
    gdn_conv1d_silu_f32: Pipeline,
    gdn_conv1d_silu_out_f32: Pipeline,
    gdn_step_f32: Pipeline,
    gdn_step_hd128_f32: Pipeline,
    gdn_smallm_hd128_f32: Pipeline,
    gdn_prefill_f32: Pipeline,
    gdn_prefill_wy_f32: Pipeline,
    gdn_prefill_wy64_hd128_f32: Pipeline,
    gdn_prefill_wy_pingpong_f32: Pipeline,
    gdn_verify_pingpong_hd128_f32: Pipeline,
    gdn_prefill_wy_f16out: Pipeline,
    gdn_replay_state_f32: Pipeline,
    gdn_replay_wy_hd128_f32: Pipeline,
    gdn_replay_direct_hd128_f32: Pipeline,
    full_q_prep_f32: Pipeline,
    full_kv_prep_i8: Pipeline,
    rope_partial_f32: Pipeline,
    rope_partial_chunked_prefix_f32: Pipeline,
    split_q_gate_f32: Pipeline,
    apply_sigmoid_gate_f32: Pipeline,
    apply_sigmoid_gate_to_f16: Pipeline,
    swa_prefill_f32: Pipeline,
    causal_sdpa_prefill_hd256_f32: Pipeline,
    causal_sdpa_prefill_kvi8_hd256_f32: Pipeline,

    pub fn init(device: *Device) MetalError!GdnKernelLib {
        return initFromData(device, qwen38_gdn_metallib_bytes);
    }

    pub fn initFromData(device: *Device, metallib_bytes: []const u8) MetalError!GdnKernelLib {
        var library = try device.loadLibraryFromData(metallib_bytes);
        errdefer library.deinit();

        var gdn_conv1d_silu_f32 = try library.createPipeline("qwen38_gdn_conv1d_silu_f32");
        errdefer gdn_conv1d_silu_f32.deinit();

        var gdn_conv1d_silu_out_f32 = try library.createPipeline("qwen38_gdn_conv1d_silu_out_f32");
        errdefer gdn_conv1d_silu_out_f32.deinit();

        var gdn_step_f32 = try library.createPipeline("qwen38_gdn_step_f32");
        errdefer gdn_step_f32.deinit();

        var gdn_step_hd128_f32 = try library.createPipeline("qwen38_gdn_step_hd128_f32");
        errdefer gdn_step_hd128_f32.deinit();

        var gdn_smallm_hd128_f32 = try library.createPipeline("qwen38_gdn_smallm_hd128_f32");
        errdefer gdn_smallm_hd128_f32.deinit();

        var gdn_prefill_f32 = try library.createPipeline("qwen38_gdn_prefill_f32");
        errdefer gdn_prefill_f32.deinit();

        var gdn_prefill_wy_f32 = try library.createPipeline("qwen38_gdn_prefill_wy_f32");
        errdefer gdn_prefill_wy_f32.deinit();

        var gdn_prefill_wy64_hd128_f32 = try library.createPipeline("qwen38_gdn_prefill_wy64_hd128_f32");
        errdefer gdn_prefill_wy64_hd128_f32.deinit();

        var gdn_prefill_wy_pingpong_f32 = try library.createPipeline("qwen38_gdn_prefill_wy_pingpong_f32");
        errdefer gdn_prefill_wy_pingpong_f32.deinit();

        var gdn_verify_pingpong_hd128_f32 = try library.createPipeline("qwen38_gdn_verify_pingpong_hd128_f32");
        errdefer gdn_verify_pingpong_hd128_f32.deinit();

        var gdn_prefill_wy_f16out = try library.createPipeline("qwen38_gdn_prefill_wy_f16out");
        errdefer gdn_prefill_wy_f16out.deinit();

        var gdn_replay_state_f32 = try library.createPipeline("qwen38_gdn_replay_state_f32");
        errdefer gdn_replay_state_f32.deinit();

        var gdn_replay_wy_hd128_f32 = try library.createPipeline("qwen38_gdn_replay_wy_hd128_f32");
        errdefer gdn_replay_wy_hd128_f32.deinit();

        var gdn_replay_direct_hd128_f32 = try library.createPipeline("qwen38_gdn_replay_direct_hd128_f32");
        errdefer gdn_replay_direct_hd128_f32.deinit();

        var full_q_prep_f32 = try library.createPipeline("qwen38_full_q_prep_f32");
        errdefer full_q_prep_f32.deinit();

        var full_kv_prep_i8 = try library.createPipeline("qwen38_full_kv_prep_i8");
        errdefer full_kv_prep_i8.deinit();

        var rope_partial_f32 = try library.createPipeline("qwen38_rope_partial_f32");
        errdefer rope_partial_f32.deinit();

        var rope_partial_chunked_prefix_f32 = try library.createPipeline("qwen38_rope_partial_chunked_prefix_f32");
        errdefer rope_partial_chunked_prefix_f32.deinit();

        var split_q_gate_f32 = try library.createPipeline("qwen38_split_q_gate_f32");
        errdefer split_q_gate_f32.deinit();

        var apply_sigmoid_gate_f32 = try library.createPipeline("qwen38_apply_sigmoid_gate_f32");
        errdefer apply_sigmoid_gate_f32.deinit();

        var apply_sigmoid_gate_to_f16 = try library.createPipeline("qwen38_apply_sigmoid_gate_to_f16");
        errdefer apply_sigmoid_gate_to_f16.deinit();

        var swa_prefill_f32 = try library.createPipeline("qwen38_swa_prefill_f32");
        errdefer swa_prefill_f32.deinit();

        var causal_sdpa_prefill_hd256_f32 = try library.createPipeline("qwen38_causal_sdpa_prefill_hd256_f32");
        errdefer causal_sdpa_prefill_hd256_f32.deinit();

        var causal_sdpa_prefill_kvi8_hd256_f32 = try library.createPipeline("qwen38_causal_sdpa_prefill_kvi8_hd256_f32");
        errdefer causal_sdpa_prefill_kvi8_hd256_f32.deinit();

        return .{
            .library = library,
            .gdn_conv1d_silu_f32 = gdn_conv1d_silu_f32,
            .gdn_conv1d_silu_out_f32 = gdn_conv1d_silu_out_f32,
            .gdn_step_f32 = gdn_step_f32,
            .gdn_step_hd128_f32 = gdn_step_hd128_f32,
            .gdn_smallm_hd128_f32 = gdn_smallm_hd128_f32,
            .gdn_prefill_f32 = gdn_prefill_f32,
            .gdn_prefill_wy_f32 = gdn_prefill_wy_f32,
            .gdn_prefill_wy64_hd128_f32 = gdn_prefill_wy64_hd128_f32,
            .gdn_prefill_wy_pingpong_f32 = gdn_prefill_wy_pingpong_f32,
            .gdn_verify_pingpong_hd128_f32 = gdn_verify_pingpong_hd128_f32,
            .gdn_prefill_wy_f16out = gdn_prefill_wy_f16out,
            .gdn_replay_state_f32 = gdn_replay_state_f32,
            .gdn_replay_wy_hd128_f32 = gdn_replay_wy_hd128_f32,
            .gdn_replay_direct_hd128_f32 = gdn_replay_direct_hd128_f32,
            .full_q_prep_f32 = full_q_prep_f32,
            .full_kv_prep_i8 = full_kv_prep_i8,
            .rope_partial_f32 = rope_partial_f32,
            .rope_partial_chunked_prefix_f32 = rope_partial_chunked_prefix_f32,
            .split_q_gate_f32 = split_q_gate_f32,
            .apply_sigmoid_gate_f32 = apply_sigmoid_gate_f32,
            .apply_sigmoid_gate_to_f16 = apply_sigmoid_gate_to_f16,
            .swa_prefill_f32 = swa_prefill_f32,
            .causal_sdpa_prefill_hd256_f32 = causal_sdpa_prefill_hd256_f32,
            .causal_sdpa_prefill_kvi8_hd256_f32 = causal_sdpa_prefill_kvi8_hd256_f32,
        };
    }

    pub fn deinit(self: *GdnKernelLib) void {
        self.causal_sdpa_prefill_kvi8_hd256_f32.deinit();
        self.causal_sdpa_prefill_hd256_f32.deinit();
        self.swa_prefill_f32.deinit();
        self.apply_sigmoid_gate_to_f16.deinit();
        self.apply_sigmoid_gate_f32.deinit();
        self.split_q_gate_f32.deinit();
        self.rope_partial_chunked_prefix_f32.deinit();
        self.rope_partial_f32.deinit();
        self.full_kv_prep_i8.deinit();
        self.full_q_prep_f32.deinit();
        self.gdn_replay_direct_hd128_f32.deinit();
        self.gdn_replay_wy_hd128_f32.deinit();
        self.gdn_replay_state_f32.deinit();
        self.gdn_prefill_wy_f16out.deinit();
        self.gdn_verify_pingpong_hd128_f32.deinit();
        self.gdn_prefill_wy_pingpong_f32.deinit();
        self.gdn_prefill_wy64_hd128_f32.deinit();
        self.gdn_prefill_wy_f32.deinit();
        self.gdn_prefill_f32.deinit();
        self.gdn_smallm_hd128_f32.deinit();
        self.gdn_step_hd128_f32.deinit();
        self.gdn_step_f32.deinit();
        self.gdn_conv1d_silu_out_f32.deinit();
        self.gdn_conv1d_silu_f32.deinit();
        self.library.deinit();
    }

    /// Single-token causal depthwise conv1d + SiLU updating rolling `conv_state [conv_dim, kernel_size]` in place.
    pub fn encodeGdnConvStep(
        self: *const GdnKernelLib,
        enc: *ComputeEncoder,
        qkv_in: BufferSlice,
        conv_w: BufferSlice,
        conv_state: BufferSlice,
        qkv_out: BufferSlice,
        conv_dim: usize,
        kernel_size: usize,
    ) MetalError!void {
        return self.encodeGdnConvPrefill(enc, qkv_in, conv_w, conv_state, qkv_out, 1, conv_dim, kernel_size);
    }

    /// Multi-token causal depthwise conv1d + SiLU updating rolling `conv_state [conv_dim, kernel_size]` in place.
    pub fn encodeGdnConvPrefill(
        self: *const GdnKernelLib,
        enc: *ComputeEncoder,
        qkv_in: BufferSlice,
        conv_w: BufferSlice,
        conv_state: BufferSlice,
        qkv_out: BufferSlice,
        seq_len: usize,
        conv_dim: usize,
        kernel_size: usize,
    ) MetalError!void {
        if (seq_len == 0 or conv_dim == 0) return;
        if (kernel_size == 0 or kernel_size > 8) return error.InvalidThreadgroupSize;
        const params = GdnConvParams{
            .seq_len = try checkedU32(seq_len),
            .conv_dim = try checkedU32(conv_dim),
            .kernel_size = try checkedU32(kernel_size),
        };
        const max_tg: u64 = @min(@as(u64, 256), self.gdn_conv1d_silu_f32.max_total_threads_per_threadgroup);
        const tg_x: u64 = @min(@as(u64, @intCast(conv_dim)), max_tg);
        try enc.dispatchThreads(
            &self.gdn_conv1d_silu_f32,
            .{ @intCast(conv_dim), 1, 1 },
            .{ tg_x, 1, 1 },
            &.{ qkv_in.binding(0), conv_w.binding(1), conv_state.binding(2), qkv_out.binding(3) },
            &.{BytesBinding.fromValue(GdnConvParams, &params, 4)},
        );
    }

    /// Non-mutating causal depthwise conv1d + SiLU writing updated state into `conv_state_out` (ping-pong verify).
    pub fn encodeGdnConvPrefillOut(
        self: *const GdnKernelLib,
        enc: *ComputeEncoder,
        qkv_in: BufferSlice,
        conv_w: BufferSlice,
        conv_state_in: BufferSlice,
        conv_state_out: BufferSlice,
        qkv_out: BufferSlice,
        seq_len: usize,
        conv_dim: usize,
        kernel_size: usize,
    ) MetalError!void {
        if (seq_len == 0 or conv_dim == 0) return;
        if (kernel_size == 0 or kernel_size > 8) return error.InvalidThreadgroupSize;
        const params = GdnConvParams{
            .seq_len = try checkedU32(seq_len),
            .conv_dim = try checkedU32(conv_dim),
            .kernel_size = try checkedU32(kernel_size),
        };
        const max_tg: u64 = @min(@as(u64, 256), self.gdn_conv1d_silu_out_f32.max_total_threads_per_threadgroup);
        const tg_x: u64 = @min(@as(u64, @intCast(conv_dim)), max_tg);
        try enc.dispatchThreads(
            &self.gdn_conv1d_silu_out_f32,
            .{ @intCast(conv_dim), 1, 1 },
            .{ tg_x, 1, 1 },
            &.{ qkv_in.binding(0), conv_w.binding(1), conv_state_in.binding(2), conv_state_out.binding(3), qkv_out.binding(4) },
            &.{BytesBinding.fromValue(GdnConvParams, &params, 5)},
        );
    }

    /// Single-token Gated DeltaNet recurrence + L2-norm Q/K + gated RMSNorm (`silu(z)`).
    pub fn encodeGdnStep(
        self: *const GdnKernelLib,
        enc: *ComputeEncoder,
        qkv_conv: BufferSlice,
        z_in: BufferSlice,
        a_in: BufferSlice,
        b_in: BufferSlice,
        a_log: BufferSlice,
        dt_bias: BufferSlice,
        norm_w: BufferSlice,
        state: BufferSlice,
        out: BufferSlice,
        num_k_heads: usize,
        num_v_heads: usize,
        key_head_dim: usize,
        val_head_dim: usize,
        norm_eps: f32,
    ) MetalError!void {
        return self.encodeGdnPrefillWithGate(
            enc,
            qkv_conv,
            z_in,
            a_in,
            b_in,
            a_log,
            dt_bias,
            norm_w,
            state,
            out,
            1,
            num_k_heads,
            num_v_heads,
            key_head_dim,
            val_head_dim,
            norm_eps,
            false,
            0,
        );
    }

    /// Multi-token Gated DeltaNet prefill (auto-routes `seq_len == 1`, small-M `2..16` hd128,
    /// chunked WY-transform when `use_wy_prefill && d_k <= 128 && d_v <= 128`, or exact recurrent).
    pub fn encodeGdnPrefill(
        self: *const GdnKernelLib,
        enc: *ComputeEncoder,
        qkv_conv: BufferSlice,
        z_in: BufferSlice,
        a_in: BufferSlice,
        b_in: BufferSlice,
        a_log: BufferSlice,
        dt_bias: BufferSlice,
        norm_w: BufferSlice,
        state: BufferSlice,
        out: BufferSlice,
        seq_len: usize,
        num_k_heads: usize,
        num_v_heads: usize,
        key_head_dim: usize,
        val_head_dim: usize,
        norm_eps: f32,
        use_wy_prefill: bool,
    ) MetalError!void {
        return self.encodeGdnPrefillWithGate(
            enc,
            qkv_conv,
            z_in,
            a_in,
            b_in,
            a_log,
            dt_bias,
            norm_w,
            state,
            out,
            seq_len,
            num_k_heads,
            num_v_heads,
            key_head_dim,
            val_head_dim,
            norm_eps,
            use_wy_prefill,
            0,
        );
    }

    /// Multi-token Gated DeltaNet prefill / step with configurable gate mode (`0 = silu`, `1 = sigmoid`).
    pub fn encodeGdnPrefillWithGate(
        self: *const GdnKernelLib,
        enc: *ComputeEncoder,
        qkv_conv: BufferSlice,
        z_in: BufferSlice,
        a_in: BufferSlice,
        b_in: BufferSlice,
        a_log: BufferSlice,
        dt_bias: BufferSlice,
        norm_w: BufferSlice,
        state: BufferSlice,
        out: BufferSlice,
        seq_len: usize,
        num_k_heads: usize,
        num_v_heads: usize,
        key_head_dim: usize,
        val_head_dim: usize,
        norm_eps: f32,
        use_wy_prefill: bool,
        gate_mode: u32,
    ) MetalError!void {
        if (seq_len == 0) return;
        if (num_k_heads == 0 or num_v_heads == 0 or key_head_dim == 0 or val_head_dim == 0 or (num_v_heads % num_k_heads) != 0) {
            return error.InvalidThreadgroupSize;
        }
        const q_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(key_head_dim)));
        const params = GdnStepParams{
            .seq_len = try checkedU32(seq_len),
            .num_k_heads = try checkedU32(num_k_heads),
            .num_v_heads = try checkedU32(num_v_heads),
            .key_head_dim = try checkedU32(key_head_dim),
            .val_head_dim = try checkedU32(val_head_dim),
            .eps = 1e-6,
            .norm_eps = norm_eps,
            .q_scale = q_scale,
            .gate_mode = gate_mode,
        };
        const use_hd128_fast = (seq_len == 1 and key_head_dim == 128 and val_head_dim == 128);
        if (seq_len >= 2 and seq_len <= 16 and key_head_dim == 128 and val_head_dim == 128) {
            try enc.dispatchThreadgroups(
                &self.gdn_verify_pingpong_hd128_f32,
                .{ @intCast(num_v_heads), 1, 1 },
                .{ 512, 1, 1 },
                &.{
                    qkv_conv.binding(0),
                    z_in.binding(1),
                    a_in.binding(2),
                    b_in.binding(3),
                    a_log.binding(4),
                    dt_bias.binding(5),
                    norm_w.binding(6),
                    state.binding(7),
                    state.binding(8),
                    out.binding(9),
                },
                &.{BytesBinding.fromValue(GdnStepParams, &params, 10)},
            );
            return;
        }
        const pipe: *const Pipeline = if (use_hd128_fast)
            &self.gdn_step_hd128_f32
        else if (seq_len == 1)
            &self.gdn_step_f32
        else if (use_wy_prefill and key_head_dim <= 128 and val_head_dim <= 128)
            &self.gdn_prefill_wy_f32
        else
            &self.gdn_prefill_f32;
        const tg_threads: u64 = if (use_hd128_fast) 512 else 128;

        try enc.dispatchThreadgroups(
            pipe,
            .{ @intCast(num_v_heads), 1, 1 },
            .{ tg_threads, 1, 1 },
            &.{
                qkv_conv.binding(0),
                z_in.binding(1),
                a_in.binding(2),
                b_in.binding(3),
                a_log.binding(4),
                dt_bias.binding(5),
                norm_w.binding(6),
                state.binding(7),
                out.binding(8),
            },
            &.{BytesBinding.fromValue(GdnStepParams, &params, 9)},
        );
    }

    /// Phase VII (G5.2): WY-64 chunked GDN prefill (`d_k == 128`, `d_v == 128`, TG=256).
    pub fn encodeGdnPrefillWy64Hd128(
        self: *const GdnKernelLib,
        enc: *ComputeEncoder,
        qkv_conv: BufferSlice,
        z_in: BufferSlice,
        a_in: BufferSlice,
        b_in: BufferSlice,
        a_log: BufferSlice,
        dt_bias: BufferSlice,
        norm_w: BufferSlice,
        state: BufferSlice,
        out: BufferSlice,
        seq_len: usize,
        num_k_heads: usize,
        num_v_heads: usize,
        norm_eps: f32,
    ) MetalError!void {
        if (seq_len == 0) return;
        if (num_k_heads == 0 or num_v_heads == 0 or (num_v_heads % num_k_heads) != 0) {
            return error.InvalidThreadgroupSize;
        }
        const q_scale: f32 = 1.0 / @sqrt(@as(f32, 128.0));
        const params = GdnStepParams{
            .seq_len = try checkedU32(seq_len),
            .num_k_heads = try checkedU32(num_k_heads),
            .num_v_heads = try checkedU32(num_v_heads),
            .key_head_dim = 128,
            .val_head_dim = 128,
            .eps = 1e-6,
            .norm_eps = norm_eps,
            .q_scale = q_scale,
            .gate_mode = 0,
        };
        try enc.dispatchThreadgroups(
            &self.gdn_prefill_wy64_hd128_f32,
            .{ @intCast(num_v_heads), 1, 1 },
            .{ 256, 1, 1 },
            &.{
                qkv_conv.binding(0),
                z_in.binding(1),
                a_in.binding(2),
                b_in.binding(3),
                a_log.binding(4),
                dt_bias.binding(5),
                norm_w.binding(6),
                state.binding(7),
                out.binding(8),
            },
            &.{BytesBinding.fromValue(GdnStepParams, &params, 9)},
        );
    }

    /// Non-mutating ping-pong GDN prefill/verify writing updated state into `state_out`.
    pub fn encodeGdnPrefillPingPong(
        self: *const GdnKernelLib,
        enc: *ComputeEncoder,
        qkv_conv: BufferSlice,
        z_in: BufferSlice,
        a_in: BufferSlice,
        b_in: BufferSlice,
        a_log: BufferSlice,
        dt_bias: BufferSlice,
        norm_w: BufferSlice,
        state_in: BufferSlice,
        state_out: BufferSlice,
        out: BufferSlice,
        seq_len: usize,
        num_k_heads: usize,
        num_v_heads: usize,
        key_head_dim: usize,
        val_head_dim: usize,
        norm_eps: f32,
    ) MetalError!void {
        if (seq_len == 0) return;
        if (key_head_dim > 128 or val_head_dim > 128 or num_k_heads == 0 or num_v_heads == 0 or (num_v_heads % num_k_heads) != 0) {
            return error.InvalidThreadgroupSize;
        }
        const q_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(key_head_dim)));
        const params = GdnStepParams{
            .seq_len = try checkedU32(seq_len),
            .num_k_heads = try checkedU32(num_k_heads),
            .num_v_heads = try checkedU32(num_v_heads),
            .key_head_dim = try checkedU32(key_head_dim),
            .val_head_dim = try checkedU32(val_head_dim),
            .eps = 1e-6,
            .norm_eps = norm_eps,
            .q_scale = q_scale,
        };
        const use_fast_single_read = (seq_len <= 16 and key_head_dim == 128 and val_head_dim == 128);
        const pipe: *const Pipeline = if (use_fast_single_read)
            &self.gdn_verify_pingpong_hd128_f32
        else
            &self.gdn_prefill_wy_pingpong_f32;
        const tg_threads: u64 = if (use_fast_single_read) 512 else 128;
        try enc.dispatchThreadgroups(
            pipe,
            .{ @intCast(num_v_heads), 1, 1 },
            .{ tg_threads, 1, 1 },
            &.{
                qkv_conv.binding(0),
                z_in.binding(1),
                a_in.binding(2),
                b_in.binding(3),
                a_log.binding(4),
                dt_bias.binding(5),
                norm_w.binding(6),
                state_in.binding(7),
                state_out.binding(8),
                out.binding(9),
            },
            &.{BytesBinding.fromValue(GdnStepParams, &params, 10)},
        );
    }

    /// State-only GDN replay over `seq_len` accepted tokens (speculative rollback / commit).
    pub fn encodeGdnReplayState(
        self: *const GdnKernelLib,
        enc: *ComputeEncoder,
        qkv_conv: BufferSlice,
        a_in: BufferSlice,
        b_in: BufferSlice,
        a_log: BufferSlice,
        dt_bias: BufferSlice,
        state: BufferSlice,
        seq_len: usize,
        num_k_heads: usize,
        num_v_heads: usize,
        key_head_dim: usize,
        val_head_dim: usize,
        norm_eps: f32,
    ) MetalError!void {
        if (seq_len == 0) return;
        if (num_k_heads == 0 or num_v_heads == 0 or key_head_dim == 0 or val_head_dim == 0 or (num_v_heads % num_k_heads) != 0) {
            return error.InvalidThreadgroupSize;
        }
        const params = GdnStepParams{
            .seq_len = try checkedU32(seq_len),
            .num_k_heads = try checkedU32(num_k_heads),
            .num_v_heads = try checkedU32(num_v_heads),
            .key_head_dim = try checkedU32(key_head_dim),
            .val_head_dim = try checkedU32(val_head_dim),
            .eps = 1e-6,
            .norm_eps = norm_eps,
            .q_scale = 1.0,
        };
        if (key_head_dim == 128 and val_head_dim == 128 and seq_len <= 8) {
            try enc.dispatchThreadgroups(
                &self.gdn_replay_direct_hd128_f32,
                .{ 4, @intCast(num_v_heads), 1 },
                .{ 128, 1, 1 },
                &.{
                    qkv_conv.binding(0),
                    a_in.binding(1),
                    b_in.binding(2),
                    a_log.binding(3),
                    dt_bias.binding(4),
                    state.binding(5),
                },
                &.{BytesBinding.fromValue(GdnStepParams, &params, 6)},
            );
            return;
        }
        const pipe: *const Pipeline = if (key_head_dim == 128 and val_head_dim == 128)
            &self.gdn_replay_wy_hd128_f32
        else
            &self.gdn_replay_state_f32;
        try enc.dispatchThreadgroups(
            pipe,
            .{ @intCast(num_v_heads), 1, 1 },
            .{ 128, 1, 1 },
            &.{
                qkv_conv.binding(0),
                a_in.binding(1),
                b_in.binding(2),
                a_log.binding(3),
                dt_bias.binding(4),
                state.binding(5),
            },
            &.{BytesBinding.fromValue(GdnStepParams, &params, 6)},
        );
    }

    /// Fused Full-Attention Q preparation: optional split `[Q, Gate]` from `q_src` + Q-RMSNorm + partial RoPE (`head_dim <= 256`).
    pub fn encodeFullQPrep(
        self: *const GdnKernelLib,
        enc: *ComputeEncoder,
        q_src: BufferSlice,
        q_norm_w: BufferSlice,
        q_out: BufferSlice,
        gate_out: BufferSlice,
        seq_len: usize,
        n_heads: usize,
        head_dim: usize,
        rotary_dim: usize,
        pos_offset: usize,
        attn_output_gate: bool,
        eps: f32,
        rope_theta: f32,
    ) MetalError!void {
        return self.encodeFullQPrepYarn(
            enc,
            q_src,
            q_norm_w,
            q_out,
            gate_out,
            seq_len,
            n_heads,
            head_dim,
            rotary_dim,
            pos_offset,
            attn_output_gate,
            eps,
            rope_theta,
            1.0,
            262144,
            32.0,
            1.0,
        );
    }

    /// Fused Full-Attention Q preparation with YaRN scaling (`head_dim <= 256`).
    pub fn encodeFullQPrepYarn(
        self: *const GdnKernelLib,
        enc: *ComputeEncoder,
        q_src: BufferSlice,
        q_norm_w: BufferSlice,
        q_out: BufferSlice,
        gate_out: BufferSlice,
        seq_len: usize,
        n_heads: usize,
        head_dim: usize,
        rotary_dim: usize,
        pos_offset: usize,
        attn_output_gate: bool,
        eps: f32,
        rope_theta: f32,
        yarn_factor: f32,
        yarn_orig_max_pos: usize,
        yarn_beta_fast: f32,
        yarn_beta_slow: f32,
    ) MetalError!void {
        if (seq_len == 0 or n_heads == 0) return;
        if (head_dim == 0 or head_dim > 256 or rotary_dim > head_dim or (rotary_dim % 2) != 0) {
            return error.InvalidThreadgroupSize;
        }
        const lt = splitLogTheta(rope_theta);
        const params = FullQPrepParams{
            .seq_len = try checkedU32(seq_len),
            .n_heads = try checkedU32(n_heads),
            .head_dim = try checkedU32(head_dim),
            .rotary_dim = try checkedU32(rotary_dim),
            .pos_offset = try checkedU32(pos_offset),
            .attn_output_gate = if (attn_output_gate) 1 else 0,
            .eps = eps,
            .rope_theta = rope_theta,
            .yarn_factor = yarn_factor,
            .yarn_orig_max_pos = try checkedU32(yarn_orig_max_pos),
            .yarn_beta_fast = yarn_beta_fast,
            .yarn_beta_slow = yarn_beta_slow,
            .log_theta_hi = lt.hi,
            .log_theta_lo = lt.lo,
        };
        try enc.dispatchThreadgroups(
            &self.full_q_prep_f32,
            .{ @intCast(n_heads), @intCast(seq_len), 1 },
            .{ 32, 1, 1 },
            &.{ q_src.binding(0), q_norm_w.binding(1), q_out.binding(2), gate_out.binding(3) },
            &.{BytesBinding.fromValue(FullQPrepParams, &params, 4)},
        );
    }

    /// Fused Full-Attention KV preparation: K-RMSNorm + partial RoPE + symmetric INT8 K/V append
    /// into head-major `[n_kv_heads, max_seq, head_dim]` cache (`head_dim <= 256`).
    /// Note: for PHOTON token-major `[max_seq, n_kv_heads, head_dim]` caches, use
    /// `PhotonKernelLib.encodeRmsNorm` + `PhotonKernelLib.encodeRopeQkKvAppendPartial` / `encodeRopeQkKvAppendI8Partial`.
    pub fn encodeFullKvPrep(
        self: *const GdnKernelLib,
        enc: *ComputeEncoder,
        k_in: BufferSlice,
        v_in: BufferSlice,
        k_norm_w: BufferSlice,
        k_fine: BufferSlice,
        v_fine: BufferSlice,
        k_scales: BufferSlice,
        v_scales: BufferSlice,
        seq_len: usize,
        n_kv_heads: usize,
        head_dim: usize,
        rotary_dim: usize,
        pos_offset: usize,
        rope_pos_offset: usize,
        max_seq: usize,
        eps: f32,
        rope_theta: f32,
    ) MetalError!void {
        return self.encodeFullKvPrepYarn(
            enc,
            k_in,
            v_in,
            k_norm_w,
            k_fine,
            v_fine,
            k_scales,
            v_scales,
            seq_len,
            n_kv_heads,
            head_dim,
            rotary_dim,
            pos_offset,
            rope_pos_offset,
            max_seq,
            eps,
            rope_theta,
            1.0,
            262144,
            32.0,
            1.0,
        );
    }

    /// Fused Full-Attention KV preparation with YaRN scaling (head-major `[n_kv_heads, max_seq, head_dim]`, `head_dim <= 256`).
    pub fn encodeFullKvPrepYarn(
        self: *const GdnKernelLib,
        enc: *ComputeEncoder,
        k_in: BufferSlice,
        v_in: BufferSlice,
        k_norm_w: BufferSlice,
        k_fine: BufferSlice,
        v_fine: BufferSlice,
        k_scales: BufferSlice,
        v_scales: BufferSlice,
        seq_len: usize,
        n_kv_heads: usize,
        head_dim: usize,
        rotary_dim: usize,
        pos_offset: usize,
        rope_pos_offset: usize,
        max_seq: usize,
        eps: f32,
        rope_theta: f32,
        yarn_factor: f32,
        yarn_orig_max_pos: usize,
        yarn_beta_fast: f32,
        yarn_beta_slow: f32,
    ) MetalError!void {
        if (seq_len == 0 or n_kv_heads == 0) return;
        if (head_dim == 0 or head_dim > 256 or rotary_dim > head_dim or (rotary_dim % 2) != 0) {
            return error.InvalidThreadgroupSize;
        }
        const lt = splitLogTheta(rope_theta);
        const params = FullKvPrepParams{
            .seq_len = try checkedU32(seq_len),
            .n_kv_heads = try checkedU32(n_kv_heads),
            .head_dim = try checkedU32(head_dim),
            .rotary_dim = try checkedU32(rotary_dim),
            .pos_offset = try checkedU32(pos_offset),
            .rope_pos_offset = try checkedU32(rope_pos_offset),
            .max_seq = try checkedU32(max_seq),
            .eps = eps,
            .rope_theta = rope_theta,
            .yarn_factor = yarn_factor,
            .yarn_orig_max_pos = try checkedU32(yarn_orig_max_pos),
            .yarn_beta_fast = yarn_beta_fast,
            .yarn_beta_slow = yarn_beta_slow,
            .log_theta_hi = lt.hi,
            .log_theta_lo = lt.lo,
        };
        try enc.dispatchThreadgroups(
            &self.full_kv_prep_i8,
            .{ @intCast(n_kv_heads), @intCast(seq_len), 1 },
            .{ 32, 1, 1 },
            &.{ k_in.binding(0), v_in.binding(1), k_norm_w.binding(2), k_fine.binding(3), v_fine.binding(4), k_scales.binding(5), v_scales.binding(6) },
            &.{BytesBinding.fromValue(FullKvPrepParams, &params, 7)},
        );
    }

    /// Partial RoPE in-place on `[0..rotary_dim)` inside `[seq_len, n_heads, head_dim]` at `pos_offset`.
    pub fn encodePartialRopeInPlace(
        self: *const GdnKernelLib,
        enc: *ComputeEncoder,
        data: BufferSlice,
        seq_len: usize,
        n_heads: usize,
        head_dim: usize,
        rotary_dim: usize,
        pos_offset: usize,
        rope_theta: f32,
    ) MetalError!void {
        return self.encodePartialRopeYarnInPlace(enc, data, seq_len, n_heads, head_dim, rotary_dim, pos_offset, rope_theta, 1.0, 262144, 32.0, 1.0);
    }

    /// Partial RoPE in-place with optional YaRN scaling.
    pub fn encodePartialRopeYarnInPlace(
        self: *const GdnKernelLib,
        enc: *ComputeEncoder,
        data: BufferSlice,
        seq_len: usize,
        n_heads: usize,
        head_dim: usize,
        rotary_dim: usize,
        pos_offset: usize,
        rope_theta: f32,
        yarn_factor: f32,
        yarn_orig_max_pos: usize,
        yarn_beta_fast: f32,
        yarn_beta_slow: f32,
    ) MetalError!void {
        if (seq_len == 0 or rotary_dim == 0) return;
        if (n_heads == 0 or head_dim == 0 or rotary_dim > head_dim or (rotary_dim % 2) != 0) {
            return error.InvalidThreadgroupSize;
        }
        const lt = splitLogTheta(rope_theta);
        const params = PartialRopeParams{
            .seq_len = try checkedU32(seq_len),
            .n_heads = try checkedU32(n_heads),
            .head_dim = try checkedU32(head_dim),
            .rotary_dim = try checkedU32(rotary_dim),
            .pos_offset = try checkedU32(pos_offset),
            .rope_theta = rope_theta,
            .yarn_factor = yarn_factor,
            .yarn_orig_max_pos = try checkedU32(yarn_orig_max_pos),
            .yarn_beta_fast = yarn_beta_fast,
            .yarn_beta_slow = yarn_beta_slow,
            .log_theta_hi = lt.hi,
            .log_theta_lo = lt.lo,
        };
        const half_rot: u64 = @intCast(rotary_dim / 2);
        const tg_x: u64 = @min(half_rot, @as(u64, 64));
        const tg_y: u64 = @min(@as(u64, @intCast(n_heads)), @as(u64, 4));
        try enc.dispatchThreads(
            &self.rope_partial_f32,
            .{ half_rot, @intCast(n_heads), @intCast(seq_len) },
            .{ tg_x, tg_y, 1 },
            &.{data.binding(0)},
            &.{BytesBinding.fromValue(PartialRopeParams, &params, 1)},
        );
    }

    /// Partial RoPE in-place for chunked ephemeral prefixes (`pos = (start_chunk_idx + chunk) * chunk_size + r`).
    pub fn encodePartialRopeChunkedPrefixInPlace(
        self: *const GdnKernelLib,
        enc: *ComputeEncoder,
        data: BufferSlice,
        num_chunks: usize,
        prefix_len: usize,
        chunk_size: usize,
        n_heads: usize,
        head_dim: usize,
        rotary_dim: usize,
        start_chunk_idx: usize,
        rope_theta: f32,
    ) MetalError!void {
        if (num_chunks == 0 or prefix_len == 0 or rotary_dim == 0) return;
        if (n_heads == 0 or head_dim == 0 or rotary_dim > head_dim or (rotary_dim % 2) != 0) {
            return error.InvalidThreadgroupSize;
        }
        const params = PartialRopeChunkedPrefixParams{
            .num_chunks = try checkedU32(num_chunks),
            .prefix_len = try checkedU32(prefix_len),
            .chunk_size = try checkedU32(chunk_size),
            .n_heads = try checkedU32(n_heads),
            .head_dim = try checkedU32(head_dim),
            .rotary_dim = try checkedU32(rotary_dim),
            .start_chunk_idx = try checkedU32(start_chunk_idx),
            .rope_theta = rope_theta,
        };
        const half_rot: u64 = @intCast(rotary_dim / 2);
        const total_rows: u64 = @intCast(num_chunks * prefix_len);
        const tg_x: u64 = @min(half_rot, @as(u64, 64));
        const tg_y: u64 = @min(@as(u64, @intCast(n_heads)), @as(u64, 4));
        try enc.dispatchThreads(
            &self.rope_partial_chunked_prefix_f32,
            .{ half_rot, @intCast(n_heads), total_rows },
            .{ tg_x, tg_y, 1 },
            &.{data.binding(0)},
            &.{BytesBinding.fromValue(PartialRopeChunkedPrefixParams, &params, 1)},
        );
    }

    /// Splits interleaved per-head `[Q_h(head_dim), Gate_h(head_dim)]` into separate `q_out` and `gate_out`.
    pub fn encodeSplitQGate(
        self: *const GdnKernelLib,
        enc: *ComputeEncoder,
        q_gate: BufferSlice,
        q_out: BufferSlice,
        gate_out: BufferSlice,
        seq_len: usize,
        n_heads: usize,
        head_dim: usize,
    ) MetalError!void {
        if (seq_len == 0) return;
        if (n_heads == 0 or head_dim == 0) return error.InvalidThreadgroupSize;
        const params = SplitQGateParams{
            .seq_len = try checkedU32(seq_len),
            .n_heads = try checkedU32(n_heads),
            .head_dim = try checkedU32(head_dim),
        };
        const tg_x: u64 = @min(@as(u64, @intCast(head_dim)), @as(u64, 64));
        const tg_y: u64 = @min(@as(u64, @intCast(n_heads)), @as(u64, 4));
        try enc.dispatchThreads(
            &self.split_q_gate_f32,
            .{ @intCast(head_dim), @intCast(n_heads), @intCast(seq_len) },
            .{ tg_x, tg_y, 1 },
            &.{ q_gate.binding(0), q_out.binding(1), gate_out.binding(2) },
            &.{BytesBinding.fromValue(SplitQGateParams, &params, 3)},
        );
    }

    /// In-place attention output gate: `attn_out[i] *= sigmoid(gate[i])`.
    pub fn encodeAttnOutputGate(
        self: *const GdnKernelLib,
        enc: *ComputeEncoder,
        attn_out: BufferSlice,
        gate: BufferSlice,
        count: usize,
    ) MetalError!void {
        if (count == 0) return;
        const params = GateElemParams{ .count = try checkedU32(count) };
        const max_tg: u64 = @min(@as(u64, 256), self.apply_sigmoid_gate_f32.max_total_threads_per_threadgroup);
        const tg_x: u64 = @min(@as(u64, @intCast(count)), max_tg);
        try enc.dispatchThreads(
            &self.apply_sigmoid_gate_f32,
            .{ @intCast(count), 1, 1 },
            .{ tg_x, 1, 1 },
            &.{ attn_out.binding(0), gate.binding(1) },
            &.{BytesBinding.fromValue(GateElemParams, &params, 2)},
        );
    }

    /// Fused attention output gate writing FP16: `out_f16[i] = half(attn_out[i] * sigmoid(gate[i]))`.
    pub fn encodeAttnOutputGateToF16(
        self: *const GdnKernelLib,
        enc: *ComputeEncoder,
        attn_out: BufferSlice,
        gate: BufferSlice,
        out_f16: BufferSlice,
        count: usize,
    ) MetalError!void {
        if (count == 0) return;
        const params = GateElemParams{ .count = try checkedU32(count) };
        const max_tg: u64 = @min(@as(u64, 256), self.apply_sigmoid_gate_to_f16.max_total_threads_per_threadgroup);
        const tg_x: u64 = @min(@as(u64, @intCast(count)), max_tg);
        try enc.dispatchThreads(
            &self.apply_sigmoid_gate_to_f16,
            .{ @intCast(count), 1, 1 },
            .{ tg_x, 1, 1 },
            &.{ attn_out.binding(0), gate.binding(1), out_f16.binding(2) },
            &.{BytesBinding.fromValue(GateElemParams, &params, 3)},
        );
    }

    /// Multi-chunk split-region SWA prefill supporting `head_dim <= 256`.
    pub fn encodeSwaPrefill(
        self: *const GdnKernelLib,
        enc: *ComputeEncoder,
        q: BufferSlice,
        k_pref: BufferSlice,
        v_pref: BufferSlice,
        k_ring: BufferSlice,
        v_ring: BufferSlice,
        k_cur: BufferSlice,
        v_cur: BufferSlice,
        out: BufferSlice,
        q_len: usize,
        prefix_len: usize,
        chunk_size: usize,
        swa_window: usize,
        start_tok_pos: usize,
        ring_cap: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
    ) MetalError!void {
        if (q_len == 0) return;
        if (n_heads == 0 or n_kv_heads == 0 or head_dim == 0 or head_dim > 256 or chunk_size == 0 or ring_cap == 0 or (n_heads % n_kv_heads) != 0) {
            return error.InvalidThreadgroupSize;
        }
        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim)));
        const params = SwaPrefillParams{
            .q_len = try checkedU32(q_len),
            .prefix_len = try checkedU32(prefix_len),
            .chunk_size = try checkedU32(chunk_size),
            .swa_window = try checkedU32(swa_window),
            .start_tok_pos = try checkedU32(start_tok_pos),
            .ring_cap = try checkedU32(ring_cap),
            .n_heads = try checkedU32(n_heads),
            .n_kv_heads = try checkedU32(n_kv_heads),
            .head_dim = try checkedU32(head_dim),
            .scale = scale,
        };
        try enc.dispatchThreadgroups(
            &self.swa_prefill_f32,
            .{ @intCast(n_heads), @intCast(q_len), 1 },
            .{ 128, 1, 1 },
            &.{
                q.binding(0),
                k_pref.binding(1),
                v_pref.binding(2),
                k_ring.binding(3),
                v_ring.binding(4),
                k_cur.binding(5),
                v_cur.binding(6),
                out.binding(7),
            },
            &.{BytesBinding.fromValue(SwaPrefillParams, &params, 8)},
        );
    }

    /// Tiled `simdgroup_float8x8` FlashAttention-2 causal SDPA prefill for FP32 KV (`head_dim <= 256`).
    pub fn encodeCausalSdpaPrefillHd256(
        self: *const GdnKernelLib,
        enc: *ComputeEncoder,
        q: BufferSlice,
        k_cache: BufferSlice,
        v_cache: BufferSlice,
        out: BufferSlice,
        q_len: usize,
        kv_len: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        q_pos_offset: usize,
    ) MetalError!void {
        if (q_len == 0) return;
        if (kv_len == 0 or n_heads == 0 or n_kv_heads == 0 or head_dim == 0 or head_dim > 256 or (n_heads % n_kv_heads) != 0) {
            return error.InvalidThreadgroupSize;
        }
        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim)));
        const params = SdpaPrefillHd256Params{
            .q_len = try checkedU32(q_len),
            .kv_len = try checkedU32(kv_len),
            .n_heads = try checkedU32(n_heads),
            .n_kv_heads = try checkedU32(n_kv_heads),
            .head_dim = try checkedU32(head_dim),
            .q_pos_offset = try checkedU32(q_pos_offset),
            .scale = scale,
        };
        const q_blocks: u64 = (@as(u64, @intCast(q_len)) + 15) / 16;
        try enc.dispatchThreadgroups(
            &self.causal_sdpa_prefill_hd256_f32,
            .{ @intCast(n_heads), q_blocks, 1 },
            .{ 128, 1, 1 },
            &.{ q.binding(0), k_cache.binding(1), v_cache.binding(2), out.binding(3) },
            &.{BytesBinding.fromValue(SdpaPrefillHd256Params, &params, 4)},
        );
    }

    /// Tiled `simdgroup_float8x8` FlashAttention-2 causal SDPA prefill for INT8 KV (`head_dim <= 256`).
    pub fn encodeCausalSdpaPrefillKvI8Hd256(
        self: *const GdnKernelLib,
        enc: *ComputeEncoder,
        q: BufferSlice,
        k_cache_i8: BufferSlice,
        v_cache_i8: BufferSlice,
        k_scales: BufferSlice,
        v_scales: BufferSlice,
        out: BufferSlice,
        q_len: usize,
        kv_len: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        q_pos_offset: usize,
    ) MetalError!void {
        if (q_len == 0) return;
        if (kv_len == 0 or n_heads == 0 or n_kv_heads == 0 or head_dim == 0 or head_dim > 256 or (n_heads % n_kv_heads) != 0) {
            return error.InvalidThreadgroupSize;
        }
        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim)));
        const params = SdpaPrefillHd256Params{
            .q_len = try checkedU32(q_len),
            .kv_len = try checkedU32(kv_len),
            .n_heads = try checkedU32(n_heads),
            .n_kv_heads = try checkedU32(n_kv_heads),
            .head_dim = try checkedU32(head_dim),
            .q_pos_offset = try checkedU32(q_pos_offset),
            .scale = scale,
        };
        const q_blocks: u64 = (@as(u64, @intCast(q_len)) + 15) / 16;
        try enc.dispatchThreadgroups(
            &self.causal_sdpa_prefill_kvi8_hd256_f32,
            .{ @intCast(n_heads), q_blocks, 1 },
            .{ 128, 1, 1 },
            &.{
                q.binding(0),
                k_cache_i8.binding(1),
                v_cache_i8.binding(2),
                k_scales.binding(3),
                v_scales.binding(4),
                out.binding(5),
            },
            &.{BytesBinding.fromValue(SdpaPrefillHd256Params, &params, 6)},
        );
    }
};
