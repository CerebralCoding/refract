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

comptime {
    std.debug.assert(@sizeOf(TrainMatmulParams) == 16);
    std.debug.assert(@sizeOf(BiasGradParams) == 16);
    std.debug.assert(@sizeOf(TrainRmsNormParams) == 16);
    std.debug.assert(@sizeOf(TrainElemParams) == 8);
    std.debug.assert(@sizeOf(BatchedRopeParams) == 32);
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
        };
    }

    pub fn deinit(self: *TrainKernelLib) void {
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
            &.{ x.binding(0), inv_rms_buf.binding(1), dy.binding(2), dw.binding(3) },
            &.{BytesBinding.fromValue(TrainRmsNormParams, &dw_params, 4)},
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
};
