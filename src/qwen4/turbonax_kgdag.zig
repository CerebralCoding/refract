// SPDX-License-Identifier: Apache-2.0
//! Composable KGDAG & Kernel-Group Runtime Adapter for Refract (`davidtai/turbonax` + `refract_ple`).
//!
//! Bridges Refract's native Metal 4 `ComputeEncoder` and `BufferSlice` directly to Quicksilver's
//! KGDAG / `op_contract` / `PipelineCache` / `ReplayGraph` runtime — ZERO hand-written per-kernel
//! wrappers, ZERO manual Metal buffer slot numbers, ZERO manual grid/TG recomputation, and
//! `rt_jit == 0` via build-time AOT `turbonax_fused.metallib` precompiled registration.
//!
//! Supported KGDAG kernel groups:
//! - `turbonax_nax_int8`   (HINT2 / HINT3–HINT6 unpack, 2D trunk GEMV, unified MoE decode/verify, Hybrid/Coop prompt MoE, HINT8 GEMV)
//! - `turbonax_dense_int8` (NAX INT8 / BF16 prefill GEMM)
//! - `turbonax_hc`         (PLE Hyper-Connection Layer-2 & unified HC L1/L2)
//! - `turbonax_gdn`        (Gated DeltaNet decode/verify & rotation/alpha-beta prep)
//! - `turbonax_qsa`        (Unified dense SDPA, QK norm+RoPE, sparse QSA select/merge)
//! - `turbonax_quant`      (FWHT H=256 rotation & block-256 symmetric INT8 quantizers)
//! - `refract_ple`         (NGRAM-HINT4 zero-copy UMA PLE n-gram table gather)

const std = @import("std");
const core = @import("../core/mod.zig");
const metal = @import("../metal/mod.zig");

pub const qs = @import("quicksilver");
pub const fusion = @import("quickgroup_fusion");
pub const nax_int8 = @import("turbonax_nax_int8");
pub const dense_int8 = @import("turbonax_dense_int8");
pub const qsa = @import("turbonax_qsa");
pub const gdn = @import("turbonax_gdn");
pub const hc = @import("turbonax_hc");
pub const quant = @import("turbonax_quant");
pub const pack = @import("turbonax_pack");
pub const dflash2 = @import("turbonax_dflash2");
pub const nax_bf16 = @import("turbonax_nax_bf16");
pub const gemm_gather = @import("turbonax_gemm_gather");
pub const attn = @import("turbonax_attn");
pub const refract_ple = @import("refract_ple");
pub const manifest = @import("turbonax_manifest");

const c_abi = metal.c_abi;
const Buffer = metal.Buffer;
const BufferSlice = metal.BufferSlice;
const ComputeEncoder = metal.ComputeEncoder;
const MetalError = core.MetalError;

/// Build-time AOT Metal 4.0 library compiled verbatim from upstream `davidtai/turbonax`
/// and `refract_ple` KGDAG shaders.
pub const TURBONAX_FUSED_METALLIB_BYTES: []const u8 = @embedFile("turbonax_fused_metallib");

pub const KgdagError = MetalError || qs.Error || qs.op_contract.Error ||
    nax_int8.DispatchError || dense_int8.common.DispatchError || hc.DispatchError ||
    gdn.DispatchError || qsa.prep.DispatchError || quant.DispatchError || refract_ple.DispatchError ||
    error{
        OccupancyFloorFailed,
        UnservedPromptWidth,
        UnsupportedBridgeCommand,
        InvalidShape,
    };

/// Zero-copy adapter from a Refract `metal.BufferSlice` to a Quicksilver `qs.Tensor`.
///
/// Both Refract's `RefractMetalBuffer` and Quicksilver's Metal buffer handle wrap the exact
/// same underlying `id<MTLBuffer>` on Apple Silicon's singleton `MTLDevice`, so no copies or
/// allocations occur. Callers must keep `slice.buffer` alive until the GPU command buffer completes.
pub fn tensorFromRefractSlice(
    slice: BufferSlice,
    dims: []const i32,
    dtype: qs.DType,
) KgdagError!qs.Tensor {
    const buf = slice.buffer;
    const raw = buf.handle orelse return error.InvalidBufferBinding;
    const off: usize = @intCast(slice.offset);
    const host_ptr: ?[*]u8 = if (buf.cpu_ptr) |p| p + off else null;
    const t = try qs.Tensor.initContiguous(raw, off, host_ptr, dims, dtype);
    const end = std.math.add(usize, off, t.nbytes()) catch return error.InvalidShape;
    if (end > @as(usize, @intCast(buf.logical_bytes))) return error.InvalidShape;
    return t;
}

/// Zero-copy adapter from a whole Refract `metal.Buffer` to a Quicksilver `qs.Tensor`.
pub fn tensorFromRefractBuffer(
    buf: *const Buffer,
    dims: []const i32,
    dtype: qs.DType,
) KgdagError!qs.Tensor {
    return tensorFromRefractSlice(BufferSlice.whole(buf), dims, dtype);
}

/// Replays a `qs.ReplayGraph` recorded by any upstream TurboNAX or Refract KGDAG kernel-group
/// dispatcher directly into Refract's open native Metal 4 `ComputeEncoder` (same `MTL4CommandBuffer`,
/// zero command-buffer split, zero manual slot indices, zero grid/TG recomputation).
pub fn replayGraphIntoRefractEncoder(
    graph: *const qs.ReplayGraph,
    refract_enc: *ComputeEncoder,
) MetalError!u32 {
    const n_cmds = graph.cmdCount();
    const bytes_pool = graph.bytesPoolSlice();
    var dispatched: u32 = 0;

    for (0..n_cmds) |ci| {
        const cmd = graph.cmdSummary(ci) orelse return error.CommandEncoderCreationFailed;
        if (cmd.tgmem_len != 0) return error.InvalidThreadgroupSize;
        if (cmd.barrier_before) {
            refract_enc.memoryBarrier();
        }

        var addrs: [31]c_abi.AddressBinding = undefined;
        var addr_count: usize = 0;
        var bytes_binds: [31]c_abi.BytesBinding = undefined;
        var bytes_count: usize = 0;

        const b_start: usize = cmd.binding_start;
        const b_end: usize = b_start + cmd.binding_count;
        for (b_start..b_end) |bi| {
            const sb = graph.bindingAt(bi) orelse return error.InvalidBufferBinding;
            switch (sb.kind) {
                .buffer => {
                    const buf_raw = sb.bind_buf orelse return error.InvalidBufferBinding;
                    const base_gpu_addr = c_abi.refract_metal_buffer_gpu_address(buf_raw);
                    if (base_gpu_addr == 0 or addr_count >= addrs.len) {
                        return error.InvalidBufferBinding;
                    }
                    addrs[addr_count] = .{
                        .gpu_address = base_gpu_addr + @as(u64, @intCast(sb.offset_or_len)),
                        .index = sb.slot,
                    };
                    addr_count += 1;
                },
                .inline_bytes => {
                    const pool_off: usize = sb.bytes_pool_off;
                    const len: usize = sb.offset_or_len;
                    if (len == 0 or pool_off > bytes_pool.len or len > bytes_pool.len - pool_off or bytes_count >= bytes_binds.len) {
                        return error.InvalidBufferBinding;
                    }
                    bytes_binds[bytes_count] = .{
                        .data = @ptrCast(bytes_pool[pool_off..].ptr),
                        .length = @intCast(len),
                        .index = sb.slot,
                    };
                    bytes_count += 1;
                },
                .patch_tensor => return error.InvalidBufferBinding,
            }
        }

        if (cmd.use_threadgroups) {
            c_abi.refract_metal_compute_dispatch_threadgroups_addr(
                refract_enc.handle,
                cmd.pso_raw,
                cmd.grid[0],
                cmd.grid[1],
                cmd.grid[2],
                cmd.tg[0],
                cmd.tg[1],
                cmd.tg[2],
                if (addr_count > 0) &addrs else null,
                addr_count,
                if (bytes_count > 0) &bytes_binds else null,
                bytes_count,
            );
        } else {
            c_abi.refract_metal_compute_dispatch_threads_addr(
                refract_enc.handle,
                cmd.pso_raw,
                cmd.grid[0],
                cmd.grid[1],
                cmd.grid[2],
                cmd.tg[0],
                cmd.tg[1],
                cmd.tg[2],
                if (addr_count > 0) &addrs else null,
                addr_count,
                if (bytes_count > 0) &bytes_binds else null,
                bytes_count,
            );
        }
        refract_enc.cmd.dispatch_count += 1;
        dispatched += 1;
    }

    return dispatched;
}

/// Owns Quicksilver's runtime `Context` (with `turbonax_fused.metallib` registered for `rt_jit == 0`)
/// and a reusable `ReplayGraph` bridge so Refract dispatches whole upstream `davidtai/turbonax` and
/// `refract_ple` KGDAG kernel groups directly into Refract's active Metal 4 `ComputeEncoder`.
pub const TurboNaxKgdagRuntime = struct {
    allocator: std.mem.Allocator,
    ctx: qs.Context,
    bridge_graph: qs.ReplayGraph,
    precompiled_registered: usize,

    pub fn init(allocator: std.mem.Allocator) KgdagError!TurboNaxKgdagRuntime {
        var ctx = try qs.Context.init(allocator);
        errdefer ctx.deinit();

        const lang_ver = qs.backend.effectiveMetalLangVer(ctx.dev.info.api_version);
        var entries: [manifest.precompiled_specs.len]qs.PrecompiledEntry = undefined;
        for (manifest.precompiled_specs, 0..) |spec, i| {
            entries[i] = qs.PrecompiledEntry.init(spec.source_sha256, lang_ver, spec.math_mode);
        }
        if (lang_ver != 0 and entries.len > 0) {
            try ctx.dev.registerPrecompiledLibrary(TURBONAX_FUSED_METALLIB_BYTES, &entries);
        }

        return .{
            .allocator = allocator,
            .ctx = ctx,
            .bridge_graph = qs.ReplayGraph.init(allocator),
            .precompiled_registered = entries.len,
        };
    }

    pub fn deinit(self: *TurboNaxKgdagRuntime) void {
        self.bridge_graph.deinit();
        self.ctx.deinit();
    }

    /// Snapshot runtime-compile (JIT) counter before invoking kernel groups (`rt_jit == 0` gate).
    pub fn markRuntimeCompiles(self: *const TurboNaxKgdagRuntime) qs.Device.RuntimeCompileMark {
        return self.ctx.dev.markRuntimeCompiles();
    }

    /// Total runtime-compiled (JIT) shader libraries observed process-wide since init.
    pub fn runtimeCompileCount(self: *const TurboNaxKgdagRuntime) u64 {
        return self.ctx.dev.runtimeCompileCount();
    }

    /// Prepares a fresh recording `qs.Encoder` attached to `self.bridge_graph`.
    /// Call any upstream TurboNAX or Refract KGDAG kernel-group dispatcher against the returned
    /// encoder, then flush into Refract's active Metal 4 `ComputeEncoder` via `flushIntoRefract`.
    pub fn beginBridgeEncoder(self: *TurboNaxKgdagRuntime) KgdagError!qs.Encoder {
        self.bridge_graph.clear();
        var enc: qs.Encoder = .{
            .vt = self.ctx.dev.vt,
            .raw = null,
        };
        try enc.attachRecorder(&self.bridge_graph);
        return enc;
    }

    /// Flushes all KGDAG dispatches captured in `self.bridge_graph` into Refract's active Metal 4
    /// `ComputeEncoder` (same `MTL4CommandBuffer`, zero command-buffer split).
    pub fn flushIntoRefract(self: *TurboNaxKgdagRuntime, refract_enc: *ComputeEncoder) MetalError!u32 {
        defer self.bridge_graph.clear();
        return replayGraphIntoRefractEncoder(&self.bridge_graph, refract_enc);
    }

    // ── 1. `turbonax_nax_int8` KGDAG kernel group ──────────────────────────────

    /// Dispatches upstream `turbonax_nax_int8.encodeHint4v2Unpack` (HINT2 / HINT3–HINT6 G16/G8 -> INT8)
    /// directly into Refract's active Metal 4 `ComputeEncoder`.
    pub fn encodeHintUnpackIntoRefract(
        self: *TurboNaxKgdagRuntime,
        refract_enc: *ComputeEncoder,
        spec: nax_int8.Hint4v2UnpackSpec,
    ) KgdagError!nax_int8.DispatchResult {
        var enc = try self.beginBridgeEncoder();
        const res = try nax_int8.encodeHint4v2Unpack(self.ctx.dev, &self.ctx.pipelines, &enc, spec);
        _ = try self.flushIntoRefract(refract_enc);
        return res;
    }

    /// Dispatches upstream `turbonax_nax_int8.encodeHintTrunkUnpack` (rank-2 HINT4–HINT6 -> INT8)
    /// directly into Refract's active Metal 4 `ComputeEncoder`.
    pub fn encodeHintTrunkUnpackIntoRefract(
        self: *TurboNaxKgdagRuntime,
        refract_enc: *ComputeEncoder,
        spec: nax_int8.Hint4v2UnpackSpec,
    ) KgdagError!nax_int8.DispatchResult {
        var enc = try self.beginBridgeEncoder();
        const res = try nax_int8.encodeHintTrunkUnpack(self.ctx.dev, &self.ctx.pipelines, &enc, spec);
        _ = try self.flushIntoRefract(refract_enc);
        return res;
    }

    /// Prewarms a specialized 2D trunk HINT4–HINT6 decode GEMV pipeline (`rt_jit == 0`) via
    /// upstream `turbonax_nax_int8.prewarmHintGemvFc`.
    pub fn prewarmHintGemvFc(
        self: *TurboNaxKgdagRuntime,
        fmt: nax_int8.HintPromptFormat,
        bm: u32,
        n_dim: u32,
        k_dim: u32,
        y_dtype: qs.DType,
    ) KgdagError!qs.Pipeline {
        return try nax_int8.prewarmHintGemvFc(self.ctx.dev, &self.ctx.pipelines, fmt, bm, n_dim, k_dim, y_dtype);
    }

    /// Dispatches upstream `turbonax_nax_int8.encodeHintGemvFc` (2D trunk HINT4–HINT6 GEMV with
    /// full `op_contract` + `FnConstants` verification) directly into Refract's `ComputeEncoder`.
    pub fn encodeHintGemvFcIntoRefract(
        self: *TurboNaxKgdagRuntime,
        refract_enc: *ComputeEncoder,
        spec: nax_int8.HintGemvSpec,
    ) KgdagError!nax_int8.DispatchResult {
        var enc = try self.beginBridgeEncoder();
        const res = try nax_int8.encodeHintGemvFc(self.ctx.dev, &self.ctx.pipelines, &enc, spec);
        _ = try self.flushIntoRefract(refract_enc);
        return res;
    }

    /// Dispatches upstream `turbonax_nax_int8.encodeGemv` (HINT8 decode GEMV) directly into Refract.
    pub fn encodeHint8GemvIntoRefract(
        self: *TurboNaxKgdagRuntime,
        refract_enc: *ComputeEncoder,
        spec: nax_int8.GemvSpec,
    ) KgdagError!nax_int8.DispatchResult {
        var enc = try self.beginBridgeEncoder();
        const res = try nax_int8.encodeGemv(self.ctx.dev, &self.ctx.pipelines, &enc, spec);
        _ = try self.flushIntoRefract(refract_enc);
        return res;
    }

    /// Dispatches upstream `turbonax_nax_int8.encodeMoeUnifiedDecodeS1` directly into Refract.
    pub fn encodeMoeUnifiedDecodeS1IntoRefract(
        self: *TurboNaxKgdagRuntime,
        refract_enc: *ComputeEncoder,
        spec: nax_int8.MoeUnifiedS1Spec,
    ) KgdagError!nax_int8.DispatchResult {
        var enc = try self.beginBridgeEncoder();
        const res = try nax_int8.encodeMoeUnifiedDecodeS1(self.ctx.dev, &self.ctx.pipelines, &enc, spec);
        _ = try self.flushIntoRefract(refract_enc);
        return res;
    }

    /// Dispatches upstream `turbonax_nax_int8.encodeMoeUnifiedDecodeS2` directly into Refract.
    pub fn encodeMoeUnifiedDecodeS2IntoRefract(
        self: *TurboNaxKgdagRuntime,
        refract_enc: *ComputeEncoder,
        spec: nax_int8.MoeUnifiedS2Spec,
    ) KgdagError!nax_int8.DispatchResult {
        var enc = try self.beginBridgeEncoder();
        const res = try nax_int8.encodeMoeUnifiedDecodeS2(self.ctx.dev, &self.ctx.pipelines, &enc, spec);
        _ = try self.flushIntoRefract(refract_enc);
        return res;
    }

    /// Dispatches upstream `turbonax_nax_int8.encodeMoeUnifiedVerify` (M = 2..16 INT8 NAX MoE verify)
    /// directly into Refract.
    pub fn encodeMoeUnifiedVerifyIntoRefract(
        self: *TurboNaxKgdagRuntime,
        refract_enc: *ComputeEncoder,
        spec: nax_int8.MoeUnifiedVerifySpec,
    ) KgdagError!nax_int8.DispatchResult {
        var enc = try self.beginBridgeEncoder();
        const res = try nax_int8.encodeMoeUnifiedVerify(self.ctx.dev, &self.ctx.pipelines, &enc, spec);
        _ = try self.flushIntoRefract(refract_enc);
        return res;
    }

    /// Dispatches upstream `turbonax_nax_int8.encodeMoeCoopStage1DirectB256` (direct INT8 NAX
    /// Coop B256 prompt MoE Stage-1) directly into Refract.
    pub fn encodeMoeCoopStage1DirectB256IntoRefract(
        self: *TurboNaxKgdagRuntime,
        refract_enc: *ComputeEncoder,
        spec: nax_int8.CoopStage1Spec,
    ) KgdagError!nax_int8.DispatchResult {
        var enc = try self.beginBridgeEncoder();
        const res = try nax_int8.encodeMoeCoopStage1DirectB256(self.ctx.dev, &self.ctx.pipelines, &enc, spec);
        _ = try self.flushIntoRefract(refract_enc);
        return res;
    }

    /// Dispatches upstream `turbonax_nax_int8.encodeMoeCoopStage2Det5B256` (direct INT8 NAX
    /// Coop B256 prompt MoE Stage-2) directly into Refract.
    pub fn encodeMoeCoopStage2Det5B256IntoRefract(
        self: *TurboNaxKgdagRuntime,
        refract_enc: *ComputeEncoder,
        spec: nax_int8.CoopStage2Det5Spec,
    ) KgdagError!nax_int8.DispatchResult {
        var enc = try self.beginBridgeEncoder();
        const res = try nax_int8.encodeMoeCoopStage2Det5B256(self.ctx.dev, &self.ctx.pipelines, &enc, spec);
        _ = try self.flushIntoRefract(refract_enc);
        return res;
    }

    // ── 2. `turbonax_dense_int8` KGDAG kernel group (NAX INT8 / BF16 Prefill GEMM) ──

    /// Prewarms a specialized `turbonax_dense_int8` MODE 0/1 GEMM pipeline (`rt_jit == 0`).
    pub fn prewarmDenseGemmMode01(
        self: *TurboNaxKgdagRuntime,
        is_int8: bool,
        out_dt: qs.DType,
        m_dim: u32,
        n_dim: u32,
        k_dim: u32,
        route: dense_int8.RfRoute,
    ) KgdagError!qs.Pipeline {
        return try dense_int8.prewarmGemmMode01(self.ctx.dev, &self.ctx.pipelines, is_int8, out_dt, m_dim, n_dim, k_dim, route);
    }

    /// Dispatches upstream `turbonax_dense_int8.encodeGemmMode01` directly into Refract's `ComputeEncoder`.
    pub fn encodeDenseGemmMode01IntoRefract(
        self: *TurboNaxKgdagRuntime,
        refract_enc: *ComputeEncoder,
        spec: dense_int8.GemmMode01Spec,
    ) KgdagError!dense_int8.common.DispatchResult {
        var enc = try self.beginBridgeEncoder();
        const res = try dense_int8.encodeGemmMode01(self.ctx.dev, &self.ctx.pipelines, &enc, spec);
        _ = try self.flushIntoRefract(refract_enc);
        return res;
    }

    // ── 3. `turbonax_hc` KGDAG kernel group (PLE HC Layer-2 & Unified HC L1/L2) ──

    /// Dispatches upstream `turbonax_hc.encodePleGateNormConvAddV2` directly into Refract.
    pub fn encodePleGateNormConvAddV2IntoRefract(
        self: *TurboNaxKgdagRuntime,
        refract_enc: *ComputeEncoder,
        spec: hc.PleGateNormConvAddV2Spec,
    ) KgdagError!hc.DispatchResult {
        var enc = try self.beginBridgeEncoder();
        const res = try hc.encodePleGateNormConvAddV2(self.ctx.dev, &self.ctx.pipelines, &enc, spec);
        _ = try self.flushIntoRefract(refract_enc);
        return res;
    }

    /// Dispatches upstream `turbonax_hc.encodeHcL1Unified` directly into Refract.
    pub fn encodeHcL1UnifiedIntoRefract(
        self: *TurboNaxKgdagRuntime,
        refract_enc: *ComputeEncoder,
        spec: hc.HcL1UnifiedSpec,
    ) KgdagError!hc.DispatchResult {
        var enc = try self.beginBridgeEncoder();
        const res = try hc.encodeHcL1Unified(self.ctx.dev, &self.ctx.pipelines, &enc, spec);
        _ = try self.flushIntoRefract(refract_enc);
        return res;
    }

    /// Dispatches upstream `turbonax_hc.encodeHcL2Unified` directly into Refract.
    pub fn encodeHcL2UnifiedIntoRefract(
        self: *TurboNaxKgdagRuntime,
        refract_enc: *ComputeEncoder,
        spec: hc.HcL2UnifiedSpec,
    ) KgdagError!hc.DispatchResult {
        var enc = try self.beginBridgeEncoder();
        const res = try hc.encodeHcL2Unified(self.ctx.dev, &self.ctx.pipelines, &enc, spec);
        _ = try self.flushIntoRefract(refract_enc);
        return res;
    }

    // ── 4. `turbonax_gdn` KGDAG kernel group ────────────────────────────────────

    /// Dispatches upstream `turbonax_gdn.encodeDecode1DispTl1` directly into Refract.
    pub fn encodeGdnDecode1DispTl1IntoRefract(
        self: *TurboNaxKgdagRuntime,
        refract_enc: *ComputeEncoder,
        spec: gdn.Decode1DispTl1Spec,
    ) KgdagError!gdn.DispatchResult {
        var enc = try self.beginBridgeEncoder();
        const res = try gdn.encodeDecode1DispTl1(self.ctx.dev, &self.ctx.pipelines, &enc, spec);
        _ = try self.flushIntoRefract(refract_enc);
        return res;
    }

    /// Dispatches upstream `turbonax_gdn.encodeRotAndAb` directly into Refract.
    pub fn encodeGdnRotAndAbIntoRefract(
        self: *TurboNaxKgdagRuntime,
        refract_enc: *ComputeEncoder,
        spec: gdn.RotAndAbSpec,
    ) KgdagError!gdn.DispatchResult {
        var enc = try self.beginBridgeEncoder();
        const res = try gdn.encodeRotAndAb(self.ctx.dev, &self.ctx.pipelines, &enc, spec);
        _ = try self.flushIntoRefract(refract_enc);
        return res;
    }

    // ── 5. `turbonax_qsa` KGDAG kernel group ────────────────────────────────────

    /// Dispatches upstream `turbonax_qsa.encodeQkNormRope256` directly into Refract.
    pub fn encodeQsaQkNormRope256IntoRefract(
        self: *TurboNaxKgdagRuntime,
        refract_enc: *ComputeEncoder,
        spec: qsa.QkNormRope256Spec,
    ) KgdagError!qsa.prep.DispatchResult {
        var enc = try self.beginBridgeEncoder();
        const res = try qsa.encodeQkNormRope256(self.ctx.dev, &self.ctx.pipelines, &enc, spec);
        _ = try self.flushIntoRefract(refract_enc);
        return res;
    }

    // ── 6. `turbonax_quant` KGDAG kernel group ──────────────────────────────────

    /// Dispatches upstream `turbonax_quant.encodeHint8Rot` (FWHT H=256 rotation) directly into Refract.
    pub fn encodeHint8RotIntoRefract(
        self: *TurboNaxKgdagRuntime,
        refract_enc: *ComputeEncoder,
        spec: quant.Hint8RotSpec,
    ) KgdagError!quant.DispatchResult {
        var enc = try self.beginBridgeEncoder();
        const res = try quant.encodeHint8Rot(self.ctx.dev, &self.ctx.pipelines, &enc, spec);
        _ = try self.flushIntoRefract(refract_enc);
        return res;
    }

    /// Dispatches upstream `turbonax_quant.encodeQuantB256` (block-256 symmetric INT8 quantizer)
    /// directly into Refract.
    pub fn encodeQuantB256IntoRefract(
        self: *TurboNaxKgdagRuntime,
        refract_enc: *ComputeEncoder,
        spec: quant.QuantB256Spec,
    ) KgdagError!quant.DispatchResult {
        var enc = try self.beginBridgeEncoder();
        const res = try quant.encodeQuantB256(self.ctx.dev, &self.ctx.pipelines, &enc, spec);
        _ = try self.flushIntoRefract(refract_enc);
        return res;
    }

    // ── 7. `refract_ple` KGDAG kernel group (NGRAM-HINT4 zero-copy PLE gather) ─

    /// Dispatches the `refract_ple` KGDAG kernel group (`RefractPleEngramGatherCore` +
    /// `PlePreHashedRowIdsLoader` + `PleDecodeNgramHint4F32Store`) directly into Refract's
    /// active Metal 4 `ComputeEncoder` (`rt_jit == 0`, 0 ULP).
    pub fn encodePleGatherHint4F32IntoRefract(
        self: *TurboNaxKgdagRuntime,
        refract_enc: *ComputeEncoder,
        engram_raw: BufferSlice,
        row_ids: BufferSlice,
        out_f32: BufferSlice,
        w_offs: []const u64,
        seq_len: u32,
        n_heads: u32,
        head_dim: u32,
    ) KgdagError!refract_ple.DispatchResult {
        const table_bytes: usize = @intCast(engram_raw.buffer.logical_bytes - engram_raw.offset);
        const table_u64_elems: usize = table_bytes / @sizeOf(u64);
        if (table_u64_elems == 0) return error.InvalidShape;

        const table_t = try tensorFromRefractSlice(engram_raw, &.{@intCast(table_u64_elems)}, .uint64);
        const row_ids_t = try tensorFromRefractSlice(row_ids, &.{ @intCast(seq_len), @intCast(n_heads) }, .uint32);
        const out_t = try tensorFromRefractSlice(out_f32, &.{ @intCast(seq_len), @intCast(n_heads), @intCast(head_dim) }, .float32);

        var enc = try self.beginBridgeEncoder();
        const res = try refract_ple.encodePleGatherHint4F32(self.ctx.dev, &self.ctx.pipelines, &enc, .{
            .table = table_t,
            .row_ids = row_ids_t,
            .out = out_t,
            .w_offs = w_offs,
            .seq_len = seq_len,
            .n_heads = n_heads,
            .head_dim = head_dim,
            .table_u64_elems = table_u64_elems,
        });
        _ = try self.flushIntoRefract(refract_enc);
        return res;
    }

    /// Dispatches the `refract_ple` KGDAG kernel group (`PleDecodeNgramHint4Bf16Store`) directly
    /// into Refract's active Metal 4 `ComputeEncoder` (`rt_jit == 0`, 0 ULP).
    pub fn encodePleGatherHint4Bf16IntoRefract(
        self: *TurboNaxKgdagRuntime,
        refract_enc: *ComputeEncoder,
        engram_raw: BufferSlice,
        row_ids: BufferSlice,
        out_bf16: BufferSlice,
        w_offs: []const u64,
        seq_len: u32,
        n_heads: u32,
        head_dim: u32,
    ) KgdagError!refract_ple.DispatchResult {
        const table_bytes: usize = @intCast(engram_raw.buffer.logical_bytes - engram_raw.offset);
        const table_u64_elems: usize = table_bytes / @sizeOf(u64);
        if (table_u64_elems == 0) return error.InvalidShape;

        const table_t = try tensorFromRefractSlice(engram_raw, &.{@intCast(table_u64_elems)}, .uint64);
        const row_ids_t = try tensorFromRefractSlice(row_ids, &.{ @intCast(seq_len), @intCast(n_heads) }, .uint32);
        const out_t = try tensorFromRefractSlice(out_bf16, &.{ @intCast(seq_len), @intCast(n_heads), @intCast(head_dim) }, .bfloat16);

        var enc = try self.beginBridgeEncoder();
        const res = try refract_ple.encodePleGatherHint4Bf16(self.ctx.dev, &self.ctx.pipelines, &enc, .{
            .table = table_t,
            .row_ids = row_ids_t,
            .out = out_t,
            .w_offs = w_offs,
            .seq_len = seq_len,
            .n_heads = n_heads,
            .head_dim = head_dim,
            .table_u64_elems = table_u64_elems,
        });
        _ = try self.flushIntoRefract(refract_enc);
        return res;
    }
};
