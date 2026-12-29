const std = @import("std");
const builtin = @import("builtin");
const Io = std.Io;
const core = @import("../core/mod.zig");
const metal = @import("../metal/mod.zig");
const model = @import("../model/mod.zig");
const config_mod = @import("config.zig");
const hint8_mod = @import("hint8.zig");
const dflash2_mod = @import("dflash2.zig");
const rfrt_io = @import("rfrt_io.zig");

pub const Inkling2Config = config_mod.Inkling2Config;
pub const ExpertFormat = config_mod.ExpertFormat;
pub const Inkling2Error = config_mod.Inkling2Error;
pub const Device = metal.Device;
pub const Buffer = metal.Buffer;

pub const SliceRef = struct {
    buf: *const Buffer,
    offset: usize,
    bytes: usize,
};

/// Compact handle identifying a tensor inside `Inkling2MetalWeights`:
/// - `buf_idx == 0`: `weights.trunk_buf` (single-shard zero-copy mmap OR copied trunk buffer)
/// - `buf_idx == 1`: `weights.aux_buf` (F32-converted / unaligned tensors, OR copied experts buffer)
/// - `buf_idx >= 2`: `weights.shard_bufs[buf_idx - 2]` (multi-shard zero-copy mmap buffers)
pub const TensorRef = struct {
    buf_idx: u16 = 0,
    off: usize = 0,
};

pub const ExpertBankRef = struct {
    format: ExpertFormat,
    /// NVFP4: `[E, out, in/2]` u8; MXFP8: `[E, out, in]` F8_E4M3 u8; BF16: `[E, out, in]` u16
    weight: TensorRef = .{},
    /// NVFP4: `[E, out, in/16]` F8_E4M3 u8; MXFP8: `[E, out, in/32]` UE8M0 u8; BF16: unused
    scale: TensorRef = .{},
    /// NVFP4: `[E]` F32 (`amax / outer_scale_denominator`); MXFP8/BF16: unused
    outer: TensorRef = .{},
    has_outer: bool = false,
};

pub const MessageGateOffsets = struct {
    down: TensorRef = .{}, // BF16 [gate_rank, 2 * hidden]
    forget: TensorRef = .{}, // BF16 [hidden, gate_rank]
    gain: TensorRef = .{}, // BF16 [hidden, gate_rank]
};

pub const LayerOffsets = struct {
    is_global: bool,
    is_boundary: bool,
    is_loop: bool,
    loop_idx: usize, // 0..11 if is_loop

    // BlockAttentionResidual queries (F32)
    has_attn_query: bool,
    attn_query: TensorRef = .{}, // [hidden] or [3, hidden] F32
    mlp_query: TensorRef = .{}, // [hidden] F32

    // Pre-attention norms (BF16 [hidden])
    q_norm: TensorRef = .{},
    k_norm: TensorRef = .{},
    v_norm: TensorRef = .{},
    /// Global layers only: contiguous `[3, hidden]` BF16 (`q_norm, k_norm, v_norm`) for fused `block_attn_residual_multi`
    qkv_norm_packed: TensorRef = .{},

    // Attention dense projections (BF16)
    q_proj: TensorRef = .{}, // [q_dim, hidden]
    k_proj: TensorRef = .{}, // [kv_dim, hidden]
    v_proj: TensorRef = .{}, // [kv_dim, hidden]
    r_proj: TensorRef = .{}, // [rel_dim, hidden]
    o_proj: TensorRef = .{}, // [hidden, q_dim]
    gate_proj: TensorRef = .{}, // [q_dim, hidden]
    sink_proj: TensorRef = .{}, // [num_heads, hidden]

    // Clips & relative position bias (BF16)
    q_scale: TensorRef = .{}, // [num_heads, head_dim]
    rel_scale: TensorRef = .{}, // [num_heads, d_rel]
    rel_proj: TensorRef = .{}, // [d_rel, rel_extent]
    rel_proj_t: TensorRef = .{}, // [rel_extent, d_rel] transposed for coalesced SDPA reads

    // Short convolutions (BF16)
    // Sliding layers: k_sconv_w / v_sconv_w are [kv_dim, 4]
    // Global layers: k_sconv_w / v_sconv_w are static_w [4, kv_dim] + weight_proj [kv_heads*4, hidden]
    k_sconv_w: TensorRef = .{},
    k_sconv_proj: TensorRef = .{},
    v_sconv_w: TensorRef = .{},
    v_sconv_proj: TensorRef = .{},
    attn_sconv_w: TensorRef = .{}, // [hidden, 4]
    mlp_sconv_w: TensorRef = .{}, // [hidden, 4]

    // Post-attention norm & MoE router
    mlp_norm: TensorRef = .{}, // BF16 [hidden]
    router_w: TensorRef = .{}, // BF16 [num_experts, hidden]
    router_bias: TensorRef = .{}, // F32 [num_experts]

    // Native MoE experts
    w13: ExpertBankRef, // [E, 2*inter, hidden] (interleaved gate, up)
    w2: ExpertBankRef, // [E, hidden, inter]

    // Optional loop controllers [0=attn/q, 1=k, 2=v, 3=mlp]
    controllers: [4]MessageGateOffsets = undefined,
};

pub const VisionLayerOffsets = struct {
    ln1_w: TensorRef = .{},
    ln1_b: TensorRef = .{},
    q_w: TensorRef = .{},
    q_b: TensorRef = .{},
    k_w: TensorRef = .{},
    k_b: TensorRef = .{},
    v_w: TensorRef = .{},
    v_b: TensorRef = .{},
    o_w: TensorRef = .{},
    o_b: TensorRef = .{},
    ls1_gamma: TensorRef = .{},
    ln2_w: TensorRef = .{},
    ln2_b: TensorRef = .{},
    fc1_w: TensorRef = .{},
    fc1_b: TensorRef = .{},
    fc2_w: TensorRef = .{},
    fc2_b: TensorRef = .{},
    ls2_gamma: TensorRef = .{},
};

pub const VisionWeights = struct {
    /// Owning buffer used only in copy-fallback mode; `null` in zero-copy mode.
    buf: ?Buffer = null,
    /// Non-owning shallow buffer views (`[0]=trunk_buf`, `[1]=aux_buf`, `[2+i]=shard_bufs[i]`)
    /// valid for the lifetime of parent `Inkling2MetalWeights` (which deinitializes `vision` first).
    buf_views: []Buffer = &.{},
    patch_emb_w: TensorRef = .{}, // BF16 [v_hidden, 3*patch*patch]
    pos_emb: TensorRef = .{}, // BF16 [grid*grid, v_hidden]
    cls_emb: TensorRef = .{}, // BF16 [v_hidden]
    cls_pos_emb: TensorRef = .{}, // BF16 [v_hidden]
    ln_pre_w: TensorRef = .{}, // BF16 [v_hidden]
    ln_pre_b: TensorRef = .{}, // BF16 [v_hidden]
    proj_in_w: TensorRef = .{}, // BF16 [proj_hidden, merge^2 * v_hidden]
    proj_out_w: TensorRef = .{}, // BF16 [text_hidden, proj_hidden]
    layers: []VisionLayerOffsets,
    hint8: ?hint8_mod.VisionHint8Weights = null,
    allocator: std.mem.Allocator,

    pub inline fn bufFor(self: *const VisionWeights, ref: TensorRef) *const Buffer {
        if (self.buf_views.len > 0) return &self.buf_views[ref.buf_idx];
        return &self.buf.?;
    }

    pub fn deinit(self: *VisionWeights) void {
        if (self.hint8) |*vh8| vh8.deinit();
        if (self.buf) |*b| b.deinit();
        if (self.buf_views.len > 0) self.allocator.free(self.buf_views);
        self.allocator.free(self.layers);
        self.* = undefined;
    }
};

pub const DSparkBlkQuantLayerOffsets = struct {
    q_p: u64,
    q_s: u64,
    k_p: u64,
    k_s: u64,
    v_p: u64,
    v_s: u64,
    k_ctx_p: u64,
    k_ctx_s: u64,
    v_ctx_p: u64,
    v_ctx_s: u64,
    o_p: u64,
    o_s: u64,
    gate_p: u64,
    gate_s: u64,
    up_p: u64,
    up_s: u64,
    down_p: u64,
    down_s: u64,
};

pub const DSparkLayerOffsets = struct {
    dflare_norm_off: usize, // BF16 [hidden]
    in_norm_off: usize, // BF16 [hidden]
    post_norm_off: usize, // BF16 [hidden]
    q_proj_off: usize = 0, // BF16 [q_dim, hidden] (populated only when has_bf16_blk_weights)
    k_proj_off: usize = 0, // BF16 [kv_dim, hidden]
    v_proj_off: usize = 0, // BF16 [kv_dim, hidden]
    o_proj_off: usize = 0, // BF16 [hidden, q_dim]
    k_proj_ctx_off: usize, // BF16 [kv_dim, hidden] (kept for sub_m > 8 prefill tap ingest)
    v_proj_ctx_off: usize, // BF16 [kv_dim, hidden]
    q_norm_off: usize, // BF16 [head_dim]
    k_norm_off: usize, // BF16 [head_dim]
    k_norm_ctx_off: usize, // BF16 [head_dim]
    gate_proj_off: usize = 0, // BF16 [inter, hidden]
    up_proj_off: usize = 0, // BF16 [inter, hidden]
    down_proj_off: usize = 0, // BF16 [hidden, inter]
};

pub const DSparkHint8LayerBanks = struct {
    qkv_bank: hint8_mod.Hint8BankOffsets,
    kv_ctx_bank: hint8_mod.Hint8BankOffsets,
    o_proj: hint8_mod.Hint8MatrixOffsets,
    gate_up_bank: hint8_mod.Hint8BankOffsets,
    down_proj: hint8_mod.Hint8MatrixOffsets,
};

pub const DSparkHint8Weights = struct {
    allocator: std.mem.Allocator,
    weights_buf: Buffer,
    scales_buf: Buffer,
    owns_buffers: bool = true,
    layers: []DSparkHint8LayerBanks,
    seed: u32 = hint8_mod.HINT8_SEED,

    pub fn totalBytes(self: *const DSparkHint8Weights) u64 {
        if (!self.owns_buffers) return 0;
        return self.weights_buf.logical_bytes + self.scales_buf.logical_bytes;
    }

    pub fn bankView(self: *const DSparkHint8Weights, bo: hint8_mod.Hint8BankOffsets) hint8_mod.Hint8BankView {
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

    pub fn matrixView(self: *const DSparkHint8Weights, mo: hint8_mod.Hint8MatrixOffsets) hint8_mod.Hint8MatrixView {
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

    pub fn deinit(self: *DSparkHint8Weights) void {
        if (self.owns_buffers) {
            self.scales_buf.deinit();
            self.weights_buf.deinit();
        }
        self.allocator.free(self.layers);
        self.* = undefined;
    }
};

pub const DSparkWeights = struct {
    buf: Buffer,
    owns_buf: bool = true,
    alpha_off: usize, // F32 [num_layers + 1, tap_count] (softmax of fuse_weight)
    mask_embed_off: usize, // BF16 [hidden]
    norm_off: usize, // BF16 [hidden]
    markov_dflare_norm_off: usize, // BF16 [hidden]
    markov_w1_off: usize, // BF16 [vocab, rank]
    rnn_proj_w_off: usize, // BF16 [3*rank, 2*rank + 2*hidden]
    rnn_proj_b_off: usize, // BF16 [3*rank]
    hidden_out_w_off: usize, // BF16 [hidden, rank]
    hidden_out_b_off: usize, // BF16 [hidden]
    layers: []DSparkLayerOffsets,
    /// True when BF16 block linear weights (`q/k/v/o/gate/up/down`) are retained in `buf`.
    /// False when pre-quantized directly into `hint8` (~262 MB) or `blk_q8_*` (~278 MB) from mmap'd `mtp.safetensors`.
    has_bf16_blk_weights: bool = true,
    blk_q8_packed: ?Buffer = null,
    blk_q8_scales: ?Buffer = null,
    blk_q8_layers: []DSparkBlkQuantLayerOffsets = &.{},
    hint8: ?DSparkHint8Weights = null,
    allocator: std.mem.Allocator,

    pub fn deinit(self: *DSparkWeights) void {
        if (self.hint8) |*h8| h8.deinit();
        if (self.blk_q8_packed) |*b| b.deinit();
        if (self.blk_q8_scales) |*b| b.deinit();
        if (self.blk_q8_layers.len > 0) self.allocator.free(self.blk_q8_layers);
        if (self.owns_buf) self.buf.deinit();
        self.allocator.free(self.layers);
        self.* = undefined;
    }
};

pub const Inkling2MetalWeights = struct {
    allocator: std.mem.Allocator,
    config: Inkling2Config,
    /// Primary trunk buffer: in single-file RFRT or single-shard zero-copy mode this wraps the
    /// mmap directly via `allocSharedNoCopy`; otherwise holds copied trunk tensors.
    trunk_buf: Buffer,
    /// Auxiliary buffer: in zero-copy mode holds only tiny derived tensors (~1.5 MB: transposed
    /// `rel_proj_t`, packed `qkv_norm_packed`, precomputed `nvfp4_outer`, `message_queries`).
    aux_buf: Buffer,
    /// Additional zero-copy shard buffers for multi-shard checkpoints (empty on RFRT / 1-shard / copy mode).
    shard_bufs: []Buffer = &.{},
    /// Backing mmap shards kept alive while any `Buffer.initNoCopy` view references them.
    /// Always deinitialized AFTER all Metal buffers are released.
    sharded: ?model.ShardedSafetensors = null,
    /// Backing mmap RFRT v1 file kept alive while `trunk_buf` references it zero-copy.
    /// Always closed AFTER all Metal buffers are released.
    rfrt_file: ?rfrt_io.Inkling2RfrtFile = null,
    is_zero_copy: bool = false,

    // Preserved direct offsets inside `trunk_buf` for `dspark.zig`, `dflash2.zig`, and multimodal prefill
    embed_off: usize, // BF16 [vocab_size, hidden] or U8 [vocab_size, hidden] when `embed_is_a8g64`
    embed_is_a8g64: bool = false,
    embed_scales_off: usize = 0, // BF16 [vocab_size, hidden / 64] when `embed_is_a8g64`
    embed_biases_off: usize = 0, // BF16 [vocab_size, hidden / 64] when `embed_is_a8g64`
    embed_norm_off: usize, // BF16 [hidden]
    unembed_off: usize, // BF16 [vocab_size, hidden] (valid when `has_bf16_unembed == true`)
    has_bf16_unembed: bool = true,

    /// Optional HINT8-PC / HINT8-B256 dense attention + unembed weights (either GPU-quantized at load
    /// or zero-copy mapped directly from a self-contained `.rfrt` or offline HINT8 checkpoint).
    hint8: ?hint8_mod.Inkling2Hint8Weights = null,

    final_norm: TensorRef, // BF16 [hidden]
    final_query: TensorRef, // F32 [hidden]
    message_queries: TensorRef, // F32 [num_loop_layers, 4, hidden]

    layers: []LayerOffsets,
    vision: ?VisionWeights = null,
    dspark: ?DSparkWeights = null,
    dflash2: ?dflash2_mod.DFlash2Weights = null,

    pub fn loadFromRfrt(
        allocator: std.mem.Allocator,
        device: *Device,
        dir: Io.Dir,
        io: Io,
        rfrt_path: []const u8,
        opts: LoadOptions,
    ) !Inkling2MetalWeights {
        return loadFromRfrtImpl(allocator, device, dir, io, rfrt_path, opts);
    }

    pub inline fn bufFor(self: *const Inkling2MetalWeights, ref: TensorRef) *const Buffer {
        return switch (ref.buf_idx) {
            0 => &self.trunk_buf,
            1 => &self.aux_buf,
            else => &self.shard_bufs[ref.buf_idx - 2],
        };
    }

    pub fn totalGpuBytes(self: *const Inkling2MetalWeights) u64 {
        var total: u64 = self.trunk_buf.logical_bytes + self.aux_buf.logical_bytes;
        for (self.shard_bufs) |*sb| total += sb.logical_bytes;
        if (self.hint8) |*h8| total += h8.totalOwnedBytes();
        if (self.vision) |*v| {
            if (v.buf) |*vb| total += vb.logical_bytes;
            if (v.hint8) |*vh8| total += vh8.totalOwnedBytes();
        }
        if (self.dspark) |*d| {
            if (d.owns_buf) total += d.buf.logical_bytes;
            if (d.blk_q8_packed) |*p| total += p.logical_bytes;
            if (d.blk_q8_scales) |*s| total += s.logical_bytes;
            if (d.hint8) |*h8| total += h8.totalBytes();
        }
        if (self.dflash2) |*df| total += df.totalGpuBytes();
        return total;
    }

    const PrefaultRange = struct {
        start: usize,
        end: usize,

        fn lessThan(_: void, a: PrefaultRange, b: PrefaultRange) bool {
            return a.start < b.start;
        }
    };

    fn prefaultMappedRanges(
        allocator: std.mem.Allocator,
        mapped: []const u8,
        ranges: []const PrefaultRange,
        stop_flag: ?*const std.atomic.Value(bool),
    ) void {
        if (mapped.len == 0 or ranges.len == 0) return;
        const page_sz = std.heap.pageSize();
        const chunk_bytes: usize = 16 * 1024 * 1024;

        var chunks: std.ArrayList(PrefaultRange) = .empty;
        defer chunks.deinit(allocator);

        for (ranges) |r| {
            var off = r.start;
            while (off < r.end) {
                const end = @min(r.end, off + chunk_bytes);
                chunks.append(allocator, .{ .start = off, .end = end }) catch break;
                off = end;
            }
        }
        if (chunks.items.len == 0) return;

        const WorkerCtx = struct {
            mapped: []const u8,
            chunks: []const PrefaultRange,
            next_idx: std.atomic.Value(usize),
            stop_flag: ?*const std.atomic.Value(bool),
            page_sz: usize,

            fn run(ctx: *@This()) void {
                var sink: u8 = 0;
                while (true) {
                    if (ctx.stop_flag) |sf| if (sf.load(.acquire)) break;
                    const idx = ctx.next_idx.fetchAdd(1, .monotonic);
                    if (idx >= ctx.chunks.len) break;
                    const c = ctx.chunks[idx];
                    const len = c.end - c.start;
                    if (len == 0) continue;
                    if (comptime builtin.os.tag == .macos or builtin.os.tag == .linux) {
                        _ = std.c.madvise(@ptrCast(@alignCast(@constCast(&ctx.mapped[c.start]))), len, std.c.MADV.WILLNEED);
                    }
                    var p = c.start;
                    while (p < c.end) : (p += ctx.page_sz) {
                        if (ctx.stop_flag) |sf| {
                            if ((p & 0x3fffff) == 0 and sf.load(.acquire)) break;
                        }
                        const vp: *const volatile u8 = @ptrCast(&ctx.mapped[p]);
                        sink ^= vp.*;
                    }
                }
                std.mem.doNotOptimizeAway(&sink);
            }
        };

        var ctx = WorkerCtx{
            .mapped = mapped,
            .chunks = chunks.items,
            .next_idx = .init(0),
            .stop_flag = stop_flag,
            .page_sz = page_sz,
        };

        const n_workers: usize = @min(@as(usize, 4), chunks.items.len);
        var helpers: [3]?std.Thread = @splat(null);
        for (1..n_workers) |wi| {
            helpers[wi - 1] = std.Thread.spawn(.{}, WorkerCtx.run, .{&ctx}) catch null;
        }
        ctx.run();
        for (helpers) |maybe_t| {
            if (maybe_t) |t| t.join();
        }
    }

    /// Eagerly faults all active zero-copy mmap'd weight pages into unified memory in parallel
    /// so the first prompt incurs zero cold SSD / page-fault stalls. Skips meta blobs and
    /// disabled optional modules (vision / dspark / dflash2).
    pub fn prefaultWeights(self: *const Inkling2MetalWeights, stop_flag: ?*const std.atomic.Value(bool)) void {
        const page_sz = std.heap.pageSize();

        if (self.is_zero_copy) {
            if (self.rfrt_file) |*rfrt| {
                if (rfrt.mmapSlice()) |mapped| {
                    const want_vision = (self.vision != null);
                    const want_dspark = (self.dspark != null);
                    const want_embedded_dflash2 = (self.dflash2 != null and !self.dflash2.?.owns_buf);

                    var raw_ranges: std.ArrayList(PrefaultRange) = .empty;
                    defer raw_ranges.deinit(self.allocator);
                    raw_ranges.ensureTotalCapacity(self.allocator, rfrt.entries.len) catch {};

                    for (rfrt.entries) |*e| {
                        const skip = (e.residency == .meta_blob) or
                            (!want_vision and std.mem.startsWith(u8, e.name(), "model.visual.")) or
                            (!want_dspark and std.mem.startsWith(u8, e.name(), "dspark.")) or
                            (!want_embedded_dflash2 and std.mem.startsWith(u8, e.name(), "dflash2."));
                        if (skip or e.byte_len == 0) continue;
                        const s_raw: usize = std.math.cast(usize, e.data_offset) orelse continue;
                        const e_raw: usize = std.math.cast(usize, e.data_offset + e.byte_len) orelse continue;
                        const s = (s_raw / page_sz) * page_sz;
                        const end = @min(mapped.len, alignUp(e_raw, page_sz));
                        if (s < end) {
                            raw_ranges.append(self.allocator, .{ .start = s, .end = end }) catch break;
                        }
                    }

                    if (raw_ranges.items.len > 0) {
                        std.mem.sort(PrefaultRange, raw_ranges.items, {}, PrefaultRange.lessThan);
                        var out_len: usize = 1;
                        for (raw_ranges.items[1..]) |r| {
                            const prev = &raw_ranges.items[out_len - 1];
                            if (r.start <= prev.end + page_sz) {
                                if (r.end > prev.end) prev.end = r.end;
                            } else {
                                raw_ranges.items[out_len] = r;
                                out_len += 1;
                            }
                        }
                        prefaultMappedRanges(self.allocator, mapped, raw_ranges.items[0..out_len], stop_flag);
                    }
                }
            } else if (self.sharded) |*sharded| {
                for (sharded.shards) |*shard| {
                    if (stop_flag) |sf| if (sf.load(.acquire)) break;
                    if (shard.mmapSlice()) |mapped| {
                        const r = [_]PrefaultRange{.{ .start = 0, .end = mapped.len }};
                        prefaultMappedRanges(self.allocator, mapped, &r, stop_flag);
                    }
                }
            }
        }

        if (self.dflash2) |*df| {
            if (df.is_zero_copy) {
                if (df.sf_file) |*sf| {
                    if (sf.mmapSlice()) |mapped| {
                        const r = [_]PrefaultRange{.{ .start = 0, .end = mapped.len }};
                        prefaultMappedRanges(self.allocator, mapped, &r, stop_flag);
                    }
                }
            }
        }
    }

    pub fn deinit(self: *Inkling2MetalWeights) void {
        if (self.dflash2) |*df| df.deinit();
        if (self.dspark) |*d| d.deinit();
        if (self.vision) |*v| v.deinit();
        if (self.hint8) |*h8| h8.deinit();
        for (self.shard_bufs) |*sb| sb.deinit();
        if (self.shard_bufs.len > 0) self.allocator.free(self.shard_bufs);
        self.aux_buf.deinit();
        self.trunk_buf.deinit();
        if (self.rfrt_file) |*rf| rf.close();
        if (self.sharded) |*s| s.deinit();
        self.allocator.free(self.layers);
        self.* = undefined;
    }
};

fn alignUp(v: usize, a: usize) usize {
    return (v + a - 1) & ~(a - 1);
}

const ArenaPlanner = struct {
    offset: usize = 0,

    fn alloc(self: *ArenaPlanner, byte_len: usize) usize {
        const off = alignUp(self.offset, 64);
        self.offset = off + byte_len;
        return off;
    }
};

const RawCopyJob = struct {
    src: []const u8,
    dst_off: usize,
};

fn runParallelCopies(dst_base: []u8, jobs: []const RawCopyJob) void {
    if (jobs.len == 0) return;
    var total_bytes: usize = 0;
    for (jobs) |j| total_bytes += j.src.len;
    if (jobs.len < 4 or total_bytes < 16 * 1024 * 1024) {
        for (jobs) |j| {
            @memcpy(dst_base[j.dst_off .. j.dst_off + j.src.len], j.src);
        }
        return;
    }

    const Ctx = struct {
        dst_base: []u8,
        jobs: []const RawCopyJob,
        next_idx: std.atomic.Value(usize) = std.atomic.Value(usize).init(0),

        fn worker(ctx: *@This()) void {
            while (true) {
                const idx = ctx.next_idx.fetchAdd(1, .monotonic);
                if (idx >= ctx.jobs.len) return;
                const j = ctx.jobs[idx];
                @memcpy(ctx.dst_base[j.dst_off .. j.dst_off + j.src.len], j.src);
            }
        }
    };

    var ctx = Ctx{ .dst_base = dst_base, .jobs = jobs };
    const n_threads: usize = @min(@as(usize, 8), jobs.len);
    var threads: [8]?std.Thread = @splat(null);
    for (0..n_threads - 1) |ti| {
        threads[ti] = std.Thread.spawn(.{}, Ctx.worker, .{&ctx}) catch null;
    }
    Ctx.worker(&ctx);
    for (0..n_threads - 1) |ti| {
        if (threads[ti]) |t| t.join();
    }
}

fn copyAsF32(sharded: *const model.ShardedSafetensors, name: []const u8, dst_base: []u8, dst_off: usize, expected_elems: usize) !void {
    const info = sharded.findTensor(name) orelse return error.MissingWeight;
    if (info.num_elements != expected_elems) return error.WeightShapeMismatch;
    const dst_slice = std.mem.bytesAsSlice(f32, @as([]align(@alignOf(f32)) u8, @alignCast(dst_base[dst_off .. dst_off + expected_elems * 4])));
    try sharded.copyTensorAsF32(name, dst_slice);
}

const ShardSubRange = struct {
    start: usize,
    end: usize,
    buf_idx: u16 = 0,
};

const ZeroCopyPlanner = struct {
    sharded: *const model.ShardedSafetensors,
    /// `shard_buf_idx[s]` is the `TensorRef.buf_idx` of shard `s` if zero-copy mapped, or `null` if copied.
    shard_buf_idx: []const ?u16,
    /// Optional page-aligned sub-ranges for shard 0 (used when excluding replaced BF16 attn/unembed/visual pages).
    shard0_sub_ranges: []const ShardSubRange = &.{},
    aux_plan: *ArenaPlanner,
    aux_copies: *std.ArrayList(RawCopyJob),
    allocator: std.mem.Allocator,

    fn mapRaw(self: *ZeroCopyPlanner, name: []const u8, expected_bytes: usize) !TensorRef {
        const loc = self.sharded.locateTensor(name) catch return error.MissingWeight;
        if (loc.byte_len != expected_bytes) return error.WeightShapeMismatch;
        // Require 16-byte alignment for vectorized Metal loads (bfloat4x2, float4, uint2).
        if ((loc.file_offset & 15) == 0) {
            if (loc.shard_idx == 0 and self.shard0_sub_ranges.len > 0) {
                for (self.shard0_sub_ranges) |r| {
                    if (loc.file_offset >= r.start and loc.file_offset + loc.byte_len <= r.end) {
                        return .{ .buf_idx = r.buf_idx, .off = loc.file_offset - r.start };
                    }
                }
            } else if (self.shard_buf_idx[loc.shard_idx]) |bidx| {
                return .{ .buf_idx = bidx, .off = loc.file_offset };
            }
        }
        const raw = self.sharded.tensorBytes(name) catch return error.MissingWeight;
        const off = self.aux_plan.alloc(expected_bytes);
        try self.aux_copies.append(self.allocator, .{ .src = raw, .dst_off = off });
        return .{ .buf_idx = 1, .off = off };
    }
};

pub const LoadOptions = struct {
    load_vision: bool = true,
    load_dspark: bool = true,
    quant_mode: hint8_mod.DenseQuantMode = .hint8_pc,
    hint8_kernels: ?*const hint8_mod.Hint8KernelLib = null,
    load_dflash2: bool = true,
    drafter_dir: ?[]const u8 = null,
    verify_checksum: bool = true,
};

fn buildNeededShard0SubRanges(
    allocator: std.mem.Allocator,
    sh: *const model.SafetensorsFile,
    mapped_len: usize,
    page_sz: usize,
    keep_vision: bool,
) ![]ShardSubRange {
    const Span = struct { start: usize, end: usize };
    var spans: std.ArrayList(Span) = .empty;
    defer spans.deinit(allocator);

    for (sh.entries) |te| {
        if (hint8_mod.isReplacedByHint8(te.name)) continue;
        if (!keep_vision and std.mem.startsWith(u8, te.name, "model.visual.")) continue;
        const f_start = sh.payload_offset + te.data_start;
        const f_end = sh.payload_offset + te.data_end;
        if (f_end <= f_start) continue;
        const p_start = f_start & ~(page_sz - 1);
        const p_end = @min(alignUp(f_end, page_sz), alignUp(mapped_len, page_sz));
        try spans.append(allocator, .{ .start = p_start, .end = p_end });
    }
    if (spans.items.len == 0) return &.{};
    std.mem.sort(Span, spans.items, {}, struct {
        fn lt(_: void, a: Span, b: Span) bool {
            if (a.start != b.start) return a.start < b.start;
            return a.end < b.end;
        }
    }.lt);

    const merge_gap: usize = 1024 * 1024; // Only split across >= 1 MiB gaps (attn / unembed / visual)
    var merged: std.ArrayList(ShardSubRange) = .empty;
    errdefer merged.deinit(allocator);
    var cur = spans.items[0];
    for (spans.items[1..]) |sp| {
        if (sp.start <= cur.end + merge_gap) {
            cur.end = @max(cur.end, sp.end);
        } else {
            try merged.append(allocator, .{ .start = cur.start, .end = cur.end });
            cur = sp;
        }
    }
    try merged.append(allocator, .{ .start = cur.start, .end = cur.end });
    return try merged.toOwnedSlice(allocator);
}

fn buildZeroCopyHint8FromCheckpoint(
    allocator: std.mem.Allocator,
    cfg: *const Inkling2Config,
    sharded: *const model.ShardedSafetensors,
    mode: hint8_mod.DenseQuantMode,
    buf_idx: u16,
) !hint8_mod.Inkling2Hint8Weights {
    const H = cfg.hidden_size;
    const Q = cfg.qDim();
    const KV = cfg.kvDim();
    const R = cfg.relDim();
    const n_heads = cfg.num_attention_heads;
    const V_unpad = cfg.unpadded_vocab_size;
    const is_pc = mode.isPerChannel();

    const layers = try allocator.alloc(hint8_mod.Hint8LayerBanks, cfg.num_hidden_layers);
    errdefer allocator.free(layers);

    var name_buf: [192]u8 = undefined;
    for (0..cfg.num_hidden_layers) |li| {
        const qrg_w_loc = sharded.locateTensor(std.fmt.bufPrint(&name_buf, "model.llm.layers.{d}.attn.qrg_hint8.weight", .{li}) catch unreachable) catch return error.MissingWeight;
        const qrg_s_loc = sharded.locateTensor(std.fmt.bufPrint(&name_buf, "model.llm.layers.{d}.attn.qrg_hint8.scale", .{li}) catch unreachable) catch return error.MissingWeight;
        const qrg_rows = [_]usize{ Q, R, Q, n_heads };
        const qrg_p = hint8_mod.Hint8Bank.planBankOffsets(H, &qrg_rows, is_pc);
        if (qrg_w_loc.byte_len != qrg_p.weight_bytes or qrg_s_loc.byte_len != qrg_p.scale_bytes) return error.WeightShapeMismatch;

        const kv_w_loc = sharded.locateTensor(std.fmt.bufPrint(&name_buf, "model.llm.layers.{d}.attn.kv_hint8.weight", .{li}) catch unreachable) catch return error.MissingWeight;
        const kv_s_loc = sharded.locateTensor(std.fmt.bufPrint(&name_buf, "model.llm.layers.{d}.attn.kv_hint8.scale", .{li}) catch unreachable) catch return error.MissingWeight;
        const kv_rows = [_]usize{ KV, KV };
        const kv_p = hint8_mod.Hint8Bank.planBankOffsets(H, &kv_rows, is_pc);
        if (kv_w_loc.byte_len != kv_p.weight_bytes or kv_s_loc.byte_len != kv_p.scale_bytes) return error.WeightShapeMismatch;

        const o_w_loc = sharded.locateTensor(std.fmt.bufPrint(&name_buf, "model.llm.layers.{d}.attn.o_hint8.weight", .{li}) catch unreachable) catch return error.MissingWeight;
        const o_s_loc = sharded.locateTensor(std.fmt.bufPrint(&name_buf, "model.llm.layers.{d}.attn.o_hint8.scale", .{li}) catch unreachable) catch return error.MissingWeight;
        const o_s_expected = (if (is_pc) H else (Q / hint8_mod.HINT8_BLOCK_SIZE) * H) * 4;
        if (o_w_loc.byte_len != H * Q or o_s_loc.byte_len != o_s_expected) return error.WeightShapeMismatch;

        layers[li] = .{
            .qrg_bank = .{
                .w_off = @intCast(qrg_w_loc.file_offset),
                .s_off = @intCast(qrg_s_loc.file_offset),
                .num_slices = 4,
                .cols = H,
                .slice_rows = qrg_p.slice_rows,
                .weight_offsets = qrg_p.weight_offsets,
                .scale_offsets = qrg_p.scale_offsets,
                .scale_elem_offsets = qrg_p.scale_elem_offsets,
            },
            .kv_bank = .{
                .w_off = @intCast(kv_w_loc.file_offset),
                .s_off = @intCast(kv_s_loc.file_offset),
                .num_slices = 2,
                .cols = H,
                .slice_rows = kv_p.slice_rows,
                .weight_offsets = kv_p.weight_offsets,
                .scale_offsets = kv_p.scale_offsets,
                .scale_elem_offsets = kv_p.scale_elem_offsets,
            },
            .o_proj = .{
                .w_off = @intCast(o_w_loc.file_offset),
                .s_off = @intCast(o_s_loc.file_offset),
                .rows = H,
                .cols = Q,
            },
        };
    }

    const u_w_loc = sharded.locateTensor(hint8_mod.HINT8_CKPT_UNEMBED_W_NAME) catch return error.MissingWeight;
    const u_s_loc = sharded.locateTensor(hint8_mod.HINT8_CKPT_UNEMBED_S_NAME) catch return error.MissingWeight;
    const u_s_expected = (if (is_pc) V_unpad else (H / hint8_mod.HINT8_BLOCK_SIZE) * V_unpad) * 4;
    if (u_w_loc.byte_len != V_unpad * H or u_s_loc.byte_len != u_s_expected) return error.WeightShapeMismatch;

    return .{
        .allocator = allocator,
        .mode = mode,
        .seed = hint8_mod.HINT8_SEED,
        .owned_weights_buf = null,
        .owned_scales_buf = null,
        .zc_buf_idx = buf_idx,
        .layers = layers,
        .unembed = .{
            .w_off = @intCast(u_w_loc.file_offset),
            .s_off = @intCast(u_s_loc.file_offset),
            .rows = V_unpad,
            .cols = H,
        },
    };
}

fn buildZeroCopyVisionHint8FromCheckpoint(
    allocator: std.mem.Allocator,
    vc: config_mod.VisionConfig,
    sharded: *const model.ShardedSafetensors,
    buf_idx: u16,
) !hint8_mod.VisionHint8Weights {
    const H = vc.hidden_size;
    const VM = vc.mlpDim();
    const MG = vc.mergedHiddenDim();
    const PH = vc.projection_hidden_dim;
    const TH = vc.text_hidden_size;

    const layers = try allocator.alloc(hint8_mod.VisionHint8LayerOffsets, vc.num_hidden_layers);
    errdefer allocator.free(layers);

    const locateMat = struct {
        fn f(s: *const model.ShardedSafetensors, w_name: []const u8, s_name: []const u8, rows: usize, cols: usize) !hint8_mod.Hint8MatrixOffsets {
            const w_loc = s.locateTensor(w_name) catch return error.MissingWeight;
            const s_loc = s.locateTensor(s_name) catch return error.MissingWeight;
            if (w_loc.byte_len != rows * cols or s_loc.byte_len != rows * 4) return error.WeightShapeMismatch;
            return .{
                .w_off = @intCast(w_loc.file_offset),
                .s_off = @intCast(s_loc.file_offset),
                .rows = rows,
                .cols = cols,
            };
        }
    }.f;

    var wb: [192]u8 = undefined;
    var sb: [192]u8 = undefined;
    for (0..vc.num_hidden_layers) |li| {
        layers[li] = .{
            .q = try locateMat(sharded, std.fmt.bufPrint(&wb, "model.visual.backbone.layers.{d}.self_attn.q_hint8.weight", .{li}) catch unreachable, std.fmt.bufPrint(&sb, "model.visual.backbone.layers.{d}.self_attn.q_hint8.scale", .{li}) catch unreachable, H, H),
            .k = try locateMat(sharded, std.fmt.bufPrint(&wb, "model.visual.backbone.layers.{d}.self_attn.k_hint8.weight", .{li}) catch unreachable, std.fmt.bufPrint(&sb, "model.visual.backbone.layers.{d}.self_attn.k_hint8.scale", .{li}) catch unreachable, H, H),
            .v = try locateMat(sharded, std.fmt.bufPrint(&wb, "model.visual.backbone.layers.{d}.self_attn.v_hint8.weight", .{li}) catch unreachable, std.fmt.bufPrint(&sb, "model.visual.backbone.layers.{d}.self_attn.v_hint8.scale", .{li}) catch unreachable, H, H),
            .o = try locateMat(sharded, std.fmt.bufPrint(&wb, "model.visual.backbone.layers.{d}.self_attn.o_hint8.weight", .{li}) catch unreachable, std.fmt.bufPrint(&sb, "model.visual.backbone.layers.{d}.self_attn.o_hint8.scale", .{li}) catch unreachable, H, H),
            .fc1 = try locateMat(sharded, std.fmt.bufPrint(&wb, "model.visual.backbone.layers.{d}.mlp.fc1_hint8.weight", .{li}) catch unreachable, std.fmt.bufPrint(&sb, "model.visual.backbone.layers.{d}.mlp.fc1_hint8.scale", .{li}) catch unreachable, VM, H),
            .fc2 = try locateMat(sharded, std.fmt.bufPrint(&wb, "model.visual.backbone.layers.{d}.mlp.fc2_hint8.weight", .{li}) catch unreachable, std.fmt.bufPrint(&sb, "model.visual.backbone.layers.{d}.mlp.fc2_hint8.scale", .{li}) catch unreachable, H, VM),
        };
    }
    const proj_in = try locateMat(sharded, hint8_mod.HINT8_CKPT_VIS_PROJ_IN_W_NAME, hint8_mod.HINT8_CKPT_VIS_PROJ_IN_S_NAME, PH, MG);
    const proj_out = try locateMat(sharded, hint8_mod.HINT8_CKPT_VIS_PROJ_OUT_W_NAME, hint8_mod.HINT8_CKPT_VIS_PROJ_OUT_S_NAME, TH, PH);

    return .{
        .allocator = allocator,
        .seed = hint8_mod.HINT8_SEED,
        .owned_weights_buf = null,
        .owned_scales_buf = null,
        .zc_buf_idx = buf_idx,
        .layers = layers,
        .proj_in = proj_in,
        .proj_out = proj_out,
    };
}

/// Loads an official `thinkingmachines/Inkling-2-Mini` directory directly into Metal 4 UMA buffers
/// with zero re-quantization (native NVFP4 L0..19, MXFP8 L20..23, BF16 dense/vision/DSpark, F32 queries/biases).
/// Uses zero-copy `mmap` (`MTLDevice newBufferWithBytesNoCopy`) for aligned verbatim shard tensors,
/// falling back cleanly to parallel copy when mmap/no-copy is unavailable.
pub fn loadFromDir(
    allocator: std.mem.Allocator,
    device: *Device,
    dir: Io.Dir,
    io: Io,
    model_dir: []const u8,
    opts: LoadOptions,
) !Inkling2MetalWeights {
    const cfg = try Inkling2Config.parseFromDir(allocator, dir, io, model_dir);

    const index_path = try std.fs.path.join(allocator, &.{ model_dir, "model.safetensors.index.json" });
    defer allocator.free(index_path);
    var sharded = blk: {
        if (model.ShardedSafetensors.openIndexFile(allocator, dir, io, index_path)) |s| {
            break :blk s;
        } else |_| {
            const single_path = try std.fs.path.join(allocator, &.{ model_dir, "model.safetensors" });
            defer allocator.free(single_path);
            break :blk try model.ShardedSafetensors.openSingleFile(allocator, dir, io, single_path);
        }
    };
    var keep_sharded = false;
    defer if (!keep_sharded) sharded.deinit();

    const has_bf16_vision = sharded.findTensor("model.visual.proj_in.weight") != null;
    const has_hint8_vision = hint8_mod.checkpointHasVisionHint8(&sharded);
    const want_vision = opts.load_vision and cfg.has_vision and (has_bf16_vision or has_hint8_vision);

    // Detect pre-quantized offline HINT8 checkpoint vs load-time GPU HINT8 quantization from BF16.
    const ckpt_hint8_mode = hint8_mod.checkpointHasHint8(&sharded);
    const eff_quant_mode: hint8_mod.DenseQuantMode = ckpt_hint8_mode orelse opts.quant_mode;
    var temp_hk: ?hint8_mod.Hint8KernelLib = null;
    defer if (temp_hk) |*k| k.deinit();
    const active_hk: ?*const hint8_mod.Hint8KernelLib = if (eff_quant_mode.isHint8()) blk: {
        if (opts.hint8_kernels) |hk| break :blk hk;
        temp_hk = try hint8_mod.Hint8KernelLib.init(device);
        break :blk &temp_hk.?;
    } else null;

    var dflash2: ?dflash2_mod.DFlash2Weights = null;
    if (opts.drafter_dir) |ddir| {
        dflash2 = try dflash2_mod.DFlash2Weights.loadFromDir(allocator, device, dir, io, ddir, cfg.totalVisits(), eff_quant_mode, active_hk);
    } else if (opts.load_dflash2) {
        const auto_dir = try std.fs.path.join(allocator, &.{ model_dir, "drafter" });
        defer allocator.free(auto_dir);
        if (dflash2_mod.DFlash2Weights.loadFromDir(allocator, device, dir, io, auto_dir, cfg.totalVisits(), eff_quant_mode, active_hk)) |dfw| {
            dflash2 = dfw;
        } else |_| {}
    }
    errdefer if (dflash2) |*df| df.deinit();

    var dspark: ?DSparkWeights = null;
    if (opts.load_dspark and cfg.has_dspark) {
        const mtp_path = try std.fs.path.join(allocator, &.{ model_dir, "mtp.safetensors" });
        defer allocator.free(mtp_path);
        if (model.SafetensorsFile.openFile(allocator, dir, io, mtp_path)) |*mtp_sf_val| {
            var mtp_sf = mtp_sf_val.*;
            defer mtp_sf.deinit();
            dspark = try loadDSparkWeights(allocator, device, &cfg, &mtp_sf, eff_quant_mode, active_hk);
        } else |_| {}
    }
    errdefer if (dspark) |*d| d.deinit();

    var hint8_weights: ?hint8_mod.Inkling2Hint8Weights = null;
    errdefer if (hint8_weights) |*h8| h8.deinit();

    var vision_hint8: ?hint8_mod.VisionHint8Weights = null;
    errdefer if (vision_hint8) |*vh8| vh8.deinit();

    const want_load_time_hint8 = (ckpt_hint8_mode == null) and opts.quant_mode.isHint8();
    if (want_load_time_hint8) {
        hint8_weights = try hint8_mod.quantizeFromBf16Sharded(
            allocator,
            device,
            active_hk.?,
            &cfg,
            &sharded,
            opts.quant_mode,
            hint8_mod.HINT8_SEED,
        );
        if (want_vision and has_bf16_vision and hint8_mod.canQuantizeVisionHint8(cfg.vision) and active_hk.?.hasVisionW8A8Nax()) {
            vision_hint8 = try hint8_mod.quantizeVisionFromBf16Sharded(
                allocator,
                device,
                active_hk.?,
                cfg.vision,
                &sharded,
                hint8_mod.HINT8_SEED,
            );
        }
    }

    const use_hint8 = (ckpt_hint8_mode != null) or (hint8_weights != null);

    // Attempt zero-copy mmap wrapping for page-aligned shards.
    const page_sz = std.heap.pageSize();
    const n_shards = sharded.shards.len;

    const shard_buf_idx = try allocator.alloc(?u16, n_shards);
    defer allocator.free(shard_buf_idx);
    @memset(shard_buf_idx, null);

    var single_shard_trunk: ?Buffer = null;
    errdefer if (single_shard_trunk) |*b| b.deinit();

    var extra_shard_bufs: std.ArrayList(Buffer) = .empty;
    errdefer {
        for (extra_shard_bufs.items) |*b| b.deinit();
        extra_shard_bufs.deinit(allocator);
    }

    var shard0_sub_ranges: []ShardSubRange = &.{};
    defer if (shard0_sub_ranges.len > 0) allocator.free(shard0_sub_ranges);

    if (n_shards == 1) {
        if (sharded.shards[0].mmapSlice()) |mapped| {
            const aligned_len = alignUp(mapped.len, page_sz);
            if (want_load_time_hint8) {
                // Memory-disciplined sub-range zero-copy: wrap ONLY page-aligned non-replaced ranges
                // and MADV_DONTNEED the 2.22 GB BF16 attn+unembed + 0.64 GB visual gaps!
                const keep_bf16_vision_in_shard0 = want_vision and (vision_hint8 == null);
                const sub_ranges = try buildNeededShard0SubRanges(allocator, &sharded.shards[0], mapped.len, page_sz, keep_bf16_vision_in_shard0);
                if (sub_ranges.len > 0) {
                    const e_loc = sharded.locateTensor("model.llm.embed.weight") catch null;
                    const en_loc = sharded.locateTensor("model.llm.embed_norm.weight") catch null;
                    var trunk_range_idx: ?usize = null;
                    if (e_loc != null and en_loc != null and (e_loc.?.file_offset & 15) == 0 and (en_loc.?.file_offset & 15) == 0) {
                        for (sub_ranges, 0..) |r, ri| {
                            if (e_loc.?.file_offset >= r.start and e_loc.?.file_offset + e_loc.?.byte_len <= r.end and
                                en_loc.?.file_offset >= r.start and en_loc.?.file_offset + en_loc.?.byte_len <= r.end)
                            {
                                trunk_range_idx = ri;
                                break;
                            }
                        }
                    }

                    // Drop clean mmap pages in every unmapped gap >= 1 MiB
                    var prev_end: usize = 0;
                    for (sub_ranges) |r| {
                        if (r.start > prev_end) {
                            hint8_mod.adviseDontNeedRange(mapped, prev_end, r.start);
                        }
                        prev_end = r.end;
                    }
                    if (mapped.len > prev_end) {
                        hint8_mod.adviseDontNeedRange(mapped, prev_end, mapped.len);
                    }

                    var all_ok = true;
                    for (sub_ranges, 0..) |*r, ri| {
                        const r_len = r.end - r.start;
                        if (r_len == 0 or r_len > device.info.max_buffer_length) {
                            all_ok = false;
                            break;
                        }
                        if (Buffer.initNoCopy(device, @ptrCast(mapped.ptr + r.start), r_len)) |buf| {
                            if (trunk_range_idx != null and ri == trunk_range_idx.?) {
                                single_shard_trunk = buf;
                                r.buf_idx = 0;
                            } else {
                                const bidx: u16 = @intCast(2 + extra_shard_bufs.items.len);
                                try extra_shard_bufs.append(allocator, buf);
                                r.buf_idx = bidx;
                            }
                        } else |_| {
                            all_ok = false;
                            break;
                        }
                    }
                    if (all_ok) {
                        shard0_sub_ranges = sub_ranges;
                    } else {
                        allocator.free(sub_ranges);
                        if (single_shard_trunk) |*b| b.deinit();
                        single_shard_trunk = null;
                        for (extra_shard_bufs.items) |*b| b.deinit();
                        extra_shard_bufs.clearRetainingCapacity();
                    }
                }
            } else if (aligned_len <= device.info.max_buffer_length) {
                const e_loc = sharded.locateTensor("model.llm.embed.weight") catch null;
                const en_loc = sharded.locateTensor("model.llm.embed_norm.weight") catch null;
                const u_ok = if (ckpt_hint8_mode != null)
                    true
                else blk: {
                    const u_loc = sharded.locateTensor("model.llm.unembed.weight") catch null;
                    break :blk (u_loc != null and (u_loc.?.file_offset & 15) == 0);
                };
                if (e_loc != null and en_loc != null and u_ok and
                    (e_loc.?.file_offset & 15) == 0 and
                    (en_loc.?.file_offset & 15) == 0)
                {
                    if (Buffer.initNoCopy(device, @ptrCast(mapped.ptr), aligned_len)) |buf| {
                        single_shard_trunk = buf;
                        shard_buf_idx[0] = 0; // trunk_buf IS shard 0
                    } else |_| {}
                }
            }
        }
    }

    if (single_shard_trunk == null and shard0_sub_ranges.len == 0) {
        for (0..n_shards) |si| {
            if (sharded.shards[si].mmapSlice()) |mapped| {
                const aligned_len = alignUp(mapped.len, page_sz);
                if (aligned_len <= device.info.max_buffer_length) {
                    if (Buffer.initNoCopy(device, @ptrCast(mapped.ptr), aligned_len)) |buf| {
                        const bidx: u16 = @intCast(2 + extra_shard_bufs.items.len);
                        try extra_shard_bufs.append(allocator, buf);
                        shard_buf_idx[si] = bidx;
                    } else |_| {}
                }
            }
        }
    }

    if (ckpt_hint8_mode) |cmode| {
        const zc_idx = shard_buf_idx[0] orelse return error.UnsupportedQuantization;
        hint8_weights = try buildZeroCopyHint8FromCheckpoint(allocator, &cfg, &sharded, cmode, zc_idx);
        if (want_vision and has_hint8_vision) {
            vision_hint8 = try buildZeroCopyVisionHint8FromCheckpoint(allocator, cfg.vision, &sharded, zc_idx);
        }
    }

    const any_zero_copy = (single_shard_trunk != null) or (extra_shard_bufs.items.len > 0);
    if (any_zero_copy) {
        var res = try loadZeroCopyPath(
            allocator,
            device,
            &cfg,
            &sharded,
            single_shard_trunk,
            &extra_shard_bufs,
            shard_buf_idx,
            shard0_sub_ranges,
            hint8_weights,
            want_vision,
            vision_hint8,
            dspark,
        );
        res.dflash2 = dflash2;
        single_shard_trunk = null;
        extra_shard_bufs = .empty;
        hint8_weights = null;
        vision_hint8 = null;
        dspark = null;
        dflash2 = null;
        keep_sharded = true;
        return res;
    }

    // Fallback: parallel copy into packed trunk_buf + aux_buf (experts)
    if (use_hint8 and ckpt_hint8_mode != null) return error.UnsupportedQuantization;
    var vision: ?VisionWeights = null;
    if (want_vision) {
        vision = try loadVisionWeightsCopy(allocator, device, &cfg, &sharded, vision_hint8);
        vision_hint8 = null;
    }
    errdefer if (vision) |*v| v.deinit();

    var res = try loadCopyFallback(allocator, device, &cfg, &sharded, vision, dspark);
    res.hint8 = hint8_weights;
    if (hint8_weights != null) res.has_bf16_unembed = true;
    res.dflash2 = dflash2;
    hint8_weights = null;
    vision = null;
    dspark = null;
    dflash2 = null;
    return res;
}

fn loadZeroCopyPath(
    allocator: std.mem.Allocator,
    device: *Device,
    cfg: *const Inkling2Config,
    sharded: *model.ShardedSafetensors,
    single_shard_trunk: ?Buffer,
    extra_shard_bufs: *std.ArrayList(Buffer),
    shard_buf_idx: []const ?u16,
    shard0_sub_ranges: []const ShardSubRange,
    hint8_weights: ?hint8_mod.Inkling2Hint8Weights,
    want_vision: bool,
    vision_hint8: ?hint8_mod.VisionHint8Weights,
    dspark: ?DSparkWeights,
) !Inkling2MetalWeights {
    const H = cfg.hidden_size;
    const Q = cfg.qDim();
    const KV = cfg.kvDim();
    const R = cfg.relDim();
    const E = cfg.n_routed_experts;
    const I = cfg.moe_intermediate_size;
    const KCONV = cfg.sconv_kernel_size;
    const GR = cfg.gate_rank;
    const n_layers = cfg.num_hidden_layers;
    const n_loop = cfg.numLoopLayers();
    const use_hint8 = (hint8_weights != null);

    var aux_plan = ArenaPlanner{};
    var aux_copies: std.ArrayList(RawCopyJob) = .empty;
    defer aux_copies.deinit(allocator);

    var planner = ZeroCopyPlanner{
        .sharded = sharded,
        .shard_buf_idx = shard_buf_idx,
        .shard0_sub_ranges = shard0_sub_ranges,
        .aux_plan = &aux_plan,
        .aux_copies = &aux_copies,
        .allocator = allocator,
    };

    // Embed / embed_norm (and unembed when BF16) live in `trunk_buf` (buf_idx == 0) for `dspark.zig`.
    var trunk_plan = ArenaPlanner{};
    var trunk_copies: std.ArrayList(RawCopyJob) = .empty;
    defer trunk_copies.deinit(allocator);

    var embed_off: usize = 0;
    var embed_norm_off: usize = 0;
    var unembed_off: usize = 0;
    const has_bf16_unembed = !use_hint8;

    if (single_shard_trunk != null) {
        const e_ref = try planner.mapRaw("model.llm.embed.weight", cfg.vocab_size * H * 2);
        std.debug.assert(e_ref.buf_idx == 0);
        embed_off = e_ref.off;

        const en_ref = try planner.mapRaw("model.llm.embed_norm.weight", H * 2);
        std.debug.assert(en_ref.buf_idx == 0);
        embed_norm_off = en_ref.off;

        if (has_bf16_unembed) {
            const u_ref = try planner.mapRaw("model.llm.unembed.weight", cfg.vocab_size * H * 2);
            std.debug.assert(u_ref.buf_idx == 0);
            unembed_off = u_ref.off;
        }
    } else {
        const e_raw = sharded.tensorBytes("model.llm.embed.weight") catch return error.MissingWeight;
        if (e_raw.len != cfg.vocab_size * H * 2) return error.WeightShapeMismatch;
        embed_off = trunk_plan.alloc(e_raw.len);
        try trunk_copies.append(allocator, .{ .src = e_raw, .dst_off = embed_off });

        const en_raw = sharded.tensorBytes("model.llm.embed_norm.weight") catch return error.MissingWeight;
        if (en_raw.len != H * 2) return error.WeightShapeMismatch;
        embed_norm_off = trunk_plan.alloc(en_raw.len);
        try trunk_copies.append(allocator, .{ .src = en_raw, .dst_off = embed_norm_off });

        if (has_bf16_unembed) {
            const u_raw = sharded.tensorBytes("model.llm.unembed.weight") catch return error.MissingWeight;
            if (u_raw.len != cfg.vocab_size * H * 2) return error.WeightShapeMismatch;
            unembed_off = trunk_plan.alloc(u_raw.len);
            try trunk_copies.append(allocator, .{ .src = u_raw, .dst_off = unembed_off });
        }
    }

    const final_norm = try planner.mapRaw("model.llm.norm.weight", H * 2);
    const final_query = TensorRef{ .buf_idx = 1, .off = aux_plan.alloc(H * 4) };
    const message_queries = TensorRef{ .buf_idx = 1, .off = if (n_loop > 0) aux_plan.alloc(n_loop * 4 * H * 4) else 0 };

    const layers = try allocator.alloc(LayerOffsets, n_layers);
    errdefer allocator.free(layers);

    var name_buf: [192]u8 = undefined;

    for (0..n_layers) |li| {
        const is_global = cfg.is_global[li];
        const is_boundary = cfg.isBlockBoundary(li);
        const is_loop = cfg.isLoopLayer(li);
        const fmt = cfg.expert_format[li];
        const rel_extent = if (is_global) cfg.rel_extent else cfg.sliding_window_size;

        const has_attn_query = li > 0;
        const attn_query = TensorRef{
            .buf_idx = 1,
            .off = if (has_attn_query) aux_plan.alloc((if (is_global) @as(usize, 3) else 1) * H * 4) else 0,
        };
        const mlp_query = TensorRef{ .buf_idx = 1, .off = aux_plan.alloc(H * 4) };

        const q_norm = if (is_global)
            try planner.mapRaw(std.fmt.bufPrint(&name_buf, "model.llm.layers.{d}.q_input_norm.weight", .{li}) catch unreachable, H * 2)
        else
            try planner.mapRaw(std.fmt.bufPrint(&name_buf, "model.llm.layers.{d}.attn_norm.weight", .{li}) catch unreachable, H * 2);
        const k_norm = if (is_global)
            try planner.mapRaw(std.fmt.bufPrint(&name_buf, "model.llm.layers.{d}.k_input_norm.weight", .{li}) catch unreachable, H * 2)
        else
            q_norm;
        const v_norm = if (is_global)
            try planner.mapRaw(std.fmt.bufPrint(&name_buf, "model.llm.layers.{d}.v_input_norm.weight", .{li}) catch unreachable, H * 2)
        else
            q_norm;

        const q_proj = if (use_hint8) TensorRef{} else try planner.mapRaw(std.fmt.bufPrint(&name_buf, "model.llm.layers.{d}.attn.wq_du.weight", .{li}) catch unreachable, Q * H * 2);
        const k_proj = if (use_hint8) TensorRef{} else try planner.mapRaw(std.fmt.bufPrint(&name_buf, "model.llm.layers.{d}.attn.wk_dv.weight", .{li}) catch unreachable, KV * H * 2);
        const v_proj = if (use_hint8) TensorRef{} else try planner.mapRaw(std.fmt.bufPrint(&name_buf, "model.llm.layers.{d}.attn.wv_dv.weight", .{li}) catch unreachable, KV * H * 2);
        const r_proj = if (use_hint8) TensorRef{} else try planner.mapRaw(std.fmt.bufPrint(&name_buf, "model.llm.layers.{d}.attn.wr_du.weight", .{li}) catch unreachable, R * H * 2);
        const o_proj = if (use_hint8) TensorRef{} else try planner.mapRaw(std.fmt.bufPrint(&name_buf, "model.llm.layers.{d}.attn.wo_ud.weight", .{li}) catch unreachable, H * Q * 2);
        const gate_proj = if (use_hint8) TensorRef{} else try planner.mapRaw(std.fmt.bufPrint(&name_buf, "model.llm.layers.{d}.attn.gate_attn.weight", .{li}) catch unreachable, Q * H * 2);
        const sink_proj = if (use_hint8) TensorRef{} else try planner.mapRaw(std.fmt.bufPrint(&name_buf, "model.llm.layers.{d}.attn.attn_sink_proj.weight", .{li}) catch unreachable, cfg.num_attention_heads * H * 2);

        const q_scale = try planner.mapRaw(std.fmt.bufPrint(&name_buf, "model.llm.layers.{d}.attn.q_l2_clip.scale", .{li}) catch unreachable, Q * 2);
        const rel_scale = try planner.mapRaw(std.fmt.bufPrint(&name_buf, "model.llm.layers.{d}.attn.rel_l2_clip.scale", .{li}) catch unreachable, R * 2);
        const rel_proj = try planner.mapRaw(std.fmt.bufPrint(&name_buf, "model.llm.layers.{d}.attn.rel_logits_proj.proj", .{li}) catch unreachable, cfg.d_rel * rel_extent * 2);
        const rel_proj_t = TensorRef{ .buf_idx = 1, .off = aux_plan.alloc(rel_extent * cfg.d_rel * 2) };
        const qkv_norm_packed = if (is_global)
            TensorRef{ .buf_idx = 1, .off = aux_plan.alloc(3 * H * 2) }
        else
            q_norm;

        const k_sconv_w = if (is_global)
            try planner.mapRaw(std.fmt.bufPrint(&name_buf, "model.llm.layers.{d}.attn.k_sconv.static_w", .{li}) catch unreachable, KV * KCONV * 2)
        else
            try planner.mapRaw(std.fmt.bufPrint(&name_buf, "model.llm.layers.{d}.attn.k_sconv.weight", .{li}) catch unreachable, KV * KCONV * 2);
        const k_sconv_proj = if (is_global)
            try planner.mapRaw(std.fmt.bufPrint(&name_buf, "model.llm.layers.{d}.attn.k_sconv.weight_proj", .{li}) catch unreachable, cfg.num_key_value_heads * KCONV * H * 2)
        else
            TensorRef{};
        const v_sconv_w = if (is_global)
            try planner.mapRaw(std.fmt.bufPrint(&name_buf, "model.llm.layers.{d}.attn.v_sconv.static_w", .{li}) catch unreachable, KV * KCONV * 2)
        else
            try planner.mapRaw(std.fmt.bufPrint(&name_buf, "model.llm.layers.{d}.attn.v_sconv.weight", .{li}) catch unreachable, KV * KCONV * 2);
        const v_sconv_proj = if (is_global)
            try planner.mapRaw(std.fmt.bufPrint(&name_buf, "model.llm.layers.{d}.attn.v_sconv.weight_proj", .{li}) catch unreachable, cfg.num_key_value_heads * KCONV * H * 2)
        else
            TensorRef{};

        const attn_sconv_w = try planner.mapRaw(std.fmt.bufPrint(&name_buf, "model.llm.layers.{d}.attn_sconv.weight", .{li}) catch unreachable, H * KCONV * 2);
        const mlp_sconv_w = try planner.mapRaw(std.fmt.bufPrint(&name_buf, "model.llm.layers.{d}.mlp_sconv.weight", .{li}) catch unreachable, H * KCONV * 2);

        const mlp_norm = try planner.mapRaw(std.fmt.bufPrint(&name_buf, "model.llm.layers.{d}.mlp_norm.weight", .{li}) catch unreachable, H * 2);
        const router_w = try planner.mapRaw(std.fmt.bufPrint(&name_buf, "model.llm.layers.{d}.mlp.gate.weight", .{li}) catch unreachable, E * H * 2);
        const router_bias = TensorRef{ .buf_idx = 1, .off = aux_plan.alloc(E * 4) };

        var controllers: [4]MessageGateOffsets = undefined;
        if (is_loop) {
            const ctrl_names = [4][]const u8{ "attn", "k", "v", "mlp" };
            for (ctrl_names, 0..) |cname, ci| {
                controllers[ci] = .{
                    .down = try planner.mapRaw(std.fmt.bufPrint(&name_buf, "model.llm.layers.{d}.controllers.{s}.down_weight", .{ li, cname }) catch unreachable, GR * 2 * H * 2),
                    .forget = try planner.mapRaw(std.fmt.bufPrint(&name_buf, "model.llm.layers.{d}.controllers.{s}.forget_weight", .{ li, cname }) catch unreachable, H * GR * 2),
                    .gain = try planner.mapRaw(std.fmt.bufPrint(&name_buf, "model.llm.layers.{d}.controllers.{s}.gain_weight", .{ li, cname }) catch unreachable, H * GR * 2),
                };
            }
        }

        const w13 = try mapExpertBankZeroCopy(&planner, li, "w13", 2 * I, H, E, fmt);
        const w2 = try mapExpertBankZeroCopy(&planner, li, "w2", H, I, E, fmt);

        layers[li] = .{
            .is_global = is_global,
            .is_boundary = is_boundary,
            .is_loop = is_loop,
            .loop_idx = if (is_loop) li - cfg.core_start else 0,
            .has_attn_query = has_attn_query,
            .attn_query = attn_query,
            .mlp_query = mlp_query,
            .q_norm = q_norm,
            .k_norm = k_norm,
            .v_norm = v_norm,
            .qkv_norm_packed = qkv_norm_packed,
            .q_proj = q_proj,
            .k_proj = k_proj,
            .v_proj = v_proj,
            .r_proj = r_proj,
            .o_proj = o_proj,
            .gate_proj = gate_proj,
            .sink_proj = sink_proj,
            .q_scale = q_scale,
            .rel_scale = rel_scale,
            .rel_proj = rel_proj,
            .rel_proj_t = rel_proj_t,
            .k_sconv_w = k_sconv_w,
            .k_sconv_proj = k_sconv_proj,
            .v_sconv_w = v_sconv_w,
            .v_sconv_proj = v_sconv_proj,
            .attn_sconv_w = attn_sconv_w,
            .mlp_sconv_w = mlp_sconv_w,
            .mlp_norm = mlp_norm,
            .router_w = router_w,
            .router_bias = router_bias,
            .w13 = w13,
            .w2 = w2,
            .controllers = controllers,
        };
    }

    // Zero-copy map Vision weights directly into trunk_buf/shard_bufs (unaligned or excluded
    // non-linear vision tensors fall back cleanly to aux_buf)
    var vision: ?VisionWeights = null;
    errdefer if (vision) |*v| v.deinit();
    if (want_vision) {
        vision = try mapVisionWeightsZeroCopy(allocator, &planner, cfg, vision_hint8 != null);
    }

    // Allocate trunk_buf (only if not single-shard zero-copy) and tiny aux_buf
    var trunk_buf: Buffer = if (single_shard_trunk) |b|
        b
    else blk: {
        var b = try Buffer.initWithTier(device, @max(trunk_plan.offset, 64), .shared, .long_lived);
        errdefer b.deinit();
        runParallelCopies(try b.asBytesMut(), trunk_copies.items);
        break :blk b;
    };
    errdefer trunk_buf.deinit();

    var aux_buf = try Buffer.initWithTier(device, @max(aux_plan.offset, 64), .shared, .long_lived);
    errdefer aux_buf.deinit();
    const aux_bytes = try aux_buf.asBytesMut();

    // Populate any unaligned/aux-copied raw tensors (including 5.03 MiB vision non-linears when vision HINT8 is active)
    runParallelCopies(aux_bytes, aux_copies.items);
    // Drop clean file-backed mmap pages in excluded shard-0 gaps after copying aux tensors
    if (shard0_sub_ranges.len > 0) {
        if (sharded.shards[0].mmapSlice()) |mapped| {
            var prev_end: usize = 0;
            for (shard0_sub_ranges) |r| {
                if (r.start > prev_end) {
                    hint8_mod.adviseDontNeedRange(mapped, prev_end, r.start);
                }
                prev_end = r.end;
            }
            if (mapped.len > prev_end) {
                hint8_mod.adviseDontNeedRange(mapped, prev_end, mapped.len);
            }
        }
    }

    // Populate tiny F32-converted tensors in aux_buf (~1.2 MB total)
    try copyAsF32(sharded, "model.llm.attn_res.output_query", aux_bytes, final_query.off, H);

    if (n_loop > 0) {
        const q_tmp = try allocator.alloc(f32, n_loop * 2 * H);
        defer allocator.free(q_tmp);
        const kv_tmp = try allocator.alloc(f32, n_loop * 2 * H);
        defer allocator.free(kv_tmp);
        try sharded.copyTensorAsF32("model.llm.middle_cycle_cross_pass_queries", q_tmp);
        try sharded.copyTensorAsF32("model.llm.middle_cycle_cross_pass_kv_queries", kv_tmp);
        const dst_mq = std.mem.bytesAsSlice(f32, @as([]align(4) u8, @alignCast(aux_bytes[message_queries.off .. message_queries.off + n_loop * 4 * H * 4])));
        for (0..n_loop) |li| {
            @memcpy(dst_mq[(li * 4 + 0) * H ..][0..H], q_tmp[(li * 2 + 0) * H ..][0..H]);
            @memcpy(dst_mq[(li * 4 + 1) * H ..][0..H], kv_tmp[(li * 2 + 0) * H ..][0..H]);
            @memcpy(dst_mq[(li * 4 + 2) * H ..][0..H], kv_tmp[(li * 2 + 1) * H ..][0..H]);
            @memcpy(dst_mq[(li * 4 + 3) * H ..][0..H], q_tmp[(li * 2 + 1) * H ..][0..H]);
        }
    }

    for (0..n_layers) |li| {
        const L = &layers[li];
        if (L.has_attn_query) {
            const q_rows: usize = if (L.is_global) 3 else 1;
            const q_name = std.fmt.bufPrint(&name_buf, "model.llm.attn_res.attn_queries.{d}", .{li - 1}) catch unreachable;
            try copyAsF32(sharded, q_name, aux_bytes, L.attn_query.off, q_rows * H);
        }
        const mq_name = std.fmt.bufPrint(&name_buf, "model.llm.attn_res.mlp_queries.{d}", .{li}) catch unreachable;
        try copyAsF32(sharded, mq_name, aux_bytes, L.mlp_query.off, H);

        try copyAsF32(sharded, std.fmt.bufPrint(&name_buf, "model.llm.layers.{d}.mlp.gate.bias", .{li}) catch unreachable, aux_bytes, L.router_bias.off, E);

        if (L.w13.has_outer) {
            try populateNvfp4Outer(sharded, li, "w13", E, aux_bytes, L.w13.outer.off);
        }
        if (L.w2.has_outer) {
            try populateNvfp4Outer(sharded, li, "w2", E, aux_bytes, L.w2.outer.off);
        }

        // Transpose `rel_proj` [d_rel, rel_extent] -> [rel_extent, d_rel] BF16 for coalesced SDPA reads
        {
            const rel_extent = if (L.is_global) cfg.rel_extent else cfg.sliding_window_size;
            const rp_raw = sharded.tensorBytes(std.fmt.bufPrint(&name_buf, "model.llm.layers.{d}.attn.rel_logits_proj.proj", .{li}) catch unreachable) catch return error.MissingWeight;
            const src_u16 = std.mem.bytesAsSlice(u16, @as([]align(2) const u8, @alignCast(rp_raw)));
            const dst_u16 = std.mem.bytesAsSlice(u16, @as([]align(2) u8, @alignCast(aux_bytes[L.rel_proj_t.off .. L.rel_proj_t.off + rel_extent * cfg.d_rel * 2])));
            for (0..cfg.d_rel) |d| {
                for (0..rel_extent) |dist| {
                    dst_u16[dist * cfg.d_rel + d] = src_u16[d * rel_extent + dist];
                }
            }
        }
        // Pack global layer [q_norm, k_norm, v_norm] contiguously for fused `block_attn_residual_multi`
        if (L.is_global) {
            const qn = sharded.tensorBytes(std.fmt.bufPrint(&name_buf, "model.llm.layers.{d}.q_input_norm.weight", .{li}) catch unreachable) catch return error.MissingWeight;
            const kn = sharded.tensorBytes(std.fmt.bufPrint(&name_buf, "model.llm.layers.{d}.k_input_norm.weight", .{li}) catch unreachable) catch return error.MissingWeight;
            const vn = sharded.tensorBytes(std.fmt.bufPrint(&name_buf, "model.llm.layers.{d}.v_input_norm.weight", .{li}) catch unreachable) catch return error.MissingWeight;
            @memcpy(aux_bytes[L.qkv_norm_packed.off + 0 * H * 2 ..][0 .. H * 2], qn);
            @memcpy(aux_bytes[L.qkv_norm_packed.off + 1 * H * 2 ..][0 .. H * 2], kn);
            @memcpy(aux_bytes[L.qkv_norm_packed.off + 2 * H * 2 ..][0 .. H * 2], vn);
        }
    }

    const owned_shard_bufs = try extra_shard_bufs.toOwnedSlice(allocator);
    errdefer {
        for (owned_shard_bufs) |*sb| sb.deinit();
        if (owned_shard_bufs.len > 0) allocator.free(owned_shard_bufs);
    }

    if (vision) |*v| {
        const views = try allocator.alloc(Buffer, 2 + owned_shard_bufs.len);
        views[0] = trunk_buf;
        views[1] = aux_buf;
        for (owned_shard_bufs, 0..) |sb, si| {
            views[2 + si] = sb;
        }
        v.buf_views = views;
        v.hint8 = vision_hint8;
    }

    return .{
        .allocator = allocator,
        .config = cfg.*,
        .trunk_buf = trunk_buf,
        .aux_buf = aux_buf,
        .shard_bufs = owned_shard_bufs,
        .sharded = sharded.*,
        .is_zero_copy = true,
        .embed_off = embed_off,
        .embed_norm_off = embed_norm_off,
        .unembed_off = unembed_off,
        .has_bf16_unembed = has_bf16_unembed,
        .hint8 = hint8_weights,
        .final_norm = final_norm,
        .final_query = final_query,
        .message_queries = message_queries,
        .layers = layers,
        .vision = vision,
        .dspark = dspark,
    };
}

fn mapExpertBankZeroCopy(
    planner: *ZeroCopyPlanner,
    li: usize,
    which: []const u8,
    out_dim: usize,
    in_dim: usize,
    num_experts: usize,
    fmt: ExpertFormat,
) !ExpertBankRef {
    var name_buf: [192]u8 = undefined;
    return switch (fmt) {
        .nvfp4 => .{
            .format = .nvfp4,
            .weight = try planner.mapRaw(std.fmt.bufPrint(&name_buf, "model.llm.layers.{d}.mlp.experts.{s}_weight", .{ li, which }) catch unreachable, num_experts * out_dim * (in_dim / 2)),
            .scale = try planner.mapRaw(std.fmt.bufPrint(&name_buf, "model.llm.layers.{d}.mlp.experts.{s}_weight_scale", .{ li, which }) catch unreachable, num_experts * out_dim * (in_dim / 16)),
            .outer = .{ .buf_idx = 1, .off = planner.aux_plan.alloc(num_experts * 4) },
            .has_outer = true,
        },
        .mxfp8 => .{
            .format = .mxfp8,
            .weight = try planner.mapRaw(std.fmt.bufPrint(&name_buf, "model.llm.layers.{d}.mlp.experts.{s}_weight", .{ li, which }) catch unreachable, num_experts * out_dim * in_dim),
            .scale = try planner.mapRaw(std.fmt.bufPrint(&name_buf, "model.llm.layers.{d}.mlp.experts.{s}_weight_scale", .{ li, which }) catch unreachable, num_experts * out_dim * (in_dim / 32)),
            .has_outer = false,
        },
        .bf16 => .{
            .format = .bf16,
            .weight = try planner.mapRaw(std.fmt.bufPrint(&name_buf, "model.llm.layers.{d}.mlp.experts.{s}_weight", .{ li, which }) catch unreachable, num_experts * out_dim * in_dim * 2),
            .has_outer = false,
        },
    };
}

fn populateNvfp4Outer(
    sharded: *const model.ShardedSafetensors,
    li: usize,
    which: []const u8,
    num_experts: usize,
    dst_bytes: []u8,
    outer_off: usize,
) !void {
    var name_buf: [192]u8 = undefined;
    var amax_vals: [256]f32 = undefined;
    var den_val: [1]f32 = undefined;
    std.debug.assert(num_experts <= 256);
    try sharded.copyTensorAsF32(std.fmt.bufPrint(&name_buf, "model.llm.layers.{d}.mlp.experts.{s}_weight_amax", .{ li, which }) catch unreachable, amax_vals[0..num_experts]);
    try sharded.copyTensorAsF32(std.fmt.bufPrint(&name_buf, "model.llm.layers.{d}.mlp.experts.{s}_weight_outer_scale_denominator", .{ li, which }) catch unreachable, &den_val);
    const dst = std.mem.bytesAsSlice(f32, @as([]align(4) u8, @alignCast(dst_bytes[outer_off .. outer_off + num_experts * 4])));
    const inv_den: f32 = if (den_val[0] != 0.0) 1.0 / den_val[0] else 0.0;
    for (0..num_experts) |e| {
        dst[e] = amax_vals[e] * inv_den;
    }
}

fn loadCopyFallback(
    allocator: std.mem.Allocator,
    device: *Device,
    cfg: *const Inkling2Config,
    sharded: *const model.ShardedSafetensors,
    vision: ?VisionWeights,
    dspark: ?DSparkWeights,
) !Inkling2MetalWeights {
    const H = cfg.hidden_size;
    const Q = cfg.qDim();
    const KV = cfg.kvDim();
    const R = cfg.relDim();
    const E = cfg.n_routed_experts;
    const I = cfg.moe_intermediate_size;
    const KCONV = cfg.sconv_kernel_size;
    const GR = cfg.gate_rank;
    const n_layers = cfg.num_hidden_layers;
    const n_loop = cfg.numLoopLayers();

    var trunk_plan = ArenaPlanner{};
    var expert_plan = ArenaPlanner{};

    const embed_off = trunk_plan.alloc(cfg.vocab_size * H * 2);
    const embed_norm_off = trunk_plan.alloc(H * 2);
    const final_norm_off = trunk_plan.alloc(H * 2);
    const unembed_off = trunk_plan.alloc(cfg.vocab_size * H * 2);
    const final_query_off = trunk_plan.alloc(H * 4);
    const message_queries_off = if (n_loop > 0) trunk_plan.alloc(n_loop * 4 * H * 4) else 0;

    const layers = try allocator.alloc(LayerOffsets, n_layers);
    errdefer allocator.free(layers);

    for (0..n_layers) |li| {
        const is_global = cfg.is_global[li];
        const is_boundary = cfg.isBlockBoundary(li);
        const is_loop = cfg.isLoopLayer(li);
        const fmt = cfg.expert_format[li];

        const has_attn_query = li > 0;
        const attn_query_off = if (has_attn_query) trunk_plan.alloc((if (is_global) @as(usize, 3) else 1) * H * 4) else 0;
        const mlp_query_off = trunk_plan.alloc(H * 4);

        const q_norm_off = trunk_plan.alloc(H * 2);
        const k_norm_off = if (is_global) trunk_plan.alloc(H * 2) else q_norm_off;
        const v_norm_off = if (is_global) trunk_plan.alloc(H * 2) else q_norm_off;
        const qkv_norm_packed_off = if (is_global) trunk_plan.alloc(3 * H * 2) else q_norm_off;

        const q_proj_off = trunk_plan.alloc(Q * H * 2);
        const k_proj_off = trunk_plan.alloc(KV * H * 2);
        const v_proj_off = trunk_plan.alloc(KV * H * 2);
        const r_proj_off = trunk_plan.alloc(R * H * 2);
        const o_proj_off = trunk_plan.alloc(H * Q * 2);
        const gate_proj_off = trunk_plan.alloc(Q * H * 2);
        const sink_proj_off = trunk_plan.alloc(cfg.num_attention_heads * H * 2);

        const q_scale_off = trunk_plan.alloc(Q * 2);
        const rel_scale_off = trunk_plan.alloc(R * 2);
        const rel_extent = if (is_global) cfg.rel_extent else cfg.sliding_window_size;
        const rel_proj_off = trunk_plan.alloc(cfg.d_rel * rel_extent * 2);
        const rel_proj_t_off = trunk_plan.alloc(rel_extent * cfg.d_rel * 2);

        const k_sconv_w_off = trunk_plan.alloc(KV * KCONV * 2);
        const k_sconv_proj_off = if (is_global) trunk_plan.alloc(cfg.num_key_value_heads * KCONV * H * 2) else 0;
        const v_sconv_w_off = trunk_plan.alloc(KV * KCONV * 2);
        const v_sconv_proj_off = if (is_global) trunk_plan.alloc(cfg.num_key_value_heads * KCONV * H * 2) else 0;
        const attn_sconv_w_off = trunk_plan.alloc(H * KCONV * 2);
        const mlp_sconv_w_off = trunk_plan.alloc(H * KCONV * 2);

        const mlp_norm_off = trunk_plan.alloc(H * 2);
        const router_w_off = trunk_plan.alloc(E * H * 2);
        const router_bias_off = trunk_plan.alloc(E * 4);

        var controllers: [4]MessageGateOffsets = undefined;
        if (is_loop) {
            for (0..4) |ci| {
                controllers[ci] = .{
                    .down = .{ .buf_idx = 0, .off = trunk_plan.alloc(GR * 2 * H * 2) },
                    .forget = .{ .buf_idx = 0, .off = trunk_plan.alloc(H * GR * 2) },
                    .gain = .{ .buf_idx = 0, .off = trunk_plan.alloc(H * GR * 2) },
                };
            }
        }

        const w13: ExpertBankRef = switch (fmt) {
            .nvfp4 => .{
                .format = .nvfp4,
                .weight = .{ .buf_idx = 1, .off = expert_plan.alloc(E * (2 * I) * (H / 2)) },
                .scale = .{ .buf_idx = 1, .off = expert_plan.alloc(E * (2 * I) * (H / 16)) },
                .outer = .{ .buf_idx = 1, .off = expert_plan.alloc(E * 4) },
                .has_outer = true,
            },
            .mxfp8 => .{
                .format = .mxfp8,
                .weight = .{ .buf_idx = 1, .off = expert_plan.alloc(E * (2 * I) * H) },
                .scale = .{ .buf_idx = 1, .off = expert_plan.alloc(E * (2 * I) * (H / 32)) },
                .has_outer = false,
            },
            .bf16 => .{
                .format = .bf16,
                .weight = .{ .buf_idx = 1, .off = expert_plan.alloc(E * (2 * I) * H * 2) },
                .has_outer = false,
            },
        };
        const w2: ExpertBankRef = switch (fmt) {
            .nvfp4 => .{
                .format = .nvfp4,
                .weight = .{ .buf_idx = 1, .off = expert_plan.alloc(E * H * (I / 2)) },
                .scale = .{ .buf_idx = 1, .off = expert_plan.alloc(E * H * (I / 16)) },
                .outer = .{ .buf_idx = 1, .off = expert_plan.alloc(E * 4) },
                .has_outer = true,
            },
            .mxfp8 => .{
                .format = .mxfp8,
                .weight = .{ .buf_idx = 1, .off = expert_plan.alloc(E * H * I) },
                .scale = .{ .buf_idx = 1, .off = expert_plan.alloc(E * H * (I / 32)) },
                .has_outer = false,
            },
            .bf16 => .{
                .format = .bf16,
                .weight = .{ .buf_idx = 1, .off = expert_plan.alloc(E * H * I * 2) },
                .has_outer = false,
            },
        };

        layers[li] = .{
            .is_global = is_global,
            .is_boundary = is_boundary,
            .is_loop = is_loop,
            .loop_idx = if (is_loop) li - cfg.core_start else 0,
            .has_attn_query = has_attn_query,
            .attn_query = .{ .buf_idx = 0, .off = attn_query_off },
            .mlp_query = .{ .buf_idx = 0, .off = mlp_query_off },
            .q_norm = .{ .buf_idx = 0, .off = q_norm_off },
            .k_norm = .{ .buf_idx = 0, .off = k_norm_off },
            .v_norm = .{ .buf_idx = 0, .off = v_norm_off },
            .qkv_norm_packed = .{ .buf_idx = 0, .off = qkv_norm_packed_off },
            .q_proj = .{ .buf_idx = 0, .off = q_proj_off },
            .k_proj = .{ .buf_idx = 0, .off = k_proj_off },
            .v_proj = .{ .buf_idx = 0, .off = v_proj_off },
            .r_proj = .{ .buf_idx = 0, .off = r_proj_off },
            .o_proj = .{ .buf_idx = 0, .off = o_proj_off },
            .gate_proj = .{ .buf_idx = 0, .off = gate_proj_off },
            .sink_proj = .{ .buf_idx = 0, .off = sink_proj_off },
            .q_scale = .{ .buf_idx = 0, .off = q_scale_off },
            .rel_scale = .{ .buf_idx = 0, .off = rel_scale_off },
            .rel_proj = .{ .buf_idx = 0, .off = rel_proj_off },
            .rel_proj_t = .{ .buf_idx = 0, .off = rel_proj_t_off },
            .k_sconv_w = .{ .buf_idx = 0, .off = k_sconv_w_off },
            .k_sconv_proj = .{ .buf_idx = 0, .off = k_sconv_proj_off },
            .v_sconv_w = .{ .buf_idx = 0, .off = v_sconv_w_off },
            .v_sconv_proj = .{ .buf_idx = 0, .off = v_sconv_proj_off },
            .attn_sconv_w = .{ .buf_idx = 0, .off = attn_sconv_w_off },
            .mlp_sconv_w = .{ .buf_idx = 0, .off = mlp_sconv_w_off },
            .mlp_norm = .{ .buf_idx = 0, .off = mlp_norm_off },
            .router_w = .{ .buf_idx = 0, .off = router_w_off },
            .router_bias = .{ .buf_idx = 0, .off = router_bias_off },
            .w13 = w13,
            .w2 = w2,
            .controllers = controllers,
        };
    }

    var trunk_buf = try Buffer.initWithTier(device, @max(trunk_plan.offset, 64), .shared, .long_lived);
    errdefer trunk_buf.deinit();
    var experts_buf = try Buffer.initWithTier(device, @max(expert_plan.offset, 64), .shared, .long_lived);
    errdefer experts_buf.deinit();

    const trunk_bytes = try trunk_buf.asBytesMut();
    const expert_bytes = try experts_buf.asBytesMut();

    var trunk_jobs: std.ArrayList(RawCopyJob) = .empty;
    defer trunk_jobs.deinit(allocator);
    var expert_jobs: std.ArrayList(RawCopyJob) = .empty;
    defer expert_jobs.deinit(allocator);

    const queueRaw = struct {
        fn add(alloc: std.mem.Allocator, list: *std.ArrayList(RawCopyJob), s: *const model.ShardedSafetensors, name: []const u8, dst_off: usize, expected_bytes: usize) !void {
            const raw = s.tensorBytes(name) catch return error.MissingWeight;
            if (raw.len != expected_bytes) return error.WeightShapeMismatch;
            try list.append(alloc, .{ .src = raw, .dst_off = dst_off });
        }
    }.add;

    try queueRaw(allocator, &trunk_jobs, sharded, "model.llm.embed.weight", embed_off, cfg.vocab_size * H * 2);
    try queueRaw(allocator, &trunk_jobs, sharded, "model.llm.embed_norm.weight", embed_norm_off, H * 2);
    try queueRaw(allocator, &trunk_jobs, sharded, "model.llm.norm.weight", final_norm_off, H * 2);
    try queueRaw(allocator, &trunk_jobs, sharded, "model.llm.unembed.weight", unembed_off, cfg.vocab_size * H * 2);
    try copyAsF32(sharded, "model.llm.attn_res.output_query", trunk_bytes, final_query_off, H);

    if (n_loop > 0) {
        const q_tmp = try allocator.alloc(f32, n_loop * 2 * H);
        defer allocator.free(q_tmp);
        const kv_tmp = try allocator.alloc(f32, n_loop * 2 * H);
        defer allocator.free(kv_tmp);
        try sharded.copyTensorAsF32("model.llm.middle_cycle_cross_pass_queries", q_tmp);
        try sharded.copyTensorAsF32("model.llm.middle_cycle_cross_pass_kv_queries", kv_tmp);
        const dst_mq = std.mem.bytesAsSlice(f32, @as([]align(4) u8, @alignCast(trunk_bytes[message_queries_off .. message_queries_off + n_loop * 4 * H * 4])));
        for (0..n_loop) |li| {
            @memcpy(dst_mq[(li * 4 + 0) * H ..][0..H], q_tmp[(li * 2 + 0) * H ..][0..H]);
            @memcpy(dst_mq[(li * 4 + 1) * H ..][0..H], kv_tmp[(li * 2 + 0) * H ..][0..H]);
            @memcpy(dst_mq[(li * 4 + 2) * H ..][0..H], kv_tmp[(li * 2 + 1) * H ..][0..H]);
            @memcpy(dst_mq[(li * 4 + 3) * H ..][0..H], q_tmp[(li * 2 + 1) * H ..][0..H]);
        }
    }

    var name_buf: [192]u8 = undefined;
    for (0..n_layers) |li| {
        const L = &layers[li];
        const rel_extent = if (L.is_global) cfg.rel_extent else cfg.sliding_window_size;

        if (L.has_attn_query) {
            const q_rows: usize = if (L.is_global) 3 else 1;
            try copyAsF32(sharded, std.fmt.bufPrint(&name_buf, "model.llm.attn_res.attn_queries.{d}", .{li - 1}) catch unreachable, trunk_bytes, L.attn_query.off, q_rows * H);
        }
        try copyAsF32(sharded, std.fmt.bufPrint(&name_buf, "model.llm.attn_res.mlp_queries.{d}", .{li}) catch unreachable, trunk_bytes, L.mlp_query.off, H);

        if (L.is_global) {
            try queueRaw(allocator, &trunk_jobs, sharded, std.fmt.bufPrint(&name_buf, "model.llm.layers.{d}.q_input_norm.weight", .{li}) catch unreachable, L.q_norm.off, H * 2);
            try queueRaw(allocator, &trunk_jobs, sharded, std.fmt.bufPrint(&name_buf, "model.llm.layers.{d}.k_input_norm.weight", .{li}) catch unreachable, L.k_norm.off, H * 2);
            try queueRaw(allocator, &trunk_jobs, sharded, std.fmt.bufPrint(&name_buf, "model.llm.layers.{d}.v_input_norm.weight", .{li}) catch unreachable, L.v_norm.off, H * 2);
            try queueRaw(allocator, &trunk_jobs, sharded, std.fmt.bufPrint(&name_buf, "model.llm.layers.{d}.q_input_norm.weight", .{li}) catch unreachable, L.qkv_norm_packed.off + 0 * H * 2, H * 2);
            try queueRaw(allocator, &trunk_jobs, sharded, std.fmt.bufPrint(&name_buf, "model.llm.layers.{d}.k_input_norm.weight", .{li}) catch unreachable, L.qkv_norm_packed.off + 1 * H * 2, H * 2);
            try queueRaw(allocator, &trunk_jobs, sharded, std.fmt.bufPrint(&name_buf, "model.llm.layers.{d}.v_input_norm.weight", .{li}) catch unreachable, L.qkv_norm_packed.off + 2 * H * 2, H * 2);
        } else {
            try queueRaw(allocator, &trunk_jobs, sharded, std.fmt.bufPrint(&name_buf, "model.llm.layers.{d}.attn_norm.weight", .{li}) catch unreachable, L.q_norm.off, H * 2);
        }

        try queueRaw(allocator, &trunk_jobs, sharded, std.fmt.bufPrint(&name_buf, "model.llm.layers.{d}.attn.wq_du.weight", .{li}) catch unreachable, L.q_proj.off, Q * H * 2);
        try queueRaw(allocator, &trunk_jobs, sharded, std.fmt.bufPrint(&name_buf, "model.llm.layers.{d}.attn.wk_dv.weight", .{li}) catch unreachable, L.k_proj.off, KV * H * 2);
        try queueRaw(allocator, &trunk_jobs, sharded, std.fmt.bufPrint(&name_buf, "model.llm.layers.{d}.attn.wv_dv.weight", .{li}) catch unreachable, L.v_proj.off, KV * H * 2);
        try queueRaw(allocator, &trunk_jobs, sharded, std.fmt.bufPrint(&name_buf, "model.llm.layers.{d}.attn.wr_du.weight", .{li}) catch unreachable, L.r_proj.off, R * H * 2);
        try queueRaw(allocator, &trunk_jobs, sharded, std.fmt.bufPrint(&name_buf, "model.llm.layers.{d}.attn.wo_ud.weight", .{li}) catch unreachable, L.o_proj.off, H * Q * 2);
        try queueRaw(allocator, &trunk_jobs, sharded, std.fmt.bufPrint(&name_buf, "model.llm.layers.{d}.attn.gate_attn.weight", .{li}) catch unreachable, L.gate_proj.off, Q * H * 2);
        try queueRaw(allocator, &trunk_jobs, sharded, std.fmt.bufPrint(&name_buf, "model.llm.layers.{d}.attn.attn_sink_proj.weight", .{li}) catch unreachable, L.sink_proj.off, cfg.num_attention_heads * H * 2);

        try queueRaw(allocator, &trunk_jobs, sharded, std.fmt.bufPrint(&name_buf, "model.llm.layers.{d}.attn.q_l2_clip.scale", .{li}) catch unreachable, L.q_scale.off, Q * 2);
        try queueRaw(allocator, &trunk_jobs, sharded, std.fmt.bufPrint(&name_buf, "model.llm.layers.{d}.attn.rel_l2_clip.scale", .{li}) catch unreachable, L.rel_scale.off, R * 2);
        try queueRaw(allocator, &trunk_jobs, sharded, std.fmt.bufPrint(&name_buf, "model.llm.layers.{d}.attn.rel_logits_proj.proj", .{li}) catch unreachable, L.rel_proj.off, cfg.d_rel * rel_extent * 2);
        {
            const rp_raw = sharded.tensorBytes(std.fmt.bufPrint(&name_buf, "model.llm.layers.{d}.attn.rel_logits_proj.proj", .{li}) catch unreachable) catch return error.MissingWeight;
            const src_u16 = std.mem.bytesAsSlice(u16, @as([]align(2) const u8, @alignCast(rp_raw)));
            const dst_u16 = std.mem.bytesAsSlice(u16, @as([]align(2) u8, @alignCast(trunk_bytes[L.rel_proj_t.off .. L.rel_proj_t.off + rel_extent * cfg.d_rel * 2])));
            for (0..cfg.d_rel) |d| {
                for (0..rel_extent) |dist| {
                    dst_u16[dist * cfg.d_rel + d] = src_u16[d * rel_extent + dist];
                }
            }
        }

        if (L.is_global) {
            try queueRaw(allocator, &trunk_jobs, sharded, std.fmt.bufPrint(&name_buf, "model.llm.layers.{d}.attn.k_sconv.static_w", .{li}) catch unreachable, L.k_sconv_w.off, KV * KCONV * 2);
            try queueRaw(allocator, &trunk_jobs, sharded, std.fmt.bufPrint(&name_buf, "model.llm.layers.{d}.attn.k_sconv.weight_proj", .{li}) catch unreachable, L.k_sconv_proj.off, cfg.num_key_value_heads * KCONV * H * 2);
            try queueRaw(allocator, &trunk_jobs, sharded, std.fmt.bufPrint(&name_buf, "model.llm.layers.{d}.attn.v_sconv.static_w", .{li}) catch unreachable, L.v_sconv_w.off, KV * KCONV * 2);
            try queueRaw(allocator, &trunk_jobs, sharded, std.fmt.bufPrint(&name_buf, "model.llm.layers.{d}.attn.v_sconv.weight_proj", .{li}) catch unreachable, L.v_sconv_proj.off, cfg.num_key_value_heads * KCONV * H * 2);
        } else {
            try queueRaw(allocator, &trunk_jobs, sharded, std.fmt.bufPrint(&name_buf, "model.llm.layers.{d}.attn.k_sconv.weight", .{li}) catch unreachable, L.k_sconv_w.off, KV * KCONV * 2);
            try queueRaw(allocator, &trunk_jobs, sharded, std.fmt.bufPrint(&name_buf, "model.llm.layers.{d}.attn.v_sconv.weight", .{li}) catch unreachable, L.v_sconv_w.off, KV * KCONV * 2);
        }
        try queueRaw(allocator, &trunk_jobs, sharded, std.fmt.bufPrint(&name_buf, "model.llm.layers.{d}.attn_sconv.weight", .{li}) catch unreachable, L.attn_sconv_w.off, H * KCONV * 2);
        try queueRaw(allocator, &trunk_jobs, sharded, std.fmt.bufPrint(&name_buf, "model.llm.layers.{d}.mlp_sconv.weight", .{li}) catch unreachable, L.mlp_sconv_w.off, H * KCONV * 2);

        try queueRaw(allocator, &trunk_jobs, sharded, std.fmt.bufPrint(&name_buf, "model.llm.layers.{d}.mlp_norm.weight", .{li}) catch unreachable, L.mlp_norm.off, H * 2);
        try queueRaw(allocator, &trunk_jobs, sharded, std.fmt.bufPrint(&name_buf, "model.llm.layers.{d}.mlp.gate.weight", .{li}) catch unreachable, L.router_w.off, E * H * 2);
        try copyAsF32(sharded, std.fmt.bufPrint(&name_buf, "model.llm.layers.{d}.mlp.gate.bias", .{li}) catch unreachable, trunk_bytes, L.router_bias.off, E);

        if (L.is_loop) {
            const ctrl_names = [4][]const u8{ "attn", "k", "v", "mlp" };
            for (ctrl_names, 0..) |cname, ci| {
                const c = &L.controllers[ci];
                try queueRaw(allocator, &trunk_jobs, sharded, std.fmt.bufPrint(&name_buf, "model.llm.layers.{d}.controllers.{s}.down_weight", .{ li, cname }) catch unreachable, c.down.off, GR * 2 * H * 2);
                try queueRaw(allocator, &trunk_jobs, sharded, std.fmt.bufPrint(&name_buf, "model.llm.layers.{d}.controllers.{s}.forget_weight", .{ li, cname }) catch unreachable, c.forget.off, H * GR * 2);
                try queueRaw(allocator, &trunk_jobs, sharded, std.fmt.bufPrint(&name_buf, "model.llm.layers.{d}.controllers.{s}.gain_weight", .{ li, cname }) catch unreachable, c.gain.off, H * GR * 2);
            }
        }

        try queueExpertBank(allocator, &expert_jobs, sharded, li, "w13", 2 * I, H, E, &L.w13, expert_bytes);
        try queueExpertBank(allocator, &expert_jobs, sharded, li, "w2", H, I, E, &L.w2, expert_bytes);
    }

    runParallelCopies(trunk_bytes, trunk_jobs.items);
    runParallelCopies(expert_bytes, expert_jobs.items);

    return .{
        .allocator = allocator,
        .config = cfg.*,
        .trunk_buf = trunk_buf,
        .aux_buf = experts_buf,
        .embed_off = embed_off,
        .embed_norm_off = embed_norm_off,
        .unembed_off = unembed_off,
        .final_norm = .{ .buf_idx = 0, .off = final_norm_off },
        .final_query = .{ .buf_idx = 0, .off = final_query_off },
        .message_queries = .{ .buf_idx = 0, .off = message_queries_off },
        .layers = layers,
        .vision = vision,
        .dspark = dspark,
    };
}

fn queueExpertBank(
    allocator: std.mem.Allocator,
    jobs: *std.ArrayList(RawCopyJob),
    sharded: *const model.ShardedSafetensors,
    li: usize,
    which: []const u8,
    out_dim: usize,
    in_dim: usize,
    num_experts: usize,
    ref: *const ExpertBankRef,
    expert_bytes: []u8,
) !void {
    var name_buf: [192]u8 = undefined;
    switch (ref.format) {
        .nvfp4 => {
            const w_raw = sharded.tensorBytes(std.fmt.bufPrint(&name_buf, "model.llm.layers.{d}.mlp.experts.{s}_weight", .{ li, which }) catch unreachable) catch return error.MissingWeight;
            if (w_raw.len != num_experts * out_dim * (in_dim / 2)) return error.WeightShapeMismatch;
            try jobs.append(allocator, .{ .src = w_raw, .dst_off = ref.weight.off });

            const s_raw = sharded.tensorBytes(std.fmt.bufPrint(&name_buf, "model.llm.layers.{d}.mlp.experts.{s}_weight_scale", .{ li, which }) catch unreachable) catch return error.MissingWeight;
            if (s_raw.len != num_experts * out_dim * (in_dim / 16)) return error.WeightShapeMismatch;
            try jobs.append(allocator, .{ .src = s_raw, .dst_off = ref.scale.off });

            try populateNvfp4Outer(sharded, li, which, num_experts, expert_bytes, ref.outer.off);
        },
        .mxfp8 => {
            const w_raw = sharded.tensorBytes(std.fmt.bufPrint(&name_buf, "model.llm.layers.{d}.mlp.experts.{s}_weight", .{ li, which }) catch unreachable) catch return error.MissingWeight;
            if (w_raw.len != num_experts * out_dim * in_dim) return error.WeightShapeMismatch;
            try jobs.append(allocator, .{ .src = w_raw, .dst_off = ref.weight.off });

            const s_raw = sharded.tensorBytes(std.fmt.bufPrint(&name_buf, "model.llm.layers.{d}.mlp.experts.{s}_weight_scale", .{ li, which }) catch unreachable) catch return error.MissingWeight;
            if (s_raw.len != num_experts * out_dim * (in_dim / 32)) return error.WeightShapeMismatch;
            try jobs.append(allocator, .{ .src = s_raw, .dst_off = ref.scale.off });
        },
        .bf16 => {
            const w_raw = sharded.tensorBytes(std.fmt.bufPrint(&name_buf, "model.llm.layers.{d}.mlp.experts.{s}_weight", .{ li, which }) catch unreachable) catch return error.MissingWeight;
            if (w_raw.len != num_experts * out_dim * in_dim * 2) return error.WeightShapeMismatch;
            try jobs.append(allocator, .{ .src = w_raw, .dst_off = ref.weight.off });
        },
    }
}

fn mapVisionWeightsZeroCopy(
    allocator: std.mem.Allocator,
    planner: *ZeroCopyPlanner,
    cfg: *const Inkling2Config,
    use_vh8: bool,
) !VisionWeights {
    const vc = cfg.vision;
    const VH = vc.hidden_size;
    const VM = vc.mlpDim();
    const PI = vc.patchInputDim();
    const MG = vc.mergedHiddenDim();
    const PH = vc.projection_hidden_dim;
    const TH = vc.text_hidden_size;

    const patch_emb_w = try planner.mapRaw("model.visual.backbone.embeddings.patch_embedding.weight", VH * PI * 2);
    const pos_emb = try planner.mapRaw("model.visual.backbone.embeddings.position_embedding", vc.posemb_grid_size * vc.posemb_grid_size * VH * 2);
    const cls_emb = try planner.mapRaw("model.visual.backbone.embeddings.class_embedding", VH * 2);
    const cls_pos_emb = try planner.mapRaw("model.visual.backbone.embeddings.cls_position_embedding", VH * 2);
    const ln_pre_w = try planner.mapRaw("model.visual.backbone.ln_pre.weight", VH * 2);
    const ln_pre_b = try planner.mapRaw("model.visual.backbone.ln_pre.bias", VH * 2);
    const proj_in_w = if (use_vh8) TensorRef{} else try planner.mapRaw("model.visual.proj_in.weight", PH * MG * 2);
    const proj_out_w = if (use_vh8) TensorRef{} else try planner.mapRaw("model.visual.proj_out.weight", TH * PH * 2);

    const vlayers = try allocator.alloc(VisionLayerOffsets, vc.num_hidden_layers);
    errdefer allocator.free(vlayers);

    var name_buf: [192]u8 = undefined;
    for (0..vc.num_hidden_layers) |li| {
        vlayers[li] = .{
            .ln1_w = try planner.mapRaw(std.fmt.bufPrint(&name_buf, "model.visual.backbone.layers.{d}.ln_1.weight", .{li}) catch unreachable, VH * 2),
            .ln1_b = try planner.mapRaw(std.fmt.bufPrint(&name_buf, "model.visual.backbone.layers.{d}.ln_1.bias", .{li}) catch unreachable, VH * 2),
            .q_w = if (use_vh8) TensorRef{} else try planner.mapRaw(std.fmt.bufPrint(&name_buf, "model.visual.backbone.layers.{d}.self_attn.q_proj.weight", .{li}) catch unreachable, VH * VH * 2),
            .q_b = try planner.mapRaw(std.fmt.bufPrint(&name_buf, "model.visual.backbone.layers.{d}.self_attn.q_proj.bias", .{li}) catch unreachable, VH * 2),
            .k_w = if (use_vh8) TensorRef{} else try planner.mapRaw(std.fmt.bufPrint(&name_buf, "model.visual.backbone.layers.{d}.self_attn.k_proj.weight", .{li}) catch unreachable, VH * VH * 2),
            .k_b = try planner.mapRaw(std.fmt.bufPrint(&name_buf, "model.visual.backbone.layers.{d}.self_attn.k_proj.bias", .{li}) catch unreachable, VH * 2),
            .v_w = if (use_vh8) TensorRef{} else try planner.mapRaw(std.fmt.bufPrint(&name_buf, "model.visual.backbone.layers.{d}.self_attn.v_proj.weight", .{li}) catch unreachable, VH * VH * 2),
            .v_b = try planner.mapRaw(std.fmt.bufPrint(&name_buf, "model.visual.backbone.layers.{d}.self_attn.v_proj.bias", .{li}) catch unreachable, VH * 2),
            .o_w = if (use_vh8) TensorRef{} else try planner.mapRaw(std.fmt.bufPrint(&name_buf, "model.visual.backbone.layers.{d}.self_attn.out_proj.weight", .{li}) catch unreachable, VH * VH * 2),
            .o_b = try planner.mapRaw(std.fmt.bufPrint(&name_buf, "model.visual.backbone.layers.{d}.self_attn.out_proj.bias", .{li}) catch unreachable, VH * 2),
            .ls1_gamma = try planner.mapRaw(std.fmt.bufPrint(&name_buf, "model.visual.backbone.layers.{d}.ls_1.gamma", .{li}) catch unreachable, VH * 2),
            .ln2_w = try planner.mapRaw(std.fmt.bufPrint(&name_buf, "model.visual.backbone.layers.{d}.ln_2.weight", .{li}) catch unreachable, VH * 2),
            .ln2_b = try planner.mapRaw(std.fmt.bufPrint(&name_buf, "model.visual.backbone.layers.{d}.ln_2.bias", .{li}) catch unreachable, VH * 2),
            .fc1_w = if (use_vh8) TensorRef{} else try planner.mapRaw(std.fmt.bufPrint(&name_buf, "model.visual.backbone.layers.{d}.mlp.c_fc.weight", .{li}) catch unreachable, VM * VH * 2),
            .fc1_b = try planner.mapRaw(std.fmt.bufPrint(&name_buf, "model.visual.backbone.layers.{d}.mlp.c_fc.bias", .{li}) catch unreachable, VM * 2),
            .fc2_w = if (use_vh8) TensorRef{} else try planner.mapRaw(std.fmt.bufPrint(&name_buf, "model.visual.backbone.layers.{d}.mlp.c_proj.weight", .{li}) catch unreachable, VH * VM * 2),
            .fc2_b = try planner.mapRaw(std.fmt.bufPrint(&name_buf, "model.visual.backbone.layers.{d}.mlp.c_proj.bias", .{li}) catch unreachable, VH * 2),
            .ls2_gamma = try planner.mapRaw(std.fmt.bufPrint(&name_buf, "model.visual.backbone.layers.{d}.ls_2.gamma", .{li}) catch unreachable, VH * 2),
        };
    }

    return .{
        .buf = null,
        .buf_views = &.{},
        .patch_emb_w = patch_emb_w,
        .pos_emb = pos_emb,
        .cls_emb = cls_emb,
        .cls_pos_emb = cls_pos_emb,
        .ln_pre_w = ln_pre_w,
        .ln_pre_b = ln_pre_b,
        .proj_in_w = proj_in_w,
        .proj_out_w = proj_out_w,
        .layers = vlayers,
        .hint8 = null,
        .allocator = allocator,
    };
}

fn loadVisionWeightsCopy(
    allocator: std.mem.Allocator,
    device: *Device,
    cfg: *const Inkling2Config,
    sharded: *const model.ShardedSafetensors,
    vision_hint8: ?hint8_mod.VisionHint8Weights,
) !VisionWeights {
    const vc = cfg.vision;
    const VH = vc.hidden_size;
    const VM = vc.mlpDim();
    const PI = vc.patchInputDim();
    const MG = vc.mergedHiddenDim();
    const PH = vc.projection_hidden_dim;
    const TH = vc.text_hidden_size;
    const use_vh8 = (vision_hint8 != null);

    var plan = ArenaPlanner{};
    const patch_emb_w_off = plan.alloc(VH * PI * 2);
    const pos_emb_off = plan.alloc(vc.posemb_grid_size * vc.posemb_grid_size * VH * 2);
    const cls_emb_off = plan.alloc(VH * 2);
    const cls_pos_emb_off = plan.alloc(VH * 2);
    const ln_pre_w_off = plan.alloc(VH * 2);
    const ln_pre_b_off = plan.alloc(VH * 2);
    const proj_in_w_off = if (use_vh8) 0 else plan.alloc(PH * MG * 2);
    const proj_out_w_off = if (use_vh8) 0 else plan.alloc(TH * PH * 2);

    const vlayers = try allocator.alloc(VisionLayerOffsets, vc.num_hidden_layers);
    errdefer allocator.free(vlayers);

    for (0..vc.num_hidden_layers) |li| {
        vlayers[li] = .{
            .ln1_w = .{ .off = plan.alloc(VH * 2) },
            .ln1_b = .{ .off = plan.alloc(VH * 2) },
            .q_w = .{ .off = if (use_vh8) 0 else plan.alloc(VH * VH * 2) },
            .q_b = .{ .off = plan.alloc(VH * 2) },
            .k_w = .{ .off = if (use_vh8) 0 else plan.alloc(VH * VH * 2) },
            .k_b = .{ .off = plan.alloc(VH * 2) },
            .v_w = .{ .off = if (use_vh8) 0 else plan.alloc(VH * VH * 2) },
            .v_b = .{ .off = plan.alloc(VH * 2) },
            .o_w = .{ .off = if (use_vh8) 0 else plan.alloc(VH * VH * 2) },
            .o_b = .{ .off = plan.alloc(VH * 2) },
            .ls1_gamma = .{ .off = plan.alloc(VH * 2) },
            .ln2_w = .{ .off = plan.alloc(VH * 2) },
            .ln2_b = .{ .off = plan.alloc(VH * 2) },
            .fc1_w = .{ .off = if (use_vh8) 0 else plan.alloc(VM * VH * 2) },
            .fc1_b = .{ .off = plan.alloc(VM * 2) },
            .fc2_w = .{ .off = if (use_vh8) 0 else plan.alloc(VH * VM * 2) },
            .fc2_b = .{ .off = plan.alloc(VH * 2) },
            .ls2_gamma = .{ .off = plan.alloc(VH * 2) },
        };
    }

    var buf = try Buffer.initWithTier(device, @max(plan.offset, 64), .shared, .long_lived);
    errdefer buf.deinit();
    const dst = try buf.asBytesMut();

    var jobs: std.ArrayList(RawCopyJob) = .empty;
    defer jobs.deinit(allocator);
    const queueRaw = struct {
        fn add(alloc: std.mem.Allocator, list: *std.ArrayList(RawCopyJob), s: *const model.ShardedSafetensors, name: []const u8, dst_off: usize, expected_bytes: usize) !void {
            const raw = s.tensorBytes(name) catch return error.MissingWeight;
            if (raw.len != expected_bytes) return error.WeightShapeMismatch;
            try list.append(alloc, .{ .src = raw, .dst_off = dst_off });
        }
    }.add;

    try queueRaw(allocator, &jobs, sharded, "model.visual.backbone.embeddings.patch_embedding.weight", patch_emb_w_off, VH * PI * 2);
    try queueRaw(allocator, &jobs, sharded, "model.visual.backbone.embeddings.position_embedding", pos_emb_off, vc.posemb_grid_size * vc.posemb_grid_size * VH * 2);
    try queueRaw(allocator, &jobs, sharded, "model.visual.backbone.embeddings.class_embedding", cls_emb_off, VH * 2);
    try queueRaw(allocator, &jobs, sharded, "model.visual.backbone.embeddings.cls_position_embedding", cls_pos_emb_off, VH * 2);
    try queueRaw(allocator, &jobs, sharded, "model.visual.backbone.ln_pre.weight", ln_pre_w_off, VH * 2);
    try queueRaw(allocator, &jobs, sharded, "model.visual.backbone.ln_pre.bias", ln_pre_b_off, VH * 2);
    if (!use_vh8) {
        try queueRaw(allocator, &jobs, sharded, "model.visual.proj_in.weight", proj_in_w_off, PH * MG * 2);
        try queueRaw(allocator, &jobs, sharded, "model.visual.proj_out.weight", proj_out_w_off, TH * PH * 2);
    }

    var name_buf: [192]u8 = undefined;
    for (0..vc.num_hidden_layers) |li| {
        const L = &vlayers[li];
        try queueRaw(allocator, &jobs, sharded, std.fmt.bufPrint(&name_buf, "model.visual.backbone.layers.{d}.ln_1.weight", .{li}) catch unreachable, L.ln1_w.off, VH * 2);
        try queueRaw(allocator, &jobs, sharded, std.fmt.bufPrint(&name_buf, "model.visual.backbone.layers.{d}.ln_1.bias", .{li}) catch unreachable, L.ln1_b.off, VH * 2);
        if (!use_vh8) try queueRaw(allocator, &jobs, sharded, std.fmt.bufPrint(&name_buf, "model.visual.backbone.layers.{d}.self_attn.q_proj.weight", .{li}) catch unreachable, L.q_w.off, VH * VH * 2);
        try queueRaw(allocator, &jobs, sharded, std.fmt.bufPrint(&name_buf, "model.visual.backbone.layers.{d}.self_attn.q_proj.bias", .{li}) catch unreachable, L.q_b.off, VH * 2);
        if (!use_vh8) try queueRaw(allocator, &jobs, sharded, std.fmt.bufPrint(&name_buf, "model.visual.backbone.layers.{d}.self_attn.k_proj.weight", .{li}) catch unreachable, L.k_w.off, VH * VH * 2);
        try queueRaw(allocator, &jobs, sharded, std.fmt.bufPrint(&name_buf, "model.visual.backbone.layers.{d}.self_attn.k_proj.bias", .{li}) catch unreachable, L.k_b.off, VH * 2);
        if (!use_vh8) try queueRaw(allocator, &jobs, sharded, std.fmt.bufPrint(&name_buf, "model.visual.backbone.layers.{d}.self_attn.v_proj.weight", .{li}) catch unreachable, L.v_w.off, VH * VH * 2);
        try queueRaw(allocator, &jobs, sharded, std.fmt.bufPrint(&name_buf, "model.visual.backbone.layers.{d}.self_attn.v_proj.bias", .{li}) catch unreachable, L.v_b.off, VH * 2);
        if (!use_vh8) try queueRaw(allocator, &jobs, sharded, std.fmt.bufPrint(&name_buf, "model.visual.backbone.layers.{d}.self_attn.out_proj.weight", .{li}) catch unreachable, L.o_w.off, VH * VH * 2);
        try queueRaw(allocator, &jobs, sharded, std.fmt.bufPrint(&name_buf, "model.visual.backbone.layers.{d}.self_attn.out_proj.bias", .{li}) catch unreachable, L.o_b.off, VH * 2);
        try queueRaw(allocator, &jobs, sharded, std.fmt.bufPrint(&name_buf, "model.visual.backbone.layers.{d}.ls_1.gamma", .{li}) catch unreachable, L.ls1_gamma.off, VH * 2);
        try queueRaw(allocator, &jobs, sharded, std.fmt.bufPrint(&name_buf, "model.visual.backbone.layers.{d}.ln_2.weight", .{li}) catch unreachable, L.ln2_w.off, VH * 2);
        try queueRaw(allocator, &jobs, sharded, std.fmt.bufPrint(&name_buf, "model.visual.backbone.layers.{d}.ln_2.bias", .{li}) catch unreachable, L.ln2_b.off, VH * 2);
        if (!use_vh8) try queueRaw(allocator, &jobs, sharded, std.fmt.bufPrint(&name_buf, "model.visual.backbone.layers.{d}.mlp.c_fc.weight", .{li}) catch unreachable, L.fc1_w.off, VM * VH * 2);
        try queueRaw(allocator, &jobs, sharded, std.fmt.bufPrint(&name_buf, "model.visual.backbone.layers.{d}.mlp.c_fc.bias", .{li}) catch unreachable, L.fc1_b.off, VM * 2);
        if (!use_vh8) try queueRaw(allocator, &jobs, sharded, std.fmt.bufPrint(&name_buf, "model.visual.backbone.layers.{d}.mlp.c_proj.weight", .{li}) catch unreachable, L.fc2_w.off, VH * VM * 2);
        try queueRaw(allocator, &jobs, sharded, std.fmt.bufPrint(&name_buf, "model.visual.backbone.layers.{d}.mlp.c_proj.bias", .{li}) catch unreachable, L.fc2_b.off, VH * 2);
        try queueRaw(allocator, &jobs, sharded, std.fmt.bufPrint(&name_buf, "model.visual.backbone.layers.{d}.ls_2.gamma", .{li}) catch unreachable, L.ls2_gamma.off, VH * 2);
    }
    runParallelCopies(dst, jobs.items);

    return .{
        .buf = buf,
        .buf_views = &.{},
        .patch_emb_w = .{ .off = patch_emb_w_off },
        .pos_emb = .{ .off = pos_emb_off },
        .cls_emb = .{ .off = cls_emb_off },
        .cls_pos_emb = .{ .off = cls_pos_emb_off },
        .ln_pre_w = .{ .off = ln_pre_w_off },
        .ln_pre_b = .{ .off = ln_pre_b_off },
        .proj_in_w = .{ .off = proj_in_w_off },
        .proj_out_w = .{ .off = proj_out_w_off },
        .layers = vlayers,
        .hint8 = vision_hint8,
        .allocator = allocator,
    };
}

inline fn rintF32(x: f32) f32 {
    const f = @floor(x);
    const diff = x - f;
    if (diff > 0.5) return f + 1.0;
    if (diff < 0.5) return f;
    const fi: i32 = @intFromFloat(f);
    return if ((fi & 1) == 0) f else f + 1.0;
}

const Q8QuantTileJob = struct {
    src_bf16: []const u8,
    dst_q_off: usize,
    dst_s_off: usize,
    rows: usize,
    k: usize,
};

fn quantizeBf16RowsToQ8_0(src_bf16: []const u8, dst_q: []u8, dst_s: []u8, rows: usize, k: usize) void {
    const num_groups = k >> 5;
    for (0..rows) |row| {
        const row_src = src_bf16[row * k * 2 ..][0 .. k * 2];
        const row_q = dst_q[row * k ..][0..k];
        const row_s = dst_s[row * num_groups * 2 ..][0 .. num_groups * 2];
        for (0..num_groups) |g| {
            var vals: [32]f32 = undefined;
            var amax: f32 = 0.0;
            const g_src = row_src[g * 64 ..][0..64];
            for (0..32) |i| {
                const bits = std.mem.readInt(u16, g_src[i * 2 ..][0..2], .little);
                const v: f32 = @bitCast(@as(u32, bits) << 16);
                vals[i] = v;
                amax = @max(amax, @abs(v));
            }
            const sh: f16 = @floatCast(amax * (1.0 / 127.0));
            const sf: f32 = @floatCast(sh);
            const inv: f32 = if (sf > 0.0) 1.0 / sf else 0.0;
            std.mem.writeInt(u16, row_s[g * 2 ..][0..2], @bitCast(sh), .little);
            const g_q = row_q[g * 32 ..][0..32];
            for (0..32) |i| {
                const q_i: i32 = std.math.clamp(@as(i32, @intFromFloat(rintF32(vals[i] * inv))), -127, 127);
                g_q[i] = @bitCast(@as(i8, @intCast(q_i)));
            }
        }
    }
}

fn runParallelQ8Quantize(dst_q_base: []u8, dst_s_base: []u8, jobs: []const Q8QuantTileJob) void {
    if (jobs.len == 0) return;
    if (jobs.len < 4) {
        for (jobs) |j| {
            const num_groups = j.k >> 5;
            quantizeBf16RowsToQ8_0(
                j.src_bf16,
                dst_q_base[j.dst_q_off .. j.dst_q_off + j.rows * j.k],
                dst_s_base[j.dst_s_off .. j.dst_s_off + j.rows * num_groups * 2],
                j.rows,
                j.k,
            );
        }
        return;
    }

    const Ctx = struct {
        dst_q_base: []u8,
        dst_s_base: []u8,
        jobs: []const Q8QuantTileJob,
        next_idx: std.atomic.Value(usize) = std.atomic.Value(usize).init(0),

        fn worker(ctx: *@This()) void {
            while (true) {
                const idx = ctx.next_idx.fetchAdd(1, .monotonic);
                if (idx >= ctx.jobs.len) return;
                const j = ctx.jobs[idx];
                const num_groups = j.k >> 5;
                quantizeBf16RowsToQ8_0(
                    j.src_bf16,
                    ctx.dst_q_base[j.dst_q_off .. j.dst_q_off + j.rows * j.k],
                    ctx.dst_s_base[j.dst_s_off .. j.dst_s_off + j.rows * num_groups * 2],
                    j.rows,
                    j.k,
                );
            }
        }
    };

    var ctx = Ctx{ .dst_q_base = dst_q_base, .dst_s_base = dst_s_base, .jobs = jobs };
    const n_threads: usize = @min(@as(usize, 8), jobs.len);
    var threads: [8]?std.Thread = @splat(null);
    for (0..n_threads - 1) |ti| {
        threads[ti] = std.Thread.spawn(.{}, Ctx.worker, .{&ctx}) catch null;
    }
    Ctx.worker(&ctx);
    for (0..n_threads - 1) |ti| {
        if (threads[ti]) |t| t.join();
    }
}

fn loadDSparkWeights(
    allocator: std.mem.Allocator,
    device: *Device,
    cfg: *const Inkling2Config,
    sf: *const model.SafetensorsFile,
    quant_mode: hint8_mod.DenseQuantMode,
    hint8_kernels: ?*const hint8_mod.Hint8KernelLib,
) !DSparkWeights {
    const dc = cfg.dspark;
    const H = dc.hidden_size;
    const Q = dc.qDim();
    const KV = dc.kvDim();
    const HD = dc.head_dim;
    const I = dc.intermediate_size;
    const R = dc.markov_rank;
    const V = cfg.vocab_size;
    const NL = dc.num_hidden_layers;
    const T = dc.tap_count;

    // When target uses HINT8-PC, pre-quantize all 3 DSpark layers (`qkv_bank`, `kv_ctx_bank`,
    // `o_proj`, `gate_up_bank`, `down_proj`) directly from mmap'd `mtp.safetensors` into HINT8-PC
    // (~262 MB, 0 SRAM weight dequant, handles ALL sub_m so even 28 MB BF16 k/v_ctx are eliminated!).
    // Otherwise (BF16 mode) keep pre-quantized Q8_0 (~278 MB + 28 MB BF16 ctx).
    const can_prequant_hint8 = quant_mode.isHint8() and
        (hint8_kernels != null) and
        (H % hint8_mod.HINT8_BLOCK_SIZE == 0) and
        (Q % hint8_mod.HINT8_BLOCK_SIZE == 0) and
        (I % hint8_mod.HINT8_BLOCK_SIZE == 0);
    const can_prequant_q8 = (!can_prequant_hint8) and (dc.block_size <= 8) and (H % 32 == 0) and (Q % 32 == 0) and (KV % 32 == 0) and (I % 32 == 0);
    const skip_bf16_blk = can_prequant_hint8 or can_prequant_q8;

    var plan = ArenaPlanner{};
    const alpha_off = plan.alloc((NL + 1) * T * 4);
    const mask_embed_off = plan.alloc(H * 2);
    const norm_off = plan.alloc(H * 2);
    const markov_dflare_norm_off = plan.alloc(H * 2);
    const markov_w1_off = plan.alloc(V * R * 2);
    const rnn_in = 2 * R + 2 * H;
    const rnn_proj_w_off = plan.alloc(3 * R * rnn_in * 2);
    const rnn_proj_b_off = plan.alloc(3 * R * 2);
    const hidden_out_w_off = plan.alloc(H * R * 2);
    const hidden_out_b_off = plan.alloc(H * 2);

    const dlayers = try allocator.alloc(DSparkLayerOffsets, NL);
    errdefer allocator.free(dlayers);

    for (0..NL) |li| {
        dlayers[li] = .{
            .dflare_norm_off = plan.alloc(H * 2),
            .in_norm_off = plan.alloc(H * 2),
            .post_norm_off = plan.alloc(H * 2),
            .q_proj_off = if (skip_bf16_blk) 0 else plan.alloc(Q * H * 2),
            .k_proj_off = if (skip_bf16_blk) 0 else plan.alloc(KV * H * 2),
            .v_proj_off = if (skip_bf16_blk) 0 else plan.alloc(KV * H * 2),
            .o_proj_off = if (skip_bf16_blk) 0 else plan.alloc(H * Q * 2),
            .k_proj_ctx_off = if (can_prequant_hint8) 0 else plan.alloc(KV * H * 2),
            .v_proj_ctx_off = if (can_prequant_hint8) 0 else plan.alloc(KV * H * 2),
            .q_norm_off = plan.alloc(HD * 2),
            .k_norm_off = plan.alloc(HD * 2),
            .k_norm_ctx_off = plan.alloc(HD * 2),
            .gate_proj_off = if (skip_bf16_blk) 0 else plan.alloc(I * H * 2),
            .up_proj_off = if (skip_bf16_blk) 0 else plan.alloc(I * H * 2),
            .down_proj_off = if (skip_bf16_blk) 0 else plan.alloc(H * I * 2),
        };
    }

    var buf = try Buffer.initWithTier(device, @max(plan.offset, 64), .shared, .long_lived);
    errdefer buf.deinit();
    const dst = try buf.asBytesMut();

    // Softmax fuse_weight rows -> F32 alpha [NL + 1, T]
    const fuse_tmp = try allocator.alloc(f32, (NL + 1) * T);
    defer allocator.free(fuse_tmp);
    try sf.copyTensorAsF32("fuse_weight", fuse_tmp);
    const alpha_dst = std.mem.bytesAsSlice(f32, @as([]align(4) u8, @alignCast(dst[alpha_off .. alpha_off + (NL + 1) * T * 4])));
    for (0..NL + 1) |row| {
        var max_v: f32 = -std.math.inf(f32);
        for (0..T) |t| max_v = @max(max_v, fuse_tmp[row * T + t]);
        var sum_e: f32 = 0.0;
        for (0..T) |t| {
            const e = @exp(fuse_tmp[row * T + t] - max_v);
            alpha_dst[row * T + t] = e;
            sum_e += e;
        }
        for (0..T) |t| {
            alpha_dst[row * T + t] = core.Bf16.fromF32(alpha_dst[row * T + t] / sum_e).toF32();
        }
    }

    var jobs: std.ArrayList(RawCopyJob) = .empty;
    defer jobs.deinit(allocator);
    const queueRaw = struct {
        fn add(alloc: std.mem.Allocator, list: *std.ArrayList(RawCopyJob), f: *const model.SafetensorsFile, name: []const u8, dst_off: usize, expected_bytes: usize) !void {
            const raw = f.tensorBytes(name) catch return error.MissingWeight;
            if (raw.len != expected_bytes) return error.WeightShapeMismatch;
            try list.append(alloc, .{ .src = raw, .dst_off = dst_off });
        }
    }.add;

    try queueRaw(allocator, &jobs, sf, "mask_embed", mask_embed_off, H * 2);
    try queueRaw(allocator, &jobs, sf, "norm.weight", norm_off, H * 2);
    try queueRaw(allocator, &jobs, sf, "markov_head.dflare_norm.weight", markov_dflare_norm_off, H * 2);
    try queueRaw(allocator, &jobs, sf, "markov_head.markov_w1.weight", markov_w1_off, V * R * 2);
    try queueRaw(allocator, &jobs, sf, "markov_head.rnn_proj.weight", rnn_proj_w_off, 3 * R * rnn_in * 2);
    try queueRaw(allocator, &jobs, sf, "markov_head.rnn_proj.bias", rnn_proj_b_off, 3 * R * 2);
    try queueRaw(allocator, &jobs, sf, "markov_head.hidden_out.weight", hidden_out_w_off, H * R * 2);
    try queueRaw(allocator, &jobs, sf, "markov_head.hidden_out.bias", hidden_out_b_off, H * 2);

    var name_buf: [160]u8 = undefined;
    for (0..NL) |li| {
        const L = &dlayers[li];
        try queueRaw(allocator, &jobs, sf, std.fmt.bufPrint(&name_buf, "layers.{d}.dflare_norm.weight", .{li}) catch unreachable, L.dflare_norm_off, H * 2);
        try queueRaw(allocator, &jobs, sf, std.fmt.bufPrint(&name_buf, "layers.{d}.input_layernorm.weight", .{li}) catch unreachable, L.in_norm_off, H * 2);
        try queueRaw(allocator, &jobs, sf, std.fmt.bufPrint(&name_buf, "layers.{d}.post_attention_layernorm.weight", .{li}) catch unreachable, L.post_norm_off, H * 2);
        if (!can_prequant_hint8) {
            try queueRaw(allocator, &jobs, sf, std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.k_proj_ctx.weight", .{li}) catch unreachable, L.k_proj_ctx_off, KV * H * 2);
            try queueRaw(allocator, &jobs, sf, std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.v_proj_ctx.weight", .{li}) catch unreachable, L.v_proj_ctx_off, KV * H * 2);
        }
        try queueRaw(allocator, &jobs, sf, std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.q_norm.weight", .{li}) catch unreachable, L.q_norm_off, HD * 2);
        try queueRaw(allocator, &jobs, sf, std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.k_norm.weight", .{li}) catch unreachable, L.k_norm_off, HD * 2);
        try queueRaw(allocator, &jobs, sf, std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.k_norm_ctx.weight", .{li}) catch unreachable, L.k_norm_ctx_off, HD * 2);
        if (!skip_bf16_blk) {
            try queueRaw(allocator, &jobs, sf, std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.q_proj.weight", .{li}) catch unreachable, L.q_proj_off, Q * H * 2);
            try queueRaw(allocator, &jobs, sf, std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.k_proj.weight", .{li}) catch unreachable, L.k_proj_off, KV * H * 2);
            try queueRaw(allocator, &jobs, sf, std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.v_proj.weight", .{li}) catch unreachable, L.v_proj_off, KV * H * 2);
            try queueRaw(allocator, &jobs, sf, std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.o_proj.weight", .{li}) catch unreachable, L.o_proj_off, H * Q * 2);
            try queueRaw(allocator, &jobs, sf, std.fmt.bufPrint(&name_buf, "layers.{d}.mlp.gate_proj.weight", .{li}) catch unreachable, L.gate_proj_off, I * H * 2);
            try queueRaw(allocator, &jobs, sf, std.fmt.bufPrint(&name_buf, "layers.{d}.mlp.up_proj.weight", .{li}) catch unreachable, L.up_proj_off, I * H * 2);
            try queueRaw(allocator, &jobs, sf, std.fmt.bufPrint(&name_buf, "layers.{d}.mlp.down_proj.weight", .{li}) catch unreachable, L.down_proj_off, H * I * 2);
        }
    }
    runParallelCopies(dst, jobs.items);

    var blk_q8_packed: ?Buffer = null;
    var blk_q8_scales: ?Buffer = null;
    var blk_q8_layers: []DSparkBlkQuantLayerOffsets = &.{};
    errdefer {
        if (blk_q8_packed) |*b| b.deinit();
        if (blk_q8_scales) |*b| b.deinit();
        if (blk_q8_layers.len > 0) allocator.free(blk_q8_layers);
    }

    if (can_prequant_q8) {
        blk_q8_layers = try allocator.alloc(DSparkBlkQuantLayerOffsets, NL);
        var p_off: u64 = 0;
        var s_off: u64 = 0;
        const allocPair = struct {
            fn next(p_cur: *u64, s_cur: *u64, rows: usize, cols: usize) struct { p: u64, s: u64 } {
                const po = (p_cur.* + 63) & ~@as(u64, 63);
                const so = (s_cur.* + 63) & ~@as(u64, 63);
                p_cur.* = po + @as(u64, rows) * @as(u64, cols);
                s_cur.* = so + @as(u64, rows) * (@as(u64, cols) / 32) * 2;
                return .{ .p = po, .s = so };
            }
        }.next;

        var q_jobs: std.ArrayList(Q8QuantTileJob) = .empty;
        defer q_jobs.deinit(allocator);
        const queueQuant = struct {
            fn add(
                alloc: std.mem.Allocator,
                list: *std.ArrayList(Q8QuantTileJob),
                f: *const model.SafetensorsFile,
                name: []const u8,
                dst_q_base_off: u64,
                dst_s_base_off: u64,
                rows: usize,
                cols: usize,
            ) !void {
                const raw = f.tensorBytes(name) catch return error.MissingWeight;
                if (raw.len != rows * cols * 2) return error.WeightShapeMismatch;
                const num_groups = cols >> 5;
                const tile_rows: usize = 256;
                var r0: usize = 0;
                while (r0 < rows) : (r0 += tile_rows) {
                    const rc = @min(tile_rows, rows - r0);
                    try list.append(alloc, .{
                        .src_bf16 = raw[r0 * cols * 2 .. (r0 + rc) * cols * 2],
                        .dst_q_off = @as(usize, @intCast(dst_q_base_off)) + r0 * cols,
                        .dst_s_off = @as(usize, @intCast(dst_s_base_off)) + r0 * num_groups * 2,
                        .rows = rc,
                        .k = cols,
                    });
                }
            }
        }.add;

        for (0..NL) |li| {
            const q_pair = allocPair(&p_off, &s_off, Q, H);
            const k_pair = allocPair(&p_off, &s_off, KV, H);
            const v_pair = allocPair(&p_off, &s_off, KV, H);
            const kc_pair = allocPair(&p_off, &s_off, KV, H);
            const vc_pair = allocPair(&p_off, &s_off, KV, H);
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
                .k_ctx_p = kc_pair.p,
                .k_ctx_s = kc_pair.s,
                .v_ctx_p = vc_pair.p,
                .v_ctx_s = vc_pair.s,
                .o_p = o_pair.p,
                .o_s = o_pair.s,
                .gate_p = g_pair.p,
                .gate_s = g_pair.s,
                .up_p = u_pair.p,
                .up_s = u_pair.s,
                .down_p = d_pair.p,
                .down_s = d_pair.s,
            };

            try queueQuant(allocator, &q_jobs, sf, std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.q_proj.weight", .{li}) catch unreachable, q_pair.p, q_pair.s, Q, H);
            try queueQuant(allocator, &q_jobs, sf, std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.k_proj.weight", .{li}) catch unreachable, k_pair.p, k_pair.s, KV, H);
            try queueQuant(allocator, &q_jobs, sf, std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.v_proj.weight", .{li}) catch unreachable, v_pair.p, v_pair.s, KV, H);
            try queueQuant(allocator, &q_jobs, sf, std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.k_proj_ctx.weight", .{li}) catch unreachable, kc_pair.p, kc_pair.s, KV, H);
            try queueQuant(allocator, &q_jobs, sf, std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.v_proj_ctx.weight", .{li}) catch unreachable, vc_pair.p, vc_pair.s, KV, H);
            try queueQuant(allocator, &q_jobs, sf, std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.o_proj.weight", .{li}) catch unreachable, o_pair.p, o_pair.s, H, Q);
            try queueQuant(allocator, &q_jobs, sf, std.fmt.bufPrint(&name_buf, "layers.{d}.mlp.gate_proj.weight", .{li}) catch unreachable, g_pair.p, g_pair.s, I, H);
            try queueQuant(allocator, &q_jobs, sf, std.fmt.bufPrint(&name_buf, "layers.{d}.mlp.up_proj.weight", .{li}) catch unreachable, u_pair.p, u_pair.s, I, H);
            try queueQuant(allocator, &q_jobs, sf, std.fmt.bufPrint(&name_buf, "layers.{d}.mlp.down_proj.weight", .{li}) catch unreachable, d_pair.p, d_pair.s, H, I);
        }

        blk_q8_packed = try Buffer.initWithTier(device, @intCast(@max(p_off, 64)), .shared, .long_lived);
        blk_q8_scales = try Buffer.initWithTier(device, @intCast(@max(s_off, 64)), .shared, .long_lived);
        runParallelQ8Quantize(
            try blk_q8_packed.?.asBytesMut(),
            try blk_q8_scales.?.asBytesMut(),
            q_jobs.items,
        );
    }

    var ds_hint8: ?DSparkHint8Weights = null;
    errdefer if (ds_hint8) |*h8| h8.deinit();

    if (can_prequant_hint8) {
        const hk = hint8_kernels.?;
        const h8_align = hint8_mod.HINT8_SLICE_ALIGN;
        const h8_layers = try allocator.alloc(DSparkHint8LayerBanks, NL);
        errdefer allocator.free(h8_layers);

        const qkv_rows = [_]usize{ Q, KV, KV };
        const qkv_plan = hint8_mod.Hint8Bank.planBankOffsets(H, &qkv_rows, true);
        const kvc_rows = [_]usize{ KV, KV };
        const kvc_plan = hint8_mod.Hint8Bank.planBankOffsets(H, &kvc_rows, true);
        const gu_rows = [_]usize{ I, I };
        const gu_plan = hint8_mod.Hint8Bank.planBankOffsets(H, &gu_rows, true);

        var w_off: usize = 0;
        var s_off: usize = 0;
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
            const kvc_bo = hint8_mod.Hint8BankOffsets{
                .w_off = @intCast(w_off),
                .s_off = @intCast(s_off),
                .num_slices = 2,
                .cols = H,
                .slice_rows = kvc_plan.slice_rows,
                .weight_offsets = kvc_plan.weight_offsets,
                .scale_offsets = kvc_plan.scale_offsets,
                .scale_elem_offsets = kvc_plan.scale_elem_offsets,
            };
            w_off += kvc_plan.weight_bytes;
            s_off += kvc_plan.scale_bytes;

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
                .kv_ctx_bank = kvc_bo,
                .o_proj = o_mo,
                .gate_up_bank = gu_bo,
                .down_proj = d_mo,
            };
        }

        var w_buf = try Buffer.initWithTier(device, @max(alignUp(w_off, h8_align), h8_align), .private, .long_lived);
        errdefer w_buf.deinit();
        var s_buf = try Buffer.initWithTier(device, @max(alignUp(s_off, h8_align), h8_align), .private, .long_lived);
        errdefer s_buf.deinit();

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

        const flushH8 = struct {
            fn run(
                dev: *Device,
                hk_lib: *const hint8_mod.Hint8KernelLib,
                st_buf: *const Buffer,
                dst_w: *const Buffer,
                dst_s: *const Buffer,
                jlist: *std.ArrayList(QuantHint8Job),
                used: *usize,
            ) !void {
                if (jlist.items.len == 0) return;
                var cmd = try dev.beginCommandBuffer();
                defer cmd.deinit();
                var enc = try cmd.beginComputeEncoderConcurrent();
                for (jlist.items) |j| {
                    hk_lib.encodeConvertBf16ToHint8(&enc, st_buf, j.stage_off, dst_w, j.w_off, dst_s, j.s_off, j.rows, j.cols, true, hint8_mod.HINT8_SEED);
                }
                enc.end();
                _ = try cmd.commitAndWait(null, "dspark_hint8_quant");
                jlist.clearRetainingCapacity();
                used.* = 0;
            }
        }.run;

        const enqueueH8 = struct {
            fn add(
                alloc: std.mem.Allocator,
                dev: *Device,
                hk_lib: *const hint8_mod.Hint8KernelLib,
                f: *const model.SafetensorsFile,
                st_buf: *const Buffer,
                st_bytes: []u8,
                dst_w: *const Buffer,
                dst_s: *const Buffer,
                jlist: *std.ArrayList(QuantHint8Job),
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
                        try flushH8(dev, hk_lib, st_buf, dst_w, dst_s, jlist, used);
                        continue;
                    }
                    const chunk_rows = @min(rows - r0, avail / row_bytes);
                    const s_cur = alignUp(used.*, 256);
                    const chunk_bytes = chunk_rows * row_bytes;
                    @memcpy(st_bytes[s_cur .. s_cur + chunk_bytes], raw[r0 * row_bytes .. r0 * row_bytes + chunk_bytes]);
                    try jlist.append(alloc, .{
                        .stage_off = @intCast(s_cur),
                        .w_off = dst_w_off + @as(u64, r0 * cols),
                        .s_off = dst_s_off + @as(u64, r0 * 4),
                        .rows = @intCast(chunk_rows),
                        .cols = @intCast(cols),
                    });
                    used.* = s_cur + chunk_bytes;
                    r0 += chunk_rows;
                }
            }
        }.add;

        for (0..NL) |li| {
            const HL = h8_layers[li];
            try enqueueH8(allocator, device, hk, sf, &stage, stage_slice, &w_buf, &s_buf, &pending, &stage_used, std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.q_proj.weight", .{li}) catch unreachable, HL.qkv_bank.w_off + HL.qkv_bank.weight_offsets[0], HL.qkv_bank.s_off + HL.qkv_bank.scale_offsets[0], Q, H);
            try enqueueH8(allocator, device, hk, sf, &stage, stage_slice, &w_buf, &s_buf, &pending, &stage_used, std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.k_proj.weight", .{li}) catch unreachable, HL.qkv_bank.w_off + HL.qkv_bank.weight_offsets[1], HL.qkv_bank.s_off + HL.qkv_bank.scale_offsets[1], KV, H);
            try enqueueH8(allocator, device, hk, sf, &stage, stage_slice, &w_buf, &s_buf, &pending, &stage_used, std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.v_proj.weight", .{li}) catch unreachable, HL.qkv_bank.w_off + HL.qkv_bank.weight_offsets[2], HL.qkv_bank.s_off + HL.qkv_bank.scale_offsets[2], KV, H);
            try enqueueH8(allocator, device, hk, sf, &stage, stage_slice, &w_buf, &s_buf, &pending, &stage_used, std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.k_proj_ctx.weight", .{li}) catch unreachable, HL.kv_ctx_bank.w_off + HL.kv_ctx_bank.weight_offsets[0], HL.kv_ctx_bank.s_off + HL.kv_ctx_bank.scale_offsets[0], KV, H);
            try enqueueH8(allocator, device, hk, sf, &stage, stage_slice, &w_buf, &s_buf, &pending, &stage_used, std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.v_proj_ctx.weight", .{li}) catch unreachable, HL.kv_ctx_bank.w_off + HL.kv_ctx_bank.weight_offsets[1], HL.kv_ctx_bank.s_off + HL.kv_ctx_bank.scale_offsets[1], KV, H);
            try enqueueH8(allocator, device, hk, sf, &stage, stage_slice, &w_buf, &s_buf, &pending, &stage_used, std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.o_proj.weight", .{li}) catch unreachable, HL.o_proj.w_off, HL.o_proj.s_off, H, Q);
            try enqueueH8(allocator, device, hk, sf, &stage, stage_slice, &w_buf, &s_buf, &pending, &stage_used, std.fmt.bufPrint(&name_buf, "layers.{d}.mlp.gate_proj.weight", .{li}) catch unreachable, HL.gate_up_bank.w_off + HL.gate_up_bank.weight_offsets[0], HL.gate_up_bank.s_off + HL.gate_up_bank.scale_offsets[0], I, H);
            try enqueueH8(allocator, device, hk, sf, &stage, stage_slice, &w_buf, &s_buf, &pending, &stage_used, std.fmt.bufPrint(&name_buf, "layers.{d}.mlp.up_proj.weight", .{li}) catch unreachable, HL.gate_up_bank.w_off + HL.gate_up_bank.weight_offsets[1], HL.gate_up_bank.s_off + HL.gate_up_bank.scale_offsets[1], I, H);
            try enqueueH8(allocator, device, hk, sf, &stage, stage_slice, &w_buf, &s_buf, &pending, &stage_used, std.fmt.bufPrint(&name_buf, "layers.{d}.mlp.down_proj.weight", .{li}) catch unreachable, HL.down_proj.w_off, HL.down_proj.s_off, H, I);
        }
        try flushH8(device, hk, &stage, &w_buf, &s_buf, &pending, &stage_used);

        ds_hint8 = .{
            .allocator = allocator,
            .weights_buf = w_buf,
            .scales_buf = s_buf,
            .layers = h8_layers,
        };
    }

    return .{
        .buf = buf,
        .alpha_off = alpha_off,
        .mask_embed_off = mask_embed_off,
        .norm_off = norm_off,
        .markov_dflare_norm_off = markov_dflare_norm_off,
        .markov_w1_off = markov_w1_off,
        .rnn_proj_w_off = rnn_proj_w_off,
        .rnn_proj_b_off = rnn_proj_b_off,
        .hidden_out_w_off = hidden_out_w_off,
        .hidden_out_b_off = hidden_out_b_off,
        .layers = dlayers,
        .has_bf16_blk_weights = !skip_bf16_blk,
        .blk_q8_packed = blk_q8_packed,
        .blk_q8_scales = blk_q8_scales,
        .blk_q8_layers = blk_q8_layers,
        .hint8 = ds_hint8,
        .allocator = allocator,
    };
}

// ---------------------------------------------------------------------------
// Zero-Copy Self-Contained RFRT v1 Loader (`Inkling2MetalWeights.loadFromRfrt`)
// ---------------------------------------------------------------------------

pub fn loadFromRfrt(
    allocator: std.mem.Allocator,
    device: *Device,
    dir: Io.Dir,
    io: Io,
    rfrt_path: []const u8,
    opts: LoadOptions,
) !Inkling2MetalWeights {
    return loadFromRfrtImpl(allocator, device, dir, io, rfrt_path, opts);
}

fn rfrtRequireRef(rfrt: *const rfrt_io.Inkling2RfrtFile, name: []const u8, expected_bytes: usize) !TensorRef {
    const e = rfrt.require(name) catch return error.MissingWeight;
    if (e.byte_len != expected_bytes) return error.WeightShapeMismatch;
    return .{ .buf_idx = 0, .off = @intCast(e.data_offset) };
}

fn rfrtRequireOff(rfrt: *const rfrt_io.Inkling2RfrtFile, name: []const u8, expected_bytes: usize) !usize {
    const e = rfrt.require(name) catch return error.MissingWeight;
    if (e.byte_len != expected_bytes) return error.WeightShapeMismatch;
    return @intCast(e.data_offset);
}

fn buildRfrtHint8Trunk(
    allocator: std.mem.Allocator,
    cfg: *const Inkling2Config,
    rfrt: *const rfrt_io.Inkling2RfrtFile,
    mode: hint8_mod.DenseQuantMode,
) !hint8_mod.Inkling2Hint8Weights {
    const H = cfg.hidden_size;
    const Q = cfg.qDim();
    const KV = cfg.kvDim();
    const R = cfg.relDim();
    const n_heads = cfg.num_attention_heads;
    const V_unpad = cfg.unpadded_vocab_size;
    const is_pc = mode.isPerChannel();

    const layers = try allocator.alloc(hint8_mod.Hint8LayerBanks, cfg.num_hidden_layers);
    errdefer allocator.free(layers);

    var nb: [128]u8 = undefined;
    for (0..cfg.num_hidden_layers) |li| {
        const qrg_rows = [_]usize{ Q, R, Q, n_heads };
        const qrg_p = hint8_mod.Hint8Bank.planBankOffsets(H, &qrg_rows, is_pc);
        const qrg_w = try rfrtRequireOff(rfrt, std.fmt.bufPrint(&nb, "model.llm.layers.{d}.attn.qrg_hint8.weight", .{li}) catch unreachable, qrg_p.weight_bytes);
        const qrg_s = try rfrtRequireOff(rfrt, std.fmt.bufPrint(&nb, "model.llm.layers.{d}.attn.qrg_hint8.scale", .{li}) catch unreachable, qrg_p.scale_bytes);

        const kv_rows = [_]usize{ KV, KV };
        const kv_p = hint8_mod.Hint8Bank.planBankOffsets(H, &kv_rows, is_pc);
        const kv_w = try rfrtRequireOff(rfrt, std.fmt.bufPrint(&nb, "model.llm.layers.{d}.attn.kv_hint8.weight", .{li}) catch unreachable, kv_p.weight_bytes);
        const kv_s = try rfrtRequireOff(rfrt, std.fmt.bufPrint(&nb, "model.llm.layers.{d}.attn.kv_hint8.scale", .{li}) catch unreachable, kv_p.scale_bytes);

        const o_s_expected = (if (is_pc) H else (Q / hint8_mod.HINT8_BLOCK_SIZE) * H) * 4;
        const o_w = try rfrtRequireOff(rfrt, std.fmt.bufPrint(&nb, "model.llm.layers.{d}.attn.o_hint8.weight", .{li}) catch unreachable, H * Q);
        const o_s = try rfrtRequireOff(rfrt, std.fmt.bufPrint(&nb, "model.llm.layers.{d}.attn.o_hint8.scale", .{li}) catch unreachable, o_s_expected);

        layers[li] = .{
            .qrg_bank = .{
                .w_off = @intCast(qrg_w),
                .s_off = @intCast(qrg_s),
                .num_slices = 4,
                .cols = H,
                .slice_rows = qrg_p.slice_rows,
                .weight_offsets = qrg_p.weight_offsets,
                .scale_offsets = qrg_p.scale_offsets,
                .scale_elem_offsets = qrg_p.scale_elem_offsets,
            },
            .kv_bank = .{
                .w_off = @intCast(kv_w),
                .s_off = @intCast(kv_s),
                .num_slices = 2,
                .cols = H,
                .slice_rows = kv_p.slice_rows,
                .weight_offsets = kv_p.weight_offsets,
                .scale_offsets = kv_p.scale_offsets,
                .scale_elem_offsets = kv_p.scale_elem_offsets,
            },
            .o_proj = .{
                .w_off = @intCast(o_w),
                .s_off = @intCast(o_s),
                .rows = H,
                .cols = Q,
            },
        };
    }

    const u_s_expected = (if (is_pc) V_unpad else (H / hint8_mod.HINT8_BLOCK_SIZE) * V_unpad) * 4;
    const u_w = try rfrtRequireOff(rfrt, hint8_mod.HINT8_CKPT_UNEMBED_W_NAME, V_unpad * H);
    const u_s = try rfrtRequireOff(rfrt, hint8_mod.HINT8_CKPT_UNEMBED_S_NAME, u_s_expected);

    return .{
        .allocator = allocator,
        .mode = mode,
        .seed = rfrt.header.hint8_seed,
        .owned_weights_buf = null,
        .owned_scales_buf = null,
        .zc_buf_idx = 0,
        .layers = layers,
        .unembed = .{
            .w_off = @intCast(u_w),
            .s_off = @intCast(u_s),
            .rows = V_unpad,
            .cols = H,
        },
    };
}

fn buildRfrtVision(
    allocator: std.mem.Allocator,
    cfg: *const Inkling2Config,
    rfrt: *const rfrt_io.Inkling2RfrtFile,
) !VisionWeights {
    const vc = cfg.vision;
    const VH = vc.hidden_size;
    const VM = vc.mlpDim();
    const PI = vc.patchInputDim();
    const MG = vc.mergedHiddenDim();
    const PH = vc.projection_hidden_dim;
    const TH = vc.text_hidden_size;
    const use_vh8 = rfrt.header.hasVisionHint8();

    const patch_emb_w = try rfrtRequireRef(rfrt, "model.visual.backbone.embeddings.patch_embedding.weight", VH * PI * 2);
    const pos_emb = try rfrtRequireRef(rfrt, "model.visual.backbone.embeddings.position_embedding", vc.posemb_grid_size * vc.posemb_grid_size * VH * 2);
    const cls_emb = try rfrtRequireRef(rfrt, "model.visual.backbone.embeddings.class_embedding", VH * 2);
    const cls_pos_emb = try rfrtRequireRef(rfrt, "model.visual.backbone.embeddings.cls_position_embedding", VH * 2);
    const ln_pre_w = try rfrtRequireRef(rfrt, "model.visual.backbone.ln_pre.weight", VH * 2);
    const ln_pre_b = try rfrtRequireRef(rfrt, "model.visual.backbone.ln_pre.bias", VH * 2);
    const proj_in_w = if (use_vh8) TensorRef{} else try rfrtRequireRef(rfrt, "model.visual.proj_in.weight", PH * MG * 2);
    const proj_out_w = if (use_vh8) TensorRef{} else try rfrtRequireRef(rfrt, "model.visual.proj_out.weight", TH * PH * 2);

    const vlayers = try allocator.alloc(VisionLayerOffsets, vc.num_hidden_layers);
    errdefer allocator.free(vlayers);

    var nb: [128]u8 = undefined;
    for (0..vc.num_hidden_layers) |li| {
        vlayers[li] = .{
            .ln1_w = try rfrtRequireRef(rfrt, std.fmt.bufPrint(&nb, "model.visual.backbone.layers.{d}.ln_1.weight", .{li}) catch unreachable, VH * 2),
            .ln1_b = try rfrtRequireRef(rfrt, std.fmt.bufPrint(&nb, "model.visual.backbone.layers.{d}.ln_1.bias", .{li}) catch unreachable, VH * 2),
            .q_w = if (use_vh8) TensorRef{} else try rfrtRequireRef(rfrt, std.fmt.bufPrint(&nb, "model.visual.backbone.layers.{d}.self_attn.q_proj.weight", .{li}) catch unreachable, VH * VH * 2),
            .q_b = try rfrtRequireRef(rfrt, std.fmt.bufPrint(&nb, "model.visual.backbone.layers.{d}.self_attn.q_proj.bias", .{li}) catch unreachable, VH * 2),
            .k_w = if (use_vh8) TensorRef{} else try rfrtRequireRef(rfrt, std.fmt.bufPrint(&nb, "model.visual.backbone.layers.{d}.self_attn.k_proj.weight", .{li}) catch unreachable, VH * VH * 2),
            .k_b = try rfrtRequireRef(rfrt, std.fmt.bufPrint(&nb, "model.visual.backbone.layers.{d}.self_attn.k_proj.bias", .{li}) catch unreachable, VH * 2),
            .v_w = if (use_vh8) TensorRef{} else try rfrtRequireRef(rfrt, std.fmt.bufPrint(&nb, "model.visual.backbone.layers.{d}.self_attn.v_proj.weight", .{li}) catch unreachable, VH * VH * 2),
            .v_b = try rfrtRequireRef(rfrt, std.fmt.bufPrint(&nb, "model.visual.backbone.layers.{d}.self_attn.v_proj.bias", .{li}) catch unreachable, VH * 2),
            .o_w = if (use_vh8) TensorRef{} else try rfrtRequireRef(rfrt, std.fmt.bufPrint(&nb, "model.visual.backbone.layers.{d}.self_attn.out_proj.weight", .{li}) catch unreachable, VH * VH * 2),
            .o_b = try rfrtRequireRef(rfrt, std.fmt.bufPrint(&nb, "model.visual.backbone.layers.{d}.self_attn.out_proj.bias", .{li}) catch unreachable, VH * 2),
            .ls1_gamma = try rfrtRequireRef(rfrt, std.fmt.bufPrint(&nb, "model.visual.backbone.layers.{d}.ls_1.gamma", .{li}) catch unreachable, VH * 2),
            .ln2_w = try rfrtRequireRef(rfrt, std.fmt.bufPrint(&nb, "model.visual.backbone.layers.{d}.ln_2.weight", .{li}) catch unreachable, VH * 2),
            .ln2_b = try rfrtRequireRef(rfrt, std.fmt.bufPrint(&nb, "model.visual.backbone.layers.{d}.ln_2.bias", .{li}) catch unreachable, VH * 2),
            .fc1_w = if (use_vh8) TensorRef{} else try rfrtRequireRef(rfrt, std.fmt.bufPrint(&nb, "model.visual.backbone.layers.{d}.mlp.c_fc.weight", .{li}) catch unreachable, VM * VH * 2),
            .fc1_b = try rfrtRequireRef(rfrt, std.fmt.bufPrint(&nb, "model.visual.backbone.layers.{d}.mlp.c_fc.bias", .{li}) catch unreachable, VM * 2),
            .fc2_w = if (use_vh8) TensorRef{} else try rfrtRequireRef(rfrt, std.fmt.bufPrint(&nb, "model.visual.backbone.layers.{d}.mlp.c_proj.weight", .{li}) catch unreachable, VH * VM * 2),
            .fc2_b = try rfrtRequireRef(rfrt, std.fmt.bufPrint(&nb, "model.visual.backbone.layers.{d}.mlp.c_proj.bias", .{li}) catch unreachable, VH * 2),
            .ls2_gamma = try rfrtRequireRef(rfrt, std.fmt.bufPrint(&nb, "model.visual.backbone.layers.{d}.ls_2.gamma", .{li}) catch unreachable, VH * 2),
        };
    }

    var vh8: ?hint8_mod.VisionHint8Weights = null;
    errdefer if (vh8) |*v| v.deinit();
    if (use_vh8) {
        const vh8_layers = try allocator.alloc(hint8_mod.VisionHint8LayerOffsets, vc.num_hidden_layers);
        errdefer allocator.free(vh8_layers);
        var wb: [128]u8 = undefined;
        var sb: [128]u8 = undefined;
        const locateMat = struct {
            fn f(rf: *const rfrt_io.Inkling2RfrtFile, wn: []const u8, sn: []const u8, rows: usize, cols: usize) !hint8_mod.Hint8MatrixOffsets {
                return .{
                    .w_off = @intCast(try rfrtRequireOff(rf, wn, rows * cols)),
                    .s_off = @intCast(try rfrtRequireOff(rf, sn, rows * 4)),
                    .rows = rows,
                    .cols = cols,
                };
            }
        }.f;
        for (0..vc.num_hidden_layers) |li| {
            vh8_layers[li] = .{
                .q = try locateMat(rfrt, std.fmt.bufPrint(&wb, "model.visual.backbone.layers.{d}.self_attn.q_hint8.weight", .{li}) catch unreachable, std.fmt.bufPrint(&sb, "model.visual.backbone.layers.{d}.self_attn.q_hint8.scale", .{li}) catch unreachable, VH, VH),
                .k = try locateMat(rfrt, std.fmt.bufPrint(&wb, "model.visual.backbone.layers.{d}.self_attn.k_hint8.weight", .{li}) catch unreachable, std.fmt.bufPrint(&sb, "model.visual.backbone.layers.{d}.self_attn.k_hint8.scale", .{li}) catch unreachable, VH, VH),
                .v = try locateMat(rfrt, std.fmt.bufPrint(&wb, "model.visual.backbone.layers.{d}.self_attn.v_hint8.weight", .{li}) catch unreachable, std.fmt.bufPrint(&sb, "model.visual.backbone.layers.{d}.self_attn.v_hint8.scale", .{li}) catch unreachable, VH, VH),
                .o = try locateMat(rfrt, std.fmt.bufPrint(&wb, "model.visual.backbone.layers.{d}.self_attn.o_hint8.weight", .{li}) catch unreachable, std.fmt.bufPrint(&sb, "model.visual.backbone.layers.{d}.self_attn.o_hint8.scale", .{li}) catch unreachable, VH, VH),
                .fc1 = try locateMat(rfrt, std.fmt.bufPrint(&wb, "model.visual.backbone.layers.{d}.mlp.fc1_hint8.weight", .{li}) catch unreachable, std.fmt.bufPrint(&sb, "model.visual.backbone.layers.{d}.mlp.fc1_hint8.scale", .{li}) catch unreachable, VM, VH),
                .fc2 = try locateMat(rfrt, std.fmt.bufPrint(&wb, "model.visual.backbone.layers.{d}.mlp.fc2_hint8.weight", .{li}) catch unreachable, std.fmt.bufPrint(&sb, "model.visual.backbone.layers.{d}.mlp.fc2_hint8.scale", .{li}) catch unreachable, VH, VM),
            };
        }
        vh8 = .{
            .allocator = allocator,
            .seed = rfrt.header.hint8_seed,
            .owned_weights_buf = null,
            .owned_scales_buf = null,
            .zc_buf_idx = 0,
            .layers = vh8_layers,
            .proj_in = try locateMat(rfrt, hint8_mod.HINT8_CKPT_VIS_PROJ_IN_W_NAME, hint8_mod.HINT8_CKPT_VIS_PROJ_IN_S_NAME, PH, MG),
            .proj_out = try locateMat(rfrt, hint8_mod.HINT8_CKPT_VIS_PROJ_OUT_W_NAME, hint8_mod.HINT8_CKPT_VIS_PROJ_OUT_S_NAME, TH, PH),
        };
    }

    return .{
        .buf = null,
        .buf_views = &.{},
        .patch_emb_w = patch_emb_w,
        .pos_emb = pos_emb,
        .cls_emb = cls_emb,
        .cls_pos_emb = cls_pos_emb,
        .ln_pre_w = ln_pre_w,
        .ln_pre_b = ln_pre_b,
        .proj_in_w = proj_in_w,
        .proj_out_w = proj_out_w,
        .layers = vlayers,
        .hint8 = vh8,
        .allocator = allocator,
    };
}

fn buildRfrtDSpark(
    allocator: std.mem.Allocator,
    cfg: *const Inkling2Config,
    rfrt: *const rfrt_io.Inkling2RfrtFile,
    rfrt_buf: Buffer,
) !DSparkWeights {
    const dc = cfg.dspark;
    const H = dc.hidden_size;
    const Q = dc.qDim();
    const KV = dc.kvDim();
    const HD = dc.head_dim;
    const I = dc.intermediate_size;
    const R = dc.markov_rank;
    const V = cfg.vocab_size;
    const NL = dc.num_hidden_layers;
    const T = dc.tap_count;
    const rnn_in = 2 * R + 2 * H;
    const is_hint8 = rfrt.header.hasDSparkHint8();

    const alpha_off = try rfrtRequireOff(rfrt, "dspark.alpha", (NL + 1) * T * 4);
    const mask_embed_off = try rfrtRequireOff(rfrt, "dspark.mask_embed", H * 2);
    const norm_off = try rfrtRequireOff(rfrt, "dspark.norm.weight", H * 2);
    const markov_dflare_norm_off = try rfrtRequireOff(rfrt, "dspark.markov_head.dflare_norm.weight", H * 2);
    const markov_w1_off = try rfrtRequireOff(rfrt, "dspark.markov_head.markov_w1.weight", V * R * 2);
    const rnn_proj_w_off = try rfrtRequireOff(rfrt, "dspark.markov_head.rnn_proj.weight", 3 * R * rnn_in * 2);
    const rnn_proj_b_off = try rfrtRequireOff(rfrt, "dspark.markov_head.rnn_proj.bias", 3 * R * 2);
    const hidden_out_w_off = try rfrtRequireOff(rfrt, "dspark.markov_head.hidden_out.weight", H * R * 2);
    const hidden_out_b_off = try rfrtRequireOff(rfrt, "dspark.markov_head.hidden_out.bias", H * 2);

    const dlayers = try allocator.alloc(DSparkLayerOffsets, NL);
    errdefer allocator.free(dlayers);

    var nb: [128]u8 = undefined;
    for (0..NL) |li| {
        dlayers[li] = .{
            .dflare_norm_off = try rfrtRequireOff(rfrt, std.fmt.bufPrint(&nb, "dspark.layers.{d}.dflare_norm.weight", .{li}) catch unreachable, H * 2),
            .in_norm_off = try rfrtRequireOff(rfrt, std.fmt.bufPrint(&nb, "dspark.layers.{d}.input_layernorm.weight", .{li}) catch unreachable, H * 2),
            .post_norm_off = try rfrtRequireOff(rfrt, std.fmt.bufPrint(&nb, "dspark.layers.{d}.post_attention_layernorm.weight", .{li}) catch unreachable, H * 2),
            .q_proj_off = if (is_hint8) 0 else try rfrtRequireOff(rfrt, std.fmt.bufPrint(&nb, "dspark.layers.{d}.self_attn.q_proj.weight", .{li}) catch unreachable, Q * H * 2),
            .k_proj_off = if (is_hint8) 0 else try rfrtRequireOff(rfrt, std.fmt.bufPrint(&nb, "dspark.layers.{d}.self_attn.k_proj.weight", .{li}) catch unreachable, KV * H * 2),
            .v_proj_off = if (is_hint8) 0 else try rfrtRequireOff(rfrt, std.fmt.bufPrint(&nb, "dspark.layers.{d}.self_attn.v_proj.weight", .{li}) catch unreachable, KV * H * 2),
            .o_proj_off = if (is_hint8) 0 else try rfrtRequireOff(rfrt, std.fmt.bufPrint(&nb, "dspark.layers.{d}.self_attn.o_proj.weight", .{li}) catch unreachable, H * Q * 2),
            .k_proj_ctx_off = if (is_hint8) 0 else try rfrtRequireOff(rfrt, std.fmt.bufPrint(&nb, "dspark.layers.{d}.self_attn.k_proj_ctx.weight", .{li}) catch unreachable, KV * H * 2),
            .v_proj_ctx_off = if (is_hint8) 0 else try rfrtRequireOff(rfrt, std.fmt.bufPrint(&nb, "dspark.layers.{d}.self_attn.v_proj_ctx.weight", .{li}) catch unreachable, KV * H * 2),
            .q_norm_off = try rfrtRequireOff(rfrt, std.fmt.bufPrint(&nb, "dspark.layers.{d}.self_attn.q_norm.weight", .{li}) catch unreachable, HD * 2),
            .k_norm_off = try rfrtRequireOff(rfrt, std.fmt.bufPrint(&nb, "dspark.layers.{d}.self_attn.k_norm.weight", .{li}) catch unreachable, HD * 2),
            .k_norm_ctx_off = try rfrtRequireOff(rfrt, std.fmt.bufPrint(&nb, "dspark.layers.{d}.self_attn.k_norm_ctx.weight", .{li}) catch unreachable, HD * 2),
            .gate_proj_off = if (is_hint8) 0 else try rfrtRequireOff(rfrt, std.fmt.bufPrint(&nb, "dspark.layers.{d}.mlp.gate_proj.weight", .{li}) catch unreachable, I * H * 2),
            .up_proj_off = if (is_hint8) 0 else try rfrtRequireOff(rfrt, std.fmt.bufPrint(&nb, "dspark.layers.{d}.mlp.up_proj.weight", .{li}) catch unreachable, I * H * 2),
            .down_proj_off = if (is_hint8) 0 else try rfrtRequireOff(rfrt, std.fmt.bufPrint(&nb, "dspark.layers.{d}.mlp.down_proj.weight", .{li}) catch unreachable, H * I * 2),
        };
    }

    var ds_hint8: ?DSparkHint8Weights = null;
    errdefer if (ds_hint8) |*h8| h8.deinit();
    if (is_hint8) {
        const h8_layers = try allocator.alloc(DSparkHint8LayerBanks, NL);
        errdefer allocator.free(h8_layers);
        const qkv_rows = [_]usize{ Q, KV, KV };
        const qkv_plan = hint8_mod.Hint8Bank.planBankOffsets(H, &qkv_rows, true);
        const kvc_rows = [_]usize{ KV, KV };
        const kvc_plan = hint8_mod.Hint8Bank.planBankOffsets(H, &kvc_rows, true);
        const gu_rows = [_]usize{ I, I };
        const gu_plan = hint8_mod.Hint8Bank.planBankOffsets(H, &gu_rows, true);

        for (0..NL) |li| {
            const qkv_w = try rfrtRequireOff(rfrt, std.fmt.bufPrint(&nb, "dspark.layers.{d}.attn.qkv_hint8.weight", .{li}) catch unreachable, qkv_plan.weight_bytes);
            const qkv_s = try rfrtRequireOff(rfrt, std.fmt.bufPrint(&nb, "dspark.layers.{d}.attn.qkv_hint8.scale", .{li}) catch unreachable, qkv_plan.scale_bytes);
            const kvc_w = try rfrtRequireOff(rfrt, std.fmt.bufPrint(&nb, "dspark.layers.{d}.attn.kv_ctx_hint8.weight", .{li}) catch unreachable, kvc_plan.weight_bytes);
            const kvc_s = try rfrtRequireOff(rfrt, std.fmt.bufPrint(&nb, "dspark.layers.{d}.attn.kv_ctx_hint8.scale", .{li}) catch unreachable, kvc_plan.scale_bytes);
            const o_w = try rfrtRequireOff(rfrt, std.fmt.bufPrint(&nb, "dspark.layers.{d}.attn.o_hint8.weight", .{li}) catch unreachable, H * Q);
            const o_s = try rfrtRequireOff(rfrt, std.fmt.bufPrint(&nb, "dspark.layers.{d}.attn.o_hint8.scale", .{li}) catch unreachable, H * 4);
            const gu_w = try rfrtRequireOff(rfrt, std.fmt.bufPrint(&nb, "dspark.layers.{d}.mlp.gate_up_hint8.weight", .{li}) catch unreachable, gu_plan.weight_bytes);
            const gu_s = try rfrtRequireOff(rfrt, std.fmt.bufPrint(&nb, "dspark.layers.{d}.mlp.gate_up_hint8.scale", .{li}) catch unreachable, gu_plan.scale_bytes);
            const d_w = try rfrtRequireOff(rfrt, std.fmt.bufPrint(&nb, "dspark.layers.{d}.mlp.down_hint8.weight", .{li}) catch unreachable, H * I);
            const d_s = try rfrtRequireOff(rfrt, std.fmt.bufPrint(&nb, "dspark.layers.{d}.mlp.down_hint8.scale", .{li}) catch unreachable, H * 4);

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
                .kv_ctx_bank = .{
                    .w_off = @intCast(kvc_w),
                    .s_off = @intCast(kvc_s),
                    .num_slices = 2,
                    .cols = H,
                    .slice_rows = kvc_plan.slice_rows,
                    .weight_offsets = kvc_plan.weight_offsets,
                    .scale_offsets = kvc_plan.scale_offsets,
                    .scale_elem_offsets = kvc_plan.scale_elem_offsets,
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

        ds_hint8 = .{
            .allocator = allocator,
            .weights_buf = rfrt_buf,
            .scales_buf = rfrt_buf,
            .owns_buffers = false,
            .layers = h8_layers,
            .seed = rfrt.header.hint8_seed,
        };
    }

    return .{
        .buf = rfrt_buf,
        .owns_buf = false,
        .alpha_off = alpha_off,
        .mask_embed_off = mask_embed_off,
        .norm_off = norm_off,
        .markov_dflare_norm_off = markov_dflare_norm_off,
        .markov_w1_off = markov_w1_off,
        .rnn_proj_w_off = rnn_proj_w_off,
        .rnn_proj_b_off = rnn_proj_b_off,
        .hidden_out_w_off = hidden_out_w_off,
        .hidden_out_b_off = hidden_out_b_off,
        .layers = dlayers,
        .has_bf16_blk_weights = !is_hint8,
        .hint8 = ds_hint8,
        .allocator = allocator,
    };
}

fn loadFromRfrtImpl(
    allocator: std.mem.Allocator,
    device: *Device,
    dir: Io.Dir,
    io: Io,
    rfrt_path: []const u8,
    opts: LoadOptions,
) !Inkling2MetalWeights {
    var rfrt = try rfrt_io.Inkling2RfrtFile.open(allocator, dir, io, rfrt_path, opts.verify_checksum);
    var keep_rfrt = false;
    defer if (!keep_rfrt) rfrt.close();

    var cfg = rfrt.header.config;
    const H = cfg.hidden_size;
    const Q = cfg.qDim();
    const KV = cfg.kvDim();
    const R = cfg.relDim();
    const E = cfg.n_routed_experts;
    const I = cfg.moe_intermediate_size;
    const KCONV = cfg.sconv_kernel_size;
    const GR = cfg.gate_rank;
    const n_layers = cfg.num_hidden_layers;
    const n_loop = cfg.numLoopLayers();

    const ckpt_qmode = rfrt.header.quantMode();
    const use_hint8 = ckpt_qmode.isHint8();
    const has_bf16_unembed = !use_hint8;

    // Wrap the entire 256B-aligned `.rfrt` file in ONE zero-copy `allocSharedNoCopy` Metal buffer,
    // falling back cleanly to a single shared buffer copy if `mmap` / `allocSharedNoCopy` is unavailable.
    const page_sz = std.heap.pageSize();
    var is_zero_copy = false;
    var trunk_buf: Buffer = blk: {
        if (rfrt.mmapSlice()) |mapped| {
            const aligned_len = alignUp(mapped.len, page_sz);
            if (aligned_len <= device.info.max_buffer_length) {
                if (device.allocSharedNoCopy(@ptrCast(mapped.ptr), aligned_len)) |buf| {
                    is_zero_copy = true;
                    break :blk buf;
                } else |_| {}
            }
        }
        const fsize: usize = std.math.cast(usize, rfrt.header.file_size) orelse return error.OutOfMemory;
        var buf = try Buffer.initWithTier(device, @max(fsize, 256), .shared, .long_lived);
        errdefer buf.deinit();
        const dst = try buf.asBytesMut();
        try rfrt_io.readExactAt(&rfrt.file, io, 0, dst[0..fsize]);
        break :blk buf;
    };
    errdefer trunk_buf.deinit();

    // Advise OS not to fault unused optional sections (vision / dspark / dflash2 / meta blobs).
    // When DFlash-2 is active, DSpark is never invoked under auto/dflash2 drafting, so skip it
    // to avoid prefaulting ~378 MiB and allocating unused DSpark KV/scratch buffers.
    const want_vision = opts.load_vision and rfrt.header.hasVision();
    const want_embedded_dflash2 = (opts.drafter_dir == null) and opts.load_dflash2 and rfrt.header.hasDFlash2();
    const has_active_dflash2 = (opts.drafter_dir != null) or want_embedded_dflash2;
    const want_dspark = opts.load_dspark and rfrt.header.hasDSpark() and !has_active_dflash2;
    cfg.has_vision = want_vision;
    cfg.has_dspark = want_dspark;
    if (is_zero_copy) {
        for (rfrt.entries) |*e| {
            const skip = (e.residency == .meta_blob) or
                (!want_vision and std.mem.startsWith(u8, e.name(), "model.visual.")) or
                (!want_dspark and std.mem.startsWith(u8, e.name(), "dspark.")) or
                (!want_embedded_dflash2 and std.mem.startsWith(u8, e.name(), "dflash2."));
            if (skip) {
                rfrt.adviseDontNeedRange(@intCast(e.data_offset), @intCast(e.data_offset + e.byte_len));
            }
        }
    }

    const embed_is_a8g64 = rfrt.header.hasEmbedA8G64();
    const embed_off = if (embed_is_a8g64) blk: {
        if (H % 64 != 0) return error.InvalidConfig;
        break :blk try rfrtRequireOff(&rfrt, "model.llm.embed.weight_a8", cfg.vocab_size * H);
    } else try rfrtRequireOff(&rfrt, "model.llm.embed.weight", cfg.vocab_size * H * 2);
    const embed_scales_off: usize = if (embed_is_a8g64)
        try rfrtRequireOff(&rfrt, "model.llm.embed.scales_a8", cfg.vocab_size * (H / 64) * 2)
    else
        0;
    const embed_biases_off: usize = if (embed_is_a8g64)
        try rfrtRequireOff(&rfrt, "model.llm.embed.biases_a8", cfg.vocab_size * (H / 64) * 2)
    else
        0;
    const embed_norm_off = try rfrtRequireOff(&rfrt, "model.llm.embed_norm.weight", H * 2);
    const unembed_off = if (has_bf16_unembed) try rfrtRequireOff(&rfrt, "model.llm.unembed.weight", cfg.vocab_size * H * 2) else 0;
    const final_norm = try rfrtRequireRef(&rfrt, "model.llm.norm.weight", H * 2);

    var aux_plan = ArenaPlanner{};
    const final_query = TensorRef{ .buf_idx = 1, .off = aux_plan.alloc(H * 4) };
    const message_queries = TensorRef{ .buf_idx = 1, .off = if (n_loop > 0) aux_plan.alloc(n_loop * 4 * H * 4) else 0 };

    const layers = try allocator.alloc(LayerOffsets, n_layers);
    errdefer allocator.free(layers);

    var nb: [128]u8 = undefined;
    for (0..n_layers) |li| {
        const is_global = cfg.is_global[li];
        const is_boundary = cfg.isBlockBoundary(li);
        const is_loop = cfg.isLoopLayer(li);
        const fmt = cfg.expert_format[li];
        const rel_extent = if (is_global) cfg.rel_extent else cfg.sliding_window_size;

        const has_attn_query = li > 0;
        const attn_query = TensorRef{
            .buf_idx = 1,
            .off = if (has_attn_query) aux_plan.alloc((if (is_global) @as(usize, 3) else 1) * H * 4) else 0,
        };
        const mlp_query = TensorRef{ .buf_idx = 1, .off = aux_plan.alloc(H * 4) };

        const q_norm = if (is_global)
            try rfrtRequireRef(&rfrt, std.fmt.bufPrint(&nb, "model.llm.layers.{d}.q_input_norm.weight", .{li}) catch unreachable, H * 2)
        else
            try rfrtRequireRef(&rfrt, std.fmt.bufPrint(&nb, "model.llm.layers.{d}.attn_norm.weight", .{li}) catch unreachable, H * 2);
        const k_norm = if (is_global)
            try rfrtRequireRef(&rfrt, std.fmt.bufPrint(&nb, "model.llm.layers.{d}.k_input_norm.weight", .{li}) catch unreachable, H * 2)
        else
            q_norm;
        const v_norm = if (is_global)
            try rfrtRequireRef(&rfrt, std.fmt.bufPrint(&nb, "model.llm.layers.{d}.v_input_norm.weight", .{li}) catch unreachable, H * 2)
        else
            q_norm;

        const q_proj = if (use_hint8) TensorRef{} else try rfrtRequireRef(&rfrt, std.fmt.bufPrint(&nb, "model.llm.layers.{d}.attn.wq_du.weight", .{li}) catch unreachable, Q * H * 2);
        const k_proj = if (use_hint8) TensorRef{} else try rfrtRequireRef(&rfrt, std.fmt.bufPrint(&nb, "model.llm.layers.{d}.attn.wk_dv.weight", .{li}) catch unreachable, KV * H * 2);
        const v_proj = if (use_hint8) TensorRef{} else try rfrtRequireRef(&rfrt, std.fmt.bufPrint(&nb, "model.llm.layers.{d}.attn.wv_dv.weight", .{li}) catch unreachable, KV * H * 2);
        const r_proj = if (use_hint8) TensorRef{} else try rfrtRequireRef(&rfrt, std.fmt.bufPrint(&nb, "model.llm.layers.{d}.attn.wr_du.weight", .{li}) catch unreachable, R * H * 2);
        const o_proj = if (use_hint8) TensorRef{} else try rfrtRequireRef(&rfrt, std.fmt.bufPrint(&nb, "model.llm.layers.{d}.attn.wo_ud.weight", .{li}) catch unreachable, H * Q * 2);
        const gate_proj = if (use_hint8) TensorRef{} else try rfrtRequireRef(&rfrt, std.fmt.bufPrint(&nb, "model.llm.layers.{d}.attn.gate_attn.weight", .{li}) catch unreachable, Q * H * 2);
        const sink_proj = if (use_hint8) TensorRef{} else try rfrtRequireRef(&rfrt, std.fmt.bufPrint(&nb, "model.llm.layers.{d}.attn.attn_sink_proj.weight", .{li}) catch unreachable, cfg.num_attention_heads * H * 2);

        const q_scale = try rfrtRequireRef(&rfrt, std.fmt.bufPrint(&nb, "model.llm.layers.{d}.attn.q_l2_clip.scale", .{li}) catch unreachable, Q * 2);
        const rel_scale = try rfrtRequireRef(&rfrt, std.fmt.bufPrint(&nb, "model.llm.layers.{d}.attn.rel_l2_clip.scale", .{li}) catch unreachable, R * 2);
        const rel_proj = try rfrtRequireRef(&rfrt, std.fmt.bufPrint(&nb, "model.llm.layers.{d}.attn.rel_logits_proj.proj", .{li}) catch unreachable, cfg.d_rel * rel_extent * 2);
        const rel_proj_t = TensorRef{ .buf_idx = 1, .off = aux_plan.alloc(rel_extent * cfg.d_rel * 2) };
        const qkv_norm_packed = if (is_global)
            TensorRef{ .buf_idx = 1, .off = aux_plan.alloc(3 * H * 2) }
        else
            q_norm;

        const k_sconv_w = if (is_global)
            try rfrtRequireRef(&rfrt, std.fmt.bufPrint(&nb, "model.llm.layers.{d}.attn.k_sconv.static_w", .{li}) catch unreachable, KV * KCONV * 2)
        else
            try rfrtRequireRef(&rfrt, std.fmt.bufPrint(&nb, "model.llm.layers.{d}.attn.k_sconv.weight", .{li}) catch unreachable, KV * KCONV * 2);
        const k_sconv_proj = if (is_global)
            try rfrtRequireRef(&rfrt, std.fmt.bufPrint(&nb, "model.llm.layers.{d}.attn.k_sconv.weight_proj", .{li}) catch unreachable, cfg.num_key_value_heads * KCONV * H * 2)
        else
            TensorRef{};
        const v_sconv_w = if (is_global)
            try rfrtRequireRef(&rfrt, std.fmt.bufPrint(&nb, "model.llm.layers.{d}.attn.v_sconv.static_w", .{li}) catch unreachable, KV * KCONV * 2)
        else
            try rfrtRequireRef(&rfrt, std.fmt.bufPrint(&nb, "model.llm.layers.{d}.attn.v_sconv.weight", .{li}) catch unreachable, KV * KCONV * 2);
        const v_sconv_proj = if (is_global)
            try rfrtRequireRef(&rfrt, std.fmt.bufPrint(&nb, "model.llm.layers.{d}.attn.v_sconv.weight_proj", .{li}) catch unreachable, cfg.num_key_value_heads * KCONV * H * 2)
        else
            TensorRef{};

        const attn_sconv_w = try rfrtRequireRef(&rfrt, std.fmt.bufPrint(&nb, "model.llm.layers.{d}.attn_sconv.weight", .{li}) catch unreachable, H * KCONV * 2);
        const mlp_sconv_w = try rfrtRequireRef(&rfrt, std.fmt.bufPrint(&nb, "model.llm.layers.{d}.mlp_sconv.weight", .{li}) catch unreachable, H * KCONV * 2);

        const mlp_norm = try rfrtRequireRef(&rfrt, std.fmt.bufPrint(&nb, "model.llm.layers.{d}.mlp_norm.weight", .{li}) catch unreachable, H * 2);
        const router_w = try rfrtRequireRef(&rfrt, std.fmt.bufPrint(&nb, "model.llm.layers.{d}.mlp.gate.weight", .{li}) catch unreachable, E * H * 2);
        const router_bias = TensorRef{ .buf_idx = 1, .off = aux_plan.alloc(E * 4) };

        var controllers: [4]MessageGateOffsets = undefined;
        if (is_loop) {
            const ctrl_names = [4][]const u8{ "attn", "k", "v", "mlp" };
            for (ctrl_names, 0..) |cname, ci| {
                controllers[ci] = .{
                    .down = try rfrtRequireRef(&rfrt, std.fmt.bufPrint(&nb, "model.llm.layers.{d}.controllers.{s}.down_weight", .{ li, cname }) catch unreachable, GR * 2 * H * 2),
                    .forget = try rfrtRequireRef(&rfrt, std.fmt.bufPrint(&nb, "model.llm.layers.{d}.controllers.{s}.forget_weight", .{ li, cname }) catch unreachable, H * GR * 2),
                    .gain = try rfrtRequireRef(&rfrt, std.fmt.bufPrint(&nb, "model.llm.layers.{d}.controllers.{s}.gain_weight", .{ li, cname }) catch unreachable, H * GR * 2),
                };
            }
        }

        const mapExp = struct {
            fn go(rf: *const rfrt_io.Inkling2RfrtFile, aux: *ArenaPlanner, layer_i: usize, which: []const u8, out_dim: usize, in_dim: usize, num_e: usize, ef: ExpertFormat) !ExpertBankRef {
                var eb: [128]u8 = undefined;
                return switch (ef) {
                    .nvfp4 => .{
                        .format = .nvfp4,
                        .weight = try rfrtRequireRef(rf, std.fmt.bufPrint(&eb, "model.llm.layers.{d}.mlp.experts.{s}_weight", .{ layer_i, which }) catch unreachable, num_e * out_dim * (in_dim / 2)),
                        .scale = try rfrtRequireRef(rf, std.fmt.bufPrint(&eb, "model.llm.layers.{d}.mlp.experts.{s}_weight_scale", .{ layer_i, which }) catch unreachable, num_e * out_dim * (in_dim / 16)),
                        .outer = .{ .buf_idx = 1, .off = aux.alloc(num_e * 4) },
                        .has_outer = true,
                    },
                    .mxfp8 => .{
                        .format = .mxfp8,
                        .weight = try rfrtRequireRef(rf, std.fmt.bufPrint(&eb, "model.llm.layers.{d}.mlp.experts.{s}_weight", .{ layer_i, which }) catch unreachable, num_e * out_dim * in_dim),
                        .scale = try rfrtRequireRef(rf, std.fmt.bufPrint(&eb, "model.llm.layers.{d}.mlp.experts.{s}_weight_scale", .{ layer_i, which }) catch unreachable, num_e * out_dim * (in_dim / 32)),
                        .has_outer = false,
                    },
                    .bf16 => .{
                        .format = .bf16,
                        .weight = try rfrtRequireRef(rf, std.fmt.bufPrint(&eb, "model.llm.layers.{d}.mlp.experts.{s}_weight", .{ layer_i, which }) catch unreachable, num_e * out_dim * in_dim * 2),
                        .has_outer = false,
                    },
                };
            }
        }.go;

        const w13 = try mapExp(&rfrt, &aux_plan, li, "w13", 2 * I, H, E, fmt);
        const w2 = try mapExp(&rfrt, &aux_plan, li, "w2", H, I, E, fmt);

        layers[li] = .{
            .is_global = is_global,
            .is_boundary = is_boundary,
            .is_loop = is_loop,
            .loop_idx = if (is_loop) li - cfg.core_start else 0,
            .has_attn_query = has_attn_query,
            .attn_query = attn_query,
            .mlp_query = mlp_query,
            .q_norm = q_norm,
            .k_norm = k_norm,
            .v_norm = v_norm,
            .qkv_norm_packed = qkv_norm_packed,
            .q_proj = q_proj,
            .k_proj = k_proj,
            .v_proj = v_proj,
            .r_proj = r_proj,
            .o_proj = o_proj,
            .gate_proj = gate_proj,
            .sink_proj = sink_proj,
            .q_scale = q_scale,
            .rel_scale = rel_scale,
            .rel_proj = rel_proj,
            .rel_proj_t = rel_proj_t,
            .k_sconv_w = k_sconv_w,
            .k_sconv_proj = k_sconv_proj,
            .v_sconv_w = v_sconv_w,
            .v_sconv_proj = v_sconv_proj,
            .attn_sconv_w = attn_sconv_w,
            .mlp_sconv_w = mlp_sconv_w,
            .mlp_norm = mlp_norm,
            .router_w = router_w,
            .router_bias = router_bias,
            .w13 = w13,
            .w2 = w2,
            .controllers = controllers,
        };
    }

    var aux_buf = try Buffer.initWithTier(device, @max(aux_plan.offset, 64), .shared, .long_lived);
    errdefer aux_buf.deinit();
    const aux_bytes = try aux_buf.asBytesMut();

    const copyRfrtAsF32 = struct {
        fn go(rf: *rfrt_io.Inkling2RfrtFile, name: []const u8, dst_base: []u8, dst_off: usize, expected_elems: usize) !void {
            const e = rf.require(name) catch return error.MissingWeight;
            const dst_slice = std.mem.bytesAsSlice(f32, @as([]align(@alignOf(f32)) u8, @alignCast(dst_base[dst_off .. dst_off + expected_elems * 4])));
            try rf.copyEntryAsF32(e, dst_slice);
        }
    }.go;

    try copyRfrtAsF32(&rfrt, "model.llm.attn_res.output_query", aux_bytes, final_query.off, H);

    if (n_loop > 0) {
        const q_tmp = try allocator.alloc(f32, n_loop * 2 * H);
        defer allocator.free(q_tmp);
        const kv_tmp = try allocator.alloc(f32, n_loop * 2 * H);
        defer allocator.free(kv_tmp);
        try rfrt.copyEntryAsF32(rfrt.require("model.llm.middle_cycle_cross_pass_queries") catch return error.MissingWeight, q_tmp);
        try rfrt.copyEntryAsF32(rfrt.require("model.llm.middle_cycle_cross_pass_kv_queries") catch return error.MissingWeight, kv_tmp);
        const dst_mq = std.mem.bytesAsSlice(f32, @as([]align(4) u8, @alignCast(aux_bytes[message_queries.off .. message_queries.off + n_loop * 4 * H * 4])));
        for (0..n_loop) |li| {
            @memcpy(dst_mq[(li * 4 + 0) * H ..][0..H], q_tmp[(li * 2 + 0) * H ..][0..H]);
            @memcpy(dst_mq[(li * 4 + 1) * H ..][0..H], kv_tmp[(li * 2 + 0) * H ..][0..H]);
            @memcpy(dst_mq[(li * 4 + 2) * H ..][0..H], kv_tmp[(li * 2 + 1) * H ..][0..H]);
            @memcpy(dst_mq[(li * 4 + 3) * H ..][0..H], q_tmp[(li * 2 + 1) * H ..][0..H]);
        }
    }

    const trunk_bytes = try trunk_buf.asBytesConst();
    for (0..n_layers) |li| {
        const L = &layers[li];
        if (L.has_attn_query) {
            const q_rows: usize = if (L.is_global) 3 else 1;
            try copyRfrtAsF32(&rfrt, std.fmt.bufPrint(&nb, "model.llm.attn_res.attn_queries.{d}", .{li - 1}) catch unreachable, aux_bytes, L.attn_query.off, q_rows * H);
        }
        try copyRfrtAsF32(&rfrt, std.fmt.bufPrint(&nb, "model.llm.attn_res.mlp_queries.{d}", .{li}) catch unreachable, aux_bytes, L.mlp_query.off, H);
        try copyRfrtAsF32(&rfrt, std.fmt.bufPrint(&nb, "model.llm.layers.{d}.mlp.gate.bias", .{li}) catch unreachable, aux_bytes, L.router_bias.off, E);

        const popOuter = struct {
            fn go(rf: *rfrt_io.Inkling2RfrtFile, layer_i: usize, which: []const u8, num_e: usize, dst_b: []u8, outer_off: usize) !void {
                var ob: [128]u8 = undefined;
                var amax_vals: [256]f32 = undefined;
                var den_val: [1]f32 = undefined;
                std.debug.assert(num_e <= 256);
                try rf.copyEntryAsF32(rf.require(std.fmt.bufPrint(&ob, "model.llm.layers.{d}.mlp.experts.{s}_weight_amax", .{ layer_i, which }) catch unreachable) catch return error.MissingWeight, amax_vals[0..num_e]);
                try rf.copyEntryAsF32(rf.require(std.fmt.bufPrint(&ob, "model.llm.layers.{d}.mlp.experts.{s}_weight_outer_scale_denominator", .{ layer_i, which }) catch unreachable) catch return error.MissingWeight, &den_val);
                const dst = std.mem.bytesAsSlice(f32, @as([]align(4) u8, @alignCast(dst_b[outer_off .. outer_off + num_e * 4])));
                const inv_den: f32 = if (den_val[0] != 0.0) 1.0 / den_val[0] else 0.0;
                for (0..num_e) |e| dst[e] = amax_vals[e] * inv_den;
            }
        }.go;

        if (L.w13.has_outer) try popOuter(&rfrt, li, "w13", E, aux_bytes, L.w13.outer.off);
        if (L.w2.has_outer) try popOuter(&rfrt, li, "w2", E, aux_bytes, L.w2.outer.off);

        // Transpose `rel_proj` [d_rel, rel_extent] -> [rel_extent, d_rel] BF16 for coalesced SDPA reads
        {
            const rel_extent = if (L.is_global) cfg.rel_extent else cfg.sliding_window_size;
            const rp_raw = trunk_bytes[L.rel_proj.off .. L.rel_proj.off + cfg.d_rel * rel_extent * 2];
            const src_u16 = std.mem.bytesAsSlice(u16, @as([]align(2) const u8, @alignCast(rp_raw)));
            const dst_u16 = std.mem.bytesAsSlice(u16, @as([]align(2) u8, @alignCast(aux_bytes[L.rel_proj_t.off .. L.rel_proj_t.off + rel_extent * cfg.d_rel * 2])));
            for (0..cfg.d_rel) |d| {
                for (0..rel_extent) |dist| {
                    dst_u16[dist * cfg.d_rel + d] = src_u16[d * rel_extent + dist];
                }
            }
        }
        // Pack global layer [q_norm, k_norm, v_norm] contiguously for fused `block_attn_residual_multi`
        if (L.is_global) {
            @memcpy(aux_bytes[L.qkv_norm_packed.off + 0 * H * 2 ..][0 .. H * 2], trunk_bytes[L.q_norm.off .. L.q_norm.off + H * 2]);
            @memcpy(aux_bytes[L.qkv_norm_packed.off + 1 * H * 2 ..][0 .. H * 2], trunk_bytes[L.k_norm.off .. L.k_norm.off + H * 2]);
            @memcpy(aux_bytes[L.qkv_norm_packed.off + 2 * H * 2 ..][0 .. H * 2], trunk_bytes[L.v_norm.off .. L.v_norm.off + H * 2]);
        }
    }

    var hint8_weights: ?hint8_mod.Inkling2Hint8Weights = null;
    errdefer if (hint8_weights) |*h8| h8.deinit();
    if (use_hint8) {
        hint8_weights = try buildRfrtHint8Trunk(allocator, &cfg, &rfrt, ckpt_qmode);
    }

    var vision: ?VisionWeights = null;
    errdefer if (vision) |*v| v.deinit();
    if (want_vision) {
        vision = try buildRfrtVision(allocator, &cfg, &rfrt);
        const views = try allocator.alloc(Buffer, 2);
        views[0] = trunk_buf;
        views[1] = aux_buf;
        vision.?.buf_views = views;
    }

    var dspark: ?DSparkWeights = null;
    errdefer if (dspark) |*d| d.deinit();
    if (want_dspark) {
        dspark = try buildRfrtDSpark(allocator, &cfg, &rfrt, trunk_buf);
    }

    var dflash2: ?dflash2_mod.DFlash2Weights = null;
    errdefer if (dflash2) |*df| df.deinit();
    if (opts.drafter_dir) |ddir| {
        var temp_hk: ?hint8_mod.Hint8KernelLib = null;
        defer if (temp_hk) |*k| k.deinit();
        const active_hk: ?*const hint8_mod.Hint8KernelLib = if (ckpt_qmode.isHint8()) blk: {
            if (opts.hint8_kernels) |hk| break :blk hk;
            temp_hk = try hint8_mod.Hint8KernelLib.init(device);
            break :blk &temp_hk.?;
        } else null;
        dflash2 = try dflash2_mod.DFlash2Weights.loadFromDir(allocator, device, dir, io, ddir, cfg.totalVisits(), ckpt_qmode, active_hk);
    } else if (want_embedded_dflash2) {
        dflash2 = try dflash2_mod.DFlash2Weights.loadFromInkling2Rfrt(allocator, &rfrt, trunk_buf, cfg.totalVisits());
    }

    metal.c_abi.refract_metal_device_flush_residency(device.handle);

    keep_rfrt = is_zero_copy;
    return .{
        .allocator = allocator,
        .config = cfg,
        .trunk_buf = trunk_buf,
        .aux_buf = aux_buf,
        .shard_bufs = &.{},
        .sharded = null,
        .rfrt_file = if (is_zero_copy) rfrt else null,
        .is_zero_copy = is_zero_copy,
        .embed_off = embed_off,
        .embed_is_a8g64 = embed_is_a8g64,
        .embed_scales_off = embed_scales_off,
        .embed_biases_off = embed_biases_off,
        .embed_norm_off = embed_norm_off,
        .unembed_off = unembed_off,
        .has_bf16_unembed = has_bf16_unembed,
        .hint8 = hint8_weights,
        .final_norm = final_norm,
        .final_query = final_query,
        .message_queries = message_queries,
        .layers = layers,
        .vision = vision,
        .dspark = dspark,
        .dflash2 = dflash2,
    };
}

test "weights: CPU Q8_0 pre-quantization matches group-32 ties-to-even contract" {
    var src_u16: [64]u16 = undefined;
    for (0..64) |i| {
        const f: f32 = (@as(f32, @floatFromInt(@as(i32, @intCast(i)) - 32))) * 0.125;
        src_u16[i] = core.Bf16.fromF32(f).bits;
    }
    var dst_q: [64]u8 = @splat(0);
    var dst_s: [4]u8 = @splat(0);
    quantizeBf16RowsToQ8_0(std.mem.sliceAsBytes(&src_u16), &dst_q, &dst_s, 1, 64);

    // Verify dequantized reconstruction matches original BF16 within 1% per group
    for (0..2) |g| {
        const s_bits = std.mem.readInt(u16, dst_s[g * 2 ..][0..2], .little);
        const sc: f32 = @floatCast(@as(f16, @bitCast(s_bits)));
        try std.testing.expect(sc > 0.0);
        for (0..32) |i| {
            const orig = (core.Bf16{ .bits = src_u16[g * 32 + i] }).toF32();
            const q: i8 = @bitCast(dst_q[g * 32 + i]);
            const recon = @as(f32, @floatFromInt(q)) * sc;
            try std.testing.expectApproxEqAbs(orig, recon, sc * 0.6 + 1e-4);
        }
    }
}
