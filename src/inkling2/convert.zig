const std = @import("std");
const Io = std.Io;
const core = @import("../core/mod.zig");
const metal = @import("../metal/mod.zig");
const model = @import("../model/mod.zig");
const config_mod = @import("config.zig");
const hint8_mod = @import("hint8.zig");
const dflash2_mod = @import("dflash2.zig");
const rfrt_io = @import("rfrt_io.zig");

const Sha256 = std.crypto.hash.sha2.Sha256;
const Device = metal.Device;
const Buffer = metal.Buffer;
const Pipeline = metal.Pipeline;
const BytesBinding = metal.BytesBinding;
const Inkling2Config = config_mod.Inkling2Config;
const DFlash2Config = dflash2_mod.DFlash2Config;
const DenseQuantMode = hint8_mod.DenseQuantMode;
const Hint8KernelLib = hint8_mod.Hint8KernelLib;
const Hint8Bank = hint8_mod.Hint8Bank;
const Hint8BankOffsets = hint8_mod.Hint8BankOffsets;
const Hint8MatrixOffsets = hint8_mod.Hint8MatrixOffsets;
const Inkling2TensorEntry = rfrt_io.Inkling2TensorEntry;
const Inkling2Residency = rfrt_io.Inkling2Residency;

pub const ConvertOptions = struct {
    quant_mode: DenseQuantMode = .hint8_pc,
    include_vision: bool = true,
    include_dspark: bool = true,
    dflash2_dir: ?[]const u8 = null,
    log_progress: bool = true,
};

pub const ConvertReport = struct {
    total_tensors: usize,
    file_size: u64,
    quant_mode: DenseQuantMode,
    embed_a8g64: bool = false,
    has_vision: bool,
    vision_hint8: bool,
    has_dspark: bool,
    dspark_hint8: bool,
    has_dflash2: bool,
    dflash2_hint8: bool,
    sha256: [32]u8,
    elapsed_ms: f64,
};

pub const EMBED_A8G64_GROUP_SIZE: usize = 64;

const EmbedA8G64Result = struct {
    w_u8: []u8,
    scales_bf16: []u16,
    biases_bf16: []u16,
    allocator: std.mem.Allocator,

    fn deinit(self: *EmbedA8G64Result) void {
        self.allocator.free(self.biases_bf16);
        self.allocator.free(self.scales_bf16);
        self.allocator.free(self.w_u8);
    }
};

pub fn quantizeBf16RowsRangeToA8G64(
    src_bf16: []const u16,
    row_start: usize,
    row_end: usize,
    cols: usize,
    dst_w: []u8,
    dst_s: []u16,
    dst_b: []u16,
) void {
    const G = EMBED_A8G64_GROUP_SIZE;
    const groups = cols / G;
    for (row_start..row_end) |r| {
        const src_row = src_bf16[r * cols ..][0..cols];
        const w_row = dst_w[r * cols ..][0..cols];
        const s_row = dst_s[r * groups ..][0..groups];
        const b_row = dst_b[r * groups ..][0..groups];
        for (0..groups) |g| {
            const base = g * G;
            var vals: [G]f32 = undefined;
            var min_v: f32 = (core.Bf16{ .bits = src_row[base] }).toF32();
            var max_v: f32 = min_v;
            vals[0] = min_v;
            for (1..G) |j| {
                const v = (core.Bf16{ .bits = src_row[base + j] }).toF32();
                vals[j] = v;
                if (v < min_v) min_v = v;
                if (v > max_v) max_v = v;
            }
            const span = max_v - min_v;
            const scale_raw: f32 = if (span > 0.0) span / 255.0 else 0.0;
            const s_bf16 = core.Bf16.fromF32(scale_raw).bits;
            const b_bf16 = core.Bf16.fromF32(min_v).bits;
            s_row[g] = s_bf16;
            b_row[g] = b_bf16;
            const s_f32 = (core.Bf16{ .bits = s_bf16 }).toF32();
            const b_f32 = (core.Bf16{ .bits = b_bf16 }).toF32();
            if (s_f32 > 0.0) {
                const inv_s: f32 = 1.0 / s_f32;
                for (0..G) |j| {
                    const qf = @round((vals[j] - b_f32) * inv_s);
                    w_row[base + j] = @intFromFloat(std.math.clamp(qf, 0.0, 255.0));
                }
            } else {
                @memset(w_row[base .. base + G], 0);
            }
        }
    }
}

fn quantizeEmbedBf16ToA8G64(
    allocator: std.mem.Allocator,
    src_bytes: []const u8,
    rows: usize,
    cols: usize,
) !EmbedA8G64Result {
    if (cols == 0 or (cols % EMBED_A8G64_GROUP_SIZE) != 0) return error.InvalidConfig;
    if (src_bytes.len != rows * cols * 2) return error.TensorShapeMismatch;

    const groups = cols / EMBED_A8G64_GROUP_SIZE;
    const w_u8 = try allocator.alloc(u8, rows * cols);
    errdefer allocator.free(w_u8);
    const scales_bf16 = try allocator.alloc(u16, rows * groups);
    errdefer allocator.free(scales_bf16);
    const biases_bf16 = try allocator.alloc(u16, rows * groups);
    errdefer allocator.free(biases_bf16);

    // Handle potentially unaligned safetensors slice cleanly by copying only if misaligned.
    var aligned_copy: ?[]u16 = null;
    defer if (aligned_copy) |c| allocator.free(c);
    const src_u16: []const u16 = if ((@intFromPtr(src_bytes.ptr) & 1) == 0)
        std.mem.bytesAsSlice(u16, @as([]align(2) const u8, @alignCast(src_bytes)))
    else blk: {
        const tmp = try allocator.alloc(u16, rows * cols);
        @memcpy(std.mem.sliceAsBytes(tmp), src_bytes);
        aligned_copy = tmp;
        break :blk tmp;
    };

    const WorkerCtx = struct {
        src_u16: []const u16,
        dst_w: []u8,
        dst_s: []u16,
        dst_b: []u16,
        cols: usize,
        rows: usize,
        next_row: std.atomic.Value(usize),

        fn run(ctx: *@This()) void {
            const chunk: usize = 2048;
            while (true) {
                const r0 = ctx.next_row.fetchAdd(chunk, .monotonic);
                if (r0 >= ctx.rows) break;
                const r1 = @min(ctx.rows, r0 + chunk);
                quantizeBf16RowsRangeToA8G64(ctx.src_u16, r0, r1, ctx.cols, ctx.dst_w, ctx.dst_s, ctx.dst_b);
            }
        }
    };

    var ctx = WorkerCtx{
        .src_u16 = src_u16,
        .dst_w = w_u8,
        .dst_s = scales_bf16,
        .dst_b = biases_bf16,
        .cols = cols,
        .rows = rows,
        .next_row = .init(0),
    };
    const n_workers: usize = if (rows >= 8192) 4 else 1;
    var helpers: [3]?std.Thread = @splat(null);
    for (1..n_workers) |wi| {
        helpers[wi - 1] = std.Thread.spawn(.{}, WorkerCtx.run, .{&ctx}) catch null;
    }
    ctx.run();
    for (helpers) |maybe_t| {
        if (maybe_t) |t| t.join();
    }

    return .{
        .w_u8 = w_u8,
        .scales_bf16 = scales_bf16,
        .biases_bf16 = biases_bf16,
        .allocator = allocator,
    };
}

fn monotonicNs() u64 {
    var ts: std.c.timespec = undefined;
    if (std.c.clock_gettime(.UPTIME_RAW, &ts) != 0) return 0;
    const sec: u64 = if (ts.sec > 0) @intCast(ts.sec) else 0;
    const nsec: u64 = if (ts.nsec > 0) @intCast(ts.nsec) else 0;
    return sec * 1_000_000_000 + nsec;
}

fn alignUp(v: usize, a: usize) usize {
    return (v + a - 1) & ~(a - 1);
}

fn extractLayerIdx(name: []const u8) ?usize {
    const marker = "layers.";
    const pos = std.mem.indexOf(u8, name, marker) orelse return null;
    const after = name[pos + marker.len ..];
    const dot = std.mem.indexOfScalar(u8, after, '.') orelse return null;
    return std.fmt.parseInt(usize, after[0..dot], 10) catch null;
}

/// Maps an Inkling-2-Mini safetensors tensor to its first-class RFRT v1 `TensorDtype`,
/// tagging NVFP4 packed E2M1 weights (`fp4_e2m1_packed`), NVFP4 scales / MXFP8 weights
/// (`fp8_e4m3`), and MXFP8 scales (`fp8_ue8m0`) explicitly.
fn resolveRfrtDTypeForMainTensor(
    cfg: *const Inkling2Config,
    name: []const u8,
    sf_dtype: model.SafetensorsDType,
) !model.TensorDtype {
    if (std.mem.indexOf(u8, name, ".mlp.experts.") != null) {
        if (extractLayerIdx(name)) |li| {
            if (li < cfg.num_hidden_layers) {
                const fmt = cfg.expert_format[li];
                if (std.mem.endsWith(u8, name, "_weight")) {
                    return switch (fmt) {
                        .nvfp4 => .fp4_e2m1_packed,
                        .mxfp8 => .fp8_e4m3,
                        .bf16 => .bf16,
                    };
                }
                if (std.mem.endsWith(u8, name, "_weight_scale")) {
                    return switch (fmt) {
                        .nvfp4 => .fp8_e4m3,
                        .mxfp8 => .fp8_ue8m0,
                        .bf16 => .bf16,
                    };
                }
            }
        }
    }
    return switch (sf_dtype) {
        .f32 => .f32,
        .f16 => .f16,
        .bf16 => .bf16,
        .f8_e4m3 => .fp8_e4m3,
        .u8 => .u8,
        .i8 => .i8,
        .u32 => .u32,
        .i32 => .i32,
        else => error.UnsupportedDType,
    };
}

const PayloadSrc = union(enum) {
    inline_bytes: []const u8,
    main_shard_verbatim: []const u8, // tensor name inside `sharded`
    mtp_verbatim: []const u8, // tensor name inside `mtp_sf`
    dflash2_verbatim: []const u8, // tensor name inside `df_sf`
    buf_slice: struct { buf: []const u8, off: usize, len: usize },
};

const PlanEntry = struct {
    entry: Inkling2TensorEntry,
    src: PayloadSrc,
};

fn addPlanEntry(
    allocator: std.mem.Allocator,
    plan: *std.ArrayList(PlanEntry),
    name: []const u8,
    dtype: model.TensorDtype,
    residency: Inkling2Residency,
    dims: []const usize,
    byte_len: usize,
    src: PayloadSrc,
) !void {
    const e = try Inkling2TensorEntry.init(name, dtype, residency, dims, 0, byte_len);
    try plan.append(allocator, .{ .entry = e, .src = src });
}

const DSparkQuantResult = struct {
    w_host: Buffer,
    s_host: Buffer,
    layers: []DSparkQuantLayer,
    allocator: std.mem.Allocator,

    fn deinit(self: *DSparkQuantResult) void {
        self.s_host.deinit();
        self.w_host.deinit();
        self.allocator.free(self.layers);
    }
};

const DSparkQuantLayer = struct {
    qkv_bank: Hint8BankOffsets,
    qkv_w_len: usize,
    qkv_s_len: usize,
    kv_ctx_bank: Hint8BankOffsets,
    kvc_w_len: usize,
    kvc_s_len: usize,
    o_proj: Hint8MatrixOffsets,
    gate_up_bank: Hint8BankOffsets,
    gu_w_len: usize,
    gu_s_len: usize,
    down_proj: Hint8MatrixOffsets,
};

fn quantizeDSparkToHostHint8(
    allocator: std.mem.Allocator,
    device: *Device,
    hk: *const Hint8KernelLib,
    cfg: *const Inkling2Config,
    sf: *const model.SafetensorsFile,
) !DSparkQuantResult {
    const dc = cfg.dspark;
    const H = dc.hidden_size;
    const Q = dc.qDim();
    const KV = dc.kvDim();
    const I = dc.intermediate_size;
    const NL = dc.num_hidden_layers;
    const h8_align = hint8_mod.HINT8_SLICE_ALIGN;

    const layers = try allocator.alloc(DSparkQuantLayer, NL);
    errdefer allocator.free(layers);

    const qkv_rows = [_]usize{ Q, KV, KV };
    const qkv_plan = Hint8Bank.planBankOffsets(H, &qkv_rows, true);
    const kvc_rows = [_]usize{ KV, KV };
    const kvc_plan = Hint8Bank.planBankOffsets(H, &kvc_rows, true);
    const gu_rows = [_]usize{ I, I };
    const gu_plan = Hint8Bank.planBankOffsets(H, &gu_rows, true);

    var w_off: usize = 0;
    var s_off: usize = 0;
    for (0..NL) |li| {
        w_off = alignUp(w_off, h8_align);
        s_off = alignUp(s_off, h8_align);
        const qkv_bo = Hint8BankOffsets{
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
        const kvc_bo = Hint8BankOffsets{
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
        const o_mo = Hint8MatrixOffsets{ .w_off = @intCast(w_off), .s_off = @intCast(s_off), .rows = H, .cols = Q };
        w_off += H * Q;
        s_off += H * 4;

        w_off = alignUp(w_off, h8_align);
        s_off = alignUp(s_off, h8_align);
        const gu_bo = Hint8BankOffsets{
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
        const d_mo = Hint8MatrixOffsets{ .w_off = @intCast(w_off), .s_off = @intCast(s_off), .rows = H, .cols = I };
        w_off += H * I;
        s_off += H * 4;

        layers[li] = .{
            .qkv_bank = qkv_bo,
            .qkv_w_len = qkv_plan.weight_bytes,
            .qkv_s_len = qkv_plan.scale_bytes,
            .kv_ctx_bank = kvc_bo,
            .kvc_w_len = kvc_plan.weight_bytes,
            .kvc_s_len = kvc_plan.scale_bytes,
            .o_proj = o_mo,
            .gate_up_bank = gu_bo,
            .gu_w_len = gu_plan.weight_bytes,
            .gu_s_len = gu_plan.scale_bytes,
            .down_proj = d_mo,
        };
    }

    var w_buf = try Buffer.initWithTier(device, @max(alignUp(w_off, h8_align), h8_align), .shared, .transient);
    errdefer w_buf.deinit();
    var s_buf = try Buffer.initWithTier(device, @max(alignUp(s_off, h8_align), h8_align), .shared, .transient);
    errdefer s_buf.deinit();
    @memset(try s_buf.asBytesMut(), 0);

    const stage_bytes: usize = 64 * 1024 * 1024;
    var stage = try Buffer.initWithTier(device, stage_bytes, .shared, .transient);
    defer stage.deinit();
    const stage_slice = try stage.asBytesMut();

    const Job = struct { stage_off: u64, w_off: u64, s_off: u64, rows: u32, cols: u32 };
    var pending: std.ArrayList(Job) = .empty;
    defer pending.deinit(allocator);
    var stage_used: usize = 0;

    const flush = struct {
        fn run(dev: *Device, hk_lib: *const Hint8KernelLib, st: *const Buffer, dw: *const Buffer, ds: *const Buffer, jlist: *std.ArrayList(Job), used: *usize) !void {
            if (jlist.items.len == 0) return;
            var cmd = try dev.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoderConcurrent();
            for (jlist.items) |j| {
                hk_lib.encodeConvertBf16ToHint8(&enc, st, j.stage_off, dw, j.w_off, ds, j.s_off, j.rows, j.cols, true, hint8_mod.HINT8_SEED);
            }
            enc.end();
            _ = try cmd.commitAndWait(null, "convert_dspark_hint8");
            jlist.clearRetainingCapacity();
            used.* = 0;
        }
    }.run;

    const enqueue = struct {
        fn add(
            alloc: std.mem.Allocator,
            dev: *Device,
            hk_lib: *const Hint8KernelLib,
            f: *const model.SafetensorsFile,
            st: *const Buffer,
            st_bytes: []u8,
            dw: *const Buffer,
            ds: *const Buffer,
            jlist: *std.ArrayList(Job),
            used: *usize,
            name: []const u8,
            dw_off: u64,
            ds_off: u64,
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
                    try flush(dev, hk_lib, st, dw, ds, jlist, used);
                    continue;
                }
                const chunk_rows = @min(rows - r0, avail / row_bytes);
                const s_cur = alignUp(used.*, 256);
                const chunk_bytes = chunk_rows * row_bytes;
                @memcpy(st_bytes[s_cur .. s_cur + chunk_bytes], raw[r0 * row_bytes .. r0 * row_bytes + chunk_bytes]);
                try jlist.append(alloc, .{
                    .stage_off = @intCast(s_cur),
                    .w_off = dw_off + @as(u64, r0 * cols),
                    .s_off = ds_off + @as(u64, r0 * 4),
                    .rows = @intCast(chunk_rows),
                    .cols = @intCast(cols),
                });
                used.* = s_cur + chunk_bytes;
                r0 += chunk_rows;
            }
        }
    }.add;

    var nb: [160]u8 = undefined;
    for (0..NL) |li| {
        const L = layers[li];
        try enqueue(allocator, device, hk, sf, &stage, stage_slice, &w_buf, &s_buf, &pending, &stage_used, std.fmt.bufPrint(&nb, "layers.{d}.self_attn.q_proj.weight", .{li}) catch unreachable, L.qkv_bank.w_off + L.qkv_bank.weight_offsets[0], L.qkv_bank.s_off + L.qkv_bank.scale_offsets[0], Q, H);
        try enqueue(allocator, device, hk, sf, &stage, stage_slice, &w_buf, &s_buf, &pending, &stage_used, std.fmt.bufPrint(&nb, "layers.{d}.self_attn.k_proj.weight", .{li}) catch unreachable, L.qkv_bank.w_off + L.qkv_bank.weight_offsets[1], L.qkv_bank.s_off + L.qkv_bank.scale_offsets[1], KV, H);
        try enqueue(allocator, device, hk, sf, &stage, stage_slice, &w_buf, &s_buf, &pending, &stage_used, std.fmt.bufPrint(&nb, "layers.{d}.self_attn.v_proj.weight", .{li}) catch unreachable, L.qkv_bank.w_off + L.qkv_bank.weight_offsets[2], L.qkv_bank.s_off + L.qkv_bank.scale_offsets[2], KV, H);
        try enqueue(allocator, device, hk, sf, &stage, stage_slice, &w_buf, &s_buf, &pending, &stage_used, std.fmt.bufPrint(&nb, "layers.{d}.self_attn.k_proj_ctx.weight", .{li}) catch unreachable, L.kv_ctx_bank.w_off + L.kv_ctx_bank.weight_offsets[0], L.kv_ctx_bank.s_off + L.kv_ctx_bank.scale_offsets[0], KV, H);
        try enqueue(allocator, device, hk, sf, &stage, stage_slice, &w_buf, &s_buf, &pending, &stage_used, std.fmt.bufPrint(&nb, "layers.{d}.self_attn.v_proj_ctx.weight", .{li}) catch unreachable, L.kv_ctx_bank.w_off + L.kv_ctx_bank.weight_offsets[1], L.kv_ctx_bank.s_off + L.kv_ctx_bank.scale_offsets[1], KV, H);
        try enqueue(allocator, device, hk, sf, &stage, stage_slice, &w_buf, &s_buf, &pending, &stage_used, std.fmt.bufPrint(&nb, "layers.{d}.self_attn.o_proj.weight", .{li}) catch unreachable, L.o_proj.w_off, L.o_proj.s_off, H, Q);
        try enqueue(allocator, device, hk, sf, &stage, stage_slice, &w_buf, &s_buf, &pending, &stage_used, std.fmt.bufPrint(&nb, "layers.{d}.mlp.gate_proj.weight", .{li}) catch unreachable, L.gate_up_bank.w_off + L.gate_up_bank.weight_offsets[0], L.gate_up_bank.s_off + L.gate_up_bank.scale_offsets[0], I, H);
        try enqueue(allocator, device, hk, sf, &stage, stage_slice, &w_buf, &s_buf, &pending, &stage_used, std.fmt.bufPrint(&nb, "layers.{d}.mlp.up_proj.weight", .{li}) catch unreachable, L.gate_up_bank.w_off + L.gate_up_bank.weight_offsets[1], L.gate_up_bank.s_off + L.gate_up_bank.scale_offsets[1], I, H);
        try enqueue(allocator, device, hk, sf, &stage, stage_slice, &w_buf, &s_buf, &pending, &stage_used, std.fmt.bufPrint(&nb, "layers.{d}.mlp.down_proj.weight", .{li}) catch unreachable, L.down_proj.w_off, L.down_proj.s_off, H, I);
    }
    try flush(device, hk, &stage, &w_buf, &s_buf, &pending, &stage_used);

    return .{ .w_host = w_buf, .s_host = s_buf, .layers = layers, .allocator = allocator };
}

const DFlash2QuantLayer = struct {
    qkv_bank: Hint8BankOffsets,
    qkv_w_len: usize,
    qkv_s_len: usize,
    o_proj: Hint8MatrixOffsets,
    gate_up_bank: Hint8BankOffsets,
    gu_w_len: usize,
    gu_s_len: usize,
    down_proj: Hint8MatrixOffsets,
};

const DFlash2QuantResult = struct {
    w_host: Buffer,
    s_host: Buffer,
    pred_i8: Buffer,
    pred_s: Buffer,
    succ_i8: Buffer,
    succ_s: Buffer,
    fc: Hint8MatrixOffsets,
    layers: []DFlash2QuantLayer,
    allocator: std.mem.Allocator,

    fn deinit(self: *DFlash2QuantResult) void {
        self.succ_s.deinit();
        self.succ_i8.deinit();
        self.pred_s.deinit();
        self.pred_i8.deinit();
        self.s_host.deinit();
        self.w_host.deinit();
        self.allocator.free(self.layers);
    }
};

fn quantizeDFlash2ToHostHint8(
    allocator: std.mem.Allocator,
    device: *Device,
    hk: *const Hint8KernelLib,
    df_cfg: DFlash2Config,
    sf: *const model.SafetensorsFile,
) !DFlash2QuantResult {
    const H = df_cfg.hidden_size;
    const Q = df_cfg.qDim();
    const KV = df_cfg.kvDim();
    const I = df_cfg.intermediate_size;
    const R = df_cfg.selector_rank;
    const V = df_cfg.vocab_size;
    const NL = df_cfg.num_hidden_layers;
    const T = df_cfg.tap_count;
    const h8_align = hint8_mod.HINT8_SLICE_ALIGN;

    const layers = try allocator.alloc(DFlash2QuantLayer, NL);
    errdefer allocator.free(layers);

    var w_off: usize = 0;
    var s_off: usize = 0;

    w_off = alignUp(w_off, h8_align);
    s_off = alignUp(s_off, h8_align);
    const fc_mo = Hint8MatrixOffsets{ .w_off = @intCast(w_off), .s_off = @intCast(s_off), .rows = H, .cols = T * H };
    w_off += H * (T * H);
    s_off += H * 4;

    const qkv_rows = [_]usize{ Q, KV, KV };
    const qkv_plan = Hint8Bank.planBankOffsets(H, &qkv_rows, true);
    const gu_rows = [_]usize{ I, I };
    const gu_plan = Hint8Bank.planBankOffsets(H, &gu_rows, true);

    for (0..NL) |li| {
        w_off = alignUp(w_off, h8_align);
        s_off = alignUp(s_off, h8_align);
        const qkv_bo = Hint8BankOffsets{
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
        const o_mo = Hint8MatrixOffsets{ .w_off = @intCast(w_off), .s_off = @intCast(s_off), .rows = H, .cols = Q };
        w_off += H * Q;
        s_off += H * 4;

        w_off = alignUp(w_off, h8_align);
        s_off = alignUp(s_off, h8_align);
        const gu_bo = Hint8BankOffsets{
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
        const d_mo = Hint8MatrixOffsets{ .w_off = @intCast(w_off), .s_off = @intCast(s_off), .rows = H, .cols = I };
        w_off += H * I;
        s_off += H * 4;

        layers[li] = .{
            .qkv_bank = qkv_bo,
            .qkv_w_len = qkv_plan.weight_bytes,
            .qkv_s_len = qkv_plan.scale_bytes,
            .o_proj = o_mo,
            .gate_up_bank = gu_bo,
            .gu_w_len = gu_plan.weight_bytes,
            .gu_s_len = gu_plan.scale_bytes,
            .down_proj = d_mo,
        };
    }

    var w_buf = try Buffer.initWithTier(device, @max(alignUp(w_off, h8_align), h8_align), .shared, .transient);
    errdefer w_buf.deinit();
    var s_buf = try Buffer.initWithTier(device, @max(alignUp(s_off, h8_align), h8_align), .shared, .transient);
    errdefer s_buf.deinit();
    @memset(try s_buf.asBytesMut(), 0);

    var pred_i8 = try Buffer.initWithTier(device, V * R, .shared, .transient);
    errdefer pred_i8.deinit();
    var pred_s = try Buffer.initWithTier(device, V * 4, .shared, .transient);
    errdefer pred_s.deinit();
    var succ_i8 = try Buffer.initWithTier(device, V * R, .shared, .transient);
    errdefer succ_i8.deinit();
    var succ_s = try Buffer.initWithTier(device, V * 4, .shared, .transient);
    errdefer succ_s.deinit();

    var quant_lib = try device.loadLibraryFromData(dflash2_mod.INKLING2_DFLASH2_METALLIB_BYTES);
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

    const Job = struct { stage_off: u64, w_off: u64, s_off: u64, rows: u32, cols: u32 };
    var pending: std.ArrayList(Job) = .empty;
    defer pending.deinit(allocator);
    var stage_used: usize = 0;

    const flush = struct {
        fn run(dev: *Device, hk_lib: *const Hint8KernelLib, st: *const Buffer, dw: *const Buffer, ds: *const Buffer, jlist: *std.ArrayList(Job), used: *usize) !void {
            if (jlist.items.len == 0) return;
            var cmd = try dev.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoderConcurrent();
            for (jlist.items) |j| {
                hk_lib.encodeConvertBf16ToHint8(&enc, st, j.stage_off, dw, j.w_off, ds, j.s_off, j.rows, j.cols, true, hint8_mod.HINT8_SEED);
            }
            enc.end();
            _ = try cmd.commitAndWait(null, "convert_dflash2_hint8");
            jlist.clearRetainingCapacity();
            used.* = 0;
        }
    }.run;

    const enqueue = struct {
        fn add(
            alloc: std.mem.Allocator,
            dev: *Device,
            hk_lib: *const Hint8KernelLib,
            f: *const model.SafetensorsFile,
            st: *const Buffer,
            st_bytes: []u8,
            dw: *const Buffer,
            ds: *const Buffer,
            jlist: *std.ArrayList(Job),
            used: *usize,
            name: []const u8,
            dw_off: u64,
            ds_off: u64,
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
                    try flush(dev, hk_lib, st, dw, ds, jlist, used);
                    continue;
                }
                const chunk_rows = @min(rows - r0, avail / row_bytes);
                const s_cur = alignUp(used.*, 256);
                const chunk_bytes = chunk_rows * row_bytes;
                @memcpy(st_bytes[s_cur .. s_cur + chunk_bytes], raw[r0 * row_bytes .. r0 * row_bytes + chunk_bytes]);
                try jlist.append(alloc, .{
                    .stage_off = @intCast(s_cur),
                    .w_off = dw_off + @as(u64, r0 * cols),
                    .s_off = ds_off + @as(u64, r0 * 4),
                    .rows = @intCast(chunk_rows),
                    .cols = @intCast(cols),
                });
                used.* = s_cur + chunk_bytes;
                r0 += chunk_rows;
            }
        }
    }.add;

    try enqueue(allocator, device, hk, sf, &stage, stage_slice, &w_buf, &s_buf, &pending, &stage_used, "fc.weight", fc_mo.w_off, fc_mo.s_off, H, T * H);
    var nb: [160]u8 = undefined;
    for (0..NL) |li| {
        const L = layers[li];
        try enqueue(allocator, device, hk, sf, &stage, stage_slice, &w_buf, &s_buf, &pending, &stage_used, std.fmt.bufPrint(&nb, "layers.{d}.self_attn.q_proj.weight", .{li}) catch unreachable, L.qkv_bank.w_off + L.qkv_bank.weight_offsets[0], L.qkv_bank.s_off + L.qkv_bank.scale_offsets[0], Q, H);
        try enqueue(allocator, device, hk, sf, &stage, stage_slice, &w_buf, &s_buf, &pending, &stage_used, std.fmt.bufPrint(&nb, "layers.{d}.self_attn.k_proj.weight", .{li}) catch unreachable, L.qkv_bank.w_off + L.qkv_bank.weight_offsets[1], L.qkv_bank.s_off + L.qkv_bank.scale_offsets[1], KV, H);
        try enqueue(allocator, device, hk, sf, &stage, stage_slice, &w_buf, &s_buf, &pending, &stage_used, std.fmt.bufPrint(&nb, "layers.{d}.self_attn.v_proj.weight", .{li}) catch unreachable, L.qkv_bank.w_off + L.qkv_bank.weight_offsets[2], L.qkv_bank.s_off + L.qkv_bank.scale_offsets[2], KV, H);
        try enqueue(allocator, device, hk, sf, &stage, stage_slice, &w_buf, &s_buf, &pending, &stage_used, std.fmt.bufPrint(&nb, "layers.{d}.self_attn.o_proj.weight", .{li}) catch unreachable, L.o_proj.w_off, L.o_proj.s_off, H, Q);
        try enqueue(allocator, device, hk, sf, &stage, stage_slice, &w_buf, &s_buf, &pending, &stage_used, std.fmt.bufPrint(&nb, "layers.{d}.mlp.gate_proj.weight", .{li}) catch unreachable, L.gate_up_bank.w_off + L.gate_up_bank.weight_offsets[0], L.gate_up_bank.s_off + L.gate_up_bank.scale_offsets[0], I, H);
        try enqueue(allocator, device, hk, sf, &stage, stage_slice, &w_buf, &s_buf, &pending, &stage_used, std.fmt.bufPrint(&nb, "layers.{d}.mlp.up_proj.weight", .{li}) catch unreachable, L.gate_up_bank.w_off + L.gate_up_bank.weight_offsets[1], L.gate_up_bank.s_off + L.gate_up_bank.scale_offsets[1], I, H);
        try enqueue(allocator, device, hk, sf, &stage, stage_slice, &w_buf, &s_buf, &pending, &stage_used, std.fmt.bufPrint(&nb, "layers.{d}.mlp.down_proj.weight", .{li}) catch unreachable, L.down_proj.w_off, L.down_proj.s_off, H, I);
    }
    try flush(device, hk, &stage, &w_buf, &s_buf, &pending, &stage_used);

    const QuantI8Params = extern struct { rows: u32, cols: u32, _p0: u32 = 0, _p1: u32 = 0 };
    const quantCb = struct {
        fn go(dev: *Device, pipe: *const Pipeline, f: *const model.SafetensorsFile, st: *const Buffer, st_bytes: []u8, name: []const u8, dst_i8: *const Buffer, dst_s: *const Buffer, rows: usize, cols: usize) !void {
            const raw = f.tensorBytes(name) catch return error.MissingWeight;
            if (raw.len != rows * cols * 2) return error.WeightShapeMismatch;
            const row_bytes = cols * 2;
            const max_rows = st_bytes.len / row_bytes;
            var r0: usize = 0;
            while (r0 < rows) {
                const rc = @min(rows - r0, max_rows);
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
                        .{ .buffer = st, .offset = 0, .index = 0 },
                        .{ .buffer = dst_i8, .offset = @intCast(r0 * cols), .index = 1 },
                        .{ .buffer = dst_s, .offset = @intCast(r0 * 4), .index = 2 },
                    },
                    &.{BytesBinding.fromValue(QuantI8Params, &qp, 3)},
                );
                enc.end();
                _ = try cmd.commitAndWait(null, "convert_dflash2_cb_i8");
                r0 += rc;
            }
        }
    }.go;

    try quantCb(device, &quant_cb_pipe, sf, &stage, stage_slice, "candidate_selector.predecessor_codebook", &pred_i8, &pred_s, V, R);
    try quantCb(device, &quant_cb_pipe, sf, &stage, stage_slice, "candidate_selector.successor_codebook", &succ_i8, &succ_s, V, R);

    return .{
        .w_host = w_buf,
        .s_host = s_buf,
        .pred_i8 = pred_i8,
        .pred_s = pred_s,
        .succ_i8 = succ_i8,
        .succ_s = succ_s,
        .fc = fc_mo,
        .layers = layers,
        .allocator = allocator,
    };
}

/// Converts an official `thinkingmachines/Inkling-2-Mini` safetensors directory (plus optional
/// embedded DSpark `mtp.safetensors` and optional external DFlash-2 directory) into ONE
/// self-contained, 256B-aligned `RFRT v1` (`arch_tag = "inkling2-loop"`) checkpoint file.
///
/// - Quantizes BF16 dense trunk projections, unembed, 140-linear vision tower, DSpark, and DFlash2
///   weights on GPU to HINT8-PC / HINT8-B256 (or preserves BF16 when `quant_mode == .bf16`).
/// - Preserves native NVFP4 (L0..19) and MXFP8 (L20..23) expert weights & scales verbatim using
///   first-class RFRT v1 dtypes (`fp4_e2m1_packed`, `fp8_e4m3`, `fp8_ue8m0`).
/// - Embeds `config.json`, `hf_quant_config.json`, `generation_config.json`, and optional
///   `dflash2` `config.json` metadata blobs inside the single `.rfrt` file.
pub fn convertInkling2ToRfrt(
    allocator: std.mem.Allocator,
    device: *Device,
    dir: Io.Dir,
    io: Io,
    src_dir: []const u8,
    out_path: []const u8,
    opts: ConvertOptions,
) !ConvertReport {
    const t0 = monotonicNs();
    var cfg = try Inkling2Config.parseFromDir(allocator, dir, io, src_dir);

    // Read raw metadata JSON blobs for verbatim embedding in the self-contained `.rfrt` file.
    const cfg_path = try std.fs.path.join(allocator, &.{ src_dir, "config.json" });
    defer allocator.free(cfg_path);
    const config_json_bytes = try dir.readFileAlloc(io, cfg_path, allocator, .limited(4 * 1024 * 1024));
    defer allocator.free(config_json_bytes);

    const hfq_path = try std.fs.path.join(allocator, &.{ src_dir, "hf_quant_config.json" });
    defer allocator.free(hfq_path);
    const hf_quant_bytes: ?[]u8 = dir.readFileAlloc(io, hfq_path, allocator, .limited(4 * 1024 * 1024)) catch null;
    defer if (hf_quant_bytes) |b| allocator.free(b);

    const gen_path = try std.fs.path.join(allocator, &.{ src_dir, "generation_config.json" });
    defer allocator.free(gen_path);
    const gen_cfg_bytes: ?[]u8 = dir.readFileAlloc(io, gen_path, allocator, .limited(1024 * 1024)) catch null;
    defer if (gen_cfg_bytes) |b| allocator.free(b);

    // Open main safetensors (sharded or single)
    const index_path = try std.fs.path.join(allocator, &.{ src_dir, "model.safetensors.index.json" });
    defer allocator.free(index_path);
    var sharded = blk: {
        if (model.ShardedSafetensors.openIndexFile(allocator, dir, io, index_path)) |s| {
            break :blk s;
        } else |_| {
            const single_path = try std.fs.path.join(allocator, &.{ src_dir, "model.safetensors" });
            defer allocator.free(single_path);
            break :blk try model.ShardedSafetensors.openSingleFile(allocator, dir, io, single_path);
        }
    };
    defer sharded.deinit();

    const has_vision = opts.include_vision and cfg.has_vision and (sharded.findTensor("model.visual.proj_in.weight") != null);
    cfg.has_vision = has_vision;
    const quant_vision = has_vision and opts.quant_mode.isHint8() and hint8_mod.canQuantizeVisionHint8(cfg.vision);

    // Optional native DSpark (`mtp.safetensors`)
    var mtp_sf: ?model.SafetensorsFile = null;
    defer if (mtp_sf) |*sf| sf.deinit();
    if (opts.include_dspark and cfg.has_dspark) {
        const mtp_path = try std.fs.path.join(allocator, &.{ src_dir, "mtp.safetensors" });
        defer allocator.free(mtp_path);
        if (model.SafetensorsFile.openFile(allocator, dir, io, mtp_path)) |sf| {
            mtp_sf = sf;
        } else |_| {}
    }
    const has_dspark = (mtp_sf != null);
    cfg.has_dspark = has_dspark;
    const quant_dspark = has_dspark and opts.quant_mode.isHint8() and
        (cfg.dspark.hidden_size % hint8_mod.HINT8_BLOCK_SIZE == 0) and
        (cfg.dspark.qDim() % hint8_mod.HINT8_BLOCK_SIZE == 0) and
        (cfg.dspark.intermediate_size % hint8_mod.HINT8_BLOCK_SIZE == 0);

    // Optional external DFlash2 drafter
    var df_sf: ?model.SafetensorsFile = null;
    defer if (df_sf) |*sf| sf.deinit();
    var df_cfg: ?DFlash2Config = null;
    var df_cfg_bytes: ?[]u8 = null;
    defer if (df_cfg_bytes) |b| allocator.free(b);
    {
        var owned_auto_dir: ?[]u8 = null;
        defer if (owned_auto_dir) |d| allocator.free(d);
        const target_df_dir: ?[]const u8 = if (opts.dflash2_dir) |d| d else blk: {
            const auto_d = try std.fs.path.join(allocator, &.{ src_dir, "drafter" });
            owned_auto_dir = auto_d;
            break :blk auto_d;
        };
        if (target_df_dir) |ddir| {
            const df_cfg_path = try std.fs.path.join(allocator, &.{ ddir, "config.json" });
            defer allocator.free(df_cfg_path);
            const df_st_path = try std.fs.path.join(allocator, &.{ ddir, "model.safetensors" });
            defer allocator.free(df_st_path);
            if (dir.readFileAlloc(io, df_cfg_path, allocator, .limited(2 * 1024 * 1024))) |cb| {
                errdefer allocator.free(cb);
                const parsed_df = try DFlash2Config.parseFromJson(allocator, cb);
                try parsed_df.validate(cfg.totalVisits());
                df_sf = try model.SafetensorsFile.openFile(allocator, dir, io, df_st_path);
                df_cfg = parsed_df;
                df_cfg_bytes = cb;
            } else |err| {
                if (opts.dflash2_dir != null) return err;
            }
        }
    }
    const has_dflash2 = (df_sf != null and df_cfg != null);
    const quant_dflash2 = has_dflash2 and opts.quant_mode.isHint8() and
        (df_cfg.?.hidden_size % hint8_mod.HINT8_BLOCK_SIZE == 0) and
        ((df_cfg.?.tap_count * df_cfg.?.hidden_size) % hint8_mod.HINT8_BLOCK_SIZE == 0) and
        (df_cfg.?.qDim() % hint8_mod.HINT8_BLOCK_SIZE == 0) and
        (df_cfg.?.intermediate_size % hint8_mod.HINT8_BLOCK_SIZE == 0);

    // GPU quantization phase
    var hk_opt: ?Hint8KernelLib = null;
    defer if (hk_opt) |*k| k.deinit();
    if (opts.quant_mode.isHint8()) {
        hk_opt = try Hint8KernelLib.init(device);
    }

    var h8_trunk: ?hint8_mod.Inkling2Hint8Weights = null;
    defer if (h8_trunk) |*h| h.deinit();
    var h8_w_host: ?Buffer = null;
    defer if (h8_w_host) |*b| b.deinit();
    var h8_s_host: ?Buffer = null;
    defer if (h8_s_host) |*b| b.deinit();

    if (opts.quant_mode.isHint8()) {
        if (opts.log_progress) {
            std.debug.print("Quantizing Inkling-2-Mini dense projections + unembed to {s} on GPU...\n", .{opts.quant_mode.name()});
        }
        h8_trunk = try hint8_mod.quantizeFromBf16Sharded(allocator, device, &hk_opt.?, &cfg, &sharded, opts.quant_mode, hint8_mod.HINT8_SEED);
        const w_len: usize = @intCast(h8_trunk.?.owned_weights_buf.?.logical_bytes);
        const s_len: usize = @intCast(h8_trunk.?.owned_scales_buf.?.logical_bytes);
        h8_w_host = try Buffer.initWithTier(device, w_len, .shared, .transient);
        h8_s_host = try Buffer.initWithTier(device, s_len, .shared, .transient);
        var cmd = try device.beginCommandBuffer();
        defer cmd.deinit();
        try cmd.encodeBlitCopy(&h8_trunk.?.owned_weights_buf.?, 0, &h8_w_host.?, 0, @intCast(w_len));
        try cmd.encodeBlitCopy(&h8_trunk.?.owned_scales_buf.?, 0, &h8_s_host.?, 0, @intCast(s_len));
        _ = try cmd.commitAndWait(null, "convert_trunk_h8_readback");
        // Release private GPU buffers immediately to keep peak RAM low
        h8_trunk.?.owned_weights_buf.?.deinit();
        h8_trunk.?.owned_weights_buf = null;
        h8_trunk.?.owned_scales_buf.?.deinit();
        h8_trunk.?.owned_scales_buf = null;
    }

    var vh8: ?hint8_mod.VisionHint8Weights = null;
    defer if (vh8) |*v| v.deinit();
    var vw_host: ?Buffer = null;
    defer if (vw_host) |*b| b.deinit();
    var vs_host: ?Buffer = null;
    defer if (vs_host) |*b| b.deinit();
    if (quant_vision) {
        if (opts.log_progress) {
            std.debug.print("Quantizing Inkling-2-Mini vision tower (140 linears) to HINT8-PC on GPU...\n", .{});
        }
        vh8 = try hint8_mod.quantizeVisionFromBf16Sharded(allocator, device, &hk_opt.?, cfg.vision, &sharded, hint8_mod.HINT8_SEED);
        const vw_len: usize = @intCast(vh8.?.owned_weights_buf.?.logical_bytes);
        const vs_len: usize = @intCast(vh8.?.owned_scales_buf.?.logical_bytes);
        vw_host = try Buffer.initWithTier(device, vw_len, .shared, .transient);
        vs_host = try Buffer.initWithTier(device, vs_len, .shared, .transient);
        var cmd = try device.beginCommandBuffer();
        defer cmd.deinit();
        try cmd.encodeBlitCopy(&vh8.?.owned_weights_buf.?, 0, &vw_host.?, 0, @intCast(vw_len));
        try cmd.encodeBlitCopy(&vh8.?.owned_scales_buf.?, 0, &vs_host.?, 0, @intCast(vs_len));
        _ = try cmd.commitAndWait(null, "convert_vision_h8_readback");
        vh8.?.owned_weights_buf.?.deinit();
        vh8.?.owned_weights_buf = null;
        vh8.?.owned_scales_buf.?.deinit();
        vh8.?.owned_scales_buf = null;
    }

    // DSpark alpha + optional HINT8-PC quantization
    var dspark_alpha_f32: ?[]f32 = null;
    defer if (dspark_alpha_f32) |a| allocator.free(a);
    var dspark_q: ?DSparkQuantResult = null;
    defer if (dspark_q) |*q| q.deinit();
    if (has_dspark) {
        const dc = cfg.dspark;
        const NL = dc.num_hidden_layers;
        const T = dc.tap_count;
        const fuse_tmp = try allocator.alloc(f32, (NL + 1) * T);
        defer allocator.free(fuse_tmp);
        try mtp_sf.?.copyTensorAsF32("fuse_weight", fuse_tmp);
        const alpha = try allocator.alloc(f32, (NL + 1) * T);
        for (0..NL + 1) |row| {
            var max_v: f32 = -std.math.inf(f32);
            for (0..T) |t| max_v = @max(max_v, fuse_tmp[row * T + t]);
            var sum_e: f32 = 0.0;
            for (0..T) |t| {
                const e = @exp(fuse_tmp[row * T + t] - max_v);
                alpha[row * T + t] = e;
                sum_e += e;
            }
            for (0..T) |t| {
                alpha[row * T + t] = core.Bf16.fromF32(alpha[row * T + t] / sum_e).toF32();
            }
        }
        dspark_alpha_f32 = alpha;

        if (quant_dspark) {
            if (opts.log_progress) {
                std.debug.print("Quantizing DSpark drafter (27 linears) to HINT8-PC on GPU...\n", .{});
            }
            dspark_q = try quantizeDSparkToHostHint8(allocator, device, &hk_opt.?, &cfg, &mtp_sf.?);
        }
    }

    // DFlash2 optional HINT8-PC + INT8 codebook quantization
    var dflash2_q: ?DFlash2QuantResult = null;
    defer if (dflash2_q) |*q| q.deinit();
    if (quant_dflash2) {
        if (opts.log_progress) {
            std.debug.print("Quantizing DFlash-2 drafter + INT8 codebooks on GPU...\n", .{});
        }
        dflash2_q = try quantizeDFlash2ToHostHint8(allocator, device, &hk_opt.?, df_cfg.?, &df_sf.?);
    }

    const quant_embed_a8 = opts.quant_mode.isHint8() and (cfg.hidden_size % EMBED_A8G64_GROUP_SIZE == 0);
    var embed_a8: ?EmbedA8G64Result = null;
    defer if (embed_a8) |*e| e.deinit();
    if (quant_embed_a8) {
        if (opts.log_progress) {
            std.debug.print("Quantizing Inkling-2-Mini token embeddings to Affine-U8-G64...\n", .{});
        }
        const emb_bytes = try sharded.tensorBytes("model.llm.embed.weight");
        embed_a8 = try quantizeEmbedBf16ToA8G64(allocator, emb_bytes, cfg.vocab_size, cfg.hidden_size);
        if (sharded.locateTensor("model.llm.embed.weight")) |loc| {
            if (sharded.shards[loc.shard_idx].mmapSlice()) |mapped| {
                hint8_mod.adviseDontNeedRange(mapped, loc.file_offset, loc.file_offset + loc.byte_len);
            }
        } else |_| {}
    }

    // Build deterministic tensor plan
    var plan: std.ArrayList(PlanEntry) = .empty;
    defer plan.deinit(allocator);
    var owned_src_names: std.ArrayList([]u8) = .empty;
    defer {
        for (owned_src_names.items) |s| allocator.free(s);
        owned_src_names.deinit(allocator);
    }

    // 1. Embedded metadata blobs (`residency = .meta_blob`)
    try addPlanEntry(allocator, &plan, "meta.config.json", .u8, .meta_blob, &.{config_json_bytes.len}, config_json_bytes.len, .{ .inline_bytes = config_json_bytes });
    if (hf_quant_bytes) |b| {
        try addPlanEntry(allocator, &plan, "meta.hf_quant_config.json", .u8, .meta_blob, &.{b.len}, b.len, .{ .inline_bytes = b });
    }
    if (gen_cfg_bytes) |b| {
        try addPlanEntry(allocator, &plan, "meta.generation_config.json", .u8, .meta_blob, &.{b.len}, b.len, .{ .inline_bytes = b });
    }
    if (df_cfg_bytes) |b| {
        try addPlanEntry(allocator, &plan, "meta.dflash2_config.json", .u8, .meta_blob, &.{b.len}, b.len, .{ .inline_bytes = b });
    }

    // 2. Verbatim non-replaced main trunk + native NVFP4/MXFP8 MoE + non-linear vision tensors (sorted)
    var verbatim_names: std.ArrayList([]const u8) = .empty;
    defer verbatim_names.deinit(allocator);
    for (sharded.shards) |*sh| {
        for (sh.entries) |te| {
            if (quant_embed_a8 and std.mem.eql(u8, te.name, "model.llm.embed.weight")) continue;
            if (opts.quant_mode.isHint8() and hint8_mod.isReplacedByHint8(te.name)) continue;
            if (!has_vision and std.mem.startsWith(u8, te.name, "model.visual.")) continue;
            if (quant_vision and hint8_mod.isVisionLinearReplacedByHint8(te.name)) continue;
            try verbatim_names.append(allocator, te.name);
        }
    }
    std.mem.sort([]const u8, verbatim_names.items, {}, struct {
        fn lt(_: void, a: []const u8, b: []const u8) bool {
            return std.mem.order(u8, a, b) == .lt;
        }
    }.lt);

    for (verbatim_names.items) |tname| {
        const info = sharded.findTensor(tname).?;
        const dt = try resolveRfrtDTypeForMainTensor(&cfg, info.name, info.dtype);
        const dims: []const usize = if (info.shape.len > 0) info.shape else &[_]usize{1};
        try addPlanEntry(allocator, &plan, info.name, dt, .gpu, dims, info.byteLen(), .{ .main_shard_verbatim = info.name });
    }

    // 2b. Affine-U8-G64 token embeddings
    if (embed_a8) |*ea| {
        const V = cfg.vocab_size;
        const H = cfg.hidden_size;
        const G = H / EMBED_A8G64_GROUP_SIZE;
        try addPlanEntry(allocator, &plan, "model.llm.embed.weight_a8", .u8, .gpu, &.{ V, H }, ea.w_u8.len, .{ .inline_bytes = ea.w_u8 });
        try addPlanEntry(allocator, &plan, "model.llm.embed.scales_a8", .bf16, .gpu, &.{ V, G }, ea.scales_bf16.len * 2, .{ .inline_bytes = std.mem.sliceAsBytes(ea.scales_bf16) });
        try addPlanEntry(allocator, &plan, "model.llm.embed.biases_a8", .bf16, .gpu, &.{ V, G }, ea.biases_bf16.len * 2, .{ .inline_bytes = std.mem.sliceAsBytes(ea.biases_bf16) });
    }

    // 3. HINT8 dense trunk + unembed
    var nb: [128]u8 = undefined;
    if (h8_trunk) |*h8| {
        const w_bytes = try h8_w_host.?.asBytesConst();
        const s_bytes = try h8_s_host.?.asBytesConst();
        const H = cfg.hidden_size;
        const Q = cfg.qDim();
        const is_pc = opts.quant_mode.isPerChannel();
        for (0..cfg.num_hidden_layers) |li| {
            const L = &h8.layers[li];
            const qrg_rows = L.qrg_bank.slice_rows[0] + L.qrg_bank.slice_rows[1] + L.qrg_bank.slice_rows[2] + L.qrg_bank.slice_rows[3];
            const qrg_p = Hint8Bank.planBankOffsets(H, L.qrg_bank.slice_rows[0..4], is_pc);
            try addPlanEntry(allocator, &plan, std.fmt.bufPrint(&nb, "model.llm.layers.{d}.attn.qrg_hint8.weight", .{li}) catch unreachable, .i8, .gpu, &.{ qrg_rows, H }, qrg_p.weight_bytes, .{ .buf_slice = .{ .buf = w_bytes, .off = @intCast(L.qrg_bank.w_off), .len = qrg_p.weight_bytes } });
            try addPlanEntry(allocator, &plan, std.fmt.bufPrint(&nb, "model.llm.layers.{d}.attn.qrg_hint8.scale", .{li}) catch unreachable, .f32, .gpu, &.{qrg_p.scale_bytes / 4}, qrg_p.scale_bytes, .{ .buf_slice = .{ .buf = s_bytes, .off = @intCast(L.qrg_bank.s_off), .len = qrg_p.scale_bytes } });

            const kv_rows = L.kv_bank.slice_rows[0] + L.kv_bank.slice_rows[1];
            const kv_p = Hint8Bank.planBankOffsets(H, L.kv_bank.slice_rows[0..2], is_pc);
            try addPlanEntry(allocator, &plan, std.fmt.bufPrint(&nb, "model.llm.layers.{d}.attn.kv_hint8.weight", .{li}) catch unreachable, .i8, .gpu, &.{ kv_rows, H }, kv_p.weight_bytes, .{ .buf_slice = .{ .buf = w_bytes, .off = @intCast(L.kv_bank.w_off), .len = kv_p.weight_bytes } });
            try addPlanEntry(allocator, &plan, std.fmt.bufPrint(&nb, "model.llm.layers.{d}.attn.kv_hint8.scale", .{li}) catch unreachable, .f32, .gpu, &.{kv_p.scale_bytes / 4}, kv_p.scale_bytes, .{ .buf_slice = .{ .buf = s_bytes, .off = @intCast(L.kv_bank.s_off), .len = kv_p.scale_bytes } });

            const o_s_elems = if (is_pc) H else (Q / hint8_mod.HINT8_BLOCK_SIZE) * H;
            const o_s_dims: []const usize = if (is_pc) &.{H} else &.{ Q / hint8_mod.HINT8_BLOCK_SIZE, H };
            try addPlanEntry(allocator, &plan, std.fmt.bufPrint(&nb, "model.llm.layers.{d}.attn.o_hint8.weight", .{li}) catch unreachable, .i8, .gpu, &.{ H, Q }, H * Q, .{ .buf_slice = .{ .buf = w_bytes, .off = @intCast(L.o_proj.w_off), .len = H * Q } });
            try addPlanEntry(allocator, &plan, std.fmt.bufPrint(&nb, "model.llm.layers.{d}.attn.o_hint8.scale", .{li}) catch unreachable, .f32, .gpu, o_s_dims, o_s_elems * 4, .{ .buf_slice = .{ .buf = s_bytes, .off = @intCast(L.o_proj.s_off), .len = o_s_elems * 4 } });
        }
        const V = cfg.unpadded_vocab_size;
        const u_s_elems = if (is_pc) V else (H / hint8_mod.HINT8_BLOCK_SIZE) * V;
        const u_s_dims: []const usize = if (is_pc) &.{V} else &.{ H / hint8_mod.HINT8_BLOCK_SIZE, V };
        try addPlanEntry(allocator, &plan, hint8_mod.HINT8_CKPT_UNEMBED_W_NAME, .i8, .gpu, &.{ V, H }, V * H, .{ .buf_slice = .{ .buf = w_bytes, .off = @intCast(h8.unembed.w_off), .len = V * H } });
        try addPlanEntry(allocator, &plan, hint8_mod.HINT8_CKPT_UNEMBED_S_NAME, .f32, .gpu, u_s_dims, u_s_elems * 4, .{ .buf_slice = .{ .buf = s_bytes, .off = @intCast(h8.unembed.s_off), .len = u_s_elems * 4 } });
    }

    // 4. HINT8-PC Vision Tower linears
    if (vh8) |*v| {
        const vw_bytes = try vw_host.?.asBytesConst();
        const vs_bytes = try vs_host.?.asBytesConst();
        const vis_tags = [_][]const u8{
            "self_attn.q_hint8",
            "self_attn.k_hint8",
            "self_attn.v_hint8",
            "self_attn.o_hint8",
            "mlp.fc1_hint8",
            "mlp.fc2_hint8",
        };
        for (v.layers, 0..) |vl, li| {
            const mats = [_]Hint8MatrixOffsets{ vl.q, vl.k, vl.v, vl.o, vl.fc1, vl.fc2 };
            for (vis_tags, mats) |tag, mat| {
                const wn = std.fmt.bufPrint(&nb, "model.visual.backbone.layers.{d}.{s}.weight", .{ li, tag }) catch unreachable;
                try addPlanEntry(allocator, &plan, wn, .i8, .gpu, &.{ mat.rows, mat.cols }, mat.rows * mat.cols, .{ .buf_slice = .{ .buf = vw_bytes, .off = @intCast(mat.w_off), .len = mat.rows * mat.cols } });
                const sn = std.fmt.bufPrint(&nb, "model.visual.backbone.layers.{d}.{s}.scale", .{ li, tag }) catch unreachable;
                try addPlanEntry(allocator, &plan, sn, .f32, .gpu, &.{mat.rows}, mat.rows * 4, .{ .buf_slice = .{ .buf = vs_bytes, .off = @intCast(mat.s_off), .len = mat.rows * 4 } });
            }
        }
        try addPlanEntry(allocator, &plan, hint8_mod.HINT8_CKPT_VIS_PROJ_IN_W_NAME, .i8, .gpu, &.{ v.proj_in.rows, v.proj_in.cols }, v.proj_in.rows * v.proj_in.cols, .{ .buf_slice = .{ .buf = vw_bytes, .off = @intCast(v.proj_in.w_off), .len = v.proj_in.rows * v.proj_in.cols } });
        try addPlanEntry(allocator, &plan, hint8_mod.HINT8_CKPT_VIS_PROJ_IN_S_NAME, .f32, .gpu, &.{v.proj_in.rows}, v.proj_in.rows * 4, .{ .buf_slice = .{ .buf = vs_bytes, .off = @intCast(v.proj_in.s_off), .len = v.proj_in.rows * 4 } });
        try addPlanEntry(allocator, &plan, hint8_mod.HINT8_CKPT_VIS_PROJ_OUT_W_NAME, .i8, .gpu, &.{ v.proj_out.rows, v.proj_out.cols }, v.proj_out.rows * v.proj_out.cols, .{ .buf_slice = .{ .buf = vw_bytes, .off = @intCast(v.proj_out.w_off), .len = v.proj_out.rows * v.proj_out.cols } });
        try addPlanEntry(allocator, &plan, hint8_mod.HINT8_CKPT_VIS_PROJ_OUT_S_NAME, .f32, .gpu, &.{v.proj_out.rows}, v.proj_out.rows * 4, .{ .buf_slice = .{ .buf = vs_bytes, .off = @intCast(v.proj_out.s_off), .len = v.proj_out.rows * 4 } });
    }

    // 5. Embedded DSpark (`dspark.*`)
    var sb: [128]u8 = undefined;
    if (has_dspark) {
        const dc = cfg.dspark;
        const NL = dc.num_hidden_layers;
        const T = dc.tap_count;
        const H = dc.hidden_size;
        const Q = dc.qDim();
        const KV = dc.kvDim();
        const HD = dc.head_dim;
        const I = dc.intermediate_size;
        const R = dc.markov_rank;
        const V = cfg.vocab_size;
        const rnn_in = 2 * R + 2 * H;

        const alpha_bytes = std.mem.sliceAsBytes(dspark_alpha_f32.?);
        try addPlanEntry(allocator, &plan, "dspark.alpha", .f32, .gpu, &.{ NL + 1, T }, alpha_bytes.len, .{ .inline_bytes = alpha_bytes });
        try addPlanEntry(allocator, &plan, "dspark.mask_embed", .bf16, .gpu, &.{H}, H * 2, .{ .mtp_verbatim = "mask_embed" });
        try addPlanEntry(allocator, &plan, "dspark.norm.weight", .bf16, .gpu, &.{H}, H * 2, .{ .mtp_verbatim = "norm.weight" });
        try addPlanEntry(allocator, &plan, "dspark.markov_head.dflare_norm.weight", .bf16, .gpu, &.{H}, H * 2, .{ .mtp_verbatim = "markov_head.dflare_norm.weight" });
        try addPlanEntry(allocator, &plan, "dspark.markov_head.markov_w1.weight", .bf16, .gpu, &.{ V, R }, V * R * 2, .{ .mtp_verbatim = "markov_head.markov_w1.weight" });
        try addPlanEntry(allocator, &plan, "dspark.markov_head.rnn_proj.weight", .bf16, .gpu, &.{ 3 * R, rnn_in }, 3 * R * rnn_in * 2, .{ .mtp_verbatim = "markov_head.rnn_proj.weight" });
        try addPlanEntry(allocator, &plan, "dspark.markov_head.rnn_proj.bias", .bf16, .gpu, &.{3 * R}, 3 * R * 2, .{ .mtp_verbatim = "markov_head.rnn_proj.bias" });
        try addPlanEntry(allocator, &plan, "dspark.markov_head.hidden_out.weight", .bf16, .gpu, &.{ H, R }, H * R * 2, .{ .mtp_verbatim = "markov_head.hidden_out.weight" });
        try addPlanEntry(allocator, &plan, "dspark.markov_head.hidden_out.bias", .bf16, .gpu, &.{H}, H * 2, .{ .mtp_verbatim = "markov_head.hidden_out.bias" });

        const addMtpVerbatim = struct {
            fn go(alloc: std.mem.Allocator, p: *std.ArrayList(PlanEntry), owned: *std.ArrayList([]u8), rfrt_name: []const u8, sf_name: []const u8, dims: []const usize, nbytes: usize) !void {
                const dup = try alloc.dupe(u8, sf_name);
                errdefer alloc.free(dup);
                try owned.append(alloc, dup);
                try addPlanEntry(alloc, p, rfrt_name, .bf16, .gpu, dims, nbytes, .{ .mtp_verbatim = dup });
            }
        }.go;

        for (0..NL) |li| {
            try addMtpVerbatim(allocator, &plan, &owned_src_names, std.fmt.bufPrint(&nb, "dspark.layers.{d}.dflare_norm.weight", .{li}) catch unreachable, std.fmt.bufPrint(&sb, "layers.{d}.dflare_norm.weight", .{li}) catch unreachable, &.{H}, H * 2);
            try addMtpVerbatim(allocator, &plan, &owned_src_names, std.fmt.bufPrint(&nb, "dspark.layers.{d}.input_layernorm.weight", .{li}) catch unreachable, std.fmt.bufPrint(&sb, "layers.{d}.input_layernorm.weight", .{li}) catch unreachable, &.{H}, H * 2);
            try addMtpVerbatim(allocator, &plan, &owned_src_names, std.fmt.bufPrint(&nb, "dspark.layers.{d}.post_attention_layernorm.weight", .{li}) catch unreachable, std.fmt.bufPrint(&sb, "layers.{d}.post_attention_layernorm.weight", .{li}) catch unreachable, &.{H}, H * 2);
            try addMtpVerbatim(allocator, &plan, &owned_src_names, std.fmt.bufPrint(&nb, "dspark.layers.{d}.self_attn.q_norm.weight", .{li}) catch unreachable, std.fmt.bufPrint(&sb, "layers.{d}.self_attn.q_norm.weight", .{li}) catch unreachable, &.{HD}, HD * 2);
            try addMtpVerbatim(allocator, &plan, &owned_src_names, std.fmt.bufPrint(&nb, "dspark.layers.{d}.self_attn.k_norm.weight", .{li}) catch unreachable, std.fmt.bufPrint(&sb, "layers.{d}.self_attn.k_norm.weight", .{li}) catch unreachable, &.{HD}, HD * 2);
            try addMtpVerbatim(allocator, &plan, &owned_src_names, std.fmt.bufPrint(&nb, "dspark.layers.{d}.self_attn.k_norm_ctx.weight", .{li}) catch unreachable, std.fmt.bufPrint(&sb, "layers.{d}.self_attn.k_norm_ctx.weight", .{li}) catch unreachable, &.{HD}, HD * 2);

            if (dspark_q) |*dq| {
                const dw = try dq.w_host.asBytesConst();
                const ds = try dq.s_host.asBytesConst();
                const L = dq.layers[li];
                try addPlanEntry(allocator, &plan, std.fmt.bufPrint(&nb, "dspark.layers.{d}.attn.qkv_hint8.weight", .{li}) catch unreachable, .i8, .gpu, &.{ Q + KV + KV, H }, L.qkv_w_len, .{ .buf_slice = .{ .buf = dw, .off = @intCast(L.qkv_bank.w_off), .len = L.qkv_w_len } });
                try addPlanEntry(allocator, &plan, std.fmt.bufPrint(&nb, "dspark.layers.{d}.attn.qkv_hint8.scale", .{li}) catch unreachable, .f32, .gpu, &.{L.qkv_s_len / 4}, L.qkv_s_len, .{ .buf_slice = .{ .buf = ds, .off = @intCast(L.qkv_bank.s_off), .len = L.qkv_s_len } });
                try addPlanEntry(allocator, &plan, std.fmt.bufPrint(&nb, "dspark.layers.{d}.attn.kv_ctx_hint8.weight", .{li}) catch unreachable, .i8, .gpu, &.{ KV + KV, H }, L.kvc_w_len, .{ .buf_slice = .{ .buf = dw, .off = @intCast(L.kv_ctx_bank.w_off), .len = L.kvc_w_len } });
                try addPlanEntry(allocator, &plan, std.fmt.bufPrint(&nb, "dspark.layers.{d}.attn.kv_ctx_hint8.scale", .{li}) catch unreachable, .f32, .gpu, &.{L.kvc_s_len / 4}, L.kvc_s_len, .{ .buf_slice = .{ .buf = ds, .off = @intCast(L.kv_ctx_bank.s_off), .len = L.kvc_s_len } });
                try addPlanEntry(allocator, &plan, std.fmt.bufPrint(&nb, "dspark.layers.{d}.attn.o_hint8.weight", .{li}) catch unreachable, .i8, .gpu, &.{ H, Q }, H * Q, .{ .buf_slice = .{ .buf = dw, .off = @intCast(L.o_proj.w_off), .len = H * Q } });
                try addPlanEntry(allocator, &plan, std.fmt.bufPrint(&nb, "dspark.layers.{d}.attn.o_hint8.scale", .{li}) catch unreachable, .f32, .gpu, &.{H}, H * 4, .{ .buf_slice = .{ .buf = ds, .off = @intCast(L.o_proj.s_off), .len = H * 4 } });
                try addPlanEntry(allocator, &plan, std.fmt.bufPrint(&nb, "dspark.layers.{d}.mlp.gate_up_hint8.weight", .{li}) catch unreachable, .i8, .gpu, &.{ I + I, H }, L.gu_w_len, .{ .buf_slice = .{ .buf = dw, .off = @intCast(L.gate_up_bank.w_off), .len = L.gu_w_len } });
                try addPlanEntry(allocator, &plan, std.fmt.bufPrint(&nb, "dspark.layers.{d}.mlp.gate_up_hint8.scale", .{li}) catch unreachable, .f32, .gpu, &.{L.gu_s_len / 4}, L.gu_s_len, .{ .buf_slice = .{ .buf = ds, .off = @intCast(L.gate_up_bank.s_off), .len = L.gu_s_len } });
                try addPlanEntry(allocator, &plan, std.fmt.bufPrint(&nb, "dspark.layers.{d}.mlp.down_hint8.weight", .{li}) catch unreachable, .i8, .gpu, &.{ H, I }, H * I, .{ .buf_slice = .{ .buf = dw, .off = @intCast(L.down_proj.w_off), .len = H * I } });
                try addPlanEntry(allocator, &plan, std.fmt.bufPrint(&nb, "dspark.layers.{d}.mlp.down_hint8.scale", .{li}) catch unreachable, .f32, .gpu, &.{H}, H * 4, .{ .buf_slice = .{ .buf = ds, .off = @intCast(L.down_proj.s_off), .len = H * 4 } });
            } else {
                try addMtpVerbatim(allocator, &plan, &owned_src_names, std.fmt.bufPrint(&nb, "dspark.layers.{d}.self_attn.q_proj.weight", .{li}) catch unreachable, std.fmt.bufPrint(&sb, "layers.{d}.self_attn.q_proj.weight", .{li}) catch unreachable, &.{ Q, H }, Q * H * 2);
                try addMtpVerbatim(allocator, &plan, &owned_src_names, std.fmt.bufPrint(&nb, "dspark.layers.{d}.self_attn.k_proj.weight", .{li}) catch unreachable, std.fmt.bufPrint(&sb, "layers.{d}.self_attn.k_proj.weight", .{li}) catch unreachable, &.{ KV, H }, KV * H * 2);
                try addMtpVerbatim(allocator, &plan, &owned_src_names, std.fmt.bufPrint(&nb, "dspark.layers.{d}.self_attn.v_proj.weight", .{li}) catch unreachable, std.fmt.bufPrint(&sb, "layers.{d}.self_attn.v_proj.weight", .{li}) catch unreachable, &.{ KV, H }, KV * H * 2);
                try addMtpVerbatim(allocator, &plan, &owned_src_names, std.fmt.bufPrint(&nb, "dspark.layers.{d}.self_attn.k_proj_ctx.weight", .{li}) catch unreachable, std.fmt.bufPrint(&sb, "layers.{d}.self_attn.k_proj_ctx.weight", .{li}) catch unreachable, &.{ KV, H }, KV * H * 2);
                try addMtpVerbatim(allocator, &plan, &owned_src_names, std.fmt.bufPrint(&nb, "dspark.layers.{d}.self_attn.v_proj_ctx.weight", .{li}) catch unreachable, std.fmt.bufPrint(&sb, "layers.{d}.self_attn.v_proj_ctx.weight", .{li}) catch unreachable, &.{ KV, H }, KV * H * 2);
                try addMtpVerbatim(allocator, &plan, &owned_src_names, std.fmt.bufPrint(&nb, "dspark.layers.{d}.self_attn.o_proj.weight", .{li}) catch unreachable, std.fmt.bufPrint(&sb, "layers.{d}.self_attn.o_proj.weight", .{li}) catch unreachable, &.{ H, Q }, H * Q * 2);
                try addMtpVerbatim(allocator, &plan, &owned_src_names, std.fmt.bufPrint(&nb, "dspark.layers.{d}.mlp.gate_proj.weight", .{li}) catch unreachable, std.fmt.bufPrint(&sb, "layers.{d}.mlp.gate_proj.weight", .{li}) catch unreachable, &.{ I, H }, I * H * 2);
                try addMtpVerbatim(allocator, &plan, &owned_src_names, std.fmt.bufPrint(&nb, "dspark.layers.{d}.mlp.up_proj.weight", .{li}) catch unreachable, std.fmt.bufPrint(&sb, "layers.{d}.mlp.up_proj.weight", .{li}) catch unreachable, &.{ I, H }, I * H * 2);
                try addMtpVerbatim(allocator, &plan, &owned_src_names, std.fmt.bufPrint(&nb, "dspark.layers.{d}.mlp.down_proj.weight", .{li}) catch unreachable, std.fmt.bufPrint(&sb, "layers.{d}.mlp.down_proj.weight", .{li}) catch unreachable, &.{ H, I }, H * I * 2);
            }
        }
    }

    // 6. Embedded optional DFlash2 (`dflash2.*`)
    if (has_dflash2) {
        const df = df_cfg.?;
        const NL = df.num_hidden_layers;
        const T = df.tap_count;
        const H = df.hidden_size;
        const Q = df.qDim();
        const KV = df.kvDim();
        const HD = df.head_dim;
        const I = df.intermediate_size;
        const R = df.selector_rank;
        const V = df.vocab_size;
        const KCONV = df.conv_kernel_size;
        const CPROJ = df.convProjOutDim();

        try addPlanEntry(allocator, &plan, "dflash2.hidden_norm.weight", .bf16, .gpu, &.{H}, H * 2, .{ .dflash2_verbatim = "hidden_norm.weight" });
        try addPlanEntry(allocator, &plan, "dflash2.norm.weight", .bf16, .gpu, &.{H}, H * 2, .{ .dflash2_verbatim = "norm.weight" });
        try addPlanEntry(allocator, &plan, "dflash2.sel.hidden_proj.weight", .bf16, .gpu, &.{ R, H }, R * H * 2, .{ .dflash2_verbatim = "candidate_selector.hidden_projection.weight" });

        const addDfVerbatim = struct {
            fn go(alloc: std.mem.Allocator, p: *std.ArrayList(PlanEntry), owned: *std.ArrayList([]u8), rfrt_name: []const u8, sf_name: []const u8, dims: []const usize, nbytes: usize) !void {
                const dup = try alloc.dupe(u8, sf_name);
                errdefer alloc.free(dup);
                try owned.append(alloc, dup);
                try addPlanEntry(alloc, p, rfrt_name, .bf16, .gpu, dims, nbytes, .{ .dflash2_verbatim = dup });
            }
        }.go;

        if (dflash2_q) |*dq| {
            const dw = try dq.w_host.asBytesConst();
            const ds = try dq.s_host.asBytesConst();
            const pi = try dq.pred_i8.asBytesConst();
            const ps = try dq.pred_s.asBytesConst();
            const si = try dq.succ_i8.asBytesConst();
            const ss = try dq.succ_s.asBytesConst();

            try addPlanEntry(allocator, &plan, "dflash2.fc_hint8.weight", .i8, .gpu, &.{ H, T * H }, H * T * H, .{ .buf_slice = .{ .buf = dw, .off = @intCast(dq.fc.w_off), .len = H * T * H } });
            try addPlanEntry(allocator, &plan, "dflash2.fc_hint8.scale", .f32, .gpu, &.{H}, H * 4, .{ .buf_slice = .{ .buf = ds, .off = @intCast(dq.fc.s_off), .len = H * 4 } });
            try addPlanEntry(allocator, &plan, "dflash2.sel_pred_i8.weight", .i8, .gpu, &.{ V, R }, V * R, .{ .buf_slice = .{ .buf = pi, .off = 0, .len = V * R } });
            try addPlanEntry(allocator, &plan, "dflash2.sel_pred_i8.scale", .f32, .gpu, &.{V}, V * 4, .{ .buf_slice = .{ .buf = ps, .off = 0, .len = V * 4 } });
            try addPlanEntry(allocator, &plan, "dflash2.sel_succ_i8.weight", .i8, .gpu, &.{ V, R }, V * R, .{ .buf_slice = .{ .buf = si, .off = 0, .len = V * R } });
            try addPlanEntry(allocator, &plan, "dflash2.sel_succ_i8.scale", .f32, .gpu, &.{V}, V * 4, .{ .buf_slice = .{ .buf = ss, .off = 0, .len = V * 4 } });
        } else {
            try addPlanEntry(allocator, &plan, "dflash2.fc.weight", .bf16, .gpu, &.{ H, T * H }, H * T * H * 2, .{ .dflash2_verbatim = "fc.weight" });
            try addPlanEntry(allocator, &plan, "dflash2.sel_pred_cb", .bf16, .gpu, &.{ V, R }, V * R * 2, .{ .dflash2_verbatim = "candidate_selector.predecessor_codebook" });
            try addPlanEntry(allocator, &plan, "dflash2.sel_succ_cb", .bf16, .gpu, &.{ V, R }, V * R * 2, .{ .dflash2_verbatim = "candidate_selector.successor_codebook" });
        }

        for (0..NL) |li| {
            try addDfVerbatim(allocator, &plan, &owned_src_names, std.fmt.bufPrint(&nb, "dflash2.layers.{d}.input_layernorm.weight", .{li}) catch unreachable, std.fmt.bufPrint(&sb, "layers.{d}.input_layernorm.weight", .{li}) catch unreachable, &.{H}, H * 2);
            try addDfVerbatim(allocator, &plan, &owned_src_names, std.fmt.bufPrint(&nb, "dflash2.layers.{d}.post_attention_layernorm.weight", .{li}) catch unreachable, std.fmt.bufPrint(&sb, "layers.{d}.post_attention_layernorm.weight", .{li}) catch unreachable, &.{H}, H * 2);
            try addDfVerbatim(allocator, &plan, &owned_src_names, std.fmt.bufPrint(&nb, "dflash2.layers.{d}.attn_conv.base_kernel", .{li}) catch unreachable, std.fmt.bufPrint(&sb, "layers.{d}.attention_conv.base_kernel", .{li}) catch unreachable, &.{ 2 * KCONV, H }, 2 * KCONV * H * 2);
            try addDfVerbatim(allocator, &plan, &owned_src_names, std.fmt.bufPrint(&nb, "dflash2.layers.{d}.attn_conv.kernel_proj.weight", .{li}) catch unreachable, std.fmt.bufPrint(&sb, "layers.{d}.attention_conv.kernel_projection.weight", .{li}) catch unreachable, &.{ CPROJ, H }, CPROJ * H * 2);
            try addDfVerbatim(allocator, &plan, &owned_src_names, std.fmt.bufPrint(&nb, "dflash2.layers.{d}.self_attn.q_norm.weight", .{li}) catch unreachable, std.fmt.bufPrint(&sb, "layers.{d}.self_attn.q_norm.weight", .{li}) catch unreachable, &.{HD}, HD * 2);
            try addDfVerbatim(allocator, &plan, &owned_src_names, std.fmt.bufPrint(&nb, "dflash2.layers.{d}.self_attn.k_norm.weight", .{li}) catch unreachable, std.fmt.bufPrint(&sb, "layers.{d}.self_attn.k_norm.weight", .{li}) catch unreachable, &.{HD}, HD * 2);
            try addDfVerbatim(allocator, &plan, &owned_src_names, std.fmt.bufPrint(&nb, "dflash2.layers.{d}.mlp_conv.base_kernel", .{li}) catch unreachable, std.fmt.bufPrint(&sb, "layers.{d}.mlp_conv.base_kernel", .{li}) catch unreachable, &.{ 2 * KCONV, H }, 2 * KCONV * H * 2);
            try addDfVerbatim(allocator, &plan, &owned_src_names, std.fmt.bufPrint(&nb, "dflash2.layers.{d}.mlp_conv.kernel_proj.weight", .{li}) catch unreachable, std.fmt.bufPrint(&sb, "layers.{d}.mlp_conv.kernel_projection.weight", .{li}) catch unreachable, &.{ CPROJ, H }, CPROJ * H * 2);

            if (dflash2_q) |*dq| {
                const dw = try dq.w_host.asBytesConst();
                const ds = try dq.s_host.asBytesConst();
                const L = dq.layers[li];
                try addPlanEntry(allocator, &plan, std.fmt.bufPrint(&nb, "dflash2.layers.{d}.attn.qkv_hint8.weight", .{li}) catch unreachable, .i8, .gpu, &.{ Q + KV + KV, H }, L.qkv_w_len, .{ .buf_slice = .{ .buf = dw, .off = @intCast(L.qkv_bank.w_off), .len = L.qkv_w_len } });
                try addPlanEntry(allocator, &plan, std.fmt.bufPrint(&nb, "dflash2.layers.{d}.attn.qkv_hint8.scale", .{li}) catch unreachable, .f32, .gpu, &.{L.qkv_s_len / 4}, L.qkv_s_len, .{ .buf_slice = .{ .buf = ds, .off = @intCast(L.qkv_bank.s_off), .len = L.qkv_s_len } });
                try addPlanEntry(allocator, &plan, std.fmt.bufPrint(&nb, "dflash2.layers.{d}.attn.o_hint8.weight", .{li}) catch unreachable, .i8, .gpu, &.{ H, Q }, H * Q, .{ .buf_slice = .{ .buf = dw, .off = @intCast(L.o_proj.w_off), .len = H * Q } });
                try addPlanEntry(allocator, &plan, std.fmt.bufPrint(&nb, "dflash2.layers.{d}.attn.o_hint8.scale", .{li}) catch unreachable, .f32, .gpu, &.{H}, H * 4, .{ .buf_slice = .{ .buf = ds, .off = @intCast(L.o_proj.s_off), .len = H * 4 } });
                try addPlanEntry(allocator, &plan, std.fmt.bufPrint(&nb, "dflash2.layers.{d}.mlp.gate_up_hint8.weight", .{li}) catch unreachable, .i8, .gpu, &.{ I + I, H }, L.gu_w_len, .{ .buf_slice = .{ .buf = dw, .off = @intCast(L.gate_up_bank.w_off), .len = L.gu_w_len } });
                try addPlanEntry(allocator, &plan, std.fmt.bufPrint(&nb, "dflash2.layers.{d}.mlp.gate_up_hint8.scale", .{li}) catch unreachable, .f32, .gpu, &.{L.gu_s_len / 4}, L.gu_s_len, .{ .buf_slice = .{ .buf = ds, .off = @intCast(L.gate_up_bank.s_off), .len = L.gu_s_len } });
                try addPlanEntry(allocator, &plan, std.fmt.bufPrint(&nb, "dflash2.layers.{d}.mlp.down_hint8.weight", .{li}) catch unreachable, .i8, .gpu, &.{ H, I }, H * I, .{ .buf_slice = .{ .buf = dw, .off = @intCast(L.down_proj.w_off), .len = H * I } });
                try addPlanEntry(allocator, &plan, std.fmt.bufPrint(&nb, "dflash2.layers.{d}.mlp.down_hint8.scale", .{li}) catch unreachable, .f32, .gpu, &.{H}, H * 4, .{ .buf_slice = .{ .buf = ds, .off = @intCast(L.down_proj.s_off), .len = H * 4 } });
            } else {
                try addDfVerbatim(allocator, &plan, &owned_src_names, std.fmt.bufPrint(&nb, "dflash2.layers.{d}.self_attn.q_proj.weight", .{li}) catch unreachable, std.fmt.bufPrint(&sb, "layers.{d}.self_attn.q_proj.weight", .{li}) catch unreachable, &.{ Q, H }, Q * H * 2);
                try addDfVerbatim(allocator, &plan, &owned_src_names, std.fmt.bufPrint(&nb, "dflash2.layers.{d}.self_attn.k_proj.weight", .{li}) catch unreachable, std.fmt.bufPrint(&sb, "layers.{d}.self_attn.k_proj.weight", .{li}) catch unreachable, &.{ KV, H }, KV * H * 2);
                try addDfVerbatim(allocator, &plan, &owned_src_names, std.fmt.bufPrint(&nb, "dflash2.layers.{d}.self_attn.v_proj.weight", .{li}) catch unreachable, std.fmt.bufPrint(&sb, "layers.{d}.self_attn.v_proj.weight", .{li}) catch unreachable, &.{ KV, H }, KV * H * 2);
                try addDfVerbatim(allocator, &plan, &owned_src_names, std.fmt.bufPrint(&nb, "dflash2.layers.{d}.self_attn.o_proj.weight", .{li}) catch unreachable, std.fmt.bufPrint(&sb, "layers.{d}.self_attn.o_proj.weight", .{li}) catch unreachable, &.{ H, Q }, H * Q * 2);
                try addDfVerbatim(allocator, &plan, &owned_src_names, std.fmt.bufPrint(&nb, "dflash2.layers.{d}.mlp.gate_proj.weight", .{li}) catch unreachable, std.fmt.bufPrint(&sb, "layers.{d}.mlp.gate_proj.weight", .{li}) catch unreachable, &.{ I, H }, I * H * 2);
                try addDfVerbatim(allocator, &plan, &owned_src_names, std.fmt.bufPrint(&nb, "dflash2.layers.{d}.mlp.up_proj.weight", .{li}) catch unreachable, std.fmt.bufPrint(&sb, "layers.{d}.mlp.up_proj.weight", .{li}) catch unreachable, &.{ I, H }, I * H * 2);
                try addDfVerbatim(allocator, &plan, &owned_src_names, std.fmt.bufPrint(&nb, "dflash2.layers.{d}.mlp.down_proj.weight", .{li}) catch unreachable, std.fmt.bufPrint(&sb, "layers.{d}.mlp.down_proj.weight", .{li}) catch unreachable, &.{ H, I }, H * I * 2);
            }
        }
    }

    // Assign 256B-aligned offsets for all planned tensors
    const table_bytes: u64 = @as(u64, plan.items.len) * rfrt_io.IK2_ENTRY_BYTES;
    const data_offset: u64 = try rfrt_io.alignUp256(rfrt_io.IK2_HEADER_BYTES + table_bytes);
    var cur_off: u64 = data_offset;
    for (plan.items) |*item| {
        cur_off = try rfrt_io.alignUp256(cur_off);
        item.entry.data_offset = cur_off;
        cur_off += item.entry.byte_len;
    }
    const payload_end: u64 = try rfrt_io.alignUp256(cur_off);
    const file_size: u64 = payload_end + rfrt_io.IK2_TRAILER_BYTES;

    var flags: u32 = rfrt_io.FLAG_IK2_HYBRID_NATIVE_QUANT | rfrt_io.FLAG_IK2_PAYLOAD_ALIGN_256;
    switch (opts.quant_mode) {
        .hint8_pc => flags |= rfrt_io.FLAG_IK2_HINT8_PC,
        .hint8_b256 => flags |= rfrt_io.FLAG_IK2_HINT8_B256,
        .bf16 => {},
    }
    if (has_vision) flags |= rfrt_io.FLAG_IK2_HAS_VISION;
    if (quant_vision) flags |= rfrt_io.FLAG_IK2_VISION_HINT8;
    if (has_dspark) flags |= rfrt_io.FLAG_IK2_HAS_DSPARK;
    if (quant_dspark) flags |= rfrt_io.FLAG_IK2_DSPARK_HINT8;
    if (has_dflash2) flags |= rfrt_io.FLAG_IK2_HAS_DFLASH2;
    if (quant_dflash2) flags |= rfrt_io.FLAG_IK2_DFLASH2_HINT8;
    if (quant_embed_a8) flags |= rfrt_io.FLAG_IK2_EMBED_A8G64;

    var raw_hdr: [rfrt_io.IK2_HEADER_BYTES]u8 = undefined;
    rfrt_io.encodeHeaderAndMeta(
        &cfg,
        if (df_cfg) |*d| d else null,
        flags,
        hint8_mod.HINT8_SEED,
        plan.items.len,
        data_offset,
        file_size,
        &raw_hdr,
    );

    const raw_table = try allocator.alloc(u8, @intCast(table_bytes));
    defer allocator.free(raw_table);
    for (plan.items, 0..) |*item, i| {
        const slot: *[rfrt_io.IK2_ENTRY_BYTES]u8 = @ptrCast(raw_table[i * rfrt_io.IK2_ENTRY_BYTES ..][0..rfrt_io.IK2_ENTRY_BYTES]);
        item.entry.encode(slot);
    }

    var hasher = Sha256.init(.{});
    hasher.update(&raw_hdr);
    hasher.update(raw_table);
    var digest: [32]u8 = undefined;
    hasher.final(&digest);

    // Ensure parent directory exists if out_path has a directory component
    if (std.fs.path.dirname(out_path)) |parent| {
        if (parent.len > 0) {
            dir.createDirPath(io, parent) catch {};
        }
    }

    var out_file = try dir.createFile(io, out_path, .{ .truncate = true });
    defer out_file.close(io);

    try rfrt_io.writeExactAt(&out_file, io, 0, &raw_hdr);
    try rfrt_io.writeExactAt(&out_file, io, rfrt_io.IK2_HEADER_BYTES, raw_table);

    const zero_pad: [256]u8 = @splat(0);
    var written_end: u64 = rfrt_io.IK2_HEADER_BYTES + table_bytes;
    for (plan.items) |*item| {
        if (item.entry.data_offset > written_end) {
            const pad_len: usize = @intCast(item.entry.data_offset - written_end);
            std.debug.assert(pad_len <= zero_pad.len);
            try rfrt_io.writeExactAt(&out_file, io, written_end, zero_pad[0..pad_len]);
        }
        const payload: []const u8 = switch (item.src) {
            .inline_bytes => |b| b,
            .main_shard_verbatim => |tname| try sharded.tensorBytes(tname),
            .mtp_verbatim => |tname| try mtp_sf.?.tensorBytes(tname),
            .dflash2_verbatim => |tname| try df_sf.?.tensorBytes(tname),
            .buf_slice => |bs| bs.buf[bs.off .. bs.off + bs.len],
        };
        if (payload.len != item.entry.byte_len) return error.TensorShapeMismatch;
        try rfrt_io.writeExactAt(&out_file, io, item.entry.data_offset, payload);
        written_end = item.entry.data_offset + item.entry.byte_len;

        // Release clean file-backed mmap pages for large verbatim source tensors as we stream them out
        if (item.src == .main_shard_verbatim and item.entry.byte_len >= 4 * 1024 * 1024) {
            if (sharded.locateTensor(item.src.main_shard_verbatim)) |loc| {
                if (sharded.shards[loc.shard_idx].mmapSlice()) |mapped| {
                    hint8_mod.adviseDontNeedRange(mapped, loc.file_offset, loc.file_offset + loc.byte_len);
                }
            } else |_| {}
        }
    }
    if (payload_end > written_end) {
        const pad_len: usize = @intCast(payload_end - written_end);
        std.debug.assert(pad_len <= zero_pad.len);
        try rfrt_io.writeExactAt(&out_file, io, written_end, zero_pad[0..pad_len]);
    }
    try rfrt_io.writeExactAt(&out_file, io, payload_end, &digest);

    const elapsed_ms = @as(f64, @floatFromInt(monotonicNs() -| t0)) / 1e6;
    if (opts.log_progress) {
        std.debug.print(
            "Wrote self-contained Inkling-2 RFRT v1 ({s}) to {s}: {d:.2} GiB ({d} tensors, embed_a8g64={}, vision={}/{}, dspark={}/{}, dflash2={}/{}, {d:.0} ms)\n",
            .{
                opts.quant_mode.name(),
                out_path,
                @as(f64, @floatFromInt(file_size)) / (1024.0 * 1024.0 * 1024.0),
                plan.items.len,
                quant_embed_a8,
                has_vision,
                quant_vision,
                has_dspark,
                quant_dspark,
                has_dflash2,
                quant_dflash2,
                elapsed_ms,
            },
        );
    }

    return .{
        .total_tensors = plan.items.len,
        .file_size = file_size,
        .quant_mode = opts.quant_mode,
        .embed_a8g64 = quant_embed_a8,
        .has_vision = has_vision,
        .vision_hint8 = quant_vision,
        .has_dspark = has_dspark,
        .dspark_hint8 = quant_dspark,
        .has_dflash2 = has_dflash2,
        .dflash2_hint8 = quant_dflash2,
        .sha256 = digest,
        .elapsed_ms = elapsed_ms,
    };
}

test "inkling2_embed_a8g64: BF16 -> Affine-U8-G64 quantization round-trip accuracy" {
    const cols: usize = 128;
    const rows: usize = 2;
    const groups: usize = cols / EMBED_A8G64_GROUP_SIZE;

    var src_u16: [rows * cols]u16 = undefined;
    // Row 0: varied signed values across two groups
    for (0..cols) |c| {
        const f: f32 = (@as(f32, @floatFromInt(@as(i32, @intCast(c)) - 64))) * 0.03125;
        src_u16[c] = core.Bf16.fromF32(f).bits;
    }
    // Row 1: constant zero group + negative constant group
    for (0..64) |c| src_u16[cols + c] = core.Bf16.fromF32(0.0).bits;
    for (64..128) |c| src_u16[cols + c] = core.Bf16.fromF32(-0.5).bits;

    var dst_w: [rows * cols]u8 = @splat(0);
    var dst_s: [rows * groups]u16 = @splat(0);
    var dst_b: [rows * groups]u16 = @splat(0);
    quantizeBf16RowsRangeToA8G64(&src_u16, 0, rows, cols, &dst_w, &dst_s, &dst_b);

    for (0..rows) |r| {
        for (0..cols) |c| {
            const g = c / EMBED_A8G64_GROUP_SIZE;
            const orig = (core.Bf16{ .bits = src_u16[r * cols + c] }).toF32();
            const s = (core.Bf16{ .bits = dst_s[r * groups + g] }).toF32();
            const b = (core.Bf16{ .bits = dst_b[r * groups + g] }).toF32();
            const recon = @as(f32, @floatFromInt(dst_w[r * cols + c])) * s + b;
            try std.testing.expectApproxEqAbs(orig, recon, s * 0.55 + 1e-3);
        }
    }
}
