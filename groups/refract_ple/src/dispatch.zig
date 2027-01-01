// SPDX-License-Identifier: Apache-2.0
//! Fail-closed `op_contract` runtime dispatcher for the `refract_ple` KGDAG kernel group.
//!
//! Dispatches `RefractPleEngramGatherCore` composed with `PlePreHashedRowIdsLoader` and
//! `PleDecodeNgramHint4F32Store` / `PleDecodeNgramHint4Bf16Store` through Quicksilver's
//! `op_contract`, comptime ABI slot derivation, and `PipelineCache` (`rt_jit == 0`).

const std = @import("std");
const qs = @import("quicksilver");
const fusion = @import("quickgroup_fusion");
const fusion_gen = @import("refract_ple_fusion_generated");
const graphs = @import("graphs.zig");

const op_contract = qs.op_contract;

pub const Route = enum(u8) { metal };

pub const DispatchError = qs.Error || op_contract.Error || error{
    OccupancyFloorFailed,
    InvalidShape,
};

pub const DispatchResult = struct {
    graph_name: []const u8,
    grid: [3]u32,
    tg: [3]u32,
    max_tg_threads: u32,
    simd_width: u32,
};

pub const BUNDLE_HINT4_F32: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.refract_ple_gather_hint4_f32_metal_fn,
    .msl_source = fusion_gen.refract_ple_gather_hint4_f32_metal_msl,
    .math_mode = fusion_gen.refract_ple_gather_hint4_f32_metal_math_mode,
};

pub const BUNDLE_HINT4_BF16: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.refract_ple_gather_hint4_bf16_metal_fn,
    .msl_source = fusion_gen.refract_ple_gather_hint4_bf16_metal_msl,
    .math_mode = fusion_gen.refract_ple_gather_hint4_bf16_metal_math_mode,
};

pub fn allServedBundles() []const qs.KernelBundle {
    return &.{ BUNDLE_HINT4_F32, BUNDLE_HINT4_BF16 };
}

pub const PleGatherArg = enum(u8) { table, params_u64, row_ids, out };

pub const PleGatherMeta = struct {
    seq_len: u32,
    n_heads: u32,
    head_dim: u32,
    table_u64_elems: u64,
};

pub const PleGatherDims = struct {
    total_rows: u32,
    grid_x: u32,
};

fn roArg(comptime rank: op_contract.Rank, comptime dtypes: op_contract.DTypeSet, comptime extent: op_contract.Extent) op_contract.ArgContract(Route) {
    return .{
        .role = .buffer_ro,
        .required = true,
        .rank = rank,
        .dtypes = dtypes,
        .dtype_as = null,
        .layout = .init(.{ .metal = .row_contiguous }),
        .extent = extent,
        .in_place_with = null,
    };
}

fn woArg(comptime rank: op_contract.Rank, comptime dtypes: op_contract.DTypeSet) op_contract.ArgContract(Route) {
    return .{
        .role = .buffer_wo,
        .required = true,
        .rank = rank,
        .dtypes = dtypes,
        .dtype_as = null,
        .layout = .init(.{ .metal = .row_contiguous }),
        .extent = .exact,
        .in_place_with = null,
    };
}

fn validatePleGatherDims(
    facts: *const op_contract.Facts(PleGatherArg),
    meta: PleGatherMeta,
) op_contract.Error!op_contract.Need(PleGatherArg, PleGatherDims) {
    if (meta.seq_len == 0 or meta.n_heads == 0 or meta.n_heads > graphs.MAX_PLE_HEADS) {
        return error.InvalidShape;
    }
    if (meta.head_dim == 0 or meta.head_dim > graphs.NGRAM_HINT4_MAX_HEAD_DIM) {
        return error.InvalidShape;
    }
    if (meta.table_u64_elems == 0) return error.InvalidShape;

    const tf = facts.get(.table) orelse return error.InvalidShape;
    const pf = facts.get(.params_u64) orelse return error.InvalidShape;
    const rf = facts.get(.row_ids) orelse return error.InvalidShape;
    const of = facts.get(.out) orelse return error.InvalidShape;

    const t_len: u64 = @intCast(try op_contract.checkedPosDimU32(tf.shape[0]));
    if (t_len < meta.table_u64_elems) return error.InvalidShape;

    const p_len = try op_contract.checkedPosDimU32(pf.shape[0]);
    if (p_len != graphs.PARAMS_U64_LEN) return error.InvalidShape;

    const total_rows_u64 = try op_contract.checkedMulU64(meta.seq_len, meta.n_heads);
    const total_rows = std.math.cast(u32, total_rows_u64) orelse return error.InvalidShape;
    if (rf.ndim == 1) {
        if (@as(u64, @intCast(try op_contract.checkedPosDimU32(rf.shape[0]))) != total_rows_u64) {
            return error.InvalidShape;
        }
    } else if (rf.ndim == 2) {
        if (try op_contract.checkedPosDimU32(rf.shape[0]) != meta.seq_len or
            try op_contract.checkedPosDimU32(rf.shape[1]) != meta.n_heads)
        {
            return error.InvalidShape;
        }
    } else {
        return error.InvalidShape;
    }

    const out_elems = try op_contract.checkedMulU64(total_rows_u64, meta.head_dim);
    switch (of.ndim) {
        1 => {
            if (@as(u64, @intCast(try op_contract.checkedPosDimU32(of.shape[0]))) != out_elems) {
                return error.InvalidShape;
            }
        },
        2 => {
            const d0: u64 = try op_contract.checkedPosDimU32(of.shape[0]);
            const d1: u64 = try op_contract.checkedPosDimU32(of.shape[1]);
            if (d0 != meta.seq_len or d1 != @as(u64, meta.n_heads) * @as(u64, meta.head_dim)) {
                return error.InvalidShape;
            }
        },
        3 => {
            if (try op_contract.checkedPosDimU32(of.shape[0]) != meta.seq_len or
                try op_contract.checkedPosDimU32(of.shape[1]) != meta.n_heads or
                try op_contract.checkedPosDimU32(of.shape[2]) != meta.head_dim)
            {
                return error.InvalidShape;
            }
        },
        else => return error.InvalidShape,
    }

    if (!op_contract.isByteOffsetAligned(rf, 4)) return error.InvalidShape;
    if (!op_contract.isByteOffsetAligned(of, of.dtype.byteSize())) return error.InvalidShape;

    return .{
        .dims = .{
            .total_rows = total_rows,
            .grid_x = (total_rows + 3) / 4,
        },
        .elems = .init(.{
            .table = meta.table_u64_elems,
            .params_u64 = graphs.PARAMS_U64_LEN,
            .row_ids = total_rows_u64,
            .out = out_elems,
        }),
    };
}

pub const PLE_GATHER_HINT4_F32_CONTRACT: op_contract.OpContract(PleGatherArg, Route, PleGatherMeta, PleGatherDims) = .{
    .args = .init(.{
        .table = roArg(op_contract.Rank.exact(1), op_contract.DTypeSet.only(.uint64), .at_least),
        .params_u64 = roArg(op_contract.Rank.exact(1), op_contract.DTypeSet.only(.uint64), .exact),
        .row_ids = roArg(op_contract.Rank.range(1, 2), op_contract.DTypeSet.only(.uint32), .exact),
        .out = woArg(op_contract.Rank.range(1, 3), op_contract.DTypeSet.only(.float32)),
    }),
    .kernels = .init(.{ .metal = &.{BUNDLE_HINT4_F32.fn_name_z} }),
    .dims = validatePleGatherDims,
};

pub const PLE_GATHER_HINT4_BF16_CONTRACT: op_contract.OpContract(PleGatherArg, Route, PleGatherMeta, PleGatherDims) = .{
    .args = .init(.{
        .table = roArg(op_contract.Rank.exact(1), op_contract.DTypeSet.only(.uint64), .at_least),
        .params_u64 = roArg(op_contract.Rank.exact(1), op_contract.DTypeSet.only(.uint64), .exact),
        .row_ids = roArg(op_contract.Rank.range(1, 2), op_contract.DTypeSet.only(.uint32), .exact),
        .out = woArg(op_contract.Rank.range(1, 3), op_contract.DTypeSet.only(.bfloat16)),
    }),
    .kernels = .init(.{ .metal = &.{BUNDLE_HINT4_BF16.fn_name_z} }),
    .dims = validatePleGatherDims,
};

pub const PleGatherHint4Spec = struct {
    table: qs.Tensor,
    row_ids: qs.Tensor,
    out: qs.Tensor,
    w_offs: []const u64,
    seq_len: u32,
    n_heads: u32,
    head_dim: u32,
    table_u64_elems: u64,
};

fn bufSlot(comptime root: fusion.tree.Root, comptime name: []const u8) u32 {
    return comptime blk: {
        @setEvalBranchQuota(200_000);
        const abi = fusion.params.deriveRootAbiLayout(root, .metal);
        for (abi.buffers) |b| {
            if (std.mem.eql(u8, b.name, name)) break :blk b.index;
        }
        @compileError("refract_ple graph missing buffer slot '" ++ name ++ "'");
    };
}

comptime {
    const r_f32 = graphs.graph_refract_ple_gather_hint4_f32.single;
    const r_bf16 = graphs.graph_refract_ple_gather_hint4_bf16.single;
    for ([_][]const u8{ "table", "params_u64", "row_ids", "out" }) |nm| {
        if (bufSlot(r_f32, nm) != bufSlot(r_bf16, nm)) {
            @compileError("refract_ple f32/bf16 buffer slot mismatch: " ++ nm);
        }
    }
}

fn encodeImpl(
    comptime root: fusion.tree.Root,
    comptime contract: *const op_contract.OpContract(PleGatherArg, Route, PleGatherMeta, PleGatherDims),
    comptime bundle: qs.KernelBundle,
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: PleGatherHint4Spec,
) DispatchError!DispatchResult {
    if (spec.n_heads == 0 or spec.n_heads > graphs.MAX_PLE_HEADS or spec.w_offs.len < spec.n_heads) {
        return error.InvalidShape;
    }

    var params_arr: [graphs.PARAMS_U64_LEN]u64 = @splat(0);
    params_arr[0] = spec.seq_len;
    params_arr[1] = spec.n_heads;
    params_arr[2] = spec.head_dim;
    params_arr[3] = graphs.NGRAM_HINT4_ROW_BYTES;
    for (0..spec.n_heads) |h| {
        params_arr[4 + h] = spec.w_offs[h];
    }
    const params_tensor = try qs.Tensor.initInline(&params_arr, &.{@intCast(graphs.PARAMS_U64_LEN)}, .uint64);

    const facts: op_contract.Facts(PleGatherArg) = .init(.{
        .table = spec.table.facts(),
        .params_u64 = params_tensor.facts(),
        .row_ids = spec.row_ids.facts(),
        .out = spec.out.facts(),
    });
    const val = try op_contract.validate(contract, .metal, &facts, .{
        .seq_len = spec.seq_len,
        .n_heads = spec.n_heads,
        .head_dim = spec.head_dim,
        .table_u64_elems = spec.table_u64_elems,
    });

    const pso = try cache.getOrCompileBundle(dev, bundle);
    if (pso.simd_width != 32 or pso.max_tg_threads < graphs.TG_THREADS) {
        return error.OccupancyFloorFailed;
    }

    const ticket = val.ticket();
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(spec.table, comptime bufSlot(root, "table"));
    try enc.setTensorReadOnly(params_tensor, comptime bufSlot(root, "params_u64"));
    try enc.setTensorReadOnly(spec.row_ids, comptime bufSlot(root, "row_ids"));
    try enc.setTensor(spec.out, comptime bufSlot(root, "out"));

    const grid: [3]u32 = .{ val.dims.grid_x, 1, 1 };
    const tg: [3]u32 = .{ graphs.TG_THREADS, 1, 1 };
    try enc.launchThreadgroups(ticket, grid, tg);
    return .{
        .graph_name = root.id(),
        .grid = grid,
        .tg = tg,
        .max_tg_threads = pso.max_tg_threads,
        .simd_width = pso.simd_width,
    };
}

pub fn encodePleGatherHint4F32(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: PleGatherHint4Spec,
) DispatchError!DispatchResult {
    return encodeImpl(
        graphs.graph_refract_ple_gather_hint4_f32.single,
        &PLE_GATHER_HINT4_F32_CONTRACT,
        BUNDLE_HINT4_F32,
        dev,
        cache,
        enc,
        spec,
    );
}

pub fn encodePleGatherHint4Bf16(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: PleGatherHint4Spec,
) DispatchError!DispatchResult {
    return encodeImpl(
        graphs.graph_refract_ple_gather_hint4_bf16.single,
        &PLE_GATHER_HINT4_BF16_CONTRACT,
        BUNDLE_HINT4_BF16,
        dev,
        cache,
        enc,
        spec,
    );
}
