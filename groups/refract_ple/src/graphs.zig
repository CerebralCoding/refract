// SPDX-License-Identifier: Apache-2.0
//! Composable Refract PLE N-Gram Gather KGDAG Catalog (`refract_ple`).
//!
//! Compiles via Quicksilver's `quickgroup_fusion` DAG compiler to Metal 4.0 shaders
//! (`mlx_safe` math mode) and links directly into `turbonax_fused.metallib`.

const std = @import("std");
const fusion = @import("quickgroup_fusion");
const c = fusion.contract;
const tree = fusion.tree;

pub const GraphEntry = struct {
    graph: tree.Graph,
    math_mode: []const u8 = "mlx_safe",
};

pub const MAX_PLE_HEADS: u32 = 16;
pub const NGRAM_HINT4_ROW_BYTES: u64 = 76;
pub const NGRAM_HINT4_MAX_HEAD_DIM: u32 = 128;
pub const PARAMS_U64_LEN: usize = 20;
pub const TG_THREADS: u32 = 128;

const ALL_DTYPES = [_]c.DType{ .float32, .bfloat16, .uint32, .uint64 };
const ALL_QUANTS = [_]c.QuantFormat{ .bf16, .fp16 };

const ALL_VT: c.ValueTypeSet = .{
    .dtypes = &ALL_DTYPES,
    .quants = &ALL_QUANTS,
};

const ALL_ADDR: c.AddrSpaceSet = .{
    .device_global = true,
    .constant = true,
    .threadgroup = false,
};

const ALL_DOMAINS: c.IndexDomainSet = .{
    .element = true,
    .row = true,
    .col = true,
    .block = true,
    .group = true,
    .tile = true,
    .flat_param = true,
    .indexed_list = true,
    .mask = false,
    .stencil_state = false,
};

const CONSTRAINTS_8: c.OperandConstraints = .{
    .allowed_value_types = ALL_VT,
    .allowed_addr_spaces = ALL_ADDR,
    .allowed_index_domains = ALL_DOMAINS,
    .max_buffers = 8,
};

const RATIO_1_1: c.WidthRatio = .{ .in_width = 1, .out_width = 1 };
const VT_F32: c.ValueType = .{ .dtype = .float32 };
const VT_BF16: c.ValueType = .{ .dtype = .bfloat16 };
const VT_U32: c.ValueType = .{ .dtype = .uint32 };
const VT_U64: c.ValueType = .{ .dtype = .uint64 };

const TILE_1D = [_]c.TileShape{
    .{ .m = 1, .n = 32, .k = 1 },
    .{ .m = 1, .n = 128, .k = 1 },
};

const METAL_ONLY_BACKEND: c.BackendImpls = .{
    .metal = .{ .entry_symbol = "qs_fusion_metal", .source_file = "fusion_metal.qk.hpp" },
    .cuda = null,
    .hip = null,
    .rdna4_hsa = null,
};

const CTX_COL_ONLY: c.ContextMask = .{
    .row_idx = false,
    .col_idx = true,
    .k_idx = false,
    .batch_idx = false,
    .group_idx = false,
    .lane_idx = false,
    .warp_idx = false,
    .row_len = false,
    .head_idx = false,
};

const CTX_FULL: c.ContextMask = .{
    .row_idx = true,
    .col_idx = true,
    .k_idx = false,
    .batch_idx = true,
    .group_idx = true,
    .lane_idx = true,
    .warp_idx = true,
    .row_len = true,
    .head_idx = true,
};

fn makeRefFn(comptime tag: []const u8) tree.CpuRefFn {
    return struct {
        fn run(ctx: *tree.CpuRefContext) anyerror!void {
            try ctx.record(tag);
        }
    }.run;
}

pub const node_ple_prehashed_row_ids_loader: tree.KernelNode = tree.KernelNode.init(
    "ple_prehashed_row_ids_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILE_1D,
        .type_pairs = &.{.{ .in = VT_U32, .out = VT_U32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "row_ids", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .indexed_list } }, .required = true },
        },
        .needs_context = CTX_COL_ONLY,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "PlePreHashedRowIdsLoader",
        .cpp_header = "refract_ple/ple_engram_gather.qkh.hpp",
    },
    makeRefFn("ple_prehashed_row_ids_loader"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

fn makePleStoreNode(comptime id: []const u8, comptime sym: []const u8, comptime out_vt: c.ValueType) tree.KernelNode {
    return tree.KernelNode.init(
        id,
        .{
            .role = .hook_epilogue,
            .in_arity = 1,
            .out_arity = 1,
            .granularity = .row_segment,
            .supported_tiles = &TILE_1D,
            .type_pairs = &.{.{ .in = VT_U32, .out = out_vt }},
            .width_ratio = RATIO_1_1,
            .output_transform = .none,
            .operands = &.{
                .{ .name = "out", .spec = .{ .buffer_wo = .{ .value_type = out_vt, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
            },
            .needs_context = CTX_COL_ONLY,
            .load_schedule = .default,
            .block_m = 1,
            .block_k = 1,
            .cpp_symbol = sym,
            .cpp_header = "refract_ple/ple_engram_gather.qkh.hpp",
        },
        makeRefFn(id),
        METAL_ONLY_BACKEND,
        null,
        null,
    );
}

pub const node_ple_decode_ngram_hint4_f32_store = makePleStoreNode(
    "ple_decode_ngram_hint4_f32_store",
    "PleDecodeNgramHint4F32Store",
    VT_F32,
);

pub const node_ple_decode_ngram_hint4_bf16_store = makePleStoreNode(
    "ple_decode_ngram_hint4_bf16_store",
    "PleDecodeNgramHint4Bf16Store",
    VT_BF16,
);

const PLE_ROOT_OPERANDS = [_]c.OperandDecl{
    .{ .name = "table", .spec = .{ .buffer_ro = .{ .value_type = VT_U64, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
    .{ .name = "params_u64", .spec = .{ .buffer_ro = .{ .value_type = VT_U64, .addr_space = .device_global, .index_domain = .flat_param } }, .required = true },
};

fn makePleGraph(
    comptime id: []const u8,
    comptime store_node: *const tree.KernelNode,
    comptime out_vt: c.ValueType,
) tree.Graph {
    return .{
        .single = .{
            .map = tree.MapCore.initMinimalMetal(
                id,
                .{
                    .role = .core_map,
                    .in_arity = 1,
                    .out_arity = 1,
                    .granularity = .row_segment,
                    .supported_tiles = &TILE_1D,
                    .type_pairs = &.{.{ .in = VT_U32, .out = VT_U32 }},
                    .width_ratio = RATIO_1_1,
                    .output_transform = .none,
                    .operands = &PLE_ROOT_OPERANDS,
                    .needs_context = c.ContextMask.empty,
                    .load_schedule = .default,
                    .block_m = 1,
                    .block_k = 1,
                    .cpp_symbol = "RefractPleEngramGatherCore",
                    .cpp_header = "refract_ple/ple_engram_gather.qkh.hpp",
                },
                CONSTRAINTS_8,
                0,
                makeRefFn("refract_ple_engram_gather_core"),
                METAL_ONLY_BACKEND,
                .{ .in = &node_ple_prehashed_row_ids_loader, .store = store_node },
                .{
                    .in = .{
                        .accepted_granularity = .row_segment,
                        .accepted_tiles = &TILE_1D,
                        .accepted_type_pairs = &.{.{ .in = VT_U32, .out = VT_U32 }},
                        .accepted_width_ratio = RATIO_1_1,
                        .accepted_transforms = c.TransformSet.only_none,
                        .available_context = CTX_FULL,
                        .operand_constraints = CONSTRAINTS_8,
                        .supports_load_before_prologue = false,
                    },
                    .store = .{
                        .accepted_granularity = .row_segment,
                        .accepted_tiles = &TILE_1D,
                        .accepted_type_pairs = &.{.{ .in = VT_U32, .out = out_vt }},
                        .accepted_width_ratio = RATIO_1_1,
                        .accepted_transforms = c.TransformSet.only_none,
                        .available_context = CTX_FULL,
                        .operand_constraints = CONSTRAINTS_8,
                        .supports_load_before_prologue = false,
                    },
                },
            ),
        },
    };
}

pub const graph_refract_ple_gather_hint4_f32 = makePleGraph(
    "refract_ple_gather_hint4_f32",
    &node_ple_decode_ngram_hint4_f32_store,
    VT_F32,
);

pub const graph_refract_ple_gather_hint4_bf16 = makePleGraph(
    "refract_ple_gather_hint4_bf16",
    &node_ple_decode_ngram_hint4_bf16_store,
    VT_BF16,
);

pub const GRAPHS = [_]GraphEntry{
    .{ .graph = graph_refract_ple_gather_hint4_f32, .math_mode = "mlx_safe" },
    .{ .graph = graph_refract_ple_gather_hint4_bf16, .math_mode = "mlx_safe" },
};
