// SPDX-License-Identifier: Apache-2.0
//! Build-time Metal 4.0 AOT compiler for upstream `davidtai/turbonax` composable KGDAG
//! kernel groups (`nax_int8`, `dense_int8`, `hc`, `gdn`, `qsa`, `quant`) and Refract's
//! composable `refract_ple` KGDAG kernel group (`RefractPleEngramGatherCore`).
//!
//! Consumes the verbatim `qs.KernelBundle` shaders emitted by `turbonax-fusion-gen` and
//! `refract-ple-fusion-gen`, compiles every unique shader in parallel with
//! `xcrun --sdk macosx metal` using each bundle's authoritative `math_mode`, links them
//! into one `turbonax_fused.metallib` via `xcrun --sdk macosx metallib`, and emits
//! `turbonax_manifest.zig` (including exact `(source_sha256, math_mode)` precompiled
//! entries so `qs.Device.registerPrecompiledLibrary` achieves `rt_jit == 0`).
//!
//! CLI:
//!   turbonax-metallib-gen <out_dir> <metal_std> <metal_min_flag>

const std = @import("std");
const qs = @import("quicksilver");
const turbonax_nax_int8 = @import("turbonax_nax_int8");
const turbonax_dense_int8 = @import("turbonax_dense_int8");
const turbonax_hc = @import("turbonax_hc");
const turbonax_gdn = @import("turbonax_gdn");
const turbonax_qsa = @import("turbonax_qsa");
const turbonax_quant = @import("turbonax_quant");
const turbonax_fusion_gen = @import("turbonax_fusion_generated");
const refract_ple = @import("refract_ple");

const CompileUnit = struct {
    fn_name: [:0]const u8,
    source: []const u8,
    math_mode: qs.types.MathMode,
    sha256: [32]u8,
};

fn addBundle(
    allocator: std.mem.Allocator,
    units: *std.ArrayList(CompileUnit),
    bundle: qs.KernelBundle,
) !void {
    const src = bundle.msl_source orelse return;
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(src, &digest, .{});
    for (units.items) |existing| {
        if (std.mem.eql(u8, existing.fn_name, bundle.fn_name_z)) {
            return;
        }
    }
    try units.append(allocator, .{
        .fn_name = bundle.fn_name_z,
        .source = src,
        .math_mode = bundle.math_mode,
        .sha256 = digest,
    });
}

fn fusionGenBundle(comptime id: []const u8) qs.KernelBundle {
    return .{
        .fn_name_z = @field(turbonax_fusion_gen, id ++ "_metal_fn"),
        .msl_source = @field(turbonax_fusion_gen, id ++ "_metal_msl"),
        .math_mode = @field(turbonax_fusion_gen, id ++ "_metal_math_mode"),
    };
}

fn collectAllKernelGroupBundles(allocator: std.mem.Allocator) !std.ArrayList(CompileUnit) {
    var units: std.ArrayList(CompileUnit) = .empty;
    errdefer units.deinit(allocator);

    // ── 1. `turbonax_nax_int8` KGDAG kernel group ──────────────────────────────
    const hint_formats = [_]turbonax_nax_int8.HintPromptFormat{
        .hint2v2_g8m5,
        .hint3v2_s16d16,
        .hint4v2_s16d16,
        .hint5v2_s16d16,
        .hint6v2_s16d16,
    };
    for (hint_formats) |fmt| {
        try addBundle(allocator, &units, try turbonax_nax_int8.hint4v2UnpackBundle(fmt));
    }
    for (turbonax_nax_int8.allServedHintGemvBundles()) |bundle| {
        try addBundle(allocator, &units, bundle);
    }
    for (turbonax_nax_int8.moeUnifiedAllServedBundles()) |bundle| {
        try addBundle(allocator, &units, bundle);
    }
    for (hint_formats) |fmt| {
        for (turbonax_nax_int8.hintPromptBundles(fmt)) |bundle| {
            try addBundle(allocator, &units, bundle);
        }
    }
    try addBundle(allocator, &units, turbonax_nax_int8.moe_coop_b256.COOP_STAGE1_BUNDLE);
    try addBundle(allocator, &units, turbonax_nax_int8.moe_coop_b256.COOP_STAGE1_SPLITW_BUNDLE);
    try addBundle(allocator, &units, turbonax_nax_int8.moe_coop_b256.COOP_STAGE2_BM32_BUNDLE);
    try addBundle(allocator, &units, turbonax_nax_int8.moe_coop_b256.COOP_STAGE2_BM64_BUNDLE);
    for (turbonax_nax_int8.allServedHintV2Q2Bundles()) |bundle| {
        try addBundle(allocator, &units, bundle);
    }
    for (turbonax_nax_int8.dispatch.allServedBundles()) |bundle| {
        try addBundle(allocator, &units, bundle);
    }

    // ── 2. `turbonax_dense_int8` KGDAG kernel group (NAX INT8/BF16 prefill GEMM) ─
    for (turbonax_dense_int8.rf_dispatch.GEMM_MODE01_TABLE) |row| {
        try addBundle(allocator, &units, row.bundle);
    }
    for ([_]u32{ 1, 2, 4, 8, 16, 32 }) |bm| {
        if (turbonax_dense_int8.narrow_rf_dispatch.lookupBundle(bm)) |bundle| {
            try addBundle(allocator, &units, bundle);
        }
    }

    // ── 3. `turbonax_hc` KGDAG kernel group (PLE HC Layer-2 + Unified HC L1/L2) ─
    try addBundle(allocator, &units, turbonax_hc.pleGateNormJoinedBundle());
    try addBundle(allocator, &units, turbonax_hc.pleDilatedConvAddBundle(false));
    try addBundle(allocator, &units, turbonax_hc.pleDilatedConvAddBundle(true));
    try addBundle(allocator, &units, turbonax_hc.pleGateNormConvAddV2Bundle(false));
    try addBundle(allocator, &units, turbonax_hc.pleGateNormConvAddV2Bundle(true));
    inline for (turbonax_hc.unified_graphs.GRAPHS) |entry| {
        try addBundle(allocator, &units, fusionGenBundle(entry.graph.single.id()));
    }

    // ── 4. `turbonax_gdn` KGDAG kernel group ────────────────────────────────────
    for (turbonax_gdn.gdnUnifiedAllServedBundles()) |bundle| {
        try addBundle(allocator, &units, bundle);
    }
    for (turbonax_gdn.rotAndAbAllServedBundles()) |bundle| {
        try addBundle(allocator, &units, bundle);
    }
    for (turbonax_gdn.gdnPoolAllServedBundles()) |bundle| {
        try addBundle(allocator, &units, bundle);
    }
    for (turbonax_gdn.gdnLazyVerifyAllServedBundles()) |bundle| {
        try addBundle(allocator, &units, bundle);
    }

    // ── 5. `turbonax_qsa` KGDAG kernel group ────────────────────────────────────
    for (turbonax_qsa.qsa_unified.MERGE_GATE_BUNDLES) |bundle| {
        try addBundle(allocator, &units, bundle);
    }
    for (turbonax_qsa.qsa_unified.GATE_EPI_BUNDLES) |bundle| {
        try addBundle(allocator, &units, bundle);
    }
    for (turbonax_qsa.qsa_unified.DENSE_SDPA_CHAINS_BUNDLES) |bundle| {
        try addBundle(allocator, &units, bundle);
    }
    for (turbonax_qsa.qsa_unified.DENSE_SDPA_COMBINE_BUNDLES) |bundle| {
        try addBundle(allocator, &units, bundle);
    }
    try addBundle(allocator, &units, turbonax_qsa.qsa_unified.POOL_K_TAIL_BUNDLE);
    try addBundle(allocator, &units, turbonax_qsa.qsa_unified.POOL_K_TAIL_DYN_BUNDLE);
    try addBundle(allocator, &units, turbonax_qsa.qsa_unified.PREP_DIRECT_KV_KRAW_IDXQ_BUNDLE);
    try addBundle(allocator, &units, turbonax_qsa.qkNormRope256Bundle());
    try addBundle(allocator, &units, turbonax_qsa.prep.PREP_IDX_Q_BUNDLE);
    try addBundle(allocator, &units, turbonax_qsa.verify_score_decode.SCORE_DECODE_BUNDLE);
    try addBundle(allocator, &units, turbonax_qsa.verify_score_decode.SCORE_DECODE_EXTRA_BUNDLE);

    // ── 6. `turbonax_quant` KGDAG kernel group (FWHT H=256 + Block-256 INT8) ───
    _ = turbonax_quant;
    const quant_ids = [_][]const u8{
        "quant_hint8_rot_bf16",
        "quant_hint8_rot_f16",
        "quant_hint8_rot_f32",
        "quant_hint8_rot_generic_bf16",
        "quant_hint8_rot_generic_f16",
        "quant_hint8_rot_generic_f32",
        "quant_b256_k2048_bf16",
        "quant_b256_k1024_bf16",
        "quant_b256_fast_bf16",
        "quant_b256_generic_bf16",
        "quant_moe_rot256_fast2_bf16",
        "quant_smallm_b256_generic_bf16",
        "quant_smallm_rf_bf16",
    };
    inline for (quant_ids) |qid| {
        try addBundle(allocator, &units, fusionGenBundle(qid));
    }

    // ── 7. `refract_ple` KGDAG kernel group (NGRAM-HINT4 zero-copy PLE gather) ─
    for (refract_ple.allServedBundles()) |bundle| {
        try addBundle(allocator, &units, bundle);
    }

    return units;
}

fn compileOneAir(
    allocator: std.mem.Allocator,
    io: std.Io,
    tmp_dir: []const u8,
    metal_std_flag: []const u8,
    metal_min_flag: []const u8,
    idx: usize,
    unit: CompileUnit,
) ![]u8 {
    const msl_path = try std.fmt.allocPrint(allocator, "{s}/tnx_{d:0>4}.metal", .{ tmp_dir, idx });
    defer allocator.free(msl_path);
    const air_path = try std.fmt.allocPrint(allocator, "{s}/tnx_{d:0>4}.air", .{ tmp_dir, idx });
    errdefer allocator.free(air_path);

    const cwd = std.Io.Dir.cwd();
    try cwd.writeFile(io, .{ .sub_path = msl_path, .data = unit.source });

    const co = qs.math_mode.metalCompileOptions(unit.math_mode, .metal4_0);
    var argv: std.ArrayList([]const u8) = .empty;
    defer argv.deinit(allocator);
    try argv.appendSlice(allocator, &.{
        "xcrun",
        "--sdk",
        "macosx",
        "metal",
        metal_std_flag,
        metal_min_flag,
        "-O2",
    });
    for (co.cli_flags) |flag| {
        try argv.append(allocator, flag);
    }
    try argv.appendSlice(allocator, &.{ "-c", msl_path, "-o", air_path });

    const res = try std.process.run(allocator, io, .{ .argv = argv.items });
    defer allocator.free(res.stdout);
    defer allocator.free(res.stderr);
    if (res.term != .exited or res.term.exited != 0) {
        std.debug.print(
            "turbonax-metallib-gen: metal compile failed for unit {d} (fn={s}, mode={s}):\n{s}\n",
            .{ idx, unit.fn_name, unit.math_mode.name(), res.stderr },
        );
        return error.MetalCompileFailed;
    }
    return air_path;
}

const WorkerCtx = struct {
    allocator: std.mem.Allocator,
    io: std.Io,
    tmp_dir: []const u8,
    metal_std_flag: []const u8,
    metal_min_flag: []const u8,
    units: []const CompileUnit,
    air_paths: []?[]u8,
    next_idx: std.atomic.Value(usize),
    failed: std.atomic.Value(u8),

    fn run(self: *WorkerCtx) void {
        while (self.failed.load(.acquire) == 0) {
            const i = self.next_idx.fetchAdd(1, .monotonic);
            if (i >= self.units.len) break;
            const air = compileOneAir(
                self.allocator,
                self.io,
                self.tmp_dir,
                self.metal_std_flag,
                self.metal_min_flag,
                i,
                self.units[i],
            ) catch {
                self.failed.store(1, .release);
                return;
            };
            self.air_paths[i] = air;
        }
    }
};

pub fn main(init: std.process.Init) !void {
    const allocator = init.gpa;
    const io = init.io;
    const args = try init.minimal.args.toSlice(allocator);
    defer allocator.free(args);

    if (args.len != 4) {
        std.debug.print("usage: turbonax-metallib-gen <out_dir> <metal_std> <metal_min_flag>\n", .{});
        return error.InvalidArguments;
    }
    const out_dir = args[1];
    const metal_std = args[2];
    const metal_min_flag = args[3];
    const metal_std_flag = try std.fmt.allocPrint(allocator, "-std={s}", .{metal_std});
    defer allocator.free(metal_std_flag);

    const cwd = std.Io.Dir.cwd();
    try cwd.createDirPath(io, out_dir);

    const tmp_dir = try std.fs.path.join(allocator, &.{ out_dir, "air_tmp" });
    defer allocator.free(tmp_dir);
    try cwd.createDirPath(io, tmp_dir);

    var units = try collectAllKernelGroupBundles(allocator);
    defer units.deinit(allocator);
    if (units.items.len == 0) return error.NoUpstreamBundles;

    const air_paths = try allocator.alloc(?[]u8, units.items.len);
    defer {
        for (air_paths) |p_opt| if (p_opt) |p| allocator.free(p);
        allocator.free(air_paths);
    }
    @memset(air_paths, null);

    const cpu_count = std.Thread.getCpuCount() catch 4;
    const n_workers = @min(@max(cpu_count, 1), @min(units.items.len, 8));
    var wctx: WorkerCtx = .{
        .allocator = allocator,
        .io = io,
        .tmp_dir = tmp_dir,
        .metal_std_flag = metal_std_flag,
        .metal_min_flag = metal_min_flag,
        .units = units.items,
        .air_paths = air_paths,
        .next_idx = .init(0),
        .failed = .init(0),
    };

    var threads: [8]?std.Thread = @splat(null);
    for (0..n_workers) |t| {
        threads[t] = try std.Thread.spawn(.{}, WorkerCtx.run, .{&wctx});
    }
    for (0..n_workers) |t| {
        if (threads[t]) |th| th.join();
    }
    if (wctx.failed.load(.acquire) != 0) return error.MetalCompileFailed;

    const metallib_path = try std.fs.path.join(allocator, &.{ out_dir, "turbonax_fused.metallib" });
    defer allocator.free(metallib_path);

    var link_argv: std.ArrayList([]const u8) = .empty;
    defer link_argv.deinit(allocator);
    try link_argv.appendSlice(allocator, &.{ "xcrun", "--sdk", "macosx", "metallib" });
    for (air_paths) |p_opt| {
        try link_argv.append(allocator, p_opt.?);
    }
    try link_argv.appendSlice(allocator, &.{ "-o", metallib_path });

    const link_res = try std.process.run(allocator, io, .{ .argv = link_argv.items });
    defer allocator.free(link_res.stdout);
    defer allocator.free(link_res.stderr);
    if (link_res.term != .exited or link_res.term.exited != 0) {
        std.debug.print("turbonax-metallib-gen: metallib link failed:\n{s}\n", .{link_res.stderr});
        return error.MetallibLinkFailed;
    }

    var aw: std.Io.Writer.Allocating = .init(allocator);
    defer aw.deinit();
    const w = &aw.writer;
    try w.writeAll("// SPDX-License-Identifier: Apache-2.0\n");
    try w.writeAll("// AUTO-GENERATED by turbonax-metallib-gen from upstream davidtai/turbonax + refract_ple KGDAGs.\n");
    try w.writeAll("const qs = @import(\"quicksilver\");\n\n");
    try w.writeAll(
        "pub const PrecompiledSpec = struct {\n" ++
            "    source_sha256: [32]u8,\n" ++
            "    math_mode: qs.types.MathMode,\n" ++
            "};\n\n",
    );
    try w.print("pub const unit_count: usize = {d};\n", .{units.items.len});
    try w.print("pub const metal_std: []const u8 = \"{s}\";\n", .{metal_std});
    try w.writeAll("pub const fn_names = [_][:0]const u8{\n");
    for (units.items) |u| {
        try w.print("    \"{s}\",\n", .{u.fn_name});
    }
    try w.writeAll("};\n\n");
    try w.writeAll("pub const precompiled_specs = [_]PrecompiledSpec{\n");
    for (units.items) |u| {
        try w.writeAll("    .{ .source_sha256 = .{ ");
        for (u.sha256, 0..) |b, bi| {
            if (bi > 0) try w.writeAll(", ");
            try w.print("0x{x:0>2}", .{b});
        }
        try w.print(" }}, .math_mode = .{s} }},\n", .{@tagName(u.math_mode)});
    }
    try w.writeAll("};\n");

    const manifest_path = try std.fs.path.join(allocator, &.{ out_dir, "turbonax_manifest.zig" });
    defer allocator.free(manifest_path);
    try cwd.writeFile(io, .{ .sub_path = manifest_path, .data = aw.written() });
}
