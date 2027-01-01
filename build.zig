const std = @import("std");

fn addMacosSdkPaths(b: *std.Build, mod: *std.Build.Module, sdk_path: []const u8) void {
    mod.addSystemFrameworkPath(.{ .cwd_relative = b.pathJoin(&.{ sdk_path, "System/Library/Frameworks" }) });
    mod.addSystemIncludePath(.{ .cwd_relative = b.pathJoin(&.{ sdk_path, "usr/include" }) });
    mod.addLibraryPath(.{ .cwd_relative = b.pathJoin(&.{ sdk_path, "usr/lib" }) });
}

pub fn build(b: *std.Build) void {
    const min_supported_macos: std.SemanticVersion = .{ .major = 26, .minor = 0, .patch = 0 };
    const target = b.standardTargetOptions(.{
        .default_target = .{
            .os_version_min = .{ .semver = min_supported_macos },
        },
    });
    const optimize = b.standardOptimizeOption(.{});

    if (target.result.os.tag != .macos or target.result.cpu.arch != .aarch64) {
        @panic("Refract targets macOS arm64 (Apple Silicon) exclusively.");
    }

    const target_os_min = target.result.os.version_range.semver.min;
    if (target_os_min.order(min_supported_macos) == .lt) {
        @panic("Refract requires macOS 26.0+ (minimum deployment target >= 26.0).");
    }

    const macos_sdk_path = std.zig.system.darwin.getSdk(b.allocator, b.graph.io, &target.result) orelse
        @panic("macOS SDK not found via `xcrun --sdk macosx --show-sdk-path`.");

    const macos_min_ver = if (target_os_min.patch == 0)
        b.fmt("{d}.{d}", .{ target_os_min.major, target_os_min.minor })
    else
        b.fmt("{d}.{d}.{d}", .{ target_os_min.major, target_os_min.minor, target_os_min.patch });

    // MSL 4.0 emits AIR 2.8 targeting macOS 26.0+; MSL 4.1 emits AIR 2.9 requiring macOS 27.0+.
    const default_metal_std = if (target_os_min.major >= 27) "metal4.1" else "metal4.0";
    const metal_std = b.option(
        []const u8,
        "metal-std",
        "Metal Shading Language standard flag (default: metal4.0 for macOS 26.x, metal4.1 for macOS 27.0+)",
    ) orelse default_metal_std;

    // `air-lld` drops AIR 2.9 (MSL 4.1) objects if linked with `-mmacosx-version-min=26.0`;
    // ensure Metal compile/link min version is >= 27.0 when MSL 4.1 is explicitly selected.
    const metal_os_min: std.SemanticVersion = if (std.mem.eql(u8, metal_std, "metal4.1") and
        target_os_min.major < 27)
        .{ .major = 27, .minor = 0, .patch = 0 }
    else
        target_os_min;
    const metal_min_ver = if (metal_os_min.patch == 0)
        b.fmt("{d}.{d}", .{ metal_os_min.major, metal_os_min.minor })
    else
        b.fmt("{d}.{d}.{d}", .{ metal_os_min.major, metal_os_min.minor, metal_os_min.patch });
    const metal_min_flag = b.fmt("-mmacosx-version-min={s}", .{metal_min_ver});
    const objc_min_flag = b.fmt("-mmacosx-version-min={s}", .{macos_min_ver});

    const default_version: []const u8 = @import("build.zig.zon").version;
    const refract_version = b.option(
        []const u8,
        "version",
        "Override release version string (default: build.zig.zon version)",
    ) orelse default_version;
    const test_filter = b.option([]const u8, "test-filter", "Run only tests whose names contain this substring");

    const skip_qpk = b.option(
        bool,
        "skip-qpk",
        "Skip Quickpack (qpk) install and upstream turbonax kernel sync (default: false)",
    ) orelse false;

    // Ensure Quickpack (`qpk`) is installed and upstream `davidtai/turbonax` kernels are synced & verified.
    const qpk_sync = b.addSystemCommand(&.{ "sh", "scripts/ensure-qpk.sh" });
    qpk_sync.setCwd(b.path("."));
    qpk_sync.has_side_effects = true;
    const qpk_step = b.step(
        "qpk",
        "Install Quickpack (qpk) if missing and sync/verify upstream turbonax kernels",
    );
    qpk_step.dependOn(&qpk_sync.step);

    const turbonax_present = blk: {
        const has_tnx = if (b.root.root_dir.handle.openFile(b.graph.io, ".quickpack/kernels/turbonax/build.zig.zon", .{})) |f| blk_t: {
            f.close(b.graph.io);
            break :blk_t true;
        } else |_| false;
        const has_qs = if (b.root.root_dir.handle.openFile(b.graph.io, ".quickpack/libs/quicksilver/packages/groups/common/include/qs_kernel.h", .{})) |f| blk_q: {
            f.close(b.graph.io);
            break :blk_q true;
        } else |_| false;
        break :blk has_tnx and has_qs;
    };
    if (!turbonax_present) {
        const missing_msg =
            "Upstream TurboNAX kernels are not materialized at `.quickpack/kernels/turbonax` yet. " ++
            "Run `./scripts/ensure-qpk.sh` (or `zig build qpk`) first, then re-run `zig build`.";
        const fail_step = b.addFail(missing_msg);
        b.getInstallStep().dependOn(&fail_step.step);
        const test_fail_step = b.step("test", "Run core Tensor ABI and Apple Silicon Metal parity tests");
        test_fail_step.dependOn(&fail_step.step);
        return;
    }

    if (!skip_qpk) {
        b.getInstallStep().dependOn(&qpk_sync.step);
    }

    // Wire upstream `davidtai/turbonax` (fetched & verified via Quickpack) as a real Zig dependency.
    const turbonax_dep = b.lazyDependency("turbonax", .{
        .target = target,
        .optimize = optimize,
        .@"precompile-metal" = false,
    }) orelse return;
    const turbonax_nax_int8_mod = turbonax_dep.module("turbonax_nax_int8");
    const turbonax_dense_int8_mod = turbonax_dep.module("turbonax_dense_int8");
    const turbonax_qsa_mod = turbonax_dep.module("turbonax_qsa");
    const turbonax_gdn_mod = turbonax_dep.module("turbonax_gdn");
    const turbonax_hc_mod = turbonax_dep.module("turbonax_hc");
    const turbonax_quant_mod = turbonax_dep.module("turbonax_quant");
    const turbonax_pack_mod = turbonax_dep.module("turbonax_pack");
    const turbonax_dflash2_mod = turbonax_dep.module("turbonax_dflash2");
    const turbonax_nax_bf16_mod = turbonax_dep.module("turbonax_nax_bf16");
    const turbonax_gemm_gather_mod = turbonax_dep.module("turbonax_gemm_gather");
    const turbonax_attn_mod = turbonax_dep.module("turbonax_attn");
    const quicksilver_mod = turbonax_nax_int8_mod.import_table.get("quicksilver").?;
    const quickgroup_fusion_mod = turbonax_nax_int8_mod.import_table.get("quickgroup_fusion").?;
    const turbonax_fusion_gen_mod = turbonax_nax_int8_mod.import_table.get("turbonax_fusion_generated").?;

    // Build Refract's composable PLE N-Gram gather KGDAG kernel group (`groups/refract_ple/`)
    // via Quicksilver's `quickgroup_fusion` DAG compiler (zero hand-written `.metal` shaders).
    const refract_ple_graphs_mod = b.createModule(.{
        .root_source_file = b.path("groups/refract_ple/src/graphs.zig"),
        .target = target,
        .optimize = .debug,
        .imports = &.{
            .{ .name = "quickgroup_fusion", .module = quickgroup_fusion_mod },
        },
    });
    const refract_ple_fusion_gen_exe = b.addExecutable(.{
        .name = "refract-ple-fusion-gen",
        .root_module = b.createModule(.{
            .root_source_file = b.path("tools/refract_ple_fusion_gen.zig"),
            .target = target,
            .optimize = .debug,
            .imports = &.{
                .{ .name = "quickgroup_fusion", .module = quickgroup_fusion_mod },
                .{ .name = "refract_ple_graphs", .module = refract_ple_graphs_mod },
            },
        }),
    });
    const ple_gen_cmd = b.addRunArtifact(refract_ple_fusion_gen_exe);
    ple_gen_cmd.setName("refract-ple-fusion-gen");
    const ple_gen_dir = ple_gen_cmd.addOutputDirectoryArg("refract_ple_fusion_generated");
    ple_gen_cmd.addFileArg(b.path(".quickpack/libs/quicksilver/packages/groups/common/include/qs_kernel.h"));
    ple_gen_cmd.addFileArg(b.path(".quickpack/libs/quicksilver/packages/qs_nonfinite/qs_nonfinite.h"));
    ple_gen_cmd.addFileArg(b.path("groups/refract_ple/kernels/ple_engram_gather.qkh.hpp"));

    const refract_ple_fusion_gen_mod = b.createModule(.{
        .root_source_file = ple_gen_dir.path(b, "refract_ple_fusion_generated.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "quicksilver", .module = quicksilver_mod },
        },
    });
    const refract_ple_mod = b.createModule(.{
        .root_source_file = b.path("groups/refract_ple/src/root.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "quicksilver", .module = quicksilver_mod },
            .{ .name = "quickgroup_fusion", .module = quickgroup_fusion_mod },
            .{ .name = "refract_ple_fusion_generated", .module = refract_ple_fusion_gen_mod },
        },
    });

    // Compile upstream `davidtai/turbonax` kernel groups + `refract_ple` KGDAG shaders verbatim
    // into `turbonax_fused.metallib` using each bundle's exact math_mode and target MSL standard.
    const turbonax_metallib_gen_exe = b.addExecutable(.{
        .name = "turbonax-metallib-gen",
        .root_module = b.createModule(.{
            .root_source_file = b.path("tools/turbonax_metallib_gen.zig"),
            .target = target,
            .optimize = .debug,
            .imports = &.{
                .{ .name = "quicksilver", .module = quicksilver_mod },
                .{ .name = "turbonax_nax_int8", .module = turbonax_nax_int8_mod },
                .{ .name = "turbonax_dense_int8", .module = turbonax_dense_int8_mod },
                .{ .name = "turbonax_hc", .module = turbonax_hc_mod },
                .{ .name = "turbonax_gdn", .module = turbonax_gdn_mod },
                .{ .name = "turbonax_qsa", .module = turbonax_qsa_mod },
                .{ .name = "turbonax_quant", .module = turbonax_quant_mod },
                .{ .name = "turbonax_fusion_generated", .module = turbonax_fusion_gen_mod },
                .{ .name = "refract_ple", .module = refract_ple_mod },
            },
        }),
    });
    const turbonax_gen_cmd = b.addRunArtifact(turbonax_metallib_gen_exe);
    turbonax_gen_cmd.setName("turbonax-metallib-gen");
    const turbonax_gen_dir = turbonax_gen_cmd.addOutputDirectoryArg("turbonax_fused");
    turbonax_gen_cmd.addArg(metal_std);
    turbonax_gen_cmd.addArg(metal_min_flag);
    const turbonax_fused_metallib = turbonax_gen_dir.path(b, "turbonax_fused.metallib");
    const turbonax_manifest_mod = b.createModule(.{
        .root_source_file = turbonax_gen_dir.path(b, "turbonax_manifest.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "quicksilver", .module = quicksilver_mod },
        },
    });
    const install_turbonax_metallib = b.addInstallFile(turbonax_fused_metallib, "share/refract/turbonax_fused.metallib");
    b.getInstallStep().dependOn(&install_turbonax_metallib.step);

    // Compile kernels/probe.metal -> probe.air -> probe.metallib via Xcode Metal toolchain.
    const compile_air = b.addSystemCommand(&.{
        "xcrun",
        "--sdk",
        "macosx",
        "metal",
        b.fmt("-std={s}", .{metal_std}),
        metal_min_flag,
        "-O2",
        "-c",
    });
    compile_air.addFileArg(b.path("kernels/probe.metal"));
    compile_air.addArg("-o");
    const probe_air = compile_air.addOutputFileArg("probe.air");

    const link_metallib = b.addSystemCommand(&.{
        "xcrun",
        "--sdk",
        "macosx",
        "metal",
        metal_min_flag,
    });
    link_metallib.addFileArg(probe_air);
    link_metallib.addArg("-o");
    const probe_metallib = link_metallib.addOutputFileArg("probe.metallib");

    const install_metallib = b.addInstallFile(probe_metallib, "share/refract/probe.metallib");
    b.getInstallStep().dependOn(&install_metallib.step);

    // Compile kernels/photon_ops.metal -> photon_ops.air -> photon_ops.metallib via Xcode Metal toolchain.
    // Use -fno-fast-math so FP32 transcendental/reduction parity against the CPU oracle is strict.
    const compile_photon_air = b.addSystemCommand(&.{
        "xcrun",
        "--sdk",
        "macosx",
        "metal",
        b.fmt("-std={s}", .{metal_std}),
        metal_min_flag,
        "-O2",
        "-fno-fast-math",
        "-c",
    });
    compile_photon_air.addFileArg(b.path("kernels/photon_ops.metal"));
    compile_photon_air.addArg("-o");
    const photon_ops_air = compile_photon_air.addOutputFileArg("photon_ops.air");

    const link_photon_metallib = b.addSystemCommand(&.{
        "xcrun",
        "--sdk",
        "macosx",
        "metal",
        metal_min_flag,
    });
    link_photon_metallib.addFileArg(photon_ops_air);
    link_photon_metallib.addArg("-o");
    const photon_ops_metallib = link_photon_metallib.addOutputFileArg("photon_ops.metallib");

    const install_photon_metallib = b.addInstallFile(photon_ops_metallib, "share/refract/photon_ops.metallib");
    b.getInstallStep().dependOn(&install_photon_metallib.step);

    // Compile kernels/photon_int8.metal -> photon_int8.air -> photon_int8.metallib via Xcode Metal toolchain.
    // Compiles both Apple7..Apple10 baseline INT8 kernels and Apple10+ NAX (MetalPerformancePrimitives) kernels
    // cleanly under both -std=metal4.0 (macOS 26.0+) and -std=metal4.1 (macOS 27.0+).
    const compile_int8_air = b.addSystemCommand(&.{
        "xcrun",
        "--sdk",
        "macosx",
        "metal",
        b.fmt("-std={s}", .{metal_std}),
        metal_min_flag,
        "-O2",
        "-fno-fast-math",
        "-c",
    });
    compile_int8_air.addFileArg(b.path("kernels/photon_int8.metal"));
    compile_int8_air.addArg("-o");
    const photon_int8_air = compile_int8_air.addOutputFileArg("photon_int8.air");

    const link_int8_metallib = b.addSystemCommand(&.{
        "xcrun",
        "--sdk",
        "macosx",
        "metal",
        metal_min_flag,
    });
    link_int8_metallib.addFileArg(photon_int8_air);
    link_int8_metallib.addArg("-o");
    const photon_int8_metallib = link_int8_metallib.addOutputFileArg("photon_int8.metallib");

    const install_int8_metallib = b.addInstallFile(photon_int8_metallib, "share/refract/photon_int8.metallib");
    b.getInstallStep().dependOn(&install_int8_metallib.step);

    // Compile kernels/photon_train.metal -> photon_train.air -> photon_train.metallib via Xcode Metal toolchain.
    // Use -fno-fast-math for strict FP32 gradient parity against the CPU autograd oracle.
    const compile_train_air = b.addSystemCommand(&.{
        "xcrun",
        "--sdk",
        "macosx",
        "metal",
        b.fmt("-std={s}", .{metal_std}),
        metal_min_flag,
        "-O2",
        "-fno-fast-math",
        "-c",
    });
    compile_train_air.addFileArg(b.path("kernels/photon_train.metal"));
    compile_train_air.addArg("-o");
    const photon_train_air = compile_train_air.addOutputFileArg("photon_train.air");

    const link_train_metallib = b.addSystemCommand(&.{
        "xcrun",
        "--sdk",
        "macosx",
        "metal",
        metal_min_flag,
    });
    link_train_metallib.addFileArg(photon_train_air);
    link_train_metallib.addArg("-o");
    const photon_train_metallib = link_train_metallib.addOutputFileArg("photon_train.metallib");

    const install_train_metallib = b.addInstallFile(photon_train_metallib, "share/refract/photon_train.metallib");
    b.getInstallStep().dependOn(&install_train_metallib.step);

    // Compile kernels/vision_ops.metal -> vision_ops.air -> vision_ops.metallib via Xcode Metal toolchain.
    // Use -fno-fast-math for strict FP32 parity against the pure-Zig SigLIP ViT CPU oracle.
    const compile_vision_air = b.addSystemCommand(&.{
        "xcrun",
        "--sdk",
        "macosx",
        "metal",
        b.fmt("-std={s}", .{metal_std}),
        metal_min_flag,
        "-O2",
        "-fno-fast-math",
        "-c",
    });
    compile_vision_air.addFileArg(b.path("kernels/vision_ops.metal"));
    compile_vision_air.addArg("-o");
    const vision_ops_air = compile_vision_air.addOutputFileArg("vision_ops.air");

    const link_vision_metallib = b.addSystemCommand(&.{
        "xcrun",
        "--sdk",
        "macosx",
        "metal",
        metal_min_flag,
    });
    link_vision_metallib.addFileArg(vision_ops_air);
    link_vision_metallib.addArg("-o");
    const vision_ops_metallib = link_vision_metallib.addOutputFileArg("vision_ops.metallib");

    const install_vision_metallib = b.addInstallFile(vision_ops_metallib, "share/refract/vision_ops.metallib");
    b.getInstallStep().dependOn(&install_vision_metallib.step);

    // Compile kernels/qwen38_gdn.metal -> qwen38_gdn.air -> qwen38_gdn.metallib via Xcode Metal toolchain.
    // Use -fno-fast-math so FP32 Gated DeltaNet recurrence & partial RoPE parity against CPU oracle is strict.
    const compile_qwen38_air = b.addSystemCommand(&.{
        "xcrun",
        "--sdk",
        "macosx",
        "metal",
        b.fmt("-std={s}", .{metal_std}),
        metal_min_flag,
        "-O2",
        "-fno-fast-math",
        "-c",
    });
    compile_qwen38_air.addFileArg(b.path("kernels/qwen38_gdn.metal"));
    compile_qwen38_air.addArg("-o");
    const qwen38_gdn_air = compile_qwen38_air.addOutputFileArg("qwen38_gdn.air");

    const link_qwen38_metallib = b.addSystemCommand(&.{
        "xcrun",
        "--sdk",
        "macosx",
        "metal",
        metal_min_flag,
    });
    link_qwen38_metallib.addFileArg(qwen38_gdn_air);
    link_qwen38_metallib.addArg("-o");
    const qwen38_gdn_metallib = link_qwen38_metallib.addOutputFileArg("qwen38_gdn.metallib");

    const install_qwen38_metallib = b.addInstallFile(qwen38_gdn_metallib, "share/refract/qwen38_gdn.metallib");
    b.getInstallStep().dependOn(&install_qwen38_metallib.step);

    // Compile kernels/qwen38_dflash2.metal -> qwen38_dflash2.air -> qwen38_dflash2.metallib via Xcode Metal toolchain.
    // Use -fno-fast-math for strict FP32 parity against the DFlash-2 FP64 CPU reference oracle.
    const compile_dflash2_air = b.addSystemCommand(&.{
        "xcrun",
        "--sdk",
        "macosx",
        "metal",
        b.fmt("-std={s}", .{metal_std}),
        metal_min_flag,
        "-O2",
        "-fno-fast-math",
        "-c",
    });
    compile_dflash2_air.addFileArg(b.path("kernels/qwen38_dflash2.metal"));
    compile_dflash2_air.addArg("-o");
    const qwen38_dflash2_air = compile_dflash2_air.addOutputFileArg("qwen38_dflash2.air");

    const link_dflash2_metallib = b.addSystemCommand(&.{
        "xcrun",
        "--sdk",
        "macosx",
        "metal",
        metal_min_flag,
    });
    link_dflash2_metallib.addFileArg(qwen38_dflash2_air);
    link_dflash2_metallib.addArg("-o");
    const qwen38_dflash2_metallib = link_dflash2_metallib.addOutputFileArg("qwen38_dflash2.metallib");

    const install_dflash2_metallib = b.addInstallFile(qwen38_dflash2_metallib, "share/refract/qwen38_dflash2.metallib");
    b.getInstallStep().dependOn(&install_dflash2_metallib.step);

    // Compile kernels/qwen4_moe.metal -> qwen4_moe.air -> qwen4_moe.metallib via Xcode Metal toolchain.
    // Use -fno-fast-math for strict FP32 parity against the Qwen4 FP64 CPU reference oracle.
    const compile_qwen4_air = b.addSystemCommand(&.{
        "xcrun",
        "--sdk",
        "macosx",
        "metal",
        b.fmt("-std={s}", .{metal_std}),
        metal_min_flag,
        "-O2",
        "-fno-fast-math",
        "-c",
    });
    compile_qwen4_air.addFileArg(b.path("kernels/qwen4_moe.metal"));
    compile_qwen4_air.addArg("-o");
    const qwen4_moe_air = compile_qwen4_air.addOutputFileArg("qwen4_moe.air");

    const link_qwen4_metallib = b.addSystemCommand(&.{
        "xcrun",
        "--sdk",
        "macosx",
        "metal",
        metal_min_flag,
    });
    link_qwen4_metallib.addFileArg(qwen4_moe_air);
    link_qwen4_metallib.addArg("-o");
    const qwen4_moe_metallib = link_qwen4_metallib.addOutputFileArg("qwen4_moe.metallib");

    const install_qwen4_metallib = b.addInstallFile(qwen4_moe_metallib, "share/refract/qwen4_moe.metallib");
    b.getInstallStep().dependOn(&install_qwen4_metallib.step);

    // Compile kernels/muse_glimmer.metal -> muse_glimmer.air -> muse_glimmer.metallib via Xcode Metal toolchain.
    // Use -fno-fast-math for strict FP32 parity against the Muse Glimmer FP64 CPU reference oracle.
    const compile_muse_air = b.addSystemCommand(&.{
        "xcrun",
        "--sdk",
        "macosx",
        "metal",
        b.fmt("-std={s}", .{metal_std}),
        metal_min_flag,
        "-O2",
        "-fno-fast-math",
        "-c",
    });
    compile_muse_air.addFileArg(b.path("kernels/muse_glimmer.metal"));
    compile_muse_air.addArg("-o");
    const muse_glimmer_air = compile_muse_air.addOutputFileArg("muse_glimmer.air");

    const link_muse_metallib = b.addSystemCommand(&.{
        "xcrun",
        "--sdk",
        "macosx",
        "metal",
        metal_min_flag,
    });
    link_muse_metallib.addFileArg(muse_glimmer_air);
    link_muse_metallib.addArg("-o");
    const muse_glimmer_metallib = link_muse_metallib.addOutputFileArg("muse_glimmer.metallib");

    const install_muse_metallib = b.addInstallFile(muse_glimmer_metallib, "share/refract/muse_glimmer.metallib");
    b.getInstallStep().dependOn(&install_muse_metallib.step);

    // Compile kernels/inkling2.metal -> inkling2.air -> inkling2.metallib via Xcode Metal toolchain.
    const compile_inkling2_air = b.addSystemCommand(&.{
        "xcrun",
        "--sdk",
        "macosx",
        "metal",
        b.fmt("-std={s}", .{metal_std}),
        metal_min_flag,
        "-O3",
        "-c",
    });
    compile_inkling2_air.addFileArg(b.path("kernels/inkling2.metal"));
    compile_inkling2_air.addArg("-o");
    const inkling2_air = compile_inkling2_air.addOutputFileArg("inkling2.air");

    const link_inkling2_metallib = b.addSystemCommand(&.{
        "xcrun",
        "--sdk",
        "macosx",
        "metal",
        metal_min_flag,
    });
    link_inkling2_metallib.addFileArg(inkling2_air);
    link_inkling2_metallib.addArg("-o");
    const inkling2_metallib = link_inkling2_metallib.addOutputFileArg("inkling2.metallib");

    const install_inkling2_metallib = b.addInstallFile(inkling2_metallib, "share/refract/inkling2.metallib");
    b.getInstallStep().dependOn(&install_inkling2_metallib.step);

    // Compile kernels/inkling2_hint8.metal -> inkling2_hint8.air -> inkling2_hint8.metallib.
    const compile_inkling2_hint8_air = b.addSystemCommand(&.{
        "xcrun",
        "--sdk",
        "macosx",
        "metal",
        b.fmt("-std={s}", .{metal_std}),
        metal_min_flag,
        "-O3",
        "-c",
    });
    compile_inkling2_hint8_air.addFileArg(b.path("kernels/inkling2_hint8.metal"));
    compile_inkling2_hint8_air.addArg("-o");
    const inkling2_hint8_air = compile_inkling2_hint8_air.addOutputFileArg("inkling2_hint8.air");

    const link_inkling2_hint8_metallib = b.addSystemCommand(&.{
        "xcrun",
        "--sdk",
        "macosx",
        "metal",
        metal_min_flag,
    });
    link_inkling2_hint8_metallib.addFileArg(inkling2_hint8_air);
    link_inkling2_hint8_metallib.addArg("-o");
    const inkling2_hint8_metallib = link_inkling2_hint8_metallib.addOutputFileArg("inkling2_hint8.metallib");

    const install_inkling2_hint8_metallib = b.addInstallFile(inkling2_hint8_metallib, "share/refract/inkling2_hint8.metallib");
    b.getInstallStep().dependOn(&install_inkling2_hint8_metallib.step);

    // Compile kernels/inkling2_dflash2.metal -> inkling2_dflash2.air -> inkling2_dflash2.metallib.
    const compile_inkling2_dflash2_air = b.addSystemCommand(&.{
        "xcrun",
        "--sdk",
        "macosx",
        "metal",
        b.fmt("-std={s}", .{metal_std}),
        metal_min_flag,
        "-O3",
        "-c",
    });
    compile_inkling2_dflash2_air.addFileArg(b.path("kernels/inkling2_dflash2.metal"));
    compile_inkling2_dflash2_air.addArg("-o");
    const inkling2_dflash2_air = compile_inkling2_dflash2_air.addOutputFileArg("inkling2_dflash2.air");

    const link_inkling2_dflash2_metallib = b.addSystemCommand(&.{
        "xcrun",
        "--sdk",
        "macosx",
        "metal",
        metal_min_flag,
    });
    link_inkling2_dflash2_metallib.addFileArg(inkling2_dflash2_air);
    link_inkling2_dflash2_metallib.addArg("-o");
    const inkling2_dflash2_metallib = link_inkling2_dflash2_metallib.addOutputFileArg("inkling2_dflash2.metallib");

    const install_inkling2_dflash2_metallib = b.addInstallFile(inkling2_dflash2_metallib, "share/refract/inkling2_dflash2.metallib");
    b.getInstallStep().dependOn(&install_inkling2_dflash2_metallib.step);

    const build_options = b.addOptions();
    build_options.addOption([]const u8, "metal_std", metal_std);
    build_options.addOption([]const u8, "macos_min_version", macos_min_ver);
    build_options.addOption([]const u8, "metal_min_version", metal_min_ver);
    build_options.addOption([]const u8, "refract_version", refract_version);
    build_options.addOption([]const u8, "turbonax_root", ".quickpack/kernels/turbonax");
    const build_options_mod = build_options.createModule();

    // Static library for the minimal Objective-C Metal ABI bridge.
    const bridge_mod = b.createModule(.{
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    addMacosSdkPaths(b, bridge_mod, macos_sdk_path);
    bridge_mod.addIncludePath(b.path("src/metal"));
    bridge_mod.addCSourceFile(.{
        .file = b.path("src/metal/bridge.m"),
        .flags = &.{
            objc_min_flag,
            "-fobjc-arc",
            "-fno-objc-exceptions",
            "-Wall",
            "-Wextra",
            "-Werror",
        },
        .language = .objective_c,
    });
    bridge_mod.linkFramework("Metal", .{});
    bridge_mod.linkFramework("Foundation", .{});

    const bridge_lib = b.addLibrary(.{
        .name = "refract_metal_bridge",
        .linkage = .static,
        .root_module = bridge_mod,
    });

    // Static library for native Apple ImageIO / CoreGraphics image decoding (zero third-party image libs).
    const image_io_mod = b.createModule(.{
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    addMacosSdkPaths(b, image_io_mod, macos_sdk_path);
    image_io_mod.addIncludePath(b.path("src/vision"));
    image_io_mod.addCSourceFile(.{
        .file = b.path("src/vision/image_io.m"),
        .flags = &.{
            objc_min_flag,
            "-fobjc-arc",
            "-fno-objc-exceptions",
            "-Wall",
            "-Wextra",
            "-Werror",
        },
        .language = .objective_c,
    });
    image_io_mod.linkFramework("ImageIO", .{});
    image_io_mod.linkFramework("CoreGraphics", .{});
    image_io_mod.linkFramework("CoreFoundation", .{});

    const image_io_lib = b.addLibrary(.{
        .name = "refract_image_io",
        .linkage = .static,
        .root_module = image_io_mod,
    });

    // Core + Metal Zig library module.
    const refract_mod = b.addModule("refract", .{
        .root_source_file = b.path("src/root.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    addMacosSdkPaths(b, refract_mod, macos_sdk_path);
    refract_mod.addIncludePath(b.path("src/metal"));
    refract_mod.addIncludePath(b.path("src/vision"));
    refract_mod.linkLibrary(bridge_lib);
    refract_mod.linkLibrary(image_io_lib);
    refract_mod.linkFramework("Metal", .{});
    refract_mod.linkFramework("Foundation", .{});
    refract_mod.linkFramework("ImageIO", .{});
    refract_mod.linkFramework("CoreGraphics", .{});
    refract_mod.linkFramework("CoreFoundation", .{});
    refract_mod.addImport("build_options", build_options_mod);
    refract_mod.addImport("quicksilver", quicksilver_mod);
    refract_mod.addImport("quickgroup_fusion", quickgroup_fusion_mod);
    refract_mod.addImport("refract_ple", refract_ple_mod);
    refract_mod.addImport("turbonax_nax_int8", turbonax_nax_int8_mod);
    refract_mod.addImport("turbonax_dense_int8", turbonax_dense_int8_mod);
    refract_mod.addImport("turbonax_qsa", turbonax_qsa_mod);
    refract_mod.addImport("turbonax_gdn", turbonax_gdn_mod);
    refract_mod.addImport("turbonax_hc", turbonax_hc_mod);
    refract_mod.addImport("turbonax_quant", turbonax_quant_mod);
    refract_mod.addImport("turbonax_pack", turbonax_pack_mod);
    refract_mod.addImport("turbonax_dflash2", turbonax_dflash2_mod);
    refract_mod.addImport("turbonax_nax_bf16", turbonax_nax_bf16_mod);
    refract_mod.addImport("turbonax_gemm_gather", turbonax_gemm_gather_mod);
    refract_mod.addImport("turbonax_attn", turbonax_attn_mod);
    refract_mod.addImport("turbonax_manifest", turbonax_manifest_mod);
    refract_mod.addAnonymousImport("turbonax_fused_metallib", .{
        .root_source_file = turbonax_fused_metallib,
    });
    refract_mod.addAnonymousImport("probe_metallib", .{
        .root_source_file = probe_metallib,
    });
    refract_mod.addAnonymousImport("photon_ops_metallib", .{
        .root_source_file = photon_ops_metallib,
    });
    refract_mod.addAnonymousImport("photon_int8_metallib", .{
        .root_source_file = photon_int8_metallib,
    });
    refract_mod.addAnonymousImport("photon_train_metallib", .{
        .root_source_file = photon_train_metallib,
    });
    refract_mod.addAnonymousImport("vision_ops_metallib", .{
        .root_source_file = vision_ops_metallib,
    });
    refract_mod.addAnonymousImport("qwen38_gdn_metallib", .{
        .root_source_file = qwen38_gdn_metallib,
    });
    refract_mod.addAnonymousImport("qwen38_dflash2_metallib", .{
        .root_source_file = qwen38_dflash2_metallib,
    });
    refract_mod.addAnonymousImport("qwen4_moe_metallib", .{
        .root_source_file = qwen4_moe_metallib,
    });
    refract_mod.addAnonymousImport("muse_glimmer_metallib", .{
        .root_source_file = muse_glimmer_metallib,
    });
    refract_mod.addAnonymousImport("inkling2_metallib", .{
        .root_source_file = inkling2_metallib,
    });
    refract_mod.addAnonymousImport("inkling2_hint8_metallib", .{
        .root_source_file = inkling2_hint8_metallib,
    });
    refract_mod.addAnonymousImport("inkling2_dflash2_metallib", .{
        .root_source_file = inkling2_dflash2_metallib,
    });

    // CLI executable (`refract`).
    const exe_mod = b.createModule(.{
        .root_source_file = b.path("src/main.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "refract", .module = refract_mod },
            .{ .name = "build_options", .module = build_options_mod },
        },
    });
    const exe = b.addExecutable(.{
        .name = "refract",
        .root_module = exe_mod,
    });
    b.installArtifact(exe);

    // `zig build run -- <args>`
    const run_step = b.step("run", "Run the refract CLI");
    const run_cmd = b.addRunArtifact(exe);
    run_cmd.step.dependOn(b.getInstallStep());
    run_cmd.addPassthruArgs();
    run_step.dependOn(&run_cmd.step);

    // `zig build probe`
    const probe_step = b.step("probe", "Run hardware/Metal capability probe and GPU self-test");
    const probe_cmd = b.addRunArtifact(exe);
    probe_cmd.step.dependOn(b.getInstallStep());
    probe_cmd.addArg("probe");
    probe_step.dependOn(&probe_cmd.step);

    // `zig build train -- <args>` (Gate G5 pure-Zig training & consistency benchmark)
    const train_mod = b.createModule(.{
        .root_source_file = b.path("src/training/cli.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "refract", .module = refract_mod },
        },
    });
    const train_exe = b.addExecutable(.{
        .name = "refract-train",
        .root_module = train_mod,
    });
    const train_step = b.step("train", "Run pure-Zig Gate G5 PHOTON training and matched baseline benchmark");
    const train_cmd = b.addRunArtifact(train_exe);
    train_cmd.addPassthruArgs();
    train_step.dependOn(&train_cmd.step);

    // `zig build train-scale -- <args>` (Metal GPU-accelerated scaled native PHOTON training on WikiText-2)
    const train_scale_step = b.step("train-scale", "Run Metal GPU-accelerated scaled native PHOTON training on WikiText-2");
    const train_scale_cmd = b.addRunArtifact(train_exe);
    train_scale_cmd.addArg("--scale");
    train_scale_cmd.addPassthruArgs();
    train_scale_step.dependOn(&train_scale_cmd.step);

    // `zig build convert -- <args>` (Pure-Zig Dense-to-PHOTON conversion & distillation)
    const convert_mod = b.createModule(.{
        .root_source_file = b.path("src/conversion/cli.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "refract", .module = refract_mod },
        },
    });
    const convert_exe = b.addExecutable(.{
        .name = "refract-convert",
        .root_module = convert_mod,
    });
    const convert_step = b.step("convert", "Run pure-Zig dense-to-PHOTON conversion and distillation");
    const convert_cmd = b.addRunArtifact(convert_exe);
    convert_cmd.addPassthruArgs();
    convert_step.dependOn(&convert_cmd.step);

    // `zig build test`
    const test_filters: []const []const u8 = if (test_filter) |f| &.{f} else &.{};
    const test_mod = b.createModule(.{
        .root_source_file = b.path("tests/all.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "refract", .module = refract_mod },
        },
    });
    const tests = b.addTest(.{
        .root_module = test_mod,
        .filters = test_filters,
    });
    const run_tests = b.addRunArtifact(tests);

    const refract_unit_tests = b.addTest(.{
        .root_module = refract_mod,
        .filters = test_filters,
    });
    const run_refract_unit_tests = b.addRunArtifact(refract_unit_tests);

    const test_step = b.step("test", "Run core Tensor ABI and Apple Silicon Metal parity tests");
    test_step.dependOn(&run_tests.step);
    test_step.dependOn(&run_refract_unit_tests.step);

    // `zig build bench`
    const bench_mod = b.createModule(.{
        .root_source_file = b.path("benchmarks/bench.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "refract", .module = refract_mod },
            .{ .name = "build_options", .module = build_options_mod },
        },
    });
    const bench_exe = b.addExecutable(.{
        .name = "refract-bench",
        .root_module = bench_mod,
    });
    const bench_cmd = b.addRunArtifact(bench_exe);
    bench_cmd.addPassthruArgs();
    const bench_step = b.step("bench", "Run reproducible Apple Silicon Metal PHOTON benchmarks");
    bench_step.dependOn(&bench_cmd.step);
}
