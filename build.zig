const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    if (target.result.os.tag != .macos or target.result.cpu.arch != .aarch64) {
        @panic("Refract targets macOS arm64 (Apple Silicon) exclusively.");
    }

    const metal_std = b.option(
        []const u8,
        "metal-std",
        "Metal Shading Language standard flag (default: metal4.1)",
    ) orelse "metal4.1";

    // Compile kernels/probe.metal -> probe.air -> probe.metallib via Xcode Metal toolchain.
    const compile_air = b.addSystemCommand(&.{
        "xcrun",
        "--toolchain",
        "Metal",
        "metal",
        b.fmt("-std={s}", .{metal_std}),
        "-O2",
        "-c",
    });
    compile_air.addFileArg(b.path("kernels/probe.metal"));
    compile_air.addArg("-o");
    const probe_air = compile_air.addOutputFileArg("probe.air");

    const link_metallib = b.addSystemCommand(&.{
        "xcrun",
        "--toolchain",
        "Metal",
        "metal",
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
        "--toolchain",
        "Metal",
        "metal",
        b.fmt("-std={s}", .{metal_std}),
        "-O2",
        "-fno-fast-math",
        "-c",
    });
    compile_photon_air.addFileArg(b.path("kernels/photon_ops.metal"));
    compile_photon_air.addArg("-o");
    const photon_ops_air = compile_photon_air.addOutputFileArg("photon_ops.air");

    const link_photon_metallib = b.addSystemCommand(&.{
        "xcrun",
        "--toolchain",
        "Metal",
        "metal",
    });
    link_photon_metallib.addFileArg(photon_ops_air);
    link_photon_metallib.addArg("-o");
    const photon_ops_metallib = link_photon_metallib.addOutputFileArg("photon_ops.metallib");

    const install_photon_metallib = b.addInstallFile(photon_ops_metallib, "share/refract/photon_ops.metallib");
    b.getInstallStep().dependOn(&install_photon_metallib.step);

    const build_options = b.addOptions();
    build_options.addOption([]const u8, "metal_std", metal_std);
    build_options.addOption([]const u8, "refract_version", "0.1.0-prototype");
    const build_options_mod = build_options.createModule();

    // Static library for the minimal Objective-C Metal ABI bridge.
    const bridge_mod = b.createModule(.{
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    bridge_mod.addIncludePath(b.path("src/metal"));
    bridge_mod.addCSourceFile(.{
        .file = b.path("src/metal/bridge.m"),
        .flags = &.{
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

    // Core + Metal Zig library module.
    const refract_mod = b.addModule("refract", .{
        .root_source_file = b.path("src/root.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    refract_mod.addIncludePath(b.path("src/metal"));
    refract_mod.linkLibrary(bridge_lib);
    refract_mod.linkFramework("Metal", .{});
    refract_mod.linkFramework("Foundation", .{});
    refract_mod.addImport("build_options", build_options_mod);
    refract_mod.addAnonymousImport("probe_metallib", .{
        .root_source_file = probe_metallib,
    });
    refract_mod.addAnonymousImport("photon_ops_metallib", .{
        .root_source_file = photon_ops_metallib,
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

    // `zig build test`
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
    });
    const run_tests = b.addRunArtifact(tests);

    const test_step = b.step("test", "Run core Tensor ABI and Apple Silicon Metal parity tests");
    test_step.dependOn(&run_tests.step);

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
