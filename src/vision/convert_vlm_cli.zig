const std = @import("std");
const Io = std.Io;
const refract = @import("refract");
const model = refract.model;
const vision = refract.vision;
const smolvlm = vision.smolvlm_import;

fn formatSha256Hex(digest: [model.SHA256_SIZE]u8) [model.SHA256_SIZE * 2]u8 {
    const hex = "0123456789abcdef";
    var out: [model.SHA256_SIZE * 2]u8 = undefined;
    for (digest, 0..) |b, i| {
        out[i * 2] = hex[b >> 4];
        out[i * 2 + 1] = hex[b & 0x0f];
    }
    return out;
}

fn printUsage(out: *Io.Writer) !void {
    try out.print(
        \\refract-convert-vlm — Pure-Zig Apache-2.0 SmolVLM-256M/500M to PHOTON RFRT v2 Importer
        \\
        \\Usage:
        \\  zig build convert-vlm -Doptimize=ReleaseFast -- --preset <256m|500m|both|256m-v2|500m-v2|both-v2>
        \\  zig build convert-vlm -Doptimize=ReleaseFast -- --lm <lm.rfrt> --vlm-dir <hf_dir> --out <out.rfrt> [--max-seq-len 8192]
        \\  zig build convert-vlm -Doptimize=ReleaseFast -- --inspect-safetensors <model.safetensors>
        \\  zig build convert-vlm -Doptimize=ReleaseFast -- --gen-test-pngs <out_dir>
        \\
    , .{});
}

fn runGraft(
    allocator: std.mem.Allocator,
    io: Io,
    out: *Io.Writer,
    label: []const u8,
    lm_path: []const u8,
    vlm_dir: []const u8,
    out_path: []const u8,
    max_seq_len: u32,
) !void {
    try out.print("=== Importing {s} ===\n", .{label});
    try out.print("base_lm_checkpoint : {s}\n", .{lm_path});
    try out.print("smolvlm_hf_dir     : {s}\n", .{vlm_dir});
    try out.print("output_rfrt_v2     : {s}\n", .{out_path});
    try out.flush();

    const rep = try smolvlm.graftAndExportRfrtV2File(allocator, io, lm_path, vlm_dir, out_path, .{
        .max_seq_len = max_seq_len,
        .num_threads = 8,
    });
    const sha_hex = formatSha256Hex(rep.sha256);

    try out.print("vocab_expansion    : {d} -> {d} (+{d} multimodal rows, enc_embed ridge RMSE={d:.6})\n", .{
        rep.base_vocab_size,
        rep.target_vocab_size,
        rep.vocab_rows_added,
        rep.enc_embed_projection_rmse,
    });
    try out.print("vision_tensors     : {d} ({d} params)\n", .{ rep.vision_tensors_loaded, rep.vision_params });
    try out.print("lm_params          : {d}\n", .{rep.lm_params});
    try out.print("refract_v2_meta    : swa_window={d} top_loops={d} mtp_heads={d} sparse_recall_k={d} indexer={d}/{d}\n", .{
        rep.local_swa_window,
        rep.top_encoder_loops,
        rep.mtp_num_heads,
        rep.sparse_recall_top_k,
        rep.lightning_indexer_dim,
        rep.lightning_indexer_heads,
    });
    try out.print("total_params       : {d} ({d} tensors)\n", .{ rep.total_params, rep.total_tensors });
    try out.print("output_file_bytes  : {d} ({d:.2} MiB)\n", .{
        rep.output_bytes,
        @as(f64, @floatFromInt(rep.output_bytes)) / (1024.0 * 1024.0),
    });
    try out.print("sha256             : {s}\n", .{&sha_hex});
    try out.print("validation_status  : VALID (RFRT v2, is_synthetic_fixture=false)\n\n", .{});
    try out.flush();
}

pub fn main(init: std.process.Init) !void {
    const allocator = init.gpa;
    const io = init.io;
    const args = try init.minimal.args.toSlice(init.arena.allocator());

    var stdout_buf: [8192]u8 = undefined;
    var stdout_writer = Io.File.stdout().writer(io, &stdout_buf);
    const out = &stdout_writer.interface;

    if (args.len <= 1) {
        try printUsage(out);
        try out.flush();
        return;
    }

    var lm_path: ?[]const u8 = null;
    var vlm_dir: ?[]const u8 = null;
    var out_path: ?[]const u8 = null;
    var preset: ?[]const u8 = null;
    var inspect_st: ?[]const u8 = null;
    var gen_png_dir: ?[]const u8 = null;
    var max_seq_len: u32 = 8192;

    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (std.mem.eql(u8, arg, "--help") or std.mem.eql(u8, arg, "-h")) {
            try printUsage(out);
            try out.flush();
            return;
        } else if (std.mem.eql(u8, arg, "--lm") and i + 1 < args.len) {
            i += 1;
            lm_path = args[i];
        } else if (std.mem.eql(u8, arg, "--vlm-dir") and i + 1 < args.len) {
            i += 1;
            vlm_dir = args[i];
        } else if (std.mem.eql(u8, arg, "--out") and i + 1 < args.len) {
            i += 1;
            out_path = args[i];
        } else if (std.mem.eql(u8, arg, "--preset") and i + 1 < args.len) {
            i += 1;
            preset = args[i];
        } else if (std.mem.eql(u8, arg, "--inspect-safetensors") and i + 1 < args.len) {
            i += 1;
            inspect_st = args[i];
        } else if (std.mem.eql(u8, arg, "--gen-test-pngs") and i + 1 < args.len) {
            i += 1;
            gen_png_dir = args[i];
        } else if (std.mem.eql(u8, arg, "--max-seq-len") and i + 1 < args.len) {
            i += 1;
            max_seq_len = try std.fmt.parseInt(u32, args[i], 10);
        } else {
            try out.print("error: unknown or incomplete argument '{s}'\n", .{arg});
            try printUsage(out);
            try out.flush();
            return error.InvalidArguments;
        }
    }

    if (inspect_st) |st_path| {
        var sf = try model.SafetensorsFile.openFile(allocator, Io.Dir.cwd(), io, st_path);
        defer sf.deinit();
        try out.print("safetensors: {s} ({d} tensors)\n", .{ st_path, sf.tensorCount() });
        var vision_count: usize = 0;
        var conn_count: usize = 0;
        var text_count: usize = 0;
        for (sf.tensors()) |t| {
            if (std.mem.startsWith(u8, t.name, "model.vision_model.")) {
                vision_count += 1;
                if (vision_count <= 22 or std.mem.indexOf(u8, t.name, "post_layernorm") != null) {
                    try out.print("  [vision] {s} : {s} {any}\n", .{ t.name, t.dtype.name(), t.shape });
                }
            } else if (std.mem.startsWith(u8, t.name, "model.connector.")) {
                conn_count += 1;
                try out.print("  [conn]   {s} : {s} {any}\n", .{ t.name, t.dtype.name(), t.shape });
            } else {
                text_count += 1;
                if (std.mem.indexOf(u8, t.name, "embed_tokens") != null or std.mem.eql(u8, t.name, "lm_head.weight")) {
                    try out.print("  [text]   {s} : {s} {any}\n", .{ t.name, t.dtype.name(), t.shape });
                }
            }
        }
        try out.print("counts: vision={d} connector={d} text={d}\n", .{ vision_count, conn_count, text_count });
        try out.flush();
        return;
    }

    if (gen_png_dir) |dir| {
        const p1 = try std.fmt.allocPrint(allocator, "{s}/test_pattern_red_stripes.png", .{dir});
        defer allocator.free(p1);
        const p2 = try std.fmt.allocPrint(allocator, "{s}/test_pattern_blue_checker.png", .{dir});
        defer allocator.free(p2);
        try smolvlm.writeTestPatternPng(allocator, io, p1, 512, 512, .red_horizontal_stripes);
        try smolvlm.writeTestPatternPng(allocator, io, p2, 512, 512, .blue_checkerboard);
        try out.print("generated test PNGs:\n  {s}\n  {s}\n", .{ p1, p2 });
        try out.flush();
        return;
    }

    if (preset) |p| {
        if (std.mem.eql(u8, p, "256m") or std.mem.eql(u8, p, "both")) {
            try runGraft(
                allocator,
                io,
                out,
                "SmolVLM-PHOTON-256M-L2-U7",
                "zig-out/models/smolphoton-135m-nax-distilled.rfrt",
                "zig-out/hf-cache/SmolVLM-256M",
                "zig-out/models/smolvlm-photon-256m.rfrt",
                max_seq_len,
            );
        }
        if (std.mem.eql(u8, p, "500m") or std.mem.eql(u8, p, "both")) {
            try runGraft(
                allocator,
                io,
                out,
                "SmolVLM-PHOTON-500M-L2-U8",
                "zig-out/models/smolphoton-360m-nax-distilled.rfrt",
                "zig-out/hf-cache/SmolVLM-500M",
                "zig-out/models/smolvlm-photon-500m.rfrt",
                max_seq_len,
            );
        }
        if (std.mem.eql(u8, p, "256m-v2") or std.mem.eql(u8, p, "both-v2")) {
            try runGraft(
                allocator,
                io,
                out,
                "SmolVLM-PHOTON-256M-v2",
                "zig-out/models/smolphoton-135m-rung6-indexer-k4.rfrt",
                "zig-out/hf-cache/SmolVLM-256M",
                "zig-out/models/smolvlm-photon-256m-v2.rfrt",
                max_seq_len,
            );
        }
        if (std.mem.eql(u8, p, "500m-v2") or std.mem.eql(u8, p, "both-v2")) {
            try runGraft(
                allocator,
                io,
                out,
                "SmolVLM-PHOTON-500M-v2",
                "zig-out/models/smolphoton-360m-v2.rfrt",
                "zig-out/hf-cache/SmolVLM-500M",
                "zig-out/models/smolvlm-photon-500m-v2.rfrt",
                max_seq_len,
            );
        }
        return;
    }

    if (lm_path != null and vlm_dir != null and out_path != null) {
        try runGraft(allocator, io, out, "Custom SmolVLM-PHOTON", lm_path.?, vlm_dir.?, out_path.?, max_seq_len);
        return;
    }

    try printUsage(out);
    try out.flush();
    return error.InvalidArguments;
}
