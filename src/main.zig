const std = @import("std");
const Io = std.Io;
const refract = @import("refract");

pub fn main(init: std.process.Init) !void {
    const arena = init.arena.allocator();
    const args = try init.minimal.args.toSlice(arena);
    const io = init.io;

    var stdout_buf: [8192]u8 = undefined;
    var stdout_fw: Io.File.Writer = .init(.stdout(), io, &stdout_buf);
    const out = &stdout_fw.interface;

    var stderr_buf: [2048]u8 = undefined;
    var stderr_fw: Io.File.Writer = .init(.stderr(), io, &stderr_buf);
    const err_out = &stderr_fw.interface;

    const sub_args: []const []const u8 = if (args.len > 1) args[1..] else &.{};
    const cmd = refract.cli.parseArgs(sub_args) catch |err| {
        try err_out.print("refract: {s}\n\n", .{@errorName(err)});
        try refract.cli.printUsage(err_out);
        try err_out.flush();
        std.process.exit(2);
    };

    refract.cli.execute(arena, io, cmd, out) catch |err| {
        try out.flush();
        try err_out.print("refract: command failed: {s}\n", .{@errorName(err)});
        try err_out.flush();
        std.process.exit(1);
    };

    try out.flush();
}
