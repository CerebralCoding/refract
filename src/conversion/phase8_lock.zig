const std = @import("std");
const sha = @import("phase3_eval.zig").hashBytesHex;
const A = std.mem.Allocator;
const zero: [64]u8 = @splat('0');
pub const Chain = struct {
    head: [64]u8 = zero,
    index: usize = 0,
    pub fn row(self: *Chain, a: A, payload: anytype) ![]const u8 {
        const body = try std.json.Stringify.valueAlloc(a, .{ .index = self.index, .previous = &self.head, .result = payload }, .{});
        const digest = sha(body);
        const line = try std.fmt.allocPrint(a, "{{\"sha256\":\"{s}\",\"payload\":{s}}}\n", .{ digest, body });
        self.head = digest;
        self.index += 1;
        return line;
    }
};
pub fn verify(a: A, raw: []const u8, expected_rows: usize, head: []const u8, file_hash: []const u8) !void {
    if (!std.mem.eql(u8, &sha(raw), file_hash)) return error.BadFile;
    if (raw.len == 0 or raw[raw.len - 1] != '\n') return error.Truncated;
    var lines = std.mem.splitScalar(u8, raw[0 .. raw.len - 1], '\n');
    var chain: Chain = .{};
    var jobs = std.StringHashMap(void).init(a);
    defer jobs.deinit();
    while (lines.next()) |line| {
        const prefix = "{\"sha256\":\"";
        const sep = "\",\"payload\":";
        const i = prefix.len + 64;
        if (!std.mem.startsWith(u8, line, prefix) or line.len <= i + sep.len or line[line.len - 1] != '}' or !std.mem.startsWith(u8, line[i..], sep)) return error.MalformedRow;
        const body = line[i + sep.len .. line.len - 1];
        const hash = sha(body);
        if (!std.mem.eql(u8, &hash, line[prefix.len..i])) return error.BadPayload;
        const r = try std.json.parseFromSliceLeaky(struct { index: usize, previous: []const u8, result: std.json.Value }, a, body, .{});
        if (r.index != chain.index or !std.mem.eql(u8, &chain.head, r.previous)) return error.BadChain;
        if (r.result != .object) return error.MalformedRow;
        const id = r.result.object.get("id") orelse return error.MalformedRow;
        if (id != .string or id.string.len == 0 or (try jobs.getOrPut(id.string)).found_existing) return error.DuplicateJob;
        chain.head = hash;
        chain.index += 1;
    }
    if (chain.index != expected_rows or chain.index == 0 or !std.mem.eql(u8, head, &chain.head)) return error.Incomplete;
}
test "P8-ledger mutation of measurements and identities is detected even with recomputed file digest" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var chain: Chain = .{};
    const row = try chain.row(a, .{ .id = "x", .nll = .{ 2, 3 }, .mask = "111", .group = "abc", .c = 4, .precision = "i8", .fallback = false, .model = "rf", .partition = "dev", .comparator = "n8", .capacity = 10, .cache = 0, .oracle = false, .drafter = false, .binary = "bin" });
    try verify(a, row, 1, &chain.head, &sha(row));
    const editable = try a.dupe(u8, row);
    for (editable, 0..) |*b, i| {
        if (i < 96 or i + 2 >= row.len) continue;
        b.* ^= 1;
        try std.testing.expectError(error.BadPayload, verify(a, editable, 1, &chain.head, &sha(editable)));
        b.* ^= 1;
    }
    const second = try chain.row(a, .{ .id = "x" });
    const both = try std.mem.concat(a, u8, &.{ row, second });
    try std.testing.expectError(error.DuplicateJob, verify(a, both, 2, &chain.head, &sha(both)));
}
