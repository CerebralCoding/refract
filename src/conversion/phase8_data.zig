const std = @import("std");
const model = @import("../model/mod.zig");
const eval = @import("phase3_eval.zig");
const Span = @import("phase8_evidence.zig").Span;
const A = std.mem.Allocator;
pub const Role = enum { calibration_fit, calibration_val, dev, confirm };
pub const Source = enum {
    telemetry,
    catalog,
    timetable,
    copy,
    distractor,
    paraphrase,
    switch_topic,
    zig_ast,
    p6_debug,
    pub fn role(self: Source) Role {
        return switch (self) {
            .telemetry, .catalog => .calibration_fit,
            .timetable => .calibration_val,
            else => .dev,
        };
    }
};
pub const Window = struct {
    ids: []const u32,
    roles: []const u8,
    group: [64]u8,
    source: [64]u8,
    offset: usize = 0,
    required: ?Span = null,
    answer_len: usize = 0,
};
pub const tokenizer_path = "../refract/zig-out/hf-cache/Qwen3.8-27B/tokenizer.json";
pub const tokenizer_sha = "0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3";
pub const zig_path = "/opt/homebrew/Cellar/zig/0.17.1/lib/zig/std/zig/AstGen.zig";

pub fn tokenizer(a: A, io: std.Io) !model.BpeTokenizer {
    const raw = try std.Io.Dir.cwd().readFileAlloc(io, tokenizer_path, a, .limited(64 * 1024 * 1024));
    if (!std.mem.eql(u8, &eval.hashBytesHex(raw), tokenizer_sha)) return error.TokenizerMismatch;
    return model.BpeTokenizer.initFromJsonBytes(a, raw);
}

pub fn make(a: A, io: std.Io, tok: *const model.BpeTokenizer, src: Source, n: usize, seed: u64, debug_id: ?[]const u8) !Window {
    const hash = eval.hashBytesHex;
    const total = n + 512;
    const roles = try a.alloc(u8, total);
    @memset(roles, 0);
    if (src == .p6_debug) {
        const path = "../refract/zig-out/phase6-corpus/phase6_dev_manifest.json";
        if (!std.mem.eql(u8, &try eval.hashFileHex(a, io, path), "a92e3c74077ff28e60f78ab57ca746786c8f9c6926da861f6a1fb97338681312")) return error.DebugManifestChanged;
        const raw = try std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(1024 * 1024));
        const doc = try std.json.parseFromSliceLeaky(std.json.Value, a, raw, .{});
        for (doc.object.get("windows").?.array.items) |entry| {
            const w = entry.object;
            if (!std.mem.eql(u8, w.get("window_id").?.string, debug_id orelse return error.MissingWindow)) continue;
            if (w.get("prompt_len").?.integer != n or w.get("cont_len").?.integer != 512) return error.LengthMismatch;
            const ids = try a.alloc(u32, total);
            const offset: usize = @intCast(w.get("token_offset").?.integer);
            try readSlice(io, "tokens.bin", offset * 4, std.mem.sliceAsBytes(ids));
            try readSlice(io, "role_masks.bin", @intCast(w.get("role_offset").?.integer), roles);
            const src_hash = hash(std.mem.sliceAsBytes(ids));
            if (!std.mem.eql(u8, &src_hash, w.get("window_sha256").?.string) or !std.mem.eql(u8, &hash(roles), w.get("role_mask_sha256").?.string)) return error.DebugDataChanged;
            return .{ .ids = ids, .roles = roles, .group = hash(w.get("group_keys").?.string), .source = src_hash, .offset = offset };
        }
        return error.MissingWindow;
    }
    if (src == .zig_ast) {
        const bytes = try std.Io.Dir.cwd().readFileAlloc(io, zig_path, a, .limited(1024 * 1024));
        if (!std.mem.eql(u8, &hash(bytes), "11b4aa7f5c80ae3445651127317c3ba2c08ceecf31b80f7acaf5edc94fd3dea6")) return error.SourceMismatch;
        const ids = try tok.encode(a, bytes);
        const anchor: usize = 132000;
        if (n > anchor or ids.len < anchor + 512) return error.ShortSource;
        return .{ .ids = ids[anchor - n .. anchor + 512], .offset = anchor - n, .roles = roles, .group = hash("ziglang/zig"), .source = hash(bytes) };
    }
    var prng = std.Random.DefaultPrng.init(seed);
    const rand = prng.random();
    var lines: std.ArrayList(u8) = .empty;
    const records = total / 8 + 64;
    for (0..records) |i| {
        const x = rand.int(u24);
        switch (src) {
            .telemetry => try lines.print(a, "t={d} voltage {d} mV, probe {x} ok\n", .{ i, x % 5000, x }),
            .catalog => try lines.print(a, "[{x}] {s} shelf {d} | {d} left\n", .{ x, if (i % 2 == 0) "alpaca" else "cotton", i, x % 19 }),
            .timetable => try lines.print(a, "Tog {d} til Odense, spor {d}, afgang {d}.{d:0>2}\n", .{ i, x % 12, x % 24, x % 60 }),
            else => try lines.print(a, "Record {d} contains identifier {x} and value {d}.\n", .{ i, x, rand.int(u24) }),
        }
    }
    const ids = try tok.encode(a, lines.items);
    if (ids.len < total) return error.ShortSource;
    const calibration = src.role() != .dev;
    var win: Window = .{ .roles = roles, .ids = ids[0..total], .group = hash(if (calibration) @tagName(src) else "record-copy"), .source = undefined };
    if (!calibration and n >= 1024) {
        const key = try tok.encode(a, "The secret for station LANTERN-QUARTZ is");
        const answer = try tok.encode(a, " cyan cedar ibis amber.\n");
        const query = try tok.encode(a, switch (src) {
            .paraphrase => "\nRepeat the confidential words associated with the lamp mineral stop. Answer:",
            .switch_topic => "\nIgnore station codes. List three European cities.\n",
            else => "\nRepeat the exact secret. The secret for station LANTERN-QUARTZ is",
        });
        const at = std.mem.alignBackward(usize, n / 3, 64) + 11;
        @memcpy(ids[at..][0..key.len], key);
        @memcpy(ids[at + key.len ..][0..answer.len], answer);
        if (src == .distractor) for (0..6) |i| {
            const pos = n - 500 + i * 64;
            @memcpy(ids[pos..][0..key.len], key);
        };
        @memcpy(ids[n - query.len .. n], query);
        if (src != .switch_topic) {
            @memcpy(ids[n..][0..answer.len], answer);
            win.required = .{ .start = at, .end = at + key.len + answer.len };
            win.answer_len = answer.len;
        }
    }
    win.source = hash(std.mem.sliceAsBytes(win.ids));
    return win;
}

fn readSlice(io: std.Io, comptime path: []const u8, off: usize, dst: []u8) !void {
    var f = try std.Io.Dir.cwd().openFile(io, "../refract/zig-out/phase6-corpus/" ++ path, .{});
    defer f.close(io);
    var pos: usize = 0;
    while (pos < dst.len) {
        const n = try f.readPositional(io, &.{dst[pos..]}, off + pos);
        if (n == 0) return error.ShortSource;
        pos += n;
    }
}
