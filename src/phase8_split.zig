const std = @import("std");
const data = @import("conversion/phase8_data.zig");
const Job = @import("conversion/phase8_contract.zig").Job;
const sha = @import("conversion/phase3_eval.zig").hashBytesHex;
const Allocator = std.mem.Allocator;
const Digest = [64]u8;
const width = 13;
const review_threshold = 0.1;
const near_threshold = 0.5;

fn fingerprint(a: Allocator, ids: []const u32) ![]const u128 {
    if (ids.len < width) return error.ShortWindow;
    const hashes = try a.alloc(u128, ids.len - width + 1);
    for (hashes, 0..) |*h, i| {
        var digest: [32]u8 = undefined;
        std.crypto.hash.sha2.Sha256.hash(std.mem.sliceAsBytes(ids[i..][0..width]), &digest, .{});
        h.* = std.mem.readInt(u128, digest[0..16], .little);
    }
    std.mem.sort(u128, hashes, {}, std.sort.asc(u128));
    var len: usize = 0;
    for (hashes) |h| {
        if (len > 0 and h == hashes[len - 1]) continue;
        hashes[len] = h;
        len += 1;
    }
    return hashes[0..len];
}

fn containment(needle: []const u128, haystack: []const u128) f64 {
    var i: usize = 0;
    var j: usize = 0;
    var shared: usize = 0;
    while (i < needle.len and j < haystack.len) {
        const x = needle[i];
        const y = haystack[j];
        if (x == y) shared += 1;
        if (x <= y) i += 1;
        if (x >= y) j += 1;
    }
    return @as(f64, @floatFromInt(shared)) / @as(f64, @floatFromInt(needle.len));
}

const Fingerprints = struct {
    full: []const u128,
    prompt: []const u128,
    target: []const u128,
    scored: ?[]const u128,

    fn coverage(self: Fingerprints, other: Fingerprints) f64 {
        return @max(containment(self.full, other.full), containment(self.prompt, other.full), containment(self.target, other.full), if (self.scored) |s| containment(s, other.full) else 0);
    }
};

const Record = struct {
    job: []const u8,
    job_sha256: Digest,
    role: data.Role,
    source: data.Source,
    terms: []const u8,
    revision: []const u8,
    debug_id: ?[]const u8,
    seed: u64,
    group_sha256: Digest,
    source_sha256: Digest,
    offset: usize,
    prompt_tokens: usize,
    continuation_offset: usize,
    scored_tokens: usize,
    window_sha256: Digest,
    prompt_sha256: Digest,
    continuation_sha256: Digest,
    scored_sha256: Digest,
    role_mask_sha256: Digest,
    scored_mask_sha256: Digest,
    unique_shingles: usize,
    shingles_sha256: Digest,
};

const Status = enum { paired, distinct, family_conflict, duplicate, near_duplicate, review };
fn classify(same_role: bool, same_group: bool, exact: bool, overlap: f64) Status {
    if (same_group) return if (same_role) .paired else .family_conflict;
    if (exact) return .duplicate;
    if (overlap >= near_threshold) return .near_duplicate;
    return if (overlap >= review_threshold) .review else .distinct;
}

fn equal(x: Digest, y: Digest) bool {
    return std.mem.eql(u8, &x, &y);
}

fn less(_: void, x: []const u8, y: []const u8) bool {
    return std.mem.lessThan(u8, x, y);
}

pub fn main(init: std.process.Init) !void {
    comptime std.debug.assert(@import("builtin").cpu.arch.endian() == .little);
    const a = init.arena.allocator();
    const io = init.io;
    const cwd = std.Io.Dir.cwd();
    var jobs = try cwd.openDir(io, "jobs/p8", .{ .iterate = true });
    defer jobs.close(io);
    var iter = jobs.iterate();
    var files: std.ArrayList([]const u8) = .empty;
    while (try iter.next(io)) |entry| {
        if (entry.kind != .file or !std.mem.endsWith(u8, entry.name, ".json")) continue;
        try files.append(a, try a.dupe(u8, entry.name));
    }
    std.mem.sort([]const u8, files.items, {}, less);
    const generator = sha(try cwd.readFileAlloc(io, "src/conversion/phase8_data.zig", a, .limited(1024 * 1024)));
    var tok = try data.tokenizer(a, io);
    defer tok.deinit();
    var records: std.ArrayList(Record) = .empty;
    var sets: std.ArrayList(Fingerprints) = .empty;
    var counts: [3]usize = @splat(0);
    var groups: [3]usize = @splat(0);
    var unique: [3]usize = @splat(0);
    for (files.items) |name| {
        const raw = try jobs.readFileAlloc(io, name, a, .limited(1024 * 1024));
        const j = try std.json.parseFromSliceLeaky(Job, a, raw, .{});
        try j.check(j.mode);
        if (j.mode != .eval and j.mode != .trace) continue;
        const role: usize = switch (j.role) {
            .calibration_fit => 0,
            .calibration_val => 1,
            .dev => 2,
            .confirm => return error.ConfirmationSealed,
        };
        const job_hash = sha(raw);
        if (j.source == .p6_debug and (!std.mem.eql(u8, name, "web-debug.json") or
            !std.mem.eql(u8, &job_hash, "2ecd374a7ff7a300e50d29475bb5cb0185440ca4fc5703ab967b8930a99f0596"))) return error.UnapprovedDebugWindow;
        var arena = std.heap.ArenaAllocator.init(init.gpa);
        defer arena.deinit();
        const w = data.make(arena.allocator(), io, &tok, j.source, j.n, j.seed, j.debug_id) catch |err| {
            std.debug.print("Cannot audit {s}: {s}\n", .{ name, @errorName(err) });
            return err;
        };
        const scored = j.limit orelse 512;
        if (w.ids.len != j.n + 512 or w.roles.len != w.ids.len) return error.BadWindow;
        const ids = sha(std.mem.sliceAsBytes(w.ids));
        var first_family = true;
        var first_window = true;
        for (records.items) |other| {
            if (equal(other.group_sha256, w.group)) first_family = false;
            if (equal(other.window_sha256, ids)) first_window = false;
        }
        counts[role] += 1;
        groups[role] += @intFromBool(first_family);
        unique[role] += @intFromBool(first_window);
        const full = try fingerprint(a, w.ids);
        try sets.append(a, .{
            .full = full,
            .prompt = try fingerprint(a, w.ids[0..j.n]),
            .target = try fingerprint(a, w.ids[j.n..]),
            .scored = if (scored >= width and scored < 512) try fingerprint(a, w.ids[j.n..][0..scored]) else null,
        });
        try records.append(a, .{
            .job = name,
            .job_sha256 = job_hash,
            .role = j.role,
            .source = j.source,
            .terms = switch (j.source) {
                .zig_ast => "MIT, local Homebrew Zig distribution",
                .p6_debug => "FineWeb-Edu historical dev fixture, debugging only, no redistribution. Upstream terms not reverified",
                else => "Local synthetic template, diagnostic use",
            },
            .revision = switch (j.source) {
                .zig_ast => "ziglang/zig 0.17.1 std/zig/AstGen.zig",
                .p6_debug => "phase6_dev_manifest.json SHA256 a92e3c74077ff28e60f78ab57ca746786c8f9c6926da861f6a1fb97338681312",
                else => &generator,
            },
            .debug_id = j.debug_id,
            .seed = j.seed,
            .group_sha256 = w.group,
            .source_sha256 = w.source,
            .offset = w.offset,
            .prompt_tokens = j.n,
            .continuation_offset = w.offset + j.n,
            .scored_tokens = scored,
            .window_sha256 = ids,
            .prompt_sha256 = sha(std.mem.sliceAsBytes(w.ids[0..j.n])),
            .continuation_sha256 = sha(std.mem.sliceAsBytes(w.ids[j.n..])),
            .scored_sha256 = sha(std.mem.sliceAsBytes(w.ids[j.n..][0..scored])),
            .role_mask_sha256 = sha(w.roles),
            .scored_mask_sha256 = sha(w.roles[0 .. j.n + scored]),
            .unique_shingles = full.len,
            .shingles_sha256 = sha(std.mem.sliceAsBytes(full)),
        });
    }
    for (counts) |n| if (n == 0) return error.MissingPartition;
    const Pair = struct { a: usize, b: usize, status: Status, exact_window: bool, cross_split: bool, containment_max: f64 };
    var pairs: std.ArrayList(Pair) = .empty;
    var rejected: usize = 0;
    var cross: usize = 0;
    var worst: f64 = 0;
    for (records.items, 0..) |x, i| {
        for (records.items[0..i], 0..) |y, j| {
            const overlap = @max(sets.items[i].coverage(sets.items[j]), sets.items[j].coverage(sets.items[i]));
            const window = equal(x.window_sha256, y.window_sha256);
            const exact = window or equal(x.source_sha256, y.source_sha256) or equal(x.prompt_sha256, y.prompt_sha256) or
                equal(x.continuation_sha256, y.continuation_sha256) or equal(x.scored_sha256, y.scored_sha256);
            const status = classify(x.role == y.role, equal(x.group_sha256, y.group_sha256), exact, overlap);
            if (x.role != y.role) {
                cross += 1;
                worst = @max(worst, overlap);
            }
            if (status != .paired and status != .distinct) {
                std.debug.print("Reject {s}, {s}: {s} ({d})\n", .{ x.job, y.job, @tagName(status), overlap });
                rejected += 1;
            }
            try pairs.append(a, .{ .a = i, .b = j, .status = status, .exact_window = window, .cross_split = x.role != y.role, .containment_max = overlap });
        }
    }
    const report = try std.json.Stringify.valueAlloc(a, .{
        .schema = "phase8-split-v1",
        .scope = "calibration and development only",
        .tokenizer_sha256 = data.tokenizer_sha,
        .template = "none, direct text tokens",
        .generator_sha256 = &generator,
        .encoding = "u32 LE tokens, u8 roles, token offsets, 512 continuation tokens",
        .shingles = "unique 13-token SHA256 prefixes (128 bits), maximum directed containment of prompt, full window, continuation and scored suffix (when at least 13) against opposite full window",
        .near_threshold = near_threshold,
        .review_threshold = review_threshold,
        .roles = .{ "calibration_fit", "calibration_val", "dev" },
        .jobs = counts,
        .families = groups,
        .distinct_windows = unique,
        .cross_split_pairs = cross,
        .max_cross_split_overlap = worst,
        .rejected_pairs = rejected,
        .records = records.items,
        .pairs = pairs.items,
    }, .{});
    const digest = sha(report);
    const path = try std.fmt.allocPrint(a, "zig-out/phase8/split-{s}.json", .{digest});
    try cwd.writeFile(io, .{ .sub_path = path, .data = report });
    std.debug.print("{s} jobs={any} families={any} unique={any} cross={d} max={d} rejected={d}\n", .{ path, counts, groups, unique, cross, worst, rejected });
    if (rejected != 0) return error.UnsafeSplit;
}

test "P8-split crossing families and exact, nested or perturbed duplicates fail" {
    const t = std.testing;
    try t.expectEqual(Status.family_conflict, classify(false, true, false, 0));
    try t.expectEqual(Status.paired, classify(true, true, true, 1));
    try t.expectEqual(Status.duplicate, classify(false, false, true, 0));
    try t.expectEqual(Status.review, classify(false, false, false, review_threshold));
    var ids: [100]u32 = undefined;
    for (&ids, 0..) |*v, i| v.* = @intCast(i);
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const input = try fingerprint(a, &ids);
    const nested = try fingerprint(a, ids[17..67]);
    try t.expectEqual(1.0, containment(nested, input));
    ids[30] = 100;
    const changed = try fingerprint(a, &ids);
    try t.expectEqual(Status.near_duplicate, classify(false, false, false, containment(changed, input)));
    try t.expectEqual(Status.distinct, classify(false, false, false, containment(input, try fingerprint(a, &@as([32]u32, @splat(0))))));
}
