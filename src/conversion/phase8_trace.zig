const std = @import("std");
const Io = std.Io;
const Allocator = std.mem.Allocator;
const Sha = std.crypto.hash.sha2.Sha256;

pub const Digest = [64]u8;

pub fn validateHash(hash: Digest) !void {
    var nonzero = false;
    for (hash) |c| {
        if (!std.ascii.isDigit(c) and !(c >= 'a' and c <= 'f')) return error.InvalidIdentity;
        nonzero = nonzero or c != '0';
    }
    if (!nonzero) return error.InvalidIdentity;
}

pub const Meta = struct {
    model: Digest,
    binary: Digest,
    config: Digest,
    source: Digest,
    group: Digest,
    tokens: Digest,
    mask: Digest,
    split: enum { calibration_fit, calibration_val, dev },
    trajectory: enum { own, teacher_kv } = .own,
    position: enum { compact, end, center } = .compact,
    start: usize = 256,
    middle: usize,
    tail: usize = 512,
    d: usize,
    k: usize,
    c: usize = 4,
    depth: usize = 3,
    layer: usize = 3,
    heads: usize = 1,
    layout: enum { post_split_x_raw_k_projected_v_row_major } = .post_split_x_raw_k_projected_v_row_major,
    phase: enum { relative_to_middle } = .relative_to_middle,
    mask_policy: enum { all_complete_groups } = .all_complete_groups,
    precision: enum { hint8_pc_int8_kv, hint8_pc_fp32_kv } = .hint8_pc_int8_kv,
    teacher_forced: bool = true,
    post_rope: bool = false,
    post_k_norm: bool = false,

    pub fn validate(m: Meta) !void {
        for ([_]Digest{ m.model, m.binary, m.config, m.source, m.group, m.tokens, m.mask }) |h| try validateHash(h);
        if (!m.teacher_forced or m.post_rope or m.post_k_norm) return error.InvalidConvention;
        if (m.trajectory == .teacher_kv and m.split != .dev) return error.OracleForbidden;
        if (m.c != 2 and m.c != 4 and m.c != 8) return error.InvalidDimensions;
        if (m.d == 0 or m.d > 32768 or m.k == 0 or m.k > 16384 or m.heads == 0 or m.k % m.heads != 0 or
            m.depth == 0 or m.layer < m.depth or m.layer >= 64 or m.middle == 0 or m.middle % m.c != 0 or
            m.start +| m.middle +| m.tail > 262144) return error.InvalidDimensions;
    }

    pub fn compatible(m: Meta, other: Meta) bool {
        return std.mem.eql(u8, &m.binary, &other.binary) and std.mem.eql(u8, &m.model, &other.model) and std.mem.eql(u8, &m.config, &other.config) and
            m.d == other.d and m.k == other.k and m.c == other.c and m.heads == other.heads and
            m.depth == other.depth and m.layer == other.layer and m.precision == other.precision and m.position == other.position;
    }

    pub fn payloadBytes(m: Meta) !usize {
        try m.validate();
        return 4 * (m.middle * (m.d + 2 * m.k) + 2 * m.k * (m.middle / m.c));
    }
};

pub fn sha(bytes: []const u8) [32]u8 {
    var digest: [32]u8 = undefined;
    Sha.hash(bytes, &digest, .{});
    return digest;
}

pub fn finite(xs: anytype) !void {
    for (xs) |x| if (!std.math.isFinite(x)) return error.NonFinite;
}

// Offsets are relative to the payload. Every tensor has a fixed order and must
// begin immediately after its predecessor, including empty optional tensors.
pub fn Archive(comptime Header: type, comptime n: usize, comptime magic: *const [8]u8) type {
    if (@import("builtin").target.cpu.arch.endian() != .little) @compileError("P8 requires little endian");
    return struct {
        const Descriptor = struct { offset: usize, bytes: usize, sha256: Digest };
        const Envelope = struct {
            version: u8,
            dtype: enum { f32_le },
            meta: Header,
            tensors: [n]Descriptor,
        };
        file: Io.File,
        data_start: usize,
        header: Envelope,

        pub fn write(a: Allocator, io: Io, path: []const u8, meta: Header, tensors: [n][]const f32) !Digest {
            var h: Envelope = .{ .version = 1, .dtype = .f32_le, .meta = meta, .tensors = undefined };
            var cursor: usize = 0;
            for (tensors, &h.tensors) |t, *entry| {
                try finite(t);
                const bytes = std.mem.sliceAsBytes(t);
                entry.* = .{ .offset = cursor, .bytes = bytes.len, .sha256 = std.fmt.bytesToHex(sha(bytes), .lower) };
                cursor += bytes.len;
            }
            const json = try std.json.Stringify.valueAlloc(a, h, .{});
            defer a.free(json);
            if (json.len > 65536) return error.InvalidHeader;
            var prefix: [44]u8 = undefined;
            @memcpy(prefix[0..8], magic);
            std.mem.writeInt(u32, prefix[8..12], @intCast(json.len), .little);
            prefix[12..44].* = sha(json);
            const file = try Io.Dir.cwd().createFile(io, path, .{ .exclusive = true });
            defer file.close(io);
            var digest = Sha.init(.{});
            try file.writeStreamingAll(io, &prefix);
            digest.update(&prefix);
            try file.writeStreamingAll(io, json);
            digest.update(json);
            for (tensors) |t| {
                const b = std.mem.sliceAsBytes(t);
                try file.writeStreamingAll(io, b);
                digest.update(b);
            }
            return std.fmt.bytesToHex(digest.finalResult(), .lower);
        }

        pub fn open(a: Allocator, io: Io, path: []const u8) !@This() {
            const file = try Io.Dir.cwd().openFile(io, path, .{});
            errdefer file.close(io);
            var prefix: [44]u8 = undefined;
            if (try file.readPositionalAll(io, &prefix, 0) != prefix.len or !std.mem.eql(u8, prefix[0..8], magic)) return error.InvalidHeader;
            const size = std.mem.readInt(u32, prefix[8..12], .little);
            if (size == 0 or size > 65536) return error.InvalidHeader;
            const bytes = try a.alloc(u8, size);
            defer a.free(bytes);
            if (try file.readPositionalAll(io, bytes, prefix.len) != size or !std.mem.eql(u8, &sha(bytes), prefix[12..44])) return error.InvalidHeader;
            const parsed = try std.json.parseFromSlice(Envelope, a, bytes, .{});
            defer parsed.deinit();
            const h = parsed.value;
            if (h.version != 1) return error.InvalidHeader;
            const canonical = try std.json.Stringify.valueAlloc(a, h, .{});
            defer a.free(canonical);
            if (!std.mem.eql(u8, canonical, bytes)) return error.InvalidHeader;
            const start = prefix.len + size;
            var cursor: usize = 0;
            for (h.tensors) |entry| {
                if (entry.offset != cursor or entry.bytes % 4 != 0) return error.InvalidLayout;
                cursor = try std.math.add(usize, cursor, entry.bytes);
            }
            if (try file.length(io) != try std.math.add(usize, start, cursor)) return error.InvalidLayout;
            return .{ .file = file, .data_start = start, .header = h };
        }

        pub fn read(self: @This(), io: Io, tensors: [n][]f32) !void {
            for (self.header.tensors, tensors) |entry, t| {
                const bytes = std.mem.sliceAsBytes(t);
                if (entry.bytes != bytes.len or try self.file.readPositionalAll(io, bytes, self.data_start + entry.offset) != bytes.len) return error.InvalidLayout;
                if (!std.mem.eql(u8, &std.fmt.bytesToHex(sha(bytes), .lower), &entry.sha256)) return error.PayloadMismatch;
                try finite(t);
            }
        }
    };
}

const Shard = Archive(Meta, 5, "RF8TRACE");

pub const Pair = struct {
    allocator: Allocator,
    meta: Meta,
    storage: []f32,
    x: []f32,
    tk: []f32,
    tv: []f32,
    fk: []f32,
    fv: []f32,

    pub fn init(a: Allocator, m: Meta) !Pair {
        const bytes = try m.payloadBytes();
        if (bytes > 1 << 31) return error.SplitTraceIntoShards;
        const data = try a.alloc(f32, bytes / 4);
        // Missing writes must invalidate a pair instead of contributing zeros.
        @memset(data, std.math.nan(f32));
        const x = m.middle * m.d;
        const y = m.middle * m.k;
        const z = y / m.c;
        return .{ .allocator = a, .meta = m, .storage = data, .x = data[0..x], .tk = data[x..][0..y], .tv = data[x + y ..][0..y], .fk = data[x + 2 * y ..][0..z], .fv = data[x + 2 * y + z ..][0..z] };
    }

    pub fn deinit(p: *Pair) void {
        p.allocator.free(p.storage);
        p.* = undefined;
    }

    pub fn validate(p: Pair) !void {
        const m = p.meta;
        if (p.storage.len * 4 != try m.payloadBytes() or p.x.len != m.middle * m.d or p.tk.len != m.middle * m.k or
            p.tv.len != p.tk.len or p.fk.len != p.tk.len / m.c or p.fv.len != p.fk.len) return error.InvalidDimensions;
        try finite(p.storage);
    }

    pub fn save(p: Pair, io: Io, path: []const u8) !Digest {
        try p.validate();
        return Shard.write(p.allocator, io, path, p.meta, .{ p.x, p.tk, p.tv, p.fk, p.fv });
    }

    pub fn inspect(a: Allocator, io: Io, path: []const u8) !Meta {
        const shard = try Shard.open(a, io, path);
        defer shard.file.close(io);
        const m = shard.header.meta;
        if (shard.data_start + try m.payloadBytes() != try shard.file.length(io)) return error.InvalidLayout;
        return m;
    }

    pub fn load(a: Allocator, io: Io, path: []const u8, expected: ?Meta) !Pair {
        const shard = try Shard.open(a, io, path);
        defer shard.file.close(io);
        const m = shard.header.meta;
        if (expected) |e| if (!std.meta.eql(e, m)) return error.IncompatibleTrajectory;
        if (shard.data_start + try m.payloadBytes() != try shard.file.length(io)) return error.InvalidLayout;
        var p = try Pair.init(a, m);
        errdefer p.deinit();
        try shard.read(io, .{ p.x, p.tk, p.tv, p.fk, p.fv });
        return p;
    }
};

pub fn testMeta() Meta {
    return .{
        .model = @splat('1'),
        .binary = @splat('2'),
        .config = @splat('3'),
        .source = @splat('4'),
        .group = @splat('5'),
        .tokens = @splat('6'),
        .mask = @splat('7'),
        .split = .calibration_fit,
        .middle = 16,
        .d = 3,
        .k = 2,
        .c = 2,
    };
}

test "P8-C trace requires complete pairs and authenticates metadata and payload" {
    const t = std.testing;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var buf: [128]u8 = undefined;
    const path = try std.fmt.bufPrint(&buf, ".zig-cache/tmp/{s}/test.trace", .{tmp.sub_path});
    var p = try Pair.init(t.allocator, testMeta());
    defer p.deinit();
    try t.expectError(error.NonFinite, p.save(t.io, path));
    for (p.storage, 0..) |*x, i| x.* = @floatFromInt(i);
    const digest = try p.save(t.io, path);
    var copy = try Pair.load(t.allocator, t.io, path, p.meta);
    defer copy.deinit();
    try t.expectEqualSlices(f32, p.storage, copy.storage);
    try t.expectError(error.PathAlreadyExists, p.save(t.io, path));
    var other = p.meta;
    other.position = .center;
    try t.expectError(error.IncompatibleTrajectory, Pair.load(t.allocator, t.io, path, other));
    other = p.meta;
    other.model = @splat('8');
    try t.expectError(error.IncompatibleTrajectory, Pair.load(t.allocator, t.io, path, other));
    const raw = try Io.Dir.cwd().readFileAlloc(t.io, path, t.allocator, .unlimited);
    defer t.allocator.free(raw);
    try t.expectEqual(digest, std.fmt.bytesToHex(sha(raw), .lower));
    raw[raw.len - 1] ^= 1;
    try Io.Dir.cwd().writeFile(t.io, .{ .sub_path = path, .data = raw });
    try t.expectError(error.PayloadMismatch, Pair.load(t.allocator, t.io, path, null));
    try Io.Dir.cwd().writeFile(t.io, .{ .sub_path = path, .data = raw[0 .. raw.len - 1] });
    try t.expectError(error.InvalidLayout, Pair.load(t.allocator, t.io, path, null));
}
