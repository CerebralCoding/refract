const std = @import("std");
const builtin = @import("builtin");
const tokenizer = @import("../model/tokenizer.zig");

pub const Origin = tokenizer.PromptOrigin;
pub const PromptSpan = tokenizer.PromptSpan;

pub const Error = error{
    SyntaxError,
    UnsupportedFeature,
    CompileLimitExceeded,
    StepLimitExceeded,
    MemoryLimitExceeded,
    OutputLimitExceeded,
    RecursionLimitExceeded,
    RangeLimitExceeded,
    TypeError,
    ValueError,
    DivisionByZero,
    ZeroSliceStep,
    UnknownFilter,
    UnknownTest,
    TemplateRaised,
    InvalidUtf8,
    InvalidJson,
} || std.mem.Allocator.Error;

pub const Limits = struct {
    max_compile_steps: usize = 200_000,
    max_render_steps: usize = 2_000_000,
    max_output_bytes: usize = 4 * 1024 * 1024,
    max_string_bytes: usize = 2 * 1024 * 1024,
    max_call_depth: usize = 64,
    max_arena_bytes: usize = 32 * 1024 * 1024,
    max_range_items: usize = 100_000,
    max_parse_depth: usize = 128,
};

pub const CompileOptions = struct {
    trim_blocks: bool = true,
    lstrip_blocks: bool = true,
    limits: Limits = .{},
};

pub const RenderOptions = struct {
    limits: Limits = .{},
    now_utc_seconds: ?i64 = null,
    diagnostic: ?*Diagnostic = null,
};

pub const Diagnostic = struct {
    line: usize = 1,
    col: usize = 1,
    message: []u8 = &.{},

    pub fn deinit(self: *Diagnostic, allocator: std.mem.Allocator) void {
        if (self.message.len > 0) allocator.free(self.message);
        self.message = &.{};
        self.line = 1;
        self.col = 1;
    }

    pub fn set(self: *Diagnostic, allocator: std.mem.Allocator, line: usize, col: usize, msg: []const u8) void {
        if (self.message.len > 0) allocator.free(self.message);
        self.line = line;
        self.col = col;
        self.message = allocator.dupe(u8, msg) catch &.{};
    }
};

pub const RenderResult = struct {
    text: []u8,
    spans: []PromptSpan,

    pub fn deinit(self: *RenderResult, allocator: std.mem.Allocator) void {
        allocator.free(self.text);
        allocator.free(self.spans);
        self.text = &.{};
        self.spans = &.{};
    }
};

pub const OriginRun = struct {
    len: usize,
    origin: Origin,
};

pub const JString = struct {
    bytes: []const u8,
    uniform_origin: Origin = .template,
    runs: []const OriginRun = &.{},
    safe: bool = false,

    pub fn fromLiteral(bytes: []const u8) JString {
        return .{ .bytes = bytes, .uniform_origin = .template, .runs = &.{} };
    }

    pub fn fromOrigin(bytes: []const u8, origin: Origin) JString {
        return .{ .bytes = bytes, .uniform_origin = origin, .runs = &.{} };
    }

    pub fn originAtByte(self: JString, byte_idx: usize) Origin {
        if (self.runs.len == 0) return self.uniform_origin;
        var off: usize = 0;
        for (self.runs) |r| {
            if (byte_idx < off + r.len) return r.origin;
            off += r.len;
        }
        return self.uniform_origin;
    }

    /// Returns the least-trusted origin present anywhere in this string
    /// (`.input` > `.assistant` > `.template`) to prevent provenance laundering.
    pub fn worstOrigin(self: JString) Origin {
        if (self.runs.len == 0) return self.uniform_origin;
        var worst: Origin = .template;
        for (self.runs) |r| {
            if (r.len == 0) continue;
            switch (r.origin) {
                .input => return .input,
                .assistant => worst = .assistant,
                .template => {},
            }
        }
        return worst;
    }
};

const OriginCursor = struct {
    s: JString,
    run_idx: usize = 0,
    run_start: usize = 0,

    fn init(s: JString) OriginCursor {
        return .{ .s = s };
    }

    fn initReverse(s: JString) OriginCursor {
        if (s.runs.len == 0) return .{ .s = s };
        var total: usize = 0;
        for (s.runs) |r| total += r.len;
        const last_idx = s.runs.len - 1;
        return .{
            .s = s,
            .run_idx = last_idx,
            .run_start = total - s.runs[last_idx].len,
        };
    }

    fn at(self: *OriginCursor, byte_idx: usize) Origin {
        if (self.s.runs.len == 0) return self.s.uniform_origin;
        while (self.run_idx < self.s.runs.len) {
            const run = self.s.runs[self.run_idx];
            const run_end = self.run_start + run.len;
            if (byte_idx < run_end) return run.origin;
            self.run_start = run_end;
            self.run_idx += 1;
        }
        return self.s.uniform_origin;
    }

    fn atReverse(self: *OriginCursor, byte_idx: usize) Origin {
        if (self.s.runs.len == 0) return self.s.uniform_origin;
        while (byte_idx < self.run_start and self.run_idx > 0) {
            self.run_idx -= 1;
            self.run_start -= self.s.runs[self.run_idx].len;
        }
        return self.s.runs[self.run_idx].origin;
    }
};

pub const DictEntry = struct {
    key: Value,
    value: Value,
};

pub const JList = struct {
    items: std.ArrayList(Value) = .empty,
    is_tuple: bool = false,
};

pub const JDict = struct {
    entries: std.ArrayList(DictEntry) = .empty,
    str_index: std.StringHashMapUnmanaged(usize) = .empty,

    pub fn put(self: *JDict, alloc: std.mem.Allocator, key: Value, val: Value) std.mem.Allocator.Error!void {
        if (key == .string) {
            if (self.str_index.get(key.string.bytes)) |idx| {
                self.entries.items[idx].value = val;
                return;
            }
            const idx = self.entries.items.len;
            try self.entries.append(alloc, .{ .key = key, .value = val });
            try self.str_index.put(alloc, key.string.bytes, idx);
            return;
        }
        for (self.entries.items) |*e| {
            if (valuesEqualSimple(e.key, key)) {
                e.value = val;
                return;
            }
        }
        try self.entries.append(alloc, .{ .key = key, .value = val });
    }

    pub fn putStr(self: *JDict, alloc: std.mem.Allocator, key: []const u8, val: Value) std.mem.Allocator.Error!void {
        try self.put(alloc, .{ .string = JString.fromLiteral(key) }, val);
    }

    pub fn get(self: *const JDict, key: Value) ?Value {
        if (key == .string) {
            const idx = self.str_index.get(key.string.bytes) orelse return null;
            return self.entries.items[idx].value;
        }
        for (self.entries.items) |e| {
            if (valuesEqualSimple(e.key, key)) return e.value;
        }
        return null;
    }

    pub fn getStr(self: *const JDict, key: []const u8) ?Value {
        const idx = self.str_index.get(key) orelse return null;
        return self.entries.items[idx].value;
    }

    pub fn contains(self: *const JDict, key: Value) bool {
        return self.get(key) != null;
    }
};

pub const JRange = struct {
    start: i64,
    stop: i64,
    step: i64,

    pub fn length(self: JRange) usize {
        const start128: i128 = self.start;
        const stop128: i128 = self.stop;
        const step128: i128 = self.step;
        if (step128 > 0) {
            if (start128 >= stop128) return 0;
            const diff: i128 = stop128 - start128 - 1;
            const count: i128 = @divFloor(diff, step128) + 1;
            return @intCast(@min(count, @as(i128, std.math.maxInt(usize))));
        } else if (step128 < 0) {
            if (start128 <= stop128) return 0;
            const diff: i128 = start128 - stop128 - 1;
            const count: i128 = @divFloor(diff, -step128) + 1;
            return @intCast(@min(count, @as(i128, std.math.maxInt(usize))));
        }
        return 0;
    }

    pub fn itemAt(self: JRange, idx: usize) i64 {
        const v: i128 = @as(i128, self.start) + @as(i128, @intCast(idx)) * @as(i128, self.step);
        return @intCast(v);
    }
};

pub const BuiltinFn = enum {
    range,
    namespace,
    raise_exception,
    strftime_now,
    dict,
    caller,
};

pub const BoundMethod = struct {
    receiver: *const Value,
    name: []const u8,
};

pub const MacroValue = struct {
    def: *const MacroDef,
    closure: ?*Frame,
};

pub const CallerValue = struct {
    params: []const MacroParam,
    body: []const Stmt,
    closure: ?*Frame,
};

pub const Value = union(enum) {
    undefined_val: []const u8,
    none,
    bool_val: bool,
    int: i64,
    bigint: []const u8,
    float: f64,
    string: JString,
    list: *JList,
    dict: *JDict,
    namespace: *JDict,
    range: JRange,
    macro: MacroValue,
    caller: CallerValue,
    builtin_fn: BuiltinFn,
    bound_method: BoundMethod,

    pub fn isTruthy(self: Value) bool {
        return switch (self) {
            .undefined_val, .none => false,
            .bool_val => |b| b,
            .int => |n| n != 0,
            .bigint => |s| !isZeroDecimal(s),
            .float => |f| f != 0.0,
            .string => |s| s.bytes.len > 0,
            .list => |l| l.items.items.len > 0,
            .dict => |d| d.entries.items.len > 0,
            .namespace => true,
            .range => |r| r.length() > 0,
            .macro, .caller, .builtin_fn, .bound_method => true,
        };
    }
};

fn isZeroDecimal(s: []const u8) bool {
    for (s) |c| {
        if (c == '-' or c == '+') continue;
        if (c != '0') return false;
    }
    return true;
}

/// Converts a parsed `std.json.Value` into a Jinja `Value` allocated inside `arena`,
/// copying leaf strings so the result outlives the source `std.json.Value`.
pub fn valueFromJson(
    arena: std.mem.Allocator,
    jval: std.json.Value,
    origin: Origin,
) std.mem.Allocator.Error!Value {
    return valueFromJsonImpl(arena, jval, origin, true);
}

/// Converts a parsed `std.json.Value` into a Jinja `Value` allocated inside `arena`,
/// borrowing leaf string/key slices directly (zero string dupes; caller guarantees
/// `jval`'s backing buffers outlive `arena` / the render call).
pub fn valueFromJsonBorrowed(
    arena: std.mem.Allocator,
    jval: std.json.Value,
    origin: Origin,
) std.mem.Allocator.Error!Value {
    return valueFromJsonImpl(arena, jval, origin, false);
}

fn valueFromJsonImpl(
    arena: std.mem.Allocator,
    jval: std.json.Value,
    origin: Origin,
    comptime copy_strings: bool,
) std.mem.Allocator.Error!Value {
    return switch (jval) {
        .null => .none,
        .bool => |b| .{ .bool_val = b },
        .integer => |n| .{ .int = n },
        .float => |f| .{ .float = f },
        .number_string => |s| blk: {
            if (std.fmt.parseInt(i64, s, 10)) |n| {
                break :blk .{ .int = n };
            } else |_| {
                if (std.mem.indexOfAny(u8, s, ".eE") != null) {
                    const f = std.fmt.parseFloat(f64, s) catch 0.0;
                    break :blk .{ .float = f };
                }
                const str = if (copy_strings) try arena.dupe(u8, s) else s;
                break :blk .{ .bigint = str };
            }
        },
        .string => |s| .{ .string = JString.fromOrigin(if (copy_strings) try arena.dupe(u8, s) else s, origin) },
        .array => |arr| blk: {
            const list = try arena.create(JList);
            list.* = .{};
            try list.items.ensureTotalCapacity(arena, arr.items.len);
            for (arr.items) |elem| {
                list.items.appendAssumeCapacity(try valueFromJsonImpl(arena, elem, origin, copy_strings));
            }
            break :blk .{ .list = list };
        },
        .object => |obj| blk: {
            const dict = try arena.create(JDict);
            dict.* = .{};
            const n = obj.count();
            if (n > 0) {
                try dict.entries.ensureTotalCapacity(arena, n);
                try dict.str_index.ensureTotalCapacity(arena, @intCast(n));
            }
            var it = obj.iterator();
            while (it.next()) |kv| {
                const k = if (copy_strings) try arena.dupe(u8, kv.key_ptr.*) else kv.key_ptr.*;
                const v = try valueFromJsonImpl(arena, kv.value_ptr.*, origin, copy_strings);
                try dict.put(arena, .{ .string = JString.fromOrigin(k, origin) }, v);
            }
            break :blk .{ .dict = dict };
        },
    };
}

// ============================================================================
// Metered Backing Allocator (Hard Anti-DoS Memory Cap)
// ============================================================================

const MeteredAllocator = struct {
    child: std.mem.Allocator,
    limit: usize,
    used: usize = 0,
    exceeded: bool = false,

    fn allocator(self: *MeteredAllocator) std.mem.Allocator {
        return .{
            .ptr = self,
            .vtable = &vtable,
        };
    }

    const vtable = std.mem.Allocator.VTable{
        .alloc = allocFn,
        .resize = resizeFn,
        .remap = remapFn,
        .free = freeFn,
    };

    fn allocFn(ctx: *anyopaque, len: usize, alignment: std.mem.Alignment, ret_addr: usize) ?[*]u8 {
        const self: *MeteredAllocator = @ptrCast(@alignCast(ctx));
        const next_used = std.math.add(usize, self.used, len) catch {
            self.exceeded = true;
            return null;
        };
        if (next_used > self.limit) {
            self.exceeded = true;
            return null;
        }
        const ptr = self.child.rawAlloc(len, alignment, ret_addr) orelse return null;
        self.used = next_used;
        return ptr;
    }

    fn resizeFn(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, new_len: usize, ret_addr: usize) bool {
        const self: *MeteredAllocator = @ptrCast(@alignCast(ctx));
        if (new_len > memory.len) {
            const delta = new_len - memory.len;
            const next_used = std.math.add(usize, self.used, delta) catch {
                self.exceeded = true;
                return false;
            };
            if (next_used > self.limit) {
                self.exceeded = true;
                return false;
            }
            if (!self.child.rawResize(memory, alignment, new_len, ret_addr)) return false;
            self.used = next_used;
            return true;
        }
        if (!self.child.rawResize(memory, alignment, new_len, ret_addr)) return false;
        self.used -|= (memory.len - new_len);
        return true;
    }

    fn remapFn(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, new_len: usize, ret_addr: usize) ?[*]u8 {
        const self: *MeteredAllocator = @ptrCast(@alignCast(ctx));
        if (new_len > memory.len) {
            const delta = new_len - memory.len;
            const next_used = std.math.add(usize, self.used, delta) catch {
                self.exceeded = true;
                return null;
            };
            if (next_used > self.limit) {
                self.exceeded = true;
                return null;
            }
            const ptr = self.child.rawRemap(memory, alignment, new_len, ret_addr) orelse return null;
            self.used = next_used;
            return ptr;
        }
        const ptr = self.child.rawRemap(memory, alignment, new_len, ret_addr) orelse return null;
        self.used -|= (memory.len - new_len);
        return ptr;
    }

    fn freeFn(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, ret_addr: usize) void {
        const self: *MeteredAllocator = @ptrCast(@alignCast(ctx));
        self.child.rawFree(memory, alignment, ret_addr);
        self.used -|= memory.len;
    }
};

// ============================================================================
// Unicode Whitespace & Safe Non-Overrunning UTF-8 Helpers
// ============================================================================

/// Exact Python 3 `str.isspace()` Unicode whitespace predicate.
pub fn isPythonSpace(cp: u21) bool {
    return switch (cp) {
        0x0009...0x000D, // \t, \n, \v, \f, \r
        0x001C...0x0020, // FS, GS, RS, US, SPACE
        0x0085, // NEL
        0x00A0, // NBSP
        0x1680, // OGHAM SPACE MARK
        0x2000...0x200A, // EN QUAD .. HAIR SPACE
        0x2028, // LINE SEPARATOR
        0x2029, // PARAGRAPH SEPARATOR
        0x202F, // NARROW NO-BREAK SPACE
        0x205F, // MEDIUM MATHEMATICAL SPACE
        0x3000, // IDEOGRAPHIC SPACE
        => true,
        else => false,
    };
}

const Utf8Char = struct {
    cp: u21,
    len: usize,
    valid: bool,
};

fn decodeUtf8At(bytes: []const u8, pos: usize) Utf8Char {
    if (pos >= bytes.len) return .{ .cp = 0, .len = 0, .valid = false };
    const seq_len = std.unicode.utf8ByteSequenceLength(bytes[pos]) catch {
        return .{ .cp = bytes[pos], .len = 1, .valid = false };
    };
    if (seq_len > bytes.len - pos) {
        return .{ .cp = bytes[pos], .len = 1, .valid = false };
    }
    const cp = std.unicode.utf8Decode(bytes[pos .. pos + seq_len]) catch {
        return .{ .cp = bytes[pos], .len = 1, .valid = false };
    };
    return .{ .cp = cp, .len = seq_len, .valid = true };
}

fn trimLeftPythonSpace(s: []const u8) usize {
    var pos: usize = 0;
    while (pos < s.len) {
        const b = s[pos];
        if (b < 0x80) {
            if (!isPythonSpace(b)) break;
            pos += 1;
            continue;
        }
        const ch = decodeUtf8At(s, pos);
        if (ch.len == 0 or !ch.valid or !isPythonSpace(ch.cp)) break;
        pos += ch.len;
    }
    return pos;
}

fn trimRightPythonSpace(s: []const u8) usize {
    // Backward UTF-8 scan with O(1) ASCII fast path (avoids scanning entire 64KB prompts from byte 0).
    var end: usize = s.len;
    while (end > 0) {
        const last = s[end - 1];
        if (last < 0x80) {
            if (!isPythonSpace(last)) break;
            end -= 1;
            continue;
        }
        var start = end - 1;
        var cont: usize = 0;
        while (start > 0 and (s[start] & 0xC0) == 0x80 and cont < 3) : (cont += 1) {
            start -= 1;
        }
        const ch = decodeUtf8At(s, start);
        if (ch.valid and start + ch.len == end and isPythonSpace(ch.cp)) {
            end = start;
            continue;
        }
        break;
    }
    return end;
}

fn countCodepoints(s: []const u8) usize {
    var pos: usize = 0;
    var count: usize = 0;
    while (pos < s.len) {
        const ch = decodeUtf8At(s, pos);
        if (ch.len == 0) break;
        pos += ch.len;
        count += 1;
    }
    return count;
}

// ============================================================================
// Linear-Time Substring Search (KMP) & Stable Merge Sort
// ============================================================================

fn kmpFind(
    arena: std.mem.Allocator,
    haystack: []const u8,
    needle: []const u8,
    start_pos: usize,
    steps: *usize,
    max_steps: usize,
) Error!?usize {
    if (start_pos > haystack.len) return null;
    if (needle.len == 0) return start_pos;
    if (needle.len > haystack.len - start_pos) return null;

    if (needle.len == 1) {
        const found = std.mem.indexOfScalarPos(u8, haystack, start_pos, needle[0]);
        const scanned = (found orelse haystack.len) - start_pos;
        steps.* += scanned / 64;
        if (steps.* > max_steps) return error.StepLimitExceeded;
        return found;
    }

    // Build KMP prefix table in O(M) (stack-allocated for short needles <= 64 bytes).
    var stack_lps: [64]usize = undefined;
    const lps: []usize = if (needle.len <= stack_lps.len)
        stack_lps[0..needle.len]
    else
        try arena.alloc(usize, needle.len);
    lps[0] = 0;
    var len: usize = 0;
    var j: usize = 1;
    var build_ctr: usize = 0;
    while (j < needle.len) {
        build_ctr += 1;
        if (build_ctr == 64) {
            build_ctr = 0;
            steps.* += 1;
            if (steps.* > max_steps) return error.StepLimitExceeded;
        }
        if (needle[j] == needle[len]) {
            len += 1;
            lps[j] = len;
            j += 1;
        } else if (len != 0) {
            len = lps[len - 1];
        } else {
            lps[j] = 0;
            j += 1;
        }
    }

    // Scan haystack in strictly O(N) worst-case, using SIMD `indexOfScalarPos` to leap
    // straight to `needle[0]` whenever `ni == 0`.
    const first = needle[0];
    var hi: usize = start_pos;
    var ni: usize = 0;
    var scan_ctr: usize = 0;
    while (hi < haystack.len) {
        if (ni == 0) {
            const next_hit = std.mem.indexOfScalarPos(u8, haystack, hi, first) orelse {
                steps.* += (haystack.len - hi) / 64;
                if (steps.* > max_steps) return error.StepLimitExceeded;
                return null;
            };
            const skipped = next_hit - hi;
            if (skipped >= 64) {
                steps.* += skipped / 64;
                if (steps.* > max_steps) return error.StepLimitExceeded;
            }
            hi = next_hit + 1;
            ni = 1;
            continue;
        }
        scan_ctr += 1;
        if (scan_ctr == 64) {
            scan_ctr = 0;
            steps.* += 1;
            if (steps.* > max_steps) return error.StepLimitExceeded;
        }
        if (haystack[hi] == needle[ni]) {
            hi += 1;
            ni += 1;
            if (ni == needle.len) return hi - ni;
        } else {
            ni = lps[ni - 1];
        }
    }
    return null;
}

fn stableMergeSort(
    comptime T: type,
    comptime Ctx: type,
    arena: std.mem.Allocator,
    items: []T,
    ctx: Ctx,
    comptime lessThan: fn (Ctx, T, T) Error!bool,
) Error!void {
    if (items.len <= 1) return;
    const scratch = try arena.alloc(T, items.len);
    var width: usize = 1;
    while (width < items.len) : (width *= 2) {
        var left: usize = 0;
        while (left < items.len) : (left += 2 * width) {
            const mid = @min(left + width, items.len);
            const right = @min(left + 2 * width, items.len);
            var i = left;
            var j = mid;
            var k = left;
            while (i < mid and j < right) : (k += 1) {
                // Stable: choose left unless right is strictly less than left.
                if (try lessThan(ctx, items[j], items[i])) {
                    scratch[k] = items[j];
                    j += 1;
                } else {
                    scratch[k] = items[i];
                    i += 1;
                }
            }
            while (i < mid) : ({
                i += 1;
                k += 1;
            }) {
                scratch[k] = items[i];
            }
            while (j < right) : ({
                j += 1;
                k += 1;
            }) {
                scratch[k] = items[j];
            }
            @memcpy(items[left..right], scratch[left..right]);
        }
    }
}

// ============================================================================
// Provenance-Preserving String Builder & Output Writer
// ============================================================================

const OutputWriter = struct {
    alloc: std.mem.Allocator,
    bytes: std.ArrayList(u8) = .empty,
    spans: std.ArrayList(PromptSpan) = .empty,
    max_bytes: usize,
    single_js: ?JString = null,

    fn appendSliceRaw(self: *OutputWriter, data: []const u8, origin: Origin) Error!void {
        if (data.len == 0) return;
        const new_len = std.math.add(usize, self.bytes.items.len, data.len) catch return error.OutputLimitExceeded;
        if (new_len > self.max_bytes) return error.OutputLimitExceeded;
        const start = self.bytes.items.len;
        try self.bytes.appendSlice(self.alloc, data);
        if (self.spans.items.len > 0) {
            const last = &self.spans.items[self.spans.items.len - 1];
            if (last.origin == origin and last.start + last.len == start) {
                last.len += data.len;
                return;
            }
        }
        try self.spans.append(self.alloc, .{ .start = start, .len = data.len, .origin = origin });
    }

    fn appendJStringRaw(self: *OutputWriter, js: JString) Error!void {
        if (js.bytes.len == 0) return;
        if (js.runs.len == 0) {
            try self.appendSliceRaw(js.bytes, js.uniform_origin);
            return;
        }
        var off: usize = 0;
        for (js.runs) |r| {
            const end = @min(off + r.len, js.bytes.len);
            if (end > off) {
                try self.appendSliceRaw(js.bytes[off..end], r.origin);
            }
            off = end;
        }
        if (off < js.bytes.len) {
            try self.appendSliceRaw(js.bytes[off..], js.uniform_origin);
        }
    }

    fn flushSingle(self: *OutputWriter, extra_bytes: usize) Error!void {
        if (self.single_js) |prev| {
            self.single_js = null;
            const total = std.math.add(usize, prev.bytes.len, extra_bytes) catch return error.OutputLimitExceeded;
            if (total > self.max_bytes) return error.OutputLimitExceeded;
            try self.bytes.ensureTotalCapacity(self.alloc, total);
            try self.appendJStringRaw(prev);
        }
    }

    fn appendSlice(self: *OutputWriter, data: []const u8, origin: Origin) Error!void {
        if (data.len == 0) return;
        if (self.bytes.items.len == 0 and self.single_js == null) {
            if (data.len > self.max_bytes) return error.OutputLimitExceeded;
            self.single_js = .{ .bytes = data, .uniform_origin = origin, .runs = &.{} };
            return;
        }
        try self.flushSingle(data.len);
        try self.appendSliceRaw(data, origin);
    }

    fn appendJString(self: *OutputWriter, js: JString) Error!void {
        if (js.bytes.len == 0) return;
        if (self.bytes.items.len == 0 and self.single_js == null) {
            if (js.bytes.len > self.max_bytes) return error.OutputLimitExceeded;
            self.single_js = js;
            return;
        }
        try self.flushSingle(js.bytes.len);
        try self.appendJStringRaw(js);
    }

    fn materialize(self: *OutputWriter) Error!void {
        try self.flushSingle(0);
    }

    fn toJString(self: *OutputWriter) Error!JString {
        if (self.single_js) |js| {
            return .{
                .bytes = js.bytes,
                .uniform_origin = js.uniform_origin,
                .runs = js.runs,
            };
        }
        const raw = self.bytes.items;
        if (raw.len == 0) return JString.fromLiteral("");
        if (self.spans.items.len == 1) {
            return .{
                .bytes = raw,
                .uniform_origin = self.spans.items[0].origin,
                .runs = &.{},
            };
        }
        const runs = try self.alloc.alloc(OriginRun, self.spans.items.len);
        for (self.spans.items, 0..) |sp, i| {
            runs[i] = .{ .len = sp.len, .origin = sp.origin };
        }
        return .{
            .bytes = raw,
            .uniform_origin = self.spans.items[0].origin,
            .runs = runs,
        };
    }
};

fn sliceJStringBytes(arena: std.mem.Allocator, s: JString, b_start: usize, b_end: usize) Error!JString {
    const start = @min(b_start, s.bytes.len);
    const end = @min(@max(b_end, start), s.bytes.len);
    const sub = s.bytes[start..end];
    if (sub.len == 0) return .{ .bytes = "", .uniform_origin = s.uniform_origin, .runs = &.{} };
    if (s.runs.len == 0) {
        return .{ .bytes = sub, .uniform_origin = s.uniform_origin, .runs = &.{} };
    }
    var runs: std.ArrayList(OriginRun) = .empty;
    var off: usize = 0;
    for (s.runs) |r| {
        const r_start = off;
        const r_end = off + r.len;
        off = r_end;
        if (r_end <= start) continue;
        if (r_start >= end) break;
        const o_start = @max(r_start, start);
        const o_end = @min(r_end, end);
        const seg_len = o_end - o_start;
        if (seg_len == 0) continue;
        if (runs.items.len > 0 and runs.items[runs.items.len - 1].origin == r.origin) {
            runs.items[runs.items.len - 1].len += seg_len;
        } else {
            try runs.append(arena, .{ .len = seg_len, .origin = r.origin });
        }
    }
    if (runs.items.len == 0) return .{ .bytes = sub, .uniform_origin = s.uniform_origin, .runs = &.{} };
    if (runs.items.len == 1) return .{ .bytes = sub, .uniform_origin = runs.items[0].origin, .runs = &.{} };
    return .{ .bytes = sub, .uniform_origin = runs.items[0].origin, .runs = runs.items };
}

fn concatJStrings(arena: std.mem.Allocator, a: JString, b: JString, max_len: usize) Error!JString {
    if (a.bytes.len == 0) return b;
    if (b.bytes.len == 0) return a;
    const total = std.math.add(usize, a.bytes.len, b.bytes.len) catch return error.OutputLimitExceeded;
    if (total > max_len) return error.OutputLimitExceeded;
    var w = OutputWriter{ .alloc = arena, .max_bytes = max_len };
    try w.bytes.ensureTotalCapacityPrecise(arena, total);
    try w.appendJStringRaw(a);
    try w.appendJStringRaw(b);
    return w.toJString();
}

// ============================================================================
// Lexer (Whitespace Control, Escapes, Line/Col Tracking)
// ============================================================================

const TrimMode = enum { default, strip, keep };

const TokKind = enum {
    eof,
    text,
    var_start,
    var_end,
    block_start,
    block_end,
    ident,
    int_lit,
    bigint_lit,
    float_lit,
    str_lit,
    // Operators / punctuation
    lparen,
    rparen,
    lbracket,
    rbracket,
    lbrace,
    rbrace,
    dot,
    comma,
    colon,
    pipe,
    tilde,
    plus,
    minus,
    star,
    slash,
    percent,
    assign,
    eq,
    ne,
    lt,
    le,
    gt,
    ge,
    double_star,
    double_slash,
};

const Token = struct {
    kind: TokKind,
    text: []const u8,
    line: usize,
    col: usize,
    int_val: i64 = 0,
    float_val: f64 = 0.0,
};

const Lexer = struct {
    arena: std.mem.Allocator,
    src: []const u8,
    pos: usize = 0,
    line: usize = 1,
    col: usize = 1,
    opts: CompileOptions,
    steps: *usize,
    tokens: std.ArrayList(Token) = .empty,
    pending_trim_after: TrimMode = .default,
    pending_trim_is_block: bool = false,

    fn bumpStep(self: *Lexer) Error!void {
        self.steps.* += 1;
        if (self.steps.* > self.opts.limits.max_compile_steps) return error.CompileLimitExceeded;
    }

    fn advanceByte(self: *Lexer) u8 {
        const b = self.src[self.pos];
        self.pos += 1;
        if (b == '\n') {
            self.line += 1;
            self.col = 1;
        } else {
            self.col += 1;
        }
        return b;
    }

    fn advanceN(self: *Lexer, n: usize) void {
        for (0..n) |_| _ = self.advanceByte();
    }

    fn tokenize(self: *Lexer) Error![]const Token {
        while (self.pos < self.src.len) {
            try self.bumpStep();
            // Scan raw text until next `{{`, `{%`, `{#`.
            const text_start = self.pos;
            const start_line = self.line;
            const start_col = self.col;
            var tag_kind: u8 = 0; // '{', '%', '#', or 0 (EOF)
            while (self.pos < self.src.len) {
                if (self.src[self.pos] == '{' and self.pos + 1 < self.src.len) {
                    const next = self.src[self.pos + 1];
                    if (next == '{' or next == '%' or next == '#') {
                        tag_kind = next;
                        break;
                    }
                }
                _ = self.advanceByte();
            }

            var text_slice = self.src[text_start..self.pos];

            // Apply right-trim from the previous tag onto the start of this text chunk.
            var trimmed_leading_nl = false;
            if (self.pending_trim_after == .strip) {
                const skip = trimLeftPythonSpace(text_slice);
                if (skip > 0 and std.mem.indexOfScalar(u8, text_slice[0..skip], '\n') != null) {
                    trimmed_leading_nl = true;
                }
                text_slice = text_slice[skip..];
            } else if (self.pending_trim_after == .default and self.pending_trim_is_block and self.opts.trim_blocks) {
                if (text_slice.len > 0 and text_slice[0] == '\n') {
                    text_slice = text_slice[1..];
                    trimmed_leading_nl = true;
                }
            }
            self.pending_trim_after = .default;
            self.pending_trim_is_block = false;

            if (tag_kind == 0) {
                if (text_slice.len > 0) {
                    try self.tokens.append(self.arena, .{
                        .kind = .text,
                        .text = text_slice,
                        .line = start_line,
                        .col = start_col,
                    });
                }
                break;
            }

            // Inspect left-trim modifier immediately after opening delimiter.
            var left_trim: TrimMode = .default;
            const tag_line = self.line;
            const tag_col = self.col;
            self.advanceN(2);
            if (self.pos < self.src.len) {
                if (self.src[self.pos] == '-') {
                    left_trim = .strip;
                    _ = self.advanceByte();
                } else if (self.src[self.pos] == '+') {
                    left_trim = .keep;
                    _ = self.advanceByte();
                }
            }

            // Apply left-trim to preceding text (both current text_slice and, for `-`, last emitted text token).
            if (left_trim == .strip) {
                const kept = trimRightPythonSpace(text_slice);
                text_slice = text_slice[0..kept];
                if (text_slice.len == 0) {
                    // Also trim trailing whitespace from previous text token if adjacent tags had no intervening text.
                    if (self.tokens.items.len > 0 and self.tokens.items[self.tokens.items.len - 1].kind == .text) {
                        const prev = &self.tokens.items[self.tokens.items.len - 1];
                        prev.text = prev.text[0..trimRightPythonSpace(prev.text)];
                    }
                }
            } else if (left_trim == .default and (tag_kind == '%' or tag_kind == '#') and self.opts.lstrip_blocks) {
                // Strip leading spaces/tabs on the current line ONLY if nothing else sits on this line.
                if (text_slice.len > 0) {
                    const last_nl = std.mem.lastIndexOfScalar(u8, text_slice, '\n');
                    const line_start = if (last_nl) |idx| idx + 1 else 0;
                    const at_bol = (last_nl != null) or trimmed_leading_nl or (text_start == 0) or (text_start > 0 and self.src[text_start - 1] == '\n');
                    if (at_bol) {
                        var all_indent = true;
                        for (text_slice[line_start..]) |b| {
                            if (b != ' ' and b != '\t') {
                                all_indent = false;
                                break;
                            }
                        }
                        if (all_indent) {
                            text_slice = text_slice[0..line_start];
                        }
                    }
                }
            }

            if (text_slice.len > 0) {
                try self.tokens.append(self.arena, .{
                    .kind = .text,
                    .text = text_slice,
                    .line = start_line,
                    .col = start_col,
                });
            }

            if (tag_kind == '#') {
                // Scan comment until `#}` (checking `-#}` / `+#}`).
                var found_end = false;
                var right_trim: TrimMode = .default;
                while (self.pos + 1 < self.src.len) {
                    if (self.src[self.pos] == '-' and self.pos + 2 < self.src.len and self.src[self.pos + 1] == '#' and self.src[self.pos + 2] == '}') {
                        right_trim = .strip;
                        self.advanceN(3);
                        found_end = true;
                        break;
                    }
                    if (self.src[self.pos] == '+' and self.pos + 2 < self.src.len and self.src[self.pos + 1] == '#' and self.src[self.pos + 2] == '}') {
                        right_trim = .keep;
                        self.advanceN(3);
                        found_end = true;
                        break;
                    }
                    if (self.src[self.pos] == '#' and self.src[self.pos + 1] == '}') {
                        self.advanceN(2);
                        found_end = true;
                        break;
                    }
                    _ = self.advanceByte();
                }
                if (!found_end) return error.SyntaxError;
                self.pending_trim_after = right_trim;
                self.pending_trim_is_block = true;
                continue;
            }

            const is_block = (tag_kind == '%');
            try self.tokens.append(self.arena, .{
                .kind = if (is_block) .block_start else .var_start,
                .text = if (is_block) "{%" else "{{",
                .line = tag_line,
                .col = tag_col,
            });
            try self.lexTagBody(is_block);
        }

        try self.tokens.append(self.arena, .{
            .kind = .eof,
            .text = "",
            .line = self.line,
            .col = self.col,
        });
        return self.tokens.items;
    }

    fn lexTagBody(self: *Lexer, is_block: bool) Error!void {
        const close_first: u8 = if (is_block) '%' else '}';
        while (self.pos < self.src.len) {
            try self.bumpStep();
            // Skip ASCII / Unicode whitespace inside tag.
            while (self.pos < self.src.len) {
                const ch = decodeUtf8At(self.src, self.pos);
                if (ch.len == 0 or !ch.valid or !isPythonSpace(ch.cp)) break;
                self.advanceN(ch.len);
            }
            if (self.pos >= self.src.len) return error.SyntaxError;

            const tok_line = self.line;
            const tok_col = self.col;
            const c = self.src[self.pos];

            // Check closing tag (`-}}`, `+}}`, `}}`, `-%}`, `+%}`, `%}`).
            if ((c == '-' or c == '+') and self.pos + 2 < self.src.len and
                self.src[self.pos + 1] == close_first and self.src[self.pos + 2] == '}')
            {
                self.pending_trim_after = if (c == '-') .strip else .keep;
                self.pending_trim_is_block = is_block;
                self.advanceN(3);
                try self.tokens.append(self.arena, .{
                    .kind = if (is_block) .block_end else .var_end,
                    .text = if (is_block) "%}" else "}}",
                    .line = tok_line,
                    .col = tok_col,
                });
                return;
            }
            if (c == close_first and self.pos + 1 < self.src.len and self.src[self.pos + 1] == '}') {
                self.pending_trim_after = .default;
                self.pending_trim_is_block = is_block;
                self.advanceN(2);
                try self.tokens.append(self.arena, .{
                    .kind = if (is_block) .block_end else .var_end,
                    .text = if (is_block) "%}" else "}}",
                    .line = tok_line,
                    .col = tok_col,
                });
                return;
            }

            // String literals `'...'` or `"..."` (also r'...' raw prefix if encountered).
            if (c == '\'' or c == '"') {
                const decoded = try self.lexStringLiteral(c);
                try self.tokens.append(self.arena, .{
                    .kind = .str_lit,
                    .text = decoded,
                    .line = tok_line,
                    .col = tok_col,
                });
                continue;
            }

            // Numbers (`123`, `1.5`, `.5`, `0x10`, `1e-3`).
            // Keep `.0` after an expression terminator as `.dot` + `.int_lit` for dot-integer indexing (`x.0`).
            const prev_can_dot = self.tokens.items.len > 0 and switch (self.tokens.items[self.tokens.items.len - 1].kind) {
                .ident, .rparen, .rbracket, .rbrace, .str_lit, .int_lit => true,
                else => false,
            };
            if ((c >= '0' and c <= '9') or (!prev_can_dot and c == '.' and self.pos + 1 < self.src.len and self.src[self.pos + 1] >= '0' and self.src[self.pos + 1] <= '9')) {
                try self.lexNumber(tok_line, tok_col);
                continue;
            }

            // Identifiers (`[A-Za-z_][A-Za-z0-9_]*` + non-ASCII UTF-8 letters, excluding Unicode whitespace).
            if (isIdentStartAt(self.src, self.pos)) {
                const start = self.pos;
                const first_ch = decodeUtf8At(self.src, self.pos);
                self.advanceN(if (first_ch.len > 0) first_ch.len else 1);
                while (self.pos < self.src.len and isIdentContAt(self.src, self.pos)) {
                    const ch = decodeUtf8At(self.src, self.pos);
                    self.advanceN(if (ch.len > 0) ch.len else 1);
                }
                try self.tokens.append(self.arena, .{
                    .kind = .ident,
                    .text = self.src[start..self.pos],
                    .line = tok_line,
                    .col = tok_col,
                });
                continue;
            }

            // Two-char operators.
            if (self.pos + 1 < self.src.len) {
                const c2 = self.src[self.pos + 1];
                const two_kind: ?TokKind = if (c == '=' and c2 == '=')
                    .eq
                else if (c == '!' and c2 == '=')
                    .ne
                else if (c == '<' and c2 == '=')
                    .le
                else if (c == '>' and c2 == '=')
                    .ge
                else if (c == '*' and c2 == '*')
                    .double_star
                else if (c == '/' and c2 == '/')
                    .double_slash
                else
                    null;

                if (two_kind) |tk| {
                    const slice = self.src[self.pos .. self.pos + 2];
                    self.advanceN(2);
                    try self.tokens.append(self.arena, .{ .kind = tk, .text = slice, .line = tok_line, .col = tok_col });
                    continue;
                }
            }

            // Single-char operators & punctuation.
            const one_kind: TokKind = switch (c) {
                '(' => .lparen,
                ')' => .rparen,
                '[' => .lbracket,
                ']' => .rbracket,
                '{' => .lbrace,
                '}' => .rbrace,
                '.' => .dot,
                ',' => .comma,
                ':' => .colon,
                '|' => .pipe,
                '~' => .tilde,
                '+' => .plus,
                '-' => .minus,
                '*' => .star,
                '/' => .slash,
                '%' => .percent,
                '=' => .assign,
                '<' => .lt,
                '>' => .gt,
                else => return error.SyntaxError,
            };
            const slice = self.src[self.pos .. self.pos + 1];
            _ = self.advanceByte();
            try self.tokens.append(self.arena, .{ .kind = one_kind, .text = slice, .line = tok_line, .col = tok_col });
        }
        return error.SyntaxError;
    }

    fn lexStringLiteral(self: *Lexer, quote: u8) Error![]const u8 {
        _ = self.advanceByte(); // consume opening quote
        var out: std.ArrayList(u8) = .empty;
        while (self.pos < self.src.len) {
            const c = self.advanceByte();
            if (c == quote) return out.items;
            if (c != '\\') {
                try out.append(self.arena, c);
                continue;
            }
            if (self.pos >= self.src.len) return error.SyntaxError;
            const esc = self.advanceByte();
            switch (esc) {
                'n' => try out.append(self.arena, '\n'),
                'r' => try out.append(self.arena, '\r'),
                't' => try out.append(self.arena, '\t'),
                '\\' => try out.append(self.arena, '\\'),
                '\'' => try out.append(self.arena, '\''),
                '"' => try out.append(self.arena, '"'),
                'a' => try out.append(self.arena, 0x07),
                'b' => try out.append(self.arena, 0x08),
                'f' => try out.append(self.arena, 0x0C),
                'v' => try out.append(self.arena, 0x0B),
                '\n' => {}, // line continuation
                '0'...'7' => {
                    var val: u32 = esc - '0';
                    var digits: usize = 1;
                    while (digits < 3 and self.pos < self.src.len) {
                        const d = self.src[self.pos];
                        if (d < '0' or d > '7') break;
                        _ = self.advanceByte();
                        val = (val << 3) | (d - '0');
                        digits += 1;
                    }
                    try appendCodepointUtf8(self.arena, &out, @intCast(val & 0xFF));
                },
                'x' => {
                    const v = try self.readHexDigits(2);
                    try appendCodepointUtf8(self.arena, &out, @intCast(v));
                },
                'u' => {
                    const v = try self.readHexDigits(4);
                    if (v > 0x10FFFF or (v >= 0xD800 and v <= 0xDFFF)) return error.SyntaxError;
                    try appendCodepointUtf8(self.arena, &out, @intCast(v));
                },
                'U' => {
                    const v = try self.readHexDigits(8);
                    if (v > 0x10FFFF or (v >= 0xD800 and v <= 0xDFFF)) return error.SyntaxError;
                    try appendCodepointUtf8(self.arena, &out, @intCast(v));
                },
                else => {
                    // Python preserves unknown escapes literally (e.g. `\d`, `\s`).
                    try out.append(self.arena, '\\');
                    try out.append(self.arena, esc);
                },
            }
            if (out.items.len > self.opts.limits.max_string_bytes) return error.OutputLimitExceeded;
        }
        return error.SyntaxError;
    }

    fn readHexDigits(self: *Lexer, count: usize) Error!u32 {
        var val: u32 = 0;
        for (0..count) |_| {
            if (self.pos >= self.src.len) return error.SyntaxError;
            const c = self.advanceByte();
            const d: u32 = if (c >= '0' and c <= '9')
                c - '0'
            else if (c >= 'a' and c <= 'f')
                10 + (c - 'a')
            else if (c >= 'A' and c <= 'F')
                10 + (c - 'A')
            else
                return error.SyntaxError;
            val = (val << 4) | d;
        }
        return val;
    }

    fn lexNumber(self: *Lexer, tok_line: usize, tok_col: usize) Error!void {
        const start = self.pos;
        var is_float = false;
        var base: u8 = 10;

        if (self.src[self.pos] == '0' and self.pos + 1 < self.src.len) {
            const p = self.src[self.pos + 1];
            if (p == 'x' or p == 'X') {
                base = 16;
                self.advanceN(2);
            } else if (p == 'o' or p == 'O') {
                base = 8;
                self.advanceN(2);
            } else if (p == 'b' or p == 'B') {
                base = 2;
                self.advanceN(2);
            }
        }

        if (base != 10) {
            const digit_start = self.pos;
            while (self.pos < self.src.len) {
                const ch = self.src[self.pos];
                if (ch == '_' or isDigitInBase(ch, base)) {
                    _ = self.advanceByte();
                } else break;
            }
            if (self.pos == digit_start) return error.SyntaxError;
            const raw = self.src[digit_start..self.pos];
            const clean = try stripUnderscores(self.arena, raw);
            const val = std.fmt.parseInt(i64, clean, base) catch return error.SyntaxError;
            try self.tokens.append(self.arena, .{
                .kind = .int_lit,
                .text = self.src[start..self.pos],
                .line = tok_line,
                .col = tok_col,
                .int_val = val,
            });
            return;
        }

        while (self.pos < self.src.len and ((self.src[self.pos] >= '0' and self.src[self.pos] <= '9') or self.src[self.pos] == '_')) {
            _ = self.advanceByte();
        }
        if (self.pos < self.src.len and self.src[self.pos] == '.' and
            (self.pos + 1 < self.src.len and self.src[self.pos + 1] >= '0' and self.src[self.pos + 1] <= '9'))
        {
            is_float = true;
            _ = self.advanceByte();
            while (self.pos < self.src.len and ((self.src[self.pos] >= '0' and self.src[self.pos] <= '9') or self.src[self.pos] == '_')) {
                _ = self.advanceByte();
            }
        }
        if (self.pos < self.src.len and (self.src[self.pos] == 'e' or self.src[self.pos] == 'E')) {
            is_float = true;
            _ = self.advanceByte();
            if (self.pos < self.src.len and (self.src[self.pos] == '+' or self.src[self.pos] == '-')) {
                _ = self.advanceByte();
            }
            const exp_start = self.pos;
            while (self.pos < self.src.len and ((self.src[self.pos] >= '0' and self.src[self.pos] <= '9') or self.src[self.pos] == '_')) {
                _ = self.advanceByte();
            }
            if (self.pos == exp_start) return error.SyntaxError;
        }

        const raw = self.src[start..self.pos];
        const clean = try stripUnderscores(self.arena, raw);
        if (is_float) {
            const fv = std.fmt.parseFloat(f64, clean) catch return error.SyntaxError;
            try self.tokens.append(self.arena, .{
                .kind = .float_lit,
                .text = raw,
                .line = tok_line,
                .col = tok_col,
                .float_val = fv,
            });
        } else {
            if (std.fmt.parseInt(i64, clean, 10)) |iv| {
                try self.tokens.append(self.arena, .{
                    .kind = .int_lit,
                    .text = raw,
                    .line = tok_line,
                    .col = tok_col,
                    .int_val = iv,
                });
            } else |_| {
                try self.tokens.append(self.arena, .{
                    .kind = .bigint_lit,
                    .text = clean,
                    .line = tok_line,
                    .col = tok_col,
                });
            }
        }
    }
};

fn isIdentStartAt(src: []const u8, pos: usize) bool {
    if (pos >= src.len) return false;
    const c = src[pos];
    if ((c >= 'a' and c <= 'z') or (c >= 'A' and c <= 'Z') or c == '_') return true;
    if (c < 0x80) return false;
    const ch = decodeUtf8At(src, pos);
    return ch.valid and !isPythonSpace(ch.cp);
}

fn isIdentContAt(src: []const u8, pos: usize) bool {
    if (pos >= src.len) return false;
    const c = src[pos];
    if (c >= '0' and c <= '9') return true;
    return isIdentStartAt(src, pos);
}

fn isDigitInBase(c: u8, base: u8) bool {
    if (c >= '0' and c <= '9') return (c - '0') < base;
    if (base == 16) {
        return (c >= 'a' and c <= 'f') or (c >= 'A' and c <= 'F');
    }
    return false;
}

fn stripUnderscores(arena: std.mem.Allocator, s: []const u8) std.mem.Allocator.Error![]const u8 {
    if (std.mem.indexOfScalar(u8, s, '_') == null) return s;
    var out: std.ArrayList(u8) = .empty;
    for (s) |c| {
        if (c != '_') try out.append(arena, c);
    }
    return out.items;
}

fn appendCodepointUtf8(alloc: std.mem.Allocator, out: *std.ArrayList(u8), cp: u21) std.mem.Allocator.Error!void {
    var buf: [4]u8 = undefined;
    const n = std.unicode.utf8Encode(cp, &buf) catch return;
    try out.appendSlice(alloc, buf[0..n]);
}

/// Normalizes `\r\n` and `\r` to `\n`, and drops at most one trailing `\n`.
fn normalizeTemplateSource(arena: std.mem.Allocator, src: []const u8) std.mem.Allocator.Error![]const u8 {
    var out: std.ArrayList(u8) = .empty;
    try out.ensureTotalCapacity(arena, src.len);
    var i: usize = 0;
    while (i < src.len) {
        if (src[i] == '\r') {
            out.appendAssumeCapacity('\n');
            if (i + 1 < src.len and src[i + 1] == '\n') {
                i += 2;
            } else {
                i += 1;
            }
        } else {
            out.appendAssumeCapacity(src[i]);
            i += 1;
        }
    }
    if (out.items.len > 0 and out.items[out.items.len - 1] == '\n') {
        out.items.len -= 1;
    }
    return out.items;
}

// ============================================================================
// AST Definitions & Static AST Facts
// ============================================================================

pub const BinOp = enum {
    add,
    sub,
    mul,
    div,
    mod,
    concat,
    and_op,
    or_op,
};

pub const CmpOp = enum {
    eq,
    ne,
    lt,
    le,
    gt,
    ge,
    in_op,
    not_in,
};

pub const UnaryOp = enum {
    neg,
    pos,
    not_op,
};

pub const CallArg = union(enum) {
    positional: *const Expr,
    star: *const Expr,
    keyword: struct { name: []const u8, value: *const Expr },
    double_star: *const Expr,
};

pub const FilterApply = struct {
    name: []const u8,
    args: []const CallArg,
    line: usize,
    col: usize,
};

pub const CmpTerm = struct {
    op: CmpOp,
    rhs: *const Expr,
};

pub const DictPair = struct {
    key: *const Expr,
    value: *const Expr,
};

pub const Expr = struct {
    line: usize,
    col: usize,
    node: union(enum) {
        none_lit,
        bool_lit: bool,
        int_lit: i64,
        bigint_lit: []const u8,
        float_lit: f64,
        str_lit: []const u8,
        ident: []const u8,
        list: []const *const Expr,
        tuple: []const *const Expr,
        dict: []const DictPair,
        unary: struct { op: UnaryOp, operand: *const Expr },
        binary: struct { op: BinOp, lhs: *const Expr, rhs: *const Expr },
        compare: struct { first: *const Expr, terms: []const CmpTerm },
        ternary: struct { true_expr: *const Expr, cond: *const Expr, false_expr: ?*const Expr },
        getattr: struct { obj: *const Expr, attr: []const u8 },
        subscript: struct { obj: *const Expr, key: *const Expr },
        slice: struct { obj: *const Expr, start: ?*const Expr, stop: ?*const Expr, step: ?*const Expr },
        call: struct { callee: *const Expr, args: []const CallArg },
        filter: struct { value: *const Expr, filter: FilterApply },
        test_expr: struct { value: *const Expr, name: []const u8, negated: bool, args: []const CallArg },
    },
};

pub const IfBranch = struct {
    cond: *const Expr,
    body: []const Stmt,
};

pub const SetTarget = union(enum) {
    ident: []const u8,
    tuple: []const []const u8,
    attr: struct { obj: []const u8, field: []const u8 },
};

pub const MacroParam = struct {
    name: []const u8,
    default: ?*const Expr,
};

pub const MacroDef = struct {
    name: []const u8,
    params: []const MacroParam,
    body: []const Stmt,
};

pub const Stmt = struct {
    line: usize,
    col: usize,
    node: union(enum) {
        text: []const u8,
        output: *const Expr,
        if_stmt: struct {
            branches: []const IfBranch,
            else_body: []const Stmt,
        },
        for_stmt: struct {
            targets: []const []const u8,
            iter: *const Expr,
            filter_cond: ?*const Expr,
            body: []const Stmt,
            else_body: []const Stmt,
            can_reuse_frame: bool = false,
            uses_loop: bool = true,
        },
        break_stmt,
        continue_stmt,
        set_assign: struct {
            target: SetTarget,
            value: *const Expr,
        },
        set_block: struct {
            name: []const u8,
            filters: []const FilterApply,
            body: []const Stmt,
        },
        macro_stmt: MacroDef,
        call_stmt: struct {
            callee: *const Expr,
            caller_params: []const MacroParam,
            body: []const Stmt,
        },
        filter_stmt: struct {
            filters: []const FilterApply,
            body: []const Stmt,
        },
        generation_stmt: []const Stmt,
    },
};

/// Static compile-time AST facts extracted once per compiled template.
/// Never relies on raw source grep, so template comments cannot corrupt detection.
pub const Facts = struct {
    read_vars: []const []const u8 = &.{},
    message_attrs: []const []const u8 = &.{},
    compared_literals: []const []const u8 = &.{},
    raise_literals: []const []const u8 = &.{},
    uses_strftime_now: bool = false,
    uses_generation_block: bool = false,

    pub fn readsVar(self: *const Facts, name: []const u8) bool {
        for (self.read_vars) |v| {
            if (std.mem.eql(u8, v, name)) return true;
        }
        return false;
    }

    pub fn accessesMessageAttr(self: *const Facts, attr: []const u8) bool {
        for (self.message_attrs) |a| {
            if (std.mem.eql(u8, a, attr)) return true;
        }
        return false;
    }

    pub fn comparesLiteral(self: *const Facts, lit: []const u8) bool {
        for (self.compared_literals) |c| {
            if (std.mem.eql(u8, c, lit)) return true;
        }
        return false;
    }

    pub fn hasRaiseLiteralContaining(self: *const Facts, needle: []const u8) bool {
        for (self.raise_literals) |r| {
            if (std.mem.indexOf(u8, r, needle) != null) return true;
        }
        return false;
    }
};

// ============================================================================
// Recursive-Descent Parser
// ============================================================================

const Parser = struct {
    arena: std.mem.Allocator,
    tokens: []const Token,
    pos: usize = 0,
    depth: usize = 0,
    limits: Limits,
    steps: *usize,

    fn bump(self: *Parser) Error!void {
        self.steps.* += 1;
        if (self.steps.* > self.limits.max_compile_steps) return error.CompileLimitExceeded;
    }

    fn peek(self: *const Parser) Token {
        if (self.pos < self.tokens.len) return self.tokens[self.pos];
        return self.tokens[self.tokens.len - 1];
    }

    fn peekAt(self: *const Parser, offset: usize) Token {
        const idx = self.pos + offset;
        if (idx < self.tokens.len) return self.tokens[idx];
        return self.tokens[self.tokens.len - 1];
    }

    fn advance(self: *Parser) Token {
        const t = self.peek();
        if (self.pos < self.tokens.len) self.pos += 1;
        return t;
    }

    fn expect(self: *Parser, kind: TokKind) Error!Token {
        const t = self.advance();
        if (t.kind != kind) return error.SyntaxError;
        return t;
    }

    fn checkIdent(self: *const Parser, kw: []const u8) bool {
        const t = self.peek();
        return t.kind == .ident and std.mem.eql(u8, t.text, kw);
    }

    fn eatIdent(self: *Parser, kw: []const u8) bool {
        if (self.checkIdent(kw)) {
            _ = self.advance();
            return true;
        }
        return false;
    }

    fn allocExpr(self: *Parser, e: Expr) Error!*const Expr {
        const p = try self.arena.create(Expr);
        p.* = e;
        return p;
    }

    fn parseBlock(self: *Parser, stop_keywords: []const []const u8) Error![]const Stmt {
        if (self.depth >= self.limits.max_parse_depth) return error.RecursionLimitExceeded;
        self.depth += 1;
        defer self.depth -= 1;

        var stmts: std.ArrayList(Stmt) = .empty;
        while (self.peek().kind != .eof) {
            try self.bump();
            const tok = self.peek();
            switch (tok.kind) {
                .text => {
                    _ = self.advance();
                    try stmts.append(self.arena, .{
                        .line = tok.line,
                        .col = tok.col,
                        .node = .{ .text = tok.text },
                    });
                },
                .var_start => {
                    _ = self.advance();
                    const expr = try self.parseExpr();
                    _ = try self.expect(.var_end);
                    try stmts.append(self.arena, .{
                        .line = tok.line,
                        .col = tok.col,
                        .node = .{ .output = expr },
                    });
                },
                .block_start => {
                    const kw = self.peekAt(1);
                    if (kw.kind != .ident) return error.SyntaxError;
                    for (stop_keywords) |stop_kw| {
                        if (std.mem.eql(u8, kw.text, stop_kw)) {
                            return stmts.items;
                        }
                    }
                    const stmt = try self.parseStatement();
                    try stmts.append(self.arena, stmt);
                },
                else => return error.SyntaxError,
            }
        }
        if (stop_keywords.len > 0) return error.SyntaxError;
        return stmts.items;
    }

    fn isRejectedStatement(kw: []const u8) bool {
        const rejected = [_][]const u8{
            "include",
            "import",
            "from",
            "extends",
            "block",
            "with",
            "do",
            "autoescape",
            "trans",
            "print",
            "raw",
        };
        for (rejected) |r| {
            if (std.mem.eql(u8, kw, r)) return true;
        }
        return false;
    }

    fn parseStatement(self: *Parser) Error!Stmt {
        const start = try self.expect(.block_start);
        const kw = try self.expect(.ident);

        if (isRejectedStatement(kw.text)) return error.UnsupportedFeature;

        if (std.mem.eql(u8, kw.text, "if")) {
            return self.parseIfStmt(start.line, start.col);
        }
        if (std.mem.eql(u8, kw.text, "for")) {
            return self.parseForStmt(start.line, start.col);
        }
        if (std.mem.eql(u8, kw.text, "break")) {
            _ = try self.expect(.block_end);
            return .{ .line = start.line, .col = start.col, .node = .break_stmt };
        }
        if (std.mem.eql(u8, kw.text, "continue")) {
            _ = try self.expect(.block_end);
            return .{ .line = start.line, .col = start.col, .node = .continue_stmt };
        }
        if (std.mem.eql(u8, kw.text, "set")) {
            return self.parseSetStmt(start.line, start.col);
        }
        if (std.mem.eql(u8, kw.text, "macro")) {
            return self.parseMacroStmt(start.line, start.col);
        }
        if (std.mem.eql(u8, kw.text, "call")) {
            return self.parseCallStmt(start.line, start.col);
        }
        if (std.mem.eql(u8, kw.text, "filter")) {
            return self.parseFilterStmt(start.line, start.col);
        }
        if (std.mem.eql(u8, kw.text, "generation")) {
            _ = try self.expect(.block_end);
            const body = try self.parseBlock(&.{"endgeneration"});
            _ = try self.expect(.block_start);
            if (!self.eatIdent("endgeneration")) return error.SyntaxError;
            _ = try self.expect(.block_end);
            return .{ .line = start.line, .col = start.col, .node = .{ .generation_stmt = body } };
        }
        return error.SyntaxError;
    }

    fn parseIfStmt(self: *Parser, line: usize, col: usize) Error!Stmt {
        var branches: std.ArrayList(IfBranch) = .empty;
        const first_cond = try self.parseExpr();
        _ = try self.expect(.block_end);
        const first_body = try self.parseBlock(&.{ "elif", "else", "endif" });
        try branches.append(self.arena, .{ .cond = first_cond, .body = first_body });

        var else_body: []const Stmt = &.{};
        while (true) {
            _ = try self.expect(.block_start);
            const kw = try self.expect(.ident);
            if (std.mem.eql(u8, kw.text, "elif")) {
                const cond = try self.parseExpr();
                _ = try self.expect(.block_end);
                const body = try self.parseBlock(&.{ "elif", "else", "endif" });
                try branches.append(self.arena, .{ .cond = cond, .body = body });
            } else if (std.mem.eql(u8, kw.text, "else")) {
                _ = try self.expect(.block_end);
                else_body = try self.parseBlock(&.{"endif"});
                _ = try self.expect(.block_start);
                if (!self.eatIdent("endif")) return error.SyntaxError;
                _ = try self.expect(.block_end);
                break;
            } else if (std.mem.eql(u8, kw.text, "endif")) {
                _ = try self.expect(.block_end);
                break;
            } else {
                return error.SyntaxError;
            }
        }
        return .{
            .line = line,
            .col = col,
            .node = .{ .if_stmt = .{ .branches = branches.items, .else_body = else_body } },
        };
    }

    fn parseForStmt(self: *Parser, line: usize, col: usize) Error!Stmt {
        var targets: std.ArrayList([]const u8) = .empty;
        const first_name = try self.expect(.ident);
        try targets.append(self.arena, first_name.text);
        while (self.peek().kind == .comma) {
            _ = self.advance();
            if (self.checkIdent("in")) break;
            const next_name = try self.expect(.ident);
            try targets.append(self.arena, next_name.text);
        }
        if (!self.eatIdent("in")) return error.SyntaxError;

        // Parse iterable expression without consuming top-level `if` filter clause!
        const iter_expr = try self.parseOr();
        var filter_cond: ?*const Expr = null;
        if (self.eatIdent("if")) {
            filter_cond = try self.parseExpr();
        }
        if (self.eatIdent("recursive")) {
            return error.UnsupportedFeature;
        }
        _ = try self.expect(.block_end);

        const body = try self.parseBlock(&.{ "else", "endfor" });
        var else_body: []const Stmt = &.{};
        _ = try self.expect(.block_start);
        const end_kw = try self.expect(.ident);
        if (std.mem.eql(u8, end_kw.text, "else")) {
            _ = try self.expect(.block_end);
            else_body = try self.parseBlock(&.{"endfor"});
            _ = try self.expect(.block_start);
            if (!self.eatIdent("endfor")) return error.SyntaxError;
            _ = try self.expect(.block_end);
        } else if (std.mem.eql(u8, end_kw.text, "endfor")) {
            _ = try self.expect(.block_end);
        } else {
            return error.SyntaxError;
        }

        return .{
            .line = line,
            .col = col,
            .node = .{
                .for_stmt = .{
                    .targets = targets.items,
                    .iter = iter_expr,
                    .filter_cond = filter_cond,
                    .body = body,
                    .else_body = else_body,
                    .can_reuse_frame = stmtsCanReuseLoopFrame(body),
                    .uses_loop = stmtsReferenceLoop(body),
                },
            },
        };
    }

    fn stmtsReferenceLoop(stmts: []const Stmt) bool {
        for (stmts) |*s| {
            switch (s.node) {
                .text, .break_stmt, .continue_stmt => {},
                .output => |e| if (exprReferencesLoop(e)) return true,
                .if_stmt => |is| {
                    for (is.branches) |br| {
                        if (exprReferencesLoop(br.cond) or stmtsReferenceLoop(br.body)) return true;
                    }
                    if (stmtsReferenceLoop(is.else_body)) return true;
                },
                .for_stmt => |fs| {
                    if (exprReferencesLoop(fs.iter)) return true;
                    if (fs.filter_cond) |fc| if (exprReferencesLoop(fc)) return true;
                    // Inner `for` shadows `loop` in `fs.body`; only `else_body` executes in this frame.
                    if (stmtsReferenceLoop(fs.else_body)) return true;
                },
                .set_assign => |sa| {
                    if (sa.target == .attr and std.mem.eql(u8, sa.target.attr.obj, "loop")) return true;
                    if (exprReferencesLoop(sa.value)) return true;
                },
                .set_block => |sb| {
                    for (sb.filters) |f| if (callArgsReferenceLoop(f.args)) return true;
                    if (stmtsReferenceLoop(sb.body)) return true;
                },
                .macro_stmt => |ms| {
                    for (ms.params) |p| if (p.default) |d| if (exprReferencesLoop(d)) return true;
                    if (stmtsReferenceLoop(ms.body)) return true;
                },
                .call_stmt => |cs| {
                    if (exprReferencesLoop(cs.callee)) return true;
                    for (cs.caller_params) |p| if (p.default) |d| if (exprReferencesLoop(d)) return true;
                    if (stmtsReferenceLoop(cs.body)) return true;
                },
                .filter_stmt => |fl| {
                    for (fl.filters) |f| if (callArgsReferenceLoop(f.args)) return true;
                    if (stmtsReferenceLoop(fl.body)) return true;
                },
                .generation_stmt => |body| if (stmtsReferenceLoop(body)) return true,
            }
        }
        return false;
    }

    fn callArgsReferenceLoop(args: []const CallArg) bool {
        for (args) |a| {
            const ae = switch (a) {
                .positional => |pe| pe,
                .keyword => |kw| kw.value,
                .star => |se| se,
                .double_star => |dse| dse,
            };
            if (exprReferencesLoop(ae)) return true;
        }
        return false;
    }

    fn exprReferencesLoop(e: *const Expr) bool {
        return switch (e.node) {
            .none_lit, .bool_lit, .int_lit, .bigint_lit, .float_lit, .str_lit => false,
            .ident => |name| std.mem.eql(u8, name, "loop"),
            .list, .tuple => |elems| blk: {
                for (elems) |el| if (exprReferencesLoop(el)) break :blk true;
                break :blk false;
            },
            .dict => |pairs| blk: {
                for (pairs) |p| if (exprReferencesLoop(p.key) or exprReferencesLoop(p.value)) break :blk true;
                break :blk false;
            },
            .unary => |u| exprReferencesLoop(u.operand),
            .binary => |b| exprReferencesLoop(b.lhs) or exprReferencesLoop(b.rhs),
            .compare => |cmp| blk: {
                if (exprReferencesLoop(cmp.first)) break :blk true;
                for (cmp.terms) |t| if (exprReferencesLoop(t.rhs)) break :blk true;
                break :blk false;
            },
            .ternary => |t| exprReferencesLoop(t.cond) or exprReferencesLoop(t.true_expr) or (if (t.false_expr) |fe| exprReferencesLoop(fe) else false),
            .getattr => |g| exprReferencesLoop(g.obj),
            .subscript => |sub| exprReferencesLoop(sub.obj) or exprReferencesLoop(sub.key),
            .slice => |sl| exprReferencesLoop(sl.obj) or
                (if (sl.start) |s| exprReferencesLoop(s) else false) or
                (if (sl.stop) |s| exprReferencesLoop(s) else false) or
                (if (sl.step) |s| exprReferencesLoop(s) else false),
            .call => |c| exprReferencesLoop(c.callee) or callArgsReferenceLoop(c.args),
            .filter => |f| exprReferencesLoop(f.value) or callArgsReferenceLoop(f.filter.args),
            .test_expr => |te| exprReferencesLoop(te.value) or callArgsReferenceLoop(te.args),
        };
    }

    fn stmtsCanReuseLoopFrame(stmts: []const Stmt) bool {
        for (stmts) |*s| {
            switch (s.node) {
                .text, .break_stmt, .continue_stmt => {},
                .macro_stmt, .call_stmt => return false,
                .output => |e| if (exprMentionsBareLoop(e)) return false,
                .if_stmt => |is| {
                    for (is.branches) |br| {
                        if (exprMentionsBareLoop(br.cond)) return false;
                        if (!stmtsCanReuseLoopFrame(br.body)) return false;
                    }
                    if (!stmtsCanReuseLoopFrame(is.else_body)) return false;
                },
                .for_stmt => |fs| {
                    if (exprMentionsBareLoop(fs.iter)) return false;
                    if (fs.filter_cond) |fc| if (exprMentionsBareLoop(fc)) return false;
                    if (!stmtsCanReuseLoopFrame(fs.body)) return false;
                    if (!stmtsCanReuseLoopFrame(fs.else_body)) return false;
                },
                .set_assign => |sa| {
                    if (exprMentionsBareLoop(sa.value)) return false;
                },
                .set_block => |sb| {
                    for (sb.filters) |f| if (callArgsMentionBareLoop(f.args)) return false;
                    if (!stmtsCanReuseLoopFrame(sb.body)) return false;
                },
                .filter_stmt => |fl| {
                    for (fl.filters) |f| if (callArgsMentionBareLoop(f.args)) return false;
                    if (!stmtsCanReuseLoopFrame(fl.body)) return false;
                },
                .generation_stmt => |body| {
                    if (!stmtsCanReuseLoopFrame(body)) return false;
                },
            }
        }
        return true;
    }

    fn callArgsMentionBareLoop(args: []const CallArg) bool {
        for (args) |a| {
            const ae = switch (a) {
                .positional => |pe| pe,
                .keyword => |kw| kw.value,
                .star => |se| se,
                .double_star => |dse| dse,
            };
            if (exprMentionsBareLoop(ae)) return true;
        }
        return false;
    }

    fn exprMentionsBareLoop(e: *const Expr) bool {
        return switch (e.node) {
            .none_lit, .bool_lit, .int_lit, .bigint_lit, .float_lit, .str_lit => false,
            .ident => |name| std.mem.eql(u8, name, "loop"),
            .getattr => |g| {
                // `loop.index` / `loop.first` etc. reads a primitive/item, never escapes the `loop` dict itself.
                if (g.obj.node == .ident and std.mem.eql(u8, g.obj.node.ident, "loop")) return false;
                return exprMentionsBareLoop(g.obj);
            },
            .list, .tuple => |elems| blk: {
                for (elems) |el| if (exprMentionsBareLoop(el)) break :blk true;
                break :blk false;
            },
            .dict => |pairs| blk: {
                for (pairs) |p| if (exprMentionsBareLoop(p.key) or exprMentionsBareLoop(p.value)) break :blk true;
                break :blk false;
            },
            .unary => |u| exprMentionsBareLoop(u.operand),
            .binary => |b| exprMentionsBareLoop(b.lhs) or exprMentionsBareLoop(b.rhs),
            .compare => |cmp| blk: {
                if (exprMentionsBareLoop(cmp.first)) break :blk true;
                for (cmp.terms) |t| if (exprMentionsBareLoop(t.rhs)) break :blk true;
                break :blk false;
            },
            .ternary => |t| exprMentionsBareLoop(t.cond) or exprMentionsBareLoop(t.true_expr) or (if (t.false_expr) |fe| exprMentionsBareLoop(fe) else false),
            .subscript => |sub| exprMentionsBareLoop(sub.obj) or exprMentionsBareLoop(sub.key),
            .slice => |sl| exprMentionsBareLoop(sl.obj) or
                (if (sl.start) |s| exprMentionsBareLoop(s) else false) or
                (if (sl.stop) |s| exprMentionsBareLoop(s) else false) or
                (if (sl.step) |s| exprMentionsBareLoop(s) else false),
            .call => |c| exprMentionsBareLoop(c.callee) or callArgsMentionBareLoop(c.args),
            .filter => |f| exprMentionsBareLoop(f.value) or callArgsMentionBareLoop(f.filter.args),
            .test_expr => |te| exprMentionsBareLoop(te.value) or callArgsMentionBareLoop(te.args),
        };
    }

    fn parseSetStmt(self: *Parser, line: usize, col: usize) Error!Stmt {
        const first = try self.expect(.ident);
        // `set ns.field = expr`
        if (self.peek().kind == .dot) {
            _ = self.advance();
            const field = try self.expect(.ident);
            if (isDunder(field.text)) return error.UnsupportedFeature;
            _ = try self.expect(.assign);
            const val = try self.parseExpr();
            _ = try self.expect(.block_end);
            return .{
                .line = line,
                .col = col,
                .node = .{ .set_assign = .{ .target = .{ .attr = .{ .obj = first.text, .field = field.text } }, .value = val } },
            };
        }
        // `set a, b = expr`
        if (self.peek().kind == .comma) {
            var names: std.ArrayList([]const u8) = .empty;
            try names.append(self.arena, first.text);
            while (self.peek().kind == .comma) {
                _ = self.advance();
                if (self.peek().kind == .assign) break;
                const n = try self.expect(.ident);
                try names.append(self.arena, n.text);
            }
            _ = try self.expect(.assign);
            const val = try self.parseExpr();
            _ = try self.expect(.block_end);
            return .{
                .line = line,
                .col = col,
                .node = .{ .set_assign = .{ .target = .{ .tuple = names.items }, .value = val } },
            };
        }
        // `set x = expr`
        if (self.peek().kind == .assign) {
            _ = self.advance();
            const val = try self.parseExpr();
            _ = try self.expect(.block_end);
            return .{
                .line = line,
                .col = col,
                .node = .{ .set_assign = .{ .target = .{ .ident = first.text }, .value = val } },
            };
        }
        // Block `set x [| f1 | f2] ... endset`
        var filters: std.ArrayList(FilterApply) = .empty;
        while (self.peek().kind == .pipe) {
            _ = self.advance();
            try filters.append(self.arena, try self.parseFilterApply());
        }
        _ = try self.expect(.block_end);
        const body = try self.parseBlock(&.{"endset"});
        _ = try self.expect(.block_start);
        if (!self.eatIdent("endset")) return error.SyntaxError;
        _ = try self.expect(.block_end);
        return .{
            .line = line,
            .col = col,
            .node = .{ .set_block = .{ .name = first.text, .filters = filters.items, .body = body } },
        };
    }

    fn parseMacroParams(self: *Parser) Error![]const MacroParam {
        var params: std.ArrayList(MacroParam) = .empty;
        _ = try self.expect(.lparen);
        while (self.peek().kind != .rparen) {
            const p = try self.expect(.ident);
            var def_expr: ?*const Expr = null;
            if (self.peek().kind == .assign) {
                _ = self.advance();
                def_expr = try self.parseExpr();
            }
            try params.append(self.arena, .{ .name = p.text, .default = def_expr });
            if (self.peek().kind == .comma) {
                _ = self.advance();
            } else {
                break;
            }
        }
        _ = try self.expect(.rparen);
        return params.items;
    }

    fn parseMacroStmt(self: *Parser, line: usize, col: usize) Error!Stmt {
        const name = try self.expect(.ident);
        const params = try self.parseMacroParams();
        _ = try self.expect(.block_end);
        const body = try self.parseBlock(&.{"endmacro"});
        _ = try self.expect(.block_start);
        if (!self.eatIdent("endmacro")) return error.SyntaxError;
        _ = try self.expect(.block_end);
        return .{
            .line = line,
            .col = col,
            .node = .{ .macro_stmt = .{ .name = name.text, .params = params, .body = body } },
        };
    }

    fn parseCallStmt(self: *Parser, line: usize, col: usize) Error!Stmt {
        var caller_params: []const MacroParam = &.{};
        if (self.peek().kind == .lparen) {
            caller_params = try self.parseMacroParams();
        }
        const callee = try self.parseExpr();
        _ = try self.expect(.block_end);
        const body = try self.parseBlock(&.{"endcall"});
        _ = try self.expect(.block_start);
        if (!self.eatIdent("endcall")) return error.SyntaxError;
        _ = try self.expect(.block_end);
        return .{
            .line = line,
            .col = col,
            .node = .{ .call_stmt = .{ .callee = callee, .caller_params = caller_params, .body = body } },
        };
    }

    fn parseFilterStmt(self: *Parser, line: usize, col: usize) Error!Stmt {
        var filters: std.ArrayList(FilterApply) = .empty;
        try filters.append(self.arena, try self.parseFilterApply());
        while (self.peek().kind == .pipe) {
            _ = self.advance();
            try filters.append(self.arena, try self.parseFilterApply());
        }
        _ = try self.expect(.block_end);
        const body = try self.parseBlock(&.{"endfilter"});
        _ = try self.expect(.block_start);
        if (!self.eatIdent("endfilter")) return error.SyntaxError;
        _ = try self.expect(.block_end);
        return .{
            .line = line,
            .col = col,
            .node = .{ .filter_stmt = .{ .filters = filters.items, .body = body } },
        };
    }

    fn parseFilterApply(self: *Parser) Error!FilterApply {
        const name = try self.expect(.ident);
        var args: []const CallArg = &.{};
        if (self.peek().kind == .lparen) {
            args = try self.parseCallArgs();
        }
        return .{ .name = name.text, .args = args, .line = name.line, .col = name.col };
    }

    fn parseCallArgs(self: *Parser) Error![]const CallArg {
        _ = try self.expect(.lparen);
        var args: std.ArrayList(CallArg) = .empty;
        while (self.peek().kind != .rparen) {
            try self.bump();
            if (self.peek().kind == .double_star) {
                _ = self.advance();
                const e = try self.parseExpr();
                try args.append(self.arena, .{ .double_star = e });
            } else if (self.peek().kind == .star) {
                _ = self.advance();
                const e = try self.parseExpr();
                try args.append(self.arena, .{ .star = e });
            } else if (self.peek().kind == .ident and self.peekAt(1).kind == .assign) {
                const k = self.advance();
                _ = self.advance(); // '='
                const v = try self.parseExpr();
                try args.append(self.arena, .{ .keyword = .{ .name = k.text, .value = v } });
            } else {
                const e = try self.parseExpr();
                try args.append(self.arena, .{ .positional = e });
            }
            if (self.peek().kind == .comma) {
                _ = self.advance();
            } else {
                break;
            }
        }
        _ = try self.expect(.rparen);
        return args.items;
    }

    // Precedence: ternary < or < and < not < compare/test < ~ < +/- < * / % < unary < filter | < postfix < primary
    fn parseExpr(self: *Parser) Error!*const Expr {
        if (self.depth >= self.limits.max_parse_depth) return error.RecursionLimitExceeded;
        self.depth += 1;
        defer self.depth -= 1;

        const expr = try self.parseOr();
        if (self.eatIdent("if")) {
            const cond = try self.parseOr();
            var false_expr: ?*const Expr = null;
            if (self.eatIdent("else")) {
                false_expr = try self.parseExpr();
            }
            return self.allocExpr(.{
                .line = expr.line,
                .col = expr.col,
                .node = .{ .ternary = .{ .true_expr = expr, .cond = cond, .false_expr = false_expr } },
            });
        }
        return expr;
    }

    fn parseOr(self: *Parser) Error!*const Expr {
        var lhs = try self.parseAnd();
        while (self.eatIdent("or")) {
            const rhs = try self.parseAnd();
            lhs = try self.allocExpr(.{
                .line = lhs.line,
                .col = lhs.col,
                .node = .{ .binary = .{ .op = .or_op, .lhs = lhs, .rhs = rhs } },
            });
        }
        return lhs;
    }

    fn parseAnd(self: *Parser) Error!*const Expr {
        var lhs = try self.parseNot();
        while (self.eatIdent("and")) {
            const rhs = try self.parseNot();
            lhs = try self.allocExpr(.{
                .line = lhs.line,
                .col = lhs.col,
                .node = .{ .binary = .{ .op = .and_op, .lhs = lhs, .rhs = rhs } },
            });
        }
        return lhs;
    }

    fn parseNot(self: *Parser) Error!*const Expr {
        if (self.checkIdent("not")) {
            const tok = self.advance();
            const operand = try self.parseNot();
            return self.allocExpr(.{
                .line = tok.line,
                .col = tok.col,
                .node = .{ .unary = .{ .op = .not_op, .operand = operand } },
            });
        }
        return self.parseCompare();
    }

    fn parseCompare(self: *Parser) Error!*const Expr {
        var lhs = try self.parseConcat();

        // Handle `x is [not] test [(args) | arg]` at comparison level.
        if (self.checkIdent("is")) {
            return self.parseTestExpr(lhs);
        }

        var terms: std.ArrayList(CmpTerm) = .empty;
        while (true) {
            const op: ?CmpOp = switch (self.peek().kind) {
                .eq => .eq,
                .ne => .ne,
                .lt => .lt,
                .le => .le,
                .gt => .gt,
                .ge => .ge,
                .ident => blk: {
                    if (self.checkIdent("in")) break :blk .in_op;
                    if (self.checkIdent("not") and self.peekAt(1).kind == .ident and std.mem.eql(u8, self.peekAt(1).text, "in")) {
                        break :blk .not_in;
                    }
                    break :blk null;
                },
                else => null,
            };
            const cmp_op = op orelse break;
            if (cmp_op == .not_in) {
                _ = self.advance();
                _ = self.advance();
            } else {
                _ = self.advance();
            }
            const rhs = try self.parseConcat();
            try terms.append(self.arena, .{ .op = cmp_op, .rhs = rhs });
        }

        if (terms.items.len == 0) return lhs;
        lhs = try self.allocExpr(.{
            .line = lhs.line,
            .col = lhs.col,
            .node = .{ .compare = .{ .first = lhs, .terms = terms.items } },
        });
        return lhs;
    }

    fn parseTestExpr(self: *Parser, value: *const Expr) Error!*const Expr {
        const is_tok = self.advance(); // consume 'is'
        const negated = self.eatIdent("not");

        // Test name can be an identifier OR an operator spelling (`==`, `!=`, `<`, `<=`, `>`, `>=`).
        const name_tok = self.advance();
        const test_name: []const u8 = switch (name_tok.kind) {
            .ident => name_tok.text,
            .eq => "==",
            .ne => "!=",
            .lt => "<",
            .le => "<=",
            .gt => ">",
            .ge => ">=",
            else => return error.SyntaxError,
        };

        var args: []const CallArg = &.{};
        if (self.peek().kind == .lparen) {
            args = try self.parseCallArgs();
        } else if (canStartTestImplicitArg(self.peek())) {
            const arg_expr = try self.parseConcat();
            const arr = try self.arena.alloc(CallArg, 1);
            arr[0] = .{ .positional = arg_expr };
            args = arr;
        }

        return self.allocExpr(.{
            .line = is_tok.line,
            .col = is_tok.col,
            .node = .{
                .test_expr = .{
                    .value = value,
                    .name = test_name,
                    .negated = negated,
                    .args = args,
                },
            },
        });
    }

    fn canStartTestImplicitArg(tok: Token) bool {
        return switch (tok.kind) {
            .int_lit, .bigint_lit, .float_lit, .str_lit, .lbracket, .lbrace, .minus, .plus => true,
            .ident => !isClauseKeyword(tok.text),
            else => false,
        };
    }

    fn isClauseKeyword(s: []const u8) bool {
        const kws = [_][]const u8{ "and", "or", "if", "else", "elif", "endif", "endfor", "in", "is" };
        for (kws) |k| {
            if (std.mem.eql(u8, s, k)) return true;
        }
        return false;
    }

    fn parseConcat(self: *Parser) Error!*const Expr {
        var lhs = try self.parseAdd();
        while (self.peek().kind == .tilde) {
            _ = self.advance();
            const rhs = try self.parseAdd();
            lhs = try self.allocExpr(.{
                .line = lhs.line,
                .col = lhs.col,
                .node = .{ .binary = .{ .op = .concat, .lhs = lhs, .rhs = rhs } },
            });
        }
        return lhs;
    }

    fn parseAdd(self: *Parser) Error!*const Expr {
        var lhs = try self.parseMul();
        while (self.peek().kind == .plus or self.peek().kind == .minus) {
            const op: BinOp = if (self.advance().kind == .plus) .add else .sub;
            const rhs = try self.parseMul();
            lhs = try self.allocExpr(.{
                .line = lhs.line,
                .col = lhs.col,
                .node = .{ .binary = .{ .op = op, .lhs = lhs, .rhs = rhs } },
            });
        }
        return lhs;
    }

    fn parseMul(self: *Parser) Error!*const Expr {
        var lhs = try self.parseFilter();
        while (true) {
            const k = self.peek().kind;
            if (k == .double_slash or k == .double_star) return error.UnsupportedFeature;
            const op: BinOp = switch (k) {
                .star => .mul,
                .slash => .div,
                .percent => .mod,
                else => break,
            };
            _ = self.advance();
            const rhs = try self.parseFilter();
            lhs = try self.allocExpr(.{
                .line = lhs.line,
                .col = lhs.col,
                .node = .{ .binary = .{ .op = op, .lhs = lhs, .rhs = rhs } },
            });
        }
        return lhs;
    }

    fn parseFilter(self: *Parser) Error!*const Expr {
        var expr = try self.parseUnary();
        while (self.peek().kind == .pipe) {
            _ = self.advance();
            const flt = try self.parseFilterApply();
            expr = try self.allocExpr(.{
                .line = flt.line,
                .col = flt.col,
                .node = .{ .filter = .{ .value = expr, .filter = flt } },
            });
        }
        return expr;
    }

    fn parseUnary(self: *Parser) Error!*const Expr {
        if (self.peek().kind == .minus or self.peek().kind == .plus) {
            const tok = self.advance();
            const operand = try self.parseUnary();
            return self.allocExpr(.{
                .line = tok.line,
                .col = tok.col,
                .node = .{ .unary = .{ .op = if (tok.kind == .minus) .neg else .pos, .operand = operand } },
            });
        }
        return self.parsePostfix();
    }

    fn parsePostfix(self: *Parser) Error!*const Expr {
        var expr = try self.parsePrimary();
        while (true) {
            try self.bump();
            switch (self.peek().kind) {
                .dot => {
                    const dot_tok = self.advance();
                    const next = self.advance();
                    if (next.kind == .ident) {
                        if (isDunder(next.text)) return error.UnsupportedFeature;
                        expr = try self.allocExpr(.{
                            .line = dot_tok.line,
                            .col = dot_tok.col,
                            .node = .{ .getattr = .{ .obj = expr, .attr = next.text } },
                        });
                    } else if (next.kind == .int_lit) {
                        // Dot-integer `x.0` lowers directly to `getitem(x, 0)`.
                        const idx_expr = try self.allocExpr(.{
                            .line = next.line,
                            .col = next.col,
                            .node = .{ .int_lit = next.int_val },
                        });
                        expr = try self.allocExpr(.{
                            .line = dot_tok.line,
                            .col = dot_tok.col,
                            .node = .{ .subscript = .{ .obj = expr, .key = idx_expr } },
                        });
                    } else {
                        return error.SyntaxError;
                    }
                },
                .lbracket => {
                    const lb = self.advance();
                    var start_e: ?*const Expr = null;
                    var is_slice = false;
                    var stop_e: ?*const Expr = null;
                    var step_e: ?*const Expr = null;

                    if (self.peek().kind == .colon) {
                        is_slice = true;
                    } else {
                        start_e = try self.parseExpr();
                        if (self.peek().kind == .colon) is_slice = true;
                    }

                    if (is_slice) {
                        _ = try self.expect(.colon);
                        if (self.peek().kind != .colon and self.peek().kind != .rbracket) {
                            stop_e = try self.parseExpr();
                        }
                        if (self.peek().kind == .colon) {
                            _ = self.advance();
                            if (self.peek().kind != .rbracket) {
                                step_e = try self.parseExpr();
                            }
                        }
                        _ = try self.expect(.rbracket);
                        expr = try self.allocExpr(.{
                            .line = lb.line,
                            .col = lb.col,
                            .node = .{ .slice = .{ .obj = expr, .start = start_e, .stop = stop_e, .step = step_e } },
                        });
                    } else {
                        _ = try self.expect(.rbracket);
                        expr = try self.allocExpr(.{
                            .line = lb.line,
                            .col = lb.col,
                            .node = .{ .subscript = .{ .obj = expr, .key = start_e.? } },
                        });
                    }
                },
                .lparen => {
                    const args = try self.parseCallArgs();
                    expr = try self.allocExpr(.{
                        .line = expr.line,
                        .col = expr.col,
                        .node = .{ .call = .{ .callee = expr, .args = args } },
                    });
                },
                else => break,
            }
        }
        return expr;
    }

    fn parsePrimary(self: *Parser) Error!*const Expr {
        const tok = self.advance();
        switch (tok.kind) {
            .int_lit => return self.allocExpr(.{ .line = tok.line, .col = tok.col, .node = .{ .int_lit = tok.int_val } }),
            .bigint_lit => return self.allocExpr(.{ .line = tok.line, .col = tok.col, .node = .{ .bigint_lit = tok.text } }),
            .float_lit => return self.allocExpr(.{ .line = tok.line, .col = tok.col, .node = .{ .float_lit = tok.float_val } }),
            .str_lit => {
                // Adjacent string literal concatenation: `"a" "b"` -> `"ab"`.
                if (self.peek().kind != .str_lit) {
                    return self.allocExpr(.{ .line = tok.line, .col = tok.col, .node = .{ .str_lit = tok.text } });
                }
                var joined: std.ArrayList(u8) = .empty;
                try joined.appendSlice(self.arena, tok.text);
                while (self.peek().kind == .str_lit) {
                    const next_s = self.advance();
                    const new_len = std.math.add(usize, joined.items.len, next_s.text.len) catch return error.OutputLimitExceeded;
                    if (new_len > self.limits.max_string_bytes) return error.OutputLimitExceeded;
                    try joined.appendSlice(self.arena, next_s.text);
                }
                return self.allocExpr(.{ .line = tok.line, .col = tok.col, .node = .{ .str_lit = joined.items } });
            },
            .ident => {
                if (std.mem.eql(u8, tok.text, "true") or std.mem.eql(u8, tok.text, "True")) {
                    return self.allocExpr(.{ .line = tok.line, .col = tok.col, .node = .{ .bool_lit = true } });
                }
                if (std.mem.eql(u8, tok.text, "false") or std.mem.eql(u8, tok.text, "False")) {
                    return self.allocExpr(.{ .line = tok.line, .col = tok.col, .node = .{ .bool_lit = false } });
                }
                if (std.mem.eql(u8, tok.text, "none") or std.mem.eql(u8, tok.text, "None")) {
                    return self.allocExpr(.{ .line = tok.line, .col = tok.col, .node = .none_lit });
                }
                if (isDunder(tok.text)) return error.UnsupportedFeature;
                return self.allocExpr(.{ .line = tok.line, .col = tok.col, .node = .{ .ident = tok.text } });
            },
            .lparen => {
                if (self.peek().kind == .rparen) {
                    _ = self.advance();
                    return self.allocExpr(.{ .line = tok.line, .col = tok.col, .node = .{ .tuple = &.{} } });
                }
                const first = try self.parseExpr();
                if (self.peek().kind == .comma) {
                    var elems: std.ArrayList(*const Expr) = .empty;
                    try elems.append(self.arena, first);
                    while (self.peek().kind == .comma) {
                        _ = self.advance();
                        if (self.peek().kind == .rparen) break;
                        try elems.append(self.arena, try self.parseExpr());
                    }
                    _ = try self.expect(.rparen);
                    return self.allocExpr(.{ .line = tok.line, .col = tok.col, .node = .{ .tuple = elems.items } });
                }
                _ = try self.expect(.rparen);
                return first;
            },
            .lbracket => {
                var elems: std.ArrayList(*const Expr) = .empty;
                while (self.peek().kind != .rbracket) {
                    try elems.append(self.arena, try self.parseExpr());
                    if (self.peek().kind == .comma) {
                        _ = self.advance();
                    } else {
                        break;
                    }
                }
                _ = try self.expect(.rbracket);
                return self.allocExpr(.{ .line = tok.line, .col = tok.col, .node = .{ .list = elems.items } });
            },
            .lbrace => {
                var pairs: std.ArrayList(DictPair) = .empty;
                while (self.peek().kind != .rbrace) {
                    const k = try self.parseExpr();
                    _ = try self.expect(.colon);
                    const v = try self.parseExpr();
                    try pairs.append(self.arena, .{ .key = k, .value = v });
                    if (self.peek().kind == .comma) {
                        _ = self.advance();
                    } else {
                        break;
                    }
                }
                _ = try self.expect(.rbrace);
                return self.allocExpr(.{ .line = tok.line, .col = tok.col, .node = .{ .dict = pairs.items } });
            },
            else => return error.SyntaxError,
        }
    }
};

fn isDunder(name: []const u8) bool {
    return name.len >= 2 and name[0] == '_' and name[1] == '_';
}

// ============================================================================
// Static AST Facts Extraction
// ============================================================================

const FactsCollector = struct {
    arena: std.mem.Allocator,
    read_vars: std.ArrayList([]const u8) = .empty,
    message_attrs: std.ArrayList([]const u8) = .empty,
    compared_literals: std.ArrayList([]const u8) = .empty,
    raise_literals: std.ArrayList([]const u8) = .empty,
    uses_strftime_now: bool = false,
    uses_generation_block: bool = false,
    msg_loop_vars: std.ArrayList([]const u8) = .empty,

    fn addUnique(self: *FactsCollector, list: *std.ArrayList([]const u8), item: []const u8) std.mem.Allocator.Error!void {
        for (list.items) |existing| {
            if (std.mem.eql(u8, existing, item)) return;
        }
        try list.append(self.arena, item);
    }

    fn isMsgExpr(self: *const FactsCollector, expr: *const Expr) bool {
        return switch (expr.node) {
            .ident => |name| blk: {
                if (std.mem.eql(u8, name, "message") or std.mem.eql(u8, name, "msg")) break :blk true;
                for (self.msg_loop_vars.items) |lv| {
                    if (std.mem.eql(u8, lv, name)) break :blk true;
                }
                break :blk false;
            },
            .subscript => |sub| sub.obj.node == .ident and std.mem.eql(u8, sub.obj.node.ident, "messages"),
            else => false,
        };
    }

    fn walkStmts(self: *FactsCollector, stmts: []const Stmt) std.mem.Allocator.Error!void {
        for (stmts) |s| {
            switch (s.node) {
                .text, .break_stmt, .continue_stmt => {},
                .output => |e| try self.walkExpr(e),
                .if_stmt => |is| {
                    for (is.branches) |br| {
                        try self.walkExpr(br.cond);
                        try self.walkStmts(br.body);
                    }
                    try self.walkStmts(is.else_body);
                },
                .for_stmt => |fs| {
                    try self.walkExpr(fs.iter);
                    const prev_len = self.msg_loop_vars.items.len;
                    if (iterReferencesMessages(fs.iter) and fs.targets.len == 1) {
                        try self.msg_loop_vars.append(self.arena, fs.targets[0]);
                    }
                    if (fs.filter_cond) |fc| try self.walkExpr(fc);
                    try self.walkStmts(fs.body);
                    self.msg_loop_vars.items.len = prev_len;
                    try self.walkStmts(fs.else_body);
                },
                .set_assign => |sa| {
                    try self.walkExpr(sa.value);
                },
                .set_block => |sb| {
                    for (sb.filters) |f| try self.walkArgs(f.args);
                    try self.walkStmts(sb.body);
                },
                .macro_stmt => |ms| {
                    for (ms.params) |p| {
                        if (p.default) |d| try self.walkExpr(d);
                    }
                    try self.walkStmts(ms.body);
                },
                .call_stmt => |cs| {
                    try self.walkExpr(cs.callee);
                    for (cs.caller_params) |p| {
                        if (p.default) |d| try self.walkExpr(d);
                    }
                    try self.walkStmts(cs.body);
                },
                .filter_stmt => |fl| {
                    for (fl.filters) |f| try self.walkArgs(f.args);
                    try self.walkStmts(fl.body);
                },
                .generation_stmt => |body| {
                    self.uses_generation_block = true;
                    try self.walkStmts(body);
                },
            }
        }
    }

    fn iterReferencesMessages(expr: *const Expr) bool {
        return switch (expr.node) {
            .ident => |name| std.mem.eql(u8, name, "messages"),
            .slice => |sl| iterReferencesMessages(sl.obj),
            .filter => |f| iterReferencesMessages(f.value),
            else => false,
        };
    }

    fn walkArgs(self: *FactsCollector, args: []const CallArg) std.mem.Allocator.Error!void {
        for (args) |a| {
            switch (a) {
                .positional => |e| try self.walkExpr(e),
                .star => |e| try self.walkExpr(e),
                .keyword => |kw| try self.walkExpr(kw.value),
                .double_star => |e| try self.walkExpr(e),
            }
        }
    }

    fn walkExpr(self: *FactsCollector, expr: *const Expr) std.mem.Allocator.Error!void {
        switch (expr.node) {
            .none_lit, .bool_lit, .int_lit, .bigint_lit, .float_lit, .str_lit => {},
            .ident => |name| {
                if (std.mem.eql(u8, name, "strftime_now")) self.uses_strftime_now = true;
                try self.addUnique(&self.read_vars, name);
            },
            .list => |elems| for (elems) |e| try self.walkExpr(e),
            .tuple => |elems| for (elems) |e| try self.walkExpr(e),
            .dict => |pairs| for (pairs) |p| {
                try self.walkExpr(p.key);
                try self.walkExpr(p.value);
            },
            .unary => |u| try self.walkExpr(u.operand),
            .binary => |b| {
                try self.walkExpr(b.lhs);
                try self.walkExpr(b.rhs);
            },
            .compare => |cmp| {
                try self.walkExpr(cmp.first);
                if (cmp.first.node == .str_lit) try self.addUnique(&self.compared_literals, cmp.first.node.str_lit);
                for (cmp.terms) |t| {
                    try self.walkExpr(t.rhs);
                    if (t.rhs.node == .str_lit) try self.addUnique(&self.compared_literals, t.rhs.node.str_lit);
                }
            },
            .ternary => |t| {
                try self.walkExpr(t.true_expr);
                try self.walkExpr(t.cond);
                if (t.false_expr) |f| try self.walkExpr(f);
            },
            .getattr => |ga| {
                try self.walkExpr(ga.obj);
                if (self.isMsgExpr(ga.obj)) {
                    try self.addUnique(&self.message_attrs, ga.attr);
                }
            },
            .subscript => |sub| {
                try self.walkExpr(sub.obj);
                try self.walkExpr(sub.key);
                if (self.isMsgExpr(sub.obj) and sub.key.node == .str_lit) {
                    try self.addUnique(&self.message_attrs, sub.key.node.str_lit);
                }
            },
            .slice => |sl| {
                try self.walkExpr(sl.obj);
                if (sl.start) |s| try self.walkExpr(s);
                if (sl.stop) |s| try self.walkExpr(s);
                if (sl.step) |s| try self.walkExpr(s);
            },
            .call => |c| {
                try self.walkExpr(c.callee);
                try self.walkArgs(c.args);
                if (c.callee.node == .ident and std.mem.eql(u8, c.callee.node.ident, "raise_exception")) {
                    for (c.args) |a| {
                        if (a == .positional and a.positional.node == .str_lit) {
                            try self.addUnique(&self.raise_literals, a.positional.node.str_lit);
                        }
                    }
                }
                if (c.callee.node == .getattr and self.isMsgExpr(c.callee.node.getattr.obj) and
                    std.mem.eql(u8, c.callee.node.getattr.attr, "get") and c.args.len >= 1)
                {
                    if (c.args[0] == .positional and c.args[0].positional.node == .str_lit) {
                        try self.addUnique(&self.message_attrs, c.args[0].positional.node.str_lit);
                    }
                }
            },
            .filter => |f| {
                try self.walkExpr(f.value);
                try self.walkArgs(f.filter.args);
            },
            .test_expr => |te| {
                try self.walkExpr(te.value);
                try self.walkArgs(te.args);
                if (te.args.len == 1 and te.args[0] == .positional and te.args[0].positional.node == .str_lit) {
                    try self.addUnique(&self.compared_literals, te.args[0].positional.node.str_lit);
                }
            },
        }
    }
};

// ============================================================================
// Compiled Immutable Template
// ============================================================================

/// Immutable compiled Jinja2 template safe for concurrent `render` calls.
pub const Template = struct {
    arena: std.heap.ArenaAllocator,
    stmts: []const Stmt,
    facts: Facts,

    pub fn compile(allocator: std.mem.Allocator, source: []const u8, opts: CompileOptions) Error!Template {
        var arena = std.heap.ArenaAllocator.init(allocator);
        errdefer arena.deinit();
        const a = arena.allocator();

        const normalized = try normalizeTemplateSource(a, source);
        var compile_steps: usize = 0;

        var lexer = Lexer{
            .arena = a,
            .src = normalized,
            .opts = opts,
            .steps = &compile_steps,
        };
        const tokens = try lexer.tokenize();

        var parser = Parser{
            .arena = a,
            .tokens = tokens,
            .limits = opts.limits,
            .steps = &compile_steps,
        };
        const stmts = try parser.parseBlock(&.{});

        var fc = FactsCollector{ .arena = a };
        try fc.walkStmts(stmts);

        return .{
            .arena = arena,
            .stmts = stmts,
            .facts = .{
                .read_vars = fc.read_vars.items,
                .message_attrs = fc.message_attrs.items,
                .compared_literals = fc.compared_literals.items,
                .raise_literals = fc.raise_literals.items,
                .uses_strftime_now = fc.uses_strftime_now,
                .uses_generation_block = fc.uses_generation_block,
            },
        };
    }

    pub fn deinit(self: *Template) void {
        self.arena.deinit();
        self.stmts = &.{};
        self.facts = .{};
    }

    fn estimateOutputCapacity(context_vars: *const JDict) usize {
        var est: usize = 512;
        if (context_vars.getStr("messages")) |mv| {
            if (mv == .list) {
                for (mv.list.items.items) |m| {
                    if (m == .dict) {
                        if (m.dict.getStr("content")) |cv| {
                            switch (cv) {
                                .string => |s| est += s.bytes.len + 32,
                                .list => |pl| {
                                    for (pl.items.items) |part| {
                                        if (part == .dict) {
                                            if (part.dict.getStr("text")) |tv| {
                                                if (tv == .string) est += tv.string.bytes.len + 16;
                                            }
                                        }
                                    }
                                },
                                else => {},
                            }
                        }
                        if (m.dict.getStr("reasoning_content")) |rv| {
                            if (rv == .string) est += rv.string.bytes.len + 24;
                        }
                        est += 48;
                    }
                }
            }
        }
        if (context_vars.getStr("tools")) |tv| {
            if (tv == .list) {
                est += tv.list.items.items.len * 512;
            }
        }
        return est;
    }

    /// Renders this compiled template using `context_vars` (populated via `ContextBuilder` or
    /// `JDict`) and returns owned rendered bytes + byte-origin `PromptSpan`s.
    pub fn render(
        self: *const Template,
        allocator: std.mem.Allocator,
        context_vars: *const JDict,
        opts: RenderOptions,
    ) Error!RenderResult {
        var metered = MeteredAllocator{
            .child = allocator,
            .limit = opts.limits.max_arena_bytes,
        };
        var render_arena = std.heap.ArenaAllocator.init(metered.allocator());
        defer render_arena.deinit();
        const ra = render_arena.allocator();

        const root_frame = try ra.create(Frame);
        root_frame.* = .{
            .parent = null,
            .is_call_boundary = true,
        };
        try root_frame.vars.ensureTotalCapacity(ra, @intCast(context_vars.entries.items.len + 8));
        // Populate builtins in root frame.
        try root_frame.vars.put(ra, "range", .{ .builtin_fn = .range });
        try root_frame.vars.put(ra, "namespace", .{ .builtin_fn = .namespace });
        try root_frame.vars.put(ra, "raise_exception", .{ .builtin_fn = .raise_exception });
        try root_frame.vars.put(ra, "strftime_now", .{ .builtin_fn = .strftime_now });
        try root_frame.vars.put(ra, "dict", .{ .builtin_fn = .dict });

        // Overlay caller-supplied context variables.
        for (context_vars.entries.items) |entry| {
            if (entry.key == .string) {
                try root_frame.vars.put(ra, entry.key.string.bytes, entry.value);
            }
        }

        // Allocate root OutputWriter directly on `metered.allocator()` (backed by `allocator`)
        // with pre-sized capacity so the final prompt transfers ownership via `toOwnedSlice`
        // without a full-prompt `allocator.dupe` copy while still honoring `max_arena_bytes`.
        const out_alloc = metered.allocator();
        var out = OutputWriter{
            .alloc = out_alloc,
            .max_bytes = opts.limits.max_output_bytes,
        };
        errdefer {
            out.bytes.deinit(allocator);
            out.spans.deinit(allocator);
        }
        const max_presize = @min(opts.limits.max_output_bytes, opts.limits.max_arena_bytes / 2);
        const init_cap = @min(estimateOutputCapacity(context_vars), max_presize);
        if (init_cap >= 256) {
            out.bytes.ensureTotalCapacity(out_alloc, init_cap) catch {
                metered.exceeded = false;
            };
        }
        if (max_presize >= 1024) {
            out.spans.ensureTotalCapacity(out_alloc, 32) catch {
                metered.exceeded = false;
            };
        }

        var eval = Evaluator{
            .caller_alloc = allocator,
            .arena = ra,
            .metered = &metered,
            .opts = opts,
            .out = &out,
        };

        const flow = eval.execBlock(self.stmts, root_frame) catch |err| {
            if (err == error.OutOfMemory and metered.exceeded) return error.MemoryLimitExceeded;
            return err;
        };
        if (flow != .normal) return error.SyntaxError;

        if (out.single_js) |js| {
            out.bytes.deinit(allocator);
            out.spans.deinit(allocator);
            out.bytes = .empty;
            out.spans = .empty;
            const owned_text = try allocator.dupe(u8, js.bytes);
            errdefer allocator.free(owned_text);
            if (js.bytes.len == 0) {
                return .{ .text = owned_text, .spans = &.{} };
            }
            if (js.runs.len == 0) {
                const owned_spans = try allocator.alloc(PromptSpan, 1);
                owned_spans[0] = .{ .start = 0, .len = js.bytes.len, .origin = js.uniform_origin };
                return .{ .text = owned_text, .spans = owned_spans };
            }
            var spans_buf: std.ArrayList(PromptSpan) = .empty;
            errdefer spans_buf.deinit(allocator);
            try spans_buf.ensureTotalCapacity(allocator, js.runs.len);
            var off: usize = 0;
            for (js.runs) |r| {
                const end = @min(off + r.len, js.bytes.len);
                if (end > off) {
                    const len = end - off;
                    if (spans_buf.items.len > 0 and
                        spans_buf.items[spans_buf.items.len - 1].origin == r.origin and
                        spans_buf.items[spans_buf.items.len - 1].start + spans_buf.items[spans_buf.items.len - 1].len == off)
                    {
                        spans_buf.items[spans_buf.items.len - 1].len += len;
                    } else {
                        try spans_buf.append(allocator, .{ .start = off, .len = len, .origin = r.origin });
                    }
                }
                off = end;
            }
            if (off < js.bytes.len) {
                try spans_buf.append(allocator, .{ .start = off, .len = js.bytes.len - off, .origin = js.uniform_origin });
            }
            return .{ .text = owned_text, .spans = try spans_buf.toOwnedSlice(allocator) };
        }

        const owned_text = try out.bytes.toOwnedSlice(allocator);
        errdefer allocator.free(owned_text);
        const owned_spans = try out.spans.toOwnedSlice(allocator);
        return .{
            .text = owned_text,
            .spans = owned_spans,
        };
    }
};

// ============================================================================
// Runtime Evaluator
// ============================================================================

const Frame = struct {
    parent: ?*Frame,
    vars: std.StringHashMapUnmanaged(Value) = .empty,
    inline_key: ?[]const u8 = null,
    inline_val: Value = .none,
    loop_dict: ?*JDict = null,
    is_call_boundary: bool = false,

    fn lookup(self: *const Frame, name: []const u8) ?Value {
        var cur: ?*const Frame = self;
        while (cur) |f| {
            if (f.vars.count() != 0) {
                if (f.vars.get(name)) |v| return v;
            }
            if (f.loop_dict) |ld| {
                if (std.mem.eql(u8, "loop", name)) return .{ .dict = ld };
            }
            if (f.inline_key) |ik| {
                if (std.mem.eql(u8, ik, name)) return f.inline_val;
            }
            cur = f.parent;
        }
        return null;
    }

    fn lookupMut(self: *Frame, name: []const u8) ?*Value {
        var cur: ?*Frame = self;
        while (cur) |f| {
            if (f.vars.count() != 0) {
                if (f.vars.getPtr(name)) |ptr| return ptr;
            }
            if (f.loop_dict != null and std.mem.eql(u8, "loop", name)) return null;
            if (f.inline_key) |ik| {
                if (std.mem.eql(u8, ik, name)) return &f.inline_val;
            }
            cur = f.parent;
        }
        return null;
    }
};

const Flow = enum {
    normal,
    brk,
    cont,
};

const EvalKwArg = struct {
    name: []const u8,
    value: Value,
};

const CallArgsStorage = struct {
    pos_inline: [4]Value = undefined,
    pos_len: usize = 0,
    pos_heap: std.ArrayList(Value) = .empty,
    kw_inline: [2]EvalKwArg = undefined,
    kw_len: usize = 0,
    kw_heap: std.ArrayList(EvalKwArg) = .empty,

    fn appendPos(self: *CallArgsStorage, arena: std.mem.Allocator, val: Value) std.mem.Allocator.Error!void {
        if (self.pos_heap.items.len == 0 and self.pos_len < self.pos_inline.len) {
            self.pos_inline[self.pos_len] = val;
            self.pos_len += 1;
            return;
        }
        if (self.pos_heap.items.len == 0) {
            try self.pos_heap.ensureTotalCapacity(arena, self.pos_len + 1);
            self.pos_heap.appendSliceAssumeCapacity(self.pos_inline[0..self.pos_len]);
        }
        try self.pos_heap.append(arena, val);
    }

    fn appendPosSlice(self: *CallArgsStorage, arena: std.mem.Allocator, vals: []const Value) std.mem.Allocator.Error!void {
        if (vals.len == 0) return;
        if (self.pos_heap.items.len == 0 and self.pos_len + vals.len <= self.pos_inline.len) {
            @memcpy(self.pos_inline[self.pos_len .. self.pos_len + vals.len], vals);
            self.pos_len += vals.len;
            return;
        }
        if (self.pos_heap.items.len == 0) {
            try self.pos_heap.ensureTotalCapacity(arena, self.pos_len + vals.len);
            self.pos_heap.appendSliceAssumeCapacity(self.pos_inline[0..self.pos_len]);
        }
        try self.pos_heap.appendSlice(arena, vals);
    }

    fn appendKw(self: *CallArgsStorage, arena: std.mem.Allocator, kw: EvalKwArg) std.mem.Allocator.Error!void {
        if (self.kw_heap.items.len == 0 and self.kw_len < self.kw_inline.len) {
            self.kw_inline[self.kw_len] = kw;
            self.kw_len += 1;
            return;
        }
        if (self.kw_heap.items.len == 0) {
            try self.kw_heap.ensureTotalCapacity(arena, self.kw_len + 1);
            self.kw_heap.appendSliceAssumeCapacity(self.kw_inline[0..self.kw_len]);
        }
        try self.kw_heap.append(arena, kw);
    }

    fn view(self: *const CallArgsStorage) EvalCallArgs {
        return .{
            .pos = if (self.pos_heap.items.len > 0) self.pos_heap.items else self.pos_inline[0..self.pos_len],
            .kw = if (self.kw_heap.items.len > 0) self.kw_heap.items else self.kw_inline[0..self.kw_len],
        };
    }
};

const EvalCallArgs = struct {
    pos: []const Value = &.{},
    kw: []const EvalKwArg = &.{},

    fn getKw(self: EvalCallArgs, name: []const u8) ?Value {
        for (self.kw) |kv| {
            if (std.mem.eql(u8, kv.name, name)) return kv.value;
        }
        return null;
    }
};

const Evaluator = struct {
    caller_alloc: std.mem.Allocator,
    arena: std.mem.Allocator,
    metered: *MeteredAllocator,
    opts: RenderOptions,
    out: *OutputWriter,
    steps: usize = 0,
    call_depth: usize = 0,

    fn step(self: *Evaluator) Error!void {
        self.steps += 1;
        if (self.steps > self.opts.limits.max_render_steps) return error.StepLimitExceeded;
    }

    fn newFrame(self: *Evaluator, parent: ?*Frame, is_call_boundary: bool) Error!*Frame {
        const f = try self.arena.create(Frame);
        f.* = .{
            .parent = parent,
            .is_call_boundary = is_call_boundary,
        };
        return f;
    }

    fn execBlock(self: *Evaluator, stmts: []const Stmt, frame: *Frame) Error!Flow {
        for (stmts) |*stmt| {
            try self.step();
            const flow = try self.execStmt(stmt, frame);
            if (flow != .normal) return flow;
        }
        return .normal;
    }

    fn execStmt(self: *Evaluator, stmt: *const Stmt, frame: *Frame) Error!Flow {
        switch (stmt.node) {
            .text => |t| {
                try self.out.appendSlice(t, .template);
                return .normal;
            },
            .output => |e| {
                const v = try self.evalExpr(e, frame);
                try self.writeValue(v);
                return .normal;
            },
            .if_stmt => |is| {
                for (is.branches) |br| {
                    const cond = try self.evalExpr(br.cond, frame);
                    if (cond.isTruthy()) {
                        return self.execBlock(br.body, frame);
                    }
                }
                return self.execBlock(is.else_body, frame);
            },
            .for_stmt => |fs| {
                return self.execFor(fs, frame);
            },
            .break_stmt => return .brk,
            .continue_stmt => return .cont,
            .set_assign => |sa| {
                const val = try self.evalExpr(sa.value, frame);
                switch (sa.target) {
                    .ident => |name| try frame.vars.put(self.arena, name, val),
                    .tuple => |names| {
                        const elems = try self.materializeIterable(val);
                        if (elems.len != names.len) return error.ValueError;
                        for (names, elems) |n, elem| {
                            try frame.vars.put(self.arena, n, elem);
                        }
                    },
                    .attr => |a| {
                        const obj_ptr = frame.lookupMut(a.obj) orelse return error.TypeError;
                        if (obj_ptr.* != .namespace) return error.TypeError;
                        try obj_ptr.namespace.putStr(self.arena, a.field, val);
                    },
                }
                return .normal;
            },
            .set_block => |sb| {
                const child = try self.newFrame(frame, false);
                var captured = OutputWriter{ .alloc = self.arena, .max_bytes = self.opts.limits.max_output_bytes };
                const prev_out = self.out;
                self.out = &captured;
                defer self.out = prev_out;

                const flow = try self.execBlock(sb.body, child);
                if (flow != .normal) return flow;

                var val: Value = .{ .string = try captured.toJString() };
                for (sb.filters) |flt| {
                    val = try self.applyFilter(val, flt, frame);
                }
                try frame.vars.put(self.arena, sb.name, val);
                return .normal;
            },
            .macro_stmt => |*ms| {
                try frame.vars.put(self.arena, ms.name, .{
                    .macro = .{ .def = ms, .closure = frame },
                });
                return .normal;
            },
            .call_stmt => |cs| {
                if (cs.callee.node != .call) return error.SyntaxError;
                const call_node = cs.callee.node.call;
                const callee_val = try self.evalExpr(call_node.callee, frame);
                var args_storage: CallArgsStorage = .{};
                const args = try self.evalCallArgs(&args_storage, call_node.args, frame);
                const caller_val = Value{
                    .caller = .{
                        .params = cs.caller_params,
                        .body = cs.body,
                        .closure = frame,
                    },
                };
                const res = try self.invokeCallable(callee_val, args, caller_val, stmt.line, stmt.col);
                try self.writeValue(res);
                return .normal;
            },
            .filter_stmt => |fl| {
                const child = try self.newFrame(frame, false);
                var captured = OutputWriter{ .alloc = self.arena, .max_bytes = self.opts.limits.max_output_bytes };
                const prev_out = self.out;
                self.out = &captured;
                defer self.out = prev_out;

                const flow = try self.execBlock(fl.body, child);
                if (flow != .normal) return flow;

                var val: Value = .{ .string = try captured.toJString() };
                for (fl.filters) |flt| {
                    val = try self.applyFilter(val, flt, frame);
                }
                self.out = prev_out;
                try self.writeValue(val);
                return .normal;
            },
            .generation_stmt => |body| {
                // `generation` is a call boundary blocking break/continue.
                const child = try self.newFrame(frame, true);
                const flow = try self.execBlock(body, child);
                if (flow != .normal) return error.SyntaxError;
                return .normal;
            },
        }
    }

    fn execFor(self: *Evaluator, fs: anytype, frame: *Frame) Error!Flow {
        const iter_val = try self.evalExpr(fs.iter, frame);

        // Pre-filter items if `for x in iter if cond` is present, so `loop.length`, `loop.last`,
        // `loop.revindex`, and `loop.nextitem` are exact even for filtered loops.
        var items: []const Value = &.{};
        if (fs.filter_cond == null and iter_val == .range) {
            const r = iter_val.range;
            const total = r.length();
            if (total > self.opts.limits.max_range_items) return error.RangeLimitExceeded;
            if (total == 0) {
                return self.execBlock(fs.else_body, frame);
            }
            if (fs.can_reuse_frame) {
                var iter_frame = Frame{ .parent = frame, .is_call_boundary = false };
                if (fs.targets.len > 1) {
                    try iter_frame.vars.ensureTotalCapacity(self.arena, @intCast(fs.targets.len + 2));
                }
                const loop_alloc = self.metered.allocator();
                var loop_dict_storage: JDict = .{};
                defer if (fs.uses_loop) {
                    loop_dict_storage.entries.deinit(loop_alloc);
                    loop_dict_storage.str_index.deinit(loop_alloc);
                };
                if (fs.uses_loop) {
                    try initLoopDictInPlace(&loop_dict_storage, loop_alloc, total);
                    iter_frame.loop_dict = &loop_dict_storage;
                }
                var idx: usize = 0;
                while (idx < total) : (idx += 1) {
                    try self.step();
                    if (iter_frame.vars.count() != 0) iter_frame.vars.clearRetainingCapacity();
                    const cur_val = Value{ .int = r.itemAt(idx) };
                    if (fs.targets.len == 1) {
                        iter_frame.inline_key = fs.targets[0];
                        iter_frame.inline_val = cur_val;
                    } else {
                        try self.bindForTargets(fs.targets, cur_val, &iter_frame);
                    }
                    if (fs.uses_loop) {
                        updateReusableLoopObject(
                            &loop_dict_storage,
                            idx,
                            total,
                            if (idx > 0) Value{ .int = r.itemAt(idx - 1) } else Value{ .undefined_val = "previtem" },
                            if (idx + 1 < total) Value{ .int = r.itemAt(idx + 1) } else Value{ .undefined_val = "nextitem" },
                        );
                    }

                    const flow = try self.execBlock(fs.body, &iter_frame);
                    switch (flow) {
                        .normal, .cont => {},
                        .brk => break,
                    }
                }
            } else {
                var idx: usize = 0;
                while (idx < total) : (idx += 1) {
                    try self.step();
                    const iter_frame = try self.newFrame(frame, false);
                    const cur_val = Value{ .int = r.itemAt(idx) };
                    try self.bindForTargets(fs.targets, cur_val, iter_frame);
                    if (fs.uses_loop) {
                        const loop_dict = try self.buildLoopObject(
                            idx,
                            total,
                            if (idx > 0) Value{ .int = r.itemAt(idx - 1) } else Value{ .undefined_val = "previtem" },
                            if (idx + 1 < total) Value{ .int = r.itemAt(idx + 1) } else Value{ .undefined_val = "nextitem" },
                        );
                        try iter_frame.vars.put(self.arena, "loop", .{ .dict = loop_dict });
                    }

                    const flow = try self.execBlock(fs.body, iter_frame);
                    switch (flow) {
                        .normal, .cont => {},
                        .brk => break,
                    }
                }
            }
            return .normal;
        }

        const raw_items = try self.materializeIterable(iter_val);
        if (fs.filter_cond) |fc| {
            var filtered: std.ArrayList(Value) = .empty;
            var cond_frame = Frame{ .parent = frame, .is_call_boundary = false };
            if (fs.targets.len > 1) {
                try cond_frame.vars.ensureTotalCapacity(self.arena, @intCast(fs.targets.len + 2));
            }
            for (raw_items) |item| {
                try self.step();
                if (cond_frame.vars.count() != 0) cond_frame.vars.clearRetainingCapacity();
                if (fs.targets.len == 1) {
                    cond_frame.inline_key = fs.targets[0];
                    cond_frame.inline_val = item;
                } else {
                    try self.bindForTargets(fs.targets, item, &cond_frame);
                }
                const keep = try self.evalExpr(fc, &cond_frame);
                if (keep.isTruthy()) {
                    try filtered.append(self.arena, item);
                }
            }
            items = filtered.items;
        } else {
            items = raw_items;
        }

        if (items.len == 0) {
            return self.execBlock(fs.else_body, frame);
        }

        if (fs.can_reuse_frame) {
            var iter_frame = Frame{ .parent = frame, .is_call_boundary = false };
            if (fs.targets.len > 1) {
                try iter_frame.vars.ensureTotalCapacity(self.arena, @intCast(fs.targets.len + 2));
            }
            const loop_alloc = self.metered.allocator();
            var loop_dict_storage: JDict = .{};
            defer if (fs.uses_loop) {
                loop_dict_storage.entries.deinit(loop_alloc);
                loop_dict_storage.str_index.deinit(loop_alloc);
            };
            if (fs.uses_loop) {
                try initLoopDictInPlace(&loop_dict_storage, loop_alloc, items.len);
                iter_frame.loop_dict = &loop_dict_storage;
            }
            for (items, 0..) |item, idx| {
                try self.step();
                if (iter_frame.vars.count() != 0) iter_frame.vars.clearRetainingCapacity();
                if (fs.targets.len == 1) {
                    iter_frame.inline_key = fs.targets[0];
                    iter_frame.inline_val = item;
                } else {
                    try self.bindForTargets(fs.targets, item, &iter_frame);
                }
                if (fs.uses_loop) {
                    const prev_item: Value = if (idx > 0) items[idx - 1] else .{ .undefined_val = "previtem" };
                    const next_item: Value = if (idx + 1 < items.len) items[idx + 1] else .{ .undefined_val = "nextitem" };
                    updateReusableLoopObject(&loop_dict_storage, idx, items.len, prev_item, next_item);
                }

                const flow = try self.execBlock(fs.body, &iter_frame);
                switch (flow) {
                    .normal, .cont => {},
                    .brk => break,
                }
            }
            return .normal;
        }

        for (items, 0..) |item, idx| {
            try self.step();
            // Fresh arena-allocated child frame per iteration so `{% set %}` NEVER leaks across iterations
            // and escaped macro/caller closures remain memory-safe.
            const iter_frame = try self.newFrame(frame, false);
            try self.bindForTargets(fs.targets, item, iter_frame);
            if (fs.uses_loop) {
                const prev_item: Value = if (idx > 0) items[idx - 1] else .{ .undefined_val = "previtem" };
                const next_item: Value = if (idx + 1 < items.len) items[idx + 1] else .{ .undefined_val = "nextitem" };
                const loop_dict = try self.buildLoopObject(idx, items.len, prev_item, next_item);
                try iter_frame.vars.put(self.arena, "loop", .{ .dict = loop_dict });
            }

            const flow = try self.execBlock(fs.body, iter_frame);
            switch (flow) {
                .normal, .cont => {},
                .brk => break,
            }
        }
        return .normal;
    }

    fn bindForTargets(self: *Evaluator, targets: []const []const u8, item: Value, frame: *Frame) Error!void {
        if (targets.len == 1) {
            try frame.vars.put(self.arena, targets[0], item);
            return;
        }
        const elems = try self.materializeIterable(item);
        if (elems.len != targets.len) return error.ValueError;
        for (targets, elems) |name, val| {
            try frame.vars.put(self.arena, name, val);
        }
    }

    fn initLoopDictInPlace(d: *JDict, alloc: std.mem.Allocator, total: usize) std.mem.Allocator.Error!void {
        try d.entries.ensureTotalCapacity(alloc, 9);
        try d.str_index.ensureTotalCapacity(alloc, 9);
        try d.putStr(alloc, "index", .{ .int = 1 });
        try d.putStr(alloc, "index0", .{ .int = 0 });
        try d.putStr(alloc, "revindex", .{ .int = @intCast(total) });
        try d.putStr(alloc, "revindex0", .{ .int = @intCast(total -| 1) });
        try d.putStr(alloc, "first", .{ .bool_val = true });
        try d.putStr(alloc, "last", .{ .bool_val = total == 1 });
        try d.putStr(alloc, "length", .{ .int = @intCast(total) });
        try d.putStr(alloc, "previtem", .{ .undefined_val = "previtem" });
        try d.putStr(alloc, "nextitem", .{ .undefined_val = "nextitem" });
    }

    fn initReusableLoopObject(self: *Evaluator, total: usize) Error!*JDict {
        const d = try self.arena.create(JDict);
        d.* = .{};
        try initLoopDictInPlace(d, self.arena, total);
        return d;
    }

    inline fn updateReusableLoopObject(d: *JDict, idx: usize, total: usize, prev_item: Value, next_item: Value) void {
        d.entries.items[0].value = .{ .int = @intCast(idx + 1) };
        d.entries.items[1].value = .{ .int = @intCast(idx) };
        d.entries.items[2].value = .{ .int = @intCast(total - idx) };
        d.entries.items[3].value = .{ .int = @intCast(total - idx - 1) };
        d.entries.items[4].value = .{ .bool_val = idx == 0 };
        d.entries.items[5].value = .{ .bool_val = idx + 1 == total };
        d.entries.items[6].value = .{ .int = @intCast(total) };
        d.entries.items[7].value = prev_item;
        d.entries.items[8].value = next_item;
    }

    fn buildLoopObject(self: *Evaluator, idx: usize, total: usize, prev_item: Value, next_item: Value) Error!*JDict {
        const d = try self.initReusableLoopObject(total);
        updateReusableLoopObject(d, idx, total, prev_item, next_item);
        return d;
    }

    fn materializeIterable(self: *Evaluator, val: Value) Error![]const Value {
        return switch (val) {
            .undefined_val => &.{},
            .list => |l| l.items.items,
            .dict => |d| blk: {
                const keys = try self.arena.alloc(Value, d.entries.items.len);
                for (d.entries.items, 0..) |e, i| keys[i] = e.key;
                break :blk keys;
            },
            .namespace => |d| blk: {
                const keys = try self.arena.alloc(Value, d.entries.items.len);
                for (d.entries.items, 0..) |e, i| keys[i] = e.key;
                break :blk keys;
            },
            .string => |s| blk: {
                var chars: std.ArrayList(Value) = .empty;
                var pos: usize = 0;
                while (pos < s.bytes.len) {
                    try self.step();
                    const ch = decodeUtf8At(s.bytes, pos);
                    if (ch.len == 0) break;
                    const sub = try sliceJStringBytes(self.arena, s, pos, pos + ch.len);
                    try chars.append(self.arena, .{ .string = sub });
                    pos += ch.len;
                }
                break :blk chars.items;
            },
            .range => |r| blk: {
                const n = r.length();
                if (n > self.opts.limits.max_range_items) return error.RangeLimitExceeded;
                const arr = try self.arena.alloc(Value, n);
                for (0..n) |i| {
                    if (i % 64 == 0) try self.step();
                    arr[i] = .{ .int = r.itemAt(i) };
                }
                break :blk arr;
            },
            else => error.TypeError,
        };
    }

    fn evalExpr(self: *Evaluator, expr: *const Expr, frame: *Frame) Error!Value {
        try self.step();
        return switch (expr.node) {
            .none_lit => .none,
            .bool_lit => |b| .{ .bool_val = b },
            .int_lit => |n| .{ .int = n },
            .bigint_lit => |s| .{ .bigint = s },
            .float_lit => |f| .{ .float = f },
            .str_lit => |s| .{ .string = JString.fromLiteral(s) },
            .ident => |name| frame.lookup(name) orelse .{ .undefined_val = name },
            .list => |elems| blk: {
                const list = try self.arena.create(JList);
                list.* = .{};
                try list.items.ensureTotalCapacity(self.arena, elems.len);
                for (elems) |e| {
                    list.items.appendAssumeCapacity(try self.evalExpr(e, frame));
                }
                break :blk .{ .list = list };
            },
            .tuple => |elems| blk: {
                const list = try self.arena.create(JList);
                list.* = .{ .is_tuple = true };
                try list.items.ensureTotalCapacity(self.arena, elems.len);
                for (elems) |e| {
                    list.items.appendAssumeCapacity(try self.evalExpr(e, frame));
                }
                break :blk .{ .list = list };
            },
            .dict => |pairs| blk: {
                const d = try self.arena.create(JDict);
                d.* = .{};
                for (pairs) |p| {
                    const k = try self.evalExpr(p.key, frame);
                    const v = try self.evalExpr(p.value, frame);
                    try d.put(self.arena, k, v);
                }
                break :blk .{ .dict = d };
            },
            .unary => |u| blk: {
                const v = try self.evalExpr(u.operand, frame);
                break :blk switch (u.op) {
                    .not_op => .{ .bool_val = !v.isTruthy() },
                    .neg => switch (v) {
                        .int => |n| .{ .int = std.math.negate(n) catch return error.ValueError },
                        .float => |f| .{ .float = -f },
                        .bool_val => |b| .{ .int = if (b) -1 else 0 },
                        else => return error.TypeError,
                    },
                    .pos => switch (v) {
                        .int, .float => v,
                        .bool_val => |b| .{ .int = if (b) 1 else 0 },
                        else => return error.TypeError,
                    },
                };
            },
            .binary => |b| self.evalBinary(b.op, b.lhs, b.rhs, frame),
            .compare => |cmp| blk: {
                var prev = try self.evalExpr(cmp.first, frame);
                for (cmp.terms) |t| {
                    const next = try self.evalExpr(t.rhs, frame);
                    if (!(try self.evalComparePair(t.op, prev, next))) {
                        break :blk .{ .bool_val = false };
                    }
                    prev = next;
                }
                break :blk .{ .bool_val = true };
            },
            .ternary => |t| blk: {
                const cond = try self.evalExpr(t.cond, frame);
                if (cond.isTruthy()) {
                    break :blk try self.evalExpr(t.true_expr, frame);
                }
                if (t.false_expr) |fe| {
                    break :blk try self.evalExpr(fe, frame);
                }
                break :blk .{ .undefined_val = "" };
            },
            .getattr => |ga| blk: {
                const obj = try self.evalExpr(ga.obj, frame);
                break :blk try self.getAttr(obj, ga.attr);
            },
            .subscript => |sub| blk: {
                const obj = try self.evalExpr(sub.obj, frame);
                const key = try self.evalExpr(sub.key, frame);
                break :blk try self.getItem(obj, key);
            },
            .slice => |sl| blk: {
                const obj = try self.evalExpr(sl.obj, frame);
                const start_v: ?Value = if (sl.start) |s| try self.evalExpr(s, frame) else null;
                const stop_v: ?Value = if (sl.stop) |s| try self.evalExpr(s, frame) else null;
                const step_v: ?Value = if (sl.step) |s| try self.evalExpr(s, frame) else null;
                break :blk try self.evalSlice(obj, start_v, stop_v, step_v);
            },
            .call => |c| blk: {
                if (c.callee.node == .getattr) {
                    const ga = c.callee.node.getattr;
                    break :blk try self.evalDirectAttrCall(ga.obj, ga.attr, c.args, frame, expr.line, expr.col);
                }
                const callee = try self.evalExpr(c.callee, frame);
                var args_storage: CallArgsStorage = .{};
                const args = try self.evalCallArgs(&args_storage, c.args, frame);
                break :blk try self.invokeCallable(callee, args, null, expr.line, expr.col);
            },
            .filter => |f| blk: {
                const v = try self.evalExpr(f.value, frame);
                break :blk try self.applyFilter(v, f.filter, frame);
            },
            .test_expr => |te| blk: {
                const v = try self.evalExpr(te.value, frame);
                var args_storage: CallArgsStorage = .{};
                const args = try self.evalCallArgs(&args_storage, te.args, frame);
                const res = try self.applyTest(v, te.name, args);
                break :blk .{ .bool_val = if (te.negated) !res else res };
            },
        };
    }

    fn evalBinary(self: *Evaluator, op: BinOp, lhs_e: *const Expr, rhs_e: *const Expr, frame: *Frame) Error!Value {
        // Short-circuiting `and` / `or` returning last evaluated operand (Python/Jinja2).
        if (op == .or_op) {
            const lhs = try self.evalExpr(lhs_e, frame);
            if (lhs.isTruthy()) return lhs;
            return self.evalExpr(rhs_e, frame);
        }
        if (op == .and_op) {
            const lhs = try self.evalExpr(lhs_e, frame);
            if (!lhs.isTruthy()) return lhs;
            return self.evalExpr(rhs_e, frame);
        }

        const lhs = try self.evalExpr(lhs_e, frame);
        const rhs = try self.evalExpr(rhs_e, frame);

        switch (op) {
            .concat => {
                const sa = try self.valueToJString(lhs);
                const sb = try self.valueToJString(rhs);
                return .{ .string = try concatJStrings(self.arena, sa, sb, self.opts.limits.max_string_bytes) };
            },
            .add => {
                if (lhs == .string and rhs == .string) {
                    return .{ .string = try concatJStrings(self.arena, lhs.string, rhs.string, self.opts.limits.max_string_bytes) };
                }
                if (lhs == .list and rhs == .list) {
                    const out = try self.arena.create(JList);
                    out.* = .{};
                    try out.items.ensureTotalCapacity(self.arena, lhs.list.items.items.len + rhs.list.items.items.len);
                    out.items.appendSliceAssumeCapacity(lhs.list.items.items);
                    out.items.appendSliceAssumeCapacity(rhs.list.items.items);
                    return .{ .list = out };
                }
                if (asInt(lhs)) |a| if (asInt(rhs)) |b| {
                    return .{ .int = std.math.add(i64, a, b) catch return error.ValueError };
                };
                if (asFloat(lhs)) |a| if (asFloat(rhs)) |b| {
                    return .{ .float = a + b };
                };
                return error.TypeError;
            },
            .sub => {
                if (asInt(lhs)) |a| if (asInt(rhs)) |b| {
                    return .{ .int = std.math.sub(i64, a, b) catch return error.ValueError };
                };
                if (asFloat(lhs)) |a| if (asFloat(rhs)) |b| {
                    return .{ .float = a - b };
                };
                return error.TypeError;
            },
            .mul => {
                // String repetition `"a" * 3` or `3 * "a"`.
                if (lhs == .string) if (asInt(rhs)) |n| return self.repeatString(lhs.string, n);
                if (rhs == .string) if (asInt(lhs)) |n| return self.repeatString(rhs.string, n);
                if (asInt(lhs)) |a| if (asInt(rhs)) |b| {
                    return .{ .int = std.math.mul(i64, a, b) catch return error.ValueError };
                };
                if (asFloat(lhs)) |a| if (asFloat(rhs)) |b| {
                    return .{ .float = a * b };
                };
                return error.TypeError;
            },
            .div => {
                const a = asFloat(lhs) orelse return error.TypeError;
                const b = asFloat(rhs) orelse return error.TypeError;
                if (b == 0.0) return error.DivisionByZero;
                return .{ .float = a / b };
            },
            .mod => {
                if (lhs == .string) {
                    return self.percentFormat(lhs.string, rhs);
                }
                if (asInt(lhs)) |a| if (asInt(rhs)) |b| {
                    return .{ .int = try pythonModInt(a, b) };
                };
                if (asFloat(lhs)) |a| if (asFloat(rhs)) |b| {
                    return .{ .float = try pythonModFloat(a, b) };
                };
                return error.TypeError;
            },
            .and_op, .or_op => unreachable,
        }
    }

    fn repeatString(self: *Evaluator, s: JString, count_i64: i64) Error!Value {
        if (count_i64 <= 0 or s.bytes.len == 0) return .{ .string = JString.fromOrigin("", s.uniform_origin) };
        const count: usize = @intCast(count_i64);
        const total = std.math.mul(usize, s.bytes.len, count) catch return error.OutputLimitExceeded;
        if (total > self.opts.limits.max_string_bytes) return error.OutputLimitExceeded;
        var w = OutputWriter{ .alloc = self.arena, .max_bytes = self.opts.limits.max_string_bytes };
        for (0..count) |_| {
            try self.step();
            try w.appendJString(s);
        }
        return .{ .string = try w.toJString() };
    }

    fn evalComparePair(self: *Evaluator, op: CmpOp, lhs: Value, rhs: Value) Error!bool {
        return switch (op) {
            .eq => try self.valuesEqual(lhs, rhs),
            .ne => !(try self.valuesEqual(lhs, rhs)),
            .lt => (try self.compareOrder(lhs, rhs)) == .lt,
            .le => (try self.compareOrder(lhs, rhs)) != .gt,
            .gt => (try self.compareOrder(lhs, rhs)) == .gt,
            .ge => (try self.compareOrder(lhs, rhs)) != .lt,
            .in_op => try self.evalIn(lhs, rhs),
            .not_in => !(try self.evalIn(lhs, rhs)),
        };
    }

    fn evalIn(self: *Evaluator, needle: Value, haystack: Value) Error!bool {
        return switch (haystack) {
            .undefined_val => false,
            .string => |hs| blk: {
                if (needle != .string) return error.TypeError;
                const found = try kmpFind(self.arena, hs.bytes, needle.string.bytes, 0, &self.steps, self.opts.limits.max_render_steps);
                break :blk found != null;
            },
            .list => |l| blk: {
                for (l.items.items) |elem| {
                    try self.step();
                    if (try self.valuesEqual(needle, elem)) break :blk true;
                }
                break :blk false;
            },
            .dict => |d| d.contains(needle),
            .namespace => |d| d.contains(needle),
            .range => |r| blk: {
                const iv: i128 = asInt(needle) orelse break :blk false;
                const start128: i128 = r.start;
                const stop128: i128 = r.stop;
                const step128: i128 = r.step;
                if (step128 > 0) {
                    if (iv < start128 or iv >= stop128) break :blk false;
                    break :blk @rem(iv - start128, step128) == 0;
                } else {
                    if (iv > start128 or iv <= stop128) break :blk false;
                    break :blk @rem(start128 - iv, -step128) == 0;
                }
            },
            else => error.TypeError,
        };
    }

    fn valuesEqual(self: *Evaluator, a: Value, b: Value) Error!bool {
        try self.step();
        if (a == .undefined_val and b == .undefined_val) return true;
        if (a == .undefined_val or b == .undefined_val) return false;
        if (a == .none and b == .none) return true;
        if (a == .none or b == .none) return false;
        if (a == .string and b == .string) return std.mem.eql(u8, a.string.bytes, b.string.bytes);
        if (a == .bigint and b == .bigint) return std.mem.eql(u8, a.bigint, b.bigint);
        if (asInt(a)) |ai| if (asInt(b)) |bi| return ai == bi;
        if (asFloat(a)) |af| if (asFloat(b)) |bf| return af == bf;
        if (a == .list and b == .list) {
            if (a.list.items.items.len != b.list.items.items.len) return false;
            for (a.list.items.items, b.list.items.items) |x, y| {
                if (!(try self.valuesEqual(x, y))) return false;
            }
            return true;
        }
        if (a == .dict and b == .dict) {
            if (a.dict.entries.items.len != b.dict.entries.items.len) return false;
            for (a.dict.entries.items) |e| {
                const bv = b.dict.get(e.key) orelse return false;
                if (!(try self.valuesEqual(e.value, bv))) return false;
            }
            return true;
        }
        return false;
    }

    fn compareOrder(self: *Evaluator, a: Value, b: Value) Error!std.math.Order {
        try self.step();
        if (a == .string and b == .string) {
            return std.mem.order(u8, a.string.bytes, b.string.bytes);
        }
        if (asInt(a)) |ai| if (asInt(b)) |bi| {
            return std.math.order(ai, bi);
        };
        if (asFloat(a)) |af| if (asFloat(b)) |bf| {
            return std.math.order(af, bf);
        };
        if (a == .list and b == .list) {
            const n = @min(a.list.items.items.len, b.list.items.items.len);
            for (0..n) |i| {
                const ord = try self.compareOrder(a.list.items.items[i], b.list.items.items[i]);
                if (ord != .eq) return ord;
            }
            return std.math.order(a.list.items.items.len, b.list.items.items.len);
        }
        return error.TypeError;
    }

    fn getAttr(self: *Evaluator, obj: Value, attr: []const u8) Error!Value {
        if (isDunder(attr)) return error.UnsupportedFeature;
        switch (obj) {
            .undefined_val => return .{ .undefined_val = attr },
            .dict => |d| {
                if (d.getStr(attr)) |v| return v;
                if (isDictMethod(attr)) {
                    const ptr = try self.arena.create(Value);
                    ptr.* = obj;
                    return .{ .bound_method = .{ .receiver = ptr, .name = attr } };
                }
                if (isDisallowedMutator(attr)) return error.UnsupportedFeature;
                return .{ .undefined_val = attr };
            },
            .namespace => |d| {
                if (d.getStr(attr)) |v| return v;
                if (isDictMethod(attr)) {
                    const ptr = try self.arena.create(Value);
                    ptr.* = obj;
                    return .{ .bound_method = .{ .receiver = ptr, .name = attr } };
                }
                return .{ .undefined_val = attr };
            },
            .string => {
                if (isStrMethod(attr)) {
                    const ptr = try self.arena.create(Value);
                    ptr.* = obj;
                    return .{ .bound_method = .{ .receiver = ptr, .name = attr } };
                }
                return .{ .undefined_val = attr };
            },
            .list => {
                if (std.mem.eql(u8, attr, "append")) {
                    const ptr = try self.arena.create(Value);
                    ptr.* = obj;
                    return .{ .bound_method = .{ .receiver = ptr, .name = attr } };
                }
                if (isDisallowedMutator(attr)) return error.UnsupportedFeature;
                return .{ .undefined_val = attr };
            },
            else => return .{ .undefined_val = attr },
        }
    }

    fn getItem(self: *Evaluator, obj: Value, key: Value) Error!Value {
        switch (obj) {
            .undefined_val => return .{ .undefined_val = "" },
            .dict => |d| {
                if (d.get(key)) |v| return v;
                if (key == .string) return self.getAttr(obj, key.string.bytes);
                return .{ .undefined_val = "" };
            },
            .namespace => |d| {
                if (d.get(key)) |v| return v;
                if (key == .string) return self.getAttr(obj, key.string.bytes);
                return .{ .undefined_val = "" };
            },
            .list => |l| {
                const idx_i = asInt(key) orelse return error.TypeError;
                const len128: i128 = @intCast(l.items.items.len);
                var norm: i128 = idx_i;
                if (norm < 0) norm += len128;
                if (norm < 0 or norm >= len128) return .{ .undefined_val = "" };
                return l.items.items[@intCast(norm)];
            },
            .string => |s| {
                const idx_i = asInt(key) orelse return error.TypeError;
                const cp_len = countCodepoints(s.bytes);
                const len128: i128 = @intCast(cp_len);
                var norm: i128 = idx_i;
                if (norm < 0) norm += len128;
                if (norm < 0 or norm >= len128) return .{ .undefined_val = "" };
                const target: usize = @intCast(norm);
                var pos: usize = 0;
                var cur: usize = 0;
                while (pos < s.bytes.len) {
                    const ch = decodeUtf8At(s.bytes, pos);
                    if (ch.len == 0) break;
                    if (cur == target) {
                        return .{ .string = try sliceJStringBytes(self.arena, s, pos, pos + ch.len) };
                    }
                    pos += ch.len;
                    cur += 1;
                }
                return .{ .undefined_val = "" };
            },
            .range => |r| {
                const idx_i = asInt(key) orelse return error.TypeError;
                const len128: i128 = @intCast(r.length());
                var norm: i128 = idx_i;
                if (norm < 0) norm += len128;
                if (norm < 0 or norm >= len128) return .{ .undefined_val = "" };
                return .{ .int = r.itemAt(@intCast(norm)) };
            },
            else => return .{ .undefined_val = "" },
        }
    }

    fn evalSlice(self: *Evaluator, obj: Value, start_v: ?Value, stop_v: ?Value, step_v: ?Value) Error!Value {
        if (obj == .dict or obj == .namespace) return error.TypeError;
        if (obj == .undefined_val) return .{ .undefined_val = "" };

        const start_opt: ?i64 = if (start_v) |v| (if (v == .none) null else (asInt(v) orelse return error.TypeError)) else null;
        const stop_opt: ?i64 = if (stop_v) |v| (if (v == .none) null else (asInt(v) orelse return error.TypeError)) else null;
        const step_opt: ?i64 = if (step_v) |v| (if (v == .none) null else (asInt(v) orelse return error.TypeError)) else null;

        const step128: i128 = if (step_opt) |s| @as(i128, s) else 1;
        if (step128 == 0) return error.ZeroSliceStep;

        switch (obj) {
            .list => |l| {
                const bounds = computeSliceIndices(l.items.items.len, start_opt, stop_opt, step128);
                const out = try self.arena.create(JList);
                out.* = .{ .is_tuple = l.is_tuple };
                var cur = bounds.start;
                if (step128 > 0) {
                    while (cur < bounds.stop) : (cur += step128) {
                        try self.step();
                        try out.items.append(self.arena, l.items.items[@intCast(cur)]);
                    }
                } else {
                    while (cur > bounds.stop) : (cur += step128) {
                        try self.step();
                        try out.items.append(self.arena, l.items.items[@intCast(cur)]);
                    }
                }
                return .{ .list = out };
            },
            .string => |s| {
                // Collect UTF-8 codepoint byte boundaries.
                var offsets: std.ArrayList(usize) = .empty;
                var pos: usize = 0;
                while (pos < s.bytes.len) {
                    try offsets.append(self.arena, pos);
                    const ch = decodeUtf8At(s.bytes, pos);
                    if (ch.len == 0) break;
                    pos += ch.len;
                }
                try offsets.append(self.arena, s.bytes.len);
                const cp_len = offsets.items.len - 1;
                const bounds = computeSliceIndices(cp_len, start_opt, stop_opt, step128);

                // Fast path for step == 1: exact byte slice preserving origin runs.
                if (step128 == 1) {
                    if (bounds.start >= bounds.stop) {
                        return .{ .string = JString.fromOrigin("", s.uniform_origin) };
                    }
                    const b_start = offsets.items[@intCast(bounds.start)];
                    const b_end = offsets.items[@intCast(bounds.stop)];
                    return .{ .string = try sliceJStringBytes(self.arena, s, b_start, b_end) };
                }

                var w = OutputWriter{ .alloc = self.arena, .max_bytes = self.opts.limits.max_string_bytes };
                var cur = bounds.start;
                if (step128 > 0) {
                    var cursor = OriginCursor.init(s);
                    while (cur < bounds.stop) : (cur += step128) {
                        try self.step();
                        const ci: usize = @intCast(cur);
                        const bs = offsets.items[ci];
                        const be = offsets.items[ci + 1];
                        try w.appendSlice(s.bytes[bs..be], cursor.at(bs));
                    }
                } else {
                    var cursor = OriginCursor.initReverse(s);
                    while (cur > bounds.stop) : (cur += step128) {
                        try self.step();
                        const ci: usize = @intCast(cur);
                        const bs = offsets.items[ci];
                        const be = offsets.items[ci + 1];
                        try w.appendSlice(s.bytes[bs..be], cursor.atReverse(bs));
                    }
                }
                return .{ .string = try w.toJString() };
            },
            else => return error.TypeError,
        }
    }

    fn evalDirectAttrCall(
        self: *Evaluator,
        obj_expr: *const Expr,
        attr: []const u8,
        raw_args: []const CallArg,
        frame: *Frame,
        line: usize,
        col: usize,
    ) Error!Value {
        try self.step();
        const obj = try self.evalExpr(obj_expr, frame);
        if (isDunder(attr)) return error.UnsupportedFeature;

        switch (obj) {
            .dict, .namespace => |d| {
                if (d.getStr(attr)) |v| {
                    var args_storage: CallArgsStorage = .{};
                    const args = try self.evalCallArgs(&args_storage, raw_args, frame);
                    return self.invokeCallable(v, args, null, line, col);
                }
                if (isDictMethod(attr)) {
                    var args_storage: CallArgsStorage = .{};
                    const args = try self.evalCallArgs(&args_storage, raw_args, frame);
                    if (self.call_depth >= self.opts.limits.max_call_depth) return error.RecursionLimitExceeded;
                    self.call_depth += 1;
                    defer self.call_depth -= 1;
                    return self.invokeDictMethod(d, attr, args);
                }
                if (obj == .dict and isDisallowedMutator(attr)) return error.UnsupportedFeature;
            },
            .string => |s| {
                if (isStrMethod(attr)) {
                    var args_storage: CallArgsStorage = .{};
                    const args = try self.evalCallArgs(&args_storage, raw_args, frame);
                    if (self.call_depth >= self.opts.limits.max_call_depth) return error.RecursionLimitExceeded;
                    self.call_depth += 1;
                    defer self.call_depth -= 1;
                    return self.invokeStrMethod(s, attr, args);
                }
            },
            .list => {
                if (std.mem.eql(u8, attr, "append")) {
                    var args_storage: CallArgsStorage = .{};
                    const args = try self.evalCallArgs(&args_storage, raw_args, frame);
                    if (self.call_depth >= self.opts.limits.max_call_depth) return error.RecursionLimitExceeded;
                    self.call_depth += 1;
                    defer self.call_depth -= 1;
                    return self.invokeMethod(obj, attr, args);
                }
                if (isDisallowedMutator(attr)) return error.UnsupportedFeature;
            },
            else => {},
        }

        var args_storage: CallArgsStorage = .{};
        _ = try self.evalCallArgs(&args_storage, raw_args, frame);
        if (self.call_depth >= self.opts.limits.max_call_depth) return error.RecursionLimitExceeded;
        return error.TypeError;
    }

    fn evalCallArgs(
        self: *Evaluator,
        storage: *CallArgsStorage,
        raw_args: []const CallArg,
        frame: *Frame,
    ) Error!EvalCallArgs {
        if (raw_args.len == 0) return .{};
        for (raw_args) |a| {
            switch (a) {
                .positional => |e| try storage.appendPos(self.arena, try self.evalExpr(e, frame)),
                .star => |e| {
                    const v = try self.evalExpr(e, frame);
                    const elems = try self.materializeIterable(v);
                    try storage.appendPosSlice(self.arena, elems);
                },
                .keyword => |k| {
                    try storage.appendKw(self.arena, .{ .name = k.name, .value = try self.evalExpr(k.value, frame) });
                },
                .double_star => |e| {
                    const v = try self.evalExpr(e, frame);
                    const d = switch (v) {
                        .dict => |dp| dp,
                        .namespace => |dp| dp,
                        else => return error.TypeError,
                    };
                    for (d.entries.items) |entry| {
                        if (entry.key != .string) return error.TypeError;
                        try storage.appendKw(self.arena, .{ .name = entry.key.string.bytes, .value = entry.value });
                    }
                },
            }
        }
        return storage.view();
    }

    fn invokeCallable(
        self: *Evaluator,
        callee: Value,
        args: EvalCallArgs,
        caller_opt: ?Value,
        line: usize,
        col: usize,
    ) Error!Value {
        if (self.call_depth >= self.opts.limits.max_call_depth) return error.RecursionLimitExceeded;
        self.call_depth += 1;
        defer self.call_depth -= 1;

        switch (callee) {
            .builtin_fn => |bf| return self.invokeBuiltin(bf, args, line, col),
            .bound_method => |bm| return self.invokeMethod(bm.receiver.*, bm.name, args),
            .macro => |m| {
                const call_frame = try self.newFrame(m.closure, true);
                try self.bindMacroParams(m.def.params, args, call_frame, m.closure);
                if (caller_opt) |cv| {
                    try call_frame.vars.put(self.arena, "caller", cv);
                }
                var captured = OutputWriter{ .alloc = self.arena, .max_bytes = self.opts.limits.max_output_bytes };
                const prev_out = self.out;
                self.out = &captured;
                defer self.out = prev_out;

                const flow = try self.execBlock(m.def.body, call_frame);
                if (flow != .normal) return error.SyntaxError;
                return .{ .string = try captured.toJString() };
            },
            .caller => |c| {
                const call_frame = try self.newFrame(c.closure, true);
                try self.bindMacroParams(c.params, args, call_frame, c.closure);
                var captured = OutputWriter{ .alloc = self.arena, .max_bytes = self.opts.limits.max_output_bytes };
                const prev_out = self.out;
                self.out = &captured;
                defer self.out = prev_out;

                const flow = try self.execBlock(c.body, call_frame);
                if (flow != .normal) return error.SyntaxError;
                return .{ .string = try captured.toJString() };
            },
            else => return error.TypeError,
        }
    }

    fn bindMacroParams(
        self: *Evaluator,
        params: []const MacroParam,
        args: EvalCallArgs,
        call_frame: *Frame,
        default_frame: ?*Frame,
    ) Error!void {
        for (params, 0..) |p, idx| {
            if (idx < args.pos.len) {
                try call_frame.vars.put(self.arena, p.name, args.pos[idx]);
            } else if (args.getKw(p.name)) |kv| {
                try call_frame.vars.put(self.arena, p.name, kv);
            } else if (p.default) |def_e| {
                const eval_frame = default_frame orelse call_frame;
                const dv = try self.evalExpr(def_e, eval_frame);
                try call_frame.vars.put(self.arena, p.name, dv);
            } else {
                try call_frame.vars.put(self.arena, p.name, .{ .undefined_val = p.name });
            }
        }
    }

    fn invokeBuiltin(self: *Evaluator, bf: BuiltinFn, args: EvalCallArgs, line: usize, col: usize) Error!Value {
        switch (bf) {
            .range => {
                var start: i64 = 0;
                var stop: i64 = 0;
                var step_val: i64 = 1;
                if (args.pos.len == 1) {
                    stop = asInt(args.pos[0]) orelse return error.TypeError;
                } else if (args.pos.len == 2) {
                    start = asInt(args.pos[0]) orelse return error.TypeError;
                    stop = asInt(args.pos[1]) orelse return error.TypeError;
                } else if (args.pos.len == 3) {
                    start = asInt(args.pos[0]) orelse return error.TypeError;
                    stop = asInt(args.pos[1]) orelse return error.TypeError;
                    step_val = asInt(args.pos[2]) orelse return error.TypeError;
                } else {
                    return error.TypeError;
                }
                if (step_val == 0) return error.ValueError;
                const r = JRange{ .start = start, .stop = stop, .step = step_val };
                if (r.length() > self.opts.limits.max_range_items) return error.RangeLimitExceeded;
                return .{ .range = r };
            },
            .namespace => {
                const d = try self.buildDictFromArgs(args);
                return .{ .namespace = d };
            },
            .dict => {
                const d = try self.buildDictFromArgs(args);
                return .{ .dict = d };
            },
            .raise_exception => {
                const msg_js = if (args.pos.len >= 1) try self.valueToJString(args.pos[0]) else JString.fromLiteral("Template error");
                if (self.opts.diagnostic) |diag| {
                    diag.set(self.caller_alloc, line, col, msg_js.bytes);
                }
                return error.TemplateRaised;
            },
            .strftime_now => {
                if (args.pos.len != 1 or args.pos[0] != .string) return error.TypeError;
                const fmt_s = args.pos[0].string.bytes;
                if (std.mem.indexOfScalar(u8, fmt_s, 0) != null) return error.ValueError;
                const epoch = self.opts.now_utc_seconds orelse currentUtcSeconds();
                const formatted = try formatStrftimeUtc(self.arena, fmt_s, epoch, self.opts.limits.max_string_bytes);
                return .{ .string = JString.fromLiteral(formatted) };
            },
            .caller => return error.TypeError,
        }
    }

    fn buildDictFromArgs(self: *Evaluator, args: EvalCallArgs) Error!*JDict {
        const d = try self.arena.create(JDict);
        d.* = .{};
        if (args.pos.len > 1) return error.TypeError;
        if (args.pos.len == 1) {
            const first = args.pos[0];
            switch (first) {
                .dict => |src| {
                    for (src.entries.items) |e| try d.put(self.arena, e.key, e.value);
                },
                .namespace => |src| {
                    for (src.entries.items) |e| try d.put(self.arena, e.key, e.value);
                },
                .list => |src| {
                    for (src.items.items) |pair_val| {
                        const pair = try self.materializeIterable(pair_val);
                        if (pair.len != 2) return error.ValueError;
                        try d.put(self.arena, pair[0], pair[1]);
                    }
                },
                else => return error.TypeError,
            }
        }
        for (args.kw) |kv| {
            try d.putStr(self.arena, kv.name, kv.value);
        }
        return d;
    }

    // ========================================================================
    // Methods (`str`, `dict`, `list`)
    // ========================================================================

    fn invokeMethod(self: *Evaluator, receiver: Value, name: []const u8, args: EvalCallArgs) Error!Value {
        switch (receiver) {
            .string => |s| return self.invokeStrMethod(s, name, args),
            .dict => |d| return self.invokeDictMethod(d, name, args),
            .namespace => |d| return self.invokeDictMethod(d, name, args),
            .list => |l| {
                if (std.mem.eql(u8, name, "append")) {
                    if (args.pos.len != 1 or args.kw.len != 0) return error.TypeError;
                    try l.items.append(self.arena, args.pos[0]);
                    return .none;
                }
                return error.UnsupportedFeature;
            },
            else => return error.TypeError,
        }
    }

    fn invokeDictMethod(self: *Evaluator, d: *const JDict, name: []const u8, args: EvalCallArgs) Error!Value {
        if (std.mem.eql(u8, name, "get")) {
            if (args.pos.len < 1 or args.pos.len > 2) return error.TypeError;
            const default_val: Value = if (args.pos.len == 2) args.pos[1] else (args.getKw("default") orelse .none);
            return d.get(args.pos[0]) orelse default_val;
        }
        if (std.mem.eql(u8, name, "keys")) {
            const out = try self.arena.create(JList);
            out.* = .{};
            for (d.entries.items) |e| try out.items.append(self.arena, e.key);
            return .{ .list = out };
        }
        if (std.mem.eql(u8, name, "values")) {
            const out = try self.arena.create(JList);
            out.* = .{};
            for (d.entries.items) |e| try out.items.append(self.arena, e.value);
            return .{ .list = out };
        }
        if (std.mem.eql(u8, name, "items")) {
            const out = try self.arena.create(JList);
            out.* = .{};
            for (d.entries.items) |e| {
                const pair = try self.arena.create(JList);
                pair.* = .{ .is_tuple = true };
                try pair.items.append(self.arena, e.key);
                try pair.items.append(self.arena, e.value);
                try out.items.append(self.arena, .{ .list = pair });
            }
            return .{ .list = out };
        }
        return error.UnsupportedFeature;
    }

    fn invokeStrMethod(self: *Evaluator, s: JString, name: []const u8, args: EvalCallArgs) Error!Value {
        if (std.mem.eql(u8, name, "upper")) return .{ .string = try self.mapStringCase(s, .upper) };
        if (std.mem.eql(u8, name, "lower")) return .{ .string = try self.mapStringCase(s, .lower) };
        if (std.mem.eql(u8, name, "capitalize")) return .{ .string = try self.mapStringCase(s, .capitalize) };
        if (std.mem.eql(u8, name, "title")) return .{ .string = try self.mapStringTitle(s, false) };
        if (std.mem.eql(u8, name, "strip")) return .{ .string = try self.stripJString(s, args, true, true) };
        if (std.mem.eql(u8, name, "lstrip")) return .{ .string = try self.stripJString(s, args, true, false) };
        if (std.mem.eql(u8, name, "rstrip")) return .{ .string = try self.stripJString(s, args, false, true) };
        if (std.mem.eql(u8, name, "startswith")) return self.strStartsEndsWith(s, args, true);
        if (std.mem.eql(u8, name, "endswith")) return self.strStartsEndsWith(s, args, false);
        if (std.mem.eql(u8, name, "split")) return self.strSplit(s, args, false);
        if (std.mem.eql(u8, name, "rsplit")) return self.strSplit(s, args, true);
        if (std.mem.eql(u8, name, "replace")) {
            if (args.pos.len < 2 or args.pos.len > 3) return error.TypeError;
            if (args.pos[0] != .string or args.pos[1] != .string) return error.TypeError;
            const count_opt: ?i64 = if (args.pos.len == 3) (asInt(args.pos[2]) orelse return error.TypeError) else null;
            return .{ .string = try self.replaceJString(s, args.pos[0].string, args.pos[1].string, count_opt) };
        }
        if (std.mem.eql(u8, name, "format")) {
            return .{ .string = try self.braceFormat(s, args) };
        }
        if (std.mem.eql(u8, name, "indent")) {
            return .{ .string = try self.indentJString(s, args) };
        }
        return error.UnsupportedFeature;
    }

    fn strStartsEndsWith(self: *Evaluator, s: JString, args: EvalCallArgs, is_start: bool) Error!Value {
        if (args.pos.len < 1 or args.pos.len > 3) return error.TypeError;
        var target = s.bytes;
        if (args.pos.len >= 2) {
            const start_v = args.pos[1];
            const stop_v: ?Value = if (args.pos.len == 3) args.pos[2] else null;
            const sliced = try self.evalSlice(.{ .string = s }, start_v, stop_v, null);
            target = sliced.string.bytes;
        }
        switch (args.pos[0]) {
            .string => |p| {
                return .{ .bool_val = if (is_start) std.mem.startsWith(u8, target, p.bytes) else std.mem.endsWith(u8, target, p.bytes) };
            },
            .list => |l| {
                for (l.items.items) |item| {
                    if (item != .string) return error.TypeError;
                    const hit = if (is_start) std.mem.startsWith(u8, target, item.string.bytes) else std.mem.endsWith(u8, target, item.string.bytes);
                    if (hit) return .{ .bool_val = true };
                }
                return .{ .bool_val = false };
            },
            else => return error.TypeError,
        }
    }

    fn strSplit(self: *Evaluator, s: JString, args: EvalCallArgs, right: bool) Error!Value {
        const sep_val: Value = if (args.pos.len >= 1) args.pos[0] else (args.getKw("sep") orelse .none);
        const maxsplit_val: Value = if (args.pos.len >= 2) args.pos[1] else (args.getKw("maxsplit") orelse .{ .int = -1 });
        const maxsplit: i64 = asInt(maxsplit_val) orelse return error.TypeError;

        const out = try self.arena.create(JList);
        out.* = .{};

        if (sep_val == .none) {
            // Split on runs of Python Unicode whitespace.
            if (!right) {
                var pos: usize = 0;
                var splits: i64 = 0;
                while (pos < s.bytes.len) {
                    try self.step();
                    const ws = trimLeftPythonSpace(s.bytes[pos..]);
                    pos += ws;
                    if (pos >= s.bytes.len) break;
                    if (maxsplit >= 0 and splits >= maxsplit) {
                        try out.items.append(self.arena, .{ .string = try sliceJStringBytes(self.arena, s, pos, s.bytes.len) });
                        break;
                    }
                    const word_start = pos;
                    while (pos < s.bytes.len) {
                        const ch = decodeUtf8At(s.bytes, pos);
                        if (ch.len == 0 or (ch.valid and isPythonSpace(ch.cp))) break;
                        pos += ch.len;
                    }
                    try out.items.append(self.arena, .{ .string = try sliceJStringBytes(self.arena, s, word_start, pos) });
                    splits += 1;
                }
                return .{ .list = out };
            } else {
                // Collect whitespace-delimited word spans, then merge left side if maxsplit >= 0.
                const Span = struct { start: usize, end: usize };
                var spans: std.ArrayList(Span) = .empty;
                var pos: usize = 0;
                while (pos < s.bytes.len) {
                    try self.step();
                    pos += trimLeftPythonSpace(s.bytes[pos..]);
                    if (pos >= s.bytes.len) break;
                    const ws = pos;
                    while (pos < s.bytes.len) {
                        const ch = decodeUtf8At(s.bytes, pos);
                        if (ch.len == 0 or (ch.valid and isPythonSpace(ch.cp))) break;
                        pos += ch.len;
                    }
                    try spans.append(self.arena, .{ .start = ws, .end = pos });
                }
                if (spans.items.len == 0) return .{ .list = out };
                if (maxsplit < 0 or @as(usize, @intCast(maxsplit)) >= spans.items.len - 1) {
                    for (spans.items) |sp| {
                        try out.items.append(self.arena, .{ .string = try sliceJStringBytes(self.arena, s, sp.start, sp.end) });
                    }
                } else {
                    const tail_count: usize = @intCast(maxsplit);
                    const head_end_idx = spans.items.len - 1 - tail_count;
                    const head_start = spans.items[0].start;
                    const head_end = spans.items[head_end_idx].end;
                    try out.items.append(self.arena, .{ .string = try sliceJStringBytes(self.arena, s, head_start, head_end) });
                    for (spans.items[head_end_idx + 1 ..]) |sp| {
                        try out.items.append(self.arena, .{ .string = try sliceJStringBytes(self.arena, s, sp.start, sp.end) });
                    }
                }
                return .{ .list = out };
            }
        }

        if (sep_val != .string) return error.TypeError;
        const sep = sep_val.string.bytes;
        if (sep.len == 0) return error.ValueError;

        if (!right) {
            var pos: usize = 0;
            var splits: i64 = 0;
            while (maxsplit < 0 or splits < maxsplit) {
                const found = try kmpFind(self.arena, s.bytes, sep, pos, &self.steps, self.opts.limits.max_render_steps);
                const idx = found orelse break;
                try out.items.append(self.arena, .{ .string = try sliceJStringBytes(self.arena, s, pos, idx) });
                pos = idx + sep.len;
                splits += 1;
            }
            try out.items.append(self.arena, .{ .string = try sliceJStringBytes(self.arena, s, pos, s.bytes.len) });
            return .{ .list = out };
        } else {
            // Find all match positions with KMP, then take at most `maxsplit` from the right.
            var matches: std.ArrayList(usize) = .empty;
            var pos: usize = 0;
            while (pos <= s.bytes.len) {
                const found = try kmpFind(self.arena, s.bytes, sep, pos, &self.steps, self.opts.limits.max_render_steps);
                const idx = found orelse break;
                try matches.append(self.arena, idx);
                pos = idx + sep.len;
            }
            if (matches.items.len == 0 or maxsplit == 0) {
                try out.items.append(self.arena, .{ .string = s });
                return .{ .list = out };
            }
            const use_count: usize = if (maxsplit < 0)
                matches.items.len
            else
                @min(matches.items.len, @as(usize, @intCast(maxsplit)));
            const first_match = matches.items.len - use_count;
            var cur: usize = 0;
            for (matches.items[first_match..]) |m| {
                try out.items.append(self.arena, .{ .string = try sliceJStringBytes(self.arena, s, cur, m) });
                cur = m + sep.len;
            }
            try out.items.append(self.arena, .{ .string = try sliceJStringBytes(self.arena, s, cur, s.bytes.len) });
            return .{ .list = out };
        }
    }

    // ========================================================================
    // Filters (All 38 Core Filters + Aliases)
    // ========================================================================

    fn applyFilter(self: *Evaluator, val: Value, flt: FilterApply, frame: *Frame) Error!Value {
        try self.step();
        var args_storage: CallArgsStorage = .{};
        const args = try self.evalCallArgs(&args_storage, flt.args, frame);
        const name = flt.name;

        if (std.mem.eql(u8, name, "abs")) {
            return switch (val) {
                .int => |n| .{ .int = if (n == std.math.minInt(i64)) return error.ValueError else if (n < 0) -n else n },
                .float => |f| .{ .float = @abs(f) },
                .bool_val => |b| .{ .int = if (b) 1 else 0 },
                else => error.TypeError,
            };
        }
        if (std.mem.eql(u8, name, "capitalize")) {
            const s = try self.valueToJString(val);
            return .{ .string = try self.mapStringCase(s, .capitalize) };
        }
        if (std.mem.eql(u8, name, "default") or std.mem.eql(u8, name, "d")) {
            const def_val: Value = if (args.pos.len >= 1) args.pos[0] else (args.getKw("default_value") orelse .{ .string = JString.fromLiteral("") });
            const boolean_mode: bool = if (args.pos.len >= 2) args.pos[1].isTruthy() else if (args.getKw("boolean")) |b| b.isTruthy() else false;
            if (boolean_mode) {
                return if (!val.isTruthy()) def_val else val;
            }
            return if (val == .undefined_val) def_val else val;
        }
        if (std.mem.eql(u8, name, "dictsort")) {
            return self.filterDictSort(val, args);
        }
        if (std.mem.eql(u8, name, "first")) {
            if (val == .string) {
                if (val.string.bytes.len == 0) return .{ .undefined_val = "first" };
                const ch = decodeUtf8At(val.string.bytes, 0);
                return .{ .string = try sliceJStringBytes(self.arena, val.string, 0, ch.len) };
            }
            const items = try self.materializeIterable(val);
            return if (items.len > 0) items[0] else .{ .undefined_val = "first" };
        }
        if (std.mem.eql(u8, name, "last")) {
            if (val == .string) {
                if (val.string.bytes.len == 0) return .{ .undefined_val = "last" };
                var pos: usize = 0;
                var last_start: usize = 0;
                while (pos < val.string.bytes.len) {
                    last_start = pos;
                    const ch = decodeUtf8At(val.string.bytes, pos);
                    if (ch.len == 0) break;
                    pos += ch.len;
                }
                return .{ .string = try sliceJStringBytes(self.arena, val.string, last_start, val.string.bytes.len) };
            }
            const items = try self.materializeIterable(val);
            return if (items.len > 0) items[items.len - 1] else .{ .undefined_val = "last" };
        }
        if (std.mem.eql(u8, name, "float")) {
            const def_v: f64 = if (args.pos.len >= 1) (asFloat(args.pos[0]) orelse 0.0) else if (args.getKw("default")) |d| (asFloat(d) orelse 0.0) else 0.0;
            return switch (val) {
                .float => val,
                .int => |n| .{ .float = @floatFromInt(n) },
                .bool_val => |b| .{ .float = if (b) 1.0 else 0.0 },
                .string => |s| .{ .float = std.fmt.parseFloat(f64, std.mem.trim(u8, s.bytes, " \t\r\n")) catch def_v },
                else => .{ .float = def_v },
            };
        }
        if (std.mem.eql(u8, name, "int")) {
            const def_v: i64 = if (args.pos.len >= 1) (asInt(args.pos[0]) orelse 0) else if (args.getKw("default")) |d| (asInt(d) orelse 0) else 0;
            const base_i: i64 = if (args.pos.len >= 2) (asInt(args.pos[1]) orelse 10) else if (args.getKw("base")) |b| (asInt(b) orelse 10) else 10;
            const base: u8 = if (base_i >= 2 and base_i <= 36) @intCast(base_i) else 10;
            return switch (val) {
                .int => val,
                .bool_val => |b| .{ .int = if (b) 1 else 0 },
                .float => |f| .{ .int = safeFloatToI64(f) orelse def_v },
                .string => |s| blk: {
                    const trimmed = std.mem.trim(u8, s.bytes, " \t\r\n");
                    if (std.fmt.parseInt(i64, trimmed, base)) |n| {
                        break :blk .{ .int = n };
                    } else |_| {
                        if (base == 10) {
                            if (std.fmt.parseFloat(f64, trimmed)) |f| {
                                if (safeFloatToI64(f)) |iv| break :blk .{ .int = iv };
                            } else |_| {}
                        }
                        break :blk .{ .int = def_v };
                    }
                },
                else => .{ .int = def_v },
            };
        }
        if (std.mem.eql(u8, name, "format")) {
            const s = try self.valueToJString(val);
            const arg_val: Value = if (args.kw.len > 0) blk: {
                const d = try self.arena.create(JDict);
                d.* = .{};
                for (args.kw) |kv| try d.putStr(self.arena, kv.name, kv.value);
                break :blk .{ .dict = d };
            } else if (args.pos.len == 1)
                args.pos[0]
            else blk: {
                const l = try self.arena.create(JList);
                l.* = .{ .is_tuple = true };
                try l.items.appendSlice(self.arena, args.pos);
                break :blk .{ .list = l };
            };
            return self.percentFormat(s, arg_val);
        }
        if (std.mem.eql(u8, name, "fromjson")) {
            const s = try self.valueToJString(val);
            const parsed = std.json.parseFromSliceLeaky(std.json.Value, self.arena, s.bytes, .{}) catch return error.InvalidJson;
            return valueFromJsonBorrowed(self.arena, parsed, s.worstOrigin());
        }
        if (std.mem.eql(u8, name, "indent")) {
            const s = try self.valueToJString(val);
            return .{ .string = try self.indentJString(s, args) };
        }
        if (std.mem.eql(u8, name, "items")) {
            return switch (val) {
                .dict => |d| self.invokeDictMethod(d, "items", .{}),
                .namespace => |d| self.invokeDictMethod(d, "items", .{}),
                .undefined_val => blk: {
                    const out = try self.arena.create(JList);
                    out.* = .{};
                    break :blk .{ .list = out };
                },
                else => error.TypeError,
            };
        }
        if (std.mem.eql(u8, name, "join")) {
            const delim_val: Value = if (args.pos.len >= 1) args.pos[0] else (args.getKw("d") orelse .{ .string = JString.fromLiteral("") });
            const delim = try self.valueToJString(delim_val);
            const attr_opt: ?[]const u8 = if (args.pos.len >= 2 and args.pos[1] == .string) args.pos[1].string.bytes else if (args.getKw("attribute")) |a| (if (a == .string) a.string.bytes else null) else null;
            const items = try self.materializeIterable(val);
            var w = OutputWriter{ .alloc = self.arena, .max_bytes = self.opts.limits.max_string_bytes };
            for (items, 0..) |item, i| {
                try self.step();
                if (i > 0) try w.appendJString(delim);
                const elem = if (attr_opt) |a| try self.resolveDottedAttr(item, a) else item;
                try w.appendJString(try self.valueToJString(elem));
            }
            return .{ .string = try w.toJString() };
        }
        if (std.mem.eql(u8, name, "length") or std.mem.eql(u8, name, "count")) {
            const n: usize = switch (val) {
                .undefined_val => 0,
                .string => |s| countCodepoints(s.bytes),
                .list => |l| l.items.items.len,
                .dict => |d| d.entries.items.len,
                .namespace => |d| d.entries.items.len,
                .range => |r| r.length(),
                else => return error.TypeError,
            };
            return .{ .int = @intCast(n) };
        }
        if (std.mem.eql(u8, name, "list")) {
            const items = try self.materializeIterable(val);
            const out = try self.arena.create(JList);
            out.* = .{};
            try out.items.appendSlice(self.arena, items);
            return .{ .list = out };
        }
        if (std.mem.eql(u8, name, "lower")) {
            const s = try self.valueToJString(val);
            return .{ .string = try self.mapStringCase(s, .lower) };
        }
        if (std.mem.eql(u8, name, "upper")) {
            const s = try self.valueToJString(val);
            return .{ .string = try self.mapStringCase(s, .upper) };
        }
        if (std.mem.eql(u8, name, "title")) {
            const s = try self.valueToJString(val);
            return .{ .string = try self.mapStringTitle(s, true) };
        }
        if (std.mem.eql(u8, name, "trim") or std.mem.eql(u8, name, "strip")) {
            const s = try self.valueToJString(val);
            return .{ .string = try self.stripJString(s, args, true, true) };
        }
        if (std.mem.eql(u8, name, "replace")) {
            if (args.pos.len < 2) return error.TypeError;
            const s = try self.valueToJString(val);
            const old_s = try self.valueToJString(args.pos[0]);
            const new_s = try self.valueToJString(args.pos[1]);
            const count_opt: ?i64 = if (args.pos.len >= 3) (asInt(args.pos[2]) orelse return error.TypeError) else if (args.getKw("count")) |c| (if (c == .none) null else (asInt(c) orelse return error.TypeError)) else null;
            return .{ .string = try self.replaceJString(s, old_s, new_s, count_opt) };
        }
        if (std.mem.eql(u8, name, "reverse")) {
            if (val == .string) {
                return self.evalSlice(val, null, null, .{ .int = -1 });
            }
            const items = try self.materializeIterable(val);
            const out = try self.arena.create(JList);
            out.* = .{};
            try out.items.ensureTotalCapacity(self.arena, items.len);
            var i: usize = items.len;
            while (i > 0) {
                i -= 1;
                out.items.appendAssumeCapacity(items[i]);
            }
            return .{ .list = out };
        }
        if (std.mem.eql(u8, name, "safe")) {
            var s = try self.valueToJString(val);
            s.safe = true;
            return .{ .string = s };
        }
        if (std.mem.eql(u8, name, "string")) {
            return .{ .string = try self.valueToJString(val) };
        }
        if (std.mem.eql(u8, name, "tojson")) {
            return .{ .string = try self.filterToJson(val, args) };
        }
        if (std.mem.eql(u8, name, "map")) {
            return self.filterMap(val, args, flt.line, flt.col, frame);
        }
        if (std.mem.eql(u8, name, "select")) {
            return self.filterSelectReject(val, args, null, false);
        }
        if (std.mem.eql(u8, name, "reject")) {
            return self.filterSelectReject(val, args, null, true);
        }
        if (std.mem.eql(u8, name, "selectattr")) {
            if (args.pos.len < 1 or args.pos[0] != .string) return error.TypeError;
            return self.filterSelectReject(val, .{ .pos = args.pos[1..], .kw = args.kw }, args.pos[0].string.bytes, false);
        }
        if (std.mem.eql(u8, name, "rejectattr")) {
            if (args.pos.len < 1 or args.pos[0] != .string) return error.TypeError;
            return self.filterSelectReject(val, .{ .pos = args.pos[1..], .kw = args.kw }, args.pos[0].string.bytes, true);
        }
        if (std.mem.eql(u8, name, "sort")) {
            return self.filterSort(val, args);
        }
        if (std.mem.eql(u8, name, "min")) {
            return self.filterMinMax(val, args, false);
        }
        if (std.mem.eql(u8, name, "max")) {
            return self.filterMinMax(val, args, true);
        }
        if (std.mem.eql(u8, name, "sum")) {
            return self.filterSum(val, args);
        }
        if (std.mem.eql(u8, name, "truncate")) {
            return self.filterTruncate(val, args);
        }
        if (std.mem.eql(u8, name, "unique")) {
            return self.filterUnique(val, args);
        }
        if (std.mem.eql(u8, name, "wordcount")) {
            const s = try self.valueToJString(val);
            var count: i64 = 0;
            var pos: usize = 0;
            while (pos < s.bytes.len) {
                pos += trimLeftPythonSpace(s.bytes[pos..]);
                if (pos >= s.bytes.len) break;
                count += 1;
                while (pos < s.bytes.len) {
                    const ch = decodeUtf8At(s.bytes, pos);
                    if (ch.len == 0 or (ch.valid and isPythonSpace(ch.cp))) break;
                    pos += ch.len;
                }
            }
            return .{ .int = count };
        }
        if (std.mem.eql(u8, name, "attr")) {
            if (args.pos.len != 1 or args.pos[0] != .string) return error.TypeError;
            return self.getAttr(val, args.pos[0].string.bytes);
        }
        return error.UnknownFilter;
    }

    fn filterMap(self: *Evaluator, val: Value, args: EvalCallArgs, line: usize, col: usize, frame: *Frame) Error!Value {
        const items = try self.materializeIterable(val);
        const out = try self.arena.create(JList);
        out.* = .{};

        if (args.getKw("attribute")) |attr_v| {
            if (attr_v != .string) return error.TypeError;
            const def_opt = args.getKw("default");
            for (items) |item| {
                try self.step();
                var got = try self.resolveDottedAttr(item, attr_v.string.bytes);
                if (got == .undefined_val) {
                    if (def_opt) |d| got = d;
                }
                try out.items.append(self.arena, got);
            }
            return .{ .list = out };
        }

        if (args.pos.len < 1 or args.pos[0] != .string) return error.TypeError;
        const filter_name = args.pos[0].string.bytes;
        // Build AST-free filter call args by wrapping evaluated values via a temporary arena frame.
        var sub_args: std.ArrayList(CallArg) = .empty;
        const tmp_frame = try self.newFrame(frame, false);
        for (args.pos[1..], 0..) |pv, idx| {
            const k = try std.fmt.allocPrint(self.arena, "__m{d}", .{idx});
            try tmp_frame.vars.put(self.arena, k, pv);
            const e = try self.arena.create(Expr);
            e.* = .{ .line = line, .col = col, .node = .{ .ident = k } };
            try sub_args.append(self.arena, .{ .positional = e });
        }
        for (args.kw, 0..) |kv, idx| {
            const k = try std.fmt.allocPrint(self.arena, "__mk{d}", .{idx});
            try tmp_frame.vars.put(self.arena, k, kv.value);
            const e = try self.arena.create(Expr);
            e.* = .{ .line = line, .col = col, .node = .{ .ident = k } };
            try sub_args.append(self.arena, .{ .keyword = .{ .name = kv.name, .value = e } });
        }
        const sub_flt = FilterApply{ .name = filter_name, .args = sub_args.items, .line = line, .col = col };
        for (items) |item| {
            try self.step();
            try out.items.append(self.arena, try self.applyFilter(item, sub_flt, tmp_frame));
        }
        return .{ .list = out };
    }

    fn filterSelectReject(self: *Evaluator, val: Value, args: EvalCallArgs, attr_opt: ?[]const u8, reject: bool) Error!Value {
        const items = try self.materializeIterable(val);
        const out = try self.arena.create(JList);
        out.* = .{};

        const test_name_opt: ?[]const u8 = if (args.pos.len >= 1) blk: {
            if (args.pos[0] != .string) return error.TypeError;
            break :blk args.pos[0].string.bytes;
        } else null;
        const test_args = EvalCallArgs{
            .pos = if (args.pos.len >= 1) args.pos[1..] else &.{},
            .kw = args.kw,
        };

        for (items) |item| {
            try self.step();
            const target = if (attr_opt) |a| try self.resolveDottedAttr(item, a) else item;
            const passed = if (test_name_opt) |tn|
                try self.applyTest(target, tn, test_args)
            else
                target.isTruthy();
            const keep = if (reject) !passed else passed;
            if (keep) try out.items.append(self.arena, item);
        }
        return .{ .list = out };
    }

    fn filterSort(self: *Evaluator, val: Value, args: EvalCallArgs) Error!Value {
        const reverse = if (args.pos.len >= 1) args.pos[0].isTruthy() else if (args.getKw("reverse")) |v| v.isTruthy() else false;
        const case_sensitive = if (args.pos.len >= 2) args.pos[1].isTruthy() else if (args.getKw("case_sensitive")) |v| v.isTruthy() else false;
        const attr_opt: ?[]const u8 = if (args.pos.len >= 3 and args.pos[2] == .string) args.pos[2].string.bytes else if (args.getKw("attribute")) |v| (if (v == .string) v.string.bytes else null) else null;

        const items = try self.materializeIterable(val);
        const out = try self.arena.create(JList);
        out.* = .{};
        try out.items.appendSlice(self.arena, items);

        const SortCtx = struct {
            eval: *Evaluator,
            reverse: bool,
            case_sensitive: bool,
            attr_opt: ?[]const u8,
        };
        const cmpFn = struct {
            fn f(ctx: SortCtx, a: Value, b: Value) Error!bool {
                const ka = if (ctx.attr_opt) |attr| try ctx.eval.resolveDottedAttr(a, attr) else a;
                const kb = if (ctx.attr_opt) |attr| try ctx.eval.resolveDottedAttr(b, attr) else b;
                const ord = try ctx.eval.compareSortKeys(ka, kb, ctx.case_sensitive);
                return if (ctx.reverse) ord == .gt else ord == .lt;
            }
        }.f;

        try stableMergeSort(Value, SortCtx, self.arena, out.items.items, .{
            .eval = self,
            .reverse = reverse,
            .case_sensitive = case_sensitive,
            .attr_opt = attr_opt,
        }, cmpFn);
        return .{ .list = out };
    }

    fn filterDictSort(self: *Evaluator, val: Value, args: EvalCallArgs) Error!Value {
        const d = switch (val) {
            .dict => |dp| dp,
            .namespace => |dp| dp,
            else => return error.TypeError,
        };
        const case_sensitive = if (args.pos.len >= 1) args.pos[0].isTruthy() else if (args.getKw("case_sensitive")) |v| v.isTruthy() else false;
        const by_val: Value = if (args.pos.len >= 2) args.pos[1] else (args.getKw("by") orelse Value{ .string = JString.fromLiteral("key") });
        const by_value = by_val == .string and std.mem.eql(u8, by_val.string.bytes, "value");
        const reverse = if (args.pos.len >= 3) args.pos[2].isTruthy() else if (args.getKw("reverse")) |v| v.isTruthy() else false;

        const copied = try self.arena.dupe(DictEntry, d.entries.items);
        const Ctx = struct {
            eval: *Evaluator,
            case_sensitive: bool,
            by_value: bool,
            reverse: bool,
        };
        const cmpFn = struct {
            fn f(ctx: Ctx, a: DictEntry, b: DictEntry) Error!bool {
                const ka = if (ctx.by_value) a.value else a.key;
                const kb = if (ctx.by_value) b.value else b.key;
                const ord = try ctx.eval.compareSortKeys(ka, kb, ctx.case_sensitive);
                return if (ctx.reverse) ord == .gt else ord == .lt;
            }
        }.f;
        try stableMergeSort(DictEntry, Ctx, self.arena, copied, .{
            .eval = self,
            .case_sensitive = case_sensitive,
            .by_value = by_value,
            .reverse = reverse,
        }, cmpFn);

        const out = try self.arena.create(JList);
        out.* = .{};
        for (copied) |e| {
            const pair = try self.arena.create(JList);
            pair.* = .{ .is_tuple = true };
            try pair.items.append(self.arena, e.key);
            try pair.items.append(self.arena, e.value);
            try out.items.append(self.arena, .{ .list = pair });
        }
        return .{ .list = out };
    }

    fn compareSortKeys(self: *Evaluator, a: Value, b: Value, case_sensitive: bool) Error!std.math.Order {
        try self.step();
        if (a == .string and b == .string and !case_sensitive) {
            const n = @min(a.string.bytes.len, b.string.bytes.len);
            for (0..n) |i| {
                const ca = std.ascii.toLower(a.string.bytes[i]);
                const cb = std.ascii.toLower(b.string.bytes[i]);
                if (ca != cb) return std.math.order(ca, cb);
            }
            return std.math.order(a.string.bytes.len, b.string.bytes.len);
        }
        return self.compareOrder(a, b);
    }

    fn filterMinMax(self: *Evaluator, val: Value, args: EvalCallArgs, is_max: bool) Error!Value {
        const case_sensitive = if (args.pos.len >= 1) args.pos[0].isTruthy() else if (args.getKw("case_sensitive")) |v| v.isTruthy() else false;
        const attr_opt: ?[]const u8 = if (args.pos.len >= 2 and args.pos[1] == .string) args.pos[1].string.bytes else if (args.getKw("attribute")) |v| (if (v == .string) v.string.bytes else null) else null;
        const items = try self.materializeIterable(val);
        if (items.len == 0) return .{ .undefined_val = if (is_max) "max" else "min" };
        var best = items[0];
        var best_key = if (attr_opt) |a| try self.resolveDottedAttr(best, a) else best;
        for (items[1..]) |item| {
            const k = if (attr_opt) |a| try self.resolveDottedAttr(item, a) else item;
            const ord = try self.compareSortKeys(k, best_key, case_sensitive);
            if ((is_max and ord == .gt) or (!is_max and ord == .lt)) {
                best = item;
                best_key = k;
            }
        }
        return best;
    }

    fn filterSum(self: *Evaluator, val: Value, args: EvalCallArgs) Error!Value {
        const attr_opt: ?[]const u8 = if (args.pos.len >= 1 and args.pos[0] == .string) args.pos[0].string.bytes else if (args.getKw("attribute")) |v| (if (v == .string) v.string.bytes else null) else null;
        var acc: Value = if (args.pos.len >= 2) args.pos[1] else (args.getKw("start") orelse .{ .int = 0 });
        const items = try self.materializeIterable(val);
        for (items) |item| {
            try self.step();
            const elem = if (attr_opt) |a| try self.resolveDottedAttr(item, a) else item;
            if (asInt(acc)) |ai| if (asInt(elem)) |bi| {
                acc = .{ .int = std.math.add(i64, ai, bi) catch return error.ValueError };
                continue;
            };
            if (asFloat(acc)) |af| if (asFloat(elem)) |bf| {
                acc = .{ .float = af + bf };
                continue;
            };
            return error.TypeError;
        }
        return acc;
    }

    fn filterTruncate(self: *Evaluator, val: Value, args: EvalCallArgs) Error!Value {
        const s = try self.valueToJString(val);
        const max_len_i: i64 = if (args.pos.len >= 1) (asInt(args.pos[0]) orelse 255) else if (args.getKw("length")) |v| (asInt(v) orelse 255) else 255;
        const killwords = if (args.pos.len >= 2) args.pos[1].isTruthy() else if (args.getKw("killwords")) |v| v.isTruthy() else false;
        const end_s = if (args.pos.len >= 3) try self.valueToJString(args.pos[2]) else if (args.getKw("end")) |v| try self.valueToJString(v) else JString.fromLiteral("...");
        const leeway_i: i64 = if (args.pos.len >= 4) (asInt(args.pos[3]) orelse 5) else if (args.getKw("leeway")) |v| (asInt(v) orelse 5) else 5;

        const max_len: usize = if (max_len_i < 0) 0 else @intCast(max_len_i);
        const leeway: usize = if (leeway_i < 0) 0 else @intCast(leeway_i);
        const cp_len = countCodepoints(s.bytes);
        if (cp_len <= max_len + leeway) return .{ .string = s };

        const end_cp_len = countCodepoints(end_s.bytes);
        const keep_cp = max_len -| end_cp_len;
        // Find byte offset of `keep_cp` codepoints.
        var pos: usize = 0;
        var seen: usize = 0;
        while (pos < s.bytes.len and seen < keep_cp) {
            const ch = decodeUtf8At(s.bytes, pos);
            if (ch.len == 0) break;
            pos += ch.len;
            seen += 1;
        }
        if (!killwords) {
            if (std.mem.lastIndexOfScalar(u8, s.bytes[0..pos], ' ')) |sp| {
                pos = sp;
            }
        }
        const prefix = try sliceJStringBytes(self.arena, s, 0, pos);
        return .{ .string = try concatJStrings(self.arena, prefix, end_s, self.opts.limits.max_string_bytes) };
    }

    fn filterUnique(self: *Evaluator, val: Value, args: EvalCallArgs) Error!Value {
        const case_sensitive = if (args.pos.len >= 1) args.pos[0].isTruthy() else if (args.getKw("case_sensitive")) |v| v.isTruthy() else false;
        const attr_opt: ?[]const u8 = if (args.pos.len >= 2 and args.pos[1] == .string) args.pos[1].string.bytes else if (args.getKw("attribute")) |v| (if (v == .string) v.string.bytes else null) else null;
        const items = try self.materializeIterable(val);
        const out = try self.arena.create(JList);
        out.* = .{};
        var seen_keys: std.ArrayList(Value) = .empty;
        for (items) |item| {
            try self.step();
            const key = if (attr_opt) |a| try self.resolveDottedAttr(item, a) else item;
            var dup = false;
            for (seen_keys.items) |sk| {
                if (key == .string and sk == .string and !case_sensitive) {
                    if (std.ascii.eqlIgnoreCase(key.string.bytes, sk.string.bytes)) {
                        dup = true;
                        break;
                    }
                } else if (try self.valuesEqual(key, sk)) {
                    dup = true;
                    break;
                }
            }
            if (!dup) {
                try seen_keys.append(self.arena, key);
                try out.items.append(self.arena, item);
            }
        }
        return .{ .list = out };
    }

    fn resolveDottedAttr(self: *Evaluator, val: Value, dotted: []const u8) Error!Value {
        var cur = val;
        var it = std.mem.splitScalar(u8, dotted, '.');
        while (it.next()) |part| {
            if (part.len == 0) continue;
            if (std.fmt.parseInt(i64, part, 10)) |idx| {
                cur = try self.getItem(cur, .{ .int = idx });
            } else |_| {
                cur = try self.getAttr(cur, part);
            }
        }
        return cur;
    }

    // ========================================================================
    // `tojson` (Python `json.dumps` Parity)
    // ========================================================================

    fn filterToJson(self: *Evaluator, val: Value, args: EvalCallArgs) Error!JString {
        const indent_val: Value = if (args.pos.len >= 1) args.pos[0] else (args.getKw("indent") orelse .none);
        const ensure_ascii: bool = if (args.getKw("ensure_ascii")) |v| v.isTruthy() else false;
        const sort_keys: bool = if (args.getKw("sort_keys")) |v| v.isTruthy() else false;

        var indent_str: ?JString = null;
        if (indent_val != .none) {
            switch (indent_val) {
                .int => |n| {
                    const count: usize = if (n <= 0) 0 else @intCast(n);
                    if (count > self.opts.limits.max_string_bytes) return error.OutputLimitExceeded;
                    const buf = try self.arena.alloc(u8, count);
                    @memset(buf, ' ');
                    indent_str = JString.fromLiteral(buf);
                },
                .string => |s| {
                    if (s.bytes.len > self.opts.limits.max_string_bytes) return error.OutputLimitExceeded;
                    indent_str = s;
                },
                else => return error.TypeError,
            }
        }

        // Python `json.dumps` separator defaults: `(",", ": ")` if indented else `(", ", ": ")`.
        var item_sep: JString = JString.fromLiteral(if (indent_str != null) "," else ", ");
        var key_sep: JString = JString.fromLiteral(": ");
        if (args.getKw("separators")) |sv| {
            const pair = try self.materializeIterable(sv);
            if (pair.len != 2 or pair[0] != .string or pair[1] != .string) return error.TypeError;
            item_sep = pair[0].string;
            key_sep = pair[1].string;
        }

        var w = OutputWriter{ .alloc = self.arena, .max_bytes = self.opts.limits.max_string_bytes };
        try self.writeJsonValue(&w, val, .{
            .indent = indent_str,
            .ensure_ascii = ensure_ascii,
            .sort_keys = sort_keys,
            .item_sep = item_sep,
            .key_sep = key_sep,
        }, 0);
        return w.toJString();
    }

    const JsonOpts = struct {
        indent: ?JString,
        ensure_ascii: bool,
        sort_keys: bool,
        item_sep: JString,
        key_sep: JString,
    };

    fn writeJsonValue(self: *Evaluator, w: *OutputWriter, val: Value, opts: JsonOpts, depth: usize) Error!void {
        try self.step();
        if (depth > self.opts.limits.max_call_depth) return error.RecursionLimitExceeded;

        switch (val) {
            .none, .undefined_val => try w.appendSlice("null", .template),
            .bool_val => |b| try w.appendSlice(if (b) "true" else "false", .template),
            .int => |n| {
                var buf: [32]u8 = undefined;
                const s = std.fmt.bufPrint(&buf, "{d}", .{n}) catch unreachable;
                try w.appendSlice(s, .template);
            },
            .bigint => |s| try w.appendSlice(s, .template),
            .float => |f| {
                var buf: [64]u8 = undefined;
                const s = formatPythonFloat(f, &buf);
                try w.appendSlice(s, .template);
            },
            .string => |s| try self.writeJsonString(w, s, opts.ensure_ascii),
            .list => |l| {
                if (l.items.items.len == 0) {
                    try w.appendSlice("[]", .template);
                    return;
                }
                try w.appendSlice("[", .template);
                for (l.items.items, 0..) |elem, i| {
                    if (i > 0) try w.appendJString(opts.item_sep);
                    if (opts.indent) |ind| {
                        try w.appendSlice("\n", .template);
                        try appendRepeatedIndent(w, ind, depth + 1, self.opts.limits.max_string_bytes);
                    }
                    try self.writeJsonValue(w, elem, opts, depth + 1);
                }
                if (opts.indent) |ind| {
                    try w.appendSlice("\n", .template);
                    try appendRepeatedIndent(w, ind, depth, self.opts.limits.max_string_bytes);
                }
                try w.appendSlice("]", .template);
            },
            .dict, .namespace => |d| {
                if (d.entries.items.len == 0) {
                    try w.appendSlice("{}", .template);
                    return;
                }
                var entries = d.entries.items;
                if (opts.sort_keys) {
                    const copied = try self.arena.dupe(DictEntry, d.entries.items);
                    const Ctx = struct { eval: *Evaluator };
                    const cmp = struct {
                        fn f(ctx: Ctx, a: DictEntry, b: DictEntry) Error!bool {
                            const ka = try ctx.eval.valueToJString(a.key);
                            const kb = try ctx.eval.valueToJString(b.key);
                            return std.mem.order(u8, ka.bytes, kb.bytes) == .lt;
                        }
                    }.f;
                    try stableMergeSort(DictEntry, Ctx, self.arena, copied, .{ .eval = self }, cmp);
                    entries = copied;
                }
                try w.appendSlice("{", .template);
                for (entries, 0..) |e, i| {
                    if (i > 0) try w.appendJString(opts.item_sep);
                    if (opts.indent) |ind| {
                        try w.appendSlice("\n", .template);
                        try appendRepeatedIndent(w, ind, depth + 1, self.opts.limits.max_string_bytes);
                    }
                    const ks = try self.valueToJString(e.key);
                    try self.writeJsonString(w, ks, opts.ensure_ascii);
                    try w.appendJString(opts.key_sep);
                    try self.writeJsonValue(w, e.value, opts, depth + 1);
                }
                if (opts.indent) |ind| {
                    try w.appendSlice("\n", .template);
                    try appendRepeatedIndent(w, ind, depth, self.opts.limits.max_string_bytes);
                }
                try w.appendSlice("}", .template);
            },
            .range => |r| {
                const items = try self.materializeIterable(.{ .range = r });
                const list = try self.arena.create(JList);
                list.* = .{};
                try list.items.appendSlice(self.arena, items);
                try self.writeJsonValue(w, .{ .list = list }, opts, depth);
            },
            else => return error.TypeError,
        }
    }

    fn writeJsonString(self: *Evaluator, w: *OutputWriter, s: JString, ensure_ascii: bool) Error!void {
        const hex = "0123456789abcdef";
        try w.appendSlice("\"", .template);

        // Fast SIMD bulk-copy path for uniform-origin strings (99.9% of tool schemas & JSON strings).
        if (s.runs.len == 0) {
            const orig = s.uniform_origin;
            const V16 = @Vector(16, u8);
            const v_space: V16 = @splat(0x20);
            const v_del: V16 = @splat(0x7F);
            const v_quote: V16 = @splat('"');
            const v_bslash: V16 = @splat('\\');

            var pos: usize = 0;
            var run_start: usize = 0;
            var step_acc: usize = 0;
            while (pos < s.bytes.len) {
                while (pos + 16 <= s.bytes.len) {
                    const chunk: V16 = s.bytes[pos..][0..16].*;
                    const slow = (chunk < v_space) | (chunk >= v_del) | (chunk == v_quote) | (chunk == v_bslash);
                    const mask: u16 = @bitCast(slow);
                    if (mask == 0) {
                        pos += 16;
                        step_acc += 16;
                        if (step_acc >= 64) {
                            step_acc = 0;
                            try self.step();
                        }
                        continue;
                    }
                    pos += @ctz(mask);
                    break;
                }
                if (pos >= s.bytes.len) break;
                const b0 = s.bytes[pos];
                if (b0 >= 0x20 and b0 < 0x7F and b0 != '"' and b0 != '\\') {
                    pos += 1;
                    step_acc += 1;
                    if (step_acc >= 64) {
                        step_acc = 0;
                        try self.step();
                    }
                    continue;
                }
                if (pos > run_start) {
                    try w.appendSlice(s.bytes[run_start..pos], orig);
                }
                const ch = decodeUtf8At(s.bytes, pos);
                if (ch.len == 0) {
                    run_start = pos;
                    break;
                }
                if (!ch.valid) {
                    var esc = [6]u8{ '\\', 'u', '0', '0', hex[(b0 >> 4) & 0xF], hex[b0 & 0xF] };
                    try w.appendSlice(&esc, orig);
                    pos += 1;
                    run_start = pos;
                    continue;
                }
                const cp = ch.cp;
                switch (cp) {
                    '"' => try w.appendSlice("\\\"", orig),
                    '\\' => try w.appendSlice("\\\\", orig),
                    0x08 => try w.appendSlice("\\b", orig),
                    0x0C => try w.appendSlice("\\f", orig),
                    '\n' => try w.appendSlice("\\n", orig),
                    '\r' => try w.appendSlice("\\r", orig),
                    '\t' => try w.appendSlice("\\t", orig),
                    0x00...0x07, 0x0B, 0x0E...0x1F => {
                        const b: u8 = @intCast(cp);
                        var esc = [6]u8{ '\\', 'u', '0', '0', hex[(b >> 4) & 0xF], hex[b & 0xF] };
                        try w.appendSlice(&esc, orig);
                    },
                    else => {
                        if (ensure_ascii and cp >= 0x7F) {
                            if (cp <= 0xFFFF) {
                                var esc = [6]u8{
                                    '\\',
                                    'u',
                                    hex[(cp >> 12) & 0xF],
                                    hex[(cp >> 8) & 0xF],
                                    hex[(cp >> 4) & 0xF],
                                    hex[cp & 0xF],
                                };
                                try w.appendSlice(&esc, orig);
                            } else {
                                const u = cp - 0x10000;
                                const hi: u16 = @intCast(0xD800 + (u >> 10));
                                const lo: u16 = @intCast(0xDC00 + (u & 0x3FF));
                                var esc = [12]u8{
                                    '\\',
                                    'u',
                                    hex[(hi >> 12) & 0xF],
                                    hex[(hi >> 8) & 0xF],
                                    hex[(hi >> 4) & 0xF],
                                    hex[hi & 0xF],
                                    '\\',
                                    'u',
                                    hex[(lo >> 12) & 0xF],
                                    hex[(lo >> 8) & 0xF],
                                    hex[(lo >> 4) & 0xF],
                                    hex[lo & 0xF],
                                };
                                try w.appendSlice(&esc, orig);
                            }
                        } else {
                            try w.appendSlice(s.bytes[pos .. pos + ch.len], orig);
                        }
                    },
                }
                pos += ch.len;
                run_start = pos;
            }
            if (s.bytes.len > run_start) {
                try w.appendSlice(s.bytes[run_start..s.bytes.len], orig);
            }
            try w.appendSlice("\"", .template);
            return;
        }

        var cursor = OriginCursor.init(s);
        var pos: usize = 0;
        while (pos < s.bytes.len) {
            if (pos % 64 == 0) try self.step();
            const orig = cursor.at(pos);
            const ch = decodeUtf8At(s.bytes, pos);
            if (ch.len == 0) break;
            if (!ch.valid) {
                const b = s.bytes[pos];
                var esc = [6]u8{ '\\', 'u', '0', '0', hex[(b >> 4) & 0xF], hex[b & 0xF] };
                try w.appendSlice(&esc, orig);
                pos += 1;
                continue;
            }
            const cp = ch.cp;
            switch (cp) {
                '"' => try w.appendSlice("\\\"", orig),
                '\\' => try w.appendSlice("\\\\", orig),
                0x08 => try w.appendSlice("\\b", orig),
                0x0C => try w.appendSlice("\\f", orig),
                '\n' => try w.appendSlice("\\n", orig),
                '\r' => try w.appendSlice("\\r", orig),
                '\t' => try w.appendSlice("\\t", orig),
                0x00...0x07, 0x0B, 0x0E...0x1F => {
                    const b: u8 = @intCast(cp);
                    var esc = [6]u8{ '\\', 'u', '0', '0', hex[(b >> 4) & 0xF], hex[b & 0xF] };
                    try w.appendSlice(&esc, orig);
                },
                else => {
                    if (ensure_ascii and cp >= 0x7F) {
                        if (cp <= 0xFFFF) {
                            var esc = [6]u8{
                                '\\',
                                'u',
                                hex[(cp >> 12) & 0xF],
                                hex[(cp >> 8) & 0xF],
                                hex[(cp >> 4) & 0xF],
                                hex[cp & 0xF],
                            };
                            try w.appendSlice(&esc, orig);
                        } else {
                            // UTF-16 surrogate pair for codepoints >= U+10000.
                            const u = cp - 0x10000;
                            const hi: u16 = @intCast(0xD800 + (u >> 10));
                            const lo: u16 = @intCast(0xDC00 + (u & 0x3FF));
                            var esc = [12]u8{
                                '\\',
                                'u',
                                hex[(hi >> 12) & 0xF],
                                hex[(hi >> 8) & 0xF],
                                hex[(hi >> 4) & 0xF],
                                hex[hi & 0xF],
                                '\\',
                                'u',
                                hex[(lo >> 12) & 0xF],
                                hex[(lo >> 8) & 0xF],
                                hex[(lo >> 4) & 0xF],
                                hex[lo & 0xF],
                            };
                            try w.appendSlice(&esc, orig);
                        }
                    } else {
                        try w.appendSlice(s.bytes[pos .. pos + ch.len], orig);
                    }
                },
            }
            pos += ch.len;
        }
        try w.appendSlice("\"", .template);
    }

    // ========================================================================
    // Tests (All 33+ Core Tests + Operator Spellings)
    // ========================================================================

    fn applyTest(self: *Evaluator, val: Value, name: []const u8, args: EvalCallArgs) Error!bool {
        try self.step();
        if (std.mem.eql(u8, name, "boolean")) return val == .bool_val;
        if (std.mem.eql(u8, name, "callable")) return val == .macro or val == .caller or val == .builtin_fn or val == .bound_method;
        if (std.mem.eql(u8, name, "defined")) return val != .undefined_val;
        if (std.mem.eql(u8, name, "undefined")) return val == .undefined_val;
        if (std.mem.eql(u8, name, "none")) return val == .none;
        if (std.mem.eql(u8, name, "true")) return val == .bool_val and val.bool_val;
        if (std.mem.eql(u8, name, "false")) return val == .bool_val and !val.bool_val;
        if (std.mem.eql(u8, name, "string")) return val == .string;
        if (std.mem.eql(u8, name, "integer")) return val == .int or val == .bigint;
        if (std.mem.eql(u8, name, "float")) return val == .float;
        if (std.mem.eql(u8, name, "number")) return val == .int or val == .bigint or val == .float;
        if (std.mem.eql(u8, name, "mapping")) return val == .dict or val == .namespace;
        if (std.mem.eql(u8, name, "sequence")) return val == .string or val == .list or val == .range;
        if (std.mem.eql(u8, name, "iterable")) return val == .string or val == .list or val == .dict or val == .namespace or val == .range or val == .undefined_val;
        if (std.mem.eql(u8, name, "escaped")) return val == .string and val.string.safe;
        if (std.mem.eql(u8, name, "even")) {
            const n = asInt(val) orelse return false;
            return @mod(n, 2) == 0;
        }
        if (std.mem.eql(u8, name, "odd")) {
            const n = asInt(val) orelse return false;
            return @mod(n, 2) != 0;
        }
        if (std.mem.eql(u8, name, "divisibleby")) {
            if (args.pos.len != 1) return error.TypeError;
            const n: i128 = asInt(val) orelse return error.TypeError;
            const d: i128 = asInt(args.pos[0]) orelse return error.TypeError;
            if (d == 0) return error.DivisionByZero;
            return @rem(n, d) == 0;
        }
        if (std.mem.eql(u8, name, "eq") or std.mem.eql(u8, name, "equalto") or std.mem.eql(u8, name, "==")) {
            if (args.pos.len != 1) return error.TypeError;
            return self.valuesEqual(val, args.pos[0]);
        }
        if (std.mem.eql(u8, name, "ne") or std.mem.eql(u8, name, "!=")) {
            if (args.pos.len != 1) return error.TypeError;
            return !(try self.valuesEqual(val, args.pos[0]));
        }
        if (std.mem.eql(u8, name, "lt") or std.mem.eql(u8, name, "lessthan") or std.mem.eql(u8, name, "<")) {
            if (args.pos.len != 1) return error.TypeError;
            return (try self.compareOrder(val, args.pos[0])) == .lt;
        }
        if (std.mem.eql(u8, name, "le") or std.mem.eql(u8, name, "<=")) {
            if (args.pos.len != 1) return error.TypeError;
            return (try self.compareOrder(val, args.pos[0])) != .gt;
        }
        if (std.mem.eql(u8, name, "gt") or std.mem.eql(u8, name, "greaterthan") or std.mem.eql(u8, name, ">")) {
            if (args.pos.len != 1) return error.TypeError;
            return (try self.compareOrder(val, args.pos[0])) == .gt;
        }
        if (std.mem.eql(u8, name, "ge") or std.mem.eql(u8, name, ">=")) {
            if (args.pos.len != 1) return error.TypeError;
            return (try self.compareOrder(val, args.pos[0])) != .lt;
        }
        if (std.mem.eql(u8, name, "in")) {
            if (args.pos.len != 1) return error.TypeError;
            return self.evalIn(val, args.pos[0]);
        }
        if (std.mem.eql(u8, name, "lower")) {
            if (val != .string) return false;
            var has_cased = false;
            for (val.string.bytes) |b| {
                if (b >= 'A' and b <= 'Z') return false;
                if (b >= 'a' and b <= 'z') has_cased = true;
            }
            return has_cased;
        }
        if (std.mem.eql(u8, name, "upper")) {
            if (val != .string) return false;
            var has_cased = false;
            for (val.string.bytes) |b| {
                if (b >= 'a' and b <= 'z') return false;
                if (b >= 'A' and b <= 'Z') has_cased = true;
            }
            return has_cased;
        }
        if (std.mem.eql(u8, name, "sameas")) {
            if (args.pos.len != 1) return error.TypeError;
            return valuesSameAs(val, args.pos[0]);
        }
        if (std.mem.eql(u8, name, "filter")) {
            return val == .string and isKnownFilter(val.string.bytes);
        }
        if (std.mem.eql(u8, name, "test")) {
            return val == .string and isKnownTest(val.string.bytes);
        }
        return error.UnknownTest;
    }

    // ========================================================================
    // String Transform Helpers (Preserving Byte-Origin Provenance)
    // ========================================================================

    const CaseMode = enum { upper, lower, capitalize };

    fn mapStringCase(self: *Evaluator, s: JString, mode: CaseMode) Error!JString {
        if (s.bytes.len == 0) return s;
        const buf = try self.arena.alloc(u8, s.bytes.len);
        for (s.bytes, 0..) |b, i| {
            buf[i] = switch (mode) {
                .upper => std.ascii.toUpper(b),
                .lower => std.ascii.toLower(b),
                .capitalize => if (i == 0) std.ascii.toUpper(b) else std.ascii.toLower(b),
            };
        }
        return .{
            .bytes = buf,
            .uniform_origin = s.uniform_origin,
            .runs = s.runs,
            .safe = s.safe,
        };
    }

    fn mapStringTitle(self: *Evaluator, s: JString, jinja_separators: bool) Error!JString {
        if (s.bytes.len == 0) return s;
        const buf = try self.arena.alloc(u8, s.bytes.len);
        var cap_next = true;
        for (s.bytes, 0..) |b, i| {
            const is_sep = if (jinja_separators)
                (b == ' ' or b == '\t' or b == '\n' or b == '\r' or b == '-' or b == '/' or b == '_' or b == ':' or b == '.' or b == ',' or b == ';')
            else
                !std.ascii.isAlphanumeric(b);
            if (is_sep) {
                buf[i] = b;
                cap_next = true;
            } else if (std.ascii.isAlphabetic(b)) {
                buf[i] = if (cap_next) std.ascii.toUpper(b) else std.ascii.toLower(b);
                cap_next = false;
            } else {
                buf[i] = b;
                if (!jinja_separators) cap_next = false;
            }
        }
        return .{
            .bytes = buf,
            .uniform_origin = s.uniform_origin,
            .runs = s.runs,
            .safe = s.safe,
        };
    }

    fn stripJString(self: *Evaluator, s: JString, args: EvalCallArgs, left: bool, right: bool) Error!JString {
        const chars_opt: ?[]const u8 = if (args.pos.len >= 1) blk: {
            if (args.pos[0] == .none) break :blk null;
            if (args.pos[0] != .string) return error.TypeError;
            break :blk args.pos[0].string.bytes;
        } else if (args.getKw("chars")) |c| blk: {
            if (c == .none) break :blk null;
            if (c != .string) return error.TypeError;
            break :blk c.string.bytes;
        } else null;

        var start: usize = 0;
        var end: usize = s.bytes.len;
        if (chars_opt) |chars| {
            if (left) {
                while (start < end) {
                    const ch = decodeUtf8At(s.bytes, start);
                    if (ch.len == 0 or !containsCodepoint(chars, ch.cp)) break;
                    start += ch.len;
                }
            }
            if (right) {
                while (end > start) {
                    const last = s.bytes[end - 1];
                    if (last < 0x80) {
                        if (!containsCodepoint(chars, last)) break;
                        end -= 1;
                        continue;
                    }
                    var cs = end - 1;
                    var cont: usize = 0;
                    while (cs > start and (s.bytes[cs] & 0xC0) == 0x80 and cont < 3) : (cont += 1) {
                        cs -= 1;
                    }
                    const ch = decodeUtf8At(s.bytes, cs);
                    if (ch.valid and cs + ch.len == end and containsCodepoint(chars, ch.cp)) {
                        end = cs;
                        continue;
                    }
                    if (!containsCodepoint(chars, last)) break;
                    end -= 1;
                }
            }
        } else {
            if (left) start = trimLeftPythonSpace(s.bytes);
            if (right) end = start + trimRightPythonSpace(s.bytes[start..end]);
        }
        return sliceJStringBytes(self.arena, s, start, end);
    }

    fn replaceJString(self: *Evaluator, s: JString, old_s: JString, new_s: JString, count_opt: ?i64) Error!JString {
        const max_repl: ?usize = if (count_opt) |c| (if (c < 0) null else @as(usize, @intCast(c))) else null;
        if (max_repl != null and max_repl.? == 0) return s;

        if (old_s.bytes.len == 0) {
            var w = OutputWriter{ .alloc = self.arena, .max_bytes = self.opts.limits.max_string_bytes };
            // Python `"".replace("", new)` inserts `new` between every codepoint.
            var pos: usize = 0;
            var repls: usize = 0;
            while (true) {
                if (max_repl == null or repls < max_repl.?) {
                    try w.appendJString(new_s);
                    repls += 1;
                }
                if (pos >= s.bytes.len) break;
                const ch = decodeUtf8At(s.bytes, pos);
                if (ch.len == 0) break;
                try w.appendJString(try sliceJStringBytes(self.arena, s, pos, pos + ch.len));
                pos += ch.len;
            }
            return w.toJString();
        }

        // Fast zero-copy path: if `old_s` does not occur at all (the 99.9% case for
        // chat-template escaping filters on 10K-16K prompts), return `s` directly!
        const first_hit = try kmpFind(self.arena, s.bytes, old_s.bytes, 0, &self.steps, self.opts.limits.max_render_steps);
        const first_idx = first_hit orelse return s;

        var w = OutputWriter{ .alloc = self.arena, .max_bytes = self.opts.limits.max_string_bytes };
        try w.bytes.ensureTotalCapacity(self.arena, @min(s.bytes.len, self.opts.limits.max_string_bytes));
        var pos: usize = 0;
        var repls: usize = 0;
        var next_idx: ?usize = first_idx;
        while (next_idx) |idx| {
            if (idx > pos) {
                try w.appendJString(try sliceJStringBytes(self.arena, s, pos, idx));
            }
            try w.appendJString(new_s);
            pos = idx + old_s.bytes.len;
            repls += 1;
            if (max_repl != null and repls >= max_repl.?) break;
            if (pos > s.bytes.len) break;
            next_idx = try kmpFind(self.arena, s.bytes, old_s.bytes, pos, &self.steps, self.opts.limits.max_render_steps);
        }
        if (pos < s.bytes.len) {
            try w.appendJString(try sliceJStringBytes(self.arena, s, pos, s.bytes.len));
        }
        return w.toJString();
    }

    fn indentJString(self: *Evaluator, s: JString, args: EvalCallArgs) Error!JString {
        const width_val: Value = if (args.pos.len >= 1) args.pos[0] else (args.getKw("width") orelse .{ .int = 4 });
        const first: bool = if (args.pos.len >= 2) args.pos[1].isTruthy() else if (args.getKw("first")) |v| v.isTruthy() else false;
        const blank: bool = if (args.pos.len >= 3) args.pos[2].isTruthy() else if (args.getKw("blank")) |v| v.isTruthy() else false;

        var prefix: JString = undefined;
        switch (width_val) {
            .int => |n| {
                const count: usize = if (n <= 0) 0 else @intCast(n);
                if (count > self.opts.limits.max_string_bytes) return error.OutputLimitExceeded;
                const spaces = try self.arena.alloc(u8, count);
                @memset(spaces, ' ');
                prefix = JString.fromLiteral(spaces);
            },
            .string => |ps| prefix = ps,
            else => return error.TypeError,
        }

        var w = OutputWriter{ .alloc = self.arena, .max_bytes = self.opts.limits.max_string_bytes };
        var pos: usize = 0;
        var line_idx: usize = 0;
        while (pos < s.bytes.len) : (line_idx += 1) {
            try self.step();
            const nl = std.mem.indexOfScalarPos(u8, s.bytes, pos, '\n');
            const line_end = if (nl) |i| i + 1 else s.bytes.len;
            const content_end = if (nl) |i| i else s.bytes.len;
            const is_blank_line = (content_end == pos);
            const should_indent = (line_idx > 0 or first) and (blank or !is_blank_line);
            if (should_indent) {
                try w.appendJString(prefix);
            }
            try w.appendJString(try sliceJStringBytes(self.arena, s, pos, line_end));
            pos = line_end;
        }
        return w.toJString();
    }

    fn percentFormat(self: *Evaluator, fmt: JString, arg: Value) Error!Value {
        var w = OutputWriter{ .alloc = self.arena, .max_bytes = self.opts.limits.max_string_bytes };
        const pos_args: []const Value = if (arg == .list and arg.list.is_tuple) arg.list.items.items else &.{arg};
        const map_arg: ?*const JDict = if (arg == .dict) arg.dict else if (arg == .namespace) arg.namespace else null;

        var cursor = OriginCursor.init(fmt);
        var arg_idx: usize = 0;
        var i: usize = 0;
        while (i < fmt.bytes.len) {
            if (fmt.bytes[i] != '%') {
                const start = i;
                while (i < fmt.bytes.len and fmt.bytes[i] != '%') : (i += 1) {}
                try w.appendJString(try sliceJStringBytes(self.arena, fmt, start, i));
                continue;
            }
            if (i + 1 >= fmt.bytes.len) return error.ValueError;
            if (fmt.bytes[i + 1] == '%') {
                try w.appendSlice("%", cursor.at(i));
                i += 2;
                continue;
            }
            i += 1;
            var key_name: ?[]const u8 = null;
            if (i < fmt.bytes.len and fmt.bytes[i] == '(') {
                const close = std.mem.indexOfScalarPos(u8, fmt.bytes, i + 1, ')') orelse return error.ValueError;
                key_name = fmt.bytes[i + 1 .. close];
                i = close + 1;
            }
            // Optional flags/width/precision.
            var precision: ?usize = null;
            while (i < fmt.bytes.len and (fmt.bytes[i] == '-' or fmt.bytes[i] == '+' or fmt.bytes[i] == ' ' or fmt.bytes[i] == '0' or (fmt.bytes[i] >= '0' and fmt.bytes[i] <= '9'))) : (i += 1) {}
            if (i < fmt.bytes.len and fmt.bytes[i] == '.') {
                i += 1;
                var p: usize = 0;
                while (i < fmt.bytes.len and fmt.bytes[i] >= '0' and fmt.bytes[i] <= '9') : (i += 1) {
                    if (p < 100) p = p * 10 + (fmt.bytes[i] - '0');
                }
                precision = p;
            }
            if (i >= fmt.bytes.len) return error.ValueError;
            const spec = fmt.bytes[i];
            i += 1;

            const val: Value = if (key_name) |k| blk: {
                const d = map_arg orelse return error.TypeError;
                break :blk d.getStr(k) orelse return error.ValueError;
            } else blk: {
                if (arg_idx >= pos_args.len) return error.TypeError;
                const v = pos_args[arg_idx];
                arg_idx += 1;
                break :blk v;
            };

            switch (spec) {
                's' => try w.appendJString(try self.valueToJString(val)),
                'd', 'i' => {
                    const n = asInt(val) orelse return error.TypeError;
                    var buf: [32]u8 = undefined;
                    const s = std.fmt.bufPrint(&buf, "{d}", .{n}) catch unreachable;
                    try w.appendSlice(s, .template);
                },
                'f', 'F' => {
                    const f = asFloat(val) orelse return error.TypeError;
                    const prec = precision orelse 6;
                    const formatted = try formatFixedFloat(self.arena, f, prec);
                    try w.appendSlice(formatted, .template);
                },
                'r' => {
                    const repr = try self.valueToRepr(val);
                    try w.appendJString(repr);
                },
                else => return error.ValueError,
            }
        }
        return .{ .string = try w.toJString() };
    }

    fn braceFormat(self: *Evaluator, fmt: JString, args: EvalCallArgs) Error!JString {
        var w = OutputWriter{ .alloc = self.arena, .max_bytes = self.opts.limits.max_string_bytes };
        var cursor = OriginCursor.init(fmt);
        var auto_idx: usize = 0;
        var i: usize = 0;
        while (i < fmt.bytes.len) {
            if (fmt.bytes[i] == '{') {
                if (i + 1 < fmt.bytes.len and fmt.bytes[i + 1] == '{') {
                    try w.appendSlice("{", cursor.at(i));
                    i += 2;
                    continue;
                }
                const close = std.mem.indexOfScalarPos(u8, fmt.bytes, i + 1, '}') orelse return error.ValueError;
                const field = fmt.bytes[i + 1 .. close];
                const colon = std.mem.indexOfScalar(u8, field, ':');
                const key = if (colon) |c| field[0..c] else field;
                const val: Value = if (key.len == 0) blk: {
                    if (auto_idx >= args.pos.len) return error.ValueError;
                    const v = args.pos[auto_idx];
                    auto_idx += 1;
                    break :blk v;
                } else if (std.fmt.parseInt(usize, key, 10)) |idx| blk: {
                    if (idx >= args.pos.len) return error.ValueError;
                    break :blk args.pos[idx];
                } else |_| blk: {
                    break :blk args.getKw(key) orelse return error.ValueError;
                };
                try w.appendJString(try self.valueToJString(val));
                i = close + 1;
            } else if (fmt.bytes[i] == '}' and i + 1 < fmt.bytes.len and fmt.bytes[i + 1] == '}') {
                try w.appendSlice("}", cursor.at(i));
                i += 2;
            } else {
                const start = i;
                while (i < fmt.bytes.len and fmt.bytes[i] != '{' and fmt.bytes[i] != '}') : (i += 1) {}
                try w.appendJString(try sliceJStringBytes(self.arena, fmt, start, i));
            }
        }
        return w.toJString();
    }

    // ========================================================================
    // Value Stringification & Output
    // ========================================================================

    fn writeValue(self: *Evaluator, val: Value) Error!void {
        const js = try self.valueToJString(val);
        try self.out.appendJString(js);
    }

    fn valueToJString(self: *Evaluator, val: Value) Error!JString {
        return switch (val) {
            .undefined_val => JString.fromLiteral(""),
            .none => JString.fromLiteral("None"),
            .bool_val => |b| JString.fromLiteral(if (b) "True" else "False"),
            .int => |n| blk: {
                const s = try std.fmt.allocPrint(self.arena, "{d}", .{n});
                break :blk JString.fromLiteral(s);
            },
            .bigint => |s| JString.fromLiteral(s),
            .float => |f| blk: {
                var buf: [64]u8 = undefined;
                const s = formatPythonFloat(f, &buf);
                break :blk JString.fromLiteral(try self.arena.dupe(u8, s));
            },
            .string => |s| s,
            .list, .dict, .namespace, .range => self.valueToRepr(val),
            .macro, .caller, .builtin_fn, .bound_method => JString.fromLiteral("<callable>"),
        };
    }

    fn valueToRepr(self: *Evaluator, val: Value) Error!JString {
        var w = OutputWriter{ .alloc = self.arena, .max_bytes = self.opts.limits.max_string_bytes };
        try self.appendRepr(&w, val, 0);
        return w.toJString();
    }

    fn appendRepr(self: *Evaluator, w: *OutputWriter, val: Value, depth: usize) Error!void {
        if (depth > self.opts.limits.max_call_depth) return error.RecursionLimitExceeded;
        switch (val) {
            .undefined_val => try w.appendSlice("", .template),
            .none => try w.appendSlice("None", .template),
            .bool_val => |b| try w.appendSlice(if (b) "True" else "False", .template),
            .int => |n| {
                var buf: [32]u8 = undefined;
                const s = std.fmt.bufPrint(&buf, "{d}", .{n}) catch unreachable;
                try w.appendSlice(s, .template);
            },
            .bigint => |s| try w.appendSlice(s, .template),
            .float => |f| {
                var buf: [64]u8 = undefined;
                try w.appendSlice(formatPythonFloat(f, &buf), .template);
            },
            .string => |s| {
                const use_double = std.mem.indexOfScalar(u8, s.bytes, '\'') != null and std.mem.indexOfScalar(u8, s.bytes, '"') == null;
                const q: []const u8 = if (use_double) "\"" else "'";
                try w.appendSlice(q, .template);
                var cursor = OriginCursor.init(s);
                for (s.bytes, 0..) |b, i| {
                    if (i % 64 == 0) try self.step();
                    const orig = cursor.at(i);
                    switch (b) {
                        '\\' => try w.appendSlice("\\\\", orig),
                        '\n' => try w.appendSlice("\\n", orig),
                        '\r' => try w.appendSlice("\\r", orig),
                        '\t' => try w.appendSlice("\\t", orig),
                        '\'' => try w.appendSlice(if (use_double) "'" else "\\'", orig),
                        '"' => try w.appendSlice(if (use_double) "\\\"" else "\"", orig),
                        else => try w.appendSlice(s.bytes[i .. i + 1], orig),
                    }
                }
                try w.appendSlice(q, .template);
            },
            .list => |l| {
                try w.appendSlice(if (l.is_tuple) "(" else "[", .template);
                for (l.items.items, 0..) |elem, i| {
                    if (i > 0) try w.appendSlice(", ", .template);
                    try self.appendRepr(w, elem, depth + 1);
                }
                if (l.is_tuple and l.items.items.len == 1) try w.appendSlice(",", .template);
                try w.appendSlice(if (l.is_tuple) ")" else "]", .template);
            },
            .dict, .namespace => |d| {
                try w.appendSlice("{", .template);
                for (d.entries.items, 0..) |e, i| {
                    if (i > 0) try w.appendSlice(", ", .template);
                    try self.appendRepr(w, e.key, depth + 1);
                    try w.appendSlice(": ", .template);
                    try self.appendRepr(w, e.value, depth + 1);
                }
                try w.appendSlice("}", .template);
            },
            .range => |r| {
                var buf: [96]u8 = undefined;
                const s = if (r.step == 1)
                    std.fmt.bufPrint(&buf, "range({d}, {d})", .{ r.start, r.stop }) catch unreachable
                else
                    std.fmt.bufPrint(&buf, "range({d}, {d}, {d})", .{ r.start, r.stop, r.step }) catch unreachable;
                try w.appendSlice(s, .template);
            },
            else => try w.appendSlice("<callable>", .template),
        }
    }
};

// ============================================================================
// Pure-Zig Utilities (Slicing, Float Formatting, UTC strftime, Predicates)
// ============================================================================

const SliceBounds = struct {
    start: i128,
    stop: i128,
};

fn computeSliceIndices(len: usize, start_opt: ?i64, stop_opt: ?i64, step128: i128) SliceBounds {
    const len128: i128 = @intCast(len);
    if (step128 > 0) {
        var start: i128 = if (start_opt) |s| @as(i128, s) else 0;
        var stop: i128 = if (stop_opt) |s| @as(i128, s) else len128;
        if (start < 0) start += len128;
        if (start < 0) start = 0;
        if (start > len128) start = len128;
        if (stop < 0) stop += len128;
        if (stop < 0) stop = 0;
        if (stop > len128) stop = len128;
        return .{ .start = start, .stop = stop };
    } else {
        var start: i128 = len128 - 1;
        if (start_opt) |s| {
            start = s;
            if (start < 0) start += len128;
            if (start < 0) start = -1;
            if (start >= len128) start = len128 - 1;
        }
        var stop: i128 = -1;
        if (stop_opt) |s| {
            stop = s;
            if (stop < 0) stop += len128;
            if (stop < -1) stop = -1;
            if (stop >= len128) stop = len128 - 1;
        }
        return .{ .start = start, .stop = stop };
    }
}

fn appendRepeatedIndent(w: *OutputWriter, ind: JString, count: usize, max_bytes: usize) Error!void {
    if (ind.bytes.len == 0 or count == 0) return;
    const needed = std.math.mul(usize, ind.bytes.len, count) catch return error.OutputLimitExceeded;
    if (needed > max_bytes) return error.OutputLimitExceeded;
    for (0..count) |_| {
        try w.appendJString(ind);
    }
}

fn pythonModInt(a: i64, b: i64) Error!i64 {
    if (b == 0) return error.DivisionByZero;
    const a128: i128 = a;
    const b128: i128 = b;
    var rem = @rem(a128, b128);
    if (rem != 0 and (rem < 0) != (b128 < 0)) {
        rem += b128;
    }
    return @intCast(rem);
}

fn pythonModFloat(a: f64, b: f64) Error!f64 {
    if (b == 0.0) return error.DivisionByZero;
    var rem = @rem(a, b);
    if (rem != 0.0 and (rem < 0.0) != (b < 0.0)) {
        rem += b;
    }
    return rem;
}

fn safeFloatToI64(f: f64) ?i64 {
    if (!std.math.isFinite(f)) return null;
    const t = @trunc(f);
    // -2^63 and +2^63 are exact in IEEE-754 f64; i64 range is [-2^63, 2^63 - 1].
    if (t < -9223372036854775808.0 or t >= 9223372036854775808.0) return null;
    return @intFromFloat(t);
}

fn asInt(v: Value) ?i64 {
    return switch (v) {
        .int => |n| n,
        .bool_val => |b| if (b) 1 else 0,
        else => null,
    };
}

fn asFloat(v: Value) ?f64 {
    return switch (v) {
        .float => |f| f,
        .int => |n| @floatFromInt(n),
        .bool_val => |b| if (b) 1.0 else 0.0,
        else => null,
    };
}

fn valuesEqualSimple(a: Value, b: Value) bool {
    if (a == .string and b == .string) return std.mem.eql(u8, a.string.bytes, b.string.bytes);
    if (asInt(a)) |ai| if (asInt(b)) |bi| return ai == bi;
    if (a == .none and b == .none) return true;
    return false;
}

fn valuesSameAs(a: Value, b: Value) bool {
    if (@backingInt(a) != @backingInt(b)) return false;
    return switch (a) {
        .undefined_val, .none => true,
        .bool_val => |x| x == b.bool_val,
        .int => |x| x == b.int,
        .bigint => |x| std.mem.eql(u8, x, b.bigint),
        .float => |x| @as(u64, @bitCast(x)) == @as(u64, @bitCast(b.float)),
        .string => |x| std.mem.eql(u8, x.bytes, b.string.bytes),
        .list => |x| x == b.list,
        .dict => |x| x == b.dict,
        .namespace => |x| x == b.namespace,
        .range => |x| x.start == b.range.start and x.stop == b.range.stop and x.step == b.range.step,
        .macro => |x| x.def == b.macro.def,
        .caller => |x| x.body.ptr == b.caller.body.ptr,
        .builtin_fn => |x| x == b.builtin_fn,
        .bound_method => |x| x.receiver == b.bound_method.receiver and std.mem.eql(u8, x.name, b.bound_method.name),
    };
}

fn containsCodepoint(chars: []const u8, target: u21) bool {
    var pos: usize = 0;
    while (pos < chars.len) {
        const ch = decodeUtf8At(chars, pos);
        if (ch.len == 0) break;
        if (ch.cp == target) return true;
        pos += ch.len;
    }
    return false;
}

fn isDictMethod(name: []const u8) bool {
    return std.mem.eql(u8, name, "get") or
        std.mem.eql(u8, name, "keys") or
        std.mem.eql(u8, name, "values") or
        std.mem.eql(u8, name, "items");
}

fn isStrMethod(name: []const u8) bool {
    const methods = [_][]const u8{
        "upper",
        "lower",
        "title",
        "capitalize",
        "strip",
        "lstrip",
        "rstrip",
        "startswith",
        "endswith",
        "split",
        "rsplit",
        "replace",
        "format",
        "indent",
    };
    for (methods) |m| {
        if (std.mem.eql(u8, name, m)) return true;
    }
    return false;
}

fn isDisallowedMutator(name: []const u8) bool {
    const blocked = [_][]const u8{
        "pop",
        "clear",
        "update",
        "setdefault",
        "popitem",
        "extend",
        "insert",
        "remove",
        "sort",
        "reverse",
    };
    for (blocked) |b| {
        if (std.mem.eql(u8, name, b)) return true;
    }
    return false;
}

pub fn isKnownFilter(name: []const u8) bool {
    const filters = [_][]const u8{
        "abs",
        "attr",
        "capitalize",
        "count",
        "d",
        "default",
        "dictsort",
        "first",
        "float",
        "format",
        "fromjson",
        "indent",
        "int",
        "items",
        "join",
        "last",
        "length",
        "list",
        "lower",
        "map",
        "max",
        "min",
        "reject",
        "rejectattr",
        "replace",
        "reverse",
        "safe",
        "select",
        "selectattr",
        "sort",
        "string",
        "strip",
        "sum",
        "title",
        "tojson",
        "trim",
        "truncate",
        "unique",
        "upper",
        "wordcount",
    };
    for (filters) |f| {
        if (std.mem.eql(u8, name, f)) return true;
    }
    return false;
}

pub fn isKnownTest(name: []const u8) bool {
    const tests = [_][]const u8{
        "boolean",
        "callable",
        "defined",
        "divisibleby",
        "eq",
        "equalto",
        "==",
        "ne",
        "!=",
        "lt",
        "lessthan",
        "<",
        "le",
        "<=",
        "gt",
        "greaterthan",
        ">",
        "ge",
        ">=",
        "escaped",
        "even",
        "odd",
        "false",
        "true",
        "filter",
        "test",
        "float",
        "integer",
        "number",
        "in",
        "iterable",
        "sequence",
        "mapping",
        "lower",
        "upper",
        "none",
        "sameas",
        "string",
        "undefined",
    };
    for (tests) |t| {
        if (std.mem.eql(u8, name, t)) return true;
    }
    return false;
}

/// Python-style float formatting: fixed notation inside `[1e-4, 1e16)`, scientific outside,
/// and always includes `.0` for integral finite values.
fn formatPythonFloat(f: f64, buf: *[64]u8) []const u8 {
    if (std.math.isNan(f)) return "nan";
    if (std.math.isInf(f)) return if (f < 0) "-inf" else "inf";
    if (f == 0.0) {
        return if (std.math.signbit(f)) "-0.0" else "0.0";
    }
    const abs_f = @abs(f);
    if (abs_f >= 1e-4 and abs_f < 1e16) {
        const s = std.fmt.bufPrint(buf, "{d}", .{f}) catch return "0.0";
        if (std.mem.indexOfScalar(u8, s, '.') == null and std.mem.indexOfAny(u8, s, "eE") == null) {
            if (s.len + 2 <= buf.len) {
                buf[s.len] = '.';
                buf[s.len + 1] = '0';
                return buf[0 .. s.len + 2];
            }
        }
        return s;
    }
    // Scientific notation matching Python `e-05` / `e+16` (2-digit minimum exponent).
    var raw_buf: [64]u8 = undefined;
    const raw = std.fmt.bufPrint(&raw_buf, "{e}", .{f}) catch return "0.0";
    if (std.mem.indexOfScalar(u8, raw, 'e')) |e_idx| {
        const mant = raw[0..e_idx];
        const exp_part = raw[e_idx + 1 ..];
        var sign: u8 = '+';
        var digits = exp_part;
        if (digits.len > 0 and (digits[0] == '+' or digits[0] == '-')) {
            sign = digits[0];
            digits = digits[1..];
        }
        if (digits.len == 1) {
            return std.fmt.bufPrint(buf, "{s}e{c}0{s}", .{ mant, sign, digits }) catch raw;
        }
        return std.fmt.bufPrint(buf, "{s}e{c}{s}", .{ mant, sign, digits }) catch raw;
    }
    return std.fmt.bufPrint(buf, "{s}", .{raw}) catch "0.0";
}

fn formatFixedFloat(arena: std.mem.Allocator, f: f64, prec: usize) Error![]const u8 {
    if (std.math.isNan(f)) return "nan";
    if (std.math.isInf(f)) return if (f < 0) "-inf" else "inf";
    const clamped_prec: usize = @min(prec, @as(usize, 20));
    const abs_in = @abs(f);
    // Avoid `u64` / `f64 * 10^prec` overflow on extreme magnitudes.
    if (abs_in >= 1e15) {
        return std.fmt.allocPrint(arena, "{d}", .{f});
    }
    const scale = std.math.pow(f64, 10.0, @floatFromInt(clamped_prec));
    const scaled = f * scale;
    if (!std.math.isFinite(scaled)) {
        return std.fmt.allocPrint(arena, "{d}", .{f});
    }
    const rounded = @round(scaled) / scale;
    const abs_v = @abs(rounded);
    if (!std.math.isFinite(abs_v) or abs_v >= 1.8e19) {
        return std.fmt.allocPrint(arena, "{d}", .{f});
    }
    var out: std.ArrayList(u8) = .empty;
    if (rounded < 0.0 or (rounded == 0.0 and std.math.signbit(f))) {
        try out.append(arena, '-');
    }
    const int_part: u64 = @intFromFloat(@floor(abs_v));
    const frac_part = abs_v - @as(f64, @floatFromInt(int_part));
    const int_str = try std.fmt.allocPrint(arena, "{d}", .{int_part});
    try out.appendSlice(arena, int_str);
    if (clamped_prec > 0) {
        try out.append(arena, '.');
        var rem = frac_part;
        for (0..clamped_prec) |_| {
            rem *= 10.0;
            const d_f = @floor(rem + 1e-12);
            const d: u8 = if (d_f <= 0.0) 0 else if (d_f >= 9.0) 9 else @intFromFloat(d_f);
            try out.append(arena, '0' + d);
            rem -= @as(f64, @floatFromInt(d));
            if (rem < 0.0) rem = 0.0;
        }
    }
    return out.items;
}

extern "c" fn time(tloc: ?*i64) i64;

fn currentUtcSeconds() i64 {
    if (builtin.link_libc) {
        return time(null);
    }
    return 0;
}

/// Pure-Zig UTC `strftime` implementation supporting common HuggingFace chat template
/// specifiers (`%Y`, `%m`, `%d`, `%B`, `%b`, `%A`, `%a`, `%H`, `%M`, `%S`, `%I`, `%p`,
/// `%F`, `%T`, `%R`, `%D`, `%j`, `%w`, `%u`, `%e`, `%-d`, `%-m`, `%Z`, `%z`, `%s`, `%%`).
fn formatStrftimeUtc(arena: std.mem.Allocator, fmt: []const u8, epoch_sec: i64, max_bytes: usize) Error![]const u8 {
    const clamped: u64 = if (epoch_sec < 0) 0 else @intCast(epoch_sec);
    const es = std.time.epoch.EpochSeconds{ .secs = clamped };
    const day_secs = es.getDaySeconds();
    const epoch_day = es.getEpochDay();
    const year_day = epoch_day.calculateYearDay();
    const month_day = year_day.calculateMonthDay();

    const year: u16 = year_day.year;
    const month: u8 = month_day.month.numeric(); // 1..12
    const day: u8 = month_day.day_index + 1; // 1..31
    const hour: u8 = day_secs.getHoursIntoDay();
    const minute: u8 = day_secs.getMinutesIntoHour();
    const second: u8 = day_secs.getSecondsIntoMinute();
    const yday: u16 = year_day.day + 1; // 1..366
    // 1970-01-01 was Thursday (wday = 4 where Sunday = 0).
    const wday: u8 = @intCast((@as(u64, epoch_day.day) + 4) % 7);
    const iso_wday: u8 = if (wday == 0) 7 else wday;
    const hour12: u8 = if (hour % 12 == 0) 12 else hour % 12;

    const months_full = [_][]const u8{
        "January", "February", "March",     "April",   "May",      "June",
        "July",    "August",   "September", "October", "November", "December",
    };
    const months_abbr = [_][]const u8{
        "Jan", "Feb", "Mar", "Apr", "May", "Jun",
        "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
    };
    const days_full = [_][]const u8{
        "Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday",
    };
    const days_abbr = [_][]const u8{
        "Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat",
    };

    var out: std.ArrayList(u8) = .empty;
    var i: usize = 0;
    while (i < fmt.len) {
        if (fmt[i] != '%') {
            try out.append(arena, fmt[i]);
            i += 1;
            if (out.items.len > max_bytes) return error.OutputLimitExceeded;
            continue;
        }
        i += 1;
        if (i >= fmt.len) {
            try out.append(arena, '%');
            break;
        }
        var no_pad = false;
        if (fmt[i] == '-') {
            no_pad = true;
            i += 1;
            if (i >= fmt.len) break;
        }
        const spec = fmt[i];
        i += 1;
        var tmp: [64]u8 = undefined;
        const piece: []const u8 = switch (spec) {
            '%' => "%",
            'n' => "\n",
            't' => "\t",
            'Y' => std.fmt.bufPrint(&tmp, "{d:0>4}", .{year}) catch unreachable,
            'y' => std.fmt.bufPrint(&tmp, "{d:0>2}", .{year % 100}) catch unreachable,
            'm' => if (no_pad) std.fmt.bufPrint(&tmp, "{d}", .{month}) catch unreachable else std.fmt.bufPrint(&tmp, "{d:0>2}", .{month}) catch unreachable,
            'd' => if (no_pad) std.fmt.bufPrint(&tmp, "{d}", .{day}) catch unreachable else std.fmt.bufPrint(&tmp, "{d:0>2}", .{day}) catch unreachable,
            'e' => std.fmt.bufPrint(&tmp, "{d: >2}", .{day}) catch unreachable,
            'H' => if (no_pad) std.fmt.bufPrint(&tmp, "{d}", .{hour}) catch unreachable else std.fmt.bufPrint(&tmp, "{d:0>2}", .{hour}) catch unreachable,
            'I' => if (no_pad) std.fmt.bufPrint(&tmp, "{d}", .{hour12}) catch unreachable else std.fmt.bufPrint(&tmp, "{d:0>2}", .{hour12}) catch unreachable,
            'M' => if (no_pad) std.fmt.bufPrint(&tmp, "{d}", .{minute}) catch unreachable else std.fmt.bufPrint(&tmp, "{d:0>2}", .{minute}) catch unreachable,
            'S' => if (no_pad) std.fmt.bufPrint(&tmp, "{d}", .{second}) catch unreachable else std.fmt.bufPrint(&tmp, "{d:0>2}", .{second}) catch unreachable,
            'p' => if (hour < 12) "AM" else "PM",
            'P' => if (hour < 12) "am" else "pm",
            'B' => months_full[month - 1],
            'b', 'h' => months_abbr[month - 1],
            'A' => days_full[wday],
            'a' => days_abbr[wday],
            'w' => std.fmt.bufPrint(&tmp, "{d}", .{wday}) catch unreachable,
            'u' => std.fmt.bufPrint(&tmp, "{d}", .{iso_wday}) catch unreachable,
            'j' => std.fmt.bufPrint(&tmp, "{d:0>3}", .{yday}) catch unreachable,
            'F' => std.fmt.bufPrint(&tmp, "{d:0>4}-{d:0>2}-{d:0>2}", .{ year, month, day }) catch unreachable,
            'T', 'X' => std.fmt.bufPrint(&tmp, "{d:0>2}:{d:0>2}:{d:0>2}", .{ hour, minute, second }) catch unreachable,
            'R' => std.fmt.bufPrint(&tmp, "{d:0>2}:{d:0>2}", .{ hour, minute }) catch unreachable,
            'D', 'x' => std.fmt.bufPrint(&tmp, "{d:0>2}/{d:0>2}/{d:0>2}", .{ month, day, year % 100 }) catch unreachable,
            'c' => std.fmt.bufPrint(&tmp, "{s} {s} {d: >2} {d:0>2}:{d:0>2}:{d:0>2} {d:0>4}", .{
                days_abbr[wday], months_abbr[month - 1], day, hour, minute, second, year,
            }) catch unreachable,
            'Z' => "UTC",
            'z' => "+0000",
            's' => std.fmt.bufPrint(&tmp, "{d}", .{epoch_sec}) catch unreachable,
            else => std.fmt.bufPrint(&tmp, "%{c}", .{spec}) catch unreachable,
        };
        if (out.items.len + piece.len > max_bytes) return error.OutputLimitExceeded;
        try out.appendSlice(arena, piece);
    }
    return out.items;
}
