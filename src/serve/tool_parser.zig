const std = @import("std");
const template = @import("template.zig");

pub const TOOL_OPEN_TAG = "<tool_call>";
pub const TOOL_CLOSE_TAG = "</tool_call>";

pub const DEFAULT_CHAT_STOP_SEQUENCES = [_][]const u8{
    "<|im_end|>",
    "<|endoftext|>",
    "<|eot_id|>",
};

pub const ParsedToolCall = struct {
    id: []u8,
    name: []u8,
    arguments: []u8,

    pub fn deinit(self: *ParsedToolCall, allocator: std.mem.Allocator) void {
        allocator.free(self.id);
        allocator.free(self.name);
        allocator.free(self.arguments);
        self.id = &.{};
        self.name = &.{};
        self.arguments = &.{};
    }
};

pub const StreamDelta = struct {
    content: []u8,
    tool_calls: []ParsedToolCall,
    stopped: bool,

    pub fn deinit(self: *StreamDelta, allocator: std.mem.Allocator) void {
        if (self.content.len > 0) allocator.free(self.content);
        for (self.tool_calls) |*tc| tc.deinit(allocator);
        if (self.tool_calls.len > 0) allocator.free(self.tool_calls);
        self.content = &.{};
        self.tool_calls = &.{};
    }
};

const ParserState = enum {
    normal,
    in_tool_call,
    stopped,
};

/// Incremental UTF-8, exact stop-sequence holdback, and `<tool_call>...</tool_call>` parser.
/// Guarantees:
/// - Never emits split/broken multi-byte UTF-8 fragments across SSE deltas.
/// - Holds back trailing prefixes matching any stop sequence or `<tool_call>` so tags never
///   leak into `delta.content`.
/// - Parses one or more JSON tool calls (`{"name":"...","arguments":{...}}`) with deterministic
///   `call_<n>` IDs, and falls back safely to plain `content` if malformed JSON is emitted.
pub const StreamParser = struct {
    allocator: std.mem.Allocator,
    stop_sequences: [][]u8,
    parse_tool_calls: bool,

    state: ParserState = .normal,
    utf8_pending: [4]u8 = @splat(0),
    utf8_pending_len: usize = 0,

    holdback: std.ArrayList(u8) = .empty,
    tool_buf: std.ArrayList(u8) = .empty,
    next_call_index: usize = 1,
    total_tool_calls_emitted: usize = 0,
    matched_stop: ?[]u8 = null,

    pub fn init(
        allocator: std.mem.Allocator,
        user_stops: []const []const u8,
        include_chat_stops: bool,
        parse_tool_calls: bool,
    ) std.mem.Allocator.Error!StreamParser {
        var stops: std.ArrayList([]u8) = .empty;
        errdefer {
            for (stops.items) |s| allocator.free(s);
            stops.deinit(allocator);
        }

        if (include_chat_stops) {
            for (DEFAULT_CHAT_STOP_SEQUENCES) |s| {
                try appendUniqueStop(allocator, &stops, s);
            }
        }
        for (user_stops) |s| {
            if (s.len > 0) {
                try appendUniqueStop(allocator, &stops, s);
            }
        }

        return .{
            .allocator = allocator,
            .stop_sequences = try stops.toOwnedSlice(allocator),
            .parse_tool_calls = parse_tool_calls,
        };
    }

    pub fn deinit(self: *StreamParser) void {
        for (self.stop_sequences) |s| self.allocator.free(s);
        self.allocator.free(self.stop_sequences);
        self.holdback.deinit(self.allocator);
        self.tool_buf.deinit(self.allocator);
        if (self.matched_stop) |ms| self.allocator.free(ms);
        self.stop_sequences = &.{};
        self.matched_stop = null;
    }

    pub fn isStopped(self: *const StreamParser) bool {
        return self.state == .stopped;
    }

    pub fn hasEmittedToolCalls(self: *const StreamParser) bool {
        return self.total_tool_calls_emitted > 0;
    }

    /// Feeds raw decoded token bytes (may split multi-byte UTF-8 or tags at arbitrary boundaries).
    pub fn pushBytes(self: *StreamParser, raw_bytes: []const u8) std.mem.Allocator.Error!StreamDelta {
        var out_content: std.ArrayList(u8) = .empty;
        errdefer out_content.deinit(self.allocator);

        var out_calls: std.ArrayList(ParsedToolCall) = .empty;
        errdefer {
            for (out_calls.items) |*tc| tc.deinit(self.allocator);
            out_calls.deinit(self.allocator);
        }

        if (self.state != .stopped and raw_bytes.len > 0) {
            var valid_utf8: std.ArrayList(u8) = .empty;
            defer valid_utf8.deinit(self.allocator);
            try self.consumeUtf8Bytes(raw_bytes, false, &valid_utf8);
            if (valid_utf8.items.len > 0) {
                try self.processValidText(valid_utf8.items, &out_content, &out_calls);
            }
        }

        return .{
            .content = if (out_content.items.len > 0) try out_content.toOwnedSlice(self.allocator) else &.{},
            .tool_calls = if (out_calls.items.len > 0) try out_calls.toOwnedSlice(self.allocator) else &.{},
            .stopped = self.state == .stopped,
        };
    }

    /// Flushes any held-back UTF-8 bytes, stop prefixes, or unclosed `<tool_call>` buffers at end of generation.
    pub fn finish(self: *StreamParser) std.mem.Allocator.Error!StreamDelta {
        var out_content: std.ArrayList(u8) = .empty;
        errdefer out_content.deinit(self.allocator);

        var out_calls: std.ArrayList(ParsedToolCall) = .empty;
        errdefer {
            for (out_calls.items) |*tc| tc.deinit(self.allocator);
            out_calls.deinit(self.allocator);
        }

        if (self.state != .stopped) {
            if (self.utf8_pending_len > 0) {
                var valid_utf8: std.ArrayList(u8) = .empty;
                defer valid_utf8.deinit(self.allocator);
                try self.consumeUtf8Bytes(&.{}, true, &valid_utf8);
                if (valid_utf8.items.len > 0) {
                    try self.processValidText(valid_utf8.items, &out_content, &out_calls);
                }
            }
        }

        switch (self.state) {
            .stopped => {},
            .normal => {
                if (self.holdback.items.len > 0) {
                    try out_content.appendSlice(self.allocator, self.holdback.items);
                    self.holdback.clearRetainingCapacity();
                }
            },
            .in_tool_call => {
                // Unclosed `<tool_call>` block at EOS / max_tokens: if it already contains a
                // complete valid JSON tool object, accept it; otherwise safely fall back to content.
                const trimmed = std.mem.trim(u8, self.tool_buf.items, " \t\r\n");
                if (try self.tryParseToolCallJson(trimmed)) |tc| {
                    try out_calls.append(self.allocator, tc);
                    self.total_tool_calls_emitted += 1;
                } else {
                    try out_content.appendSlice(self.allocator, TOOL_OPEN_TAG);
                    try out_content.appendSlice(self.allocator, self.tool_buf.items);
                }
                self.tool_buf.clearRetainingCapacity();
                self.state = .normal;
            },
        }

        return .{
            .content = if (out_content.items.len > 0) try out_content.toOwnedSlice(self.allocator) else &.{},
            .tool_calls = if (out_calls.items.len > 0) try out_calls.toOwnedSlice(self.allocator) else &.{},
            .stopped = self.state == .stopped,
        };
    }

    fn consumeUtf8Bytes(
        self: *StreamParser,
        incoming: []const u8,
        flush_eof: bool,
        out: *std.ArrayList(u8),
    ) std.mem.Allocator.Error!void {
        const replacement = "\xef\xbf\xbd"; // U+FFFD
        var buf: std.ArrayList(u8) = .empty;
        defer buf.deinit(self.allocator);
        try buf.ensureTotalCapacity(self.allocator, self.utf8_pending_len + incoming.len);
        buf.appendSliceAssumeCapacity(self.utf8_pending[0..self.utf8_pending_len]);
        buf.appendSliceAssumeCapacity(incoming);
        self.utf8_pending_len = 0;

        const data = buf.items;
        var pos: usize = 0;
        while (pos < data.len) {
            const b0 = data[pos];
            if (b0 < 0x80) {
                try out.append(self.allocator, b0);
                pos += 1;
                continue;
            }
            const expected_len = std.unicode.utf8ByteSequenceLength(b0) catch {
                try out.appendSlice(self.allocator, replacement);
                pos += 1;
                continue;
            };
            if (pos + expected_len > data.len) {
                if (flush_eof) {
                    try out.appendSlice(self.allocator, replacement);
                    pos = data.len;
                } else {
                    // Check if the bytes received so far are valid continuation bytes; if not,
                    // emit replacement immediately instead of holding invalid bytes.
                    var partial_valid = true;
                    for (data[pos + 1 ..]) |cb| {
                        if ((cb & 0xC0) != 0x80) {
                            partial_valid = false;
                            break;
                        }
                    }
                    if (partial_valid) {
                        const rem = data[pos..];
                        @memcpy(self.utf8_pending[0..rem.len], rem);
                        self.utf8_pending_len = rem.len;
                        break;
                    } else {
                        try out.appendSlice(self.allocator, replacement);
                        pos += 1;
                    }
                }
                continue;
            }
            if (std.unicode.utf8Decode(data[pos .. pos + expected_len])) |_| {
                try out.appendSlice(self.allocator, data[pos .. pos + expected_len]);
                pos += expected_len;
            } else |_| {
                try out.appendSlice(self.allocator, replacement);
                pos += 1;
            }
        }
    }

    fn processValidText(
        self: *StreamParser,
        text: []const u8,
        out_content: *std.ArrayList(u8),
        out_calls: *std.ArrayList(ParsedToolCall),
    ) std.mem.Allocator.Error!void {
        var remaining = text;
        while (remaining.len > 0 and self.state != .stopped) {
            switch (self.state) {
                .stopped => break,
                .normal => {
                    try self.holdback.appendSlice(self.allocator, remaining);
                    remaining = &.{};
                    try self.drainNormal(out_content, out_calls);
                },
                .in_tool_call => {
                    try self.tool_buf.appendSlice(self.allocator, remaining);
                    remaining = &.{};
                    try self.drainToolCall(out_content, out_calls);
                },
            }
        }
    }

    fn drainNormal(
        self: *StreamParser,
        out_content: *std.ArrayList(u8),
        out_calls: *std.ArrayList(ParsedToolCall),
    ) std.mem.Allocator.Error!void {
        while (self.state == .normal and self.holdback.items.len > 0) {
            const buf = self.holdback.items;

            var earliest_pos: ?usize = null;
            var earliest_is_tool = false;
            var earliest_stop_idx: usize = 0;

            for (self.stop_sequences, 0..) |stop, idx| {
                if (std.mem.indexOf(u8, buf, stop)) |pos| {
                    if (earliest_pos == null or pos < earliest_pos.?) {
                        earliest_pos = pos;
                        earliest_is_tool = false;
                        earliest_stop_idx = idx;
                    }
                }
            }

            if (self.parse_tool_calls) {
                if (std.mem.indexOf(u8, buf, TOOL_OPEN_TAG)) |pos| {
                    if (earliest_pos == null or pos < earliest_pos.?) {
                        earliest_pos = pos;
                        earliest_is_tool = true;
                    }
                }
            }

            if (earliest_pos) |pos| {
                if (pos > 0) {
                    try out_content.appendSlice(self.allocator, buf[0..pos]);
                }
                if (earliest_is_tool) {
                    const after_tag = pos + TOOL_OPEN_TAG.len;
                    self.tool_buf.clearRetainingCapacity();
                    try self.tool_buf.appendSlice(self.allocator, buf[after_tag..]);
                    self.holdback.clearRetainingCapacity();
                    self.state = .in_tool_call;
                    try self.drainToolCall(out_content, out_calls);
                } else {
                    if (self.matched_stop) |old| self.allocator.free(old);
                    self.matched_stop = try self.allocator.dupe(u8, self.stop_sequences[earliest_stop_idx]);
                    self.holdback.clearRetainingCapacity();
                    self.state = .stopped;
                }
                return;
            }

            // No full match yet: hold back only the longest suffix matching a proper prefix
            // of any stop sequence or `<tool_call>`.
            const keep = self.longestHeldPrefixLen(buf);
            const emit_len = buf.len - keep;
            if (emit_len > 0) {
                try out_content.appendSlice(self.allocator, buf[0..emit_len]);
                if (keep > 0) {
                    std.mem.copyForwards(u8, self.holdback.items[0..keep], buf[emit_len..]);
                }
                self.holdback.items.len = keep;
            }
            return;
        }
    }

    fn drainToolCall(
        self: *StreamParser,
        out_content: *std.ArrayList(u8),
        out_calls: *std.ArrayList(ParsedToolCall),
    ) std.mem.Allocator.Error!void {
        while (self.state == .in_tool_call) {
            const buf = self.tool_buf.items;

            // Check earliest `</tool_call>` or stop sequence inside an unclosed tool block.
            const close_pos = std.mem.indexOf(u8, buf, TOOL_CLOSE_TAG);
            var earliest_stop_pos: ?usize = null;
            var earliest_stop_idx: usize = 0;
            for (self.stop_sequences, 0..) |stop, idx| {
                if (std.mem.indexOf(u8, buf, stop)) |pos| {
                    if (earliest_stop_pos == null or pos < earliest_stop_pos.?) {
                        earliest_stop_pos = pos;
                        earliest_stop_idx = idx;
                    }
                }
            }

            if (close_pos) |cpos| {
                if (earliest_stop_pos == null or cpos <= earliest_stop_pos.?) {
                    const payload = std.mem.trim(u8, buf[0..cpos], " \t\r\n");
                    if (try self.tryParseToolCallJson(payload)) |tc| {
                        try out_calls.append(self.allocator, tc);
                        self.total_tool_calls_emitted += 1;
                    } else {
                        // Malformed JSON fallback: preserve raw text in content.
                        try out_content.appendSlice(self.allocator, TOOL_OPEN_TAG);
                        try out_content.appendSlice(self.allocator, buf[0 .. cpos + TOOL_CLOSE_TAG.len]);
                    }

                    const after_close = cpos + TOOL_CLOSE_TAG.len;
                    const tail = try self.allocator.dupe(u8, buf[after_close..]);
                    defer self.allocator.free(tail);

                    self.tool_buf.clearRetainingCapacity();
                    self.state = .normal;
                    if (tail.len > 0) {
                        try self.holdback.appendSlice(self.allocator, tail);
                        try self.drainNormal(out_content, out_calls);
                    }
                    return;
                }
            }

            if (earliest_stop_pos) |spos| {
                const payload = std.mem.trim(u8, buf[0..spos], " \t\r\n");
                if (try self.tryParseToolCallJson(payload)) |tc| {
                    try out_calls.append(self.allocator, tc);
                    self.total_tool_calls_emitted += 1;
                } else {
                    try out_content.appendSlice(self.allocator, TOOL_OPEN_TAG);
                    try out_content.appendSlice(self.allocator, buf[0..spos]);
                }
                if (self.matched_stop) |old| self.allocator.free(old);
                self.matched_stop = try self.allocator.dupe(u8, self.stop_sequences[earliest_stop_idx]);
                self.tool_buf.clearRetainingCapacity();
                self.state = .stopped;
                return;
            }

            return;
        }
    }

    fn longestHeldPrefixLen(self: *const StreamParser, buf: []const u8) usize {
        var best: usize = 0;
        for (self.stop_sequences) |stop| {
            best = @max(best, suffixPrefixOverlap(buf, stop));
        }
        if (self.parse_tool_calls) {
            best = @max(best, suffixPrefixOverlap(buf, TOOL_OPEN_TAG));
        }
        return best;
    }

    fn tryParseToolCallJson(self: *StreamParser, payload: []const u8) std.mem.Allocator.Error!?ParsedToolCall {
        if (payload.len < 2 or payload[0] != '{') return null;

        var parsed = std.json.parseFromSlice(std.json.Value, self.allocator, payload, .{}) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return null,
        };
        defer parsed.deinit();

        const obj = switch (parsed.value) {
            .object => |o| o,
            else => return null,
        };
        const name_val = obj.get("name") orelse return null;
        const fn_name = switch (name_val) {
            .string => |s| if (s.len > 0) s else return null,
            else => return null,
        };

        var args_buf: std.ArrayList(u8) = .empty;
        errdefer args_buf.deinit(self.allocator);

        if (obj.get("arguments")) |args_val| {
            switch (args_val) {
                .string => |s| {
                    const trimmed = std.mem.trim(u8, s, " \t\r\n");
                    if (trimmed.len > 0) {
                        try args_buf.appendSlice(self.allocator, trimmed);
                    } else {
                        try args_buf.appendSlice(self.allocator, "{}");
                    }
                },
                else => {
                    try serializeJsonValue(&args_buf, self.allocator, args_val);
                },
            }
        } else {
            try args_buf.appendSlice(self.allocator, "{}");
        }

        const call_id = try std.fmt.allocPrint(self.allocator, "call_{d}", .{self.next_call_index});
        errdefer self.allocator.free(call_id);
        const owned_name = try self.allocator.dupe(u8, fn_name);
        errdefer self.allocator.free(owned_name);
        const owned_args = try args_buf.toOwnedSlice(self.allocator);

        self.next_call_index += 1;
        return .{
            .id = call_id,
            .name = owned_name,
            .arguments = owned_args,
        };
    }
};

fn appendUniqueStop(
    allocator: std.mem.Allocator,
    list: *std.ArrayList([]u8),
    stop: []const u8,
) std.mem.Allocator.Error!void {
    for (list.items) |existing| {
        if (std.mem.eql(u8, existing, stop)) return;
    }
    const dup = try allocator.dupe(u8, stop);
    errdefer allocator.free(dup);
    try list.append(allocator, dup);
}

fn suffixPrefixOverlap(haystack: []const u8, needle: []const u8) usize {
    if (haystack.len == 0 or needle.len <= 1) return 0;
    const max_len = @min(haystack.len, needle.len - 1);
    var len = max_len;
    while (len > 0) : (len -= 1) {
        if (std.mem.eql(u8, haystack[haystack.len - len ..], needle[0..len])) {
            return len;
        }
    }
    return 0;
}

/// Deterministic compact JSON serializer for `std.json.Value`.
pub fn serializeJsonValue(
    out: *std.ArrayList(u8),
    allocator: std.mem.Allocator,
    val: std.json.Value,
) std.mem.Allocator.Error!void {
    switch (val) {
        .null => try out.appendSlice(allocator, "null"),
        .bool => |b| try out.appendSlice(allocator, if (b) "true" else "false"),
        .integer => |n| {
            var buf: [32]u8 = undefined;
            const s = std.fmt.bufPrint(&buf, "{d}", .{n}) catch unreachable;
            try out.appendSlice(allocator, s);
        },
        .float => |f| {
            if (!std.math.isFinite(f)) {
                try out.appendSlice(allocator, "null");
            } else {
                var buf: [64]u8 = undefined;
                const s = std.fmt.bufPrint(&buf, "{d}", .{f}) catch unreachable;
                try out.appendSlice(allocator, s);
            }
        },
        .number_string => |s| try out.appendSlice(allocator, s),
        .string => |s| try template.appendJsonQuotedString(out, allocator, s),
        .array => |arr| {
            try out.append(allocator, '[');
            for (arr.items, 0..) |item, i| {
                if (i > 0) try out.append(allocator, ',');
                try serializeJsonValue(out, allocator, item);
            }
            try out.append(allocator, ']');
        },
        .object => |obj| {
            try out.append(allocator, '{');
            var it = obj.iterator();
            var i: usize = 0;
            while (it.next()) |kv| : (i += 1) {
                if (i > 0) try out.append(allocator, ',');
                try template.appendJsonQuotedString(out, allocator, kv.key_ptr.*);
                try out.append(allocator, ':');
                try serializeJsonValue(out, allocator, kv.value_ptr.*);
            }
            try out.append(allocator, '}');
        },
    }
}
