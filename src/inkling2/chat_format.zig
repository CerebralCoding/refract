const std = @import("std");
const model = @import("../model/mod.zig");
const template = @import("../serve/template.zig");

pub const MSG_USER = "<|message_user|>";
pub const MSG_MODEL = "<|message_model|>";
pub const MSG_SYSTEM = "<|message_system|>";
pub const MSG_TOOL = "<|message_tool|>";
pub const CONTENT_TEXT = "<|content_text|>";
pub const CONTENT_THINKING = "<|content_thinking|>";
pub const CONTENT_IMAGE = "<|content_image|>";
pub const CONTENT_XML = "<|content_xml|>";
pub const CONTENT_TOOL_JSON = "<|content_invoke_tool_json|>";
pub const IMAGE_TOKEN_STR = "<|unused_200054|>";
pub const END_MESSAGE = "<|end_message|>";
pub const END_SAMPLING = "<|content_model_end_sampling|>";

pub const FormatOptions = struct {
    reasoning_effort: ?[]const u8 = "low",
    tools: []const template.ToolDefinition = &.{},
};

fn resolveEffortNumber(raw: ?[]const u8) []const u8 {
    const eff = raw orelse "0.9";
    const trimmed = std.mem.trim(u8, eff, " \t\r\n");
    if (std.mem.eql(u8, trimmed, "none")) return "0";
    if (std.mem.eql(u8, trimmed, "minimal")) return "0.1";
    if (std.mem.eql(u8, trimmed, "low")) return "0.2";
    if (std.mem.eql(u8, trimmed, "medium")) return "0.7";
    if (std.mem.eql(u8, trimmed, "high")) return "0.9";
    if (std.mem.eql(u8, trimmed, "xhigh") or std.mem.eql(u8, trimmed, "max")) return "0.99";
    return trimmed;
}

fn appendJsonString(allocator: std.mem.Allocator, out: *std.ArrayList(u8), s: []const u8) !void {
    try out.append(allocator, '"');
    for (s) |ch| {
        switch (ch) {
            '"' => try out.appendSlice(allocator, "\\\""),
            '\\' => try out.appendSlice(allocator, "\\\\"),
            '\n' => try out.appendSlice(allocator, "\\n"),
            '\r' => try out.appendSlice(allocator, "\\r"),
            '\t' => try out.appendSlice(allocator, "\\t"),
            0x00...0x08, 0x0b, 0x0c, 0x0e...0x1f => {
                var buf: [6]u8 = undefined;
                const esc = std.fmt.bufPrint(&buf, "\\u{x:0>4}", .{ch}) catch unreachable;
                try out.appendSlice(allocator, esc);
            },
            else => try out.append(allocator, ch),
        }
    }
    try out.append(allocator, '"');
}

fn lessThanAscii(_: void, a: []const u8, b: []const u8) bool {
    return std.mem.order(u8, a, b) == .lt;
}

fn appendCanonicalJsonValue(
    allocator: std.mem.Allocator,
    out: *std.ArrayList(u8),
    val: std.json.Value,
    sort_keys: bool,
    sort_nested: bool,
) !void {
    switch (val) {
        .null => try out.appendSlice(allocator, "null"),
        .bool => |b| try out.appendSlice(allocator, if (b) "true" else "false"),
        .integer => |n| {
            var buf: [32]u8 = undefined;
            const s = std.fmt.bufPrint(&buf, "{d}", .{n}) catch unreachable;
            try out.appendSlice(allocator, s);
        },
        .float => |f| {
            const s = try std.json.Stringify.valueAlloc(allocator, f, .{});
            defer allocator.free(s);
            try out.appendSlice(allocator, s);
        },
        .number_string => |ns| try out.appendSlice(allocator, ns),
        .string => |s| try appendJsonString(allocator, out, s),
        .array => |arr| {
            try out.append(allocator, '[');
            for (arr.items, 0..) |item, idx| {
                if (idx > 0) try out.append(allocator, ',');
                try appendCanonicalJsonValue(allocator, out, item, sort_nested, sort_nested);
            }
            try out.append(allocator, ']');
        },
        .object => |obj| {
            try out.append(allocator, '{');
            if (sort_keys and obj.count() > 1) {
                const keys = try allocator.alloc([]const u8, obj.count());
                defer allocator.free(keys);
                var ki: usize = 0;
                var it = obj.iterator();
                while (it.next()) |entry| {
                    keys[ki] = entry.key_ptr.*;
                    ki += 1;
                }
                std.mem.sort([]const u8, keys, {}, lessThanAscii);
                for (keys, 0..) |k, idx| {
                    if (idx > 0) try out.append(allocator, ',');
                    try appendJsonString(allocator, out, k);
                    try out.append(allocator, ':');
                    try appendCanonicalJsonValue(allocator, out, obj.get(k).?, sort_nested, sort_nested);
                }
            } else {
                var idx: usize = 0;
                var it = obj.iterator();
                while (it.next()) |entry| : (idx += 1) {
                    if (idx > 0) try out.append(allocator, ',');
                    try appendJsonString(allocator, out, entry.key_ptr.*);
                    try out.append(allocator, ':');
                    try appendCanonicalJsonValue(allocator, out, entry.value_ptr.*, sort_nested, sort_nested);
                }
            }
            try out.append(allocator, '}');
        },
    }
}

fn appendCanonicalJsonObjectSlice(
    allocator: std.mem.Allocator,
    out: *std.ArrayList(u8),
    raw_json: []const u8,
    sort_top_keys: bool,
    sort_nested_keys: bool,
) !void {
    if (raw_json.len == 0) {
        try out.appendSlice(allocator, "{}");
        return;
    }
    var parsed = std.json.parseFromSlice(std.json.Value, allocator, raw_json, .{}) catch {
        try out.appendSlice(allocator, raw_json);
        return;
    };
    defer parsed.deinit();
    try appendCanonicalJsonValue(allocator, out, parsed.value, sort_top_keys, sort_nested_keys);
}

fn resolveMessageHeaderName(
    messages: []const template.ChatMessage,
    msg: template.ChatMessage,
) ?[]const u8 {
    switch (msg.role) {
        .tool => {
            if (msg.name) |nm| if (nm.len > 0) return nm;
            if (msg.tool_call_id) |tid| {
                if (tid.len > 0) {
                    for (messages) |prev| {
                        if (prev.role != .assistant) continue;
                        for (prev.tool_calls) |tc| {
                            if (tc.id.len > 0 and std.mem.eql(u8, tc.id, tid) and tc.name.len > 0) {
                                return tc.name;
                            }
                        }
                    }
                }
            }
            return null;
        },
        .assistant => {
            if (msg.name) |nm| if (nm.len > 0) return nm;
            return null;
        },
        .user, .system => return null,
    }
}

/// Renders messages directly into Inkling-2-Mini's native structured chat format
/// matching `chat_template.jinja`. Returns owned UTF-8 prompt string.
pub fn formatMessages(
    allocator: std.mem.Allocator,
    messages: []const template.ChatMessage,
    opts: FormatOptions,
) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);

    if (opts.tools.len > 0) {
        try out.appendSlice(allocator, MSG_SYSTEM ++ "tool_declare" ++ CONTENT_XML ++ "[");
        for (opts.tools, 0..) |tool, ti| {
            if (ti > 0) try out.append(allocator, ',');
            try out.appendSlice(allocator, "{\"description\":");
            try appendJsonString(allocator, &out, tool.description);
            try out.appendSlice(allocator, ",\"name\":");
            try appendJsonString(allocator, &out, tool.name);
            try out.appendSlice(allocator, ",\"parameters\":");
            try appendCanonicalJsonObjectSlice(allocator, &out, tool.parameters_json, true, true);
            try out.appendSlice(allocator, ",\"type\":\"function\"}");
        }
        try out.appendSlice(allocator, "]" ++ END_MESSAGE);
    }

    var effort_emitted = false;
    const eff_num = resolveEffortNumber(opts.reasoning_effort);

    for (messages) |msg| {
        if (!effort_emitted and msg.role != .system) {
            try out.appendSlice(allocator, MSG_SYSTEM ++ CONTENT_TEXT ++ "Thinking effort level: ");
            try out.appendSlice(allocator, eff_num);
            try out.appendSlice(allocator, END_MESSAGE);
            effort_emitted = true;
        }

        const rtok = switch (msg.role) {
            .user => MSG_USER,
            .assistant => MSG_MODEL,
            .system => MSG_SYSTEM,
            .tool => MSG_TOOL,
        };
        const header_name = resolveMessageHeaderName(messages, msg);

        if (msg.role == .assistant) {
            if (msg.reasoning_content) |rc| {
                if (rc.len > 0) {
                    try out.appendSlice(allocator, rtok);
                    if (header_name) |nm| try out.appendSlice(allocator, nm);
                    try out.appendSlice(allocator, CONTENT_THINKING);
                    try out.appendSlice(allocator, rc);
                    try out.appendSlice(allocator, END_MESSAGE);
                }
            }
        }

        if (msg.parts.len > 0) {
            for (msg.parts) |part| {
                switch (part) {
                    .text => |t| {
                        try out.appendSlice(allocator, rtok);
                        if (header_name) |nm| try out.appendSlice(allocator, nm);
                        try out.appendSlice(allocator, CONTENT_TEXT);
                        try out.appendSlice(allocator, t);
                        try out.appendSlice(allocator, END_MESSAGE);
                    },
                    .image_url => {
                        try out.appendSlice(allocator, rtok);
                        if (header_name) |nm| try out.appendSlice(allocator, nm);
                        try out.appendSlice(allocator, CONTENT_IMAGE ++ IMAGE_TOKEN_STR ++ END_MESSAGE);
                    },
                }
            }
        } else if (msg.content.len > 0 or msg.role != .assistant or (msg.tool_calls.len == 0 and msg.reasoning_content == null)) {
            try out.appendSlice(allocator, rtok);
            if (header_name) |nm| try out.appendSlice(allocator, nm);
            try out.appendSlice(allocator, CONTENT_TEXT);
            try out.appendSlice(allocator, msg.content);
            try out.appendSlice(allocator, END_MESSAGE);
        }

        if (msg.role == .assistant) {
            for (msg.tool_calls) |tc| {
                try out.appendSlice(allocator, MSG_MODEL);
                try out.appendSlice(allocator, tc.name);
                try out.appendSlice(allocator, CONTENT_TOOL_JSON ++ "{\"name\":");
                try appendJsonString(allocator, &out, tc.name);
                try out.appendSlice(allocator, ",\"args\":");
                try appendCanonicalJsonObjectSlice(allocator, &out, tc.arguments, true, false);
                try out.appendSlice(allocator, "}" ++ END_MESSAGE);
            }
            try out.appendSlice(allocator, END_SAMPLING);
        }
    }

    if (!effort_emitted) {
        try out.appendSlice(allocator, MSG_SYSTEM ++ CONTENT_TEXT ++ "Thinking effort level: ");
        try out.appendSlice(allocator, eff_num);
        try out.appendSlice(allocator, END_MESSAGE);
    }

    return out.toOwnedSlice(allocator);
}

/// Tokenizes a formatted prompt and expands each single `image_token_id` occurrence
/// into `image_token_counts[i]` copies so `Inkling2Session.prefill()` splices all ViT embeddings in-place.
pub fn encodeWithImageExpansion(
    allocator: std.mem.Allocator,
    tok: *const model.Tokenizer,
    prompt_text: []const u8,
    image_token_id: u32,
    image_token_counts: []const usize,
) ![]u32 {
    const raw = try tok.encode(allocator, prompt_text);
    if (image_token_counts.len == 0) return raw;
    defer allocator.free(raw);

    var expanded: std.ArrayList(u32) = .empty;
    errdefer expanded.deinit(allocator);

    var img_idx: usize = 0;
    for (raw) |id| {
        if (id == image_token_id and img_idx < image_token_counts.len) {
            const count = image_token_counts[img_idx];
            img_idx += 1;
            try expanded.appendNTimes(allocator, image_token_id, count);
        } else {
            try expanded.append(allocator, id);
        }
    }
    return expanded.toOwnedSlice(allocator);
}

pub const ParsedToolCall = struct {
    name: []u8,
    arguments: []u8,

    pub fn deinit(self: *ParsedToolCall, allocator: std.mem.Allocator) void {
        allocator.free(self.name);
        allocator.free(self.arguments);
    }
};

pub const ParsedInklingOutput = struct {
    content: []u8,
    reasoning_content: []u8,
    tool_calls: []ParsedToolCall,

    pub fn deinit(self: *ParsedInklingOutput, allocator: std.mem.Allocator) void {
        allocator.free(self.content);
        allocator.free(self.reasoning_content);
        for (self.tool_calls) |*tc| tc.deinit(allocator);
        allocator.free(self.tool_calls);
    }
};

/// Parses Inkling-2-Mini structured assistant output (`<|message_model|><|content_thinking|>...`,
/// `<|content_text|>...`, `<|content_invoke_tool_json|>...`, `<|end_message|>`).
pub fn parseAssistantOutput(allocator: std.mem.Allocator, raw: []const u8) !ParsedInklingOutput {
    var content: std.ArrayList(u8) = .empty;
    errdefer content.deinit(allocator);
    var reasoning: std.ArrayList(u8) = .empty;
    errdefer reasoning.deinit(allocator);
    var tools: std.ArrayList(ParsedToolCall) = .empty;
    errdefer {
        for (tools.items) |*tc| tc.deinit(allocator);
        tools.deinit(allocator);
    }

    // If no Inkling-2 control tags exist, treat entire raw output as plain content.
    if (std.mem.indexOf(u8, raw, "<|content_") == null and std.mem.indexOf(u8, raw, MSG_MODEL) == null) {
        try content.appendSlice(allocator, raw);
        return .{
            .content = try content.toOwnedSlice(allocator),
            .reasoning_content = try reasoning.toOwnedSlice(allocator),
            .tool_calls = try tools.toOwnedSlice(allocator),
        };
    }

    var cursor: usize = 0;
    while (cursor < raw.len) {
        const tag_pos = std.mem.indexOfPos(u8, raw, cursor, "<|content_") orelse break;
        const tag_end = std.mem.indexOfPos(u8, raw, tag_pos, "|>") orelse break;
        const tag = raw[tag_pos .. tag_end + 2];
        const body_start = tag_end + 2;
        const body_end = std.mem.indexOfPos(u8, raw, body_start, END_MESSAGE) orelse
            std.mem.indexOfPos(u8, raw, body_start, END_SAMPLING) orelse raw.len;
        const body = raw[body_start..body_end];

        if (std.mem.eql(u8, tag, CONTENT_THINKING)) {
            try reasoning.appendSlice(allocator, body);
        } else if (std.mem.eql(u8, tag, CONTENT_TEXT)) {
            try content.appendSlice(allocator, body);
        } else if (std.mem.eql(u8, tag, CONTENT_TOOL_JSON)) {
            if (std.json.parseFromSlice(std.json.Value, allocator, body, .{})) |parsed| {
                defer parsed.deinit();
                if (parsed.value == .object) {
                    const name_val = parsed.value.object.get("name");
                    const args_val = parsed.value.object.get("args") orelse parsed.value.object.get("arguments");
                    if (name_val != null and name_val.? == .string) {
                        const args_str = if (args_val) |av|
                            try std.json.Stringify.valueAlloc(allocator, av, .{})
                        else
                            try allocator.dupe(u8, "{}");
                        errdefer allocator.free(args_str);
                        const name_copy = try allocator.dupe(u8, name_val.?.string);
                        errdefer allocator.free(name_copy);
                        try tools.append(allocator, .{ .name = name_copy, .arguments = args_str });
                    }
                }
            } else |_| {}
        }

        if (body_end == raw.len) break;
        cursor = body_end + END_MESSAGE.len;
    }

    return .{
        .content = try content.toOwnedSlice(allocator),
        .reasoning_content = try reasoning.toOwnedSlice(allocator),
        .tool_calls = try tools.toOwnedSlice(allocator),
    };
}
