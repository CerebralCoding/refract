const std = @import("std");
const model = @import("../model/mod.zig");

pub const MAX_IMAGE_DECODED_BYTES: usize = 16 * 1024 * 1024;

pub const TemplateError = error{
    InvalidRole,
    UnsupportedImageUri,
    InvalidBase64Image,
    ImageTooLarge,
} || std.mem.Allocator.Error;

pub const Role = enum {
    system,
    user,
    assistant,
    tool,

    pub fn parse(text: []const u8) TemplateError!Role {
        if (std.mem.eql(u8, text, "system")) return .system;
        if (std.mem.eql(u8, text, "user")) return .user;
        if (std.mem.eql(u8, text, "assistant")) return .assistant;
        if (std.mem.eql(u8, text, "tool")) return .tool;
        return error.InvalidRole;
    }

    pub fn name(self: Role) []const u8 {
        return switch (self) {
            .system => "system",
            .user => "user",
            .assistant => "assistant",
            .tool => "tool",
        };
    }
};

pub const ContentPart = union(enum) {
    text: []const u8,
    image_url: []const u8,
};

pub const ToolCall = struct {
    id: []const u8 = "",
    name: []const u8,
    arguments: []const u8 = "{}",
};

pub const ChatMessage = struct {
    role: Role,
    content: []const u8 = "",
    parts: []const ContentPart = &.{},
    tool_calls: []const ToolCall = &.{},
    tool_call_id: ?[]const u8 = null,
    name: ?[]const u8 = null,
};

pub const ToolDefinition = struct {
    name: []const u8,
    description: []const u8 = "",
    parameters_json: []const u8 = "{}",
};

pub const ToolChoice = union(enum) {
    auto,
    none,
    required,
    function: []const u8,
};

pub const ResponseFormat = enum {
    text,
    json_object,
};

/// Special token IDs detected dynamically from any Refract `Tokenizer` (`BpeTokenizer`,
/// `TableTokenizer`, or `ByteTokenizer`). Tags absent as single tokens return `null`
/// and seamlessly fall back to multi-token BPE encoding/decoding.
pub const SpecialTokenIds = struct {
    im_start: ?u32 = null,
    im_end: ?u32 = null,
    endoftext: ?u32 = null,
    eot_id: ?u32 = null,
    tool_call_open: ?u32 = null,
    tool_call_close: ?u32 = null,
    eos: ?u32 = null,

    pub fn detect(tok: *const model.Tokenizer) SpecialTokenIds {
        return .{
            .im_start = tok.lookupTokenId("<|im_start|>"),
            .im_end = tok.lookupTokenId("<|im_end|>"),
            .endoftext = tok.lookupTokenId("<|endoftext|>"),
            .eot_id = tok.lookupTokenId("<|eot_id|>"),
            .tool_call_open = tok.lookupTokenId("<tool_call>"),
            .tool_call_close = tok.lookupTokenId("</tool_call>"),
            .eos = tok.eosId(),
        };
    }

    /// Preferred turn-ending stop token ID for ChatML/Instruct models.
    pub fn primaryStopTokenId(self: SpecialTokenIds) ?u32 {
        return self.im_end orelse self.eot_id orelse self.eos orelse self.endoftext;
    }

    pub fn isStopTokenId(self: SpecialTokenIds, id: u32) bool {
        if (self.im_end) |s| if (id == s) return true;
        if (self.eot_id) |s| if (id == s) return true;
        if (self.endoftext) |s| if (id == s) return true;
        if (self.eos) |s| if (id == s) return true;
        return false;
    }
};

pub const FormattedPrompt = struct {
    text: []u8,
    image_data_uris: [][]u8,

    pub fn deinit(self: *FormattedPrompt, allocator: std.mem.Allocator) void {
        allocator.free(self.text);
        for (self.image_data_uris) |uri| allocator.free(uri);
        allocator.free(self.image_data_uris);
        self.text = &.{};
        self.image_data_uris = &.{};
    }
};

/// Appends `s` escaped as a JSON string literal (including surrounding double quotes).
pub fn appendJsonQuotedString(
    out: *std.ArrayList(u8),
    allocator: std.mem.Allocator,
    s: []const u8,
) std.mem.Allocator.Error!void {
    try out.append(allocator, '"');
    for (s) |b| {
        switch (b) {
            '"' => try out.appendSlice(allocator, "\\\""),
            '\\' => try out.appendSlice(allocator, "\\\\"),
            '\x08' => try out.appendSlice(allocator, "\\b"),
            '\x0c' => try out.appendSlice(allocator, "\\f"),
            '\n' => try out.appendSlice(allocator, "\\n"),
            '\r' => try out.appendSlice(allocator, "\\r"),
            '\t' => try out.appendSlice(allocator, "\\t"),
            0x00...0x07, 0x0b, 0x0e...0x1f => {
                var esc: [6]u8 = undefined;
                const hex = "0123456789abcdef";
                esc[0] = '\\';
                esc[1] = 'u';
                esc[2] = '0';
                esc[3] = '0';
                esc[4] = hex[(b >> 4) & 0x0f];
                esc[5] = hex[b & 0x0f];
                try out.appendSlice(allocator, &esc);
            },
            else => try out.append(allocator, b),
        }
    }
    try out.append(allocator, '"');
}

fn appendToolPromptBlock(
    out: *std.ArrayList(u8),
    allocator: std.mem.Allocator,
    tools: []const ToolDefinition,
) std.mem.Allocator.Error!void {
    if (tools.len == 0) return;

    try out.appendSlice(allocator, "You have access to the following tools:\n");
    for (tools) |tool| {
        try out.appendSlice(allocator, "{\"type\":\"function\",\"function\":{\"name\":");
        try appendJsonQuotedString(out, allocator, tool.name);
        try out.appendSlice(allocator, ",\"description\":");
        try appendJsonQuotedString(out, allocator, tool.description);
        try out.appendSlice(allocator, ",\"parameters\":");
        const params = std.mem.trim(u8, tool.parameters_json, " \t\r\n");
        try out.appendSlice(allocator, if (params.len > 0) params else "{}");
        try out.appendSlice(allocator, "}}\n");
    }
    try out.appendSlice(
        allocator,
        "To call a tool, reply with a JSON object inside XML tags:\n" ++
            "<tool_call>\n" ++
            "{\"name\": \"<function_name>\", \"arguments\": {<arguments>}}\n" ++
            "</tool_call>",
    );
}

/// Formats OpenAI-compatible chat messages + optional tools into ChatML / SmolLM2-Instruct /
/// SmolLM3-Instruct format (`<|im_start|>role\n...<|im_end|>\n`) and extracts any base64
/// `image_url` data URIs in encounter order for multimodal vision prefill.
/// Keeps the system + tool schema prefix byte-identical across `tool_choice` transitions
/// (`required` -> `auto` / `none`) to maximize coarse prefix-cache hits in multi-turn tool loops.
pub fn formatChatPrompt(
    allocator: std.mem.Allocator,
    messages: []const ChatMessage,
    tools: []const ToolDefinition,
    tool_choice: ToolChoice,
    add_generation_prompt: bool,
) TemplateError!FormattedPrompt {
    _ = tool_choice;
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);

    var images: std.ArrayList([]u8) = .empty;
    errdefer {
        for (images.items) |uri| allocator.free(uri);
        images.deinit(allocator);
    }

    const inject_tools = tools.len > 0;
    var start_idx: usize = 0;

    // Merge leading system message(s) with injected tool definitions into a single system block.
    if (messages.len > 0 and messages[0].role == .system) {
        try out.appendSlice(allocator, "<|im_start|>system\n");
        var first_sys = true;
        while (start_idx < messages.len and messages[start_idx].role == .system) : (start_idx += 1) {
            const msg = messages[start_idx];
            if (!first_sys) try out.append(allocator, '\n');
            first_sys = false;
            try out.appendSlice(allocator, msg.content);
            for (msg.parts) |part| {
                if (part == .text) try out.appendSlice(allocator, part.text);
            }
        }
        if (inject_tools) {
            try out.appendSlice(allocator, "\n\n");
            try appendToolPromptBlock(&out, allocator, tools);
        }
        try out.appendSlice(allocator, "<|im_end|>\n");
    } else if (inject_tools) {
        try out.appendSlice(allocator, "<|im_start|>system\n");
        try appendToolPromptBlock(&out, allocator, tools);
        try out.appendSlice(allocator, "<|im_end|>\n");
    }

    for (messages[start_idx..]) |msg| {
        try out.appendSlice(allocator, "<|im_start|>");
        try out.appendSlice(allocator, msg.role.name());
        try out.append(allocator, '\n');

        switch (msg.role) {
            .system => {
                try out.appendSlice(allocator, msg.content);
                for (msg.parts) |part| {
                    if (part == .text) try out.appendSlice(allocator, part.text);
                }
            },
            .user => {
                if (msg.parts.len > 0) {
                    var wrote_text = false;
                    for (msg.parts) |part| {
                        switch (part) {
                            .text => |t| {
                                if (wrote_text and t.len > 0) try out.append(allocator, '\n');
                                try out.appendSlice(allocator, t);
                                if (t.len > 0) wrote_text = true;
                            },
                            .image_url => |uri| {
                                const dup = try allocator.dupe(u8, uri);
                                errdefer allocator.free(dup);
                                try images.append(allocator, dup);
                            },
                        }
                    }
                } else {
                    try out.appendSlice(allocator, msg.content);
                }
            },
            .assistant => {
                var wrote_any = false;
                if (msg.content.len > 0) {
                    try out.appendSlice(allocator, msg.content);
                    wrote_any = true;
                }
                for (msg.parts) |part| {
                    if (part == .text and part.text.len > 0) {
                        if (wrote_any) try out.append(allocator, '\n');
                        try out.appendSlice(allocator, part.text);
                        wrote_any = true;
                    }
                }
                for (msg.tool_calls) |tc| {
                    if (wrote_any) try out.append(allocator, '\n');
                    try out.appendSlice(allocator, "<tool_call>\n{\"name\": ");
                    try appendJsonQuotedString(&out, allocator, tc.name);
                    try out.appendSlice(allocator, ", \"arguments\": ");
                    const args = std.mem.trim(u8, tc.arguments, " \t\r\n");
                    if (args.len > 0 and (args[0] == '{' or args[0] == '[')) {
                        try out.appendSlice(allocator, args);
                    } else if (args.len > 0) {
                        try appendJsonQuotedString(&out, allocator, args);
                    } else {
                        try out.appendSlice(allocator, "{}");
                    }
                    try out.appendSlice(allocator, "}\n</tool_call>");
                    wrote_any = true;
                }
            },
            .tool => {
                try out.appendSlice(allocator, "<tool_response>\n");
                if (msg.parts.len > 0) {
                    for (msg.parts) |part| {
                        if (part == .text) try out.appendSlice(allocator, part.text);
                    }
                } else {
                    try out.appendSlice(allocator, msg.content);
                }
                try out.appendSlice(allocator, "\n</tool_response>");
            },
        }

        try out.appendSlice(allocator, "<|im_end|>\n");
    }

    if (add_generation_prompt) {
        try out.appendSlice(allocator, "<|im_start|>assistant\n");
    }

    return .{
        .text = try out.toOwnedSlice(allocator),
        .image_data_uris = try images.toOwnedSlice(allocator),
    };
}

fn containsAsciiIgnoreCase(haystack: []const u8, needle: []const u8) bool {
    if (needle.len == 0) return true;
    if (haystack.len < needle.len) return false;
    var i: usize = 0;
    while (i + needle.len <= haystack.len) : (i += 1) {
        if (std.ascii.eqlIgnoreCase(haystack[i .. i + needle.len], needle)) return true;
    }
    return false;
}

/// Decodes an OpenAI `image_url` base64 data URI (`data:image/png;base64,...`,
/// `data:image/jpeg;base64,...`, etc.) strictly in memory. Rejects external URLs
/// (`http://`, `https://`, `file://`) to keep the local server strictly offline.
pub fn decodeBase64DataUri(allocator: std.mem.Allocator, data_uri: []const u8) TemplateError![]u8 {
    const trimmed = std.mem.trim(u8, data_uri, " \t\r\n");
    if (trimmed.len < 20) return error.UnsupportedImageUri;
    if (!std.ascii.startsWithIgnoreCase(trimmed, "data:image/")) {
        return error.UnsupportedImageUri;
    }
    const comma_idx = std.mem.indexOfScalar(u8, trimmed, ',') orelse return error.UnsupportedImageUri;
    const header = trimmed[0..comma_idx];
    if (!containsAsciiIgnoreCase(header, ";base64")) {
        return error.UnsupportedImageUri;
    }

    const raw_b64 = trimmed[comma_idx + 1 ..];
    if (raw_b64.len == 0) return error.InvalidBase64Image;

    // Strip any embedded ASCII whitespace before decoding.
    var clean: std.ArrayList(u8) = .empty;
    defer clean.deinit(allocator);
    try clean.ensureTotalCapacity(allocator, raw_b64.len);
    for (raw_b64) |ch| {
        if (ch == ' ' or ch == '\t' or ch == '\r' or ch == '\n') continue;
        clean.appendAssumeCapacity(ch);
    }
    if (clean.items.len == 0) return error.InvalidBase64Image;

    const decoder = std.base64.standard.Decoder;
    const decoded_len = decoder.calcSizeForSlice(clean.items) catch return error.InvalidBase64Image;
    if (decoded_len == 0) return error.InvalidBase64Image;
    if (decoded_len > MAX_IMAGE_DECODED_BYTES) return error.ImageTooLarge;

    const decoded = try allocator.alloc(u8, decoded_len);
    errdefer allocator.free(decoded);
    decoder.decode(decoded, clean.items) catch return error.InvalidBase64Image;
    return decoded;
}
