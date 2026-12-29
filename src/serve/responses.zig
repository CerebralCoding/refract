const std = @import("std");
const Io = std.Io;
const http = std.http;
const generation = @import("../generation/mod.zig");
const template = @import("template.zig");
const tool_parser = @import("tool_parser.zig");

pub const RESPONSE_STORE_CAPACITY: usize = 64;
pub const DEFAULT_MAX_OUTPUT_TOKENS: usize = 256;
pub const MAX_ALLOWED_MAX_OUTPUT_TOKENS: usize = 131_072;
const MAX_STORED_MESSAGES_PER_RESPONSE: usize = 128;

pub const ParsedToolEcho = struct {
    name: []const u8,
    description: ?[]const u8 = null,
    parameters_json: []const u8 = "{}",
    strict: ?bool = null,
};

pub const EchoToolChoice = union(enum) {
    auto,
    none,
    required,
    function: []const u8,

    pub fn toTemplateToolChoice(self: EchoToolChoice) template.ToolChoice {
        return switch (self) {
            .auto => .auto,
            .none => .none,
            .required => .required,
            .function => |name| .{ .function = name },
        };
    }
};

pub const TextFormat = union(enum) {
    text,
    json_object,
    json_schema: struct {
        raw_json: []const u8,
        object: std.json.ObjectMap,
        name: ?[]const u8 = null,
    },

    pub fn typeName(self: TextFormat) []const u8 {
        return switch (self) {
            .text => "text",
            .json_object => "json_object",
            .json_schema => "json_schema",
        };
    }
};

pub const ParsedResponsesRequest = struct {
    messages: []template.ChatMessage,
    image_uris: [][]const u8,
    tool_defs: []template.ToolDefinition,
    tool_echoes: []ParsedToolEcho,
    tool_choice: EchoToolChoice = .auto,
    parallel_tool_calls: bool = true,
    instructions: ?[]const u8 = null,
    previous_response_id: ?[]const u8 = null,
    prompt_cache_key: ?[]const u8 = null,
    store: bool = true,
    stream: bool = false,
    max_output_tokens: usize = DEFAULT_MAX_OUTPUT_TOKENS,
    explicit_max_output_tokens: ?usize = null,
    sampling: generation.SamplingConfig = .{ .mode = .greedy },
    stop_sequences: []const []const u8 = &.{},
    stop_token_ids: []const u32 = &.{},
    ignore_eos: bool = false,
    min_tokens: usize = 0,
    enable_thinking: ?bool = null,
    reasoning_effort: ?[]const u8 = null,
    requested_reasoning_effort: ?[]const u8 = null,
    text_format: TextFormat = .text,
    strict_determinism: bool = false,
};

pub const ResponsesParseError = error{
    MissingInput,
    InvalidInput,
    InvalidInstructions,
    InvalidRole,
    InvalidMaxOutputTokens,
    InvalidToolChoice,
    InvalidTools,
    InvalidStore,
    InvalidBackground,
    BackgroundUnsupported,
    InvalidTextFormat,
    InvalidPreviousResponseId,
    InvalidParallelToolCalls,
    InvalidTemperature,
    InvalidTopP,
    InvalidTopK,
    InvalidMinP,
    InvalidRepetitionPenalty,
    InvalidPresencePenalty,
    InvalidFrequencyPenalty,
    InvalidStop,
    InvalidStopTokenIds,
    InvalidMinTokens,
    InvalidIgnoreEos,
    InvalidStream,
} || std.mem.Allocator.Error;

pub const StoredToolCall = struct {
    id: []u8,
    name: []u8,
    arguments: []u8,
};

pub const StoredMessage = struct {
    role: template.Role,
    content: []u8,
    reasoning_content: ?[]u8 = null,
    tool_call_id: ?[]u8 = null,
    name: ?[]u8 = null,
    tool_calls: []StoredToolCall = &.{},

    fn deinit(self: *StoredMessage, allocator: std.mem.Allocator) void {
        if (self.content.len > 0) allocator.free(self.content);
        if (self.reasoning_content) |r| allocator.free(r);
        if (self.tool_call_id) |id| allocator.free(id);
        if (self.name) |n| allocator.free(n);
        for (self.tool_calls) |*tc| {
            if (tc.id.len > 0) allocator.free(tc.id);
            allocator.free(tc.name);
            allocator.free(tc.arguments);
        }
        if (self.tool_calls.len > 0) allocator.free(self.tool_calls);
    }
};

/// Thread-safe 64-entry LRU store of completed `/v1/responses` conversations for
/// `previous_response_id` multi-turn chaining.
pub const ResponseStore = struct {
    const Entry = struct {
        valid: bool = false,
        id: []u8 = &.{},
        messages: []StoredMessage = &.{},
        last_used: u64 = 0,

        fn deinit(self: *Entry, allocator: std.mem.Allocator) void {
            if (!self.valid) return;
            if (self.id.len > 0) allocator.free(self.id);
            for (self.messages) |*m| m.deinit(allocator);
            if (self.messages.len > 0) allocator.free(self.messages);
            self.* = .{};
        }
    };

    allocator: std.mem.Allocator,
    mutex: Io.Mutex = .init,
    entries: [RESPONSE_STORE_CAPACITY]Entry = @splat(.{}),
    clock: u64 = 0,

    pub fn init(allocator: std.mem.Allocator) ResponseStore {
        return .{ .allocator = allocator };
    }

    pub fn deinit(self: *ResponseStore) void {
        for (&self.entries) |*e| e.deinit(self.allocator);
    }

    /// Looks up `response_id` and clones its stored history into `aa`.
    pub fn lookup(self: *ResponseStore, io: Io, aa: std.mem.Allocator, response_id: []const u8) !?[]template.ChatMessage {
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);

        for (&self.entries) |*e| {
            if (e.valid and std.mem.eql(u8, e.id, response_id)) {
                self.clock +%= 1;
                e.last_used = self.clock;
                const out = try aa.alloc(template.ChatMessage, e.messages.len);
                for (e.messages, 0..) |m, i| {
                    var tcs: []template.ToolCall = &.{};
                    if (m.tool_calls.len > 0) {
                        const dst_tcs = try aa.alloc(template.ToolCall, m.tool_calls.len);
                        for (m.tool_calls, 0..) |tc, ti| {
                            dst_tcs[ti] = .{
                                .id = try aa.dupe(u8, tc.id),
                                .name = try aa.dupe(u8, tc.name),
                                .arguments = try aa.dupe(u8, tc.arguments),
                            };
                        }
                        tcs = dst_tcs;
                    }
                    out[i] = .{
                        .role = m.role,
                        .content = try aa.dupe(u8, m.content),
                        .reasoning_content = if (m.reasoning_content) |r| try aa.dupe(u8, r) else null,
                        .tool_call_id = if (m.tool_call_id) |id| try aa.dupe(u8, id) else null,
                        .name = if (m.name) |n| try aa.dupe(u8, n) else null,
                        .tool_calls = tcs,
                    };
                }
                return out;
            }
        }
        return null;
    }

    /// Saves `history` + the assistant response turn under `response_id`.
    pub fn put(
        self: *ResponseStore,
        io: Io,
        response_id: []const u8,
        history: []const template.ChatMessage,
        assistant_content: []const u8,
        assistant_reasoning: []const u8,
        assistant_tool_calls: []const template.ToolCall,
    ) !void {
        const total = @min(history.len + 1, MAX_STORED_MESSAGES_PER_RESPONSE);
        const start_idx = if (history.len + 1 > MAX_STORED_MESSAGES_PER_RESPONSE)
            (history.len + 1) - MAX_STORED_MESSAGES_PER_RESPONSE
        else
            0;

        const owned_msgs = try self.allocator.alloc(StoredMessage, total);
        var built: usize = 0;
        errdefer {
            for (owned_msgs[0..built]) |*m| m.deinit(self.allocator);
            self.allocator.free(owned_msgs);
        }

        for (history[start_idx..]) |m| {
            owned_msgs[built] = try cloneMessage(self.allocator, m);
            built += 1;
        }
        owned_msgs[built] = try cloneMessage(self.allocator, .{
            .role = .assistant,
            .content = assistant_content,
            .reasoning_content = if (assistant_reasoning.len > 0) assistant_reasoning else null,
            .tool_calls = assistant_tool_calls,
        });
        built += 1;

        const owned_id = try self.allocator.dupe(u8, response_id);
        errdefer self.allocator.free(owned_id);

        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);

        var victim: usize = 0;
        var oldest: u64 = std.math.maxInt(u64);
        for (&self.entries, 0..) |*e, idx| {
            if (!e.valid or std.mem.eql(u8, e.id, response_id)) {
                victim = idx;
                break;
            }
            if (e.last_used < oldest) {
                oldest = e.last_used;
                victim = idx;
            }
        }
        self.entries[victim].deinit(self.allocator);
        self.clock +%= 1;
        self.entries[victim] = .{
            .valid = true,
            .id = owned_id,
            .messages = owned_msgs,
            .last_used = self.clock,
        };
    }

    fn cloneMessage(allocator: std.mem.Allocator, m: template.ChatMessage) !StoredMessage {
        var text_buf: std.ArrayList(u8) = .empty;
        errdefer text_buf.deinit(allocator);
        if (m.parts.len > 0) {
            for (m.parts) |p| switch (p) {
                .text => |t| {
                    if (text_buf.items.len > 0 and t.len > 0) try text_buf.append(allocator, '\n');
                    try text_buf.appendSlice(allocator, t);
                },
                .image_url => {},
            };
        } else if (m.content.len > 0) {
            try text_buf.appendSlice(allocator, m.content);
        }
        const content = try text_buf.toOwnedSlice(allocator);
        errdefer if (content.len > 0) allocator.free(content);

        const rc = if (m.reasoning_content) |r| (if (r.len > 0) try allocator.dupe(u8, r) else null) else null;
        errdefer if (rc) |r| allocator.free(r);

        const tcid = if (m.tool_call_id) |id| (if (id.len > 0) try allocator.dupe(u8, id) else null) else null;
        errdefer if (tcid) |id| allocator.free(id);

        const nm = if (m.name) |n| (if (n.len > 0) try allocator.dupe(u8, n) else null) else null;
        errdefer if (nm) |n| allocator.free(n);

        var tcs: []StoredToolCall = &.{};
        if (m.tool_calls.len > 0) {
            const dst = try allocator.alloc(StoredToolCall, m.tool_calls.len);
            var n_tc: usize = 0;
            errdefer {
                for (dst[0..n_tc]) |tc| {
                    if (tc.id.len > 0) allocator.free(tc.id);
                    allocator.free(tc.name);
                    allocator.free(tc.arguments);
                }
                allocator.free(dst);
            }
            for (m.tool_calls) |tc| {
                const cid: []u8 = if (tc.id.len > 0) try allocator.dupe(u8, tc.id) else &.{};
                errdefer if (cid.len > 0) allocator.free(cid);
                const cname = try allocator.dupe(u8, tc.name);
                errdefer allocator.free(cname);
                const cargs = try allocator.dupe(u8, tc.arguments);
                dst[n_tc] = .{ .id = cid, .name = cname, .arguments = cargs };
                n_tc += 1;
            }
            tcs = dst;
        }

        return .{
            .role = m.role,
            .content = content,
            .reasoning_content = rc,
            .tool_call_id = tcid,
            .name = nm,
            .tool_calls = tcs,
        };
    }
};

fn appendFmt(allocator: std.mem.Allocator, out: *std.ArrayList(u8), comptime fmt: []const u8, args: anytype) !void {
    var stack_buf: [512]u8 = undefined;
    if (std.fmt.bufPrint(&stack_buf, fmt, args)) |s| {
        try out.appendSlice(allocator, s);
        return;
    } else |_| {}
    const s = try std.fmt.allocPrint(allocator, fmt, args);
    defer allocator.free(s);
    try out.appendSlice(allocator, s);
}

fn writeJsonString(allocator: std.mem.Allocator, out: *std.ArrayList(u8), s: []const u8) !void {
    return template.appendJsonQuotedString(out, allocator, s);
}

/// Writes one immediately-flushed HTTP/1.1 chunk (`<hex>\r\n<payload>\r\n`) to `bw`.
pub fn writeHttpChunk(bw: *http.BodyWriter, payload: []const u8) !void {
    if (payload.len == 0 or bw.isEliding()) return;
    if (bw.writer.end == 0) {
        const ready_for_chunk = switch (bw.state) {
            .chunk_len => |len| len == 0,
            else => false,
        };
        if (ready_for_chunk and payload.len <= std.math.maxInt(u32)) {
            const out = bw.http_protocol_output;
            var hdr_buf: [20]u8 = undefined;
            const hdr = std.fmt.bufPrint(&hdr_buf, "{x}\r\n", .{payload.len}) catch unreachable;
            var vecs = [3][]const u8{ hdr, payload, "\r\n" };
            try out.writeVecAll(&vecs);
            try out.flush();
            bw.state = .{ .chunk_len = 0 };
            return;
        }
    }
    try bw.writer.writeAll(payload);
    try bw.writer.flush();
    switch (bw.state) {
        .chunk_len => |len| if (len == 2) {
            try bw.http_protocol_output.writeAll("\r\n");
            bw.state = .{ .chunk_len = 0 };
        },
        else => {},
    }
    try bw.flush();
}

fn parseJsonFloat(val: std.json.Value) ?f32 {
    return switch (val) {
        .float => |f| @floatCast(f),
        .integer => |i| @floatFromInt(i),
        else => null,
    };
}

fn parseSampling(obj: std.json.ObjectMap) ResponsesParseError!struct {
    sampling: generation.SamplingConfig,
    strict_determinism: bool,
} {
    var temp: f32 = 0.0;
    var temp_set = false;
    if (obj.get("temperature")) |tv| {
        if (tv != .null) {
            temp = parseJsonFloat(tv) orelse return error.InvalidTemperature;
            if (!std.math.isFinite(temp) or temp < 0.0) return error.InvalidTemperature;
            temp_set = true;
        }
    }

    var top_p: ?f32 = null;
    if (obj.get("top_p")) |pv| {
        if (pv != .null) {
            const p = parseJsonFloat(pv) orelse return error.InvalidTopP;
            if (!std.math.isFinite(p) or p <= 0.0 or p > 1.0) return error.InvalidTopP;
            top_p = p;
        }
    }

    var top_k: ?usize = null;
    if (obj.get("top_k")) |kv| {
        if (kv != .null) {
            if (kv != .integer or kv.integer < 0) return error.InvalidTopK;
            if (kv.integer > 0) top_k = @intCast(kv.integer);
        }
    }

    var min_p: f32 = 0.0;
    if (obj.get("min_p")) |mpv| {
        if (mpv != .null) {
            min_p = parseJsonFloat(mpv) orelse return error.InvalidMinP;
            if (!std.math.isFinite(min_p) or min_p < 0.0 or min_p > 1.0) return error.InvalidMinP;
        }
    }

    var repetition_penalty: f32 = 1.0;
    const rp_opt = blk: {
        if (obj.get("repetition_penalty")) |v| if (v != .null) break :blk v;
        break :blk obj.get("repeat_penalty");
    };
    if (rp_opt) |rpv| {
        if (rpv != .null) {
            repetition_penalty = parseJsonFloat(rpv) orelse return error.InvalidRepetitionPenalty;
            if (!std.math.isFinite(repetition_penalty) or repetition_penalty <= 0.0) return error.InvalidRepetitionPenalty;
        }
    }

    var presence_penalty: f32 = 0.0;
    if (obj.get("presence_penalty")) |ppv| {
        if (ppv != .null) {
            presence_penalty = parseJsonFloat(ppv) orelse return error.InvalidPresencePenalty;
            if (!std.math.isFinite(presence_penalty) or presence_penalty < -2.0 or presence_penalty > 2.0) return error.InvalidPresencePenalty;
        }
    }

    var frequency_penalty: f32 = 0.0;
    if (obj.get("frequency_penalty")) |fpv| {
        if (fpv != .null) {
            frequency_penalty = parseJsonFloat(fpv) orelse return error.InvalidFrequencyPenalty;
            if (!std.math.isFinite(frequency_penalty) or frequency_penalty < -2.0 or frequency_penalty > 2.0) return error.InvalidFrequencyPenalty;
        }
    }

    var seed: u64 = 0;
    var has_seed = false;
    if (obj.get("seed")) |sv| {
        if (sv == .integer) {
            seed = @bitCast(@as(i64, sv.integer));
            has_seed = true;
        }
    }

    const greedy_clamped = (top_k != null and top_k.? == 1) or (top_p != null and top_p.? <= 1e-5);
    const explicit_greedy = temp_set and temp == 0.0;
    const use_stochastic = !explicit_greedy and !greedy_clamped and
        ((temp_set and temp > 0.0) or (top_k != null) or (top_p != null and top_p.? < 1.0) or (min_p > 0.0));

    const cfg: generation.SamplingConfig = if (!use_stochastic) .{
        .mode = .greedy,
        .seed = seed,
        .top_k = top_k,
        .top_p = top_p orelse 1.0,
        .min_p = min_p,
        .repetition_penalty = repetition_penalty,
        .presence_penalty = presence_penalty,
        .frequency_penalty = frequency_penalty,
    } else .{
        .mode = .stochastic,
        .seed = seed,
        .temperature = if (temp > 0.0) temp else 1.0,
        .top_k = top_k,
        .top_p = top_p orelse 1.0,
        .min_p = min_p,
        .repetition_penalty = repetition_penalty,
        .presence_penalty = presence_penalty,
        .frequency_penalty = frequency_penalty,
    };

    cfg.validate() catch |err| return switch (err) {
        error.InvalidTemperature => error.InvalidTemperature,
        error.InvalidTopK => error.InvalidTopK,
        error.InvalidTopP => error.InvalidTopP,
        error.InvalidMinP => error.InvalidMinP,
        error.InvalidRepetitionPenalty => error.InvalidRepetitionPenalty,
        error.InvalidPresencePenalty => error.InvalidPresencePenalty,
        error.InvalidFrequencyPenalty => error.InvalidFrequencyPenalty,
        else => error.InvalidTemperature,
    };

    return .{
        .sampling = cfg,
        .strict_determinism = greedy_clamped or has_seed,
    };
}

fn parseStopSequences(aa: std.mem.Allocator, obj: std.json.ObjectMap) ResponsesParseError![]const []const u8 {
    const sv = obj.get("stop") orelse return &.{};
    switch (sv) {
        .null => return &.{},
        .string => |s| {
            if (s.len == 0) return &.{};
            const out = try aa.alloc([]const u8, 1);
            out[0] = s;
            return out;
        },
        .array => |arr| {
            var list: std.ArrayList([]const u8) = .empty;
            for (arr.items) |item| {
                if (item != .string) return error.InvalidStop;
                if (item.string.len > 0) try list.append(aa, item.string);
            }
            return list.toOwnedSlice(aa);
        },
        else => return error.InvalidStop,
    }
}

fn parseStopTokenIds(aa: std.mem.Allocator, obj: std.json.ObjectMap) ResponsesParseError![]const u32 {
    const sv = obj.get("stop_token_ids") orelse return &.{};
    switch (sv) {
        .null => return &.{},
        .array => |arr| {
            var list: std.ArrayList(u32) = .empty;
            for (arr.items) |item| {
                if (item != .integer or item.integer < 0 or item.integer > std.math.maxInt(u32)) {
                    return error.InvalidStopTokenIds;
                }
                try list.append(aa, @intCast(item.integer));
            }
            return list.toOwnedSlice(aa);
        },
        else => return error.InvalidStopTokenIds,
    }
}

fn normalizeEffortString(aa: std.mem.Allocator, val: std.json.Value) !?[]const u8 {
    switch (val) {
        .string => |s| {
            const trimmed = std.mem.trim(u8, s, " \t\r\n");
            if (trimmed.len == 0) return null;
            if (std.ascii.eqlIgnoreCase(trimmed, "off") or std.ascii.eqlIgnoreCase(trimmed, "disabled")) {
                return "none";
            }
            return trimmed;
        },
        .integer => |i| {
            if (i <= 0) return "none";
            return try std.fmt.allocPrint(aa, "{d}", .{i});
        },
        .float => |f| {
            if (f <= 0.0) return "none";
            return try std.fmt.allocPrint(aa, "{d:.2}", .{f});
        },
        else => return null,
    }
}

fn enabledEffortOrDefault(default_effort: ?[]const u8) ?[]const u8 {
    if (default_effort) |de| {
        if (!std.mem.eql(u8, de, "none") and !std.mem.eql(u8, de, "off") and !std.mem.eql(u8, de, "0")) return de;
    }
    return "medium";
}

fn resolveReasoningOptions(
    aa: std.mem.Allocator,
    root: std.json.ObjectMap,
    default_effort: ?[]const u8,
) !struct { enable_thinking: ?bool, effort: ?[]const u8 } {
    var enable_thinking: ?bool = null;
    if (root.get("enable_thinking")) |et| {
        if (et == .bool) enable_thinking = et.bool;
    }
    if (enable_thinking == null) {
        if (root.get("chat_template_kwargs")) |kw| {
            if (kw == .object) {
                if (kw.object.get("enable_thinking")) |et| {
                    if (et == .bool) enable_thinking = et.bool;
                }
            }
        }
    }

    var effort: ?[]const u8 = null;
    if (root.get("reasoning_effort")) |rv| {
        effort = try normalizeEffortString(aa, rv);
    }
    if (effort == null) {
        if (root.get("reasoning")) |ro| {
            if (ro == .object) {
                if (ro.object.get("effort")) |ev| {
                    effort = try normalizeEffortString(aa, ev);
                }
            }
        }
    }
    if (effort == null) {
        if (root.get("chat_template_kwargs")) |kw| {
            if (kw == .object) {
                if (kw.object.get("reasoning_effort")) |rv| {
                    effort = try normalizeEffortString(aa, rv);
                }
            }
        }
    }
    if (effort == null) {
        if (enable_thinking) |et| {
            effort = if (et) enabledEffortOrDefault(default_effort) else "none";
        }
    }
    if (effort == null) {
        if (root.get("thinking")) |th| {
            if (th == .object) {
                if (th.object.get("type")) |tv| {
                    if (tv == .string) {
                        if (std.ascii.eqlIgnoreCase(tv.string, "disabled")) {
                            effort = "none";
                            if (enable_thinking == null) enable_thinking = false;
                        } else if (std.ascii.eqlIgnoreCase(tv.string, "enabled")) {
                            effort = enabledEffortOrDefault(default_effort);
                            if (enable_thinking == null) enable_thinking = true;
                        }
                    }
                }
            }
        }
    }
    if (effort == null) effort = default_effort;
    if (enable_thinking == null) {
        if (effort) |eff| {
            if (std.mem.eql(u8, eff, "none") or std.mem.eql(u8, eff, "0")) {
                enable_thinking = false;
            }
        }
    }

    return .{ .enable_thinking = enable_thinking, .effort = effort };
}

fn normalizeSchemaReasoningEffort(raw: ?[]const u8) ?[]const u8 {
    const s = raw orelse return null;
    if (std.mem.eql(u8, s, "none") or std.mem.eql(u8, s, "off") or std.mem.eql(u8, s, "0")) return "none";
    if (std.mem.eql(u8, s, "low") or std.mem.eql(u8, s, "minimal")) return "low";
    if (std.mem.eql(u8, s, "medium")) return "medium";
    if (std.mem.eql(u8, s, "high")) return "high";
    if (std.mem.eql(u8, s, "xhigh") or std.mem.eql(u8, s, "max")) return "xhigh";
    return null;
}

fn extractToolCallOutputText(aa: std.mem.Allocator, val: std.json.Value) ![]const u8 {
    switch (val) {
        .string => |s| return s,
        .array => |arr| {
            var buf: std.ArrayList(u8) = .empty;
            for (arr.items) |item| {
                if (item == .string) {
                    try buf.appendSlice(aa, item.string);
                } else if (item == .object) {
                    if (item.object.get("text")) |tv| {
                        if (tv == .string) try buf.appendSlice(aa, tv.string);
                    }
                }
            }
            return try buf.toOwnedSlice(aa);
        },
        else => {
            var buf: std.ArrayList(u8) = .empty;
            try tool_parser.serializeJsonValue(&buf, aa, val);
            return try buf.toOwnedSlice(aa);
        },
    }
}

pub fn parseResponsesRequest(
    aa: std.mem.Allocator,
    root: std.json.ObjectMap,
    default_reasoning_effort: ?[]const u8,
    prior_history: ?[]const template.ChatMessage,
) ResponsesParseError!ParsedResponsesRequest {
    if (root.get("background")) |bv| {
        switch (bv) {
            .bool => |b| if (b) return error.BackgroundUnsupported,
            .null => {},
            else => return error.InvalidBackground,
        }
    }

    const store = blk: {
        const sv = root.get("store") orelse break :blk true;
        break :blk switch (sv) {
            .bool => |b| b,
            .null => true,
            else => return error.InvalidStore,
        };
    };

    const parallel_tool_calls = blk: {
        const pv = root.get("parallel_tool_calls") orelse break :blk true;
        break :blk switch (pv) {
            .bool => |b| b,
            .null => true,
            else => return error.InvalidParallelToolCalls,
        };
    };

    const instructions: ?[]const u8 = blk: {
        const iv = root.get("instructions") orelse break :blk null;
        break :blk switch (iv) {
            .string => |s| if (s.len > 0) s else null,
            .null => null,
            else => return error.InvalidInstructions,
        };
    };

    const previous_response_id: ?[]const u8 = blk: {
        const pv = root.get("previous_response_id") orelse break :blk null;
        break :blk switch (pv) {
            .string => |s| if (s.len > 0) s else null,
            .null => null,
            else => return error.InvalidPreviousResponseId,
        };
    };

    const prompt_cache_key: ?[]const u8 = blk: {
        const pv = root.get("prompt_cache_key") orelse break :blk null;
        break :blk switch (pv) {
            .string => |s| if (s.len > 0) s else null,
            else => null,
        };
    };

    const explicit_max: ?usize = blk: {
        if (root.get("max_output_tokens")) |v| {
            if (v != .null) {
                if (v != .integer or v.integer <= 0 or v.integer > MAX_ALLOWED_MAX_OUTPUT_TOKENS) return error.InvalidMaxOutputTokens;
                break :blk @intCast(v.integer);
            }
        }
        if (root.get("max_tokens")) |v| {
            if (v != .null) {
                if (v != .integer or v.integer <= 0 or v.integer > MAX_ALLOWED_MAX_OUTPUT_TOKENS) return error.InvalidMaxOutputTokens;
                break :blk @intCast(v.integer);
            }
        }
        break :blk null;
    };

    const samp = try parseSampling(root);

    const ignore_eos = blk: {
        const v = root.get("ignore_eos") orelse break :blk false;
        break :blk switch (v) {
            .bool => |b| b,
            .null => false,
            else => return error.InvalidIgnoreEos,
        };
    };

    const min_tokens: usize = blk: {
        const v = root.get("min_tokens") orelse break :blk 0;
        break :blk switch (v) {
            .integer => |i| if (i >= 0 and i <= MAX_ALLOWED_MAX_OUTPUT_TOKENS) @intCast(i) else return error.InvalidMinTokens,
            .null => 0,
            else => return error.InvalidMinTokens,
        };
    };

    const stream = blk: {
        const sv = root.get("stream") orelse break :blk false;
        break :blk switch (sv) {
            .bool => |b| b,
            .null => false,
            else => return error.InvalidStream,
        };
    };

    const stop_sequences = try parseStopSequences(aa, root);
    const stop_token_ids = try parseStopTokenIds(aa, root);
    const reasoning = try resolveReasoningOptions(aa, root, default_reasoning_effort);
    const requested_reasoning_effort: ?[]const u8 = blk: {
        if (root.get("reasoning")) |ro| {
            if (ro == .object) {
                if (ro.object.get("effort")) |ev| {
                    if (ev == .string) break :blk normalizeSchemaReasoningEffort(ev.string);
                }
            }
        }
        break :blk normalizeSchemaReasoningEffort(reasoning.effort);
    };

    var text_format: TextFormat = .text;
    if (root.get("text")) |tv| {
        if (tv != .null) {
            if (tv != .object) return error.InvalidTextFormat;
            if (tv.object.get("format")) |fv| {
                if (fv != .null) {
                    if (fv != .object) return error.InvalidTextFormat;
                    if (fv.object.get("type")) |ft| {
                        if (ft != .string) return error.InvalidTextFormat;
                        if (std.mem.eql(u8, ft.string, "text")) {
                            text_format = .text;
                        } else if (std.mem.eql(u8, ft.string, "json_object")) {
                            text_format = .json_object;
                        } else if (std.mem.eql(u8, ft.string, "json_schema")) {
                            const schema_v = fv.object.get("schema") orelse return error.InvalidTextFormat;
                            if (schema_v != .object) return error.InvalidTextFormat;
                            var sbuf: std.ArrayList(u8) = .empty;
                            try tool_parser.serializeJsonValue(&sbuf, aa, schema_v);
                            const name_opt: ?[]const u8 = if (fv.object.get("name")) |nv|
                                (if (nv == .string) nv.string else null)
                            else
                                null;
                            text_format = .{ .json_schema = .{
                                .raw_json = try sbuf.toOwnedSlice(aa),
                                .object = schema_v.object,
                                .name = name_opt,
                            } };
                        } else {
                            return error.InvalidTextFormat;
                        }
                    }
                }
            }
        }
    }

    const input_val = root.get("input") orelse return error.MissingInput;

    var messages: std.ArrayList(template.ChatMessage) = .empty;
    var image_uris: std.ArrayList([]const u8) = .empty;

    if (instructions) |inst| {
        try messages.append(aa, .{ .role = .system, .content = inst });
    }
    if (prior_history) |hist| {
        for (hist) |hm| {
            if (instructions != null and hm.role == .system) continue;
            try messages.append(aa, hm);
        }
    }

    switch (input_val) {
        .string => |s| {
            try messages.append(aa, .{ .role = .user, .content = s });
        },
        .array => |arr| {
            if (arr.items.len == 0) return error.InvalidInput;
            for (arr.items) |item| {
                if (item == .string) {
                    try messages.append(aa, .{ .role = .user, .content = item.string });
                    continue;
                }
                if (item != .object) return error.InvalidInput;
                const obj = item.object;
                const item_type = if (obj.get("type")) |tv| (if (tv == .string) tv.string else "") else "";

                if (std.mem.eql(u8, item_type, "function_call")) {
                    const name_v = obj.get("name") orelse return error.InvalidInput;
                    if (name_v != .string or name_v.string.len == 0) return error.InvalidInput;
                    const call_id = blk: {
                        if (obj.get("call_id")) |v| if (v == .string and v.string.len > 0) break :blk v.string;
                        if (obj.get("id")) |v| if (v == .string and v.string.len > 0) break :blk v.string;
                        break :blk "";
                    };
                    const args_str: []const u8 = if (obj.get("arguments")) |av| switch (av) {
                        .string => |s| if (s.len > 0) s else "{}",
                        .object => blk: {
                            var abuf: std.ArrayList(u8) = .empty;
                            try tool_parser.serializeJsonValue(&abuf, aa, av);
                            break :blk try abuf.toOwnedSlice(aa);
                        },
                        else => "{}",
                    } else "{}";
                    const tcs = try aa.alloc(template.ToolCall, 1);
                    tcs[0] = .{ .id = call_id, .name = name_v.string, .arguments = args_str };
                    if (messages.items.len > 0 and messages.items[messages.items.len - 1].role == .assistant and
                        messages.items[messages.items.len - 1].tool_calls.len > 0)
                    {
                        const prev = &messages.items[messages.items.len - 1];
                        const merged = try aa.alloc(template.ToolCall, prev.tool_calls.len + 1);
                        @memcpy(merged[0..prev.tool_calls.len], prev.tool_calls);
                        merged[prev.tool_calls.len] = tcs[0];
                        prev.tool_calls = merged;
                    } else {
                        try messages.append(aa, .{ .role = .assistant, .tool_calls = tcs });
                    }
                    continue;
                }

                if (std.mem.eql(u8, item_type, "function_call_output")) {
                    const call_id_v = obj.get("call_id") orelse return error.InvalidInput;
                    if (call_id_v != .string) return error.InvalidInput;
                    const out_v = obj.get("output") orelse return error.InvalidInput;
                    const out_text = try extractToolCallOutputText(aa, out_v);
                    var tool_name: ?[]const u8 = null;
                    outer: for (messages.items) |prev| {
                        if (prev.role == .assistant) {
                            for (prev.tool_calls) |tc| {
                                if (tc.id.len > 0 and std.mem.eql(u8, tc.id, call_id_v.string)) {
                                    tool_name = tc.name;
                                    break :outer;
                                }
                            }
                        }
                    }
                    try messages.append(aa, .{
                        .role = .tool,
                        .content = out_text,
                        .tool_call_id = call_id_v.string,
                        .name = tool_name,
                    });
                    continue;
                }

                if (std.mem.eql(u8, item_type, "reasoning")) {
                    var rbuf: std.ArrayList(u8) = .empty;
                    if (obj.get("summary")) |sv| {
                        if (sv == .array) {
                            for (sv.array.items) |sp| {
                                if (sp == .object) {
                                    if (sp.object.get("text")) |tv| {
                                        if (tv == .string) try rbuf.appendSlice(aa, tv.string);
                                    }
                                }
                            }
                        }
                    }
                    if (rbuf.items.len == 0) {
                        if (obj.get("content")) |cv| {
                            if (cv == .array) {
                                for (cv.array.items) |cp| {
                                    if (cp == .object) {
                                        if (cp.object.get("text")) |tv| {
                                            if (tv == .string) try rbuf.appendSlice(aa, tv.string);
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if (rbuf.items.len > 0) {
                        try messages.append(aa, .{
                            .role = .assistant,
                            .reasoning_content = try rbuf.toOwnedSlice(aa),
                        });
                    }
                    continue;
                }

                const role_v = obj.get("role") orelse return error.InvalidInput;
                if (role_v != .string) return error.InvalidRole;
                const role = template.Role.parse(role_v.string) catch return error.InvalidRole;
                var cm = template.ChatMessage{ .role = role };

                if (obj.get("content")) |cv| {
                    switch (cv) {
                        .string => |s| cm.content = s,
                        .null => cm.content = "",
                        .array => |parts_arr| {
                            var parts: std.ArrayList(template.ContentPart) = .empty;
                            for (parts_arr.items) |pv| {
                                if (pv == .string) {
                                    try parts.append(aa, .{ .text = pv.string });
                                    continue;
                                }
                                if (pv != .object) continue;
                                const pt = if (pv.object.get("type")) |t| (if (t == .string) t.string else "") else "";
                                if (std.mem.eql(u8, pt, "input_text") or std.mem.eql(u8, pt, "output_text") or std.mem.eql(u8, pt, "text") or pt.len == 0) {
                                    if (pv.object.get("text")) |tv| {
                                        if (tv == .string) try parts.append(aa, .{ .text = tv.string });
                                    }
                                } else if (std.mem.eql(u8, pt, "input_image") or std.mem.eql(u8, pt, "image_url") or std.mem.eql(u8, pt, "image")) {
                                    var url: ?[]const u8 = null;
                                    if (pv.object.get("image_url")) |iu| {
                                        if (iu == .string) url = iu.string else if (iu == .object) {
                                            if (iu.object.get("url")) |u| if (u == .string) {
                                                url = u.string;
                                            };
                                        }
                                    }
                                    if (url) |u| {
                                        try parts.append(aa, .{ .image_url = u });
                                        try image_uris.append(aa, u);
                                    }
                                }
                            }
                            cm.parts = try parts.toOwnedSlice(aa);
                        },
                        else => return error.InvalidInput,
                    }
                }
                try messages.append(aa, cm);
            }
        },
        else => return error.InvalidInput,
    }

    if (messages.items.len == 0) return error.InvalidInput;

    var tool_choice: EchoToolChoice = .auto;
    if (root.get("tool_choice")) |tc| {
        switch (tc) {
            .null => {},
            .string => |s| {
                if (std.mem.eql(u8, s, "none")) {
                    tool_choice = .none;
                } else if (std.mem.eql(u8, s, "auto")) {
                    tool_choice = .auto;
                } else if (std.mem.eql(u8, s, "required")) {
                    tool_choice = .required;
                } else {
                    return error.InvalidToolChoice;
                }
            },
            .object => |obj| {
                const ty = if (obj.get("type")) |v| (if (v == .string) v.string else "") else "";
                if (std.mem.eql(u8, ty, "function")) {
                    const nm = blk: {
                        if (obj.get("name")) |v| if (v == .string and v.string.len > 0) break :blk v.string;
                        if (obj.get("function")) |fv| {
                            if (fv == .object) {
                                if (fv.object.get("name")) |nv| if (nv == .string and nv.string.len > 0) break :blk nv.string;
                            }
                        }
                        break :blk null;
                    };
                    if (nm) |n| {
                        tool_choice = .{ .function = n };
                    } else {
                        tool_choice = .required;
                    }
                } else if (std.mem.eql(u8, ty, "allowed_tools")) {
                    tool_choice = .auto;
                } else {
                    return error.InvalidToolChoice;
                }
            },
            else => return error.InvalidToolChoice,
        }
    }

    var tool_defs: std.ArrayList(template.ToolDefinition) = .empty;
    var tool_echoes: std.ArrayList(ParsedToolEcho) = .empty;
    if (root.get("tools")) |tv| {
        if (tv != .null) {
            if (tv != .array) return error.InvalidTools;
            for (tv.array.items) |item| {
                if (item != .object) continue;
                const fn_obj = if (item.object.get("function")) |f| (if (f == .object) f.object else item.object) else item.object;
                const name_v = fn_obj.get("name") orelse continue;
                if (name_v != .string or name_v.string.len == 0) continue;
                const desc_opt: ?[]const u8 = if (fn_obj.get("description")) |d| (if (d == .string) d.string else null) else null;
                const params_val = fn_obj.get("parameters");
                const params_json = if (params_val) |p| blk: {
                    if (p != .object) break :blk "{}";
                    var pbuf: std.ArrayList(u8) = .empty;
                    try tool_parser.serializeJsonValue(&pbuf, aa, p);
                    break :blk try pbuf.toOwnedSlice(aa);
                } else "{}";
                const strict_opt: ?bool = if (fn_obj.get("strict")) |s| (if (s == .bool) s.bool else null) else null;
                try tool_echoes.append(aa, .{
                    .name = name_v.string,
                    .description = desc_opt,
                    .parameters_json = params_json,
                    .strict = strict_opt,
                });
                const include_for_model = switch (tool_choice) {
                    .none => false,
                    .function => |target| std.mem.eql(u8, target, name_v.string),
                    .auto, .required => true,
                };
                if (include_for_model) {
                    try tool_defs.append(aa, .{
                        .name = name_v.string,
                        .description = desc_opt orelse "",
                        .parameters_json = params_json,
                        .raw_value = item,
                        .parameters_value = params_val,
                    });
                }
            }
        }
    }

    return .{
        .messages = try messages.toOwnedSlice(aa),
        .image_uris = try image_uris.toOwnedSlice(aa),
        .tool_defs = try tool_defs.toOwnedSlice(aa),
        .tool_echoes = try tool_echoes.toOwnedSlice(aa),
        .tool_choice = tool_choice,
        .parallel_tool_calls = parallel_tool_calls,
        .instructions = instructions,
        .previous_response_id = previous_response_id,
        .prompt_cache_key = prompt_cache_key,
        .store = store,
        .stream = stream,
        .max_output_tokens = explicit_max orelse DEFAULT_MAX_OUTPUT_TOKENS,
        .explicit_max_output_tokens = explicit_max,
        .sampling = samp.sampling,
        .stop_sequences = stop_sequences,
        .stop_token_ids = stop_token_ids,
        .ignore_eos = ignore_eos,
        .min_tokens = min_tokens,
        .enable_thinking = reasoning.enable_thinking,
        .reasoning_effort = reasoning.effort,
        .requested_reasoning_effort = requested_reasoning_effort,
        .text_format = text_format,
        .strict_determinism = samp.strict_determinism,
    };
}

pub const OutputItem = union(enum) {
    reasoning: struct {
        id: []const u8,
        text: []const u8,
    },
    message: struct {
        id: []const u8,
        status: []const u8,
        text: []const u8,
    },
    function_call: struct {
        id: []const u8,
        call_id: []const u8,
        name: []const u8,
        arguments: []const u8,
        status: []const u8,
    },
};

pub const ResponseUsage = struct {
    input_tokens: usize,
    output_tokens: usize,
    cached_tokens: usize,
    reasoning_tokens: usize,
};

pub const ResponseRenderParams = struct {
    req_id: u64,
    created_at: i64,
    completed_at: ?i64,
    status: []const u8,
    incomplete_reason: ?[]const u8,
    model_id: []const u8,
    parsed: *const ParsedResponsesRequest,
    output_items: []const OutputItem,
    output_text: []const u8,
    usage: ?ResponseUsage,
};

pub fn writeOutputItemJson(allocator: std.mem.Allocator, out: *std.ArrayList(u8), item: OutputItem) !void {
    switch (item) {
        .reasoning => |r| {
            try out.appendSlice(allocator, "{\"type\":\"reasoning\",\"id\":");
            try writeJsonString(allocator, out, r.id);
            try out.appendSlice(allocator, ",\"summary\":[{\"type\":\"summary_text\",\"text\":");
            try writeJsonString(allocator, out, r.text);
            try out.appendSlice(allocator, "}]}");
        },
        .message => |m| {
            try out.appendSlice(allocator, "{\"type\":\"message\",\"id\":");
            try writeJsonString(allocator, out, m.id);
            try appendFmt(allocator, out, ",\"status\":\"{s}\",\"role\":\"assistant\",\"content\":[{{\"type\":\"output_text\",\"text\":", .{m.status});
            try writeJsonString(allocator, out, m.text);
            try out.appendSlice(allocator, ",\"annotations\":[]}]}");
        },
        .function_call => |fc| {
            try out.appendSlice(allocator, "{\"type\":\"function_call\",\"id\":");
            try writeJsonString(allocator, out, fc.id);
            try out.appendSlice(allocator, ",\"call_id\":");
            try writeJsonString(allocator, out, fc.call_id);
            try out.appendSlice(allocator, ",\"name\":");
            try writeJsonString(allocator, out, fc.name);
            try out.appendSlice(allocator, ",\"arguments\":");
            try writeJsonString(allocator, out, fc.arguments);
            try appendFmt(allocator, out, ",\"status\":\"{s}\"}}", .{fc.status});
        },
    }
}

pub fn writeResponseObjectJson(allocator: std.mem.Allocator, out: *std.ArrayList(u8), p: ResponseRenderParams) !void {
    try appendFmt(allocator, out, "{{\"id\":\"resp_{d}\",\"object\":\"response\",\"created_at\":{d},\"completed_at\":", .{
        p.req_id,
        p.created_at,
    });
    if (p.completed_at) |cat| {
        try appendFmt(allocator, out, "{d}", .{cat});
    } else {
        try out.appendSlice(allocator, "null");
    }
    try appendFmt(allocator, out, ",\"status\":\"{s}\",\"incomplete_details\":", .{p.status});
    if (p.incomplete_reason) |reason| {
        try out.appendSlice(allocator, "{\"reason\":");
        try writeJsonString(allocator, out, reason);
        try out.append(allocator, '}');
    } else {
        try out.appendSlice(allocator, "null");
    }
    try out.appendSlice(allocator, ",\"model\":");
    try writeJsonString(allocator, out, p.model_id);
    try out.appendSlice(allocator, ",\"previous_response_id\":");
    if (p.parsed.previous_response_id) |prev_id| {
        try writeJsonString(allocator, out, prev_id);
    } else {
        try out.appendSlice(allocator, "null");
    }
    try out.appendSlice(allocator, ",\"instructions\":");
    if (p.parsed.instructions) |inst| {
        try writeJsonString(allocator, out, inst);
    } else {
        try out.appendSlice(allocator, "null");
    }
    try out.appendSlice(allocator, ",\"output\":[");
    for (p.output_items, 0..) |item, i| {
        if (i > 0) try out.append(allocator, ',');
        try writeOutputItemJson(allocator, out, item);
    }
    try out.appendSlice(allocator, "],\"output_text\":");
    try writeJsonString(allocator, out, p.output_text);
    try out.appendSlice(allocator, ",\"error\":null,\"tools\":[");
    for (p.parsed.tool_echoes, 0..) |te, i| {
        if (i > 0) try out.append(allocator, ',');
        try out.appendSlice(allocator, "{\"type\":\"function\",\"name\":");
        try writeJsonString(allocator, out, te.name);
        try out.appendSlice(allocator, ",\"description\":");
        if (te.description) |d| {
            try writeJsonString(allocator, out, d);
        } else {
            try out.appendSlice(allocator, "null");
        }
        try out.appendSlice(allocator, ",\"parameters\":");
        try out.appendSlice(allocator, if (te.parameters_json.len > 0) te.parameters_json else "{}");
        try out.appendSlice(allocator, ",\"strict\":");
        if (te.strict) |st| {
            try out.appendSlice(allocator, if (st) "true" else "false");
        } else {
            try out.appendSlice(allocator, "null");
        }
        try out.append(allocator, '}');
    }
    try out.appendSlice(allocator, "],\"tool_choice\":");
    switch (p.parsed.tool_choice) {
        .auto => try out.appendSlice(allocator, "\"auto\""),
        .none => try out.appendSlice(allocator, "\"none\""),
        .required => try out.appendSlice(allocator, "\"required\""),
        .function => |fname| {
            try out.appendSlice(allocator, "{\"type\":\"function\",\"name\":");
            try writeJsonString(allocator, out, fname);
            try out.append(allocator, '}');
        },
    }
    try appendFmt(
        allocator,
        out,
        ",\"truncation\":\"disabled\",\"parallel_tool_calls\":{},\"text\":{{\"format\":{{\"type\":\"{s}\"}}}},\"top_p\":{d},\"presence_penalty\":{d},\"frequency_penalty\":{d},\"top_logprobs\":0,\"temperature\":{d},\"reasoning\":{{\"effort\":",
        .{
            p.parsed.parallel_tool_calls,
            p.parsed.text_format.typeName(),
            p.parsed.sampling.top_p,
            p.parsed.sampling.presence_penalty,
            p.parsed.sampling.frequency_penalty,
            if (p.parsed.sampling.mode == .greedy) @as(f32, 0.0) else p.parsed.sampling.temperature,
        },
    );
    if (p.parsed.requested_reasoning_effort) |eff| {
        try writeJsonString(allocator, out, eff);
    } else {
        try out.appendSlice(allocator, "null");
    }
    try out.appendSlice(allocator, ",\"summary\":null},\"usage\":");
    if (p.usage) |u| {
        const clamped_cached = @min(u.cached_tokens, u.input_tokens);
        const clamped_reasoning = @min(u.reasoning_tokens, u.output_tokens);
        try appendFmt(
            allocator,
            out,
            "{{\"input_tokens\":{d},\"output_tokens\":{d},\"total_tokens\":{d},\"input_tokens_details\":{{\"cached_tokens\":{d}}},\"output_tokens_details\":{{\"reasoning_tokens\":{d}}}}}",
            .{ u.input_tokens, u.output_tokens, u.input_tokens + u.output_tokens, clamped_cached, clamped_reasoning },
        );
    } else {
        try out.appendSlice(allocator, "null");
    }
    try out.appendSlice(allocator, ",\"max_output_tokens\":");
    if (p.parsed.explicit_max_output_tokens) |mot| {
        try appendFmt(allocator, out, "{d}", .{mot});
    } else {
        try out.appendSlice(allocator, "null");
    }
    try appendFmt(
        allocator,
        out,
        ",\"max_tool_calls\":null,\"store\":{},\"background\":false,\"service_tier\":\"default\",\"metadata\":{{}},\"safety_identifier\":null,\"prompt_cache_key\":",
        .{p.parsed.store},
    );
    if (p.parsed.prompt_cache_key) |pck| {
        try writeJsonString(allocator, out, pck);
    } else {
        try out.appendSlice(allocator, "null");
    }
    try out.append(allocator, '}');
}

/// Backend-agnostic OpenAI Responses API SSE state machine (`POST /v1/responses`).
/// Works seamlessly across all Refract backends (`rfrt`, `q38p`, `qwen4`, `muse`, `inkling2`)
/// via `pushStreamDelta` (from `tool_parser.StreamParser`) or direct `pushReasoningDelta` /
/// `pushContentDelta` / `pushToolCall` calls, coalescing speculative token bursts into single
/// chunked HTTP writes via `beginBatch()` / `endBatch()`.
pub const ResponseStreamState = struct {
    const OwnedItem = union(enum) {
        reasoning: struct { id: []u8, text: []u8 },
        message: struct { id: []u8, status: []const u8, text: []u8 },
        function_call: struct { id: []u8, call_id: []u8, name: []u8, arguments: []u8 },

        fn deinit(self: *OwnedItem, allocator: std.mem.Allocator) void {
            switch (self.*) {
                .reasoning => |r| {
                    allocator.free(r.id);
                    allocator.free(r.text);
                },
                .message => |m| {
                    allocator.free(m.id);
                    allocator.free(m.text);
                },
                .function_call => |fc| {
                    allocator.free(fc.id);
                    allocator.free(fc.call_id);
                    allocator.free(fc.name);
                    allocator.free(fc.arguments);
                },
            }
        }
    };

    allocator: std.mem.Allocator,
    bw: *http.BodyWriter,
    req_id: u64,
    created_at: i64,
    model_id: []const u8,
    parsed: *const ParsedResponsesRequest,
    chunk_buf: std.ArrayList(u8) = .empty,
    seq: usize = 0,
    next_output_index: usize = 0,
    batching: bool = false,
    write_failed: bool = false,
    tool_call_count: usize = 0,

    // Currently open reasoning or message item tracking
    reasoning_open: bool = false,
    reasoning_output_index: usize = 0,
    reasoning_item_id: []u8 = &.{},
    reasoning_buf_text: std.ArrayList(u8) = .empty,

    message_open: bool = false,
    message_output_index: usize = 0,
    message_item_id: []u8 = &.{},
    message_buf_text: std.ArrayList(u8) = .empty,

    // Accumulated full output across entire response (for final response.completed + ResponseStore)
    completed_items: std.ArrayList(OwnedItem) = .empty,
    full_text: std.ArrayList(u8) = .empty,
    full_reasoning: std.ArrayList(u8) = .empty,

    pub fn init(
        allocator: std.mem.Allocator,
        bw: *http.BodyWriter,
        req_id: u64,
        created_at: i64,
        model_id: []const u8,
        parsed: *const ParsedResponsesRequest,
    ) !ResponseStreamState {
        var chunk_buf: std.ArrayList(u8) = .empty;
        try chunk_buf.ensureTotalCapacity(allocator, 4096);
        return .{
            .allocator = allocator,
            .bw = bw,
            .req_id = req_id,
            .created_at = created_at,
            .model_id = model_id,
            .parsed = parsed,
            .chunk_buf = chunk_buf,
        };
    }

    pub fn deinit(self: *ResponseStreamState) void {
        self.chunk_buf.deinit(self.allocator);
        if (self.reasoning_item_id.len > 0) self.allocator.free(self.reasoning_item_id);
        self.reasoning_buf_text.deinit(self.allocator);
        if (self.message_item_id.len > 0) self.allocator.free(self.message_item_id);
        self.message_buf_text.deinit(self.allocator);
        for (self.completed_items.items) |*it| it.deinit(self.allocator);
        self.completed_items.deinit(self.allocator);
        self.full_text.deinit(self.allocator);
        self.full_reasoning.deinit(self.allocator);
    }

    pub fn beginBatch(self: *ResponseStreamState) void {
        self.chunk_buf.clearRetainingCapacity();
        self.batching = true;
    }

    pub fn endBatch(self: *ResponseStreamState) bool {
        self.batching = false;
        if (self.write_failed) return false;
        if (self.chunk_buf.items.len == 0) return true;
        writeHttpChunk(self.bw, self.chunk_buf.items) catch {
            self.write_failed = true;
            return false;
        };
        self.chunk_buf.clearRetainingCapacity();
        return true;
    }

    pub fn writeKeepalive(self: *ResponseStreamState) bool {
        if (self.write_failed) return false;
        writeHttpChunk(self.bw, ": keepalive\n\n") catch {
            self.write_failed = true;
            return false;
        };
        return true;
    }

    fn flushChunkIfImmediate(self: *ResponseStreamState) bool {
        if (self.batching) return true;
        if (self.chunk_buf.items.len == 0) return true;
        writeHttpChunk(self.bw, self.chunk_buf.items) catch {
            self.write_failed = true;
            return false;
        };
        self.chunk_buf.clearRetainingCapacity();
        return true;
    }

    fn nextSeq(self: *ResponseStreamState) usize {
        const s = self.seq;
        self.seq += 1;
        return s;
    }

    /// Emits `response.created` and `response.in_progress` immediately after headers flush.
    pub fn emitOpeningEvents(self: *ResponseStreamState) !void {
        self.chunk_buf.clearRetainingCapacity();
        const empty_items: []const OutputItem = &.{};
        const base = ResponseRenderParams{
            .req_id = self.req_id,
            .created_at = self.created_at,
            .completed_at = null,
            .status = "in_progress",
            .incomplete_reason = null,
            .model_id = self.model_id,
            .parsed = self.parsed,
            .output_items = empty_items,
            .output_text = "",
            .usage = null,
        };

        try appendFmt(self.allocator, &self.chunk_buf, "event: response.created\ndata: {{\"type\":\"response.created\",\"sequence_number\":{d},\"response\":", .{self.nextSeq()});
        try writeResponseObjectJson(self.allocator, &self.chunk_buf, base);
        try self.chunk_buf.appendSlice(self.allocator, "}\n\n");

        try appendFmt(self.allocator, &self.chunk_buf, "event: response.in_progress\ndata: {{\"type\":\"response.in_progress\",\"sequence_number\":{d},\"response\":", .{self.nextSeq()});
        try writeResponseObjectJson(self.allocator, &self.chunk_buf, base);
        try self.chunk_buf.appendSlice(self.allocator, "}\n\n");

        writeHttpChunk(self.bw, self.chunk_buf.items) catch {
            self.write_failed = true;
            return;
        };
        self.chunk_buf.clearRetainingCapacity();
    }

    fn ensureReasoningOpen(self: *ResponseStreamState) bool {
        if (self.reasoning_open) return true;
        if (!self.closeMessageIfOpen("completed")) return false;
        const out_idx = self.next_output_index;
        self.next_output_index += 1;
        const id = std.fmt.allocPrint(self.allocator, "rs_{d}_{d}", .{ self.req_id, out_idx }) catch return false;
        self.reasoning_item_id = id;
        self.reasoning_output_index = out_idx;
        self.reasoning_buf_text.clearRetainingCapacity();
        self.reasoning_open = true;

        appendFmt(
            self.allocator,
            &self.chunk_buf,
            "event: response.output_item.added\ndata: {{\"type\":\"response.output_item.added\",\"sequence_number\":{d},\"output_index\":{d},\"item\":{{\"type\":\"reasoning\",\"id\":\"{s}\",\"summary\":[]}}}}\n\n",
            .{ self.nextSeq(), out_idx, id },
        ) catch return false;
        appendFmt(
            self.allocator,
            &self.chunk_buf,
            "event: response.reasoning_summary_part.added\ndata: {{\"type\":\"response.reasoning_summary_part.added\",\"sequence_number\":{d},\"item_id\":\"{s}\",\"output_index\":{d},\"summary_index\":0,\"part\":{{\"type\":\"summary_text\",\"text\":\"\"}}}}\n\n",
            .{ self.nextSeq(), id, out_idx },
        ) catch return false;
        return true;
    }

    pub fn closeReasoningIfOpen(self: *ResponseStreamState) bool {
        if (!self.reasoning_open) return true;
        const id = self.reasoning_item_id;
        const out_idx = self.reasoning_output_index;
        const text = self.reasoning_buf_text.items;

        appendFmt(
            self.allocator,
            &self.chunk_buf,
            "event: response.reasoning_summary_text.done\ndata: {{\"type\":\"response.reasoning_summary_text.done\",\"sequence_number\":{d},\"item_id\":\"{s}\",\"output_index\":{d},\"summary_index\":0,\"text\":",
            .{ self.nextSeq(), id, out_idx },
        ) catch return false;
        writeJsonString(self.allocator, &self.chunk_buf, text) catch return false;
        self.chunk_buf.appendSlice(self.allocator, "}\n\n") catch return false;

        appendFmt(
            self.allocator,
            &self.chunk_buf,
            "event: response.reasoning_summary_part.done\ndata: {{\"type\":\"response.reasoning_summary_part.done\",\"sequence_number\":{d},\"item_id\":\"{s}\",\"output_index\":{d},\"summary_index\":0,\"part\":{{\"type\":\"summary_text\",\"text\":",
            .{ self.nextSeq(), id, out_idx },
        ) catch return false;
        writeJsonString(self.allocator, &self.chunk_buf, text) catch return false;
        self.chunk_buf.appendSlice(self.allocator, "}}\n\n") catch return false;

        appendFmt(
            self.allocator,
            &self.chunk_buf,
            "event: response.output_item.done\ndata: {{\"type\":\"response.output_item.done\",\"sequence_number\":{d},\"output_index\":{d},\"item\":",
            .{ self.nextSeq(), out_idx },
        ) catch return false;
        writeOutputItemJson(self.allocator, &self.chunk_buf, .{ .reasoning = .{ .id = id, .text = text } }) catch return false;
        self.chunk_buf.appendSlice(self.allocator, "}\n\n") catch return false;

        const text_copy = self.allocator.dupe(u8, text) catch return false;
        self.completed_items.append(self.allocator, .{ .reasoning = .{ .id = id, .text = text_copy } }) catch {
            self.allocator.free(text_copy);
            return false;
        };
        self.reasoning_item_id = &.{};
        self.reasoning_buf_text.clearRetainingCapacity();
        self.reasoning_open = false;
        return self.flushChunkIfImmediate();
    }

    fn ensureMessageOpen(self: *ResponseStreamState) bool {
        if (self.message_open) return true;
        if (!self.closeReasoningIfOpen()) return false;
        const out_idx = self.next_output_index;
        self.next_output_index += 1;
        const id = std.fmt.allocPrint(self.allocator, "msg_{d}_{d}", .{ self.req_id, out_idx }) catch return false;
        self.message_item_id = id;
        self.message_output_index = out_idx;
        self.message_buf_text.clearRetainingCapacity();
        self.message_open = true;

        appendFmt(
            self.allocator,
            &self.chunk_buf,
            "event: response.output_item.added\ndata: {{\"type\":\"response.output_item.added\",\"sequence_number\":{d},\"output_index\":{d},\"item\":{{\"type\":\"message\",\"id\":\"{s}\",\"status\":\"in_progress\",\"role\":\"assistant\",\"content\":[]}}}}\n\n",
            .{ self.nextSeq(), out_idx, id },
        ) catch return false;
        appendFmt(
            self.allocator,
            &self.chunk_buf,
            "event: response.content_part.added\ndata: {{\"type\":\"response.content_part.added\",\"sequence_number\":{d},\"item_id\":\"{s}\",\"output_index\":{d},\"content_index\":0,\"part\":{{\"type\":\"output_text\",\"text\":\"\",\"annotations\":[]}}}}\n\n",
            .{ self.nextSeq(), id, out_idx },
        ) catch return false;
        return true;
    }

    pub fn closeMessageIfOpen(self: *ResponseStreamState, final_status: []const u8) bool {
        if (!self.message_open) return true;
        const id = self.message_item_id;
        const out_idx = self.message_output_index;
        const text = self.message_buf_text.items;

        appendFmt(
            self.allocator,
            &self.chunk_buf,
            "event: response.output_text.done\ndata: {{\"type\":\"response.output_text.done\",\"sequence_number\":{d},\"item_id\":\"{s}\",\"output_index\":{d},\"content_index\":0,\"text\":",
            .{ self.nextSeq(), id, out_idx },
        ) catch return false;
        writeJsonString(self.allocator, &self.chunk_buf, text) catch return false;
        self.chunk_buf.appendSlice(self.allocator, "}\n\n") catch return false;

        appendFmt(
            self.allocator,
            &self.chunk_buf,
            "event: response.content_part.done\ndata: {{\"type\":\"response.content_part.done\",\"sequence_number\":{d},\"item_id\":\"{s}\",\"output_index\":{d},\"content_index\":0,\"part\":{{\"type\":\"output_text\",\"text\":",
            .{ self.nextSeq(), id, out_idx },
        ) catch return false;
        writeJsonString(self.allocator, &self.chunk_buf, text) catch return false;
        self.chunk_buf.appendSlice(self.allocator, ",\"annotations\":[]}}\n\n") catch return false;

        appendFmt(
            self.allocator,
            &self.chunk_buf,
            "event: response.output_item.done\ndata: {{\"type\":\"response.output_item.done\",\"sequence_number\":{d},\"output_index\":{d},\"item\":",
            .{ self.nextSeq(), out_idx },
        ) catch return false;
        writeOutputItemJson(self.allocator, &self.chunk_buf, .{ .message = .{ .id = id, .status = final_status, .text = text } }) catch return false;
        self.chunk_buf.appendSlice(self.allocator, "}\n\n") catch return false;

        const text_copy = self.allocator.dupe(u8, text) catch return false;
        self.completed_items.append(self.allocator, .{ .message = .{ .id = id, .status = final_status, .text = text_copy } }) catch {
            self.allocator.free(text_copy);
            return false;
        };
        self.message_item_id = &.{};
        self.message_buf_text.clearRetainingCapacity();
        self.message_open = false;
        return self.flushChunkIfImmediate();
    }

    pub fn pushReasoningDelta(self: *ResponseStreamState, text: []const u8) bool {
        if (text.len == 0) return true;
        if (self.write_failed) return false;
        if (!self.ensureReasoningOpen()) return false;
        self.reasoning_buf_text.appendSlice(self.allocator, text) catch return false;
        self.full_reasoning.appendSlice(self.allocator, text) catch return false;

        appendFmt(
            self.allocator,
            &self.chunk_buf,
            "event: response.reasoning_summary_text.delta\ndata: {{\"type\":\"response.reasoning_summary_text.delta\",\"sequence_number\":{d},\"item_id\":\"{s}\",\"output_index\":{d},\"summary_index\":0,\"delta\":",
            .{ self.nextSeq(), self.reasoning_item_id, self.reasoning_output_index },
        ) catch return false;
        writeJsonString(self.allocator, &self.chunk_buf, text) catch return false;
        self.chunk_buf.appendSlice(self.allocator, "}\n\n") catch return false;
        return self.flushChunkIfImmediate();
    }

    pub fn pushContentDelta(self: *ResponseStreamState, text: []const u8) bool {
        if (text.len == 0) return true;
        if (self.write_failed) return false;
        if (!self.ensureMessageOpen()) return false;
        self.message_buf_text.appendSlice(self.allocator, text) catch return false;
        self.full_text.appendSlice(self.allocator, text) catch return false;

        appendFmt(
            self.allocator,
            &self.chunk_buf,
            "event: response.output_text.delta\ndata: {{\"type\":\"response.output_text.delta\",\"sequence_number\":{d},\"item_id\":\"{s}\",\"output_index\":{d},\"content_index\":0,\"delta\":",
            .{ self.nextSeq(), self.message_item_id, self.message_output_index },
        ) catch return false;
        writeJsonString(self.allocator, &self.chunk_buf, text) catch return false;
        self.chunk_buf.appendSlice(self.allocator, "}\n\n") catch return false;
        return self.flushChunkIfImmediate();
    }

    fn pushToolCallAlloc(
        self: *ResponseStreamState,
        call_id_opt: ?[]const u8,
        name: []const u8,
        arguments: []const u8,
    ) !bool {
        const tc_idx = self.tool_call_count;
        const out_idx = self.next_output_index;

        const fc_id = try std.fmt.allocPrint(self.allocator, "fc_{d}_{d}", .{ self.req_id, tc_idx });
        errdefer self.allocator.free(fc_id);
        const call_id = if (call_id_opt) |cid|
            (if (cid.len > 0) try self.allocator.dupe(u8, cid) else try std.fmt.allocPrint(self.allocator, "call_{d}_{d}", .{ self.req_id, tc_idx }))
        else
            try std.fmt.allocPrint(self.allocator, "call_{d}_{d}", .{ self.req_id, tc_idx });
        errdefer self.allocator.free(call_id);
        const name_copy = try self.allocator.dupe(u8, name);
        errdefer self.allocator.free(name_copy);
        const args_copy = try self.allocator.dupe(u8, if (arguments.len > 0) arguments else "{}");
        errdefer self.allocator.free(args_copy);

        self.tool_call_count += 1;
        self.next_output_index += 1;

        try appendFmt(
            self.allocator,
            &self.chunk_buf,
            "event: response.output_item.added\ndata: {{\"type\":\"response.output_item.added\",\"sequence_number\":{d},\"output_index\":{d},\"item\":",
            .{ self.nextSeq(), out_idx },
        );
        try writeOutputItemJson(self.allocator, &self.chunk_buf, .{
            .function_call = .{ .id = fc_id, .call_id = call_id, .name = name_copy, .arguments = "", .status = "in_progress" },
        });
        try self.chunk_buf.appendSlice(self.allocator, "}\n\n");

        try appendFmt(
            self.allocator,
            &self.chunk_buf,
            "event: response.function_call_arguments.delta\ndata: {{\"type\":\"response.function_call_arguments.delta\",\"sequence_number\":{d},\"item_id\":\"{s}\",\"output_index\":{d},\"delta\":",
            .{ self.nextSeq(), fc_id, out_idx },
        );
        try writeJsonString(self.allocator, &self.chunk_buf, args_copy);
        try self.chunk_buf.appendSlice(self.allocator, "}\n\n");

        try appendFmt(
            self.allocator,
            &self.chunk_buf,
            "event: response.function_call_arguments.done\ndata: {{\"type\":\"response.function_call_arguments.done\",\"sequence_number\":{d},\"item_id\":\"{s}\",\"output_index\":{d},\"arguments\":",
            .{ self.nextSeq(), fc_id, out_idx },
        );
        try writeJsonString(self.allocator, &self.chunk_buf, args_copy);
        try self.chunk_buf.appendSlice(self.allocator, "}\n\n");

        try appendFmt(
            self.allocator,
            &self.chunk_buf,
            "event: response.output_item.done\ndata: {{\"type\":\"response.output_item.done\",\"sequence_number\":{d},\"output_index\":{d},\"item\":",
            .{ self.nextSeq(), out_idx },
        );
        try writeOutputItemJson(self.allocator, &self.chunk_buf, .{
            .function_call = .{ .id = fc_id, .call_id = call_id, .name = name_copy, .arguments = args_copy, .status = "completed" },
        });
        try self.chunk_buf.appendSlice(self.allocator, "}\n\n");

        try self.completed_items.append(self.allocator, .{
            .function_call = .{
                .id = fc_id,
                .call_id = call_id,
                .name = name_copy,
                .arguments = args_copy,
            },
        });
        return self.flushChunkIfImmediate();
    }

    pub fn pushToolCall(
        self: *ResponseStreamState,
        call_id_opt: ?[]const u8,
        name: []const u8,
        arguments: []const u8,
    ) bool {
        if (name.len == 0) return true;
        if (self.write_failed) return false;
        if (!self.parsed.parallel_tool_calls and self.tool_call_count >= 1) return true;
        if (!self.closeReasoningIfOpen()) return false;
        if (!self.closeMessageIfOpen("completed")) return false;
        return self.pushToolCallAlloc(call_id_opt, name, arguments) catch false;
    }

    /// Feeds a borrowed `tool_parser.StreamDeltaView` directly into the Responses SSE stream.
    pub fn pushStreamDelta(self: *ResponseStreamState, delta: tool_parser.StreamDeltaView) bool {
        if (delta.reasoning_content.len > 0) {
            if (!self.pushReasoningDelta(delta.reasoning_content)) return false;
        }
        if (delta.content.len > 0) {
            if (!self.pushContentDelta(delta.content)) return false;
        }
        for (delta.tool_calls) |tc| {
            if (!self.pushToolCall(tc.id, tc.name, tc.arguments)) return false;
        }
        return !self.write_failed;
    }

    pub fn collectStoredToolCalls(self: *const ResponseStreamState, aa: std.mem.Allocator) ![]template.ToolCall {
        var list: std.ArrayList(template.ToolCall) = .empty;
        for (self.completed_items.items) |it| {
            switch (it) {
                .function_call => |fc| try list.append(aa, .{
                    .id = fc.call_id,
                    .name = fc.name,
                    .arguments = fc.arguments,
                }),
                else => {},
            }
        }
        return list.toOwnedSlice(aa);
    }

    pub fn finish(
        self: *ResponseStreamState,
        is_incomplete: bool,
        completed_at: i64,
        usage: ResponseUsage,
    ) !void {
        if (self.write_failed) return;
        self.chunk_buf.clearRetainingCapacity();
        self.batching = true;
        defer self.batching = false;

        const status_str: []const u8 = if (is_incomplete) "incomplete" else "completed";
        _ = self.closeReasoningIfOpen();
        _ = self.closeMessageIfOpen(status_str);
        if (self.write_failed) return;

        if (self.completed_items.items.len == 0) {
            _ = self.ensureMessageOpen();
            _ = self.closeMessageIfOpen(status_str);
        }

        const view = try self.allocator.alloc(OutputItem, self.completed_items.items.len);
        defer self.allocator.free(view);
        for (self.completed_items.items, 0..) |it, i| {
            view[i] = switch (it) {
                .reasoning => |r| .{ .reasoning = .{ .id = r.id, .text = r.text } },
                .message => |m| .{ .message = .{ .id = m.id, .status = m.status, .text = m.text } },
                .function_call => |fc| .{ .function_call = .{
                    .id = fc.id,
                    .call_id = fc.call_id,
                    .name = fc.name,
                    .arguments = fc.arguments,
                    .status = "completed",
                } },
            };
        }

        const event_type: []const u8 = if (is_incomplete) "response.incomplete" else "response.completed";
        try appendFmt(self.allocator, &self.chunk_buf, "event: {s}\ndata: {{\"type\":\"{s}\",\"sequence_number\":{d},\"response\":", .{
            event_type,
            event_type,
            self.nextSeq(),
        });
        try writeResponseObjectJson(self.allocator, &self.chunk_buf, .{
            .req_id = self.req_id,
            .created_at = self.created_at,
            .completed_at = if (is_incomplete) null else completed_at,
            .status = status_str,
            .incomplete_reason = if (is_incomplete) "max_output_tokens" else null,
            .model_id = self.model_id,
            .parsed = self.parsed,
            .output_items = view,
            .output_text = self.full_text.items,
            .usage = usage,
        });
        try self.chunk_buf.appendSlice(self.allocator, "}\n\n");
        try self.chunk_buf.appendSlice(self.allocator, "data: [DONE]\n\n");

        writeHttpChunk(self.bw, self.chunk_buf.items) catch {
            self.write_failed = true;
            return;
        };
        self.bw.end() catch {
            self.write_failed = true;
            return;
        };
    }
};

// ============================================================================
// Unit Tests
// ============================================================================

test "parseResponsesRequest handles string/array input, images, tools, json_schema, function_call_output, and errors" {
    const allocator = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const aa = arena.allocator();

    // 1. Rich structured input with instructions, image, function_call + output, tools, reasoning, json_schema
    {
        const body =
            \\{
            \\  "model": "inkling-2-mini",
            \\  "instructions": "Be concise.",
            \\  "input": [
            \\    {"role": "user", "content": [
            \\      {"type": "input_text", "text": "What is in this photo?"},
            \\      {"type": "input_image", "image_url": "data:image/png;base64,AA=="}
            \\    ]},
            \\    {"type": "function_call", "call_id": "call_1", "name": "get_weather", "arguments": "{\"city\":\"Paris\"}"},
            \\    {"type": "function_call_output", "call_id": "call_1", "output": "{\"temp\":18}"}
            \\  ],
            \\  "tools": [{"type": "function", "name": "get_weather", "description": "Weather", "parameters": {"type": "object"}}],
            \\  "tool_choice": "auto",
            \\  "parallel_tool_calls": false,
            \\  "max_output_tokens": 64,
            \\  "temperature": 0,
            \\  "reasoning": {"effort": "none"},
            \\  "text": {"format": {"type": "json_schema", "name": "ans", "schema": {"type": "object"}}},
            \\  "store": true
            \\}
        ;
        var parsed_json = try std.json.parseFromSlice(std.json.Value, allocator, body, .{});
        defer parsed_json.deinit();

        const req = try parseResponsesRequest(aa, parsed_json.value.object, "low", null);
        try std.testing.expectEqual(@as(usize, 4), req.messages.len);
        try std.testing.expectEqual(template.Role.system, req.messages[0].role);
        try std.testing.expectEqualStrings("Be concise.", req.messages[0].content);
        try std.testing.expectEqual(@as(usize, 1), req.image_uris.len);
        try std.testing.expectEqual(template.Role.assistant, req.messages[2].role);
        try std.testing.expectEqualStrings("get_weather", req.messages[2].tool_calls[0].name);
        try std.testing.expectEqual(template.Role.tool, req.messages[3].role);
        try std.testing.expectEqualStrings("get_weather", req.messages[3].name.?);
        try std.testing.expectEqual(@as(usize, 64), req.max_output_tokens);
        try std.testing.expect(!req.parallel_tool_calls);
        try std.testing.expectEqualStrings("none", req.reasoning_effort.?);
        try std.testing.expectEqual(@as(?bool, false), req.enable_thinking);
        try std.testing.expectEqual(@as(usize, 1), req.tool_defs.len);
        try std.testing.expectEqualStrings("json_schema", req.text_format.typeName());
    }

    // 2. Malformed input rejected
    {
        var p = try std.json.parseFromSlice(std.json.Value, allocator, "{\"model\":\"m\",\"input\":42}", .{});
        defer p.deinit();
        try std.testing.expectError(error.InvalidInput, parseResponsesRequest(aa, p.value.object, "low", null));
    }

    // 3. Background mode cleanly rejected
    {
        var p = try std.json.parseFromSlice(std.json.Value, allocator, "{\"model\":\"m\",\"input\":\"hi\",\"background\":true}", .{});
        defer p.deinit();
        try std.testing.expectError(error.BackgroundUnsupported, parseResponsesRequest(aa, p.value.object, "low", null));
    }
}

test "ResponseStore chains previous_response_id across turns" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const aa = arena.allocator();

    var store = ResponseStore.init(allocator);
    defer store.deinit();

    const turn1 = [_]template.ChatMessage{
        .{ .role = .user, .content = "My name is Ada." },
    };
    try store.put(io, "resp_1", &turn1, "Nice to meet you, Ada!", "", &.{});

    const loaded = (try store.lookup(io, aa, "resp_1")).?;
    try std.testing.expectEqual(@as(usize, 2), loaded.len);
    try std.testing.expectEqualStrings("My name is Ada.", loaded[0].content);
    try std.testing.expectEqual(template.Role.assistant, loaded[1].role);
    try std.testing.expectEqualStrings("Nice to meet you, Ada!", loaded[1].content);
    try std.testing.expect((try store.lookup(io, aa, "resp_999")) == null);
}

test "ResponseStreamState emits valid ordered Responses SSE events for reasoning, content, tool_call, and completion" {
    const allocator = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const aa = arena.allocator();

    var p = try std.json.parseFromSlice(std.json.Value, allocator, "{\"model\":\"m\",\"input\":\"hi\",\"stream\":true}", .{});
    defer p.deinit();
    const parsed_req = try parseResponsesRequest(aa, p.value.object, "low", null);

    var out_buf: [16384]u8 = undefined;
    var sink_writer = Io.Writer.fixed(&out_buf);
    var bw = http.BodyWriter{
        .http_protocol_output = &sink_writer,
        .state = .init_chunked,
        .writer = .{
            .buffer = &.{},
            .vtable = &.{
                .drain = http.BodyWriter.chunkedDrain,
                .sendFile = http.BodyWriter.chunkedSendFile,
            },
        },
    };

    var st = try ResponseStreamState.init(allocator, &bw, 42, 1700000000, "refract-local", &parsed_req);
    defer st.deinit();

    try st.emitOpeningEvents();
    st.beginBatch();
    try std.testing.expect(st.pushReasoningDelta("Think."));
    try std.testing.expect(st.pushContentDelta("Hello!"));
    try std.testing.expect(st.pushToolCall("call_42_0", "get_weather", "{\"city\":\"Paris\"}"));
    try std.testing.expect(st.endBatch());
    try st.finish(false, 1700000005, .{
        .input_tokens = 20,
        .output_tokens = 15,
        .cached_tokens = 8,
        .reasoning_tokens = 4,
    });

    const wire = sink_writer.buffered();
    const p_created = std.mem.indexOf(u8, wire, "event: response.created\n") orelse return error.TestUnexpectedResult;
    const p_inprog = std.mem.indexOf(u8, wire, "event: response.in_progress\n") orelse return error.TestUnexpectedResult;
    const p_reason = std.mem.indexOf(u8, wire, "event: response.reasoning_summary_text.delta\n") orelse return error.TestUnexpectedResult;
    const p_text = std.mem.indexOf(u8, wire, "event: response.output_text.delta\n") orelse return error.TestUnexpectedResult;
    const p_tool = std.mem.indexOf(u8, wire, "event: response.function_call_arguments.done\n") orelse return error.TestUnexpectedResult;
    const p_done = std.mem.indexOf(u8, wire, "event: response.completed\n") orelse return error.TestUnexpectedResult;
    try std.testing.expect(p_created < p_inprog);
    try std.testing.expect(p_inprog < p_reason);
    try std.testing.expect(p_reason < p_text);
    try std.testing.expect(p_text < p_tool);
    try std.testing.expect(p_tool < p_done);
    try std.testing.expect(std.mem.indexOf(u8, wire, "data: [DONE]\n\n") != null);

    var lines = std.mem.splitScalar(u8, wire, '\n');
    var json_frames: usize = 0;
    while (lines.next()) |line| {
        if (std.mem.startsWith(u8, line, "data: ") and !std.mem.eql(u8, line, "data: [DONE]")) {
            var parsed_frame = try std.json.parseFromSlice(std.json.Value, allocator, line["data: ".len..], .{});
            defer parsed_frame.deinit();
            try std.testing.expect(parsed_frame.value == .object);
            json_frames += 1;
        }
    }
    try std.testing.expect(json_frames >= 12);
}
