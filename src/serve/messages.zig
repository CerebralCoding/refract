const std = @import("std");
const Io = std.Io;
const http = std.http;
const generation = @import("../generation/mod.zig");
const template = @import("template.zig");
const tool_parser = @import("tool_parser.zig");
const responses = @import("responses.zig");

pub const DEFAULT_MAX_TOKENS: usize = responses.DEFAULT_MAX_OUTPUT_TOKENS;
pub const MAX_ALLOWED_MAX_TOKENS: usize = responses.MAX_ALLOWED_MAX_OUTPUT_TOKENS;

pub const ParsedMessagesRequest = struct {
    messages: []template.ChatMessage,
    image_uris: [][]const u8,
    tool_defs: []template.ToolDefinition,
    tool_choice: template.ToolChoice = .auto,
    parallel_tool_calls: bool = true,
    assistant_prefill: ?[]const u8 = null,
    has_cache_control: bool = false,
    stream: bool = false,
    max_tokens: usize = DEFAULT_MAX_TOKENS,
    sampling: generation.SamplingConfig = .{ .mode = .greedy },
    stop_sequences: []const []const u8 = &.{},
    stop_token_ids: []const u32 = &.{},
    ignore_eos: bool = false,
    min_tokens: usize = 0,
    enable_thinking: ?bool = null,
    reasoning_effort: ?[]const u8 = null,
    thinking_budget_tokens: ?usize = null,
    strict_determinism: bool = false,
};

pub const MessagesParseError = error{
    MissingMaxTokens,
    InvalidMaxTokens,
    MissingMessages,
    InvalidMessages,
    InvalidSystem,
    InvalidRole,
    InvalidContent,
    InvalidStopSequences,
    InvalidStopTokenIds,
    InvalidTools,
    InvalidToolChoice,
    InvalidThinking,
    InvalidTemperature,
    InvalidTopP,
    InvalidTopK,
    InvalidMinP,
    InvalidRepetitionPenalty,
    InvalidPresencePenalty,
    InvalidFrequencyPenalty,
    InvalidMinTokens,
    InvalidIgnoreEos,
    InvalidStream,
} || std.mem.Allocator.Error;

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

fn parseJsonFloat(val: std.json.Value) ?f32 {
    return switch (val) {
        .float => |f| @floatCast(f),
        .integer => |i| @floatFromInt(i),
        else => null,
    };
}

fn parseSampling(obj: std.json.ObjectMap) MessagesParseError!struct {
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

fn parseStopSequencesAnthropic(aa: std.mem.Allocator, root: std.json.ObjectMap) MessagesParseError![]const []const u8 {
    const sv = root.get("stop_sequences") orelse root.get("stop") orelse return &.{};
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
                if (item != .string) return error.InvalidStopSequences;
                if (item.string.len > 0) try list.append(aa, item.string);
            }
            return list.toOwnedSlice(aa);
        },
        else => return error.InvalidStopSequences,
    }
}

fn parseStopTokenIds(aa: std.mem.Allocator, root: std.json.ObjectMap) MessagesParseError![]const u32 {
    const sv = root.get("stop_token_ids") orelse return &.{};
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

fn resolveAnthropicThinking(
    root: std.json.ObjectMap,
    default_effort: ?[]const u8,
) MessagesParseError!struct {
    enable_thinking: ?bool,
    effort: ?[]const u8,
    budget_tokens: ?usize,
} {
    if (root.get("thinking")) |th| {
        if (th != .null) {
            if (th != .object) return error.InvalidThinking;
            const ty = th.object.get("type") orelse return error.InvalidThinking;
            if (ty != .string) return error.InvalidThinking;
            if (std.ascii.eqlIgnoreCase(ty.string, "disabled")) {
                return .{ .enable_thinking = false, .effort = "none", .budget_tokens = null };
            }
            if (std.ascii.eqlIgnoreCase(ty.string, "enabled") or std.ascii.eqlIgnoreCase(ty.string, "adaptive")) {
                if (th.object.get("budget_tokens")) |bv| {
                    if (bv != .null) {
                        if (bv != .integer) return error.InvalidThinking;
                        if (bv.integer <= 0) {
                            return .{ .enable_thinking = false, .effort = "none", .budget_tokens = 0 };
                        }
                        if (bv.integer > MAX_ALLOWED_MAX_TOKENS) return error.InvalidThinking;
                        const budget: usize = @intCast(bv.integer);
                        const eff: []const u8 = if (budget <= 256)
                            "minimal"
                        else if (budget <= 1024)
                            "low"
                        else if (budget <= 4096)
                            "medium"
                        else
                            "high";
                        return .{ .enable_thinking = true, .effort = eff, .budget_tokens = budget };
                    }
                }
                return .{ .enable_thinking = true, .effort = "low", .budget_tokens = null };
            }
            return error.InvalidThinking;
        }
    }

    if (root.get("reasoning_effort")) |rv| {
        if (rv == .string) {
            const trimmed = std.mem.trim(u8, rv.string, " \t\r\n");
            if (trimmed.len > 0) {
                if (std.ascii.eqlIgnoreCase(trimmed, "off") or std.ascii.eqlIgnoreCase(trimmed, "disabled") or std.ascii.eqlIgnoreCase(trimmed, "none")) {
                    return .{ .enable_thinking = false, .effort = "none", .budget_tokens = null };
                }
                return .{ .enable_thinking = true, .effort = trimmed, .budget_tokens = null };
            }
        }
    }

    return .{ .enable_thinking = null, .effort = default_effort, .budget_tokens = null };
}

fn extractToolResultText(aa: std.mem.Allocator, val: std.json.Value) ![]const u8 {
    switch (val) {
        .string => |s| return s,
        .array => |arr| {
            var buf: std.ArrayList(u8) = .empty;
            for (arr.items) |item| {
                if (item == .string) {
                    if (buf.items.len > 0) try buf.append(aa, '\n');
                    try buf.appendSlice(aa, item.string);
                } else if (item == .object) {
                    if (item.object.get("text")) |tv| {
                        if (tv == .string) {
                            if (buf.items.len > 0) try buf.append(aa, '\n');
                            try buf.appendSlice(aa, tv.string);
                        }
                    }
                }
            }
            return buf.toOwnedSlice(aa);
        },
        .null => return "",
        else => {
            var buf: std.ArrayList(u8) = .empty;
            try tool_parser.serializeJsonValue(&buf, aa, val);
            return buf.toOwnedSlice(aa);
        },
    }
}

pub fn parseMessagesRequest(
    aa: std.mem.Allocator,
    root: std.json.ObjectMap,
    default_reasoning_effort: ?[]const u8,
    require_max_tokens: bool,
) MessagesParseError!ParsedMessagesRequest {
    const max_tokens: usize = blk: {
        if (root.get("max_tokens")) |mv| {
            if (mv == .null) {
                if (require_max_tokens) return error.MissingMaxTokens;
                break :blk DEFAULT_MAX_TOKENS;
            }
            if (mv != .integer or mv.integer <= 0 or mv.integer > MAX_ALLOWED_MAX_TOKENS) return error.InvalidMaxTokens;
            break :blk @intCast(mv.integer);
        }
        if (require_max_tokens) return error.MissingMaxTokens;
        break :blk DEFAULT_MAX_TOKENS;
    };

    const msgs_val = root.get("messages") orelse return error.MissingMessages;
    if (msgs_val != .array or msgs_val.array.items.len == 0) return error.InvalidMessages;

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
            .integer => |i| if (i >= 0 and i <= MAX_ALLOWED_MAX_TOKENS) @intCast(i) else return error.InvalidMinTokens,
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

    const stop_sequences = try parseStopSequencesAnthropic(aa, root);
    const stop_token_ids = try parseStopTokenIds(aa, root);
    const thinking = try resolveAnthropicThinking(root, default_reasoning_effort);

    var messages: std.ArrayList(template.ChatMessage) = .empty;
    var image_uris: std.ArrayList([]const u8) = .empty;
    var has_cache_control = false;

    if (root.get("system")) |sys_v| {
        switch (sys_v) {
            .null => {},
            .string => |s| {
                if (s.len > 0) try messages.append(aa, .{ .role = .system, .content = s });
            },
            .array => |arr| {
                var sys_buf: std.ArrayList(u8) = .empty;
                for (arr.items) |block| {
                    if (block == .string) {
                        if (sys_buf.items.len > 0 and block.string.len > 0) try sys_buf.append(aa, '\n');
                        try sys_buf.appendSlice(aa, block.string);
                        continue;
                    }
                    if (block != .object) return error.InvalidSystem;
                    if (block.object.get("cache_control") != null) has_cache_control = true;
                    const bt = if (block.object.get("type")) |t| (if (t == .string) t.string else "") else "";
                    if (std.mem.eql(u8, bt, "text") or bt.len == 0) {
                        if (block.object.get("text")) |tv| {
                            if (tv == .string) {
                                if (sys_buf.items.len > 0 and tv.string.len > 0) try sys_buf.append(aa, '\n');
                                try sys_buf.appendSlice(aa, tv.string);
                            }
                        }
                    }
                }
                if (sys_buf.items.len > 0) {
                    try messages.append(aa, .{ .role = .system, .content = try sys_buf.toOwnedSlice(aa) });
                }
            },
            else => return error.InvalidSystem,
        }
    }

    for (msgs_val.array.items) |mv| {
        if (mv != .object) return error.InvalidMessages;
        const role_v = mv.object.get("role") orelse return error.InvalidRole;
        if (role_v != .string) return error.InvalidRole;
        const is_user = std.mem.eql(u8, role_v.string, "user");
        const is_assistant = std.mem.eql(u8, role_v.string, "assistant");
        if (!is_user and !is_assistant) return error.InvalidRole;

        const cv = mv.object.get("content") orelse return error.InvalidContent;

        if (is_user) {
            switch (cv) {
                .string => |s| try messages.append(aa, .{ .role = .user, .content = s }),
                .array => |arr| {
                    var parts: std.ArrayList(template.ContentPart) = .empty;
                    for (arr.items) |blk_val| {
                        if (blk_val == .string) {
                            try parts.append(aa, .{ .text = blk_val.string });
                            continue;
                        }
                        if (blk_val != .object) return error.InvalidContent;
                        if (blk_val.object.get("cache_control") != null) has_cache_control = true;
                        const bt = if (blk_val.object.get("type")) |t| (if (t == .string) t.string else "") else "";
                        if (std.mem.eql(u8, bt, "text") or bt.len == 0) {
                            if (blk_val.object.get("text")) |tv| {
                                if (tv == .string) try parts.append(aa, .{ .text = tv.string });
                            }
                        } else if (std.mem.eql(u8, bt, "image")) {
                            const src = blk_val.object.get("source") orelse return error.InvalidContent;
                            if (src != .object) return error.InvalidContent;
                            const st = if (src.object.get("type")) |t| (if (t == .string) t.string else "") else "";
                            if (std.mem.eql(u8, st, "base64")) {
                                const media_type = if (src.object.get("media_type")) |mt| (if (mt == .string and mt.string.len > 0) mt.string else "image/png") else "image/png";
                                const data = if (src.object.get("data")) |d| (if (d == .string) d.string else return error.InvalidContent) else return error.InvalidContent;
                                const data_uri = try std.fmt.allocPrint(aa, "data:{s};base64,{s}", .{ media_type, data });
                                try parts.append(aa, .{ .image_url = data_uri });
                                try image_uris.append(aa, data_uri);
                            } else if (std.mem.eql(u8, st, "url")) {
                                const url = if (src.object.get("url")) |u| (if (u == .string) u.string else return error.InvalidContent) else return error.InvalidContent;
                                try parts.append(aa, .{ .image_url = url });
                                try image_uris.append(aa, url);
                            } else {
                                return error.InvalidContent;
                            }
                        } else if (std.mem.eql(u8, bt, "tool_result")) {
                            if (parts.items.len > 0) {
                                try messages.append(aa, .{ .role = .user, .parts = try parts.toOwnedSlice(aa) });
                            }
                            const tuid = if (blk_val.object.get("tool_use_id")) |id| (if (id == .string) id.string else "") else "";
                            const res_text = if (blk_val.object.get("content")) |rc| try extractToolResultText(aa, rc) else "";
                            var tool_name: ?[]const u8 = null;
                            if (tuid.len > 0) {
                                outer: for (messages.items) |prev| {
                                    if (prev.role == .assistant) {
                                        for (prev.tool_calls) |tc| {
                                            if (tc.id.len > 0 and std.mem.eql(u8, tc.id, tuid)) {
                                                tool_name = tc.name;
                                                break :outer;
                                            }
                                        }
                                    }
                                }
                            }
                            try messages.append(aa, .{
                                .role = .tool,
                                .content = res_text,
                                .tool_call_id = if (tuid.len > 0) tuid else null,
                                .name = tool_name,
                            });
                        }
                    }
                    if (parts.items.len > 0) {
                        try messages.append(aa, .{ .role = .user, .parts = try parts.toOwnedSlice(aa) });
                    }
                },
                else => return error.InvalidContent,
            }
        } else {
            var cm = template.ChatMessage{ .role = .assistant };
            switch (cv) {
                .string => |s| cm.content = s,
                .array => |arr| {
                    var text_buf: std.ArrayList(u8) = .empty;
                    var think_buf: std.ArrayList(u8) = .empty;
                    var tcs: std.ArrayList(template.ToolCall) = .empty;
                    for (arr.items) |blk_val| {
                        if (blk_val == .string) {
                            try text_buf.appendSlice(aa, blk_val.string);
                            continue;
                        }
                        if (blk_val != .object) return error.InvalidContent;
                        if (blk_val.object.get("cache_control") != null) has_cache_control = true;
                        const bt = if (blk_val.object.get("type")) |t| (if (t == .string) t.string else "") else "";
                        if (std.mem.eql(u8, bt, "text")) {
                            if (blk_val.object.get("text")) |tv| {
                                if (tv == .string) try text_buf.appendSlice(aa, tv.string);
                            }
                        } else if (std.mem.eql(u8, bt, "thinking")) {
                            if (blk_val.object.get("thinking")) |tv| {
                                if (tv == .string) try think_buf.appendSlice(aa, tv.string);
                            }
                        } else if (std.mem.eql(u8, bt, "tool_use")) {
                            const name_v = blk_val.object.get("name") orelse continue;
                            if (name_v != .string) continue;
                            const id_str = if (blk_val.object.get("id")) |iv| (if (iv == .string) iv.string else "") else "";
                            const args_str = if (blk_val.object.get("input")) |inp| blk: {
                                if (inp == .string) break :blk inp.string;
                                var abuf: std.ArrayList(u8) = .empty;
                                try tool_parser.serializeJsonValue(&abuf, aa, inp);
                                break :blk try abuf.toOwnedSlice(aa);
                            } else "{}";
                            try tcs.append(aa, .{
                                .id = id_str,
                                .name = name_v.string,
                                .arguments = args_str,
                            });
                        }
                    }
                    if (text_buf.items.len > 0) cm.content = try text_buf.toOwnedSlice(aa);
                    if (think_buf.items.len > 0) cm.reasoning_content = try think_buf.toOwnedSlice(aa);
                    if (tcs.items.len > 0) cm.tool_calls = try tcs.toOwnedSlice(aa);
                },
                else => return error.InvalidContent,
            }
            try messages.append(aa, cm);
        }
    }

    if (messages.items.len == 0) return error.InvalidMessages;

    // Detect Anthropic trailing assistant prefill turn
    var assistant_prefill: ?[]const u8 = null;
    if (messages.items.len > 0) {
        const last = messages.items[messages.items.len - 1];
        if (last.role == .assistant and last.tool_calls.len == 0 and last.content.len > 0) {
            assistant_prefill = last.content;
            messages.items.len -= 1;
        }
    }

    var tool_choice: template.ToolChoice = .auto;
    var suppress_tools = false;
    var forced_tool_name: ?[]const u8 = null;
    var parallel_tool_calls = true;
    if (root.get("tool_choice")) |tc| {
        if (tc != .null) {
            if (tc == .object) {
                if (tc.object.get("disable_parallel_tool_use")) |dp| {
                    if (dp == .bool and dp.bool) parallel_tool_calls = false;
                }
                const ty = if (tc.object.get("type")) |v| (if (v == .string) v.string else "") else "";
                if (std.mem.eql(u8, ty, "none")) {
                    suppress_tools = true;
                    tool_choice = .none;
                } else if (std.mem.eql(u8, ty, "tool")) {
                    if (tc.object.get("name")) |nv| {
                        if (nv == .string and nv.string.len > 0) {
                            forced_tool_name = nv.string;
                            tool_choice = .{ .function = nv.string };
                        } else {
                            tool_choice = .required;
                        }
                    } else {
                        tool_choice = .required;
                    }
                } else if (std.mem.eql(u8, ty, "any")) {
                    tool_choice = .required;
                } else if (std.mem.eql(u8, ty, "auto") or ty.len == 0) {
                    tool_choice = .auto;
                } else {
                    return error.InvalidToolChoice;
                }
            } else if (tc == .string) {
                if (std.mem.eql(u8, tc.string, "none")) {
                    suppress_tools = true;
                    tool_choice = .none;
                } else if (std.mem.eql(u8, tc.string, "any") or std.mem.eql(u8, tc.string, "required")) {
                    tool_choice = .required;
                } else if (std.mem.eql(u8, tc.string, "auto")) {
                    tool_choice = .auto;
                } else {
                    return error.InvalidToolChoice;
                }
            } else {
                return error.InvalidToolChoice;
            }
        }
    }

    var tool_defs: std.ArrayList(template.ToolDefinition) = .empty;
    if (!suppress_tools) {
        if (root.get("tools")) |tv| {
            if (tv != .null) {
                if (tv != .array) return error.InvalidTools;
                for (tv.array.items) |item| {
                    if (item != .object) continue;
                    if (item.object.get("cache_control") != null) has_cache_control = true;
                    const name_v = item.object.get("name") orelse continue;
                    if (name_v != .string or name_v.string.len == 0) continue;
                    if (forced_tool_name) |target| {
                        if (!std.mem.eql(u8, target, name_v.string)) continue;
                    }
                    const desc_v = if (item.object.get("description")) |d| (if (d == .string) d.string else "") else "";
                    const schema_val = item.object.get("input_schema") orelse item.object.get("parameters");
                    const params_json = if (schema_val) |p| blk: {
                        if (p != .object) break :blk "{}";
                        var pbuf: std.ArrayList(u8) = .empty;
                        try tool_parser.serializeJsonValue(&pbuf, aa, p);
                        break :blk try pbuf.toOwnedSlice(aa);
                    } else "{}";
                    try tool_defs.append(aa, .{
                        .name = name_v.string,
                        .description = desc_v,
                        .parameters_json = params_json,
                        .raw_value = item,
                        .parameters_value = schema_val,
                    });
                }
            }
        }
    }

    return .{
        .messages = try messages.toOwnedSlice(aa),
        .image_uris = try image_uris.toOwnedSlice(aa),
        .tool_defs = try tool_defs.toOwnedSlice(aa),
        .tool_choice = tool_choice,
        .parallel_tool_calls = parallel_tool_calls,
        .assistant_prefill = assistant_prefill,
        .has_cache_control = has_cache_control,
        .stream = stream,
        .max_tokens = max_tokens,
        .sampling = samp.sampling,
        .stop_sequences = stop_sequences,
        .stop_token_ids = stop_token_ids,
        .ignore_eos = ignore_eos,
        .min_tokens = min_tokens,
        .enable_thinking = thinking.enable_thinking,
        .reasoning_effort = thinking.effort,
        .thinking_budget_tokens = thinking.budget_tokens,
        .strict_determinism = samp.strict_determinism,
    };
}

/// Appends an Anthropic trailing assistant prefill string to a rendered prompt (for non-Inkling templates).
pub fn appendAssistantPrefill(allocator: std.mem.Allocator, base_prompt: []const u8, prefill: ?[]const u8) ![]u8 {
    const pf = prefill orelse return allocator.dupe(u8, base_prompt);
    const out = try allocator.alloc(u8, base_prompt.len + pf.len);
    @memcpy(out[0..base_prompt.len], base_prompt);
    @memcpy(out[base_prompt.len..], pf);
    return out;
}

/// Builds an Anthropic Messages API JSON error body (`{"type":"error","error":{"type":...,"message":...}}`).
pub fn buildAnthropicErrorJson(allocator: std.mem.Allocator, err_type: []const u8, message: []const u8) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    try out.appendSlice(allocator, "{\"type\":\"error\",\"error\":{\"type\":");
    try writeJsonString(allocator, &out, err_type);
    try out.appendSlice(allocator, ",\"message\":");
    try writeJsonString(allocator, &out, message);
    try out.appendSlice(allocator, "}}");
    return out.toOwnedSlice(allocator);
}

/// Builds an Anthropic `POST /v1/messages/count_tokens` response body (`{"input_tokens":N}`).
pub fn buildCountTokensJson(allocator: std.mem.Allocator, input_tokens: usize) ![]u8 {
    return std.fmt.allocPrint(allocator, "{{\"input_tokens\":{d}}}", .{input_tokens});
}

/// Writes a valid JSON object for an Anthropic `tool_use.input` field (guaranteed object).
fn writeToolInputObjectJson(allocator: std.mem.Allocator, out: *std.ArrayList(u8), args_json: []const u8) !void {
    if (args_json.len > 0) {
        if (std.json.parseFromSlice(std.json.Value, allocator, args_json, .{})) |parsed| {
            defer parsed.deinit();
            if (parsed.value == .object) {
                try tool_parser.serializeJsonValue(out, allocator, parsed.value);
                return;
            }
        } else |_| {}
    }
    try out.appendSlice(allocator, "{}");
}

pub const MessageToolCall = struct {
    id: ?[]const u8 = null,
    name: []const u8,
    arguments: []const u8,
};

pub const NonStreamMessageParams = struct {
    req_id: u64,
    model_id: []const u8,
    content: []const u8,
    reasoning_content: []const u8,
    tool_calls: []const MessageToolCall,
    parallel_tool_calls: bool,
    stop_reason: []const u8,
    stop_sequence: ?[]const u8,
    input_tokens: usize,
    output_tokens: usize,
    cache_read_input_tokens: usize,
    cache_creation_input_tokens: usize,
};

pub fn writeMessageResponseJson(allocator: std.mem.Allocator, out: *std.ArrayList(u8), p: NonStreamMessageParams) !void {
    const tc_limit = if (p.parallel_tool_calls) p.tool_calls.len else @min(p.tool_calls.len, 1);

    try appendFmt(allocator, out, "{{\"id\":\"msg_{d}\",\"type\":\"message\",\"role\":\"assistant\",\"model\":", .{p.req_id});
    try writeJsonString(allocator, out, p.model_id);
    try out.appendSlice(allocator, ",\"content\":[");

    var emitted_blocks: usize = 0;
    if (p.reasoning_content.len > 0) {
        try out.appendSlice(allocator, "{\"type\":\"thinking\",\"thinking\":");
        try writeJsonString(allocator, out, p.reasoning_content);
        try out.appendSlice(allocator, ",\"signature\":\"\"}");
        emitted_blocks += 1;
    }
    if (p.content.len > 0 or (tc_limit == 0 and p.reasoning_content.len == 0)) {
        if (emitted_blocks > 0) try out.append(allocator, ',');
        try out.appendSlice(allocator, "{\"type\":\"text\",\"text\":");
        try writeJsonString(allocator, out, p.content);
        try out.append(allocator, '}');
        emitted_blocks += 1;
    }
    for (p.tool_calls[0..tc_limit], 0..) |tc, ti| {
        if (emitted_blocks > 0) try out.append(allocator, ',');
        if (tc.id) |tid| {
            if (tid.len > 0) {
                try out.appendSlice(allocator, "{\"type\":\"tool_use\",\"id\":");
                try writeJsonString(allocator, out, tid);
                try out.appendSlice(allocator, ",\"name\":");
            } else {
                try appendFmt(allocator, out, "{{\"type\":\"tool_use\",\"id\":\"toolu_{d}_{d}\",\"name\":", .{ p.req_id, ti });
            }
        } else {
            try appendFmt(allocator, out, "{{\"type\":\"tool_use\",\"id\":\"toolu_{d}_{d}\",\"name\":", .{ p.req_id, ti });
        }
        try writeJsonString(allocator, out, tc.name);
        try out.appendSlice(allocator, ",\"input\":");
        try writeToolInputObjectJson(allocator, out, tc.arguments);
        try out.append(allocator, '}');
        emitted_blocks += 1;
    }

    try appendFmt(allocator, out, "],\"stop_reason\":\"{s}\",\"stop_sequence\":", .{p.stop_reason});
    if (p.stop_sequence) |seq| {
        try writeJsonString(allocator, out, seq);
    } else {
        try out.appendSlice(allocator, "null");
    }
    const clamped_cached = @min(p.cache_read_input_tokens, p.input_tokens);
    try appendFmt(
        allocator,
        out,
        ",\"usage\":{{\"input_tokens\":{d},\"output_tokens\":{d},\"cache_creation_input_tokens\":{d},\"cache_read_input_tokens\":{d}}}}}",
        .{ p.input_tokens, p.output_tokens, p.cache_creation_input_tokens, clamped_cached },
    );
}

/// Backend-agnostic Anthropic Messages API SSE state machine (`POST /v1/messages`).
/// Emits named Anthropic SSE events (`message_start`, `content_block_start`,
/// `content_block_delta`, `content_block_stop`, `message_delta`, `message_stop`)
/// with zero `[DONE]` sentinel per the Anthropic streaming specification.
pub const MessagesStreamState = struct {
    const ActiveBlock = enum {
        none,
        thinking,
        text,
    };

    allocator: std.mem.Allocator,
    bw: *http.BodyWriter,
    req_id: u64,
    model_id: []const u8,
    parallel_tool_calls: bool,
    chunk_buf: std.ArrayList(u8) = .empty,
    active_block: ActiveBlock = .none,
    active_block_index: usize = 0,
    next_block_index: usize = 0,
    batching: bool = false,
    write_failed: bool = false,
    tool_call_count: usize = 0,

    pub fn init(
        allocator: std.mem.Allocator,
        bw: *http.BodyWriter,
        req_id: u64,
        model_id: []const u8,
        parallel_tool_calls: bool,
    ) !MessagesStreamState {
        var chunk_buf: std.ArrayList(u8) = .empty;
        try chunk_buf.ensureTotalCapacity(allocator, 2048);
        return .{
            .allocator = allocator,
            .bw = bw,
            .req_id = req_id,
            .model_id = model_id,
            .parallel_tool_calls = parallel_tool_calls,
            .chunk_buf = chunk_buf,
        };
    }

    pub fn deinit(self: *MessagesStreamState) void {
        self.chunk_buf.deinit(self.allocator);
    }

    pub fn beginBatch(self: *MessagesStreamState) void {
        self.chunk_buf.clearRetainingCapacity();
        self.batching = true;
    }

    pub fn endBatch(self: *MessagesStreamState) bool {
        self.batching = false;
        if (self.write_failed) return false;
        if (self.chunk_buf.items.len == 0) return true;
        responses.writeHttpChunk(self.bw, self.chunk_buf.items) catch {
            self.write_failed = true;
            return false;
        };
        self.chunk_buf.clearRetainingCapacity();
        return true;
    }

    pub fn writeKeepalive(self: *MessagesStreamState) bool {
        if (self.write_failed) return false;
        responses.writeHttpChunk(self.bw, "event: ping\ndata: {\"type\":\"ping\"}\n\n") catch {
            self.write_failed = true;
            return false;
        };
        return true;
    }

    fn flushChunkIfImmediate(self: *MessagesStreamState) bool {
        if (self.batching) return true;
        if (self.chunk_buf.items.len == 0) return true;
        responses.writeHttpChunk(self.bw, self.chunk_buf.items) catch {
            self.write_failed = true;
            return false;
        };
        self.chunk_buf.clearRetainingCapacity();
        return true;
    }

    /// Emits `event: message_start` immediately after HTTP 200 headers flush.
    pub fn emitMessageStart(self: *MessagesStreamState, input_tokens: usize) !void {
        self.chunk_buf.clearRetainingCapacity();
        try appendFmt(
            self.allocator,
            &self.chunk_buf,
            "event: message_start\ndata: {{\"type\":\"message_start\",\"message\":{{\"id\":\"msg_{d}\",\"type\":\"message\",\"role\":\"assistant\",\"model\":",
            .{self.req_id},
        );
        try writeJsonString(self.allocator, &self.chunk_buf, self.model_id);
        try appendFmt(
            self.allocator,
            &self.chunk_buf,
            ",\"content\":[],\"stop_reason\":null,\"stop_sequence\":null,\"usage\":{{\"input_tokens\":{d},\"output_tokens\":0,\"cache_creation_input_tokens\":0,\"cache_read_input_tokens\":0}}}}}}\n\n",
            .{input_tokens},
        );
        responses.writeHttpChunk(self.bw, self.chunk_buf.items) catch {
            self.write_failed = true;
            return;
        };
        self.chunk_buf.clearRetainingCapacity();
    }

    pub fn closeOpenBlock(self: *MessagesStreamState) bool {
        if (self.active_block == .none) return true;
        appendFmt(
            self.allocator,
            &self.chunk_buf,
            "event: content_block_stop\ndata: {{\"type\":\"content_block_stop\",\"index\":{d}}}\n\n",
            .{self.active_block_index},
        ) catch return false;
        self.active_block = .none;
        return self.flushChunkIfImmediate();
    }

    fn ensureBlockOpen(self: *MessagesStreamState, kind: ActiveBlock) bool {
        if (self.active_block == kind) return true;
        if (!self.closeOpenBlock()) return false;
        const idx = self.next_block_index;
        self.next_block_index += 1;
        self.active_block_index = idx;
        self.active_block = kind;
        switch (kind) {
            .thinking => {
                appendFmt(
                    self.allocator,
                    &self.chunk_buf,
                    "event: content_block_start\ndata: {{\"type\":\"content_block_start\",\"index\":{d},\"content_block\":{{\"type\":\"thinking\",\"thinking\":\"\"}}}}\n\n",
                    .{idx},
                ) catch return false;
            },
            .text => {
                appendFmt(
                    self.allocator,
                    &self.chunk_buf,
                    "event: content_block_start\ndata: {{\"type\":\"content_block_start\",\"index\":{d},\"content_block\":{{\"type\":\"text\",\"text\":\"\"}}}}\n\n",
                    .{idx},
                ) catch return false;
            },
            .none => {},
        }
        return true;
    }

    pub fn pushThinkingDelta(self: *MessagesStreamState, text: []const u8) bool {
        if (text.len == 0) return true;
        if (self.write_failed) return false;
        if (!self.ensureBlockOpen(.thinking)) return false;
        appendFmt(
            self.allocator,
            &self.chunk_buf,
            "event: content_block_delta\ndata: {{\"type\":\"content_block_delta\",\"index\":{d},\"delta\":{{\"type\":\"thinking_delta\",\"thinking\":",
            .{self.active_block_index},
        ) catch return false;
        writeJsonString(self.allocator, &self.chunk_buf, text) catch return false;
        self.chunk_buf.appendSlice(self.allocator, "}}\n\n") catch return false;
        return self.flushChunkIfImmediate();
    }

    pub fn pushTextDelta(self: *MessagesStreamState, text: []const u8) bool {
        if (text.len == 0) return true;
        if (self.write_failed) return false;
        if (!self.ensureBlockOpen(.text)) return false;
        appendFmt(
            self.allocator,
            &self.chunk_buf,
            "event: content_block_delta\ndata: {{\"type\":\"content_block_delta\",\"index\":{d},\"delta\":{{\"type\":\"text_delta\",\"text\":",
            .{self.active_block_index},
        ) catch return false;
        writeJsonString(self.allocator, &self.chunk_buf, text) catch return false;
        self.chunk_buf.appendSlice(self.allocator, "}}\n\n") catch return false;
        return self.flushChunkIfImmediate();
    }

    pub fn pushToolUse(
        self: *MessagesStreamState,
        id_opt: ?[]const u8,
        name: []const u8,
        arguments_json: []const u8,
    ) bool {
        if (name.len == 0) return true;
        if (self.write_failed) return false;
        if (!self.parallel_tool_calls and self.tool_call_count >= 1) return true;
        if (!self.closeOpenBlock()) return false;

        var canonical_args: std.ArrayList(u8) = .empty;
        defer canonical_args.deinit(self.allocator);
        writeToolInputObjectJson(self.allocator, &canonical_args, arguments_json) catch return false;

        const tc_idx = self.tool_call_count;
        self.tool_call_count += 1;
        const blk_idx = self.next_block_index;
        self.next_block_index += 1;

        if (id_opt) |tid| {
            if (tid.len > 0) {
                appendFmt(
                    self.allocator,
                    &self.chunk_buf,
                    "event: content_block_start\ndata: {{\"type\":\"content_block_start\",\"index\":{d},\"content_block\":{{\"type\":\"tool_use\",\"id\":",
                    .{blk_idx},
                ) catch return false;
                writeJsonString(self.allocator, &self.chunk_buf, tid) catch return false;
                self.chunk_buf.appendSlice(self.allocator, ",\"name\":") catch return false;
            } else {
                appendFmt(
                    self.allocator,
                    &self.chunk_buf,
                    "event: content_block_start\ndata: {{\"type\":\"content_block_start\",\"index\":{d},\"content_block\":{{\"type\":\"tool_use\",\"id\":\"toolu_{d}_{d}\",\"name\":",
                    .{ blk_idx, self.req_id, tc_idx },
                ) catch return false;
            }
        } else {
            appendFmt(
                self.allocator,
                &self.chunk_buf,
                "event: content_block_start\ndata: {{\"type\":\"content_block_start\",\"index\":{d},\"content_block\":{{\"type\":\"tool_use\",\"id\":\"toolu_{d}_{d}\",\"name\":",
                .{ blk_idx, self.req_id, tc_idx },
            ) catch return false;
        }
        writeJsonString(self.allocator, &self.chunk_buf, name) catch return false;
        self.chunk_buf.appendSlice(self.allocator, ",\"input\":{}}}\n\n") catch return false;

        appendFmt(
            self.allocator,
            &self.chunk_buf,
            "event: content_block_delta\ndata: {{\"type\":\"content_block_delta\",\"index\":{d},\"delta\":{{\"type\":\"input_json_delta\",\"partial_json\":",
            .{blk_idx},
        ) catch return false;
        writeJsonString(self.allocator, &self.chunk_buf, canonical_args.items) catch return false;
        self.chunk_buf.appendSlice(self.allocator, "}}\n\n") catch return false;

        appendFmt(
            self.allocator,
            &self.chunk_buf,
            "event: content_block_stop\ndata: {{\"type\":\"content_block_stop\",\"index\":{d}}}\n\n",
            .{blk_idx},
        ) catch return false;
        return self.flushChunkIfImmediate();
    }

    /// Feeds a borrowed `tool_parser.StreamDeltaView` directly into the Anthropic SSE stream.
    pub fn pushStreamDelta(self: *MessagesStreamState, delta: tool_parser.StreamDeltaView) bool {
        if (delta.reasoning_content.len > 0) {
            if (!self.pushThinkingDelta(delta.reasoning_content)) return false;
        }
        if (delta.content.len > 0) {
            if (!self.pushTextDelta(delta.content)) return false;
        }
        for (delta.tool_calls) |tc| {
            if (!self.pushToolUse(tc.id, tc.name, tc.arguments)) return false;
        }
        return !self.write_failed;
    }

    pub fn finish(
        self: *MessagesStreamState,
        stop_reason: []const u8,
        stop_sequence: ?[]const u8,
        input_tokens: usize,
        output_tokens: usize,
        cache_read_input_tokens: usize,
        cache_creation_input_tokens: usize,
    ) !void {
        if (self.write_failed) return;
        self.chunk_buf.clearRetainingCapacity();
        self.batching = true;
        defer self.batching = false;

        _ = self.closeOpenBlock();
        if (self.write_failed) return;

        try appendFmt(
            self.allocator,
            &self.chunk_buf,
            "event: message_delta\ndata: {{\"type\":\"message_delta\",\"delta\":{{\"stop_reason\":\"{s}\",\"stop_sequence\":",
            .{stop_reason},
        );
        if (stop_sequence) |seq| {
            try writeJsonString(self.allocator, &self.chunk_buf, seq);
        } else {
            try self.chunk_buf.appendSlice(self.allocator, "null");
        }
        const clamped_cached = @min(cache_read_input_tokens, input_tokens);
        try appendFmt(
            self.allocator,
            &self.chunk_buf,
            "}},\"usage\":{{\"output_tokens\":{d},\"input_tokens\":{d},\"cache_read_input_tokens\":{d},\"cache_creation_input_tokens\":{d}}}}}\n\n",
            .{ output_tokens, input_tokens, clamped_cached, cache_creation_input_tokens },
        );
        try self.chunk_buf.appendSlice(self.allocator, "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n");

        responses.writeHttpChunk(self.bw, self.chunk_buf.items) catch {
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

test "parseMessagesRequest handles system blocks, images, tool_use/tool_result, prefill, thinking, and max_tokens validation" {
    const allocator = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const aa = arena.allocator();

    // 1. Missing max_tokens rejected when required, allowed for count_tokens
    {
        var p = try std.json.parseFromSlice(std.json.Value, allocator, "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}", .{});
        defer p.deinit();
        try std.testing.expectError(error.MissingMaxTokens, parseMessagesRequest(aa, p.value.object, "low", true));
        const ct = try parseMessagesRequest(aa, p.value.object, "low", false);
        try std.testing.expectEqual(@as(usize, 1), ct.messages.len);
    }

    // 2. Full Anthropic payload with system blocks, cache_control, base64 image, tool_use + tool_result, thinking, prefill
    {
        const body =
            \\{
            \\  "model": "inkling-2-mini",
            \\  "max_tokens": 256,
            \\  "system": [{"type": "text", "text": "Be precise.", "cache_control": {"type": "ephemeral"}}],
            \\  "messages": [
            \\    {"role": "user", "content": [
            \\      {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AA=="}},
            \\      {"type": "text", "text": "Check Paris."}
            \\    ]},
            \\    {"role": "assistant", "content": [
            \\      {"type": "thinking", "thinking": "Need weather."},
            \\      {"type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": {"city": "Paris"}}
            \\    ]},
            \\    {"role": "user", "content": [
            \\      {"type": "tool_result", "tool_use_id": "toolu_1", "content": "{\"temp\":18}"}
            \\    ]},
            \\    {"role": "assistant", "content": "The temp is "}
            \\  ],
            \\  "tools": [{"name": "get_weather", "description": "Weather", "input_schema": {"type": "object"}}],
            \\  "tool_choice": {"type": "auto", "disable_parallel_tool_use": true},
            \\  "stop_sequences": ["END"],
            \\  "thinking": {"type": "enabled", "budget_tokens": 512},
            \\  "top_k": 1,
            \\  "temperature": 1.0
            \\}
        ;
        var p = try std.json.parseFromSlice(std.json.Value, allocator, body, .{});
        defer p.deinit();
        const req = try parseMessagesRequest(aa, p.value.object, "low", true);
        try std.testing.expect(req.has_cache_control);
        try std.testing.expect(!req.parallel_tool_calls);
        try std.testing.expectEqualStrings("The temp is ", req.assistant_prefill.?);
        try std.testing.expectEqual(@as(usize, 4), req.messages.len);
        try std.testing.expectEqual(template.Role.system, req.messages[0].role);
        try std.testing.expectEqualStrings("Be precise.", req.messages[0].content);
        try std.testing.expectEqual(@as(usize, 1), req.image_uris.len);
        try std.testing.expectEqualStrings("data:image/png;base64,AA==", req.image_uris[0]);
        try std.testing.expectEqualStrings("Need weather.", req.messages[2].reasoning_content.?);
        try std.testing.expectEqual(template.Role.tool, req.messages[3].role);
        try std.testing.expectEqualStrings("get_weather", req.messages[3].name.?);
        try std.testing.expectEqualStrings("low", req.reasoning_effort.?);
        try std.testing.expectEqual(@as(?usize, 512), req.thinking_budget_tokens);
        try std.testing.expectEqual(generation.SamplingMode.greedy, req.sampling.mode);
        try std.testing.expectEqual(@as(?usize, 1), req.sampling.top_k);
        try std.testing.expectEqual(@as(usize, 1), req.stop_sequences.len);
    }
}

test "MessagesStreamState emits named Anthropic SSE events without [DONE] for thinking, text, tool_use, and stop_sequence" {
    const allocator = std.testing.allocator;

    // 1. Thinking + text + tool_use
    {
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

        var st = try MessagesStreamState.init(allocator, &bw, 21, "inkling-2-mini", true);
        defer st.deinit();

        try st.emitMessageStart(30);
        st.beginBatch();
        try std.testing.expect(st.pushThinkingDelta("Plan"));
        try std.testing.expect(st.pushTextDelta("alpha "));
        try std.testing.expect(st.pushToolUse(null, "get_weather", "{\"city\":\"Paris\"}"));
        try std.testing.expect(st.endBatch());
        try st.finish("tool_use", null, 30, 12, 10, 20);

        const wire = sink_writer.buffered();
        const p_start = std.mem.indexOf(u8, wire, "event: message_start\n") orelse return error.TestUnexpectedResult;
        const p_think = std.mem.indexOf(u8, wire, "\"type\":\"thinking_delta\",\"thinking\":\"Plan\"") orelse return error.TestUnexpectedResult;
        const p_text = std.mem.indexOf(u8, wire, "\"type\":\"text_delta\",\"text\":\"alpha \"") orelse return error.TestUnexpectedResult;
        const p_tool = std.mem.indexOf(u8, wire, "\"type\":\"input_json_delta\",\"partial_json\":\"{\\\"city\\\":\\\"Paris\\\"}\"") orelse return error.TestUnexpectedResult;
        const p_delta = std.mem.indexOf(u8, wire, "event: message_delta\n") orelse return error.TestUnexpectedResult;
        const p_stop = std.mem.indexOf(u8, wire, "event: message_stop\n") orelse return error.TestUnexpectedResult;

        try std.testing.expect(p_start < p_think);
        try std.testing.expect(p_think < p_text);
        try std.testing.expect(p_text < p_tool);
        try std.testing.expect(p_tool < p_delta);
        try std.testing.expect(p_delta < p_stop);
        try std.testing.expect(std.mem.indexOf(u8, wire, "[DONE]") == null);

        var lines = std.mem.splitScalar(u8, wire, '\n');
        var json_frames: usize = 0;
        while (lines.next()) |line| {
            if (std.mem.startsWith(u8, line, "data: ")) {
                const payload = line["data: ".len..];
                var p = try std.json.parseFromSlice(std.json.Value, allocator, payload, .{});
                defer p.deinit();
                try std.testing.expect(p.value == .object);
                json_frames += 1;
            }
        }
        try std.testing.expect(json_frames >= 10);
    }

    // 2. Non-streaming JSON + error JSON helpers
    {
        var out: std.ArrayList(u8) = .empty;
        defer out.deinit(allocator);
        const tcs = [_]MessageToolCall{.{ .name = "calc", .arguments = "{\"x\":1}" }};
        try writeMessageResponseJson(allocator, &out, .{
            .req_id = 5,
            .model_id = "refract-local",
            .content = "Done.",
            .reasoning_content = "Step 1.",
            .tool_calls = &tcs,
            .parallel_tool_calls = true,
            .stop_reason = "tool_use",
            .stop_sequence = null,
            .input_tokens = 25,
            .output_tokens = 10,
            .cache_read_input_tokens = 12,
            .cache_creation_input_tokens = 13,
        });
        var parsed = try std.json.parseFromSlice(std.json.Value, allocator, out.items, .{});
        defer parsed.deinit();
        try std.testing.expectEqualStrings("msg_5", parsed.value.object.get("id").?.string);
        try std.testing.expectEqual(@as(usize, 3), parsed.value.object.get("content").?.array.items.len);

        const err_json = try buildAnthropicErrorJson(allocator, "authentication_error", "Invalid API key");
        defer allocator.free(err_json);
        try std.testing.expect(std.mem.indexOf(u8, err_json, "\"type\":\"authentication_error\"") != null);
    }
}
