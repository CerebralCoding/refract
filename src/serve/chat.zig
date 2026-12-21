const std = @import("std");
const Io = std.Io;
const metal = @import("../metal/mod.zig");
const model = @import("../model/mod.zig");
const generation = @import("../generation/mod.zig");
const template = @import("template.zig");
const tool_parser = @import("tool_parser.zig");
const json_mask = @import("json_mask.zig");
const prefix_cache_mod = @import("prefix_cache.zig");

pub const BUILTIN_DEMO_TOOLS = [_]template.ToolDefinition{
    .{
        .name = "calculate",
        .description = "Evaluate an arithmetic expression containing numbers, parentheses, and +, -, *, / operators.",
        .parameters_json = "{\"type\":\"object\",\"properties\":{\"expression\":{\"type\":\"string\",\"description\":\"Arithmetic expression to evaluate\"}},\"required\":[\"expression\"]}",
    },
    .{
        .name = "get_utc_time",
        .description = "Return the current UTC date and time in ISO-8601 format.",
        .parameters_json = "{\"type\":\"object\",\"properties\":{}}",
    },
};

pub const ChatOpts = struct {
    model_path: []const u8,
    tokenizer_path: ?[]const u8 = null,
    chat_template_path: ?[]const u8 = null,
    system_prompt: []const u8 = "You are Refract, a concise and helpful local AI assistant running on Apple Silicon.",
    enable_tools: bool = false,
    demo_tools: bool = false,
    quant: ?metal.photon_weights.WeightPrecision = null,
    kv_quant: ?metal.KvPrecision = null,
    max_tokens: usize = 128,
    max_context_tokens: usize = 4096,
    sparse_recall_k: ?u32 = null,
    seed: u64 = 0,
    temperature: f32 = 0.0,
    top_k: ?usize = null,
    top_p: ?f32 = null,

    pub fn samplingConfig(self: ChatOpts) generation.SamplerError!generation.SamplingConfig {
        const use_stochastic = self.temperature > 0.0 or self.top_k != null or self.top_p != null;
        if (!use_stochastic) {
            return .{ .mode = .greedy, .seed = self.seed };
        }
        const cfg = generation.SamplingConfig{
            .mode = .stochastic,
            .seed = self.seed,
            .temperature = if (self.temperature > 0.0) self.temperature else 1.0,
            .top_k = self.top_k,
            .top_p = self.top_p orelse 1.0,
        };
        try cfg.validate();
        return cfg;
    }
};

pub const DemoToolsSummary = struct {
    tool_calls_executed: usize = 0,
    prefix_cache_hits: u64 = 0,
    cached_prompt_tokens: u64 = 0,
    turn1_tokens: usize = 0,
    turn2_tokens: usize = 0,
};

const OwnedMessage = struct {
    role: template.Role,
    content: []u8,
    tool_calls: []OwnedToolCall = &.{},
    tool_call_id: ?[]u8 = null,

    fn deinit(self: *OwnedMessage, allocator: std.mem.Allocator) void {
        allocator.free(self.content);
        for (self.tool_calls) |*tc| tc.deinit(allocator);
        if (self.tool_calls.len > 0) allocator.free(self.tool_calls);
        if (self.tool_call_id) |id| allocator.free(id);
    }
};

const OwnedToolCall = struct {
    id: []u8,
    name: []u8,
    arguments: []u8,

    fn deinit(self: *OwnedToolCall, allocator: std.mem.Allocator) void {
        allocator.free(self.id);
        allocator.free(self.name);
        allocator.free(self.arguments);
    }
};

pub const ArithError = error{
    InvalidExpression,
    DivisionByZero,
};

/// Pure-Zig recursive-descent safe arithmetic evaluator (`+`, `-`, `*`, `/`, unary `-`, parentheses).
/// Zero shell invocation or external dependencies.
pub fn evalSafeArithmetic(expr: []const u8) ArithError!f64 {
    var p = ArithParser{ .src = expr };
    const val = try p.parseExpr();
    p.skipWs();
    if (p.pos != p.src.len) return error.InvalidExpression;
    if (!std.math.isFinite(val)) return error.InvalidExpression;
    return val;
}

const ArithParser = struct {
    src: []const u8,
    pos: usize = 0,
    depth: usize = 0,

    fn skipWs(self: *ArithParser) void {
        while (self.pos < self.src.len) : (self.pos += 1) {
            const c = self.src[self.pos];
            if (c != ' ' and c != '\t' and c != '\r' and c != '\n') break;
        }
    }

    fn parseExpr(self: *ArithParser) ArithError!f64 {
        if (self.depth > 32) return error.InvalidExpression;
        self.depth += 1;
        defer self.depth -= 1;

        var lhs = try self.parseTerm();
        while (true) {
            self.skipWs();
            if (self.pos >= self.src.len) break;
            const op = self.src[self.pos];
            if (op == '+' or op == '-') {
                self.pos += 1;
                const rhs = try self.parseTerm();
                lhs = if (op == '+') lhs + rhs else lhs - rhs;
            } else {
                break;
            }
        }
        return lhs;
    }

    fn parseTerm(self: *ArithParser) ArithError!f64 {
        var lhs = try self.parseFactor();
        while (true) {
            self.skipWs();
            if (self.pos >= self.src.len) break;
            const op = self.src[self.pos];
            if (op == '*' or op == '/') {
                self.pos += 1;
                const rhs = try self.parseFactor();
                if (op == '/') {
                    if (rhs == 0.0) return error.DivisionByZero;
                    lhs /= rhs;
                } else {
                    lhs *= rhs;
                }
            } else {
                break;
            }
        }
        return lhs;
    }

    fn parseFactor(self: *ArithParser) ArithError!f64 {
        self.skipWs();
        if (self.pos >= self.src.len) return error.InvalidExpression;
        const c = self.src[self.pos];
        if (c == '+') {
            self.pos += 1;
            return self.parseFactor();
        }
        if (c == '-') {
            self.pos += 1;
            return -(try self.parseFactor());
        }
        if (c == '(') {
            self.pos += 1;
            const v = try self.parseExpr();
            self.skipWs();
            if (self.pos >= self.src.len or self.src[self.pos] != ')') return error.InvalidExpression;
            self.pos += 1;
            return v;
        }
        const start = self.pos;
        var saw_digit = false;
        var saw_dot = false;
        while (self.pos < self.src.len) : (self.pos += 1) {
            const ch = self.src[self.pos];
            if (ch >= '0' and ch <= '9') {
                saw_digit = true;
            } else if (ch == '.' and !saw_dot) {
                saw_dot = true;
            } else {
                break;
            }
        }
        if (!saw_digit) return error.InvalidExpression;
        return std.fmt.parseFloat(f64, self.src[start..self.pos]) catch return error.InvalidExpression;
    }
};

/// Formats a Unix epoch seconds timestamp into ISO-8601 UTC (`YYYY-MM-DDTHH:MM:SSZ`).
pub fn formatUtcIso8601(epoch_sec: i64, buf: *[32]u8) []const u8 {
    const clamped: u64 = if (epoch_sec < 0) 0 else @intCast(epoch_sec);
    const es = std.time.epoch.EpochSeconds{ .secs = clamped };
    const day_secs = es.getDaySeconds();
    const epoch_day = es.getEpochDay();
    const year_day = epoch_day.calculateYearDay();
    const month_day = year_day.calculateMonthDay();
    return std.fmt.bufPrint(
        buf,
        "{d:0>4}-{d:0>2}-{d:0>2}T{d:0>2}:{d:0>2}:{d:0>2}Z",
        .{
            year_day.year,
            month_day.month.numeric(),
            month_day.day_index + 1,
            day_secs.getHoursIntoDay(),
            day_secs.getMinutesIntoHour(),
            day_secs.getSecondsIntoMinute(),
        },
    ) catch "1970-01-01T00:00:00Z";
}

/// Executes one of the safe built-in local tools (`calculate` or `get_utc_time`) and returns
/// a compact JSON result string.
pub fn executeBuiltinTool(
    allocator: std.mem.Allocator,
    io: Io,
    tool_name: []const u8,
    arguments_json: []const u8,
) ![]u8 {
    if (std.mem.eql(u8, tool_name, "get_utc_time")) {
        const now_ts = Io.Timestamp.now(io, .real);
        const secs: i64 = @intCast(@divFloor(now_ts.nanoseconds, std.time.ns_per_s));
        var ts_buf: [32]u8 = undefined;
        const iso = formatUtcIso8601(secs, &ts_buf);
        return std.fmt.allocPrint(allocator, "{{\"utc_time\":\"{s}\",\"unix_seconds\":{d}}}", .{ iso, secs });
    }

    if (std.mem.eql(u8, tool_name, "calculate")) {
        var expr: []const u8 = "137 * 29 + 42";
        var parsed_opt = std.json.parseFromSlice(std.json.Value, allocator, arguments_json, .{}) catch null;
        defer if (parsed_opt) |*p| p.deinit();
        if (parsed_opt) |p| {
            if (p.value == .object) {
                if (p.value.object.get("expression")) |ev| {
                    if (ev == .string and ev.string.len > 0) {
                        expr = ev.string;
                    }
                } else {
                    var it = p.value.object.iterator();
                    if (it.next()) |kv| {
                        if (kv.value_ptr.* == .string and kv.value_ptr.string.len > 0) {
                            expr = kv.value_ptr.string;
                        }
                    }
                }
            }
        }
        const val = evalSafeArithmetic(expr) catch {
            var out: std.ArrayList(u8) = .empty;
            errdefer out.deinit(allocator);
            try out.appendSlice(allocator, "{\"error\":\"invalid_expression\",\"expression\":");
            try template.appendJsonQuotedString(&out, allocator, expr);
            try out.append(allocator, '}');
            return out.toOwnedSlice(allocator);
        };
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(allocator);
        try out.appendSlice(allocator, "{\"expression\":");
        try template.appendJsonQuotedString(&out, allocator, expr);
        try out.appendSlice(allocator, ",\"result\":");
        var nbuf: [64]u8 = undefined;
        if (@floor(val) == val and @abs(val) < 1e15) {
            const iv: i64 = @intFromFloat(val);
            const s = std.fmt.bufPrint(&nbuf, "{d}", .{iv}) catch unreachable;
            try out.appendSlice(allocator, s);
        } else {
            const s = std.fmt.bufPrint(&nbuf, "{d:.6}", .{val}) catch unreachable;
            try out.appendSlice(allocator, s);
        }
        try out.append(allocator, '}');
        return out.toOwnedSlice(allocator);
    }

    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    try out.appendSlice(allocator, "{\"error\":\"unknown_tool\",\"name\":");
    try template.appendJsonQuotedString(&out, allocator, tool_name);
    try out.append(allocator, '}');
    return out.toOwnedSlice(allocator);
}

const TurnOutput = struct {
    content: []u8,
    tool_calls: []tool_parser.ParsedToolCall,
    prompt_tokens: usize,
    cached_tokens: usize,
    completion_tokens: usize,

    fn deinit(self: *TurnOutput, allocator: std.mem.Allocator) void {
        allocator.free(self.content);
        for (self.tool_calls) |*tc| tc.deinit(allocator);
        allocator.free(self.tool_calls);
    }
};

fn runSingleTurn(
    allocator: std.mem.Allocator,
    session: *metal.MetalSession,
    tokenizer: *const model.Tokenizer,
    vocab_table: *const json_mask.VocabByteTable,
    prefix_cache: *prefix_cache_mod.CoarsePrefixCache,
    chat_template: ?*const template.ChatTemplate,
    history: []const OwnedMessage,
    tools: []const template.ToolDefinition,
    tool_choice: template.ToolChoice,
    max_tokens: usize,
    stream_out: ?*Io.Writer,
) !TurnOutput {
    const view_msgs = try allocator.alloc(template.ChatMessage, history.len);
    defer allocator.free(view_msgs);

    var tc_views_storage: std.ArrayList([]template.ToolCall) = .empty;
    defer {
        for (tc_views_storage.items) |slice| allocator.free(slice);
        tc_views_storage.deinit(allocator);
    }

    for (history, 0..) |m, i| {
        var tcs: []template.ToolCall = &.{};
        if (m.tool_calls.len > 0) {
            tcs = try allocator.alloc(template.ToolCall, m.tool_calls.len);
            for (m.tool_calls, 0..) |otc, j| {
                tcs[j] = .{ .id = otc.id, .name = otc.name, .arguments = otc.arguments };
            }
            try tc_views_storage.append(allocator, tcs);
        }
        view_msgs[i] = .{
            .role = m.role,
            .content = m.content,
            .tool_calls = tcs,
            .tool_call_id = m.tool_call_id,
        };
    }

    var formatted = try template.renderChatPrompt(allocator, view_msgs, tools, tool_choice, .{
        .chat_template = chat_template,
        .add_generation_prompt = true,
    });
    defer formatted.deinit(allocator);

    const prompt_ids = try tokenizer.encodeWithSpans(allocator, formatted.text, formatted.spans, .{});
    defer allocator.free(prompt_ids);

    const cfg = &session.weights.config;
    const meta_stride = try cfg.cumStride(cfg.num_levels);
    const need_idx_k = session.effectiveSparseRecallK() > 0;
    const match_opt = prefix_cache.matchLongestAligned(prompt_ids, meta_stride, session.kv_precision, need_idx_k);

    var maybe_mask: ?json_mask.ConstrainedJsonMask = null;
    defer if (maybe_mask) |*m| m.deinit();

    const parse_tools = tools.len > 0 and tool_choice != .none;
    const declared_names = try allocator.alloc([]const u8, tools.len);
    defer allocator.free(declared_names);
    const tool_specs = try allocator.alloc(json_mask.ToolConstraintSpec, tools.len);
    defer allocator.free(tool_specs);
    for (tools, 0..) |t, i| {
        declared_names[i] = t.name;
        tool_specs[i] = .{ .name = t.name, .parameters_json = t.parameters_json };
    }

    const xml_tool_template = if (chat_template) |ct| ct.usesXmlToolCalls() else false;
    if (parse_tools and !xml_tool_template) {
        switch (tool_choice) {
            .required => {
                maybe_mask = try json_mask.ConstrainedJsonMask.initWithOptions(allocator, vocab_table, .tool_call_required, .{
                    .tools = tool_specs,
                    .prompt_opened_think = formatted.prompt_opened_think,
                }, max_tokens);
            },
            .function => |fn_name| {
                var single = [1]json_mask.ToolConstraintSpec{.{ .name = fn_name, .parameters_json = null }};
                for (tools) |t| {
                    if (std.mem.eql(u8, t.name, fn_name)) {
                        single[0].parameters_json = t.parameters_json;
                        break;
                    }
                }
                maybe_mask = try json_mask.ConstrainedJsonMask.initWithOptions(allocator, vocab_table, .tool_call_required, .{
                    .tools = &single,
                    .prompt_opened_think = formatted.prompt_opened_think,
                }, max_tokens);
            },
            .auto => {
                maybe_mask = try json_mask.ConstrainedJsonMask.initWithOptions(allocator, vocab_table, .tool_call_auto, .{
                    .tools = tool_specs,
                    .prompt_opened_think = formatted.prompt_opened_think,
                }, max_tokens);
            },
            .none => {},
        }
    }

    session.setLogitProcessor(if (maybe_mask) |*m| m.logitProcessor() else null);
    defer session.setLogitProcessor(null);

    const should_capture = prompt_ids.len >= meta_stride and
        (match_opt == null or (prompt_ids.len / meta_stride) * meta_stride > match_opt.?.matched_tokens);
    var captured: ?metal.MetalPrefixSnapshot = null;
    errdefer if (captured) |*c| c.deinit();

    try session.prefillWithPrefixCache(
        prompt_ids,
        if (match_opt) |m| m.snapshot else null,
        if (match_opt) |m| m.matched_tokens else 0,
        if (should_capture) &captured else null,
    );
    const cached_tokens = session.last_prefill_cached_tokens;

    if (captured) |snap| {
        captured = null;
        try prefix_cache.insert(snap);
    }

    var parser = try tool_parser.StreamParser.initWithOptions(allocator, .{
        .include_chat_stops = true,
        .parse_tool_calls = parse_tools,
        .declared_tools = if (parse_tools) declared_names else &.{},
        .prompt_opened_think = formatted.prompt_opened_think,
        .parse_reasoning = true,
        .enable_repetition_guard = true,
    });
    defer parser.deinit();

    var content_buf: std.ArrayList(u8) = .empty;
    errdefer content_buf.deinit(allocator);
    var calls_buf: std.ArrayList(tool_parser.ParsedToolCall) = .empty;
    errdefer {
        for (calls_buf.items) |*tc| tc.deinit(allocator);
        calls_buf.deinit(allocator);
    }

    const specials = vocab_table.specials;
    var completion_tokens: usize = 0;

    for (0..max_tokens) |_| {
        if (session.counters.eos_hit or session.counters.tokens_ingested >= session.config.max_context_tokens) break;
        const step = try session.stepToken();
        completion_tokens += 1;
        if (step.is_eos or specials.isStopTokenId(step.token)) break;

        const raw = try tokenizer.decodeWithOptions(allocator, &.{step.token}, .{ .skip_special_tokens = false });
        defer allocator.free(raw);

        var delta = try parser.pushBytes(raw);
        defer delta.deinit(allocator);
        if (delta.content.len > 0) {
            try content_buf.appendSlice(allocator, delta.content);
            if (stream_out) |w| {
                try w.writeAll(delta.content);
                try w.flush();
            }
        }
        for (delta.tool_calls) |tc| {
            try calls_buf.append(allocator, .{
                .id = try allocator.dupe(u8, tc.id),
                .name = try allocator.dupe(u8, tc.name),
                .arguments = try allocator.dupe(u8, tc.arguments),
            });
        }
        if (delta.stopped) break;
    }

    var final_delta = try parser.finish();
    defer final_delta.deinit(allocator);
    if (final_delta.content.len > 0) {
        try content_buf.appendSlice(allocator, final_delta.content);
        if (stream_out) |w| {
            try w.writeAll(final_delta.content);
            try w.flush();
        }
    }
    for (final_delta.tool_calls) |tc| {
        try calls_buf.append(allocator, .{
            .id = try allocator.dupe(u8, tc.id),
            .name = try allocator.dupe(u8, tc.name),
            .arguments = try allocator.dupe(u8, tc.arguments),
        });
    }

    return .{
        .content = try content_buf.toOwnedSlice(allocator),
        .tool_calls = try calls_buf.toOwnedSlice(allocator),
        .prompt_tokens = prompt_ids.len,
        .cached_tokens = cached_tokens,
        .completion_tokens = completion_tokens,
    };
}

/// Runs the automated multi-turn `--demo-tools` workflow on an initialized `MetalSession`:
/// Turn 1: prompt -> constrained JSON tool call (`calculate` / `get_utc_time`) -> local tool exec
/// Turn 2: injects `<tool_response>` -> hits coarse prefix cache (`cached_tokens > 0`) -> final answer!
pub fn runDemoToolsWorkflow(
    allocator: std.mem.Allocator,
    io: Io,
    session: *metal.MetalSession,
    tokenizer: *const model.Tokenizer,
    vocab_table: *const json_mask.VocabByteTable,
    prefix_cache: *prefix_cache_mod.CoarsePrefixCache,
    system_prompt: []const u8,
    max_tokens: usize,
    out: *Io.Writer,
) !DemoToolsSummary {
    return runDemoToolsWorkflowWithTemplate(
        allocator,
        io,
        session,
        tokenizer,
        vocab_table,
        prefix_cache,
        null,
        system_prompt,
        max_tokens,
        out,
    );
}

pub fn runDemoToolsWorkflowWithTemplate(
    allocator: std.mem.Allocator,
    io: Io,
    session: *metal.MetalSession,
    tokenizer: *const model.Tokenizer,
    vocab_table: *const json_mask.VocabByteTable,
    prefix_cache: *prefix_cache_mod.CoarsePrefixCache,
    chat_template: ?*const template.ChatTemplate,
    system_prompt: []const u8,
    max_tokens: usize,
    out: *Io.Writer,
) !DemoToolsSummary {
    var history: std.ArrayList(OwnedMessage) = .empty;
    defer {
        for (history.items) |*m| m.deinit(allocator);
        history.deinit(allocator);
    }

    try history.append(allocator, .{
        .role = .system,
        .content = try allocator.dupe(u8, system_prompt),
    });

    const user_prompt = "Calculate 137 * 29 + 42 using the calculate tool, then explain the final answer concisely.";
    try history.append(allocator, .{
        .role = .user,
        .content = try allocator.dupe(u8, user_prompt),
    });

    try out.print("=== Refract Multi-Turn Tool-Calling Demo ===\n", .{});
    try out.print("[user] {s}\n", .{user_prompt});
    try out.flush();

    var turn1 = try runSingleTurn(
        allocator,
        session,
        tokenizer,
        vocab_table,
        prefix_cache,
        chat_template,
        history.items,
        &BUILTIN_DEMO_TOOLS,
        .{ .function = "calculate" },
        @max(max_tokens, 96),
        null,
    );
    defer turn1.deinit(allocator);

    var summary = DemoToolsSummary{
        .turn1_tokens = turn1.completion_tokens,
    };

    try out.print("[turn1] prompt_tokens={d} cached_tokens={d} completion_tokens={d} tool_calls={d}\n", .{
        turn1.prompt_tokens,
        turn1.cached_tokens,
        turn1.completion_tokens,
        turn1.tool_calls.len,
    });

    var owned_calls = try allocator.alloc(OwnedToolCall, turn1.tool_calls.len);
    var oc_init: usize = 0;
    var owned_calls_transferred = false;
    errdefer if (!owned_calls_transferred) {
        for (owned_calls[0..oc_init]) |*tc| tc.deinit(allocator);
        allocator.free(owned_calls);
    };
    for (turn1.tool_calls, 0..) |tc, i| {
        owned_calls[i] = .{
            .id = try allocator.dupe(u8, tc.id),
            .name = try allocator.dupe(u8, tc.name),
            .arguments = try allocator.dupe(u8, tc.arguments),
        };
        oc_init += 1;
    }

    const asst_content = try allocator.dupe(u8, turn1.content);
    var asst_transferred = false;
    errdefer if (!asst_transferred) allocator.free(asst_content);

    try history.append(allocator, .{
        .role = .assistant,
        .content = asst_content,
        .tool_calls = owned_calls,
    });
    owned_calls_transferred = true;
    asst_transferred = true;

    for (turn1.tool_calls) |tc| {
        try out.print("[tool_call] id={s} name={s} arguments={s}\n", .{ tc.id, tc.name, tc.arguments });
        const result_json = try executeBuiltinTool(allocator, io, tc.name, tc.arguments);
        var res_transferred = false;
        errdefer if (!res_transferred) allocator.free(result_json);
        try out.print("[tool_result] {s}\n", .{result_json});
        const tc_id_copy = try allocator.dupe(u8, tc.id);
        var tc_id_transferred = false;
        errdefer if (!tc_id_transferred) allocator.free(tc_id_copy);
        try history.append(allocator, .{
            .role = .tool,
            .content = result_json,
            .tool_call_id = tc_id_copy,
        });
        res_transferred = true;
        tc_id_transferred = true;
        summary.tool_calls_executed += 1;
    }
    try out.flush();

    try out.print("[assistant] ", .{});
    try out.flush();
    var turn2 = try runSingleTurn(
        allocator,
        session,
        tokenizer,
        vocab_table,
        prefix_cache,
        chat_template,
        history.items,
        &BUILTIN_DEMO_TOOLS,
        .none,
        max_tokens,
        out,
    );
    defer turn2.deinit(allocator);
    try out.print("\n", .{});

    const cs = prefix_cache.stats();
    summary.turn2_tokens = turn2.completion_tokens;
    summary.prefix_cache_hits = cs.hits;
    summary.cached_prompt_tokens = cs.cached_prompt_tokens;

    try out.print(
        "[turn2] prompt_tokens={d} cached_tokens={d} completion_tokens={d} prefix_cache_hits={d} cache_entries={d}\n",
        .{ turn2.prompt_tokens, turn2.cached_tokens, turn2.completion_tokens, cs.hits, cs.entries },
    );
    try out.flush();
    return summary;
}

/// Interactive local REPL (`refract chat`) maintaining multi-turn conversation history,
/// coarse prefix caching, and optional safe local tool execution.
pub fn runInteractiveRepl(
    allocator: std.mem.Allocator,
    io: Io,
    session: *metal.MetalSession,
    tokenizer: *const model.Tokenizer,
    vocab_table: *const json_mask.VocabByteTable,
    prefix_cache: *prefix_cache_mod.CoarsePrefixCache,
    opts: ChatOpts,
    out: *Io.Writer,
) !void {
    return runInteractiveReplWithTemplate(
        allocator,
        io,
        session,
        tokenizer,
        vocab_table,
        prefix_cache,
        null,
        opts,
        out,
    );
}

pub fn runInteractiveReplWithTemplate(
    allocator: std.mem.Allocator,
    io: Io,
    session: *metal.MetalSession,
    tokenizer: *const model.Tokenizer,
    vocab_table: *const json_mask.VocabByteTable,
    prefix_cache: *prefix_cache_mod.CoarsePrefixCache,
    chat_template: ?*const template.ChatTemplate,
    opts: ChatOpts,
    out: *Io.Writer,
) !void {
    var history: std.ArrayList(OwnedMessage) = .empty;
    defer {
        for (history.items) |*m| m.deinit(allocator);
        history.deinit(allocator);
    }

    try history.append(allocator, .{
        .role = .system,
        .content = try allocator.dupe(u8, opts.system_prompt),
    });

    try out.print("Refract Interactive Chat (commands: /reset, /stats, /exit)\n", .{});
    if (opts.enable_tools) {
        try out.print("Tools enabled: calculate, get_utc_time\n", .{});
    }
    try out.flush();

    var stdin_buf: [4096]u8 = undefined;
    var stdin_fr: Io.File.Reader = .init(.stdin(), io, &stdin_buf);
    const stdin = &stdin_fr.interface;

    while (true) {
        try out.print("\nyou> ", .{});
        try out.flush();

        const raw_line = stdin.takeDelimiter('\n') catch |err| switch (err) {
            error.StreamTooLong => {
                try out.print("(input line too long)\n", .{});
                continue;
            },
            else => break,
        } orelse break;

        const line = std.mem.trim(u8, raw_line, " \t\r\n");
        if (line.len == 0) continue;
        if (std.mem.eql(u8, line, "/exit") or std.mem.eql(u8, line, "/quit")) break;
        if (std.mem.eql(u8, line, "/reset")) {
            for (history.items) |*m| m.deinit(allocator);
            history.clearRetainingCapacity();
            try history.append(allocator, .{
                .role = .system,
                .content = try allocator.dupe(u8, opts.system_prompt),
            });
            try out.print("(conversation reset)\n", .{});
            continue;
        }
        if (std.mem.eql(u8, line, "/stats")) {
            const cs = prefix_cache.stats();
            try out.print(
                "(prefix_cache: entries={d} hits={d} misses={d} cached_tokens={d} gpu_bytes={d})\n",
                .{ cs.entries, cs.hits, cs.misses, cs.cached_prompt_tokens, cs.gpu_bytes },
            );
            continue;
        }

        try history.append(allocator, .{
            .role = .user,
            .content = try allocator.dupe(u8, line),
        });

        const active_tools: []const template.ToolDefinition = if (opts.enable_tools) &BUILTIN_DEMO_TOOLS else &.{};
        var round: usize = 0;
        while (round < 4) : (round += 1) {
            try out.print("assistant> ", .{});
            try out.flush();

            var turn = try runSingleTurn(
                allocator,
                session,
                tokenizer,
                vocab_table,
                prefix_cache,
                chat_template,
                history.items,
                active_tools,
                if (opts.enable_tools) .auto else .none,
                opts.max_tokens,
                out,
            );
            defer turn.deinit(allocator);
            try out.print("\n", .{});

            var owned_calls = try allocator.alloc(OwnedToolCall, turn.tool_calls.len);
            var oc_init: usize = 0;
            var oc_transferred = false;
            errdefer if (!oc_transferred) {
                for (owned_calls[0..oc_init]) |*tc| tc.deinit(allocator);
                allocator.free(owned_calls);
            };
            for (turn.tool_calls, 0..) |tc, i| {
                owned_calls[i] = .{
                    .id = try allocator.dupe(u8, tc.id),
                    .name = try allocator.dupe(u8, tc.name),
                    .arguments = try allocator.dupe(u8, tc.arguments),
                };
                oc_init += 1;
            }
            const asst_c = try allocator.dupe(u8, turn.content);
            var asst_c_transferred = false;
            errdefer if (!asst_c_transferred) allocator.free(asst_c);
            try history.append(allocator, .{
                .role = .assistant,
                .content = asst_c,
                .tool_calls = owned_calls,
            });
            oc_transferred = true;
            asst_c_transferred = true;

            if (turn.tool_calls.len == 0) break;

            for (turn.tool_calls) |tc| {
                const res = try executeBuiltinTool(allocator, io, tc.name, tc.arguments);
                var res_transferred = false;
                errdefer if (!res_transferred) allocator.free(res);
                try out.print("[tool:{s}] {s}\n", .{ tc.name, res });
                const tc_id_copy = try allocator.dupe(u8, tc.id);
                var tc_id_transferred = false;
                errdefer if (!tc_id_transferred) allocator.free(tc_id_copy);
                try history.append(allocator, .{
                    .role = .tool,
                    .content = res,
                    .tool_call_id = tc_id_copy,
                });
                res_transferred = true;
                tc_id_transferred = true;
            }
        }
    }
}
