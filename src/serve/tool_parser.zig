const std = @import("std");
const template = @import("template.zig");

pub const TOOL_OPEN_TAG = "<tool_call>";
pub const TOOL_CLOSE_TAG = "</tool_call>";
pub const LLAMA_PYTHON_TAG = "<|python_tag|>";
pub const LLAMA_EOM_TAG = "<|eom_id|>";
pub const MISTRAL_TOOL_TAG = "[TOOL_CALLS]";
pub const MUSE_ATEM_OPEN_TAG = "<atem:function_calls>";
pub const MUSE_ATEM_CLOSE_TAG = "</atem:function_calls>";
pub const MUSE_SELF_OPEN_TAG = "to=self<|message|>";
pub const MUSE_EOM_TAG = "<|eom|>";
pub const MUSE_START_TAG = "<|start|>";
pub const MUSE_MESSAGE_TAG = "<|message|>";

pub const THINK_OPEN_TAG = "<think>";
pub const THINK_PREFIX_SUFFIXED = "<think:";
pub const THINK_CLOSE_TAG = "</think>";
pub const GEMMA_THOUGHT_OPEN = "<|channel>thought";
pub const GEMMA_THOUGHT_CLOSE = "<channel|>";

pub const DEFAULT_CHAT_STOP_SEQUENCES = [_][]const u8{
    "<|im_end|>",
    "<|endoftext|>",
    "<|eot_id|>",
    "<|eot|>",
    "<|end_of_text|>",
};

const REP_WINDOW_BYTES: usize = 2048;
const REP_CHECK_STRIDE_BYTES: usize = 24;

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
    reasoning_content: []u8 = &.{},
    tool_calls: []ParsedToolCall,
    stopped: bool,
    repetition_loop_detected: bool = false,
    think_loop_recovered: bool = false,
    truncated_tool_call: bool = false,

    pub fn deinit(self: *StreamDelta, allocator: std.mem.Allocator) void {
        if (self.content.len > 0) allocator.free(self.content);
        if (self.reasoning_content.len > 0) allocator.free(self.reasoning_content);
        for (self.tool_calls) |*tc| tc.deinit(allocator);
        if (self.tool_calls.len > 0) allocator.free(self.tool_calls);
        self.content = &.{};
        self.reasoning_content = &.{};
        self.tool_calls = &.{};
    }
};

/// Borrowed zero-allocation delta view valid until the next `StreamParser` call or `deinit()`.
pub const StreamDeltaView = struct {
    content: []const u8 = &.{},
    reasoning_content: []const u8 = &.{},
    tool_calls: []const ParsedToolCall = &.{},
    stopped: bool = false,
    repetition_loop_detected: bool = false,
    think_loop_recovered: bool = false,
    truncated_tool_call: bool = false,
};

pub const ParamSchemaType = enum {
    any,
    string,
    boolean,
    integer,
    number,
    object,
    array,
};

const ToolParamSchema = struct {
    tool_name: []u8,
    param_name: []u8,
    param_type: ParamSchemaType,

    fn deinit(self: *ToolParamSchema, allocator: std.mem.Allocator) void {
        allocator.free(self.tool_name);
        allocator.free(self.param_name);
    }
};

pub const StreamParserOptions = struct {
    user_stops: []const []const u8 = &.{},
    include_chat_stops: bool = true,
    parse_tool_calls: bool = false,
    /// Declared tool names for validation when `parse_tool_calls == true` (empty = accept any valid name).
    declared_tools: []const []const u8 = &.{},
    /// Optional declared tool schemas for schema-aware XML parameter coercion.
    tool_schemas: []const template.ToolDefinition = &.{},
    /// Seed `in_think_block` strictly from `formatted.prompt_opened_think` (NEVER from request `enable_thinking`).
    prompt_opened_think: bool = false,
    /// Enables O(N) `<think>` / `<think:...>` / `<|channel>thought` reasoning separation.
    parse_reasoning: bool = true,
    /// Enables span-gated cyclic repetition-loop detection & recovery.
    enable_repetition_guard: bool = true,
    /// Prefix for generated tool call IDs (e.g. `"call_"` or `"call_<req>_"`) to keep IDs unique across turns.
    call_id_prefix: []const u8 = "call_",
};

const ParserState = enum {
    normal,
    in_think,
    in_tool_call,
    stopped,
};

const ToolDialect = enum {
    hermes_xml_or_json, // <tool_call> ... </tool_call>
    llama_python, // <|python_tag|> ... (<|eom_id|> / stop / EOS)
    mistral_json, // [TOOL_CALLS] [...] or {...}
    muse_atem, // <atem:function_calls><atem:invoke name="..."><atem:parameter name="...">...</atem:parameter></atem:invoke></atem:function_calls>
};

const ThinkStyle = enum {
    xml_think, // <think> / <think:...> ... </think>
    gemma_channel, // <|channel>thought ... <channel|>
    muse_self, // to=self<|message|> ... <|eom|>
    prompt_opened, // seeded from `prompt_opened_think`: accept either `</think>` or `<channel|>`
};

/// O(N) cursor-based streaming parser with:
/// - UTF-8 split-byte safety
/// - `<think>`, `<think:...>`, and Gemma `<|channel>thought` reasoning separation
/// - Unified multi-family tool-call hold gate & parser (Hermes XML `<function=...>` before JSON,
///   Hermes JSON, Llama-3 `<|python_tag|>`, Mistral `[TOOL_CALLS]`)
/// - Tolerant JSON repair + strict JSON re-validation + truncation salvage
/// - Span-gated repetition-loop guard with single think-block recovery
/// Platform-independent (zero Metal/GPU imports).
pub const StreamParser = struct {
    allocator: std.mem.Allocator,
    chat_stops: [][]u8,
    user_stops: [][]u8,
    declared_tools: [][]u8,
    param_schemas: []ToolParamSchema = &.{},
    parse_tool_calls: bool,
    parse_reasoning: bool,
    enable_repetition_guard: bool,
    normal_trigger_bytes: [256]bool = @splat(false),
    max_tool_boundary_len: usize = 0,

    state: ParserState = .normal,
    think_style: ThinkStyle = .xml_think,
    tool_dialect: ToolDialect = .hermes_xml_or_json,
    utf8_pending: [4]u8 = @splat(0),
    utf8_pending_len: usize = 0,

    holdback: std.ArrayList(u8) = .empty,
    think_holdback: std.ArrayList(u8) = .empty,
    tool_buf: std.ArrayList(u8) = .empty,
    tool_scan_pos: usize = 0,
    mistral_json_pos: usize = 0,
    mistral_json_depth: usize = 0,
    mistral_json_in_str: bool = false,
    mistral_json_esc: bool = false,
    mistral_json_started: bool = false,
    mistral_json_invalid: bool = false,
    // Double-sized sliding window for O(1) amortized repetition tracking with zero per-token shifts/allocs.
    rep_ring: [2 * REP_WINDOW_BYTES]u8 = undefined,
    rep_start: usize = 0,
    rep_end: usize = 0,
    rep_bytes_since_check: usize = 0,
    tool_rep_checked_len: usize = 0,
    // Persistent reusable scratch buffers eliminating per-token heap alloc/free churn.
    utf8_in_scratch: std.ArrayList(u8) = .empty,
    utf8_out_scratch: std.ArrayList(u8) = .empty,
    out_content_scratch: std.ArrayList(u8) = .empty,
    out_reasoning_scratch: std.ArrayList(u8) = .empty,
    out_calls_scratch: std.ArrayList(ParsedToolCall) = .empty,

    call_id_prefix_buf: [32]u8 = @splat(0),
    call_id_prefix_len: usize = 0,
    next_call_index: usize = 1,
    total_tool_calls_emitted: usize = 0,
    reasoning_tokens: usize = 0,
    think_loop_recovered_once: bool = false,
    repetition_loop_stopped: bool = false,
    truncated_tool_call: bool = false,
    trim_post_think_newlines: bool = false,
    matched_stop: ?[]u8 = null,

    pub fn initWithOptions(
        allocator: std.mem.Allocator,
        opts: StreamParserOptions,
    ) std.mem.Allocator.Error!StreamParser {
        var cstops: std.ArrayList([]u8) = .empty;
        errdefer {
            for (cstops.items) |s| allocator.free(s);
            cstops.deinit(allocator);
        }
        if (opts.include_chat_stops) {
            for (DEFAULT_CHAT_STOP_SEQUENCES) |s| {
                try appendUniqueString(allocator, &cstops, s);
            }
        }

        var ustops: std.ArrayList([]u8) = .empty;
        errdefer {
            for (ustops.items) |s| allocator.free(s);
            ustops.deinit(allocator);
        }
        for (opts.user_stops) |s| {
            if (s.len > 0) try appendUniqueString(allocator, &ustops, s);
        }

        var dtools: std.ArrayList([]u8) = .empty;
        errdefer {
            for (dtools.items) |s| allocator.free(s);
            dtools.deinit(allocator);
        }
        for (opts.declared_tools) |t| {
            if (t.len > 0) try appendUniqueString(allocator, &dtools, t);
        }

        var pschemas: std.ArrayList(ToolParamSchema) = .empty;
        errdefer {
            for (pschemas.items) |*ps| ps.deinit(allocator);
            pschemas.deinit(allocator);
        }
        for (opts.tool_schemas) |td| {
            try collectToolParamSchemas(allocator, td, &pschemas);
        }

        var prefix_buf: [32]u8 = @splat(0);
        const eff_prefix = if (opts.call_id_prefix.len > 0) opts.call_id_prefix else "call_";
        const prefix_len: usize = @min(eff_prefix.len, prefix_buf.len);
        @memcpy(prefix_buf[0..prefix_len], eff_prefix[0..prefix_len]);

        var trigger_bytes: [256]bool = @splat(false);
        trigger_bytes['<'] = true;
        trigger_bytes['='] = true;
        if (opts.parse_tool_calls) trigger_bytes['['] = true;

        var max_tool_boundary: usize = @max(
            @max(TOOL_CLOSE_TAG.len, LLAMA_EOM_TAG.len),
            MUSE_ATEM_CLOSE_TAG.len,
        );
        for (cstops.items) |s| {
            if (s.len > 0) trigger_bytes[s[0]] = true;
            max_tool_boundary = @max(max_tool_boundary, s.len);
        }
        for (ustops.items) |s| {
            if (s.len > 0) trigger_bytes[s[0]] = true;
            max_tool_boundary = @max(max_tool_boundary, s.len);
        }

        return .{
            .allocator = allocator,
            .chat_stops = try cstops.toOwnedSlice(allocator),
            .user_stops = try ustops.toOwnedSlice(allocator),
            .declared_tools = try dtools.toOwnedSlice(allocator),
            .param_schemas = try pschemas.toOwnedSlice(allocator),
            .parse_tool_calls = opts.parse_tool_calls,
            .parse_reasoning = opts.parse_reasoning,
            .enable_repetition_guard = opts.enable_repetition_guard,
            .normal_trigger_bytes = trigger_bytes,
            .max_tool_boundary_len = max_tool_boundary,
            .state = if (opts.prompt_opened_think and opts.parse_reasoning) .in_think else .normal,
            .think_style = if (opts.prompt_opened_think and opts.parse_reasoning) .prompt_opened else .xml_think,
            .call_id_prefix_buf = prefix_buf,
            .call_id_prefix_len = prefix_len,
        };
    }

    pub fn deinit(self: *StreamParser) void {
        for (self.chat_stops) |s| self.allocator.free(s);
        self.allocator.free(self.chat_stops);
        for (self.user_stops) |s| self.allocator.free(s);
        self.allocator.free(self.user_stops);
        for (self.declared_tools) |s| self.allocator.free(s);
        self.allocator.free(self.declared_tools);
        for (self.param_schemas) |*ps| ps.deinit(self.allocator);
        if (self.param_schemas.len > 0) self.allocator.free(self.param_schemas);
        self.holdback.deinit(self.allocator);
        self.think_holdback.deinit(self.allocator);
        self.tool_buf.deinit(self.allocator);
        self.utf8_in_scratch.deinit(self.allocator);
        self.utf8_out_scratch.deinit(self.allocator);
        self.out_content_scratch.deinit(self.allocator);
        self.out_reasoning_scratch.deinit(self.allocator);
        for (self.out_calls_scratch.items) |*tc| tc.deinit(self.allocator);
        self.out_calls_scratch.deinit(self.allocator);
        if (self.matched_stop) |ms| self.allocator.free(ms);
        self.chat_stops = &.{};
        self.user_stops = &.{};
        self.declared_tools = &.{};
        self.param_schemas = &.{};
        self.matched_stop = null;
    }

    pub fn isStopped(self: *const StreamParser) bool {
        return self.state == .stopped;
    }

    pub fn isInThinkBlock(self: *const StreamParser) bool {
        return self.state == .in_think;
    }

    pub fn isInToolCall(self: *const StreamParser) bool {
        return self.state == .in_tool_call;
    }

    pub fn hasEmittedToolCalls(self: *const StreamParser) bool {
        return self.total_tool_calls_emitted > 0;
    }

    pub fn reasoningTokenCount(self: *const StreamParser) usize {
        return self.reasoning_tokens;
    }

    pub fn wasRepetitionStopped(self: *const StreamParser) bool {
        return self.repetition_loop_stopped;
    }

    pub fn hadTruncatedToolCall(self: *const StreamParser) bool {
        return self.truncated_tool_call;
    }

    fn clearBorrowedOutputs(self: *StreamParser) void {
        self.out_content_scratch.clearRetainingCapacity();
        self.out_reasoning_scratch.clearRetainingCapacity();
        for (self.out_calls_scratch.items) |*tc| tc.deinit(self.allocator);
        self.out_calls_scratch.clearRetainingCapacity();
    }

    fn pushBytesInto(
        self: *StreamParser,
        raw_bytes: []const u8,
        out_content: *std.ArrayList(u8),
        out_reasoning: *std.ArrayList(u8),
        out_calls: *std.ArrayList(ParsedToolCall),
        rep_detected: *bool,
        think_recovered: *bool,
    ) std.mem.Allocator.Error!void {
        if (self.state == .stopped or raw_bytes.len == 0) return;
        // Zero-copy fast path: 99%+ of tokens have no split UTF-8 carryover and are valid UTF-8.
        if (self.utf8_pending_len == 0 and std.unicode.utf8ValidateSlice(raw_bytes)) {
            try self.processValidText(
                raw_bytes,
                out_content,
                out_reasoning,
                out_calls,
                rep_detected,
                think_recovered,
            );
            return;
        }
        self.utf8_out_scratch.clearRetainingCapacity();
        try self.consumeUtf8Bytes(raw_bytes, false, &self.utf8_out_scratch);
        if (self.utf8_out_scratch.items.len > 0) {
            try self.processValidText(
                self.utf8_out_scratch.items,
                out_content,
                out_reasoning,
                out_calls,
                rep_detected,
                think_recovered,
            );
        }
    }

    /// Zero-allocation token push returning borrowed slices backed by reusable parser buffers.
    /// Slices remain valid until the next push/finish call or `deinit()`.
    pub fn pushTokenBytesBorrowed(self: *StreamParser, raw_bytes: []const u8) std.mem.Allocator.Error!StreamDeltaView {
        const started_in_think = self.state == .in_think;
        self.clearBorrowedOutputs();
        var rep_detected = false;
        var think_recovered = false;
        try self.pushBytesInto(
            raw_bytes,
            &self.out_content_scratch,
            &self.out_reasoning_scratch,
            &self.out_calls_scratch,
            &rep_detected,
            &think_recovered,
        );
        if (started_in_think or self.out_reasoning_scratch.items.len > 0 or self.state == .in_think) {
            if (raw_bytes.len > 0) self.reasoning_tokens += 1;
        }
        return .{
            .content = self.out_content_scratch.items,
            .reasoning_content = self.out_reasoning_scratch.items,
            .tool_calls = self.out_calls_scratch.items,
            .stopped = self.state == .stopped,
            .repetition_loop_detected = rep_detected,
            .think_loop_recovered = think_recovered,
            .truncated_tool_call = false,
        };
    }

    /// Feeds one decoded token's bytes and accurately accounts `reasoning_tokens`
    /// whenever the token belongs to or emits reasoning content.
    pub fn pushTokenBytes(self: *StreamParser, raw_bytes: []const u8) std.mem.Allocator.Error!StreamDelta {
        const started_in_think = self.state == .in_think;
        const delta = try self.pushBytes(raw_bytes);
        if (started_in_think or delta.reasoning_content.len > 0 or self.state == .in_think) {
            if (raw_bytes.len > 0) self.reasoning_tokens += 1;
        }
        return delta;
    }

    /// Feeds raw decoded token bytes (may split multi-byte UTF-8 or tags at arbitrary boundaries).
    pub fn pushBytes(self: *StreamParser, raw_bytes: []const u8) std.mem.Allocator.Error!StreamDelta {
        var out_content: std.ArrayList(u8) = .empty;
        errdefer out_content.deinit(self.allocator);

        var out_reasoning: std.ArrayList(u8) = .empty;
        errdefer out_reasoning.deinit(self.allocator);

        var out_calls: std.ArrayList(ParsedToolCall) = .empty;
        errdefer {
            for (out_calls.items) |*tc| tc.deinit(self.allocator);
            out_calls.deinit(self.allocator);
        }

        var rep_detected = false;
        var think_recovered = false;

        try self.pushBytesInto(
            raw_bytes,
            &out_content,
            &out_reasoning,
            &out_calls,
            &rep_detected,
            &think_recovered,
        );

        return .{
            .content = if (out_content.items.len > 0) try out_content.toOwnedSlice(self.allocator) else &.{},
            .reasoning_content = if (out_reasoning.items.len > 0) try out_reasoning.toOwnedSlice(self.allocator) else &.{},
            .tool_calls = if (out_calls.items.len > 0) try out_calls.toOwnedSlice(self.allocator) else &.{},
            .stopped = self.state == .stopped,
            .repetition_loop_detected = rep_detected,
            .think_loop_recovered = think_recovered,
            .truncated_tool_call = false,
        };
    }

    fn finishInto(
        self: *StreamParser,
        out_content: *std.ArrayList(u8),
        out_reasoning: *std.ArrayList(u8),
        out_calls: *std.ArrayList(ParsedToolCall),
        rep_detected: *bool,
        think_recovered: *bool,
        did_truncate_salvage: *bool,
    ) std.mem.Allocator.Error!void {
        if (self.state != .stopped) {
            if (self.utf8_pending_len > 0) {
                self.utf8_out_scratch.clearRetainingCapacity();
                try self.consumeUtf8Bytes(&.{}, true, &self.utf8_out_scratch);
                if (self.utf8_out_scratch.items.len > 0) {
                    try self.processValidText(
                        self.utf8_out_scratch.items,
                        out_content,
                        out_reasoning,
                        out_calls,
                        rep_detected,
                        think_recovered,
                    );
                }
            }
        }

        switch (self.state) {
            .stopped => {},
            .normal => {
                if (self.holdback.items.len > 0) {
                    try self.appendVisibleContent(out_content, self.holdback.items);
                    self.holdback.clearRetainingCapacity();
                }
            },
            .in_think => {
                if (self.think_holdback.items.len > 0) {
                    try out_reasoning.appendSlice(self.allocator, self.think_holdback.items);
                    self.think_holdback.clearRetainingCapacity();
                }
            },
            .in_tool_call => {
                // Suppress corrupted tool parsing if halted by repetition loop.
                if (!self.repetition_loop_stopped) {
                    const trimmed = std.mem.trim(u8, self.tool_buf.items, " \t\r\n");
                    const parsed_count = try self.tryParseToolPayload(self.tool_dialect, trimmed, out_calls);
                    if (parsed_count == 0) {
                        // Truncation salvage: emit `NAME + "{}"` ONLY if name is complete & valid.
                        if (try self.trySalvageTruncatedTool(self.tool_dialect, trimmed)) |tc| {
                            try out_calls.append(self.allocator, tc);
                            self.total_tool_calls_emitted += 1;
                            self.truncated_tool_call = true;
                            did_truncate_salvage.* = true;
                        } else {
                            // Safely fall back to plain content preserving raw opener + buffer.
                            try out_content.appendSlice(self.allocator, dialectOpener(self.tool_dialect));
                            try out_content.appendSlice(self.allocator, self.tool_buf.items);
                        }
                    }
                }
                self.tool_buf.clearRetainingCapacity();
                self.state = .normal;
            },
        }
    }

    /// Zero-allocation finish returning borrowed slices valid until `deinit()`.
    pub fn finishBorrowed(self: *StreamParser) std.mem.Allocator.Error!StreamDeltaView {
        self.clearBorrowedOutputs();
        var rep_detected = false;
        var think_recovered = false;
        var did_truncate_salvage = false;
        try self.finishInto(
            &self.out_content_scratch,
            &self.out_reasoning_scratch,
            &self.out_calls_scratch,
            &rep_detected,
            &think_recovered,
            &did_truncate_salvage,
        );
        return .{
            .content = self.out_content_scratch.items,
            .reasoning_content = self.out_reasoning_scratch.items,
            .tool_calls = self.out_calls_scratch.items,
            .stopped = self.state == .stopped,
            .repetition_loop_detected = rep_detected or self.repetition_loop_stopped,
            .think_loop_recovered = think_recovered,
            .truncated_tool_call = did_truncate_salvage,
        };
    }

    /// Flushes any held-back UTF-8 bytes, stop prefixes, unclosed think blocks, or unclosed
    /// tool-call buffers at end of generation.
    pub fn finish(self: *StreamParser) std.mem.Allocator.Error!StreamDelta {
        var out_content: std.ArrayList(u8) = .empty;
        errdefer out_content.deinit(self.allocator);

        var out_reasoning: std.ArrayList(u8) = .empty;
        errdefer out_reasoning.deinit(self.allocator);

        var out_calls: std.ArrayList(ParsedToolCall) = .empty;
        errdefer {
            for (out_calls.items) |*tc| tc.deinit(self.allocator);
            out_calls.deinit(self.allocator);
        }

        var rep_detected = false;
        var think_recovered = false;
        var did_truncate_salvage = false;

        try self.finishInto(
            &out_content,
            &out_reasoning,
            &out_calls,
            &rep_detected,
            &think_recovered,
            &did_truncate_salvage,
        );

        return .{
            .content = if (out_content.items.len > 0) try out_content.toOwnedSlice(self.allocator) else &.{},
            .reasoning_content = if (out_reasoning.items.len > 0) try out_reasoning.toOwnedSlice(self.allocator) else &.{},
            .tool_calls = if (out_calls.items.len > 0) try out_calls.toOwnedSlice(self.allocator) else &.{},
            .stopped = self.state == .stopped,
            .repetition_loop_detected = rep_detected or self.repetition_loop_stopped,
            .think_loop_recovered = think_recovered,
            .truncated_tool_call = did_truncate_salvage,
        };
    }

    fn appendEmittedVisible(self: *StreamParser, out_content: *std.ArrayList(u8), chunk: []const u8) std.mem.Allocator.Error!void {
        var slice = chunk;
        if (self.trim_post_think_newlines) {
            var i: usize = 0;
            while (i < slice.len and (slice[i] == '\r' or slice[i] == '\n')) : (i += 1) {}
            slice = slice[i..];
            if (slice.len == 0) return;
            self.trim_post_think_newlines = false;
        }
        try out_content.appendSlice(self.allocator, slice);
    }

    fn appendVisibleContent(self: *StreamParser, out_content: *std.ArrayList(u8), text: []const u8) std.mem.Allocator.Error!void {
        if (text.len == 0) return;
        if (!self.parse_tool_calls) {
            try self.appendEmittedVisible(out_content, text);
            return;
        }
        // Scrub leaked tool closer tags ONLY on `tools` requests.
        var pos: usize = 0;
        while (pos < text.len) {
            const p1 = std.mem.indexOfPos(u8, text, pos, TOOL_CLOSE_TAG);
            const p2 = std.mem.indexOfPos(u8, text, pos, LLAMA_EOM_TAG);
            var hit_pos: ?usize = null;
            var hit_len: usize = 0;
            if (p1) |a| {
                hit_pos = a;
                hit_len = TOOL_CLOSE_TAG.len;
            }
            if (p2) |b| {
                if (hit_pos == null or b < hit_pos.?) {
                    hit_pos = b;
                    hit_len = LLAMA_EOM_TAG.len;
                }
            }
            if (hit_pos) |hp| {
                if (hp > pos) try self.appendEmittedVisible(out_content, text[pos..hp]);
                pos = hp + hit_len;
            } else {
                try self.appendEmittedVisible(out_content, text[pos..]);
                break;
            }
        }
    }

    fn consumeUtf8Bytes(
        self: *StreamParser,
        incoming: []const u8,
        flush_eof: bool,
        out: *std.ArrayList(u8),
    ) std.mem.Allocator.Error!void {
        const replacement = "\xef\xbf\xbd"; // U+FFFD
        const data: []const u8 = if (self.utf8_pending_len == 0) incoming else blk: {
            self.utf8_in_scratch.clearRetainingCapacity();
            try self.utf8_in_scratch.ensureTotalCapacity(self.allocator, self.utf8_pending_len + incoming.len);
            self.utf8_in_scratch.appendSliceAssumeCapacity(self.utf8_pending[0..self.utf8_pending_len]);
            self.utf8_in_scratch.appendSliceAssumeCapacity(incoming);
            self.utf8_pending_len = 0;
            break :blk self.utf8_in_scratch.items;
        };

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

    inline fn clearRepWindow(self: *StreamParser) void {
        self.rep_start = 0;
        self.rep_end = 0;
        self.rep_bytes_since_check = 0;
    }

    fn pushRepWindow(self: *StreamParser, bytes: []const u8) bool {
        if (!self.enable_repetition_guard or bytes.len == 0) return false;
        if (bytes.len >= REP_WINDOW_BYTES) {
            @memcpy(self.rep_ring[0..REP_WINDOW_BYTES], bytes[bytes.len - REP_WINDOW_BYTES ..]);
            self.rep_start = 0;
            self.rep_end = REP_WINDOW_BYTES;
        } else {
            if (self.rep_end + bytes.len > self.rep_ring.len) {
                const cur_len = self.rep_end - self.rep_start;
                std.mem.copyForwards(u8, self.rep_ring[0..cur_len], self.rep_ring[self.rep_start..self.rep_end]);
                self.rep_start = 0;
                self.rep_end = cur_len;
            }
            @memcpy(self.rep_ring[self.rep_end .. self.rep_end + bytes.len], bytes);
            self.rep_end += bytes.len;
            if (self.rep_end - self.rep_start > REP_WINDOW_BYTES) {
                self.rep_start = self.rep_end - REP_WINDOW_BYTES;
            }
        }
        if (self.rep_end - self.rep_start < 64) return false;
        self.rep_bytes_since_check += bytes.len;
        if (self.rep_bytes_since_check < REP_CHECK_STRIDE_BYTES) return false;
        self.rep_bytes_since_check = 0;
        return detectCyclicRepetition(self.rep_ring[self.rep_start..self.rep_end]);
    }

    fn processValidText(
        self: *StreamParser,
        text: []const u8,
        out_content: *std.ArrayList(u8),
        out_reasoning: *std.ArrayList(u8),
        out_calls: *std.ArrayList(ParsedToolCall),
        rep_detected: *bool,
        think_recovered: *bool,
    ) std.mem.Allocator.Error!void {
        var remaining = text;
        while (remaining.len > 0 and self.state != .stopped) {
            switch (self.state) {
                .stopped => break,
                .in_think => {
                    try self.think_holdback.appendSlice(self.allocator, remaining);
                    remaining = &.{};
                    try self.drainThink(out_content, out_reasoning, out_calls, rep_detected, think_recovered);
                },
                .normal => {
                    try self.holdback.appendSlice(self.allocator, remaining);
                    remaining = &.{};
                    try self.drainNormal(out_content, out_reasoning, out_calls, rep_detected, think_recovered);
                },
                .in_tool_call => {
                    try self.tool_buf.appendSlice(self.allocator, remaining);
                    remaining = &.{};
                    try self.drainToolCall(out_content, out_reasoning, out_calls, rep_detected, think_recovered);
                },
            }
        }
    }

    fn drainThink(
        self: *StreamParser,
        out_content: *std.ArrayList(u8),
        out_reasoning: *std.ArrayList(u8),
        out_calls: *std.ArrayList(ParsedToolCall),
        rep_detected: *bool,
        think_recovered: *bool,
    ) std.mem.Allocator.Error!void {
        while (self.state == .in_think and self.think_holdback.items.len > 0) {
            const buf = self.think_holdback.items;

            // Fast path: all think closers (`</think>`, `<channel|>`, `<|eom|>`) and chat stops
            // start with `'<'`. If `'<'` is absent, neither a full tag nor any partial prefix exists.
            if (std.mem.indexOfScalar(u8, buf, '<') == null) {
                try out_reasoning.appendSlice(self.allocator, buf);
                const loop_hit = self.pushRepWindow(buf);
                self.think_holdback.clearRetainingCapacity();
                if (loop_hit) {
                    rep_detected.* = true;
                    if (!self.think_loop_recovered_once) {
                        self.think_loop_recovered_once = true;
                        think_recovered.* = true;
                        self.clearRepWindow();
                        self.state = .normal;
                    } else {
                        self.repetition_loop_stopped = true;
                        self.state = .stopped;
                    }
                }
                return;
            }

            var earliest_pos: ?usize = null;
            var earliest_closer_len: usize = 0;
            var earliest_is_closer = false;
            var earliest_stop_idx: usize = 0;

            switch (self.think_style) {
                .xml_think => {
                    if (std.mem.indexOf(u8, buf, THINK_CLOSE_TAG)) |pos| {
                        earliest_pos = pos;
                        earliest_closer_len = THINK_CLOSE_TAG.len;
                        earliest_is_closer = true;
                    }
                },
                .gemma_channel => {
                    if (std.mem.indexOf(u8, buf, GEMMA_THOUGHT_CLOSE)) |pos| {
                        earliest_pos = pos;
                        earliest_closer_len = GEMMA_THOUGHT_CLOSE.len;
                        earliest_is_closer = true;
                    }
                },
                .muse_self => {
                    if (std.mem.indexOf(u8, buf, MUSE_EOM_TAG)) |pos| {
                        earliest_pos = pos;
                        earliest_closer_len = MUSE_EOM_TAG.len;
                        earliest_is_closer = true;
                    }
                },
                .prompt_opened => {
                    if (std.mem.indexOf(u8, buf, THINK_CLOSE_TAG)) |pos| {
                        earliest_pos = pos;
                        earliest_closer_len = THINK_CLOSE_TAG.len;
                        earliest_is_closer = true;
                    }
                    if (std.mem.indexOf(u8, buf, GEMMA_THOUGHT_CLOSE)) |pos| {
                        if (earliest_pos == null or pos < earliest_pos.?) {
                            earliest_pos = pos;
                            earliest_closer_len = GEMMA_THOUGHT_CLOSE.len;
                            earliest_is_closer = true;
                        }
                    }
                },
            }
            for (self.chat_stops, 0..) |stop, idx| {
                if (std.mem.indexOf(u8, buf, stop)) |pos| {
                    if (earliest_pos == null or pos < earliest_pos.?) {
                        earliest_pos = pos;
                        earliest_is_closer = false;
                        earliest_stop_idx = idx;
                    }
                }
            }

            if (earliest_pos) |pos| {
                if (pos > 0) {
                    try out_reasoning.appendSlice(self.allocator, buf[0..pos]);
                }
                if (earliest_is_closer) {
                    const after = pos + earliest_closer_len;
                    const tail = try self.allocator.dupe(u8, buf[after..]);
                    defer self.allocator.free(tail);
                    self.think_holdback.clearRetainingCapacity();
                    self.clearRepWindow();
                    self.state = .normal;
                    self.trim_post_think_newlines = true;
                    if (tail.len > 0) {
                        try self.holdback.appendSlice(self.allocator, tail);
                        try self.drainNormal(out_content, out_reasoning, out_calls, rep_detected, think_recovered);
                    }
                } else {
                    if (self.matched_stop) |old| self.allocator.free(old);
                    self.matched_stop = try self.allocator.dupe(u8, self.chat_stops[earliest_stop_idx]);
                    self.think_holdback.clearRetainingCapacity();
                    self.state = .stopped;
                }
                return;
            }

            // O(N) cursor holdback: keep only longest proper suffix matching active closer(s) or chat stop.
            var keep: usize = switch (self.think_style) {
                .xml_think => suffixPrefixOverlap(buf, THINK_CLOSE_TAG),
                .gemma_channel => suffixPrefixOverlap(buf, GEMMA_THOUGHT_CLOSE),
                .muse_self => suffixPrefixOverlap(buf, MUSE_EOM_TAG),
                .prompt_opened => @max(suffixPrefixOverlap(buf, THINK_CLOSE_TAG), suffixPrefixOverlap(buf, GEMMA_THOUGHT_CLOSE)),
            };
            for (self.chat_stops) |stop| {
                keep = @max(keep, suffixPrefixOverlap(buf, stop));
            }
            const emit_len = buf.len - keep;
            if (emit_len > 0) {
                const emitted = buf[0..emit_len];
                try out_reasoning.appendSlice(self.allocator, emitted);
                const loop_hit = self.pushRepWindow(emitted);
                if (keep > 0) {
                    std.mem.copyForwards(u8, self.think_holdback.items[0..keep], buf[emit_len..]);
                }
                self.think_holdback.items.len = keep;

                if (loop_hit) {
                    rep_detected.* = true;
                    if (!self.think_loop_recovered_once) {
                        // Recover ONCE by cleanly closing the think block into normal answer mode.
                        self.think_loop_recovered_once = true;
                        think_recovered.* = true;
                        self.think_holdback.clearRetainingCapacity();
                        self.clearRepWindow();
                        self.state = .normal;
                    } else {
                        self.repetition_loop_stopped = true;
                        self.think_holdback.clearRetainingCapacity();
                        self.state = .stopped;
                    }
                }
            }
            return;
        }
    }

    const NormalHitKind = enum {
        stop_chat,
        stop_user,
        think_xml,
        think_suffixed,
        think_gemma,
        think_muse_self,
        muse_channel_header,
        muse_eom_discard,
        tool_hermes,
        tool_llama,
        tool_mistral,
        tool_muse_atem,
    };

    fn findMuseChannelHeader(buf: []const u8) ?struct { pos: usize, len: usize, is_self: bool } {
        // Match either `<|start|>assistant to=...<|message|>` or leading ` to=...<|message|>` / `to=...<|message|>`
        if (std.mem.indexOf(u8, buf, MUSE_MESSAGE_TAG)) |msg_pos| {
            // Walk back to find `<|start|>` or `to=` on the same line (bounded to 96 bytes)
            const win_start: usize = if (msg_pos > 96) msg_pos - 96 else 0;
            const prefix = buf[win_start..msg_pos];
            if (std.mem.lastIndexOf(u8, prefix, MUSE_START_TAG)) |sp| {
                const start_abs = win_start + sp;
                const header = buf[start_abs .. msg_pos + MUSE_MESSAGE_TAG.len];
                if (std.mem.indexOfAny(u8, header, "\r\n") == null) {
                    const is_self = std.mem.indexOf(u8, header, "to=self<|message|>") != null;
                    return .{ .pos = start_abs, .len = header.len, .is_self = is_self };
                }
            }
            if (std.mem.lastIndexOf(u8, prefix, "to=")) |tp| {
                var start_abs = win_start + tp;
                if (start_abs > 0 and buf[start_abs - 1] == ' ') start_abs -= 1;
                const header = buf[start_abs .. msg_pos + MUSE_MESSAGE_TAG.len];
                if (std.mem.indexOfAny(u8, header, "\r\n") == null) {
                    const is_self = std.mem.indexOf(u8, header, "to=self<|message|>") != null;
                    return .{ .pos = start_abs, .len = header.len, .is_self = is_self };
                }
            }
        }
        return null;
    }

    fn partialMuseHeaderTailLen(buf: []const u8) usize {
        var best: usize = @max(
            suffixPrefixOverlap(buf, MUSE_START_TAG),
            @max(suffixPrefixOverlap(buf, MUSE_MESSAGE_TAG), suffixPrefixOverlap(buf, MUSE_EOM_TAG)),
        );
        best = @max(best, @max(suffixPrefixOverlap(buf, " to="), suffixPrefixOverlap(buf, "to=")));
        if (std.mem.lastIndexOf(u8, buf, MUSE_START_TAG)) |sp| {
            const tail = buf[sp..];
            if (tail.len <= 96 and std.mem.indexOfAny(u8, tail, "\r\n") == null and std.mem.indexOf(u8, tail, MUSE_MESSAGE_TAG) == null) {
                best = @max(best, tail.len);
            }
        }
        if (std.mem.lastIndexOf(u8, buf, "to=")) |tp| {
            const start = if (tp > 0 and buf[tp - 1] == ' ') tp - 1 else tp;
            const tail = buf[start..];
            if (tail.len <= 64 and std.mem.indexOfAny(u8, tail, "\r\n") == null and std.mem.indexOf(u8, tail, MUSE_MESSAGE_TAG) == null) {
                // Only hold back if it looks like a recipient header (`to=ident` or `to=ident<...`)
                const after_eq = buf[tp + 3 ..];
                var looks_like_header = true;
                for (after_eq) |ch| {
                    if (ch == ' ' or ch == '\t') {
                        looks_like_header = false;
                        break;
                    }
                }
                if (looks_like_header) best = @max(best, tail.len);
            }
        }
        return best;
    }

    fn findSuffixedThinkOpener(buf: []const u8) ?struct { pos: usize, len: usize } {
        var search_from: usize = 0;
        while (std.mem.indexOfPos(u8, buf, search_from, THINK_PREFIX_SUFFIXED)) |pos| {
            const after_colon = pos + THINK_PREFIX_SUFFIXED.len;
            const max_end: usize = @min(buf.len, after_colon + 33);
            var end_idx: ?usize = null;
            var valid = true;
            for (after_colon..max_end) |k| {
                const c = buf[k];
                if (c == '>') {
                    end_idx = k;
                    break;
                }
                if (c == '\r' or c == '\n' or c == '<') {
                    valid = false;
                    break;
                }
            }
            if (valid and end_idx != null and end_idx.? > after_colon) {
                return .{ .pos = pos, .len = (end_idx.? + 1) - pos };
            }
            search_from = pos + 1;
        }
        return null;
    }

    fn partialSuffixedThinkTailLen(buf: []const u8) usize {
        // Hold back incomplete `<think:abc` (no `>` yet, <= 32 suffix chars, no newline/`<`).
        if (std.mem.lastIndexOf(u8, buf, THINK_PREFIX_SUFFIXED)) |pos| {
            const tail = buf[pos..];
            if (tail.len <= THINK_PREFIX_SUFFIXED.len + 32) {
                const suffix = tail[THINK_PREFIX_SUFFIXED.len..];
                if (std.mem.indexOfAny(u8, suffix, "\r\n<>") == null) {
                    return tail.len;
                }
            }
        }
        return suffixPrefixOverlap(buf, THINK_PREFIX_SUFFIXED);
    }

    fn drainNormal(
        self: *StreamParser,
        out_content: *std.ArrayList(u8),
        out_reasoning: *std.ArrayList(u8),
        out_calls: *std.ArrayList(ParsedToolCall),
        rep_detected: *bool,
        think_recovered: *bool,
    ) std.mem.Allocator.Error!void {
        while (self.state == .normal and self.holdback.items.len > 0) {
            const buf = self.holdback.items;

            // Fast path: single pass over token bytes checking if any trigger byte is present.
            var has_trigger = false;
            for (buf) |b| {
                if (self.normal_trigger_bytes[b]) {
                    has_trigger = true;
                    break;
                }
            }
            if (!has_trigger) {
                const last_b = buf[buf.len - 1];
                const keep: usize = if (last_b == ' ' or last_b == 't' or last_b == 'o')
                    @max(suffixPrefixOverlap(buf, " to="), suffixPrefixOverlap(buf, "to="))
                else
                    0;
                const emit_len = buf.len - keep;
                if (emit_len > 0) {
                    const emitted = buf[0..emit_len];
                    try self.appendVisibleContent(out_content, emitted);
                    const loop_hit = self.pushRepWindow(emitted);
                    if (keep > 0) {
                        std.mem.copyForwards(u8, self.holdback.items[0..keep], buf[emit_len..]);
                    }
                    self.holdback.items.len = keep;
                    if (loop_hit) {
                        rep_detected.* = true;
                        self.repetition_loop_stopped = true;
                        self.holdback.clearRetainingCapacity();
                        self.state = .stopped;
                    }
                }
                return;
            }

            var earliest_pos: ?usize = null;
            var earliest_len: usize = 0;
            var earliest_kind: NormalHitKind = .stop_chat;
            var earliest_stop_idx: usize = 0;

            for (self.chat_stops, 0..) |stop, idx| {
                if (std.mem.indexOf(u8, buf, stop)) |pos| {
                    if (earliest_pos == null or pos < earliest_pos.?) {
                        earliest_pos = pos;
                        earliest_len = stop.len;
                        earliest_kind = .stop_chat;
                        earliest_stop_idx = idx;
                    }
                }
            }
            for (self.user_stops, 0..) |stop, idx| {
                if (std.mem.indexOf(u8, buf, stop)) |pos| {
                    if (earliest_pos == null or pos < earliest_pos.?) {
                        earliest_pos = pos;
                        earliest_len = stop.len;
                        earliest_kind = .stop_user;
                        earliest_stop_idx = idx;
                    }
                }
            }

            if (self.parse_reasoning) {
                if (std.mem.indexOf(u8, buf, THINK_OPEN_TAG)) |pos| {
                    if (earliest_pos == null or pos < earliest_pos.?) {
                        earliest_pos = pos;
                        earliest_len = THINK_OPEN_TAG.len;
                        earliest_kind = .think_xml;
                    }
                }
                if (findSuffixedThinkOpener(buf)) |hit| {
                    if (earliest_pos == null or hit.pos < earliest_pos.?) {
                        earliest_pos = hit.pos;
                        earliest_len = hit.len;
                        earliest_kind = .think_suffixed;
                    }
                }
                if (std.mem.indexOf(u8, buf, GEMMA_THOUGHT_OPEN)) |pos| {
                    if (earliest_pos == null or pos < earliest_pos.?) {
                        earliest_pos = pos;
                        earliest_len = GEMMA_THOUGHT_OPEN.len;
                        earliest_kind = .think_gemma;
                    }
                }
            }

            if (findMuseChannelHeader(buf)) |mhit| {
                if (earliest_pos == null or mhit.pos < earliest_pos.?) {
                    earliest_pos = mhit.pos;
                    earliest_len = mhit.len;
                    earliest_kind = if (mhit.is_self and self.parse_reasoning) .think_muse_self else .muse_channel_header;
                }
            }
            if (std.mem.indexOf(u8, buf, MUSE_EOM_TAG)) |pos| {
                if (earliest_pos == null or pos < earliest_pos.?) {
                    earliest_pos = pos;
                    earliest_len = MUSE_EOM_TAG.len;
                    earliest_kind = .muse_eom_discard;
                }
            }

            if (self.parse_tool_calls) {
                if (std.mem.indexOf(u8, buf, MUSE_ATEM_OPEN_TAG)) |pos| {
                    if (earliest_pos == null or pos < earliest_pos.?) {
                        earliest_pos = pos;
                        earliest_len = MUSE_ATEM_OPEN_TAG.len;
                        earliest_kind = .tool_muse_atem;
                    }
                }
                if (std.mem.indexOf(u8, buf, TOOL_OPEN_TAG)) |pos| {
                    if (earliest_pos == null or pos < earliest_pos.?) {
                        earliest_pos = pos;
                        earliest_len = TOOL_OPEN_TAG.len;
                        earliest_kind = .tool_hermes;
                    }
                }
                if (std.mem.indexOf(u8, buf, LLAMA_PYTHON_TAG)) |pos| {
                    if (earliest_pos == null or pos < earliest_pos.?) {
                        earliest_pos = pos;
                        earliest_len = LLAMA_PYTHON_TAG.len;
                        earliest_kind = .tool_llama;
                    }
                }
                if (std.mem.indexOf(u8, buf, MISTRAL_TOOL_TAG)) |pos| {
                    if (earliest_pos == null or pos < earliest_pos.?) {
                        earliest_pos = pos;
                        earliest_len = MISTRAL_TOOL_TAG.len;
                        earliest_kind = .tool_mistral;
                    }
                }
            }

            if (earliest_pos) |pos| {
                if (pos > 0) {
                    try self.appendVisibleContent(out_content, buf[0..pos]);
                }
                self.trim_post_think_newlines = false;
                const after = pos + earliest_len;
                switch (earliest_kind) {
                    .stop_chat => {
                        if (self.matched_stop) |old| self.allocator.free(old);
                        self.matched_stop = try self.allocator.dupe(u8, self.chat_stops[earliest_stop_idx]);
                        self.holdback.clearRetainingCapacity();
                        self.state = .stopped;
                    },
                    .stop_user => {
                        if (self.matched_stop) |old| self.allocator.free(old);
                        self.matched_stop = try self.allocator.dupe(u8, self.user_stops[earliest_stop_idx]);
                        self.holdback.clearRetainingCapacity();
                        self.state = .stopped;
                    },
                    .think_xml, .think_suffixed, .think_gemma, .think_muse_self => {
                        self.think_style = switch (earliest_kind) {
                            .think_gemma => .gemma_channel,
                            .think_muse_self => .muse_self,
                            else => .xml_think,
                        };
                        self.think_holdback.clearRetainingCapacity();
                        try self.think_holdback.appendSlice(self.allocator, buf[after..]);
                        self.holdback.clearRetainingCapacity();
                        self.clearRepWindow();
                        self.state = .in_think;
                        try self.drainThink(out_content, out_reasoning, out_calls, rep_detected, think_recovered);
                    },
                    .muse_channel_header, .muse_eom_discard => {
                        const rem = buf.len - after;
                        if (rem > 0) std.mem.copyForwards(u8, self.holdback.items[0..rem], buf[after..]);
                        self.holdback.items.len = rem;
                        continue;
                    },
                    .tool_hermes, .tool_llama, .tool_mistral, .tool_muse_atem => {
                        self.tool_dialect = switch (earliest_kind) {
                            .tool_hermes => .hermes_xml_or_json,
                            .tool_llama => .llama_python,
                            .tool_mistral => .mistral_json,
                            .tool_muse_atem => .muse_atem,
                            else => unreachable,
                        };
                        self.tool_buf.clearRetainingCapacity();
                        self.tool_scan_pos = 0;
                        self.tool_rep_checked_len = 0;
                        self.mistral_json_pos = 0;
                        self.mistral_json_depth = 0;
                        self.mistral_json_in_str = false;
                        self.mistral_json_esc = false;
                        self.mistral_json_started = false;
                        self.mistral_json_invalid = false;
                        try self.tool_buf.appendSlice(self.allocator, buf[after..]);
                        self.holdback.clearRetainingCapacity();
                        self.state = .in_tool_call;
                        try self.drainToolCall(out_content, out_reasoning, out_calls, rep_detected, think_recovered);
                    },
                }
                return;
            }

            // Unified hold gate: hold back longest trailing proper prefix of ANY stop,
            // reasoning opener, or tool-call dialect opener (or leaked closer on tool requests).
            const keep = self.longestHeldPrefixLen(buf);
            const emit_len = buf.len - keep;
            if (emit_len > 0) {
                const emitted = buf[0..emit_len];
                try self.appendVisibleContent(out_content, emitted);
                const loop_hit = self.pushRepWindow(emitted);
                if (keep > 0) {
                    std.mem.copyForwards(u8, self.holdback.items[0..keep], buf[emit_len..]);
                }
                self.holdback.items.len = keep;
                if (loop_hit) {
                    rep_detected.* = true;
                    self.repetition_loop_stopped = true;
                    self.holdback.clearRetainingCapacity();
                    self.state = .stopped;
                }
            }
            return;
        }
    }

    fn drainToolCall(
        self: *StreamParser,
        out_content: *std.ArrayList(u8),
        out_reasoning: *std.ArrayList(u8),
        out_calls: *std.ArrayList(ParsedToolCall),
        rep_detected: *bool,
        think_recovered: *bool,
    ) std.mem.Allocator.Error!void {
        while (self.state == .in_tool_call) {
            const buf = self.tool_buf.items;

            // Guard against runaway repetition inside a corrupted tool-call block (throttled per stride).
            if (self.enable_repetition_guard and buf.len >= 128 and buf.len -| self.tool_rep_checked_len >= REP_CHECK_STRIDE_BYTES) {
                self.tool_rep_checked_len = buf.len;
                if (detectCyclicRepetition(buf[@min(buf.len, buf.len -| REP_WINDOW_BYTES)..])) {
                    rep_detected.* = true;
                    self.repetition_loop_stopped = true;
                    self.tool_buf.clearRetainingCapacity();
                    self.state = .stopped;
                    return;
                }
            }

            const scan_start: usize = self.tool_scan_pos -| (self.max_tool_boundary_len -| 1);

            // Fast path: for `<`-delimited tool dialects with no user stops, if no `'<'` appears
            // in the newly appended tail window, neither a chat stop nor the closing tag can exist.
            if (self.tool_dialect != .mistral_json and self.user_stops.len == 0 and
                std.mem.indexOfScalarPos(u8, buf, scan_start, '<') == null)
            {
                self.tool_scan_pos = buf.len;
                return;
            }

            var earliest_stop_pos: ?usize = null;
            var earliest_stop_is_chat = true;
            var earliest_stop_idx: usize = 0;

            for (self.chat_stops, 0..) |stop, idx| {
                if (std.mem.indexOfPos(u8, buf, scan_start, stop)) |pos| {
                    if (earliest_stop_pos == null or pos < earliest_stop_pos.?) {
                        earliest_stop_pos = pos;
                        earliest_stop_is_chat = true;
                        earliest_stop_idx = idx;
                    }
                }
            }
            for (self.user_stops, 0..) |stop, idx| {
                if (std.mem.indexOfPos(u8, buf, scan_start, stop)) |pos| {
                    if (earliest_stop_pos == null or pos < earliest_stop_pos.?) {
                        earliest_stop_pos = pos;
                        earliest_stop_is_chat = false;
                        earliest_stop_idx = idx;
                    }
                }
            }

            // Determine dialect-specific completion boundary incrementally in O(N).
            var close_pos: ?usize = null;
            var close_tag_len: usize = 0;

            switch (self.tool_dialect) {
                .hermes_xml_or_json => {
                    if (std.mem.indexOfPos(u8, buf, scan_start, TOOL_CLOSE_TAG)) |cp| {
                        close_pos = cp;
                        close_tag_len = TOOL_CLOSE_TAG.len;
                    }
                },
                .llama_python => {
                    if (std.mem.indexOfPos(u8, buf, scan_start, LLAMA_EOM_TAG)) |cp| {
                        close_pos = cp;
                        close_tag_len = LLAMA_EOM_TAG.len;
                    }
                },
                .mistral_json => {
                    if (self.advanceMistralJsonEnd(buf)) |end_idx| {
                        close_pos = end_idx;
                        close_tag_len = 0;
                    }
                },
                .muse_atem => {
                    if (std.mem.indexOfPos(u8, buf, scan_start, MUSE_ATEM_CLOSE_TAG)) |cp| {
                        close_pos = cp;
                        close_tag_len = MUSE_ATEM_CLOSE_TAG.len;
                    }
                },
            }

            if (close_pos) |cpos| {
                if (earliest_stop_pos == null or cpos <= earliest_stop_pos.?) {
                    const payload = std.mem.trim(u8, buf[0..cpos], " \t\r\n");
                    const parsed_count = try self.tryParseToolPayload(self.tool_dialect, payload, out_calls);
                    if (parsed_count == 0) {
                        // Malformed payload fallback: preserve raw text in content.
                        try out_content.appendSlice(self.allocator, dialectOpener(self.tool_dialect));
                        try out_content.appendSlice(self.allocator, buf[0 .. cpos + close_tag_len]);
                    }

                    const after_close = cpos + close_tag_len;
                    const tail = try self.allocator.dupe(u8, buf[after_close..]);
                    defer self.allocator.free(tail);

                    self.tool_buf.clearRetainingCapacity();
                    self.tool_scan_pos = 0;
                    self.state = .normal;
                    if (tail.len > 0) {
                        try self.holdback.appendSlice(self.allocator, tail);
                        try self.drainNormal(out_content, out_reasoning, out_calls, rep_detected, think_recovered);
                    }
                    return;
                }
            }

            if (earliest_stop_pos) |spos| {
                const payload = std.mem.trim(u8, buf[0..spos], " \t\r\n");
                const parsed_count = try self.tryParseToolPayload(self.tool_dialect, payload, out_calls);
                if (parsed_count == 0) {
                    try out_content.appendSlice(self.allocator, dialectOpener(self.tool_dialect));
                    try out_content.appendSlice(self.allocator, buf[0..spos]);
                }
                if (self.matched_stop) |old| self.allocator.free(old);
                const stop_slice = if (earliest_stop_is_chat) self.chat_stops[earliest_stop_idx] else self.user_stops[earliest_stop_idx];
                self.matched_stop = try self.allocator.dupe(u8, stop_slice);
                self.tool_buf.clearRetainingCapacity();
                self.tool_scan_pos = 0;
                self.state = .stopped;
                return;
            }

            self.tool_scan_pos = buf.len;
            return;
        }
    }

    fn advanceMistralJsonEnd(self: *StreamParser, buf: []const u8) ?usize {
        if (self.mistral_json_invalid) return null;
        var i = self.mistral_json_pos;
        if (!self.mistral_json_started) {
            while (i < buf.len and (buf[i] == ' ' or buf[i] == '\t' or buf[i] == '\r' or buf[i] == '\n')) : (i += 1) {}
            if (i >= buf.len) {
                self.mistral_json_pos = i;
                return null;
            }
            if (buf[i] != '[' and buf[i] != '{') {
                self.mistral_json_invalid = true;
                self.mistral_json_pos = i;
                return null;
            }
            self.mistral_json_started = true;
        }
        while (i < buf.len) : (i += 1) {
            const c = buf[i];
            if (self.mistral_json_in_str) {
                if (self.mistral_json_esc) {
                    self.mistral_json_esc = false;
                } else if (c == '\\') {
                    self.mistral_json_esc = true;
                } else if (c == '"') {
                    self.mistral_json_in_str = false;
                }
            } else {
                if (c == '"') {
                    self.mistral_json_in_str = true;
                } else if (c == '{' or c == '[') {
                    self.mistral_json_depth += 1;
                } else if (c == '}' or c == ']') {
                    if (self.mistral_json_depth == 0) {
                        self.mistral_json_invalid = true;
                        self.mistral_json_pos = i;
                        return null;
                    }
                    self.mistral_json_depth -= 1;
                    if (self.mistral_json_depth == 0) {
                        self.mistral_json_pos = i + 1;
                        return i + 1;
                    }
                }
            }
        }
        self.mistral_json_pos = i;
        return null;
    }

    fn longestHeldPrefixLen(self: *const StreamParser, buf: []const u8) usize {
        var best: usize = 0;
        for (self.chat_stops) |stop| {
            best = @max(best, suffixPrefixOverlap(buf, stop));
        }
        for (self.user_stops) |stop| {
            best = @max(best, suffixPrefixOverlap(buf, stop));
        }
        if (self.parse_reasoning) {
            best = @max(best, suffixPrefixOverlap(buf, THINK_OPEN_TAG));
            best = @max(best, partialSuffixedThinkTailLen(buf));
            best = @max(best, suffixPrefixOverlap(buf, GEMMA_THOUGHT_OPEN));
        }
        best = @max(best, partialMuseHeaderTailLen(buf));
        if (self.parse_tool_calls) {
            best = @max(best, suffixPrefixOverlap(buf, TOOL_OPEN_TAG));
            best = @max(best, suffixPrefixOverlap(buf, LLAMA_PYTHON_TAG));
            best = @max(best, suffixPrefixOverlap(buf, MISTRAL_TOOL_TAG));
            best = @max(best, suffixPrefixOverlap(buf, MUSE_ATEM_OPEN_TAG));
            best = @max(best, suffixPrefixOverlap(buf, TOOL_CLOSE_TAG));
            best = @max(best, suffixPrefixOverlap(buf, LLAMA_EOM_TAG));
        }
        return best;
    }

    fn isAllowedToolName(self: *const StreamParser, name: []const u8) bool {
        if (name.len == 0) return false;
        if (self.declared_tools.len == 0) return true;
        for (self.declared_tools) |dt| {
            if (std.mem.eql(u8, dt, name)) return true;
        }
        return false;
    }

    fn lookupParamSchemaType(self: *const StreamParser, tool_name: []const u8, param_name: []const u8) ParamSchemaType {
        for (self.param_schemas) |ps| {
            if (std.mem.eql(u8, ps.tool_name, tool_name) and std.mem.eql(u8, ps.param_name, param_name)) {
                return ps.param_type;
            }
        }
        return .any;
    }

    /// Emits a tool call whose `args_buf` is already canonical, RFC 8259-valid JSON
    /// constructed by our own serializer — transfers `args_buf` directly with zero re-parse/re-serialize.
    fn emitPrevalidatedCallOwned(
        self: *StreamParser,
        out_calls: *std.ArrayList(ParsedToolCall),
        fn_name: []const u8,
        args_buf: *std.ArrayList(u8),
    ) std.mem.Allocator.Error!bool {
        if (!self.isAllowedToolName(fn_name)) return false;

        const call_id = try std.fmt.allocPrint(self.allocator, "{s}{d}", .{
            self.call_id_prefix_buf[0..self.call_id_prefix_len],
            self.next_call_index,
        });
        errdefer self.allocator.free(call_id);
        const owned_name = try self.allocator.dupe(u8, fn_name);
        errdefer self.allocator.free(owned_name);
        const owned_args = try args_buf.toOwnedSlice(self.allocator);
        errdefer self.allocator.free(owned_args);

        try out_calls.append(self.allocator, .{
            .id = call_id,
            .name = owned_name,
            .arguments = owned_args,
        });
        self.next_call_index += 1;
        self.total_tool_calls_emitted += 1;
        return true;
    }

    fn emitValidatedCall(
        self: *StreamParser,
        out_calls: *std.ArrayList(ParsedToolCall),
        fn_name: []const u8,
        args_json: []const u8,
    ) std.mem.Allocator.Error!bool {
        if (!self.isAllowedToolName(fn_name)) return false;

        // Strict JSON re-validation gate: NEVER emit invalid JSON arguments!
        var validated = std.json.parseFromSlice(std.json.Value, self.allocator, args_json, .{}) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return false,
        };
        defer validated.deinit();

        var canonical_args: std.ArrayList(u8) = .empty;
        errdefer canonical_args.deinit(self.allocator);
        try serializeJsonValue(&canonical_args, self.allocator, validated.value);

        return self.emitPrevalidatedCallOwned(out_calls, fn_name, &canonical_args);
    }

    /// Strict dialect priority:
    /// 1. Hermes `<tool_call>`: XML `<function=NAME><parameter=K>V</parameter></function>` BEFORE JSON!
    /// 2. Llama-3 `<|python_tag|>`: JSON or `func(k=v)` Python call syntax.
    /// 3. Mistral `[TOOL_CALLS]`: JSON array/object.
    fn tryParseToolPayload(
        self: *StreamParser,
        dialect: ToolDialect,
        payload: []const u8,
        out_calls: *std.ArrayList(ParsedToolCall),
    ) std.mem.Allocator.Error!usize {
        if (payload.len == 0) return 0;

        switch (dialect) {
            .hermes_xml_or_json => {
                // Priority 1a: XML `<function=NAME>...</function>` BEFORE JSON so JSON inside a parameter
                // value never hijacks parsing.
                if (std.mem.indexOf(u8, payload, "<function=") != null) {
                    const xml_n = try self.tryParseXmlFunctionCalls(payload, out_calls);
                    if (xml_n > 0) return xml_n;
                }
                // Priority 1b: JSON object or array (strict -> tolerant repair -> strict re-validate).
                return self.tryParseJsonToolCalls(payload, out_calls);
            },
            .llama_python => {
                // Support both JSON (`{"name":...,"parameters":...}` / `"arguments"`) and `func(k=v)`.
                if (payload[0] == '{' or payload[0] == '[') {
                    const n = try self.tryParseJsonToolCalls(payload, out_calls);
                    if (n > 0) return n;
                }
                return self.tryParsePythonStyleCalls(payload, out_calls);
            },
            .mistral_json => {
                return self.tryParseJsonToolCalls(payload, out_calls);
            },
            .muse_atem => {
                return self.tryParseAtemFunctionCalls(payload, out_calls);
            },
        }
    }

    /// Parses Muse Glimmer 1.5 `<atem:invoke name="..."><atem:parameter name="...">...</atem:parameter></atem:invoke>`.
    fn tryParseAtemFunctionCalls(
        self: *StreamParser,
        payload: []const u8,
        out_calls: *std.ArrayList(ParsedToolCall),
    ) std.mem.Allocator.Error!usize {
        var emitted: usize = 0;
        var pos: usize = 0;
        const invoke_open = "<atem:invoke name=\"";
        const invoke_close = "</atem:invoke>";
        const param_open = "<atem:parameter name=\"";
        const param_close = "</atem:parameter>";

        while (std.mem.indexOfPos(u8, payload, pos, invoke_open)) |inv_start| {
            const name_start = inv_start + invoke_open.len;
            const name_end = std.mem.indexOfScalarPos(u8, payload, name_start, '"') orelse break;
            const fn_name = std.mem.trim(u8, payload[name_start..name_end], " \t\r\n");
            const gt_pos = std.mem.indexOfScalarPos(u8, payload, name_end + 1, '>') orelse break;
            const body_start = gt_pos + 1;
            const body_end = std.mem.indexOfPos(u8, payload, body_start, invoke_close) orelse payload.len;
            const body = payload[body_start..body_end];

            var args_buf: std.ArrayList(u8) = .empty;
            defer args_buf.deinit(self.allocator);
            try args_buf.append(self.allocator, '{');

            var p_cursor: usize = 0;
            var p_count: usize = 0;
            while (std.mem.indexOfPos(u8, body, p_cursor, param_open)) |ps| {
                const pn_start = ps + param_open.len;
                const pn_end = std.mem.indexOfScalarPos(u8, body, pn_start, '"') orelse break;
                const p_name = body[pn_start..pn_end];
                const pgt = std.mem.indexOfScalarPos(u8, body, pn_end + 1, '>') orelse break;
                const pv_start = pgt + 1;
                const pv_end = std.mem.indexOfPos(u8, body, pv_start, param_close) orelse break;
                const p_val = body[pv_start..pv_end];

                if (p_count > 0) try args_buf.append(self.allocator, ',');
                try template.appendJsonQuotedString(&args_buf, self.allocator, p_name);
                try args_buf.append(self.allocator, ':');
                const schema_t = self.lookupParamSchemaType(fn_name, p_name);
                try self.appendCoercedParamValue(&args_buf, p_val, schema_t);
                p_count += 1;
                p_cursor = pv_end + param_close.len;
            }
            try args_buf.append(self.allocator, '}');

            if (try self.emitPrevalidatedCallOwned(out_calls, fn_name, &args_buf)) {
                emitted += 1;
            }
            pos = if (body_end + invoke_close.len <= payload.len) body_end + invoke_close.len else payload.len;
        }
        return emitted;
    }

    fn appendCoercedParamValue(
        self: *StreamParser,
        out: *std.ArrayList(u8),
        raw_val: []const u8,
        schema_t: ParamSchemaType,
    ) std.mem.Allocator.Error!void {
        const trimmed = std.mem.trim(u8, raw_val, " \t\r\n");
        if (schema_t == .string) {
            try template.appendJsonQuotedString(out, self.allocator, raw_val);
            return;
        }
        if (trimmed.len > 0 and (trimmed[0] == '{' or trimmed[0] == '[' or
            std.mem.eql(u8, trimmed, "true") or std.mem.eql(u8, trimmed, "false") or
            std.mem.eql(u8, trimmed, "null")))
        {
            if (std.json.parseFromSlice(std.json.Value, self.allocator, trimmed, .{})) |*parsed| {
                defer parsed.deinit();
                try serializeJsonValue(out, self.allocator, parsed.value);
                return;
            } else |_| {}
        }
        if ((schema_t == .integer or schema_t == .number) and trimmed.len > 0) {
            if (std.json.parseFromSlice(std.json.Value, self.allocator, trimmed, .{})) |*parsed| {
                defer parsed.deinit();
                if (parsed.value == .integer or parsed.value == .float) {
                    try serializeJsonValue(out, self.allocator, parsed.value);
                    return;
                }
            } else |_| {}
        }
        try template.appendJsonQuotedString(out, self.allocator, raw_val);
    }

    /// Parses XML `<function=NAME><parameter=K>V</parameter></function>` blocks.
    /// Scans for the LAST `</parameter>` before the next `<parameter=` or `</function>`
    /// so `</parameter>` inside file payloads never truncates the parameter!
    fn tryParseXmlFunctionCalls(
        self: *StreamParser,
        payload: []const u8,
        out_calls: *std.ArrayList(ParsedToolCall),
    ) std.mem.Allocator.Error!usize {
        var count: usize = 0;
        var pos: usize = 0;

        while (std.mem.indexOfPos(u8, payload, pos, "<function=")) |fn_start| {
            const name_start = fn_start + "<function=".len;
            const gt_pos = std.mem.indexOfScalarPos(u8, payload, name_start, '>') orelse break;
            const fn_name = std.mem.trim(u8, payload[name_start..gt_pos], " \t\r\n\"'");
            if (fn_name.len == 0) {
                pos = gt_pos + 1;
                continue;
            }

            const body_start = gt_pos + 1;
            const next_fn = std.mem.indexOfPos(u8, payload, body_start, "<function=");
            const search_limit = next_fn orelse payload.len;
            // Scan for the last `</function>` before the next `<function=` (or end of payload).
            const body_end = std.mem.lastIndexOf(u8, payload[body_start..search_limit], "</function>") orelse
                (search_limit - body_start);
            const fn_body = payload[body_start .. body_start + body_end];

            var args_json: std.ArrayList(u8) = .empty;
            defer args_json.deinit(self.allocator);
            try args_json.append(self.allocator, '{');

            var p_cursor: usize = 0;
            var param_idx: usize = 0;
            while (std.mem.indexOfPos(u8, fn_body, p_cursor, "<parameter=")) |p_start| {
                const k_start = p_start + "<parameter=".len;
                const k_gt = std.mem.indexOfScalarPos(u8, fn_body, k_start, '>') orelse break;
                const key = std.mem.trim(u8, fn_body[k_start..k_gt], " \t\r\n\"'");
                const val_start = k_gt + 1;

                // Boundary before next `<parameter=` (or end of function body).
                const next_param = std.mem.indexOfPos(u8, fn_body, val_start, "<parameter=") orelse fn_body.len;
                const region = fn_body[val_start..next_param];

                // Scan for LAST `</parameter>` before next opener so closing tags inside file payloads don't truncate!
                const close_rel = std.mem.lastIndexOf(u8, region, "</parameter>") orelse region.len;
                const raw_val = stripSingleFramingNewlines(region[0..close_rel]);

                if (key.len > 0) {
                    if (param_idx > 0) try args_json.append(self.allocator, ',');
                    try template.appendJsonQuotedString(&args_json, self.allocator, key);
                    try args_json.append(self.allocator, ':');
                    const expected_type = self.lookupParamSchemaType(fn_name, key);
                    try appendXmlParamValueAsJson(self.allocator, &args_json, raw_val, expected_type);
                    param_idx += 1;
                }

                p_cursor = if (next_param < fn_body.len) next_param else fn_body.len;
            }
            try args_json.append(self.allocator, '}');

            if (try self.emitPrevalidatedCallOwned(out_calls, fn_name, &args_json)) {
                count += 1;
            }

            pos = if (next_fn) |nf| nf else payload.len;
        }
        return count;
    }

    fn tryParseJsonToolCalls(
        self: *StreamParser,
        payload: []const u8,
        out_calls: *std.ArrayList(ParsedToolCall),
    ) std.mem.Allocator.Error!usize {
        if (payload.len < 2 or (payload[0] != '{' and payload[0] != '[')) return 0;

        var parsed_opt: ?std.json.Parsed(std.json.Value) = std.json.parseFromSlice(std.json.Value, self.allocator, payload, .{}) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => null,
        };

        var repaired_buf: ?[]u8 = null;
        defer if (repaired_buf) |rb| self.allocator.free(rb);

        if (parsed_opt == null) {
            repaired_buf = try repairJsonTolerant(self.allocator, payload);
            parsed_opt = std.json.parseFromSlice(std.json.Value, self.allocator, repaired_buf.?, .{}) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                else => null,
            };
        }

        if (parsed_opt == null) return 0;
        var parsed = parsed_opt.?;
        defer parsed.deinit();

        var count: usize = 0;
        switch (parsed.value) {
            .object => |obj| {
                if (try self.extractCallFromJsonObject(obj, out_calls)) count += 1;
            },
            .array => |arr| {
                for (arr.items) |item| {
                    if (item == .object) {
                        if (try self.extractCallFromJsonObject(item.object, out_calls)) count += 1;
                    }
                }
            },
            else => {},
        }
        return count;
    }

    fn extractCallFromJsonObject(
        self: *StreamParser,
        obj: std.json.ObjectMap,
        out_calls: *std.ArrayList(ParsedToolCall),
    ) std.mem.Allocator.Error!bool {
        // Support both `{"name":..., "arguments":...}` and nested `{"function":{"name":..., "arguments":...}}`.
        const target = if (obj.get("function")) |fv|
            if (fv == .object) fv.object else obj
        else
            obj;

        const name_val = target.get("name") orelse return false;
        const fn_name = switch (name_val) {
            .string => |s| if (s.len > 0) s else return false,
            else => return false,
        };

        var args_buf: std.ArrayList(u8) = .empty;
        defer args_buf.deinit(self.allocator);
        var already_validated = true;

        const raw_args = target.get("arguments") orelse target.get("parameters");
        if (raw_args) |args_val| {
            switch (args_val) {
                .string => |s| {
                    const trimmed = std.mem.trim(u8, s, " \t\r\n");
                    if (trimmed.len == 0) {
                        try args_buf.appendSlice(self.allocator, "{}");
                    } else {
                        // Validate stringified arguments (and apply tolerant repair if needed).
                        if (std.json.parseFromSlice(std.json.Value, self.allocator, trimmed, .{})) |p| {
                            var mp = p;
                            defer mp.deinit();
                            try serializeJsonValue(&args_buf, self.allocator, mp.value);
                        } else |err| {
                            if (err == error.OutOfMemory) return error.OutOfMemory;
                            const rep = try repairJsonTolerant(self.allocator, trimmed);
                            defer self.allocator.free(rep);
                            try args_buf.appendSlice(self.allocator, rep);
                            already_validated = false;
                        }
                    }
                },
                else => {
                    try serializeJsonValue(&args_buf, self.allocator, args_val);
                },
            }
        } else {
            try args_buf.appendSlice(self.allocator, "{}");
        }

        if (already_validated) {
            return self.emitPrevalidatedCallOwned(out_calls, fn_name, &args_buf);
        }
        return self.emitValidatedCall(out_calls, fn_name, args_buf.items);
    }

    /// Parses Llama-3 Python-style function calls: `func(k1="v1", k2=42, flag=True)`.
    fn tryParsePythonStyleCalls(
        self: *StreamParser,
        payload: []const u8,
        out_calls: *std.ArrayList(ParsedToolCall),
    ) std.mem.Allocator.Error!usize {
        var count: usize = 0;
        var pos: usize = 0;

        while (pos < payload.len) {
            while (pos < payload.len and (payload[pos] == ' ' or payload[pos] == '\t' or payload[pos] == '\r' or payload[pos] == '\n' or payload[pos] == ';')) : (pos += 1) {}
            if (pos >= payload.len) break;

            const name_start = pos;
            while (pos < payload.len and isIdentChar(payload[pos])) : (pos += 1) {}
            const fn_name = payload[name_start..pos];
            if (fn_name.len == 0) break;

            while (pos < payload.len and (payload[pos] == ' ' or payload[pos] == '\t')) : (pos += 1) {}
            if (pos >= payload.len or payload[pos] != '(') break;
            pos += 1;

            const args_start = pos;
            const close_paren = findMatchingCloseParen(payload, args_start) orelse break;
            const args_slice = std.mem.trim(u8, payload[args_start..close_paren], " \t\r\n");
            pos = close_paren + 1;

            var args_json: std.ArrayList(u8) = .empty;
            defer args_json.deinit(self.allocator);
            try args_json.append(self.allocator, '{');

            if (args_slice.len > 0) {
                var a_pos: usize = 0;
                var arg_idx: usize = 0;
                var ok = true;
                while (a_pos < args_slice.len) {
                    while (a_pos < args_slice.len and (args_slice[a_pos] == ' ' or args_slice[a_pos] == '\t' or args_slice[a_pos] == '\r' or args_slice[a_pos] == '\n' or args_slice[a_pos] == ',')) : (a_pos += 1) {}
                    if (a_pos >= args_slice.len) break;

                    const k_start = a_pos;
                    while (a_pos < args_slice.len and isIdentChar(args_slice[a_pos])) : (a_pos += 1) {}
                    const key = args_slice[k_start..a_pos];
                    while (a_pos < args_slice.len and (args_slice[a_pos] == ' ' or args_slice[a_pos] == '\t')) : (a_pos += 1) {}
                    if (key.len == 0 or a_pos >= args_slice.len or args_slice[a_pos] != '=') {
                        ok = false;
                        break;
                    }
                    a_pos += 1;
                    while (a_pos < args_slice.len and (args_slice[a_pos] == ' ' or args_slice[a_pos] == '\t')) : (a_pos += 1) {}
                    const v_start = a_pos;
                    const v_end = findPythonArgValueEnd(args_slice, v_start);
                    const raw_v = std.mem.trim(u8, args_slice[v_start..v_end], " \t\r\n");
                    a_pos = v_end;

                    if (arg_idx > 0) try args_json.append(self.allocator, ',');
                    try template.appendJsonQuotedString(&args_json, self.allocator, key);
                    try args_json.append(self.allocator, ':');
                    if (!try appendPythonLiteralAsJson(self.allocator, &args_json, raw_v)) {
                        ok = false;
                        break;
                    }
                    arg_idx += 1;
                }
                if (!ok) continue;
            }
            try args_json.append(self.allocator, '}');

            if (try self.emitPrevalidatedCallOwned(out_calls, fn_name, &args_json)) {
                count += 1;
            }
        }
        return count;
    }

    /// Truncation salvage: emits `NAME + "{}"` ONLY if the tool name is complete and valid
    /// (and declared when `declared_tools` is provided). Never emits partial argument values.
    fn trySalvageTruncatedTool(
        self: *StreamParser,
        dialect: ToolDialect,
        payload: []const u8,
    ) std.mem.Allocator.Error!?ParsedToolCall {
        const maybe_name: ?[]const u8 = switch (dialect) {
            .hermes_xml_or_json => extractCompleteXmlFunctionName(payload) orelse extractCompleteJsonToolName(payload),
            .llama_python => extractCompleteJsonToolName(payload) orelse extractCompletePythonCallName(payload),
            .mistral_json => extractCompleteJsonToolName(payload),
            .muse_atem => blk: {
                if (std.mem.indexOf(u8, payload, "<atem:invoke name=\"")) |p| {
                    const start = p + "<atem:invoke name=\"".len;
                    if (std.mem.indexOfScalarPos(u8, payload, start, '"')) |end| {
                        const name = std.mem.trim(u8, payload[start..end], " \t\r\n");
                        if (name.len > 0) break :blk name;
                    }
                }
                break :blk null;
            },
        };
        const fn_name = maybe_name orelse return null;
        if (!self.isAllowedToolName(fn_name)) return null;

        const call_id = try std.fmt.allocPrint(self.allocator, "{s}{d}", .{
            self.call_id_prefix_buf[0..self.call_id_prefix_len],
            self.next_call_index,
        });
        errdefer self.allocator.free(call_id);
        const owned_name = try self.allocator.dupe(u8, fn_name);
        errdefer self.allocator.free(owned_name);
        const owned_args = try self.allocator.dupe(u8, "{}");
        self.next_call_index += 1;
        return .{
            .id = call_id,
            .name = owned_name,
            .arguments = owned_args,
        };
    }
};

fn dialectOpener(dialect: ToolDialect) []const u8 {
    return switch (dialect) {
        .hermes_xml_or_json => TOOL_OPEN_TAG,
        .llama_python => LLAMA_PYTHON_TAG,
        .mistral_json => MISTRAL_TOOL_TAG,
        .muse_atem => MUSE_ATEM_OPEN_TAG,
    };
}

fn stripSingleFramingNewlines(raw: []const u8) []const u8 {
    var s = raw;
    if (std.mem.startsWith(u8, s, "\r\n")) {
        s = s[2..];
    } else if (s.len > 0 and s[0] == '\n') {
        s = s[1..];
    }
    if (std.mem.endsWith(u8, s, "\r\n")) {
        s = s[0 .. s.len - 2];
    } else if (s.len > 0 and s[s.len - 1] == '\n') {
        s = s[0 .. s.len - 1];
    }
    return s;
}

fn parseJsonSchemaTypeName(type_str: []const u8) ParamSchemaType {
    if (std.mem.eql(u8, type_str, "string")) return .string;
    if (std.mem.eql(u8, type_str, "boolean")) return .boolean;
    if (std.mem.eql(u8, type_str, "integer")) return .integer;
    if (std.mem.eql(u8, type_str, "number")) return .number;
    if (std.mem.eql(u8, type_str, "object")) return .object;
    if (std.mem.eql(u8, type_str, "array")) return .array;
    return .any;
}

fn collectToolParamSchemasFromValue(
    allocator: std.mem.Allocator,
    tool_name: []const u8,
    root_val: std.json.Value,
    out: *std.ArrayList(ToolParamSchema),
) std.mem.Allocator.Error!void {
    if (root_val != .object) return;
    const props_v = root_val.object.get("properties") orelse return;
    if (props_v != .object) return;

    var it = props_v.object.iterator();
    while (it.next()) |kv| {
        const param_name = kv.key_ptr.*;
        if (param_name.len == 0 or kv.value_ptr.* != .object) continue;
        const type_v = kv.value_ptr.*.object.get("type") orelse continue;
        const param_type: ParamSchemaType = switch (type_v) {
            .string => |s| parseJsonSchemaTypeName(s),
            .array => |arr| blk: {
                for (arr.items) |elem| {
                    if (elem == .string and !std.mem.eql(u8, elem.string, "null")) {
                        const t = parseJsonSchemaTypeName(elem.string);
                        if (t != .any) break :blk t;
                    }
                }
                break :blk .any;
            },
            else => .any,
        };
        if (param_type == .any) continue;

        const owned_tool = try allocator.dupe(u8, tool_name);
        errdefer allocator.free(owned_tool);
        const owned_param = try allocator.dupe(u8, param_name);
        errdefer allocator.free(owned_param);
        try out.append(allocator, .{
            .tool_name = owned_tool,
            .param_name = owned_param,
            .param_type = param_type,
        });
    }
}

fn collectToolParamSchemas(
    allocator: std.mem.Allocator,
    tool: template.ToolDefinition,
    out: *std.ArrayList(ToolParamSchema),
) std.mem.Allocator.Error!void {
    if (tool.name.len == 0) return;
    if (tool.parameters_value) |pv| {
        return collectToolParamSchemasFromValue(allocator, tool.name, pv, out);
    }
    const trimmed = std.mem.trim(u8, tool.parameters_json, " \t\r\n");
    if (trimmed.len < 2 or trimmed[0] != '{') return;

    var parsed = std.json.parseFromSlice(std.json.Value, allocator, trimmed, .{}) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return,
    };
    defer parsed.deinit();

    return collectToolParamSchemasFromValue(allocator, tool.name, parsed.value, out);
}

fn stripMatchingQuotes(s: []const u8) []const u8 {
    if (s.len >= 2 and ((s[0] == '"' and s[s.len - 1] == '"') or (s[0] == '\'' and s[s.len - 1] == '\''))) {
        return std.mem.trim(u8, s[1 .. s.len - 1], " \t\r\n");
    }
    return s;
}

fn parseSchemaBoolLiteral(s: []const u8) ?bool {
    if (std.ascii.eqlIgnoreCase(s, "true") or std.ascii.eqlIgnoreCase(s, "yes") or std.mem.eql(u8, s, "1")) {
        return true;
    }
    if (std.ascii.eqlIgnoreCase(s, "false") or std.ascii.eqlIgnoreCase(s, "no") or std.mem.eql(u8, s, "0")) {
        return false;
    }
    return null;
}

pub fn appendXmlParamValueAsJson(
    allocator: std.mem.Allocator,
    out: *std.ArrayList(u8),
    raw_val: []const u8,
    expected_type: ParamSchemaType,
) std.mem.Allocator.Error!void {
    const trimmed = std.mem.trim(u8, raw_val, " \t\r\n");

    switch (expected_type) {
        .string => {
            try template.appendJsonQuotedString(out, allocator, raw_val);
            return;
        },
        .boolean => {
            const unq = stripMatchingQuotes(trimmed);
            if (parseSchemaBoolLiteral(unq)) |b| {
                try out.appendSlice(allocator, if (b) "true" else "false");
                return;
            }
            if (std.ascii.eqlIgnoreCase(unq, "null") or std.ascii.eqlIgnoreCase(unq, "none")) {
                try out.appendSlice(allocator, "null");
                return;
            }
            try template.appendJsonQuotedString(out, allocator, raw_val);
            return;
        },
        .integer => {
            const unq = stripMatchingQuotes(trimmed);
            if (unq.len > 0) {
                const num_slice = if (unq[0] == '+') unq[1..] else unq;
                if (std.fmt.parseInt(i64, num_slice, 10)) |iv| {
                    var nbuf: [32]u8 = undefined;
                    const s = std.fmt.bufPrint(&nbuf, "{d}", .{iv}) catch unreachable;
                    try out.appendSlice(allocator, s);
                    return;
                } else |_| {}
            }
            if (std.ascii.eqlIgnoreCase(unq, "null") or std.ascii.eqlIgnoreCase(unq, "none")) {
                try out.appendSlice(allocator, "null");
                return;
            }
            try template.appendJsonQuotedString(out, allocator, raw_val);
            return;
        },
        .number => {
            const unq = stripMatchingQuotes(trimmed);
            if (unq.len > 0) {
                const num_slice = if (unq[0] == '+') unq[1..] else unq;
                if (std.json.parseFromSlice(std.json.Value, allocator, num_slice, .{})) |p| {
                    var mp = p;
                    defer mp.deinit();
                    switch (mp.value) {
                        .integer, .float, .number_string => {
                            try serializeJsonValue(out, allocator, mp.value);
                            return;
                        },
                        else => {},
                    }
                } else |err| {
                    if (err == error.OutOfMemory) return error.OutOfMemory;
                }
            }
            if (std.ascii.eqlIgnoreCase(unq, "null") or std.ascii.eqlIgnoreCase(unq, "none")) {
                try out.appendSlice(allocator, "null");
                return;
            }
            try template.appendJsonQuotedString(out, allocator, raw_val);
            return;
        },
        .object, .array => {
            const want_open: u8 = if (expected_type == .object) '{' else '[';
            if (trimmed.len >= 2 and trimmed[0] == want_open) {
                if (std.json.parseFromSlice(std.json.Value, allocator, trimmed, .{})) |p| {
                    var mp = p;
                    defer mp.deinit();
                    try serializeJsonValue(out, allocator, mp.value);
                    return;
                } else |err| {
                    if (err == error.OutOfMemory) return error.OutOfMemory;
                }
            }
            try template.appendJsonQuotedString(out, allocator, raw_val);
            return;
        },
        .any => {},
    }

    // Schema-unspecified fallback: parse structured JSON or exact boolean/Python/null primitives.
    if (trimmed.len > 0 and trimmed.len == raw_val.len) {
        if (std.mem.eql(u8, trimmed, "True")) {
            try out.appendSlice(allocator, "true");
            return;
        }
        if (std.mem.eql(u8, trimmed, "False")) {
            try out.appendSlice(allocator, "false");
            return;
        }
        if (std.mem.eql(u8, trimmed, "None")) {
            try out.appendSlice(allocator, "null");
            return;
        }
        if (trimmed[0] == '{' or trimmed[0] == '[' or
            std.mem.eql(u8, trimmed, "true") or
            std.mem.eql(u8, trimmed, "false") or
            std.mem.eql(u8, trimmed, "null"))
        {
            if (std.json.parseFromSlice(std.json.Value, allocator, trimmed, .{})) |p| {
                var mp = p;
                defer mp.deinit();
                try serializeJsonValue(out, allocator, mp.value);
                return;
            } else |err| {
                if (err == error.OutOfMemory) return error.OutOfMemory;
            }
        }
    }
    try template.appendJsonQuotedString(out, allocator, raw_val);
}

/// Tolerant JSON repair pass (always followed by strict `std.json.parseFromSlice` re-validation):
/// 1. Escapes raw control bytes `< 0x20` inside string literals.
/// 2. Fixes invalid backslash escapes (`\x` -> `\\x`).
/// 3. Escapes unescaped inner double quotes inside string values when not followed by JSON delimiters.
/// 4. Strips trailing commas before `}` or `]` outside strings.
pub fn repairJsonTolerant(allocator: std.mem.Allocator, input: []const u8) std.mem.Allocator.Error![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    try out.ensureTotalCapacity(allocator, input.len + 16);

    var in_string = false;
    var i: usize = 0;
    while (i < input.len) {
        const b = input[i];
        if (!in_string) {
            if (b == '"') {
                in_string = true;
                try out.append(allocator, b);
                i += 1;
                continue;
            }
            // Strip trailing commas before `}` or `]`.
            if (b == ',') {
                var j = i + 1;
                while (j < input.len and (input[j] == ' ' or input[j] == '\t' or input[j] == '\r' or input[j] == '\n')) : (j += 1) {}
                if (j < input.len and (input[j] == '}' or input[j] == ']')) {
                    i += 1;
                    continue;
                }
            }
            try out.append(allocator, b);
            i += 1;
        } else {
            if (b == '\\') {
                if (i + 1 < input.len) {
                    const nxt = input[i + 1];
                    switch (nxt) {
                        '"', '\\', '/', 'b', 'f', 'n', 'r', 't' => {
                            try out.append(allocator, '\\');
                            try out.append(allocator, nxt);
                            i += 2;
                            continue;
                        },
                        'u' => {
                            if (i + 5 < input.len and
                                isHexDigit(input[i + 2]) and isHexDigit(input[i + 3]) and
                                isHexDigit(input[i + 4]) and isHexDigit(input[i + 5]))
                            {
                                try out.appendSlice(allocator, input[i .. i + 6]);
                                i += 6;
                                continue;
                            }
                            try out.appendSlice(allocator, "\\\\u");
                            i += 2;
                            continue;
                        },
                        else => {
                            try out.appendSlice(allocator, "\\\\");
                            i += 1;
                            continue;
                        },
                    }
                } else {
                    try out.appendSlice(allocator, "\\\\");
                    i += 1;
                    continue;
                }
            }
            if (b == '"') {
                // Heuristic: check if this quote genuinely closes the string by peeking at the
                // next non-whitespace byte (`:` / `,` / `}` / `]` / EOF).
                var j = i + 1;
                while (j < input.len and (input[j] == ' ' or input[j] == '\t' or input[j] == '\r' or input[j] == '\n')) : (j += 1) {}
                if (j >= input.len or input[j] == ':' or input[j] == ',' or input[j] == '}' or input[j] == ']') {
                    in_string = false;
                    try out.append(allocator, '"');
                } else {
                    try out.appendSlice(allocator, "\\\"");
                }
                i += 1;
                continue;
            }
            if (b < 0x20) {
                switch (b) {
                    '\n' => try out.appendSlice(allocator, "\\n"),
                    '\r' => try out.appendSlice(allocator, "\\r"),
                    '\t' => try out.appendSlice(allocator, "\\t"),
                    '\x08' => try out.appendSlice(allocator, "\\b"),
                    '\x0c' => try out.appendSlice(allocator, "\\f"),
                    else => {
                        const hex = "0123456789abcdef";
                        const esc = [6]u8{ '\\', 'u', '0', '0', hex[(b >> 4) & 0x0f], hex[b & 0x0f] };
                        try out.appendSlice(allocator, &esc);
                    },
                }
                i += 1;
                continue;
            }
            try out.append(allocator, b);
            i += 1;
        }
    }

    return out.toOwnedSlice(allocator);
}

fn isHexDigit(b: u8) bool {
    return (b >= '0' and b <= '9') or (b >= 'a' and b <= 'f') or (b >= 'A' and b <= 'F');
}

fn isIdentChar(b: u8) bool {
    return (b >= 'a' and b <= 'z') or (b >= 'A' and b <= 'Z') or (b >= '0' and b <= '9') or b == '_' or b == '-' or b == '.';
}

fn findBalancedJsonEnd(buf: []const u8) ?usize {
    var pos: usize = 0;
    while (pos < buf.len and (buf[pos] == ' ' or buf[pos] == '\t' or buf[pos] == '\r' or buf[pos] == '\n')) : (pos += 1) {}
    if (pos >= buf.len) return null;
    if (buf[pos] != '[' and buf[pos] != '{') return null;

    var depth: usize = 0;
    var in_str = false;
    var esc = false;
    var i = pos;
    while (i < buf.len) : (i += 1) {
        const c = buf[i];
        if (in_str) {
            if (esc) {
                esc = false;
            } else if (c == '\\') {
                esc = true;
            } else if (c == '"') {
                in_str = false;
            }
        } else {
            if (c == '"') {
                in_str = true;
            } else if (c == '{' or c == '[') {
                depth += 1;
            } else if (c == '}' or c == ']') {
                if (depth == 0) return null;
                depth -= 1;
                if (depth == 0) return i + 1;
            }
        }
    }
    return null;
}

fn findMatchingCloseParen(s: []const u8, start: usize) ?usize {
    var depth: usize = 1;
    var quote: u8 = 0;
    var esc = false;
    var i = start;
    while (i < s.len) : (i += 1) {
        const c = s[i];
        if (quote != 0) {
            if (esc) {
                esc = false;
            } else if (c == '\\') {
                esc = true;
            } else if (c == quote) {
                quote = 0;
            }
        } else {
            if (c == '"' or c == '\'') {
                quote = c;
            } else if (c == '(') {
                depth += 1;
            } else if (c == ')') {
                depth -= 1;
                if (depth == 0) return i;
            }
        }
    }
    return null;
}

fn findPythonArgValueEnd(s: []const u8, start: usize) usize {
    var depth: usize = 0;
    var quote: u8 = 0;
    var esc = false;
    var i = start;
    while (i < s.len) : (i += 1) {
        const c = s[i];
        if (quote != 0) {
            if (esc) {
                esc = false;
            } else if (c == '\\') {
                esc = true;
            } else if (c == quote) {
                quote = 0;
            }
        } else {
            if (c == '"' or c == '\'') {
                quote = c;
            } else if (c == '[' or c == '{' or c == '(') {
                depth += 1;
            } else if (c == ']' or c == '}' or c == ')') {
                if (depth > 0) depth -= 1;
            } else if (c == ',' and depth == 0) {
                return i;
            }
        }
    }
    return s.len;
}

fn appendPythonLiteralAsJson(
    allocator: std.mem.Allocator,
    out: *std.ArrayList(u8),
    raw: []const u8,
) std.mem.Allocator.Error!bool {
    if (raw.len == 0) return false;
    if (std.mem.eql(u8, raw, "True") or std.mem.eql(u8, raw, "true")) {
        try out.appendSlice(allocator, "true");
        return true;
    }
    if (std.mem.eql(u8, raw, "False") or std.mem.eql(u8, raw, "false")) {
        try out.appendSlice(allocator, "false");
        return true;
    }
    if (std.mem.eql(u8, raw, "None") or std.mem.eql(u8, raw, "null")) {
        try out.appendSlice(allocator, "null");
        return true;
    }
    // Single-quoted Python string `'...'` -> JSON double-quoted string.
    if (raw.len >= 2 and raw[0] == '\'' and raw[raw.len - 1] == '\'') {
        var unesc: std.ArrayList(u8) = .empty;
        defer unesc.deinit(allocator);
        var i: usize = 1;
        while (i + 1 < raw.len) : (i += 1) {
            if (raw[i] == '\\' and i + 2 < raw.len) {
                i += 1;
                switch (raw[i]) {
                    'n' => try unesc.append(allocator, '\n'),
                    'r' => try unesc.append(allocator, '\r'),
                    't' => try unesc.append(allocator, '\t'),
                    '\'' => try unesc.append(allocator, '\''),
                    '"' => try unesc.append(allocator, '"'),
                    '\\' => try unesc.append(allocator, '\\'),
                    else => {
                        try unesc.append(allocator, '\\');
                        try unesc.append(allocator, raw[i]);
                    },
                }
            } else {
                try unesc.append(allocator, raw[i]);
            }
        }
        try template.appendJsonQuotedString(out, allocator, unesc.items);
        return true;
    }
    // Valid JSON literal (double-quoted string, number, array, object).
    if (std.json.parseFromSlice(std.json.Value, allocator, raw, .{})) |p| {
        var mp = p;
        defer mp.deinit();
        try serializeJsonValue(out, allocator, mp.value);
        return true;
    } else |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        return false;
    }
}

fn extractCompleteXmlFunctionName(payload: []const u8) ?[]const u8 {
    const idx = std.mem.indexOf(u8, payload, "<function=") orelse return null;
    const start = idx + "<function=".len;
    const gt = std.mem.indexOfScalarPos(u8, payload, start, '>') orelse return null;
    const name = std.mem.trim(u8, payload[start..gt], " \t\r\n\"'");
    return if (name.len > 0) name else null;
}

fn extractCompleteJsonToolName(payload: []const u8) ?[]const u8 {
    const key = "\"name\"";
    const kpos = std.mem.indexOf(u8, payload, key) orelse return null;
    var p = kpos + key.len;
    while (p < payload.len and (payload[p] == ' ' or payload[p] == '\t' or payload[p] == '\r' or payload[p] == '\n')) : (p += 1) {}
    if (p >= payload.len or payload[p] != ':') return null;
    p += 1;
    while (p < payload.len and (payload[p] == ' ' or payload[p] == '\t' or payload[p] == '\r' or payload[p] == '\n')) : (p += 1) {}
    if (p >= payload.len or payload[p] != '"') return null;
    p += 1;
    const start = p;
    while (p < payload.len) : (p += 1) {
        if (payload[p] == '\\') {
            p += 1;
            continue;
        }
        if (payload[p] == '"') {
            const name = payload[start..p];
            return if (name.len > 0) name else null;
        }
    }
    return null;
}

fn extractCompletePythonCallName(payload: []const u8) ?[]const u8 {
    var p: usize = 0;
    while (p < payload.len and (payload[p] == ' ' or payload[p] == '\t' or payload[p] == '\r' or payload[p] == '\n')) : (p += 1) {}
    const start = p;
    while (p < payload.len and isIdentChar(payload[p])) : (p += 1) {}
    const name = payload[start..p];
    if (name.len == 0) return null;
    while (p < payload.len and (payload[p] == ' ' or payload[p] == '\t')) : (p += 1) {}
    if (p < payload.len and payload[p] == '(') return name;
    return null;
}

/// Span-gated exact short/long cyclic repetition-loop detector:
/// - Short cycle: period `p` in `4..64` repeating `>= 6` times (`span >= max(64, 6*p)`).
/// - Long cycle: period `p` in `65..256` repeating `>= 3` times (`span >= 3*p`, `>= 195` bytes).
/// Avoids false positives on normal structured JSON/code indentation by requiring
/// non-whitespace content and full multi-repeat spans.
inline fn checkRepetitionPeriod(buf: []const u8, tail4: u32, p: usize) bool {
    const n = buf.len;
    if (p <= 64) {
        if (p * 6 > n) return false;
        if (std.mem.readInt(u32, buf[n - p - 4 ..][0..4], .little) != tail4) return false;
        if (std.mem.readInt(u32, buf[n - 2 * p - 4 ..][0..4], .little) != tail4) return false;
        const reps: usize = @max(@as(usize, 6), (64 + p - 1) / p);
        const span = p * reps;
        if (span > n) return false;
        const unit = buf[n - p ..];
        var r: usize = 2;
        while (r <= reps) : (r += 1) {
            const start = n - r * p;
            if (!std.mem.eql(u8, buf[start .. start + p], unit)) return false;
        }
        return hasAlphanumericByte(unit);
    } else {
        if (p * 3 > n) return false;
        if (std.mem.readInt(u32, buf[n - p - 4 ..][0..4], .little) != tail4) return false;
        if (std.mem.readInt(u32, buf[n - 2 * p - 4 ..][0..4], .little) != tail4) return false;
        const unit = buf[n - p ..];
        const s1 = n - 2 * p;
        const s2 = n - 3 * p;
        return std.mem.eql(u8, buf[s1 .. s1 + p], unit) and
            std.mem.eql(u8, buf[s2 .. s2 + p], unit) and
            hasAlphanumericByte(unit);
    }
}

pub fn detectCyclicRepetition(buf: []const u8) bool {
    const n = buf.len;
    if (n < 64) return false;

    const max_p: usize = @min(@as(usize, 256), n / 3);
    if (max_p < 4) return false;

    const tail4 = std.mem.readInt(u32, buf[n - 4 ..][0..4], .little);
    const last_b = buf[n - 1];
    const prev_b = buf[n - 2];

    const V16 = @Vector(16, u8);
    const v_last: V16 = @splat(last_b);
    const v_prev: V16 = @splat(prev_b);

    const scan_start = n - 1 - max_p;
    const scan_end = n - 4; // exclusive; pos in [scan_start, scan_end) maps to p = n - 1 - pos in [4, max_p]
    var i = scan_start;
    while (i + 16 <= scan_end) : (i += 16) {
        const c1: V16 = buf[i..][0..16].*;
        const c0: V16 = buf[i - 1 ..][0..16].*;
        var mask: u16 = @bitCast((c1 == v_last) & (c0 == v_prev));
        while (mask != 0) {
            const bit: usize = @ctz(mask);
            const p = n - 1 - (i + bit);
            if (checkRepetitionPeriod(buf, tail4, p)) return true;
            mask &= mask - 1;
        }
    }
    while (i < scan_end) : (i += 1) {
        if (buf[i] == last_b and buf[i - 1] == prev_b) {
            const p = n - 1 - i;
            if (checkRepetitionPeriod(buf, tail4, p)) return true;
        }
    }
    return false;
}

/// Requires at least one alphanumeric (or non-ASCII UTF-8) byte so Markdown/code divider
/// rules (`--------`, `========`, `|---|---|`) and whitespace runs do not false-positive.
fn hasAlphanumericByte(s: []const u8) bool {
    for (s) |b| {
        if ((b >= 'a' and b <= 'z') or (b >= 'A' and b <= 'Z') or (b >= '0' and b <= '9') or b >= 0x80) {
            return true;
        }
    }
    return false;
}

fn appendUniqueString(
    allocator: std.mem.Allocator,
    list: *std.ArrayList([]u8),
    val: []const u8,
) std.mem.Allocator.Error!void {
    for (list.items) |existing| {
        if (std.mem.eql(u8, existing, val)) return;
    }
    const dup = try allocator.dupe(u8, val);
    errdefer allocator.free(dup);
    try list.append(allocator, dup);
}

fn suffixPrefixOverlap(haystack: []const u8, needle: []const u8) usize {
    if (haystack.len == 0 or needle.len <= 1) return 0;
    const max_len: usize = @min(haystack.len, needle.len - 1);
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
