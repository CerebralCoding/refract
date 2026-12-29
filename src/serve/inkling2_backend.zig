const std = @import("std");
const Io = std.Io;
const metal = @import("../metal/mod.zig");
const model = @import("../model/mod.zig");
const generation = @import("../generation/mod.zig");
const inkling2 = @import("../inkling2/mod.zig");
const template = @import("template.zig");
const tool_parser = @import("tool_parser.zig");
const vision_cache_mod = @import("vision_cache.zig");
const q38p_backend = @import("q38p_backend.zig");

const Device = metal.Device;
const Q38pStatsSnapshot = q38p_backend.Q38pStatsSnapshot;
const Q38pRunRequest = q38p_backend.Q38pRunRequest;
const Q38pRunOutcome = q38p_backend.Q38pRunOutcome;
const BatchStepFinished = q38p_backend.BatchStepFinished;

pub const DEFAULT_INKLING2_MAX_CONTEXT: usize = 32_768;
pub const MAX_INKLING2_CONTEXT: usize = 1_048_576;
pub const MAX_BATCH_SLOTS: usize = inkling2.session.MAX_BATCH_SLOTS;
pub const MAX_VERIFY_TOKENS: usize = inkling2.session.MAX_VERIFY_TOKENS;
pub const DEFAULT_PREFIX_CACHE_MAX_CAP_BYTES: u64 = 4 * 1024 * 1024 * 1024;
pub const MAX_IMAGE_RAW_BYTES: usize = 32 * 1024 * 1024;

pub const BatchSlotId = inkling2.session.BatchSlotId;
pub const BatchPrefillResult = inkling2.session.BatchPrefillResult;
pub const BatchStepResult = inkling2.session.BatchStepResult;
pub const DraftMode = inkling2.DraftMode;
pub const DenseQuantMode = inkling2.DenseQuantMode;

/// Special control token IDs for Inkling-2-Mini's structured chat protocol.
pub const InklingControlTokens = struct {
    msg_model: ?u32 = null,
    content_text: ?u32 = null,
    content_thinking: ?u32 = null,
    content_tool_json: ?u32 = null,
    end_message: ?u32 = null,
    end_sampling: ?u32 = null,

    pub fn detect(tok: *const model.Tokenizer) InklingControlTokens {
        return .{
            .msg_model = tok.lookupTokenId(inkling2.chat_format.MSG_MODEL),
            .content_text = tok.lookupTokenId(inkling2.chat_format.CONTENT_TEXT),
            .content_thinking = tok.lookupTokenId(inkling2.chat_format.CONTENT_THINKING),
            .content_tool_json = tok.lookupTokenId(inkling2.chat_format.CONTENT_TOOL_JSON),
            .end_message = tok.lookupTokenId(inkling2.chat_format.END_MESSAGE),
            .end_sampling = tok.lookupTokenId(inkling2.chat_format.END_SAMPLING),
        };
    }

    pub fn isControl(self: InklingControlTokens, tok: u32) bool {
        if (self.msg_model) |id| if (tok == id) return true;
        if (self.content_text) |id| if (tok == id) return true;
        if (self.content_thinking) |id| if (tok == id) return true;
        if (self.content_tool_json) |id| if (tok == id) return true;
        if (self.end_message) |id| if (tok == id) return true;
        if (self.end_sampling) |id| if (tok == id) return true;
        return false;
    }

    pub fn primaryStopTokenId(self: InklingControlTokens) ?u32 {
        return self.end_sampling orelse self.end_message;
    }
};

pub const AssistantPrefillMode = enum {
    none,
    model_header,
    thinking,
    text,
};

pub fn resolveAssistantPrefillMode(
    ctrl: InklingControlTokens,
    tool_count: usize,
    reasoning_effort: ?[]const u8,
    has_text_prefill: bool,
) AssistantPrefillMode {
    if (has_text_prefill) return .text;
    if (ctrl.msg_model == null) return .none;
    if (tool_count == 0) {
        const no_thinking = reasoning_effort != null and
            (std.mem.eql(u8, reasoning_effort.?, "none") or
                std.mem.eql(u8, reasoning_effort.?, "off") or
                std.mem.eql(u8, reasoning_effort.?, "0"));
        if (no_thinking) {
            return if (ctrl.content_text != null) .text else .model_header;
        }
        return if (ctrl.content_thinking != null) .thinking else .model_header;
    }
    return .model_header;
}

/// Appends deterministic Inkling-2-Mini assistant turn opener token IDs directly to `base_ids`
/// (zero full-prompt string copy), eliminating 1-2 wasted decode steps before the first visible token.
pub fn appendAssistantPrefillTokens(
    allocator: std.mem.Allocator,
    base_ids: []u32,
    ctrl: InklingControlTokens,
    mode: AssistantPrefillMode,
) ![]u32 {
    const extra: usize = switch (mode) {
        .none => 0,
        .model_header => if (ctrl.msg_model != null) 1 else 0,
        .thinking => (if (ctrl.msg_model != null) @as(usize, 1) else 0) +
            (if (ctrl.content_thinking != null) @as(usize, 1) else 0),
        .text => (if (ctrl.msg_model != null) @as(usize, 1) else 0) +
            (if (ctrl.content_text != null) @as(usize, 1) else 0),
    };
    if (extra == 0) return base_ids;
    const out = try allocator.realloc(base_ids, base_ids.len + extra);
    var idx = base_ids.len;
    if (ctrl.msg_model) |mm| {
        out[idx] = mm;
        idx += 1;
    }
    switch (mode) {
        .thinking => if (ctrl.content_thinking) |ct| {
            out[idx] = ct;
        },
        .text => if (ctrl.content_text) |ct| {
            out[idx] = ct;
        },
        .none, .model_header => {},
    }
    return out;
}

/// Formats messages into Inkling-2-Mini's native structured prompt, optionally leaving
/// `<|message_model|><|content_text|><prefill>` open for Anthropic assistant prefill.
pub fn formatMessagesWithPrefill(
    allocator: std.mem.Allocator,
    messages: []const template.ChatMessage,
    opts: inkling2.chat_format.FormatOptions,
    assistant_prefill: ?[]const u8,
) ![]u8 {
    const base = try inkling2.chat_format.formatMessages(allocator, messages, opts);
    const prefill = assistant_prefill orelse return base;
    defer allocator.free(base);

    const extra = inkling2.chat_format.MSG_MODEL.len + inkling2.chat_format.CONTENT_TEXT.len + prefill.len;
    const out = try allocator.alloc(u8, base.len + extra);
    var pos: usize = 0;
    @memcpy(out[pos..][0..base.len], base);
    pos += base.len;
    @memcpy(out[pos..][0..inkling2.chat_format.MSG_MODEL.len], inkling2.chat_format.MSG_MODEL);
    pos += inkling2.chat_format.MSG_MODEL.len;
    @memcpy(out[pos..][0..inkling2.chat_format.CONTENT_TEXT.len], inkling2.chat_format.CONTENT_TEXT);
    pos += inkling2.chat_format.CONTENT_TEXT.len;
    @memcpy(out[pos..][0..prefill.len], prefill);
    return out;
}

pub fn parseAssistantOutputWithPrefill(
    allocator: std.mem.Allocator,
    raw_text: []const u8,
    mode: AssistantPrefillMode,
) !inkling2.chat_format.ParsedInklingOutput {
    const prefix: []const u8 = switch (mode) {
        .thinking => inkling2.chat_format.CONTENT_THINKING,
        .model_header => inkling2.chat_format.MSG_MODEL,
        .none, .text => "",
    };
    if (prefix.len == 0) {
        return inkling2.chat_format.parseAssistantOutput(allocator, raw_text);
    }
    const prefixed = try allocator.alloc(u8, prefix.len + raw_text.len);
    defer allocator.free(prefixed);
    @memcpy(prefixed[0..prefix.len], prefix);
    @memcpy(prefixed[prefix.len..], raw_text);
    return inkling2.chat_format.parseAssistantOutput(allocator, prefixed);
}

pub fn countReasoningTokens(
    tokenizer: *const model.Tokenizer,
    ctrl: InklingControlTokens,
    gen_ids: []const u32,
    initial_in_thinking: bool,
) usize {
    var in_thinking = initial_in_thinking;
    var count: usize = 0;
    for (gen_ids) |tok| {
        if (ctrl.content_thinking) |id| if (tok == id) {
            in_thinking = true;
            continue;
        };
        if (ctrl.content_text) |id| if (tok == id) {
            in_thinking = false;
            continue;
        };
        if (ctrl.content_tool_json) |id| if (tok == id) {
            in_thinking = false;
            continue;
        };
        if (ctrl.msg_model) |id| if (tok == id) {
            in_thinking = false;
            continue;
        };
        if (ctrl.end_message) |id| if (tok == id) {
            in_thinking = false;
            continue;
        };
        if (ctrl.end_sampling) |id| if (tok == id) {
            in_thinking = false;
            continue;
        };
        if (in_thinking and !tokenizer.isSpecialId(tok)) {
            count += 1;
        }
    }
    return count;
}

/// Returns the length of the longest prefix of `bytes` that does not end inside
/// an incomplete multi-byte UTF-8 sequence (holding back at most 3 trailing bytes).
pub fn utf8CompletePrefixLen(bytes: []const u8) usize {
    if (bytes.len == 0) return 0;
    const max_back = @min(bytes.len, 3);
    var back: usize = 1;
    while (back <= max_back) : (back += 1) {
        const idx = bytes.len - back;
        const b = bytes[idx];
        if (b < 0x80) return bytes.len;
        if ((b & 0xC0) == 0x80) continue;
        const seq_len: usize = if ((b & 0xE0) == 0xC0)
            2
        else if ((b & 0xF0) == 0xE0)
            3
        else if ((b & 0xF8) == 0xF0)
            4
        else
            1;
        return if (back < seq_len) idx else bytes.len;
    }
    return bytes.len;
}

/// Reusable streaming text buffer guaranteeing complete UTF-8 emission across BPE token
/// boundaries and exact text-level `stop` sequence detection with minimal holdback.
pub const StopSequenceBuffer = struct {
    allocator: std.mem.Allocator,
    stop_sequences: []const []const u8,
    max_stop_len: usize,
    pending: std.ArrayList(u8) = .empty,
    hit_stop: bool = false,
    matched_stop: ?[]const u8 = null,

    pub fn init(allocator: std.mem.Allocator, stop_sequences: []const []const u8) StopSequenceBuffer {
        var max_len: usize = 1;
        for (stop_sequences) |s| {
            if (s.len > max_len) max_len = s.len;
        }
        return .{
            .allocator = allocator,
            .stop_sequences = stop_sequences,
            .max_stop_len = max_len,
        };
    }

    pub fn deinit(self: *StopSequenceBuffer) void {
        self.pending.deinit(self.allocator);
    }

    pub fn pushInto(self: *StopSequenceBuffer, bytes: []const u8, out: *std.ArrayList(u8)) !bool {
        if (bytes.len == 0) return true;
        if (self.stop_sequences.len == 0 and self.pending.items.len == 0) {
            const emit_len = utf8CompletePrefixLen(bytes);
            if (emit_len == bytes.len) {
                try out.appendSlice(self.allocator, bytes);
                return true;
            }
            if (emit_len > 0) try out.appendSlice(self.allocator, bytes[0..emit_len]);
            try self.pending.appendSlice(self.allocator, bytes[emit_len..]);
            return true;
        }
        try self.pending.appendSlice(self.allocator, bytes);

        if (self.stop_sequences.len > 0) {
            var earliest: ?usize = null;
            var earliest_seq: ?[]const u8 = null;
            for (self.stop_sequences) |seq| {
                if (seq.len == 0) continue;
                if (std.mem.indexOf(u8, self.pending.items, seq)) |idx| {
                    if (earliest == null or idx < earliest.?) {
                        earliest = idx;
                        earliest_seq = seq;
                    }
                }
            }
            if (earliest) |match_idx| {
                self.hit_stop = true;
                self.matched_stop = earliest_seq;
                if (match_idx > 0) try out.appendSlice(self.allocator, self.pending.items[0..match_idx]);
                self.pending.clearRetainingCapacity();
                return false;
            }
        }

        const holdback = self.max_stop_len - 1;
        if (self.pending.items.len <= holdback) return true;
        const safe_end = self.pending.items.len - holdback;
        const emit_len = utf8CompletePrefixLen(self.pending.items[0..safe_end]);
        if (emit_len == 0) return true;

        try out.appendSlice(self.allocator, self.pending.items[0..emit_len]);
        const rem = self.pending.items.len - emit_len;
        if (rem > 0) {
            std.mem.copyForwards(u8, self.pending.items[0..rem], self.pending.items[emit_len..]);
        }
        self.pending.items.len = rem;
        return true;
    }

    pub fn flushInto(self: *StopSequenceBuffer, out: *std.ArrayList(u8)) !void {
        if (self.pending.items.len == 0) return;
        try out.appendSlice(self.allocator, self.pending.items);
        self.pending.clearRetainingCapacity();
    }
};

pub const InklingStreamParserOptions = struct {
    stop_sequences: []const []const u8 = &.{},
    prefill_mode: AssistantPrefillMode = .none,
    stop_on_end_message: bool = false,
    ignore_eos: bool = false,
    min_tokens: usize = 0,
    parallel_tool_calls: bool = true,
    call_id_prefix: []const u8 = "call_",
};

/// Token-level streaming parser for Inkling-2-Mini's native control-token protocol
/// (`<|message_model|>`, `<|content_thinking|>`, `<|content_text|>`,
/// `<|content_invoke_tool_json|>`, `<|end_message|>`, `<|content_model_end_sampling|>`)
/// that produces Refract's standard `tool_parser.StreamDeltaView` so `/v1/chat/completions`,
/// `/v1/responses`, and `/v1/messages` share one unified delta pipeline.
pub const InklingStreamParser = struct {
    const Phase = enum {
        start,
        after_model_header,
        thinking,
        content,
        tool_json,
        plain,
    };

    allocator: std.mem.Allocator,
    tokenizer: *const model.Tokenizer,
    ctrl: InklingControlTokens,
    phase: Phase,
    stop_on_end_message: bool,
    ignore_eos: bool,
    min_tokens: usize,
    parallel_tool_calls: bool,
    call_id_prefix_buf: [32]u8 = @splat(0),
    call_id_prefix_len: usize = 0,

    content_buf: StopSequenceBuffer,
    thinking_buf: StopSequenceBuffer,
    tool_json_buf: std.ArrayList(u8) = .empty,

    out_content: std.ArrayList(u8) = .empty,
    out_reasoning: std.ArrayList(u8) = .empty,
    out_calls: std.ArrayList(tool_parser.ParsedToolCall) = .empty,

    tokens_processed: usize = 0,
    reasoning_tokens: usize = 0,
    tool_call_count: usize = 0,
    stopped: bool = false,
    stopped_on_end_msg: bool = false,

    pub fn init(
        allocator: std.mem.Allocator,
        tokenizer: *const model.Tokenizer,
        ctrl: InklingControlTokens,
        opts: InklingStreamParserOptions,
    ) InklingStreamParser {
        var prefix_buf: [32]u8 = @splat(0);
        const eff = if (opts.call_id_prefix.len > 0) opts.call_id_prefix else "call_";
        const plen = @min(eff.len, prefix_buf.len);
        @memcpy(prefix_buf[0..plen], eff[0..plen]);
        return .{
            .allocator = allocator,
            .tokenizer = tokenizer,
            .ctrl = ctrl,
            .phase = switch (opts.prefill_mode) {
                .none => .start,
                .model_header => .after_model_header,
                .thinking => .thinking,
                .text => .content,
            },
            .stop_on_end_message = opts.stop_on_end_message,
            .ignore_eos = opts.ignore_eos,
            .min_tokens = opts.min_tokens,
            .parallel_tool_calls = opts.parallel_tool_calls,
            .call_id_prefix_buf = prefix_buf,
            .call_id_prefix_len = plen,
            .content_buf = StopSequenceBuffer.init(allocator, opts.stop_sequences),
            .thinking_buf = StopSequenceBuffer.init(allocator, &.{}),
        };
    }

    pub fn deinit(self: *InklingStreamParser) void {
        self.clearBorrowedOutputs();
        self.out_content.deinit(self.allocator);
        self.out_reasoning.deinit(self.allocator);
        self.out_calls.deinit(self.allocator);
        self.tool_json_buf.deinit(self.allocator);
        self.content_buf.deinit();
        self.thinking_buf.deinit();
    }

    pub fn isStopped(self: *const InklingStreamParser) bool {
        return self.stopped or self.content_buf.hit_stop or self.stopped_on_end_msg;
    }

    pub fn hitStopSequence(self: *const InklingStreamParser) bool {
        return self.content_buf.hit_stop;
    }

    pub fn matchedStopSequence(self: *const InklingStreamParser) ?[]const u8 {
        return self.content_buf.matched_stop;
    }

    pub fn reasoningTokenCount(self: *const InklingStreamParser) usize {
        return self.reasoning_tokens;
    }

    pub fn hasEmittedToolCalls(self: *const InklingStreamParser) bool {
        return self.tool_call_count > 0;
    }

    pub fn isInThinkBlock(self: *const InklingStreamParser) bool {
        return self.phase == .thinking;
    }

    pub fn isInToolCall(self: *const InklingStreamParser) bool {
        return self.phase == .tool_json;
    }

    pub fn isInContentPhase(self: *const InklingStreamParser) bool {
        return self.phase == .content or self.phase == .plain;
    }

    fn clearBorrowedOutputs(self: *InklingStreamParser) void {
        self.out_content.clearRetainingCapacity();
        self.out_reasoning.clearRetainingCapacity();
        for (self.out_calls.items) |*tc| tc.deinit(self.allocator);
        self.out_calls.clearRetainingCapacity();
    }

    fn flushToolJson(self: *InklingStreamParser) !void {
        if (self.tool_json_buf.items.len == 0) return;
        defer self.tool_json_buf.clearRetainingCapacity();
        if (!self.parallel_tool_calls and self.tool_call_count >= 1) return;

        var parsed = std.json.parseFromSlice(std.json.Value, self.allocator, self.tool_json_buf.items, .{}) catch return;
        defer parsed.deinit();
        if (parsed.value != .object) return;
        const name_val = parsed.value.object.get("name") orelse return;
        if (name_val != .string or name_val.string.len == 0) return;

        const args_val = parsed.value.object.get("args") orelse parsed.value.object.get("arguments");
        const args_str = if (args_val) |av| blk: {
            var abuf: std.ArrayList(u8) = .empty;
            errdefer abuf.deinit(self.allocator);
            try tool_parser.serializeJsonValue(&abuf, self.allocator, av);
            break :blk try abuf.toOwnedSlice(self.allocator);
        } else try self.allocator.dupe(u8, "{}");
        errdefer self.allocator.free(args_str);

        const name_copy = try self.allocator.dupe(u8, name_val.string);
        errdefer self.allocator.free(name_copy);

        const call_idx = self.tool_call_count;
        const id_copy = try std.fmt.allocPrint(
            self.allocator,
            "{s}{d}",
            .{ self.call_id_prefix_buf[0..self.call_id_prefix_len], call_idx },
        );
        errdefer self.allocator.free(id_copy);

        self.tool_call_count += 1;
        try self.out_calls.append(self.allocator, .{
            .id = id_copy,
            .name = name_copy,
            .arguments = args_str,
        });
    }

    fn flushActivePhase(self: *InklingStreamParser) !void {
        switch (self.phase) {
            .thinking => try self.thinking_buf.flushInto(&self.out_reasoning),
            .content, .plain => {
                if (!self.content_buf.hit_stop) {
                    try self.content_buf.flushInto(&self.out_content);
                }
            },
            .tool_json => try self.flushToolJson(),
            .start, .after_model_header => {},
        }
    }

    pub fn pushTokenBorrowed(self: *InklingStreamParser, tok: u32) !tool_parser.StreamDeltaView {
        self.clearBorrowedOutputs();
        if (self.isStopped()) return .{ .stopped = true };

        self.tokens_processed += 1;
        const allow_eos_stop = !self.ignore_eos and (self.tokens_processed > self.min_tokens);

        if (self.ctrl.end_sampling) |id| if (tok == id) {
            try self.flushActivePhase();
            if (allow_eos_stop) {
                self.stopped = true;
            } else {
                self.phase = .start;
            }
            return self.currentView();
        };
        if (self.ctrl.end_message) |id| if (tok == id) {
            try self.flushActivePhase();
            if (self.stop_on_end_message and allow_eos_stop) {
                self.stopped_on_end_msg = true;
                self.stopped = true;
            } else {
                self.phase = .start;
            }
            return self.currentView();
        };
        if (self.ctrl.msg_model) |id| if (tok == id) {
            try self.flushActivePhase();
            self.phase = .after_model_header;
            return self.currentView();
        };
        if (self.ctrl.content_thinking) |id| if (tok == id) {
            try self.flushActivePhase();
            self.phase = .thinking;
            return self.currentView();
        };
        if (self.ctrl.content_text) |id| if (tok == id) {
            try self.flushActivePhase();
            self.phase = .content;
            return self.currentView();
        };
        if (self.ctrl.content_tool_json) |id| if (tok == id) {
            try self.flushActivePhase();
            self.tool_json_buf.clearRetainingCapacity();
            self.phase = .tool_json;
            return self.currentView();
        };

        if (self.tokenizer.isSpecialId(tok)) return self.currentView();
        if (self.phase == .after_model_header) return self.currentView();
        if (self.phase == .start) self.phase = .plain;

        const piece = self.tokenizer.decodeTokenSlice(tok, true) catch return self.currentView();
        if (piece.len == 0) return self.currentView();

        switch (self.phase) {
            .thinking => {
                self.reasoning_tokens += 1;
                _ = try self.thinking_buf.pushInto(piece, &self.out_reasoning);
            },
            .content, .plain => {
                const cont = try self.content_buf.pushInto(piece, &self.out_content);
                if (!cont) self.stopped = true;
            },
            .tool_json => {
                try self.tool_json_buf.appendSlice(self.allocator, piece);
            },
            .start, .after_model_header => {},
        }
        return self.currentView();
    }

    pub fn finishBorrowed(self: *InklingStreamParser) !tool_parser.StreamDeltaView {
        self.clearBorrowedOutputs();
        try self.flushActivePhase();
        return self.currentView();
    }

    fn currentView(self: *const InklingStreamParser) tool_parser.StreamDeltaView {
        return .{
            .content = self.out_content.items,
            .reasoning_content = self.out_reasoning.items,
            .tool_calls = self.out_calls.items,
            .stopped = self.isStopped(),
        };
    }
};

// ============================================================================
// Inkling-2-Mini Refract Serving Engine & Continuous Batching
// ============================================================================

pub const Inkling2ServeConfig = struct {
    max_context_tokens: usize = DEFAULT_INKLING2_MAX_CONTEXT,
    /// Optional explicit GPU memory budget for prefix-cache checkpoints (`null` auto-sizes
    /// from remaining unified memory headroom via `device.computePrefixCacheBudgetBytes`).
    max_prefix_cache_gpu_bytes: ?u64 = null,
    draft_mode: DraftMode = .auto,
    quant_mode: DenseQuantMode = .hint8_pc,
    load_vision: bool = true,
    load_dspark: bool = true,
    load_dflash2: bool = true,
    dflash2_dir: ?[]const u8 = null,
    default_reasoning_effort: ?[]const u8 = "low",
    verify_checksum: bool = false,
    /// Eagerly prefaults all active mmap'd weight pages into unified memory, pre-builds active
    /// drafter quantized weight caches, and warms Metal 4 GPU page tables/pipelines during startup.
    eager_preload: bool = true,
    async_warmup: bool = true,
};

pub const Inkling2RunExtras = struct {
    image_embeds: ?[]const f32 = null,
    image_hash: u64 = 0,
    strict_determinism: bool = false,
};

pub const CachedInklingImage = struct {
    embeds: []f32,
    vis_tokens: usize,
    image_hash: u64,
};

pub const EncodedInklingImages = struct {
    embeds: ?[]f32 = null,
    counts: []usize = &.{},
    image_hash: u64 = 0,

    pub fn deinit(self: *EncodedInklingImages, allocator: std.mem.Allocator) void {
        if (self.embeds) |e| if (e.len > 0) allocator.free(e);
        if (self.counts.len > 0) allocator.free(self.counts);
        self.* = .{};
    }
};

fn computeDefaultPrefixCacheBudget(device: *const Device, weights_gpu_bytes: u64, explicit_bytes: ?u64) u64 {
    return device.computePrefixCacheBudgetBytes(weights_gpu_bytes, DEFAULT_PREFIX_CACHE_MAX_CAP_BYTES, explicit_bytes);
}

fn stableImageKeyHash(key: vision_cache_mod.VisionCacheKey) u64 {
    const h = key.hash0 ^ std.math.rotl(u64, key.hash1, 17) ^ key.size;
    return if (h == 0) 1 else h;
}

fn buildGenerateOptions(
    req: Q38pRunRequest,
    extras: Inkling2RunExtras,
    default_draft_mode: DraftMode,
) inkling2.GenerateOptions {
    return .{
        .max_new_tokens = req.max_new_tokens,
        .sampling = req.sampling,
        .draft_mode = if (extras.strict_determinism) .none else default_draft_mode,
        .stop_tokens = req.stop_token_ids,
        .ignore_eos = req.ignore_eos,
        .min_tokens = req.min_tokens,
        .use_prefix_cache = true,
        .image_hash = extras.image_hash,
    };
}

/// Handover state emitted when a single-stream Inkling-2 request yields mid-decode so it
/// seamlessly continues in `Inkling2ContinuousBatch` alongside newly arrived concurrent peers.
pub const Inkling2BatchHandoverState = struct {
    slot_id: BatchSlotId,
    req: Q38pRunRequest,
    extras: Inkling2RunExtras,
    cached_tokens: usize,
    emitted: usize,
    owns_slot: bool = true,
    pending_first_token: ?u32 = null,

    pub fn deinit(self: *Inkling2BatchHandoverState, engine: *Inkling2ServeEngine) void {
        if (self.owns_slot) {
            engine.session.releaseBatchSlot(self.slot_id);
            self.owns_slot = false;
        }
    }
};

pub const Inkling2RunOrHandover = union(enum) {
    completed: Q38pRunOutcome,
    handed_over: Inkling2BatchHandoverState,
};

pub const Inkling2ServeEngine = struct {
    allocator: std.mem.Allocator,
    device: *Device,
    config: Inkling2ServeConfig,
    max_prefix_cache_gpu_bytes: u64,

    kernels: inkling2.Inkling2KernelLib,
    weights: inkling2.Inkling2MetalWeights,
    session: inkling2.Inkling2Session,

    // Guards concurrent Vision Encoder calls from HTTP handler threads.
    vision_encode_mutex: Io.Mutex = .init,

    // Background Metal 4 residency warmup (off Request-1 TTFT critical path).
    warmup_thread: ?std.Thread = null,
    warmup_stop: std.atomic.Value(bool) = .init(false),
    warmup_done: std.atomic.Value(bool) = .init(true),

    // Live serving telemetry
    prefix_hits: u64 = 0,
    prefix_misses: u64 = 0,
    cached_prompt_tokens: u64 = 0,
    total_requests: u64 = 0,
    spec_proposed: u64 = 0,
    spec_accepted: u64 = 0,
    total_tokens_emitted: u64 = 0,

    pub fn create(
        allocator: std.mem.Allocator,
        device: *Device,
        dir: Io.Dir,
        io: Io,
        model_path: []const u8,
        cfg: Inkling2ServeConfig,
    ) !*Inkling2ServeEngine {
        if (std.mem.endsWith(u8, model_path, ".rfrt")) {
            return createFromRfrt(allocator, device, dir, io, model_path, cfg);
        }
        return createFromDir(allocator, device, dir, io, model_path, cfg);
    }

    pub fn createFromRfrt(
        allocator: std.mem.Allocator,
        device: *Device,
        dir: Io.Dir,
        io: Io,
        rfrt_path: []const u8,
        cfg: Inkling2ServeConfig,
    ) !*Inkling2ServeEngine {
        return createInternal(allocator, device, dir, io, rfrt_path, true, cfg);
    }

    pub fn createFromDir(
        allocator: std.mem.Allocator,
        device: *Device,
        dir: Io.Dir,
        io: Io,
        model_dir: []const u8,
        cfg: Inkling2ServeConfig,
    ) !*Inkling2ServeEngine {
        return createInternal(allocator, device, dir, io, model_dir, false, cfg);
    }

    fn createInternal(
        allocator: std.mem.Allocator,
        device: *Device,
        dir: Io.Dir,
        io: Io,
        model_path: []const u8,
        is_rfrt: bool,
        cfg: Inkling2ServeConfig,
    ) !*Inkling2ServeEngine {
        const self = try allocator.create(Inkling2ServeEngine);
        errdefer allocator.destroy(self);

        var kernels = try inkling2.Inkling2KernelLib.init(device);
        errdefer kernels.deinit();

        const load_opts = inkling2.LoadOptions{
            .load_vision = cfg.load_vision,
            .load_dspark = cfg.load_dspark and (cfg.draft_mode == .dspark or cfg.draft_mode == .auto),
            .quant_mode = cfg.quant_mode,
            .hint8_kernels = if (kernels.hint8) |*h8| h8 else null,
            .load_dflash2 = cfg.load_dflash2 and (cfg.draft_mode == .dflash2 or cfg.draft_mode == .auto),
            .drafter_dir = cfg.dflash2_dir,
            .verify_checksum = cfg.verify_checksum,
        };

        var weights = if (is_rfrt)
            try inkling2.loadFromRfrt(allocator, device, dir, io, model_path, load_opts)
        else
            try inkling2.loadFromDir(allocator, device, dir, io, model_path, load_opts);
        errdefer weights.deinit();

        const budget = computeDefaultPrefixCacheBudget(
            device,
            weights.totalGpuBytes(),
            cfg.max_prefix_cache_gpu_bytes,
        );

        self.* = .{
            .allocator = allocator,
            .device = device,
            .config = cfg,
            .max_prefix_cache_gpu_bytes = budget,
            .kernels = kernels,
            .weights = weights,
            .session = undefined,
        };

        self.session = try inkling2.Inkling2Session.init(
            allocator,
            device,
            &self.kernels,
            &self.weights,
            cfg.max_context_tokens,
        );
        errdefer self.session.deinit();

        self.session.setPrefixCacheBudgetBytes(budget);

        if (cfg.eager_preload) {
            self.weights.prefaultWeights(null);
            try self.session.warmupGpuState(cfg.draft_mode);
        } else if (cfg.async_warmup) {
            self.warmup_done.store(false, .release);
            self.warmup_stop.store(false, .release);
            self.warmup_thread = std.Thread.spawn(.{}, warmupWorker, .{self}) catch null;
            if (self.warmup_thread == null) {
                warmupWorker(self);
            }
        }

        return self;
    }

    fn warmupWorker(self: *Inkling2ServeEngine) void {
        defer self.warmup_done.store(true, .release);
        if (self.warmup_stop.load(.acquire)) return;
        self.weights.prefaultWeights(&self.warmup_stop);
        if (self.warmup_stop.load(.acquire)) return;
        self.session.warmupGpuState(self.config.draft_mode) catch {};
    }

    pub fn ensureWarmupReady(self: *Inkling2ServeEngine) void {
        if (!self.warmup_done.load(.acquire) or self.warmup_thread != null) {
            if (self.warmup_thread) |t| {
                t.join();
                self.warmup_thread = null;
            }
        }
    }

    pub fn destroy(self: *Inkling2ServeEngine) void {
        self.warmup_stop.store(true, .release);
        if (self.warmup_thread) |t| {
            t.join();
            self.warmup_thread = null;
        }
        self.session.deinit();
        self.weights.deinit();
        self.kernels.deinit();
        self.allocator.destroy(self);
    }

    pub fn modelConfig(self: *const Inkling2ServeEngine) *const inkling2.Inkling2Config {
        return &self.weights.config;
    }

    pub fn hasVision(self: *const Inkling2ServeEngine) bool {
        return self.weights.vision != null;
    }

    pub fn hasDSpark(self: *const Inkling2ServeEngine) bool {
        return self.weights.dspark != null;
    }

    pub fn hasDFlash2(self: *const Inkling2ServeEngine) bool {
        return self.weights.dflash2 != null;
    }

    pub fn supportsContinuousBatching(_: *const Inkling2ServeEngine) bool {
        return true;
    }

    pub fn maxContextTokens(self: *const Inkling2ServeEngine) usize {
        return self.config.max_context_tokens;
    }

    pub fn quantName(self: *const Inkling2ServeEngine) []const u8 {
        if (self.weights.hint8) |*h8| return h8.mode.name();
        return "bf16";
    }

    pub fn kvQuantName(_: *const Inkling2ServeEngine) []const u8 {
        return "bf16";
    }

    pub fn weightsGpuBytes(self: *const Inkling2ServeEngine) u64 {
        return self.weights.totalGpuBytes();
    }

    pub fn prefixCacheGpuBytes(self: *const Inkling2ServeEngine) u64 {
        return self.session.prefixCacheGpuBytes();
    }

    pub fn prefixCacheBudgetBytes(self: *const Inkling2ServeEngine) u64 {
        return self.max_prefix_cache_gpu_bytes;
    }

    pub fn statsSnapshot(self: *const Inkling2ServeEngine) Q38pStatsSnapshot {
        const entries = self.session.prefixCacheEntries();
        return .{
            .has_cached_prefix = entries > 0,
            .cached_prefix_tokens = 0,
            .cached_prefix_slots = entries,
            .prefix_reuse_hits = self.prefix_hits,
            .prefix_reuse_misses = self.prefix_misses,
            .total_cached_prompt_tokens = self.cached_prompt_tokens,
            .total_spec_proposed = self.spec_proposed,
            .total_spec_accepted = self.spec_accepted,
            .total_tokens_emitted = self.total_tokens_emitted,
            .guest_requests_served = 0,
        };
    }

    /// Encodes a single image URI (`data:` base64, `file://`, or absolute local path) through
    /// Inkling-2's Metal 4 ViT with `VisionEmbedCache` LRU caching so multi-turn multimodal chats
    /// skip base64 decode, Apple ImageIO decode, resize, and ViT inference on cache hits.
    pub fn encodeImageUriCached(
        self: *Inkling2ServeEngine,
        io: Io,
        out_alloc: std.mem.Allocator,
        vision_cache: ?*vision_cache_mod.VisionEmbedCache,
        uri: []const u8,
    ) !CachedInklingImage {
        if (self.weights.vision == null) return error.VisionNotLoaded;

        const trimmed = std.mem.trim(u8, uri, " \t\r\n");
        const is_data_uri = trimmed.len >= 5 and std.ascii.startsWithIgnoreCase(trimmed, "data:");
        const local_path: ?[]const u8 = if (is_data_uri)
            null
        else if (std.mem.startsWith(u8, trimmed, "file://"))
            trimmed["file://".len..]
        else if (trimmed.len > 0 and trimmed[0] == '/')
            trimmed
        else
            return error.UnsupportedImageUri;

        const key: vision_cache_mod.VisionCacheKey = if (is_data_uri)
            vision_cache_mod.VisionCacheKey.fromDataUri(trimmed)
        else blk: {
            const st = try Io.Dir.cwd().statFile(io, local_path.?, .{});
            break :blk vision_cache_mod.VisionCacheKey.fromFileMeta(local_path.?, st.size, st.mtime.nanoseconds);
        };
        const stable_hash = stableImageKeyHash(key);

        if (vision_cache) |vc| {
            if (try vc.lookup(io, out_alloc, key)) |hit| {
                return .{
                    .embeds = hit.embeddings,
                    .vis_tokens = hit.num_tokens,
                    .image_hash = stable_hash,
                };
            }
        }

        const raw_bytes = if (is_data_uri)
            try template.decodeBase64DataUri(self.allocator, trimmed)
        else
            try Io.Dir.cwd().readFileAlloc(io, local_path.?, self.allocator, .limited(MAX_IMAGE_RAW_BYTES));
        defer self.allocator.free(raw_bytes);

        self.vision_encode_mutex.lockUncancelable(io);
        const enc = blk: {
            defer self.vision_encode_mutex.unlock(io);
            break :blk try self.session.encodeImageBytes(self.allocator, raw_bytes);
        };
        defer self.allocator.free(enc.embeds);

        if (vision_cache) |vc| {
            vc.insert(
                io,
                key,
                enc.embeds,
                enc.vis_tokens,
                self.weights.config.hidden_size,
                1,
                0,
                0,
            ) catch {};
        }

        return .{
            .embeds = try out_alloc.dupe(f32, enc.embeds),
            .vis_tokens = enc.vis_tokens,
            .image_hash = stable_hash,
        };
    }

    /// Encodes 0..N multimodal image URIs, returning concatenated embeddings, per-image visual token
    /// counts (for `inkling2.chat_format.encodeWithImageExpansion`), and a combined non-zero hash.
    pub fn encodeRequestImages(
        self: *Inkling2ServeEngine,
        io: Io,
        out_alloc: std.mem.Allocator,
        vision_cache: ?*vision_cache_mod.VisionEmbedCache,
        image_uris: []const []const u8,
    ) !EncodedInklingImages {
        if (image_uris.len == 0) return .{};
        if (self.weights.vision == null) return error.VisionNotLoaded;

        const counts = try out_alloc.alloc(usize, image_uris.len);
        errdefer out_alloc.free(counts);

        var hasher = std.hash.Wyhash.init(0x243f6a8885a308d3);

        if (image_uris.len == 1) {
            const encoded = try self.encodeImageUriCached(io, out_alloc, vision_cache, image_uris[0]);
            counts[0] = encoded.vis_tokens;
            hasher.update(std.mem.asBytes(&encoded.image_hash));
            var h = hasher.final();
            if (h == 0) h = 1;
            return .{
                .embeds = encoded.embeds,
                .counts = counts,
                .image_hash = h,
            };
        }

        var all_embeds: std.ArrayList(f32) = .empty;
        errdefer all_embeds.deinit(out_alloc);
        for (image_uris, 0..) |uri, i| {
            const encoded = try self.encodeImageUriCached(io, self.allocator, vision_cache, uri);
            defer self.allocator.free(encoded.embeds);
            try all_embeds.appendSlice(out_alloc, encoded.embeds);
            counts[i] = encoded.vis_tokens;
            hasher.update(std.mem.asBytes(&encoded.image_hash));
        }
        var combined = hasher.final();
        if (combined == 0) combined = 1;
        return .{
            .embeds = try all_embeds.toOwnedSlice(out_alloc),
            .counts = counts,
            .image_hash = combined,
        };
    }

    fn recordPrefixStats(self: *Inkling2ServeEngine, cached_tokens: usize) void {
        if (cached_tokens > 0) {
            self.prefix_hits += 1;
            self.cached_prompt_tokens += cached_tokens;
        } else {
            self.prefix_misses += 1;
        }
    }

    fn isStopToken(self: *const Inkling2ServeEngine, req: Q38pRunRequest, tok: u32, emitted_before: usize) bool {
        if (emitted_before < req.min_tokens) return false;
        if (!req.ignore_eos) {
            if (self.weights.config.isStopToken(tok)) return true;
            if (req.eos_token_id) |eos| if (tok == eos) return true;
        }
        for (req.stop_token_ids) |st| {
            if (tok == st) return true;
        }
        return false;
    }

    /// Constrained JSON / JSON Schema (`req.mask != null`) or `logprobs` path using full-logits
    /// `session.prefill` + `session.forwardChunk` + `session.logitsSlice(0)`.
    fn runRequestConstrainedOrLogprobs(
        self: *Inkling2ServeEngine,
        req: Q38pRunRequest,
        extras: Inkling2RunExtras,
    ) !Q38pRunOutcome {
        try self.session.prefill(req.prompt, extras.image_embeds, false);
        self.recordPrefixStats(0);

        if (req.max_new_tokens == 0) {
            self.total_requests += 1;
            return .{ .stop_reason = .max_tokens, .cached_prompt_tokens = 0, .tokens_emitted = 0 };
        }

        var sampler = try generation.Sampler.init(req.sampling);
        var penalties = generation.TokenPenaltyState{};
        defer penalties.deinit(self.allocator);
        if (req.sampling.hasPenalties()) {
            try penalties.recordPromptTokens(self.allocator, req.prompt);
        }

        var emitted: usize = 0;
        var cur_pos: usize = req.prompt.len;
        while (emitted < req.max_new_tokens) {
            if (req.cancel_requested.load(.acquire) or req.server_stopping.load(.acquire)) {
                self.total_requests += 1;
                return .{ .stop_reason = .cancelled, .cached_prompt_tokens = 0, .tokens_emitted = emitted };
            }
            if (req.test_tick_delay_ms > 0) {
                if (req.io) |io| io.sleep(.fromMilliseconds(@intCast(req.test_tick_delay_ms)), .awake) catch {};
            }

            const logits = try self.session.logitsSliceMut(0);
            inkling2.session.suppressForbiddenLogitsRow(logits);
            const proc_opt: ?generation.LogitProcessor = if (req.mask) |m| m.logitProcessor() else null;
            const tok = try sampler.sampleFull(self.allocator, logits, &penalties, proc_opt);
            const lp: ?generation.TokenLogprob = if (req.return_logprobs)
                try generation.computeTokenLogprobs(logits, tok, req.top_logprobs)
            else
                null;

            if (self.isStopToken(req, tok, emitted)) {
                self.total_requests += 1;
                return .{ .stop_reason = .eos, .cached_prompt_tokens = 0, .tokens_emitted = emitted };
            }

            try req.emitter.push(tok, lp);
            emitted += 1;
            self.total_tokens_emitted += 1;

            if (req.sampling.hasPenalties()) {
                try penalties.recordGeneratedToken(self.allocator, tok);
            }
            if (req.mask) |m| m.advanceToken(tok);

            if (emitted >= req.max_new_tokens or cur_pos + 1 >= self.config.max_context_tokens) {
                self.total_requests += 1;
                return .{ .stop_reason = .max_tokens, .cached_prompt_tokens = 0, .tokens_emitted = emitted };
            }

            const single = [1]u32{tok};
            try self.session.forwardChunk(&single, null, 1, false, false);
            cur_pos += 1;
        }

        self.total_requests += 1;
        return .{ .stop_reason = .max_tokens, .cached_prompt_tokens = 0, .tokens_emitted = emitted };
    }

    pub fn runRequest(
        self: *Inkling2ServeEngine,
        req: Q38pRunRequest,
        extras: Inkling2RunExtras,
    ) !Q38pRunOutcome {
        const res = try self.runRequestWithPeerWatch(req, extras, null);
        return switch (res) {
            .completed => |outcome| outcome,
            .handed_over => unreachable,
        };
    }

    /// Runs a single-stream Inkling-2 request with full hybrid KV+ShortConv prefix caching and
    /// Suffix -> DFlash2 / DSpark speculative decoding. When `peer_inbox_len` becomes non-zero
    /// mid-decode, yields `.handed_over` with the active slot still live so `Inkling2ContinuousBatch`
    /// can co-schedule arriving peers immediately with zero lost KV or tokens!
    pub fn runRequestWithPeerWatch(
        self: *Inkling2ServeEngine,
        req: Q38pRunRequest,
        extras: Inkling2RunExtras,
        peer_inbox_len: ?*const std.atomic.Value(usize),
    ) !Inkling2RunOrHandover {
        self.ensureWarmupReady();
        if (req.prompt.len == 0) return error.EmptyPrompt;
        const vocab_size = self.weights.config.vocab_size;
        for (req.prompt) |tok| {
            if (tok >= vocab_size) return error.InvalidTokenId;
        }
        if (req.prompt.len > self.config.max_context_tokens) return error.ContextLengthExceeded;

        if (req.mask != null or req.return_logprobs) {
            return .{ .completed = try self.runRequestConstrainedOrLogprobs(req, extras) };
        }

        const has_images = extras.image_embeds != null and extras.image_embeds.?.len > 0;
        const slot_id = self.session.acquireBatchSlotForPrompt(req.prompt, has_images, extras.image_hash) orelse return error.InvalidConfig;
        var release_slot = true;
        defer if (release_slot) self.session.releaseBatchSlot(slot_id);

        const opts = buildGenerateOptions(req, extras, self.config.draft_mode);
        const pr = try self.session.prefillSlot(slot_id, req.prompt, extras.image_embeds, opts);
        self.recordPrefixStats(pr.cached_prompt_tokens);

        if (req.cancel_requested.load(.acquire) or req.server_stopping.load(.acquire)) {
            self.total_requests += 1;
            return .{ .completed = .{
                .stop_reason = .cancelled,
                .cached_prompt_tokens = pr.cached_prompt_tokens,
                .tokens_emitted = 0,
            } };
        }
        if (req.max_new_tokens == 0) {
            self.total_requests += 1;
            return .{ .completed = .{
                .stop_reason = .max_tokens,
                .cached_prompt_tokens = pr.cached_prompt_tokens,
                .tokens_emitted = 0,
            } };
        }
        if (pr.finished_eos) {
            self.total_requests += 1;
            return .{ .completed = .{
                .stop_reason = .eos,
                .cached_prompt_tokens = pr.cached_prompt_tokens,
                .tokens_emitted = 0,
            } };
        }

        // If a concurrent peer arrived during our prefill, hand over BEFORE pushing `first_token`
        // so both streams release token 0 together and enter batched decode with zero prefill stall.
        if (peer_inbox_len) |inbox_atomic| {
            if (inbox_atomic.load(.acquire) > 0 and req.max_new_tokens > 1 and req.prompt.len + 1 < self.config.max_context_tokens) {
                release_slot = false;
                return .{ .handed_over = .{
                    .slot_id = slot_id,
                    .req = req,
                    .extras = extras,
                    .cached_tokens = pr.cached_prompt_tokens,
                    .emitted = 0,
                    .owns_slot = true,
                    .pending_first_token = pr.first_token,
                } };
            }
        }

        try req.emitter.push(pr.first_token, null);
        var emitted: usize = 1;
        self.total_tokens_emitted += 1;

        if (emitted >= req.max_new_tokens or req.prompt.len + emitted >= self.config.max_context_tokens) {
            self.total_requests += 1;
            return .{ .completed = .{
                .stop_reason = .max_tokens,
                .cached_prompt_tokens = pr.cached_prompt_tokens,
                .tokens_emitted = emitted,
            } };
        }

        while (emitted < req.max_new_tokens) {
            if (req.cancel_requested.load(.acquire) or req.server_stopping.load(.acquire)) {
                self.total_requests += 1;
                return .{ .completed = .{
                    .stop_reason = .cancelled,
                    .cached_prompt_tokens = pr.cached_prompt_tokens,
                    .tokens_emitted = emitted,
                } };
            }
            if (peer_inbox_len) |inbox_atomic| {
                if (inbox_atomic.load(.acquire) > 0) {
                    release_slot = false;
                    return .{ .handed_over = .{
                        .slot_id = slot_id,
                        .req = req,
                        .extras = extras,
                        .cached_tokens = pr.cached_prompt_tokens,
                        .emitted = emitted,
                        .owns_slot = true,
                    } };
                }
            }
            if (req.test_tick_delay_ms > 0) {
                if (req.io) |io| io.sleep(.fromMilliseconds(@intCast(req.test_tick_delay_ms)), .awake) catch {};
            }

            const step = try self.session.stepSlotSpeculative(slot_id);
            if (step.spec_proposed > 0) {
                self.spec_proposed += step.spec_proposed;
                self.spec_accepted += step.spec_accepted;
            }
            const rem = req.max_new_tokens -| emitted;
            const take = @min(step.count, rem);
            if (take > 0) {
                try req.emitter.pushBatch(step.tokens[0..take], null);
                emitted += take;
                self.total_tokens_emitted += take;
            }
            if (step.finished_eos) {
                self.total_requests += 1;
                return .{ .completed = .{
                    .stop_reason = .eos,
                    .cached_prompt_tokens = pr.cached_prompt_tokens,
                    .tokens_emitted = emitted,
                } };
            }
            if (step.finished_length or emitted >= req.max_new_tokens) {
                self.total_requests += 1;
                return .{ .completed = .{
                    .stop_reason = .max_tokens,
                    .cached_prompt_tokens = pr.cached_prompt_tokens,
                    .tokens_emitted = emitted,
                } };
            }
        }

        self.total_requests += 1;
        return .{ .completed = .{
            .stop_reason = .max_tokens,
            .cached_prompt_tokens = pr.cached_prompt_tokens,
            .tokens_emitted = emitted,
        } };
    }
};

/// Continuous batched decode coordinator for `Inkling2ServeEngine` (`B = 1..MAX_BATCH_SLOTS`):
/// - Reuses `Inkling2Session`'s hybrid KV+ShortConv prefix cache on slot 0 and lazy batch slot pool on slots 1..7.
/// - Holds visible `first_token` during burst admission so concurrent peers enter decode together from token 1.
/// - Runs full `stepSlotSpeculative` (Suffix + DFlash2 + DSpark) when `B == 1`, Wave 7 batched speculative
///   decode (`B = 2..4`), and reusable-CB batched decode (`B = 5..8`) via `session.stepBatch`.
pub const Inkling2ContinuousBatch = struct {
    const Slot = struct {
        in_use: bool = false,
        slot_id: BatchSlotId = 0,
        user_ctx: ?*anyopaque = null,
        req: Q38pRunRequest = undefined,
        extras: Inkling2RunExtras = .{},
        cached_tokens: usize = 0,
        emitted: usize = 0,
        pending_first_token: ?u32 = null,
    };

    engine: *Inkling2ServeEngine,
    slots: [MAX_BATCH_SLOTS]Slot = @splat(.{}),
    active_count: usize = 0,

    pub fn init(engine: *Inkling2ServeEngine) Inkling2ContinuousBatch {
        return .{ .engine = engine };
    }

    pub fn deinit(self: *Inkling2ContinuousBatch) void {
        for (0..MAX_BATCH_SLOTS) |i| {
            if (self.slots[i].in_use) {
                self.releaseIndex(i);
            }
        }
    }

    pub fn hasFreeSlot(self: *const Inkling2ContinuousBatch) bool {
        return self.active_count < MAX_BATCH_SLOTS;
    }

    pub fn canAdmit(req: Q38pRunRequest) bool {
        return req.mask == null and !req.return_logprobs;
    }

    fn releaseIndex(self: *Inkling2ContinuousBatch, idx: usize) void {
        if (!self.slots[idx].in_use) return;
        self.engine.session.releaseBatchSlot(self.slots[idx].slot_id);
        self.slots[idx] = .{};
        self.active_count -= 1;
    }

    fn finishIndex(
        self: *Inkling2ContinuousBatch,
        idx: usize,
        stop_reason: generation.StopReason,
    ) BatchStepFinished {
        const sl = self.slots[idx];
        const ctx = sl.user_ctx.?;
        const out = Q38pRunOutcome{
            .stop_reason = stop_reason,
            .cached_prompt_tokens = sl.cached_tokens,
            .tokens_emitted = sl.emitted,
        };
        self.engine.total_requests += 1;
        self.releaseIndex(idx);
        return .{
            .slot_idx = @intCast(sl.slot_id),
            .user_ctx = ctx,
            .outcome = out,
        };
    }

    pub fn failAllActive(self: *Inkling2ContinuousBatch, out_ctxs: *[MAX_BATCH_SLOTS]*anyopaque) usize {
        var n: usize = 0;
        for (0..MAX_BATCH_SLOTS) |i| {
            if (self.slots[i].in_use) {
                out_ctxs[n] = self.slots[i].user_ctx.?;
                n += 1;
                self.releaseIndex(i);
            }
        }
        return n;
    }

    /// Adopts an in-flight single-stream request handed over from `runRequestWithPeerWatch`.
    pub fn adoptHandover(
        self: *Inkling2ContinuousBatch,
        handover: *Inkling2BatchHandoverState,
        user_ctx: *anyopaque,
    ) !usize {
        if (!handover.owns_slot) return error.InvalidConfig;
        var free_idx: ?usize = null;
        for (self.slots, 0..) |sl, i| {
            if (!sl.in_use) {
                free_idx = i;
                break;
            }
        }
        const idx = free_idx orelse return error.InvalidConfig;
        self.slots[idx] = .{
            .in_use = true,
            .slot_id = handover.slot_id,
            .user_ctx = user_ctx,
            .req = handover.req,
            .extras = handover.extras,
            .cached_tokens = handover.cached_tokens,
            .emitted = handover.emitted,
            .pending_first_token = handover.pending_first_token,
        };
        handover.owns_slot = false;
        self.active_count += 1;
        return idx;
    }

    /// Prefills a new request into a free `Inkling2Session` batch slot. Returns non-null
    /// immediately if the request completes during prefill (EOS, `max_new_tokens <= 1`, or cancelled).
    pub fn admitRequest(
        self: *Inkling2ContinuousBatch,
        req: Q38pRunRequest,
        extras: Inkling2RunExtras,
        user_ctx: *anyopaque,
        hold_first_token_for_burst: bool,
    ) !?BatchStepFinished {
        self.engine.ensureWarmupReady();
        if (req.prompt.len == 0) return error.EmptyPrompt;
        const vocab_size = self.engine.weights.config.vocab_size;
        for (req.prompt) |tok| {
            if (tok >= vocab_size) return error.InvalidTokenId;
        }
        if (req.prompt.len > self.engine.config.max_context_tokens) return error.ContextLengthExceeded;

        var free_idx: ?usize = null;
        for (self.slots, 0..) |sl, i| {
            if (!sl.in_use) {
                free_idx = i;
                break;
            }
        }
        const idx = free_idx orelse return error.InvalidConfig;
        const has_images = extras.image_embeds != null and extras.image_embeds.?.len > 0;
        const slot_id = self.engine.session.acquireBatchSlotForPrompt(req.prompt, has_images, extras.image_hash) orelse return error.InvalidConfig;
        errdefer self.engine.session.releaseBatchSlot(slot_id);

        const opts = buildGenerateOptions(req, extras, self.engine.config.draft_mode);
        const pr = try self.engine.session.prefillSlot(slot_id, req.prompt, extras.image_embeds, opts);
        self.engine.recordPrefixStats(pr.cached_prompt_tokens);

        if (req.cancel_requested.load(.acquire) or req.server_stopping.load(.acquire)) {
            self.engine.session.releaseBatchSlot(slot_id);
            self.engine.total_requests += 1;
            return .{
                .slot_idx = @intCast(slot_id),
                .user_ctx = user_ctx,
                .outcome = .{
                    .stop_reason = .cancelled,
                    .cached_prompt_tokens = pr.cached_prompt_tokens,
                    .tokens_emitted = 0,
                },
            };
        }
        if (req.max_new_tokens == 0 or pr.finished_eos) {
            self.engine.session.releaseBatchSlot(slot_id);
            self.engine.total_requests += 1;
            return .{
                .slot_idx = @intCast(slot_id),
                .user_ctx = user_ctx,
                .outcome = .{
                    .stop_reason = if (pr.finished_eos) .eos else .max_tokens,
                    .cached_prompt_tokens = pr.cached_prompt_tokens,
                    .tokens_emitted = 0,
                },
            };
        }

        if (hold_first_token_for_burst and req.max_new_tokens > 1) {
            self.slots[idx] = .{
                .in_use = true,
                .slot_id = slot_id,
                .user_ctx = user_ctx,
                .req = req,
                .extras = extras,
                .cached_tokens = pr.cached_prompt_tokens,
                .emitted = 0,
                .pending_first_token = pr.first_token,
            };
            self.active_count += 1;
            return null;
        }

        try req.emitter.push(pr.first_token, null);
        self.engine.total_tokens_emitted += 1;
        if (req.max_new_tokens <= 1 or req.prompt.len + 1 >= self.engine.config.max_context_tokens) {
            self.engine.session.releaseBatchSlot(slot_id);
            self.engine.total_requests += 1;
            return .{
                .slot_idx = @intCast(slot_id),
                .user_ctx = user_ctx,
                .outcome = .{
                    .stop_reason = .max_tokens,
                    .cached_prompt_tokens = pr.cached_prompt_tokens,
                    .tokens_emitted = 1,
                },
            };
        }

        self.slots[idx] = .{
            .in_use = true,
            .slot_id = slot_id,
            .user_ctx = user_ctx,
            .req = req,
            .extras = extras,
            .cached_tokens = pr.cached_prompt_tokens,
            .emitted = 1,
            .pending_first_token = null,
        };
        self.active_count += 1;
        return null;
    }

    /// Flushes any burst-held first tokens together right before GPU decode starts.
    pub fn flushPendingFirstTokens(
        self: *Inkling2ContinuousBatch,
        finished_out: *[MAX_BATCH_SLOTS]BatchStepFinished,
    ) !usize {
        var fin_count: usize = 0;
        for (0..MAX_BATCH_SLOTS) |i| {
            if (!self.slots[i].in_use) continue;
            if (self.slots[i].req.cancel_requested.load(.acquire) or self.slots[i].req.server_stopping.load(.acquire)) {
                finished_out[fin_count] = self.finishIndex(i, .cancelled);
                fin_count += 1;
                continue;
            }
            if (self.slots[i].pending_first_token) |tok| {
                self.slots[i].pending_first_token = null;
                try self.slots[i].req.emitter.push(tok, null);
                self.slots[i].emitted += 1;
                self.engine.total_tokens_emitted += 1;
                if (self.slots[i].emitted >= self.slots[i].req.max_new_tokens or
                    self.slots[i].req.prompt.len + self.slots[i].emitted >= self.engine.config.max_context_tokens)
                {
                    finished_out[fin_count] = self.finishIndex(i, .max_tokens);
                    fin_count += 1;
                }
            }
        }
        return fin_count;
    }

    /// Advances all active slots by one GPU step (`stepSlotSpeculative` when `B == 1`,
    /// `stepBatch` when `B >= 2`).
    pub fn stepDecode(
        self: *Inkling2ContinuousBatch,
        finished_out: *[MAX_BATCH_SLOTS]BatchStepFinished,
    ) !usize {
        var fin_count = try self.flushPendingFirstTokens(finished_out);

        var active_indices: [MAX_BATCH_SLOTS]usize = undefined;
        var slot_ids: [MAX_BATCH_SLOTS]BatchSlotId = undefined;
        var n_act: usize = 0;
        for (0..MAX_BATCH_SLOTS) |i| {
            if (!self.slots[i].in_use) continue;
            if (self.slots[i].req.cancel_requested.load(.acquire) or self.slots[i].req.server_stopping.load(.acquire)) {
                finished_out[fin_count] = self.finishIndex(i, .cancelled);
                fin_count += 1;
                continue;
            }
            active_indices[n_act] = i;
            slot_ids[n_act] = self.slots[i].slot_id;
            n_act += 1;
        }
        if (n_act == 0) return fin_count;

        var results: [MAX_BATCH_SLOTS]BatchStepResult = undefined;
        if (n_act == 1) {
            results[0] = try self.engine.session.stepSlotSpeculative(slot_ids[0]);
        } else {
            try self.engine.session.stepBatch(slot_ids[0..n_act], results[0..n_act]);
        }

        for (0..n_act) |bi| {
            const idx = active_indices[bi];
            const sl = &self.slots[idx];
            const step = results[bi];

            if (step.spec_proposed > 0) {
                self.engine.spec_proposed += step.spec_proposed;
                self.engine.spec_accepted += step.spec_accepted;
            }

            const rem = sl.req.max_new_tokens -| sl.emitted;
            const take = @min(step.count, rem);
            if (take > 0) {
                try sl.req.emitter.pushBatch(step.tokens[0..take], null);
                sl.emitted += take;
                self.engine.total_tokens_emitted += take;
            }

            if (sl.req.cancel_requested.load(.acquire) or sl.req.server_stopping.load(.acquire)) {
                finished_out[fin_count] = self.finishIndex(idx, .cancelled);
                fin_count += 1;
            } else if (step.finished_eos) {
                finished_out[fin_count] = self.finishIndex(idx, .eos);
                fin_count += 1;
            } else if (step.finished_length or sl.emitted >= sl.req.max_new_tokens) {
                finished_out[fin_count] = self.finishIndex(idx, .max_tokens);
                fin_count += 1;
            }
        }

        return fin_count;
    }
};

// ============================================================================
// Unit Tests
// ============================================================================

test "InklingControlTokens, AssistantPrefillMode, and InklingStreamParser parse thinking, content, tool_calls, and stops" {
    const allocator = std.testing.allocator;

    const pieces = [_][]const u8{
        inkling2.chat_format.MSG_MODEL,
        inkling2.chat_format.CONTENT_THINKING,
        inkling2.chat_format.CONTENT_TEXT,
        inkling2.chat_format.CONTENT_TOOL_JSON,
        inkling2.chat_format.END_MESSAGE,
        inkling2.chat_format.END_SAMPLING,
        "Plan",
        " now",
        "Hello ",
        "STOP",
        " ignored",
        "{\"name\":\"get_weather\",\"args\":{\"city\":\"Paris\"}}",
    };
    var tok = try model.Tokenizer.tableTokenizer(allocator, &pieces, .{ .eos_id = 5 });
    defer tok.deinit();

    const ctrl = InklingControlTokens.detect(&tok);
    try std.testing.expectEqual(@as(?u32, 0), ctrl.msg_model);
    try std.testing.expectEqual(@as(?u32, 1), ctrl.content_thinking);
    try std.testing.expectEqual(@as(?u32, 2), ctrl.content_text);
    try std.testing.expectEqual(@as(?u32, 3), ctrl.content_tool_json);
    try std.testing.expectEqual(@as(?u32, 4), ctrl.end_message);
    try std.testing.expectEqual(@as(?u32, 5), ctrl.end_sampling);

    try std.testing.expectEqual(AssistantPrefillMode.thinking, resolveAssistantPrefillMode(ctrl, 0, "low", false));
    try std.testing.expectEqual(AssistantPrefillMode.text, resolveAssistantPrefillMode(ctrl, 0, "none", false));
    try std.testing.expectEqual(AssistantPrefillMode.model_header, resolveAssistantPrefillMode(ctrl, 1, "low", false));
    try std.testing.expectEqual(AssistantPrefillMode.text, resolveAssistantPrefillMode(ctrl, 1, "low", true));

    // Append assistant prefill tokens in-place
    const base = try allocator.dupe(u32, &.{ 6, 4 });
    const prefilled = try appendAssistantPrefillTokens(allocator, base, ctrl, .thinking);
    defer allocator.free(prefilled);
    try std.testing.expectEqualSlices(u32, &.{ 6, 4, 0, 1 }, prefilled);

    // Full streaming sequence: thinking -> content -> tool_call -> end_sampling
    {
        var parser = InklingStreamParser.init(allocator, &tok, ctrl, .{
            .prefill_mode = .thinking,
            .call_id_prefix = "call_7_",
        });
        defer parser.deinit();

        const d0 = try parser.pushTokenBorrowed(6); // "Plan"
        try std.testing.expectEqualStrings("Plan", d0.reasoning_content);
        try std.testing.expect(parser.isInThinkBlock());
        try std.testing.expect(!parser.isInContentPhase());
        const d1 = try parser.pushTokenBorrowed(7); // " now"
        try std.testing.expectEqualStrings(" now", d1.reasoning_content);
        _ = try parser.pushTokenBorrowed(4); // end_message
        try std.testing.expect(!parser.isInThinkBlock());
        try std.testing.expect(!parser.isInContentPhase());
        _ = try parser.pushTokenBorrowed(0); // msg_model
        try std.testing.expect(!parser.isInContentPhase());
        _ = try parser.pushTokenBorrowed(2); // content_text
        try std.testing.expect(parser.isInContentPhase());
        const d2 = try parser.pushTokenBorrowed(8); // "Hello "
        try std.testing.expectEqualStrings("Hello ", d2.content);
        _ = try parser.pushTokenBorrowed(4); // end_message
        _ = try parser.pushTokenBorrowed(0); // msg_model
        _ = try parser.pushTokenBorrowed(3); // content_tool_json
        try std.testing.expect(parser.isInToolCall());
        try std.testing.expect(!parser.isInContentPhase());
        _ = try parser.pushTokenBorrowed(11); // tool json
        const d3 = try parser.pushTokenBorrowed(4); // end_message -> emits tool call
        try std.testing.expectEqual(@as(usize, 1), d3.tool_calls.len);
        try std.testing.expectEqualStrings("call_7_0", d3.tool_calls[0].id);
        try std.testing.expectEqualStrings("get_weather", d3.tool_calls[0].name);
        try std.testing.expectEqualStrings("{\"city\":\"Paris\"}", d3.tool_calls[0].arguments);
        const d4 = try parser.pushTokenBorrowed(5); // end_sampling
        try std.testing.expect(d4.stopped);
        try std.testing.expectEqual(@as(usize, 2), parser.reasoningTokenCount());
    }

    // ignore_eos and min_tokens suppress premature end_sampling stop
    {
        var parser = InklingStreamParser.init(allocator, &tok, ctrl, .{
            .prefill_mode = .text,
            .ignore_eos = true,
        });
        defer parser.deinit();
        const d0 = try parser.pushTokenBorrowed(5); // end_sampling ignored
        try std.testing.expect(!d0.stopped);
        const d1 = try parser.pushTokenBorrowed(8); // "Hello "
        try std.testing.expectEqualStrings("Hello ", d1.content);
    }
    {
        var parser = InklingStreamParser.init(allocator, &tok, ctrl, .{
            .prefill_mode = .text,
            .min_tokens = 2,
        });
        defer parser.deinit();
        const d0 = try parser.pushTokenBorrowed(5); // token 1 <= min_tokens(2): suppressed
        try std.testing.expect(!d0.stopped);
        _ = try parser.pushTokenBorrowed(8); // token 2 <= min_tokens(2)
        const d2 = try parser.pushTokenBorrowed(5); // token 3 > min_tokens(2): stops
        try std.testing.expect(d2.stopped);
    }

    // Stop sequence inside content stops cleanly while ignoring matches inside thinking
    {
        const stops = [_][]const u8{"STOP"};
        var parser = InklingStreamParser.init(allocator, &tok, ctrl, .{
            .stop_sequences = &stops,
            .prefill_mode = .thinking,
        });
        defer parser.deinit();

        const dt = try parser.pushTokenBorrowed(9); // "STOP" inside thinking -> does NOT stop
        try std.testing.expect(!dt.stopped);
        try std.testing.expectEqualStrings("STOP", dt.reasoning_content);

        _ = try parser.pushTokenBorrowed(4);
        _ = try parser.pushTokenBorrowed(0);
        _ = try parser.pushTokenBorrowed(2);
        const dc1 = try parser.pushTokenBorrowed(8); // "Hello "
        try std.testing.expect(!dc1.stopped);
        const dc2 = try parser.pushTokenBorrowed(9); // "STOP" in content -> triggers stop!
        try std.testing.expect(dc2.stopped);
        try std.testing.expect(parser.hitStopSequence());
        try std.testing.expectEqualStrings("STOP", parser.matchedStopSequence().?);
    }
}

test "inkling2_backend: chat_format resolves tool_call_id and sorts tool JSON keys" {
    const allocator = std.testing.allocator;
    const tools = [_]template.ToolDefinition{.{
        .name = "bash",
        .description = "Run shell",
        .parameters_json = "{\"required\":[\"command\"],\"properties\":{\"i\":{\"type\":\"string\"},\"command\":{\"type\":\"string\"}},\"type\":\"object\"}",
    }};
    const tcs = [_]template.ToolCall{.{
        .id = "call_1_0",
        .name = "bash",
        .arguments = "{\"i\":\"List root\",\"command\":\"ls -la\"}",
    }};
    const msgs = [_]template.ChatMessage{
        .{ .role = .user, .content = "list files" },
        .{ .role = .assistant, .reasoning_content = "check", .tool_calls = &tcs },
        .{ .role = .tool, .tool_call_id = "call_1_0", .content = "README.md" },
    };

    const rendered = try inkling2.chat_format.formatMessages(allocator, &msgs, .{
        .reasoning_effort = "high",
        .tools = &tools,
    });
    defer allocator.free(rendered);

    // Tool declaration parameters must use sorted compact keys matching `tojson(sort_keys=true)`.
    try std.testing.expect(std.mem.indexOf(u8, rendered, "\"parameters\":{\"properties\":{\"command\":{\"type\":\"string\"},\"i\":{\"type\":\"string\"}},\"required\":[\"command\"],\"type\":\"object\"}") != null);
    // Assistant tool call args must sort top-level keys (`command` before `i`).
    try std.testing.expect(std.mem.indexOf(u8, rendered, "<|message_model|>bash<|content_invoke_tool_json|>{\"name\":\"bash\",\"args\":{\"command\":\"ls -la\",\"i\":\"List root\"}}<|end_message|>") != null);
    // Tool result without explicit `name` must resolve `tool_call_id` -> `bash`.
    try std.testing.expect(std.mem.indexOf(u8, rendered, "<|message_tool|>bash<|content_text|>README.md<|end_message|>") != null);
}

test "inkling2_backend: unfiltered top_p=1.0 top_k=null TopK+SumExp verification matches exact distribution" {
    const allocator = std.testing.allocator;
    const V: usize = 256;
    const TK: usize = 8;
    const K: usize = 3;
    const M: usize = K + 1;

    var logits: [M * V]f32 = undefined;
    var topk_ids: [M * TK]u32 = undefined;
    var topk_vals: [M * TK]f32 = undefined;
    var topk_flags: [M]u32 = @splat(0);
    var topk_sum_exp: [M]f32 = undefined;

    for (0..M) |r| {
        const row = logits[r * V .. (r + 1) * V];
        for (0..V) |v| {
            // Mix peaky top-8 tokens and non-trivial tail mass so both top-K and tail branches execute.
            row[v] = if (v < 4)
                4.0 - @as(f32, @floatFromInt(v)) * 0.4 + @as(f32, @floatFromInt(r)) * 0.1
            else if (v < 16)
                1.2 - @as(f32, @floatFromInt(v - 4)) * 0.1
            else
                -0.8 - @as(f32, @floatFromInt(v % 13)) * 0.15;
        }

        // Exact top-TK extraction + full-vocab sum_exp matching GPU kernel output.
        var order: [V]u32 = undefined;
        for (0..V) |v| order[v] = @intCast(v);
        const Ctx = struct {
            row: []const f32,
            fn gt(ctx: @This(), a: u32, b: u32) bool {
                if (ctx.row[a] != ctx.row[b]) return ctx.row[a] > ctx.row[b];
                return a < b;
            }
        };
        std.mem.sort(u32, &order, Ctx{ .row = row }, Ctx.gt);
        const max_v = row[order[0]];
        for (0..TK) |j| {
            topk_ids[r * TK + j] = order[j];
            topk_vals[r * TK + j] = row[order[j]];
        }
        var sum_e: f64 = 0.0;
        for (row) |val| sum_e += @exp(@as(f64, @floatCast(val - max_v)));
        topk_sum_exp[r] = @floatCast(sum_e);
    }

    const draft_ids_0 = [_]u32{ 0, 1, 2, 10 };
    const draft_probs_0 = [_]f64{ 0.55, 0.25, 0.15, 0.05 };
    const draft_ids_1 = [_]u32{ 1, 0, 3, 20 };
    const draft_probs_1 = [_]f64{ 0.50, 0.30, 0.15, 0.05 };
    const draft_ids_2 = [_]u32{ 0, 2, 5, 30 };
    const draft_probs_2 = [_]f64{ 0.60, 0.20, 0.15, 0.05 };
    const sampleDraft = struct {
        fn draw(ids: []const u32, probs: []const f64, u: f64) u32 {
            var cum: f64 = 0.0;
            for (ids, probs) |id, pr| {
                cum += pr;
                if (u < cum) return id;
            }
            return ids[ids.len - 1];
        }
    }.draw;

    const sparse_dists = [_]generation.speculative.SparseDraftDist{
        .{ .ids = &draft_ids_0, .probs = &draft_probs_0 },
        .{ .ids = &draft_ids_1, .probs = &draft_probs_1 },
        .{ .ids = &draft_ids_2, .probs = &draft_probs_2 },
    };
    const cfg = generation.SamplingConfig{
        .mode = .stochastic,
        .temperature = 1.0,
        .top_k = null,
        .top_p = 1.0,
        .min_p = 0.0,
    };

    var scratch = generation.speculative.SparseVerifyScratch{};
    defer scratch.deinit(allocator);

    // Monte Carlo Leviathan marginal check: drawing drafts from `sparse_dists` and verifying via
    // our O(1)/O(top_k) unfiltered TopK+SumExp fast path must match exact dense softmax marginals
    // on both top-K tokens and tail tokens!
    var rng = generation.SplitMix64.init(0xC0FFEE1234567890);
    var pos0_counts: [V]usize = @splat(0);
    var tail_hits: usize = 0;
    const N_TRIALS: usize = 20000;
    for (0..N_TRIALS) |_| {
        const draft_tokens = [_]u32{
            sampleDraft(&draft_ids_0, &draft_probs_0, rng.nextUnitF64()),
            sampleDraft(&draft_ids_1, &draft_probs_1, rng.nextUnitF64()),
            sampleDraft(&draft_ids_2, &draft_probs_2, rng.nextUnitF64()),
        };
        const out = try generation.speculative.verifySparseStochasticFromTopKWithSumExpScratch(
            allocator,
            &draft_tokens,
            &sparse_dists,
            &topk_ids,
            &topk_vals,
            &topk_flags,
            &topk_sum_exp,
            TK,
            &logits,
            V,
            cfg,
            &scratch,
            &rng,
        );
        const emitted0: u32 = if (out.accepted_count > 0) draft_tokens[0] else out.next_token;
        try std.testing.expect(emitted0 < V);
        pos0_counts[emitted0] += 1;
        if (emitted0 >= TK) tail_hits += 1;
    }

    // Verify marginal probabilities on top-K tokens AND aggregate tail mass match exact dense softmax.
    const row0 = logits[0..V];
    const max0 = topk_vals[0];
    var z0: f64 = 0.0;
    for (row0) |val| z0 += @exp(@as(f64, @floatCast(val - max0)));
    var expected_tail: f64 = 0.0;
    for (0..V) |v| {
        const expected_pv = @exp(@as(f64, @floatCast(row0[v] - max0))) / z0;
        if (v < TK) {
            const observed_pv = @as(f64, @floatFromInt(pos0_counts[v])) / @as(f64, @floatFromInt(N_TRIALS));
            try std.testing.expect(@abs(observed_pv - expected_pv) < 0.015);
        } else {
            expected_tail += expected_pv;
        }
    }
    const observed_tail = @as(f64, @floatFromInt(tail_hits)) / @as(f64, @floatFromInt(N_TRIALS));
    try std.testing.expect(@abs(observed_tail - expected_tail) < 0.015);
    try std.testing.expect(tail_hits > 1000);
}

test "inkling2_backend: forbidden special-token suppression masks 52 specials and preserves 8 assistant controls" {
    const allocator = std.testing.allocator;

    // Count masked vs allowed in Inkling-2's 60-token special range [199998..200058).
    var masked_count: usize = 0;
    var allowed_count: usize = 0;
    var id: u32 = 199_998;
    while (id < 200_058) : (id += 1) {
        if (inkling2.session.isForbiddenOutputSpecial(id)) {
            masked_count += 1;
        } else {
            allowed_count += 1;
        }
    }
    try std.testing.expectEqual(@as(usize, 52), masked_count);
    try std.testing.expectEqual(@as(usize, 8), allowed_count);

    // Allowed assistant tokens must NOT be forbidden; user/system/unused/mask MUST be forbidden.
    try std.testing.expect(!inkling2.session.isForbiddenOutputSpecial(200_001)); // <|message_model|>
    try std.testing.expect(!inkling2.session.isForbiddenOutputSpecial(200_004)); // <|content_text|>
    try std.testing.expect(!inkling2.session.isForbiddenOutputSpecial(200_006)); // <|content_model_end_sampling|>
    try std.testing.expect(!inkling2.session.isForbiddenOutputSpecial(200_008)); // <|content_thinking|>
    try std.testing.expect(!inkling2.session.isForbiddenOutputSpecial(200_010)); // <|end_message|>
    try std.testing.expect(!inkling2.session.isForbiddenOutputSpecial(200_049)); // <|content_invoke_tool_json|>
    try std.testing.expect(inkling2.session.isForbiddenOutputSpecial(199_998)); // <|unused|>
    try std.testing.expect(inkling2.session.isForbiddenOutputSpecial(199_999)); // <|endoftext|>
    try std.testing.expect(inkling2.session.isForbiddenOutputSpecial(200_000)); // <|message_user|>
    try std.testing.expect(inkling2.session.isForbiddenOutputSpecial(200_002)); // <|message_system|>
    try std.testing.expect(inkling2.session.isForbiddenOutputSpecial(200_003)); // <|message_tool|>
    try std.testing.expect(inkling2.session.isForbiddenOutputSpecial(200_054)); // <|unused_200054|>
    try std.testing.expect(inkling2.session.isForbiddenOutputSpecial(200_056)); // <|unused_200056|>

    // Even if a forbidden special token has huge raw logit (+25.0), suppression must mask it
    // cleanly with finite logits and prevent verifySparseStochasticFromTopKWithSumExpScratch from sampling it.
    const V: usize = 200_058;
    const TK: usize = 4;
    const logits = try allocator.alloc(f32, 2 * V);
    defer allocator.free(logits);
    @memset(logits, -25.0);
    // Row 0: forbidden <|message_user|> (200000) is #1 (+25), normal token 42 is #2 (+5), allowed EOS (200006) is #3 (+4)
    logits[200_000] = 25.0;
    logits[42] = 5.0;
    logits[200_006] = 4.0;
    // Row 1: normal token 7 is #1 (+6), forbidden <|unused_200056|> is #2 (+5.5)
    logits[V + 7] = 6.0;
    logits[V + 200_056] = 5.5;

    var topk_ids = [_]u32{ 200_000, 42, 200_006, 0, 7, 200_056, 1, 2 };
    var topk_vals = [_]f32{ 25.0, 5.0, 4.0, -25.0, 6.0, 5.5, -25.0, -25.0 };
    const topk_flags = [_]u32{ 0, 0 };
    var topk_sum_exp = [_]f32{ 1.0001, 1.0 + @exp(-0.5) };

    inkling2.session.suppressForbiddenTopkSumExpRows(logits, &topk_ids, &topk_vals, &topk_sum_exp, TK, V, 2, 1.0);
    try std.testing.expect(std.math.isFinite(logits[200_000]) and logits[200_000] <= -1.0e3);
    try std.testing.expectEqual(@as(f32, 4.0), logits[200_006]);
    try std.testing.expectEqual(@as(f32, 0.0), topk_sum_exp[0]); // row 0 argmax was forbidden -> triggers exact recompute
    try std.testing.expect(@abs(topk_sum_exp[1] - 1.0) < 1e-3); // row 1 subtracted exp(-0.5) cleanly

    var scratch = generation.speculative.SparseVerifyScratch{};
    defer scratch.deinit(allocator);
    var rng = generation.SplitMix64.init(0x123456789ABCDEF0);
    const draft_toks = [_]u32{200_000};
    const cfg = generation.SamplingConfig{ .mode = .stochastic, .temperature = 1.0, .top_k = null, .top_p = 1.0, .min_p = 0.0 };
    for (0..32) |_| {
        const out = try generation.speculative.verifySparseStochasticFromTopKWithSumExpScratch(
            allocator,
            &draft_toks,
            null,
            &topk_ids,
            &topk_vals,
            &topk_flags,
            &topk_sum_exp,
            TK,
            logits,
            V,
            cfg,
            &scratch,
            &rng,
        );
        try std.testing.expectEqual(@as(usize, 0), out.accepted_count);
        try std.testing.expect(!inkling2.session.isForbiddenOutputSpecial(out.next_token));
        try std.testing.expect(out.next_token == 42 or out.next_token == 200_006);
    }
}

test "inkling2_backend_gpu: multi-turn prefix cache survives concurrent title-fork and disjoint title probes" {
    const allocator = std.testing.allocator;
    var io_threaded = std.Io.Threaded.init(allocator, .{});
    defer io_threaded.deinit();
    const io = io_threaded.io();

    const rfrt_path = "zig-out/models/inkling2-mini-hint8.rfrt";
    Io.Dir.cwd().access(io, rfrt_path, .{}) catch return error.SkipZigTest;

    var device = metal.Device.initDefault() catch return error.SkipZigTest;
    defer device.deinit();

    var engine = try Inkling2ServeEngine.createFromRfrt(allocator, &device, Io.Dir.cwd(), io, rfrt_path, .{
        .max_context_tokens = 16_384,
        .draft_mode = .auto,
        .quant_mode = .hint8_pc,
        .load_vision = false,
        .load_dspark = true,
        .load_dflash2 = true,
        .eager_preload = true,
        .async_warmup = false,
    });
    defer engine.destroy();

    // Eager startup preload must warm DFlash2's Q2-G64 screening unembed and leave session state clean.
    try std.testing.expect(engine.warmup_done.load(.acquire));
    try std.testing.expectEqual(@as(usize, 0), engine.session.pos);
    try std.testing.expectEqual(@as(usize, 0), engine.session.prefixCacheEntries());
    if (engine.session.dflash2) |*df| {
        if (df.unembed_q2_w != null) try std.testing.expect(df.unembed_q2_ready);
    }

    const CollectCtx = struct {
        alloc: std.mem.Allocator,
        tokens: std.ArrayList(u32) = .empty,

        fn emit(ctx: *anyopaque, tok: u32, _: ?generation.TokenLogprob) anyerror!void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            try self.tokens.append(self.alloc, tok);
        }
    };

    const makeReq = struct {
        fn call(
            prompt: []const u32,
            max_new: usize,
            col: *CollectCtx,
            cancel: *std.atomic.Value(bool),
            stop: *std.atomic.Value(bool),
            seed: u64,
        ) Q38pRunRequest {
            return .{
                .prompt = prompt,
                .max_new_tokens = max_new,
                .sampling = .{
                    .mode = .stochastic,
                    .temperature = 1.0,
                    .top_k = null,
                    .top_p = 1.0,
                    .min_p = 0.0,
                    .seed = seed,
                },
                .eos_token_id = 200_006,
                .ignore_eos = true,
                .cancel_requested = cancel,
                .server_stopping = stop,
                .emitter = .{
                    .ctx = @ptrCast(col),
                    .push_fn = CollectCtx.emit,
                },
            };
        }
    }.call;

    var cancel = std.atomic.Value(bool).init(false);
    var stop = std.atomic.Value(bool).init(false);

    // Build a deterministic 2048-token base conversation prompt (Turn 1).
    var conv: std.ArrayList(u32) = .empty;
    defer conv.deinit(allocator);
    for (0..2048) |i| {
        try conv.append(allocator, @intCast(100 + (i % 4096)));
    }

    // 1. Turn 1: cold prefill on slot 0 -> generates 48 tokens (saved at 2048 + gen).
    var col1 = CollectCtx{ .alloc = allocator };
    defer col1.tokens.deinit(allocator);
    const out1 = try engine.runRequest(makeReq(conv.items, 48, &col1, &cancel, &stop, 101), .{});
    try std.testing.expectEqual(@as(usize, 0), out1.cached_prompt_tokens);
    try std.testing.expectEqual(@as(usize, 48), col1.tokens.items.len);
    for (col1.tokens.items) |tok| try std.testing.expect(!inkling2.session.isForbiddenOutputSpecial(tok));

    // 2. Build `title-fork` (diverges at 2048 BEFORE Turn 1's 48 generated tokens) AND
    //    Turn 2 (extends Turn 1's full prompt + generated tokens + 128 new tool-result tokens).
    var fork_prompt: std.ArrayList(u32) = .empty;
    defer fork_prompt.deinit(allocator);
    try fork_prompt.appendSlice(allocator, conv.items[0..2048]);
    for (0..120) |i| try fork_prompt.append(allocator, @intCast(9000 + i));

    try conv.appendSlice(allocator, col1.tokens.items);
    const turn1_end = conv.items.len;
    for (0..128) |i| try conv.append(allocator, @intCast(5000 + i));
    const turn2_prompt_len = conv.items.len;

    // Run `title-fork` FIRST, then admit Turn 2 CONCURRENTLY via `Inkling2ContinuousBatch` (exact `omp` pattern!).
    var col_fork = CollectCtx{ .alloc = allocator };
    defer col_fork.tokens.deinit(allocator);
    var col2 = CollectCtx{ .alloc = allocator };
    defer col2.tokens.deinit(allocator);

    var batch = Inkling2ContinuousBatch.init(engine);
    defer batch.deinit();

    var fork_ctx_tag: usize = 1;
    var turn2_ctx_tag: usize = 2;
    const fin_fork_admit = try batch.admitRequest(makeReq(fork_prompt.items, 40, &col_fork, &cancel, &stop, 202), .{}, @ptrCast(&fork_ctx_tag), true);
    try std.testing.expect(fin_fork_admit == null);
    const fin_t2_admit = try batch.admitRequest(makeReq(conv.items, 32, &col2, &cancel, &stop, 303), .{}, @ptrCast(&turn2_ctx_tag), true);
    try std.testing.expect(fin_t2_admit == null);

    var fork_cached: usize = 0;
    var turn2_cached: usize = 0;
    var done_count: usize = 0;
    while (batch.active_count > 0) {
        var fin_buf: [MAX_BATCH_SLOTS]BatchStepFinished = undefined;
        const n_fin = try batch.stepDecode(&fin_buf);
        for (fin_buf[0..n_fin]) |fin| {
            const tag: *usize = @ptrCast(@alignCast(fin.user_ctx));
            if (tag.* == 1) fork_cached = fin.outcome.cached_prompt_tokens;
            if (tag.* == 2) turn2_cached = fin.outcome.cached_prompt_tokens;
            done_count += 1;
        }
    }
    try std.testing.expectEqual(@as(usize, 2), done_count);
    for (col_fork.tokens.items) |tok| try std.testing.expect(!inkling2.session.isForbiddenOutputSpecial(tok));
    for (col2.tokens.items) |tok| try std.testing.expect(!inkling2.session.isForbiddenOutputSpecial(tok));

    // `title-fork` MUST reuse Turn 1's 2048 prefix AND NOT clobber Turn 1's 2096 tip for Turn 2!
    try std.testing.expectEqual(@as(usize, 2048), fork_cached);
    try std.testing.expect(turn2_cached >= turn1_end - 1);

    // 3. Turn 3 extends Turn 2 -> cacheRead MUST advance past Turn 2's prompt length!
    try conv.appendSlice(allocator, col2.tokens.items);
    const turn2_end = conv.items.len;
    for (0..128) |i| try conv.append(allocator, @intCast(6000 + i));
    var col3 = CollectCtx{ .alloc = allocator };
    defer col3.tokens.deinit(allocator);
    const out3 = try engine.runRequest(makeReq(conv.items, 32, &col3, &cancel, &stop, 404), .{});
    try std.testing.expect(out3.cached_prompt_tokens >= turn2_prompt_len);
    try std.testing.expect(out3.cached_prompt_tokens >= turn2_end - 1);

    // 4. Disjoint 200-token fallback `title` probe -> MUST NOT evict Turn 3's deep conversation cache!
    var disjoint: [200]u32 = undefined;
    for (0..disjoint.len) |i| disjoint[i] = @intCast(30_000 + i);
    var col_probe = CollectCtx{ .alloc = allocator };
    defer col_probe.tokens.deinit(allocator);
    const out_probe = try engine.runRequest(makeReq(&disjoint, 16, &col_probe, &cancel, &stop, 505), .{});
    try std.testing.expectEqual(@as(usize, 0), out_probe.cached_prompt_tokens);

    // 5. Turn 4 extends Turn 3 -> MUST STILL hit Turn 3's full cached prefix despite the disjoint probe!
    const turn3_prompt_len = conv.items.len;
    try conv.appendSlice(allocator, col3.tokens.items);
    for (0..96) |i| try conv.append(allocator, @intCast(7000 + i));
    var col4 = CollectCtx{ .alloc = allocator };
    defer col4.tokens.deinit(allocator);
    const out4 = try engine.runRequest(makeReq(conv.items, 24, &col4, &cancel, &stop, 606), .{});
    try std.testing.expect(out4.cached_prompt_tokens >= turn3_prompt_len);
}
