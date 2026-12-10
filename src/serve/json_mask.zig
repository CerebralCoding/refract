const std = @import("std");
const model = @import("../model/mod.zig");
const generation = @import("../generation/mod.zig");
const template = @import("template.zig");

pub const MAX_JSON_DEPTH: usize = 12;
pub const MAX_STRING_BYTES: usize = 192;
pub const MAX_WS_RUN: u8 = 1;
pub const MAX_DECLARED_TOOLS: usize = 32;

pub const TokenFlags = packed struct(u8) {
    is_special: bool = false,
    is_empty: bool = false,
    is_whitespace: bool = false,
    is_plain_str_body: bool = false,
    is_digits_only: bool = false,
    is_valid_utf8: bool = false,
    _pad: u2 = 0,
};

/// Precomputed per-vocabulary byte table & first-byte inverted index built ONCE at
/// startup so per-step constrained JSON/tool-call logit masking runs in sub-millisecond
/// time with zero per-step heap allocations.
pub const VocabByteTable = struct {
    allocator: std.mem.Allocator,
    vocab_size: usize,
    raw_bytes: []u8,
    offsets: []u32,
    lengths: []u16,
    flags: []TokenFlags,
    bucket_offsets: [257]u32,
    bucket_ids: []u32,
    specials: template.SpecialTokenIds,

    pub fn init(allocator: std.mem.Allocator, tok: *const model.Tokenizer) !VocabByteTable {
        const vocab_size: usize = tok.vocabSize();
        const specials = template.SpecialTokenIds.detect(tok);

        const offsets = try allocator.alloc(u32, vocab_size);
        errdefer allocator.free(offsets);
        const lengths = try allocator.alloc(u16, vocab_size);
        errdefer allocator.free(lengths);
        const flags = try allocator.alloc(TokenFlags, vocab_size);
        errdefer allocator.free(flags);

        var raw: std.ArrayList(u8) = .empty;
        errdefer raw.deinit(allocator);
        try raw.ensureTotalCapacity(allocator, vocab_size * 6);

        var bucket_counts: [256]u32 = @splat(0);

        for (0..vocab_size) |i| {
            const id: u32 = @intCast(i);
            const is_spec = tok.isSpecialId(id);
            const bytes = try tok.decodeWithOptions(allocator, &.{id}, .{ .skip_special_tokens = false });
            defer allocator.free(bytes);

            const capped_len: usize = @min(bytes.len, std.math.maxInt(u16));
            const off: u32 = @intCast(raw.items.len);
            try raw.appendSlice(allocator, bytes[0..capped_len]);

            offsets[i] = off;
            lengths[i] = @intCast(capped_len);

            var f = TokenFlags{
                .is_special = is_spec,
                .is_empty = capped_len == 0,
            };
            if (!is_spec and capped_len > 0) {
                const slice = bytes[0..capped_len];
                var all_ws = true;
                var all_digits = true;
                var plain_str = true;
                for (slice) |b| {
                    if (b != ' ' and b != '\t' and b != '\n' and b != '\r') all_ws = false;
                    if (b < '0' or b > '9') all_digits = false;
                    if (b < 0x20 or b == '"' or b == '\\') plain_str = false;
                }
                const utf8_ok = std.unicode.utf8ValidateSlice(slice);
                f.is_whitespace = all_ws;
                f.is_digits_only = all_digits;
                f.is_valid_utf8 = utf8_ok;
                f.is_plain_str_body = plain_str and utf8_ok;
                bucket_counts[slice[0]] += 1;
            }
            flags[i] = f;
        }

        var bucket_offsets: [257]u32 = undefined;
        var running: u32 = 0;
        for (0..256) |b| {
            bucket_offsets[b] = running;
            running += bucket_counts[b];
        }
        bucket_offsets[256] = running;

        const bucket_ids = try allocator.alloc(u32, running);
        errdefer allocator.free(bucket_ids);

        var cursors: [256]u32 = undefined;
        @memcpy(&cursors, bucket_offsets[0..256]);
        for (0..vocab_size) |i| {
            const f = flags[i];
            if (f.is_special or f.is_empty) continue;
            const first_b = raw.items[offsets[i]];
            bucket_ids[cursors[first_b]] = @intCast(i);
            cursors[first_b] += 1;
        }

        return .{
            .allocator = allocator,
            .vocab_size = vocab_size,
            .raw_bytes = try raw.toOwnedSlice(allocator),
            .offsets = offsets,
            .lengths = lengths,
            .flags = flags,
            .bucket_offsets = bucket_offsets,
            .bucket_ids = bucket_ids,
            .specials = specials,
        };
    }

    pub fn deinit(self: *VocabByteTable) void {
        self.allocator.free(self.raw_bytes);
        self.allocator.free(self.offsets);
        self.allocator.free(self.lengths);
        self.allocator.free(self.flags);
        self.allocator.free(self.bucket_ids);
        self.raw_bytes = &.{};
        self.offsets = &.{};
        self.lengths = &.{};
        self.flags = &.{};
        self.bucket_ids = &.{};
    }

    pub inline fn tokenBytes(self: *const VocabByteTable, id: u32) []const u8 {
        const idx: usize = id;
        const off: usize = self.offsets[idx];
        const len: usize = self.lengths[idx];
        return self.raw_bytes[off .. off + len];
    }

    pub inline fn bucket(self: *const VocabByteTable, first_byte: u8) []const u32 {
        const start = self.bucket_offsets[first_byte];
        const end = self.bucket_offsets[@as(usize, first_byte) + 1];
        return self.bucket_ids[start..end];
    }
};

const Container = enum(u8) {
    object,
    array,
};

const LitKind = enum(u8) {
    lit_true,
    lit_false,
    lit_null,

    fn text(self: LitKind) []const u8 {
        return switch (self) {
            .lit_true => "true",
            .lit_false => "false",
            .lit_null => "null",
        };
    }
};

const JsonKind = enum(u8) {
    expect_root_obj,
    expect_val,
    expect_key_or_obj_close,
    expect_key,
    expect_colon,
    expect_arr_val_or_close,
    in_string,
    in_escape,
    in_unicode,
    in_num_sign,
    in_num_zero,
    in_num_int,
    in_num_dot,
    in_num_frac,
    in_num_exp,
    in_num_exp_sign,
    in_num_exp_digits,
    in_lit,
    after_val,
    done,
};

/// Stack-allocated, copyable RFC 8259 incremental JSON parser state machine.
pub const JsonState = struct {
    kind: JsonKind = .expect_root_obj,
    stack: [MAX_JSON_DEPTH]Container = @splat(.object),
    depth: u8 = 0,
    is_key_string: bool = false,
    str_len: u16 = 0,
    ws_run: u8 = 0,
    unicode_rem: u8 = 0,
    lit_kind: LitKind = .lit_true,
    lit_pos: u8 = 0,

    pub fn initObject() JsonState {
        return .{ .kind = .expect_root_obj };
    }

    fn isWs(b: u8) bool {
        return b == ' ' or b == '\t' or b == '\n' or b == '\r';
    }

    fn allowWs(self: *JsonState, b: u8, force_close: bool) bool {
        if (!isWs(b)) return false;
        if (force_close or self.ws_run >= MAX_WS_RUN) return false;
        self.ws_run += 1;
        return true;
    }

    fn isHex(b: u8) bool {
        return (b >= '0' and b <= '9') or (b >= 'a' and b <= 'f') or (b >= 'A' and b <= 'F');
    }

    fn finishValue(self: *JsonState) void {
        self.ws_run = 0;
        if (self.depth == 0) {
            self.kind = .done;
        } else {
            self.kind = .after_val;
        }
    }

    fn stepDelimiterAfterNumber(self: *JsonState, b: u8, force_close: bool) bool {
        if (self.depth == 0) return false;
        if (self.allowWs(b, force_close)) {
            self.kind = .after_val;
            return true;
        }
        const top = self.stack[self.depth - 1];
        if (b == ',' and !force_close) {
            self.ws_run = 0;
            self.kind = if (top == .object) .expect_key else .expect_val;
            return true;
        }
        if ((top == .object and b == '}') or (top == .array and b == ']')) {
            self.depth -= 1;
            self.finishValue();
            return true;
        }
        return false;
    }

    pub fn stepByte(self: *JsonState, b: u8, force_close: bool) bool {
        switch (self.kind) {
            .done => return false,
            .expect_root_obj => {
                if (b == '{') {
                    self.ws_run = 0;
                    self.stack[0] = .object;
                    self.depth = 1;
                    self.kind = .expect_key_or_obj_close;
                    return true;
                }
                return false;
            },
            .expect_key_or_obj_close => {
                if (self.allowWs(b, force_close)) return true;
                if (b == '}') {
                    if (self.depth == 0 or self.stack[self.depth - 1] != .object) return false;
                    self.depth -= 1;
                    self.finishValue();
                    return true;
                }
                if (b == '"' and !force_close) {
                    self.ws_run = 0;
                    self.is_key_string = true;
                    self.str_len = 0;
                    self.kind = .in_string;
                    return true;
                }
                return false;
            },
            .expect_key => {
                if (self.allowWs(b, force_close)) return true;
                if (b == '"') {
                    self.ws_run = 0;
                    self.is_key_string = true;
                    self.str_len = 0;
                    self.kind = .in_string;
                    return true;
                }
                return false;
            },
            .expect_colon => {
                if (self.allowWs(b, force_close)) return true;
                if (b == ':') {
                    self.ws_run = 0;
                    self.kind = .expect_val;
                    return true;
                }
                return false;
            },
            .expect_arr_val_or_close => {
                if (self.allowWs(b, force_close)) return true;
                if (b == ']') {
                    if (self.depth == 0 or self.stack[self.depth - 1] != .array) return false;
                    self.depth -= 1;
                    self.finishValue();
                    return true;
                }
                if (force_close) return false;
                return self.startValue(b, false);
            },
            .expect_val => {
                if (self.allowWs(b, force_close)) return true;
                return self.startValue(b, force_close);
            },
            .in_string => {
                if (b == '"') {
                    self.ws_run = 0;
                    if (self.is_key_string) {
                        self.kind = .expect_colon;
                    } else {
                        self.finishValue();
                    }
                    return true;
                }
                if (force_close or self.str_len >= MAX_STRING_BYTES) return false;
                if (b < 0x20) return false;
                if (b == '\\') {
                    self.str_len += 1;
                    self.kind = .in_escape;
                    return true;
                }
                self.str_len += 1;
                return true;
            },
            .in_escape => {
                switch (b) {
                    '"', '\\', '/', 'b', 'f', 'n', 'r', 't' => {
                        self.kind = .in_string;
                        return true;
                    },
                    'u' => {
                        self.unicode_rem = 4;
                        self.kind = .in_unicode;
                        return true;
                    },
                    else => return false,
                }
            },
            .in_unicode => {
                if (!isHex(b)) return false;
                self.unicode_rem -= 1;
                if (self.unicode_rem == 0) {
                    self.kind = .in_string;
                }
                return true;
            },
            .in_num_sign => {
                if (b == '0') {
                    self.kind = .in_num_zero;
                    return true;
                }
                if (b >= '1' and b <= '9') {
                    self.kind = .in_num_int;
                    return true;
                }
                return false;
            },
            .in_num_zero => {
                if (!force_close and b == '.') {
                    self.kind = .in_num_dot;
                    return true;
                }
                if (!force_close and (b == 'e' or b == 'E')) {
                    self.kind = .in_num_exp;
                    return true;
                }
                return self.stepDelimiterAfterNumber(b, force_close);
            },
            .in_num_int => {
                if (!force_close and b >= '0' and b <= '9') return true;
                if (!force_close and b == '.') {
                    self.kind = .in_num_dot;
                    return true;
                }
                if (!force_close and (b == 'e' or b == 'E')) {
                    self.kind = .in_num_exp;
                    return true;
                }
                return self.stepDelimiterAfterNumber(b, force_close);
            },
            .in_num_dot => {
                if (b >= '0' and b <= '9') {
                    self.kind = .in_num_frac;
                    return true;
                }
                return false;
            },
            .in_num_frac => {
                if (!force_close and b >= '0' and b <= '9') return true;
                if (!force_close and (b == 'e' or b == 'E')) {
                    self.kind = .in_num_exp;
                    return true;
                }
                return self.stepDelimiterAfterNumber(b, force_close);
            },
            .in_num_exp => {
                if (b == '+' or b == '-') {
                    self.kind = .in_num_exp_sign;
                    return true;
                }
                if (b >= '0' and b <= '9') {
                    self.kind = .in_num_exp_digits;
                    return true;
                }
                return false;
            },
            .in_num_exp_sign => {
                if (b >= '0' and b <= '9') {
                    self.kind = .in_num_exp_digits;
                    return true;
                }
                return false;
            },
            .in_num_exp_digits => {
                if (!force_close and b >= '0' and b <= '9') return true;
                return self.stepDelimiterAfterNumber(b, force_close);
            },
            .in_lit => {
                const target = self.lit_kind.text();
                if (self.lit_pos < target.len and b == target[self.lit_pos]) {
                    self.lit_pos += 1;
                    if (self.lit_pos == target.len) {
                        self.finishValue();
                    }
                    return true;
                }
                return false;
            },
            .after_val => {
                if (self.allowWs(b, force_close)) return true;
                if (self.depth == 0) return false;
                const top = self.stack[self.depth - 1];
                if (b == ',' and !force_close) {
                    self.ws_run = 0;
                    self.kind = if (top == .object) .expect_key else .expect_val;
                    return true;
                }
                if ((top == .object and b == '}') or (top == .array and b == ']')) {
                    self.depth -= 1;
                    self.finishValue();
                    return true;
                }
                return false;
            },
        }
    }

    fn startValue(self: *JsonState, b: u8, force_close: bool) bool {
        self.ws_run = 0;
        if (force_close) {
            if (b == '0') {
                self.kind = .in_num_zero;
                return true;
            }
            return false;
        }
        switch (b) {
            '{' => {
                if (self.depth >= MAX_JSON_DEPTH) return false;
                self.stack[self.depth] = .object;
                self.depth += 1;
                self.kind = .expect_key_or_obj_close;
                return true;
            },
            '[' => {
                if (self.depth >= MAX_JSON_DEPTH) return false;
                self.stack[self.depth] = .array;
                self.depth += 1;
                self.kind = .expect_arr_val_or_close;
                return true;
            },
            '"' => {
                self.is_key_string = false;
                self.str_len = 0;
                self.kind = .in_string;
                return true;
            },
            '-' => {
                self.kind = .in_num_sign;
                return true;
            },
            '0' => {
                self.kind = .in_num_zero;
                return true;
            },
            '1'...'9' => {
                self.kind = .in_num_int;
                return true;
            },
            't' => {
                self.lit_kind = .lit_true;
                self.lit_pos = 1;
                self.kind = .in_lit;
                return true;
            },
            'f' => {
                self.lit_kind = .lit_false;
                self.lit_pos = 1;
                self.kind = .in_lit;
                return true;
            },
            'n' => {
                self.lit_kind = .lit_null;
                self.lit_pos = 1;
                self.kind = .in_lit;
                return true;
            },
            else => return false,
        }
    }

    pub fn allowedFirstBytes(self: *const JsonState, force_close: bool) [256]bool {
        var mask: [256]bool = @splat(false);
        for (0..256) |b| {
            var tmp = self.*;
            if (tmp.stepByte(@intCast(b), force_close)) {
                mask[b] = true;
            }
        }
        return mask;
    }
};

pub const ConstraintMode = enum {
    /// No masking unless a `<tool_call>` tag is emitted, in which case the JSON payload
    /// inside `<tool_call>...</tool_call>` is constrained to a valid tool call.
    tool_call_auto,
    /// Forces the entire response to be a single valid JSON object (`response_format: json_object`).
    json_object,
    /// Forces a valid `<tool_call>\n{"name": "<declared_tool>", "arguments": {...}}\n</tool_call>`.
    tool_call_required,
};

const MaskPhase = enum(u8) {
    free_text,
    literal_open,
    match_tool_name,
    literal_args_prefix,
    json_body,
    literal_close,
    expect_stop,
};

const LITERAL_TOOL_OPEN = "<tool_call>\n{\"name\": \"";
const LITERAL_AUTO_JSON_OPEN = "{\"name\": \"";
const LITERAL_ARGS_PREFIX = "\", \"arguments\": ";
const LITERAL_TOOL_CLOSE = "}\n</tool_call>";

const MaskState = struct {
    phase: MaskPhase = .free_text,
    literal_pos: u16 = 0,
    using_auto_open: bool = false,
    name_len: u16 = 0,
    name_buf: [128]u8 = @splat(0),
    json: JsonState = JsonState.initObject(),

    fn currentLiteral(self: *const MaskState) []const u8 {
        return switch (self.phase) {
            .literal_open => if (self.using_auto_open) LITERAL_AUTO_JSON_OPEN else LITERAL_TOOL_OPEN,
            .literal_args_prefix => LITERAL_ARGS_PREFIX,
            .literal_close => LITERAL_TOOL_CLOSE,
            else => "",
        };
    }

    fn stepByte(
        self: *MaskState,
        b: u8,
        mode: ConstraintMode,
        allowed_tools: []const []const u8,
        force_close: bool,
    ) bool {
        switch (self.phase) {
            .free_text => return true,
            .expect_stop => return false,
            .literal_open => {
                if (self.using_auto_open and self.literal_pos == 0 and JsonState.isWs(b)) {
                    return true;
                }
                const lit = self.currentLiteral();
                if (self.literal_pos >= lit.len or b != lit[self.literal_pos]) return false;
                self.literal_pos += 1;
                if (self.literal_pos == lit.len) {
                    self.literal_pos = 0;
                    if (allowed_tools.len > 0) {
                        self.phase = .match_tool_name;
                        self.name_len = 0;
                    } else {
                        // No declared tool list: fall back to generic JSON string name.
                        self.phase = .json_body;
                        self.json = JsonState.initObject();
                    }
                }
                return true;
            },
            .match_tool_name => {
                const cur = self.name_buf[0..self.name_len];
                // Option A: extend a declared tool name prefix.
                var can_extend = false;
                for (allowed_tools) |tname| {
                    if (tname.len > cur.len and
                        std.mem.eql(u8, tname[0..cur.len], cur) and
                        tname[cur.len] == b)
                    {
                        can_extend = true;
                        break;
                    }
                }
                if (can_extend and self.name_len < self.name_buf.len) {
                    self.name_buf[self.name_len] = b;
                    self.name_len += 1;
                    return true;
                }
                // Option B: current buffer exactly matches a declared tool name and `b` starts `", "arguments": `.
                if (b == LITERAL_ARGS_PREFIX[0]) {
                    for (allowed_tools) |tname| {
                        if (std.mem.eql(u8, tname, cur)) {
                            self.phase = .literal_args_prefix;
                            self.literal_pos = 1;
                            return true;
                        }
                    }
                }
                return false;
            },
            .literal_args_prefix => {
                const lit = LITERAL_ARGS_PREFIX;
                if (self.literal_pos >= lit.len or b != lit[self.literal_pos]) return false;
                self.literal_pos += 1;
                if (self.literal_pos == lit.len) {
                    self.literal_pos = 0;
                    self.phase = .json_body;
                    self.json = JsonState.initObject();
                }
                return true;
            },
            .json_body => {
                if (!self.json.stepByte(b, force_close)) return false;
                if (self.json.kind == .done) {
                    switch (mode) {
                        .json_object => self.phase = .expect_stop,
                        .tool_call_required, .tool_call_auto => {
                            self.phase = .literal_close;
                            self.literal_pos = 0;
                        },
                    }
                }
                return true;
            },
            .literal_close => {
                const lit = LITERAL_TOOL_CLOSE;
                if (self.literal_pos >= lit.len or b != lit[self.literal_pos]) return false;
                self.literal_pos += 1;
                if (self.literal_pos == lit.len) {
                    self.literal_pos = 0;
                    self.phase = .expect_stop;
                }
                return true;
            },
        }
    }

    fn allowedFirstBytes(
        self: *const MaskState,
        mode: ConstraintMode,
        allowed_tools: []const []const u8,
        force_close: bool,
    ) [256]bool {
        if (self.phase == .json_body) {
            return self.json.allowedFirstBytes(force_close);
        }
        var mask: [256]bool = @splat(false);
        for (0..256) |b| {
            var tmp = self.*;
            if (tmp.stepByte(@intCast(b), mode, allowed_tools, force_close)) {
                mask[b] = true;
            }
        }
        return mask;
    }
};

/// Stateful per-request constrained JSON & tool-call logit processor.
/// Hooks cleanly into `generation.LogitProcessor` / `MetalSession.setLogitProcessor`.
pub const ConstrainedJsonMask = struct {
    allocator: std.mem.Allocator,
    vocab: *const VocabByteTable,
    mode: ConstraintMode,
    allowed_tools: [][]u8,
    max_tokens: usize,
    tokens_emitted: usize = 0,
    state: MaskState,
    free_text_tail: [32]u8 = @splat(0),
    free_text_tail_len: usize = 0,
    allowed_scratch: []bool,

    pub fn init(
        allocator: std.mem.Allocator,
        vocab: *const VocabByteTable,
        mode: ConstraintMode,
        tool_names: []const []const u8,
        max_tokens: usize,
    ) std.mem.Allocator.Error!ConstrainedJsonMask {
        const count = @min(tool_names.len, MAX_DECLARED_TOOLS);
        const owned_tools = try allocator.alloc([]u8, count);
        var inited: usize = 0;
        errdefer {
            for (owned_tools[0..inited]) |t| allocator.free(t);
            allocator.free(owned_tools);
        }
        for (0..count) |i| {
            owned_tools[i] = try allocator.dupe(u8, tool_names[i]);
            inited += 1;
        }

        const allowed_scratch = try allocator.alloc(bool, vocab.vocab_size);
        errdefer allocator.free(allowed_scratch);
        @memset(allowed_scratch, false);

        const init_state: MaskState = switch (mode) {
            .json_object => .{
                .phase = .json_body,
                .json = JsonState.initObject(),
            },
            .tool_call_required => if (owned_tools.len > 0) .{
                .phase = .literal_open,
                .using_auto_open = false,
            } else .{
                .phase = .json_body,
                .json = JsonState.initObject(),
            },
            .tool_call_auto => .{
                .phase = .free_text,
            },
        };

        return .{
            .allocator = allocator,
            .vocab = vocab,
            .mode = mode,
            .allowed_tools = owned_tools,
            .max_tokens = max_tokens,
            .state = init_state,
            .allowed_scratch = allowed_scratch,
        };
    }

    pub fn deinit(self: *ConstrainedJsonMask) void {
        for (self.allowed_tools) |t| self.allocator.free(t);
        self.allocator.free(self.allowed_tools);
        self.allocator.free(self.allowed_scratch);
        self.allowed_tools = &.{};
        self.allowed_scratch = &.{};
    }

    pub fn logitProcessor(self: *ConstrainedJsonMask) generation.LogitProcessor {
        return .{
            .ctx = @ptrCast(self),
            .process_fn = applyCallback,
            .on_token_fn = onTokenCallback,
        };
    }

    pub fn isComplete(self: *const ConstrainedJsonMask) bool {
        return self.state.phase == .expect_stop;
    }

    fn shouldForceClose(self: *const ConstrainedJsonMask) bool {
        if (self.max_tokens == 0) return false;
        const rem = self.max_tokens -| self.tokens_emitted;
        const json_overhead: usize = @as(usize, self.state.json.depth) + 6;
        const close_reserve: usize = switch (self.mode) {
            .json_object => json_overhead,
            .tool_call_required, .tool_call_auto => json_overhead + LITERAL_TOOL_CLOSE.len + 2,
        };
        return rem <= close_reserve;
    }

    fn applyCallback(ctx: *anyopaque, logits: []f32) void {
        const self: *ConstrainedJsonMask = @ptrCast(@alignCast(ctx));
        self.applyMask(logits);
    }

    fn onTokenCallback(ctx: *anyopaque, token: u32) void {
        const self: *ConstrainedJsonMask = @ptrCast(@alignCast(ctx));
        self.advanceToken(token);
    }

    /// Masks illegal next-token logits to `-inf` in-place.
    /// Deadlock-safe: if zero tokens are legal (e.g., tiny vocabulary missing a character),
    /// leaves `logits` completely unmodified.
    pub fn applyMask(self: *ConstrainedJsonMask, logits: []f32) void {
        if (self.state.phase == .free_text) return;

        const n = @min(logits.len, self.vocab.vocab_size);
        if (n == 0) return;

        if (self.state.phase == .expect_stop) {
            // Prefer the primary turn-ending EOS token (`primaryStopTokenId`, matching
            // `session_config.eos_token_id`) so constrained JSON/tool-call generation
            // terminates on GPU in 1 step rather than emitting a secondary stop token.
            if (self.vocab.specials.primaryStopTokenId()) |primary_id| {
                if (primary_id < n) {
                    const saved = logits[primary_id];
                    @memset(logits[0..n], -std.math.inf(f32));
                    logits[primary_id] = saved;
                    return;
                }
            }
            var any_stop = false;
            const stops = [_]?u32{
                self.vocab.specials.im_end,
                self.vocab.specials.eot_id,
                self.vocab.specials.eos,
                self.vocab.specials.endoftext,
            };
            for (stops) |maybe_id| {
                if (maybe_id) |sid| {
                    if (sid < n) {
                        any_stop = true;
                        break;
                    }
                }
            }
            if (!any_stop) return;
            var saved: [4]f32 = @splat(0.0);
            for (stops, 0..) |maybe_id, idx| {
                if (maybe_id) |sid| {
                    if (sid < n) saved[idx] = logits[sid];
                }
            }
            @memset(logits[0..n], -std.math.inf(f32));
            for (stops, 0..) |maybe_id, idx| {
                if (maybe_id) |sid| {
                    if (sid < n) logits[sid] = saved[idx];
                }
            }
            return;
        }

        const force_close = self.shouldForceClose();
        const allowed_tools_const: []const []const u8 = self.allowed_tools;
        const first_ok = self.state.allowedFirstBytes(self.mode, allowed_tools_const, force_close);

        @memset(self.allowed_scratch[0..n], false);
        var allowed_count: usize = 0;

        // Fast-path check for plain JSON string interior tokens (eliminates byte-loop overhead).
        const fast_plain_str = (self.state.phase == .json_body and
            self.state.json.kind == .in_string and
            !force_close);

        for (0..256) |b_idx| {
            if (!first_ok[b_idx]) continue;
            const b: u8 = @intCast(b_idx);
            const bucket = self.vocab.bucket(b);
            for (bucket) |tid| {
                if (tid >= n) continue;
                const f = self.vocab.flags[tid];
                if (!f.is_valid_utf8) continue;

                const bytes = self.vocab.tokenBytes(tid);
                if (fast_plain_str and f.is_plain_str_body and self.state.json.str_len + bytes.len <= MAX_STRING_BYTES) {
                    self.allowed_scratch[tid] = true;
                    allowed_count += 1;
                    continue;
                }

                var tmp = self.state;
                var ok = true;
                for (bytes) |ch| {
                    if (!tmp.stepByte(ch, self.mode, allowed_tools_const, force_close)) {
                        ok = false;
                        break;
                    }
                }
                if (ok) {
                    self.allowed_scratch[tid] = true;
                    allowed_count += 1;
                }
            }
        }

        // Strict deadlock guard: never mask all logits to -inf.
        if (allowed_count == 0) return;

        for (0..n) |i| {
            if (!self.allowed_scratch[i]) {
                logits[i] = -std.math.inf(f32);
            }
        }
    }

    /// Advances the constraint state machine after `token` has been sampled.
    /// Always advances with `force_close = false` because every transition permitted under
    /// `force_close = true` is a strict subset of legal RFC 8259 transitions; this guarantees
    /// `advanceToken` never desynchronizes across the `force_close` boundary.
    pub fn advanceToken(self: *ConstrainedJsonMask, token: u32) void {
        self.tokens_emitted += 1;
        if (token >= self.vocab.vocab_size) return;
        const f = self.vocab.flags[token];
        if (f.is_special or f.is_empty) return;

        const bytes = self.vocab.tokenBytes(token);
        const allowed_tools_const: []const []const u8 = self.allowed_tools;

        if (self.state.phase == .free_text) {
            if (self.mode != .tool_call_auto or self.allowed_tools.len == 0) return;
            for (bytes, 0..) |b, byte_idx| {
                if (self.free_text_tail_len == self.free_text_tail.len) {
                    std.mem.copyForwards(u8, self.free_text_tail[0 .. self.free_text_tail.len - 1], self.free_text_tail[1..]);
                    self.free_text_tail[self.free_text_tail.len - 1] = b;
                } else {
                    self.free_text_tail[self.free_text_tail_len] = b;
                    self.free_text_tail_len += 1;
                }
                const tail = self.free_text_tail[0..self.free_text_tail_len];
                if (std.mem.endsWith(u8, tail, "<tool_call>")) {
                    self.state = .{
                        .phase = .literal_open,
                        .using_auto_open = true,
                        .literal_pos = 0,
                    };
                    self.free_text_tail_len = 0;
                    for (bytes[byte_idx + 1 ..]) |rb| {
                        _ = self.state.stepByte(rb, self.mode, allowed_tools_const, false);
                    }
                    return;
                }
            }
            return;
        }

        for (bytes) |b| {
            if (!self.state.stepByte(b, self.mode, allowed_tools_const, false)) {
                break;
            }
        }
    }
};
