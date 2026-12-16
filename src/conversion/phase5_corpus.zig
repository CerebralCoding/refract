const std = @import("std");
const Io = std.Io;
const model = @import("../model/mod.zig");
const serve = @import("../serve/mod.zig");
const phase2_eval = @import("phase2_eval.zig");
const phase3_eval = @import("phase3_eval.zig");
const phase4_corpus = @import("phase4_corpus.zig");
const phase5_lock = @import("phase5_lock.zig");

pub const DomainKind = phase4_corpus.DomainKind;
pub const PartitionKind = phase4_corpus.PartitionKind;

pub const PHASE5_SCHEMA_VERSION: u32 = 3;
pub const PHASE5_SPLIT_SEED: []const u8 = "refract-phase5-split-v1-20261216";
pub const QWEN38_CHAT_FORMAT_VERSION: []const u8 = "qwen38_native_jinja_v2";

// Exact hashes of local Qwen3.8-27B tokenizer/template assets verified on disk.
pub const QWEN38_TOKENIZER_SHA256: [64]u8 = "0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3".*;
pub const QWEN38_TOKENIZER_CONFIG_SHA256: [64]u8 = "207c03c41a06a9c3b0cc527d8a56115159c1eac6b59a4ffae85b646e773d074e".*;
pub const QWEN38_CHAT_TEMPLATE_SHA256: [64]u8 = "af16f654968d47d09a6c604e00370b12dbc21f76456f59c9e98b82e84d9f6375".*;

const REASONING_EFFORT_XHIGH_TEXT: []const u8 =
    "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.";
const REASONING_EFFORT_LOW_TEXT: []const u8 =
    "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion without unnecessary elaboration.";

pub const ChatFormatVersion = enum {
    phase4_legacy_chatml_v1,
    phase5_qwen38_native_v2,

    pub fn tag(self: ChatFormatVersion) []const u8 {
        return switch (self) {
            .phase4_legacy_chatml_v1 => phase4_corpus.CHAT_TEMPLATE_TAG,
            .phase5_qwen38_native_v2 => QWEN38_CHAT_FORMAT_VERSION,
        };
    }

    pub fn parse(s: []const u8) ?ChatFormatVersion {
        if (std.mem.eql(u8, s, phase4_corpus.CHAT_TEMPLATE_TAG)) return .phase4_legacy_chatml_v1;
        if (std.mem.eql(u8, s, QWEN38_CHAT_FORMAT_VERSION)) return .phase5_qwen38_native_v2;
        return null;
    }
};

pub const ChatAssetHashes = struct {
    tokenizer_sha256: [64]u8,
    tokenizer_config_sha256: [64]u8,
    chat_template_sha256: [64]u8,
};

/// Reads and SHA-256 hashes `tokenizer.json`, `tokenizer_config.json`, and `chat_template.jinja`
/// from `hf_dir` without logging or exposing any external credentials.
pub fn hashQwen38TokenizerAssets(
    allocator: std.mem.Allocator,
    io: Io,
    hf_dir: []const u8,
) !ChatAssetHashes {
    const tok_path = try std.fmt.allocPrint(allocator, "{s}/tokenizer.json", .{hf_dir});
    defer allocator.free(tok_path);
    const cfg_path = try std.fmt.allocPrint(allocator, "{s}/tokenizer_config.json", .{hf_dir});
    defer allocator.free(cfg_path);
    const tmpl_path = try std.fmt.allocPrint(allocator, "{s}/chat_template.jinja", .{hf_dir});
    defer allocator.free(tmpl_path);

    return .{
        .tokenizer_sha256 = try phase3_eval.hashFileHex(allocator, io, tok_path),
        .tokenizer_config_sha256 = try phase3_eval.hashFileHex(allocator, io, cfg_path),
        .chat_template_sha256 = try phase3_eval.hashFileHex(allocator, io, tmpl_path),
    };
}

// ============================================================================
// 1. Exact Native Qwen3.8 Chat Formatting & Per-Token Role-Mask Support
// ============================================================================

pub const ChatTokenRole = enum(u8) {
    ordinary_content = 0,
    template_control = 1,
    system_content = 2,
    user_content = 3,
    assistant_thinking = 4,
    assistant_content = 5,
    assistant_eos = 6,
    separator = 7,
    padding = 8,

    /// Full formatted transcript NLL includes all formatted content/control tokens
    /// while strictly excluding packing separators and padding tokens.
    pub fn isScoredInFullTranscript(self: ChatTokenRole) bool {
        return self != .separator and self != .padding;
    }

    /// Assistant-content-only target mask scores strictly coherent assistant content spans
    /// (plus optionally the closing assistant `<|im_end|>` token when `include_eos` is enabled).
    pub fn isScoredInAssistantMask(self: ChatTokenRole, include_eos: bool) bool {
        return self == .assistant_content or (include_eos and self == .assistant_eos);
    }

    pub fn fromByte(b: u8) ?ChatTokenRole {
        return switch (b) {
            0 => .ordinary_content,
            1 => .template_control,
            2 => .system_content,
            3 => .user_content,
            4 => .assistant_thinking,
            5 => .assistant_content,
            6 => .assistant_eos,
            7 => .separator,
            8 => .padding,
            else => null,
        };
    }
};

pub fn hashRoleSliceHex(roles: []const ChatTokenRole) [64]u8 {
    return phase3_eval.hashBytesHex(std.mem.sliceAsBytes(roles));
}

pub const ChatTurn = struct {
    role: serve.template.Role,
    content: []const u8,
    reasoning_content: ?[]const u8 = null,
};

pub const Qwen38ChatRenderOptions = struct {
    enable_thinking: bool = false,
    reasoning_effort: []const u8 = "xhigh",
    preserve_thinking: bool = true,
    add_generation_prompt: bool = false,
    include_assistant_eos_in_mask: bool = false,
};

pub const RoleByteSpan = struct {
    start: usize,
    len: usize,
    origin: model.tokenizer.PromptOrigin,
    role: ChatTokenRole,
};

pub const RenderedQwen38Chat = struct {
    text: []u8,
    role_spans: []RoleByteSpan,
    prompt_spans: []model.tokenizer.PromptSpan,

    pub fn deinit(self: *RenderedQwen38Chat, allocator: std.mem.Allocator) void {
        allocator.free(self.text);
        allocator.free(self.role_spans);
        allocator.free(self.prompt_spans);
        self.text = &.{};
        self.role_spans = &.{};
        self.prompt_spans = &.{};
    }
};

pub const ChatFormatError = error{
    EmptyMessages,
    SystemMessageNotFirst,
    NoUserQueryFound,
    InvalidReasoningEffort,
    InvalidRoleBoundary,
    EmptyAssistantTargetMask,
    TokenParityMismatch,
} || std.mem.Allocator.Error;

fn trimAsciiWs(s: []const u8) []const u8 {
    return std.mem.trim(u8, s, " \t\r\n\x0b\x0c");
}

fn appendRoleSpan(
    allocator: std.mem.Allocator,
    text: *std.ArrayList(u8),
    role_spans: *std.ArrayList(RoleByteSpan),
    prompt_spans: *std.ArrayList(model.tokenizer.PromptSpan),
    bytes: []const u8,
    origin: model.tokenizer.PromptOrigin,
    role: ChatTokenRole,
) !void {
    if (bytes.len == 0) return;
    const start = text.items.len;
    try text.appendSlice(allocator, bytes);
    if (role_spans.items.len > 0) {
        const last = &role_spans.items[role_spans.items.len - 1];
        if (last.origin == origin and last.role == role and last.start + last.len == start) {
            last.len += bytes.len;
        } else {
            try role_spans.append(allocator, .{ .start = start, .len = bytes.len, .origin = origin, .role = role });
        }
    } else {
        try role_spans.append(allocator, .{ .start = start, .len = bytes.len, .origin = origin, .role = role });
    }

    if (prompt_spans.items.len > 0) {
        const plast = &prompt_spans.items[prompt_spans.items.len - 1];
        if (plast.origin == origin and plast.start + plast.len == start) {
            plast.len += bytes.len;
        } else {
            try prompt_spans.append(allocator, .{ .start = start, .len = bytes.len, .origin = origin });
        }
    } else {
        try prompt_spans.append(allocator, .{ .start = start, .len = bytes.len, .origin = origin });
    }
}

/// Exact native Qwen3.8-27B chat renderer matching `chat_template.jinja` byte-for-byte
/// while preserving exact byte-level role and origin spans for safe tokenization and role masking.
pub fn formatQwen38ChatWithSpans(
    allocator: std.mem.Allocator,
    turns: []const ChatTurn,
    opts: Qwen38ChatRenderOptions,
) ChatFormatError!RenderedQwen38Chat {
    if (turns.len == 0) return error.EmptyMessages;

    var reasoning_instructions: []const u8 = "";
    if (opts.enable_thinking) {
        if (std.mem.eql(u8, opts.reasoning_effort, "xhigh")) {
            reasoning_instructions = REASONING_EFFORT_XHIGH_TEXT;
        } else if (std.mem.eql(u8, opts.reasoning_effort, "low")) {
            reasoning_instructions = REASONING_EFFORT_LOW_TEXT;
        } else if (std.mem.eql(u8, opts.reasoning_effort, "medium")) {
            reasoning_instructions = "";
        } else {
            return error.InvalidReasoningEffort;
        }
    }

    // Match chat_template.jinja L88-101: locate last non-tool-response user query.
    var found_query = false;
    var last_query_index: usize = turns.len - 1;
    var rev_i: usize = turns.len;
    while (rev_i > 0) {
        rev_i -= 1;
        if (turns[rev_i].role == .user) {
            const c = trimAsciiWs(turns[rev_i].content);
            if (!(std.mem.startsWith(u8, c, "<tool_response>") and std.mem.endsWith(u8, c, "</tool_response>"))) {
                found_query = true;
                last_query_index = rev_i;
                break;
            }
        }
    }
    if (!found_query) return error.NoUserQueryFound;

    var text: std.ArrayList(u8) = .empty;
    errdefer text.deinit(allocator);
    var role_spans: std.ArrayList(RoleByteSpan) = .empty;
    errdefer role_spans.deinit(allocator);
    var prompt_spans: std.ArrayList(model.tokenizer.PromptSpan) = .empty;
    errdefer prompt_spans.deinit(allocator);

    // Match chat_template.jinja L77-86 (no-tools system header).
    if (turns[0].role == .system) {
        const sys_c = trimAsciiWs(turns[0].content);
        if (sys_c.len > 0) {
            try appendRoleSpan(allocator, &text, &role_spans, &prompt_spans, "<|im_start|>system\n", .template, .template_control);
            if (reasoning_instructions.len > 0) {
                try appendRoleSpan(allocator, &text, &role_spans, &prompt_spans, reasoning_instructions, .template, .template_control);
                try appendRoleSpan(allocator, &text, &role_spans, &prompt_spans, "\n\n", .template, .template_control);
            }
            try appendRoleSpan(allocator, &text, &role_spans, &prompt_spans, sys_c, .input, .system_content);
            try appendRoleSpan(allocator, &text, &role_spans, &prompt_spans, "<|im_end|>\n", .template, .template_control);
        } else if (reasoning_instructions.len > 0) {
            try appendRoleSpan(allocator, &text, &role_spans, &prompt_spans, "<|im_start|>system\n", .template, .template_control);
            try appendRoleSpan(allocator, &text, &role_spans, &prompt_spans, reasoning_instructions, .template, .template_control);
            try appendRoleSpan(allocator, &text, &role_spans, &prompt_spans, "<|im_end|>\n", .template, .template_control);
        }
    } else if (reasoning_instructions.len > 0) {
        try appendRoleSpan(allocator, &text, &role_spans, &prompt_spans, "<|im_start|>system\n", .template, .template_control);
        try appendRoleSpan(allocator, &text, &role_spans, &prompt_spans, reasoning_instructions, .template, .template_control);
        try appendRoleSpan(allocator, &text, &role_spans, &prompt_spans, "<|im_end|>\n", .template, .template_control);
    }

    // Match chat_template.jinja L102-166.
    for (turns, 0..) |turn, idx| {
        const content = trimAsciiWs(turn.content);
        switch (turn.role) {
            .system => {
                if (idx != 0) return error.SystemMessageNotFirst;
            },
            .user => {
                try appendRoleSpan(allocator, &text, &role_spans, &prompt_spans, "<|im_start|>user\n", .template, .template_control);
                try appendRoleSpan(allocator, &text, &role_spans, &prompt_spans, content, .input, .user_content);
                try appendRoleSpan(allocator, &text, &role_spans, &prompt_spans, "<|im_end|>\n", .template, .template_control);
            },
            .assistant => {
                const reasoning = if (turn.reasoning_content) |rc| trimAsciiWs(rc) else "";
                try appendRoleSpan(allocator, &text, &role_spans, &prompt_spans, "<|im_start|>assistant\n", .template, .template_control);
                if (opts.preserve_thinking or idx > last_query_index) {
                    try appendRoleSpan(allocator, &text, &role_spans, &prompt_spans, "<think>\n", .template, .template_control);
                    if (reasoning.len > 0) {
                        try appendRoleSpan(allocator, &text, &role_spans, &prompt_spans, reasoning, .assistant, .assistant_thinking);
                    }
                    try appendRoleSpan(allocator, &text, &role_spans, &prompt_spans, "\n</think>\n\n", .template, .template_control);
                    try appendRoleSpan(allocator, &text, &role_spans, &prompt_spans, content, .assistant, .assistant_content);
                } else {
                    try appendRoleSpan(allocator, &text, &role_spans, &prompt_spans, content, .assistant, .assistant_content);
                }
                try appendRoleSpan(allocator, &text, &role_spans, &prompt_spans, "<|im_end|>", .template, .assistant_eos);
                try appendRoleSpan(allocator, &text, &role_spans, &prompt_spans, "\n", .template, .template_control);
            },
            .tool => {
                if (idx > 0 and turns[idx - 1].role != .tool) {
                    try appendRoleSpan(allocator, &text, &role_spans, &prompt_spans, "<|im_start|>user", .template, .template_control);
                }
                try appendRoleSpan(allocator, &text, &role_spans, &prompt_spans, "\n<tool_response>\n", .template, .template_control);
                try appendRoleSpan(allocator, &text, &role_spans, &prompt_spans, content, .input, .user_content);
                try appendRoleSpan(allocator, &text, &role_spans, &prompt_spans, "\n</tool_response>", .template, .template_control);
                if (idx + 1 == turns.len or turns[idx + 1].role != .tool) {
                    try appendRoleSpan(allocator, &text, &role_spans, &prompt_spans, "<|im_end|>\n", .template, .template_control);
                }
            },
        }
    }

    // Match chat_template.jinja L167-174.
    if (opts.add_generation_prompt) {
        try appendRoleSpan(allocator, &text, &role_spans, &prompt_spans, "<|im_start|>assistant\n", .template, .template_control);
        if (!opts.enable_thinking) {
            try appendRoleSpan(allocator, &text, &role_spans, &prompt_spans, "<think>\n\n</think>\n\n", .template, .template_control);
        } else {
            try appendRoleSpan(allocator, &text, &role_spans, &prompt_spans, "<think>\n", .template, .template_control);
        }
    }

    return .{
        .text = try text.toOwnedSlice(allocator),
        .role_spans = try role_spans.toOwnedSlice(allocator),
        .prompt_spans = try prompt_spans.toOwnedSlice(allocator),
    };
}

/// Cross-checks `formatQwen38ChatWithSpans` byte-for-byte against a compiled HuggingFace
/// `chat_template.jinja` rendered via `serve.template.renderChatPrompt`.
pub fn verifyParityAgainstJinjaTemplate(
    allocator: std.mem.Allocator,
    tmpl: *const serve.template.ChatTemplate,
    turns: []const ChatTurn,
    opts: Qwen38ChatRenderOptions,
) !bool {
    var native = try formatQwen38ChatWithSpans(allocator, turns, opts);
    defer native.deinit(allocator);

    const msgs = try allocator.alloc(serve.template.ChatMessage, turns.len);
    defer allocator.free(msgs);
    for (turns, 0..) |t, i| {
        msgs[i] = .{
            .role = t.role,
            .content = t.content,
            .reasoning_content = t.reasoning_content,
        };
    }

    var rendered = try serve.template.renderChatPrompt(allocator, msgs, &.{}, .auto, .{
        .chat_template = tmpl,
        .enable_thinking = opts.enable_thinking,
        .reasoning_effort = if (opts.enable_thinking) opts.reasoning_effort else null,
        .preserve_thinking = opts.preserve_thinking,
        .add_generation_prompt = opts.add_generation_prompt,
    });
    defer rendered.deinit(allocator);

    return std.mem.eql(u8, native.text, rendered.text);
}

pub const TokenizedChat = struct {
    tokens: []u32,
    roles: []ChatTokenRole,
    assistant_mask: []bool,

    pub fn deinit(self: *TokenizedChat, allocator: std.mem.Allocator) void {
        allocator.free(self.tokens);
        allocator.free(self.roles);
        allocator.free(self.assistant_mask);
        self.tokens = &.{};
        self.roles = &.{};
        self.assistant_mask = &.{};
    }

    pub fn assistantTokenCount(self: *const TokenizedChat) usize {
        var c: usize = 0;
        for (self.assistant_mask) |m| if (m) {
            c += 1;
        };
        return c;
    }
};

fn roleForByteRange(role_spans: []const RoleByteSpan, start: usize, end: usize) ChatTokenRole {
    var found: ?ChatTokenRole = null;
    for (role_spans) |sp| {
        const sp_end = sp.start + sp.len;
        if (sp_end <= start) continue;
        if (sp.start >= end) break;
        if (found == null) {
            found = sp.role;
        } else if (found.? != sp.role) {
            // Conservative boundary rule: a pre-token straddling control + content bytes
            // is never promoted into assistant_content.
            if (sp.role == .template_control or found.? == .template_control) {
                return .template_control;
            }
            if (sp.role == .assistant_eos or found.? == .assistant_eos) {
                return .template_control;
            }
            return found.?;
        }
    }
    return found orelse .ordinary_content;
}

/// Tokenizes a span-tracked Qwen3.8 chat with exact token-ID parity to `bpe.encodeWithSpans`
/// (with `add_bos = false, add_eos = false`, rendering special tokens exactly once) and
/// produces per-token `ChatTokenRole` and `assistant_mask` arrays.
pub fn tokenizeQwen38ChatWithRoleMask(
    allocator: std.mem.Allocator,
    bpe: *const model.BpeTokenizer,
    rendered: *const RenderedQwen38Chat,
    include_assistant_eos: bool,
) !TokenizedChat {
    var ids: std.ArrayList(u32) = .empty;
    errdefer ids.deinit(allocator);
    var roles: std.ArrayList(ChatTokenRole) = .empty;
    errdefer roles.deinit(allocator);

    const text = rendered.text;
    const spans = rendered.prompt_spans;

    const flushPlain = struct {
        fn run(
            alloc: std.mem.Allocator,
            tok: *const model.BpeTokenizer,
            full_text: []const u8,
            r_spans: []const RoleByteSpan,
            seg_start: usize,
            seg_end: usize,
            out_ids: *std.ArrayList(u32),
            out_roles: *std.ArrayList(ChatTokenRole),
        ) !void {
            if (seg_end <= seg_start) return;
            const seg = full_text[seg_start..seg_end];
            var pos: usize = 0;
            while (pos < seg.len) {
                const next = model.bpe_tokenizer.nextPreTokenEnd(seg, pos, tok.pre_tokenizer);
                const chunk = seg[pos..next];
                const chunk_ids = try tok.encodeNoSpecial(alloc, chunk);
                defer alloc.free(chunk_ids);
                const r = roleForByteRange(r_spans, seg_start + pos, seg_start + next);
                try out_ids.appendSlice(alloc, chunk_ids);
                for (0..chunk_ids.len) |_| try out_roles.append(alloc, r);
                pos = next;
            }
        }
    }.run;

    var plain_start: ?usize = null;
    var plain_end: usize = 0;
    var idx: usize = 0;

    while (idx < spans.len) {
        const first = spans[idx];
        idx += 1;
        if (first.len == 0) continue;

        if (plain_start) |ps| {
            if (first.start != plain_end) {
                try flushPlain(allocator, bpe, text, rendered.role_spans, ps, plain_end, &ids, &roles);
                plain_start = null;
            }
        }

        if (first.origin != .template or bpe.added_tokens.len == 0) {
            if (plain_start == null) plain_start = first.start;
            plain_end = first.start + first.len;
            continue;
        }

        const tmpl_start = first.start;
        var tmpl_end = first.start + first.len;
        while (idx < spans.len) {
            const next = spans[idx];
            if (next.origin != .template or next.start != tmpl_end) break;
            tmpl_end += next.len;
            idx += 1;
        }

        var scan: usize = tmpl_start;
        while (scan < tmpl_end) {
            const bucket = bpe.added_buckets[text[scan]];
            var matched_id: ?u32 = null;
            var matched_len: usize = 0;
            if (bucket.len > 0) {
                const rem = text[scan..tmpl_end];
                for (bpe.added_tokens[bucket.start .. bucket.start + bucket.len]) |tok| {
                    if (rem.len >= tok.content.len and std.mem.eql(u8, rem[1..tok.content.len], tok.content[1..])) {
                        matched_id = tok.id;
                        matched_len = tok.content.len;
                        break;
                    }
                }
            }
            if (matched_id) |tid| {
                if (plain_start) |ps| {
                    if (scan > ps) {
                        try flushPlain(allocator, bpe, text, rendered.role_spans, ps, scan, &ids, &roles);
                    }
                    plain_start = null;
                }
                const r = roleForByteRange(rendered.role_spans, scan, scan + matched_len);
                try ids.append(allocator, tid);
                try roles.append(allocator, r);
                scan += matched_len;
            } else {
                if (plain_start == null) plain_start = scan;
                scan += 1;
                plain_end = scan;
            }
        }
    }

    if (plain_start) |ps| {
        if (plain_end > ps) {
            try flushPlain(allocator, bpe, text, rendered.role_spans, ps, plain_end, &ids, &roles);
        }
    }

    // Verify exact token-ID parity with BpeTokenizer.encodeWithSpans (no double special tokens).
    const ref_ids = try bpe.encodeWithSpans(allocator, text, spans, .{ .add_bos = false, .add_eos = false });
    defer allocator.free(ref_ids);
    if (!std.mem.eql(u32, ids.items, ref_ids)) return error.TokenParityMismatch;

    const mask = try allocator.alloc(bool, roles.items.len);
    for (roles.items, 0..) |r, i| {
        mask[i] = r.isScoredInAssistantMask(include_assistant_eos);
    }

    return .{
        .tokens = try ids.toOwnedSlice(allocator),
        .roles = try roles.toOwnedSlice(allocator),
        .assistant_mask = mask,
    };
}

/// Extracts a deterministic multi-turn conversation from an OASST1 JSON root prompt object.
pub fn extractOasstChatTurns(
    allocator: std.mem.Allocator,
    root_prompt: std.json.ObjectMap,
) !?[]ChatTurn {
    var turns: std.ArrayList(ChatTurn) = .empty;
    errdefer turns.deinit(allocator);

    var cur_obj = root_prompt;
    while (turns.items.len < 12) {
        if (cur_obj.get("deleted")) |dv| {
            if (dv == .bool and dv.bool) break;
        }
        const text_v = cur_obj.get("text") orelse break;
        const role_v = cur_obj.get("role") orelse break;
        const text = switch (text_v) {
            .string => |s| trimAsciiWs(s),
            else => break,
        };
        const role_raw = switch (role_v) {
            .string => |s| s,
            else => break,
        };
        if (text.len < 8) break;
        const role: serve.template.Role = if (std.mem.eql(u8, role_raw, "prompter")) .user else .assistant;
        try turns.append(allocator, .{ .role = role, .content = text, .reasoning_content = null });

        const replies_v = cur_obj.get("replies") orelse break;
        const replies = switch (replies_v) {
            .array => |a| a.items,
            else => break,
        };
        if (replies.len == 0) break;

        var best_idx: ?usize = null;
        var best_rank: i64 = std.math.maxInt(i64);
        for (replies, 0..) |rep, ri| {
            if (rep != .object) continue;
            if (rep.object.get("deleted")) |dv| {
                if (dv == .bool and dv.bool) continue;
            }
            const r_val: i64 = if (rep.object.get("rank")) |rv| switch (rv) {
                .integer => |iv| iv,
                else => 999,
            } else 999;
            if (best_idx == null or r_val < best_rank) {
                best_idx = ri;
                best_rank = r_val;
            }
        }
        const bi = best_idx orelse break;
        cur_obj = replies[bi].object;
    }

    if (turns.items.len < 2) {
        turns.deinit(allocator);
        return null;
    }
    return try turns.toOwnedSlice(allocator);
}

/// Versioned OASST1 chat text builder:
/// - `.phase4_legacy_chatml_v1`: reproduces legacy Phase IV ChatML output byte-for-byte.
/// - `.phase5_qwen38_native_v2`: emits exact native Qwen3.8 nonthinking formatting (`<think>\n\n</think>\n\n`).
pub fn buildOasstChatTextVersioned(
    allocator: std.mem.Allocator,
    root_prompt: std.json.ObjectMap,
    version: ChatFormatVersion,
) !?[]u8 {
    const turns = (try extractOasstChatTurns(allocator, root_prompt)) orelse return null;
    defer allocator.free(turns);

    switch (version) {
        .phase4_legacy_chatml_v1 => {
            var out: std.ArrayList(u8) = .empty;
            errdefer out.deinit(allocator);
            for (turns) |t| {
                const role_name: []const u8 = if (t.role == .user) "user" else "assistant";
                try out.print(allocator, "<|im_start|>{s}\n{s}<|im_end|>\n", .{ role_name, t.content });
            }
            if (out.items.len < 200) {
                out.deinit(allocator);
                return null;
            }
            return try out.toOwnedSlice(allocator);
        },
        .phase5_qwen38_native_v2 => {
            const rendered = formatQwen38ChatWithSpans(allocator, turns, .{
                .enable_thinking = false,
                .preserve_thinking = true,
                .add_generation_prompt = false,
            }) catch return null;
            defer {
                allocator.free(rendered.role_spans);
                allocator.free(rendered.prompt_spans);
            }
            if (rendered.text.len < 200) {
                allocator.free(rendered.text);
                return null;
            }
            return rendered.text;
        },
    }
}

/// Separate, never-mixed evaluation metrics for chat/masked windows:
/// - `full_transcript_*`: all formatted transcript tokens EXCLUDING `.separator` and `.padding`
/// - `assistant_content_*`: strictly coherent assistant content mask tokens
pub const DualChatNllMetrics = struct {
    full_transcript_nll: f64,
    full_transcript_ppl: f64,
    full_transcript_tokens: usize,
    assistant_content_nll: f64,
    assistant_content_ppl: f64,
    assistant_content_tokens: usize,
    excluded_sep_or_pad_tokens: usize,
};

pub fn computeDualMaskedNll(
    step_nlls: []const f64,
    cont_roles: []const ChatTokenRole,
    include_assistant_eos: bool,
) !DualChatNllMetrics {
    if (step_nlls.len != cont_roles.len or step_nlls.len == 0) return error.InvalidRoleBoundary;

    var full_sum: f64 = 0.0;
    var full_cnt: usize = 0;
    var asst_sum: f64 = 0.0;
    var asst_cnt: usize = 0;
    var excl_cnt: usize = 0;

    for (step_nlls, cont_roles) |nll, r| {
        if (!std.math.isFinite(nll)) return error.NonFiniteLogits;
        if (!r.isScoredInFullTranscript()) {
            excl_cnt += 1;
            continue;
        }
        full_sum += nll;
        full_cnt += 1;
        if (r.isScoredInAssistantMask(include_assistant_eos)) {
            asst_sum += nll;
            asst_cnt += 1;
        }
    }

    const full_nll = if (full_cnt > 0) full_sum / @as(f64, @floatFromInt(full_cnt)) else 0.0;
    const asst_nll = if (asst_cnt > 0) asst_sum / @as(f64, @floatFromInt(asst_cnt)) else 0.0;
    return .{
        .full_transcript_nll = full_nll,
        .full_transcript_ppl = if (full_cnt > 0) @exp(full_nll) else 0.0,
        .full_transcript_tokens = full_cnt,
        .assistant_content_nll = asst_nll,
        .assistant_content_ppl = if (asst_cnt > 0) @exp(asst_nll) else 0.0,
        .assistant_content_tokens = asst_cnt,
        .excluded_sep_or_pad_tokens = excl_cnt,
    };
}

/// Validates that a chat evaluation window's target continuation `[prompt_len .. prompt_len + cont_len)`
/// starts on a valid role boundary (not mid-assistant-prefix control sequence), contains coherent
/// assistant content tokens, and never marks separators or padding as assistant targets.
pub fn validateChatContinuationBoundary(
    roles: []const ChatTokenRole,
    prompt_len: usize,
    cont_len: usize,
    include_assistant_eos: bool,
) ChatFormatError!usize {
    if (prompt_len == 0 or cont_len == 0 or prompt_len + cont_len > roles.len) {
        return error.InvalidRoleBoundary;
    }
    const prev_role = roles[prompt_len - 1];
    const first_cont = roles[prompt_len];
    // Forbid starting continuation inside a separator/padding gap or splitting assistant_thinking mid-tag.
    if (first_cont == .padding or first_cont == .separator) return error.InvalidRoleBoundary;
    if (prev_role == .padding) return error.InvalidRoleBoundary;

    var asst_cnt: usize = 0;
    for (roles[prompt_len .. prompt_len + cont_len]) |r| {
        if (r.isScoredInAssistantMask(include_assistant_eos)) {
            asst_cnt += 1;
        }
    }
    if (asst_cnt == 0) return error.EmptyAssistantTargetMask;
    return asst_cnt;
}

/// Packs multiple tokenized conversations with explicit `.separator` tokens (e.g., `<|endoftext|>`)
/// and optional trailing `.padding`, guaranteeing separators and padding are never scored as content.
pub fn packTokenizedChats(
    allocator: std.mem.Allocator,
    chats: []const TokenizedChat,
    sep_token_id: u32,
    target_len: usize,
    pad_token_id: u32,
    include_assistant_eos: bool,
) !struct { tokens: []u32, roles: []ChatTokenRole, assistant_mask: []bool, separator_count: usize, padding_count: usize } {
    var toks: std.ArrayList(u32) = .empty;
    errdefer toks.deinit(allocator);
    var roles: std.ArrayList(ChatTokenRole) = .empty;
    errdefer roles.deinit(allocator);

    var sep_cnt: usize = 0;
    for (chats, 0..) |c, ci| {
        if (toks.items.len >= target_len) break;
        if (ci > 0) {
            try toks.append(allocator, sep_token_id);
            try roles.append(allocator, .separator);
            sep_cnt += 1;
            if (toks.items.len >= target_len) break;
        }
        const rem = target_len - toks.items.len;
        const take = @min(rem, c.tokens.len);
        try toks.appendSlice(allocator, c.tokens[0..take]);
        try roles.appendSlice(allocator, c.roles[0..take]);
    }

    var pad_cnt: usize = 0;
    while (toks.items.len < target_len) {
        try toks.append(allocator, pad_token_id);
        try roles.append(allocator, .padding);
        pad_cnt += 1;
    }

    const mask = try allocator.alloc(bool, roles.items.len);
    for (roles.items, 0..) |r, i| {
        mask[i] = r.isScoredInAssistantMask(include_assistant_eos);
    }

    return .{
        .tokens = try toks.toOwnedSlice(allocator),
        .roles = try roles.toOwnedSlice(allocator),
        .assistant_mask = mask,
        .separator_count = sep_cnt,
        .padding_count = pad_cnt,
    };
}

// ============================================================================
// 2. Fresh Phase V Corpus Grouping, Split-Before-Windowing & Shingle Dedupe
// ============================================================================

pub const GroupKeyKind = enum {
    document_id,
    canonical_url,
    repo_name,
    conversation_tree_id,

    pub fn parse(s: []const u8) ?GroupKeyKind {
        if (std.mem.eql(u8, s, "document_id")) return .document_id;
        if (std.mem.eql(u8, s, "canonical_url")) return .canonical_url;
        if (std.mem.eql(u8, s, "repo_name")) return .repo_name;
        if (std.mem.eql(u8, s, "conversation_tree_id")) return .conversation_tree_id;
        return null;
    }
};

/// Produces a normalized canonical group key for split-before-windowing:
/// - `canonical_url`: strips scheme, `www.`, query, fragment, trailing `/`, lowercases.
/// - `repo_name`: trims and lowercases (`org/repo`).
/// - `conversation_tree_id` / `document_id`: trims whitespace.
pub fn canonicalizeGroupKey(
    allocator: std.mem.Allocator,
    kind: GroupKeyKind,
    raw: []const u8,
) ![]u8 {
    var s = std.mem.trim(u8, raw, " \t\r\n");
    switch (kind) {
        .canonical_url => {
            if (std.mem.startsWith(u8, s, "https://")) s = s[8..];
            if (std.mem.startsWith(u8, s, "http://")) s = s[7..];
            if (std.mem.startsWith(u8, s, "www.")) s = s[4..];
            if (std.mem.indexOfScalar(u8, s, '?')) |q| s = s[0..q];
            if (std.mem.indexOfScalar(u8, s, '#')) |h| s = s[0..h];
            while (s.len > 0 and s[s.len - 1] == '/') s = s[0 .. s.len - 1];
            const out = try allocator.alloc(u8, s.len);
            for (s, 0..) |b, i| out[i] = std.ascii.toLower(b);
            return out;
        },
        .repo_name => {
            const out = try allocator.alloc(u8, s.len);
            for (s, 0..) |b, i| out[i] = std.ascii.toLower(b);
            return out;
        },
        .document_id, .conversation_tree_id => {
            return allocator.dupe(u8, s);
        },
    }
}

/// Deterministic split-before-windowing partition assignment at the canonical group level.
pub fn assignPhase5Partition(
    split_seed: []const u8,
    domain: DomainKind,
    group_kind: GroupKeyKind,
    canonical_group_key: []const u8,
) PartitionKind {
    var hasher = std.crypto.hash.sha2.Sha256.init(.{});
    hasher.update(split_seed);
    hasher.update(":");
    hasher.update(@tagName(domain));
    hasher.update(":");
    hasher.update(@tagName(group_kind));
    hasher.update(":");
    hasher.update(canonical_group_key);
    var dig: [32]u8 = undefined;
    hasher.final(&dig);
    const val = std.mem.readInt(u64, dig[0..8], .little);
    const bucket = val % 100;
    if (bucket < 65) return .calibration;
    if (bucket < 83) return .development;
    return .confirmation;
}

pub const ExclusionOrigin = enum {
    phase1_4_prior,
    phase5_calibration,
    phase5_development,
    phase5_confirmation,

    pub fn fromPartition(p: PartitionKind) ExclusionOrigin {
        return switch (p) {
            .calibration => .phase5_calibration,
            .development => .phase5_development,
            .confirmation => .phase5_confirmation,
        };
    }
};

pub const DedupeStatus = enum {
    accepted,
    exact_text_dup,
    canonical_url_dup,
    minhash_near_dup,
    shingle_overlap_dup,
};

pub const DedupeDecision = struct {
    status: DedupeStatus,
    matched_origin: ?ExclusionOrigin = null,
    jaccard_estimate: f64 = 0.0,
    shingle_overlap_ratio: f64 = 0.0,

    pub fn isDuplicate(self: DedupeDecision) bool {
        return self.status != .accepted;
    }
};

fn splitMix64(x_in: u64) u64 {
    var z = x_in +% 0x9e3779b97f4a7c15;
    z = (z ^ (z >> 30)) *% 0xbf58476d1ce4e5b9;
    z = (z ^ (z >> 27)) *% 0x94d049bb133111eb;
    return z ^ (z >> 31);
}

fn hashTokenShingle13(tokens: []const u32) u64 {
    var h: u64 = 0x243f6a8885a308d3;
    for (tokens, 0..) |t, i| {
        h = splitMix64(h ^ (@as(u64, t) +% (@as(u64, i) *% 0x9e3779b97f4a7c15)));
    }
    return h;
}

/// Phase V multi-layer deduplication index across P1-P4 prior corpora and all P5 partitions:
/// 1. Exact normalized text SHA-256
/// 2. Canonical URL SHA-256
/// 3. Full bucket-chained 64-hash MinHash LSH (16 bands x 4 rows, no collision shadowing)
/// 4. Exact 13-token sliding shingle containment check (catches partial copy-paste across partitions)
pub const Phase5DedupeIndex = struct {
    pub const NUM_HASHES: usize = phase4_corpus.MinHashIndex.NUM_HASHES;
    pub const NUM_BANDS: usize = phase4_corpus.MinHashIndex.NUM_BANDS;
    pub const ROWS_PER_BAND: usize = phase4_corpus.MinHashIndex.ROWS_PER_BAND;
    pub const SHINGLE_LEN: usize = 13;
    const NONE: u32 = std.math.maxInt(u32);

    allocator: std.mem.Allocator,
    band_heads: [NUM_BANDS]std.AutoHashMap(u64, u32),
    band_next: [NUM_BANDS]std.ArrayList(u32),
    signatures: std.ArrayList([NUM_HASHES]u64),
    doc_origins: std.ArrayList(ExclusionOrigin),
    exact_hashes: std.AutoHashMap([32]u8, ExclusionOrigin),
    url_hashes: std.AutoHashMap([32]u8, ExclusionOrigin),
    shingle_hashes: std.AutoHashMap(u64, ExclusionOrigin),
    jaccard_threshold: f64,
    shingle_overlap_threshold: f64,

    pub fn init(allocator: std.mem.Allocator, jaccard_threshold: f64, shingle_overlap_threshold: f64) Phase5DedupeIndex {
        var heads: [NUM_BANDS]std.AutoHashMap(u64, u32) = undefined;
        var nexts: [NUM_BANDS]std.ArrayList(u32) = undefined;
        for (0..NUM_BANDS) |b| {
            heads[b] = std.AutoHashMap(u64, u32).init(allocator);
            nexts[b] = .empty;
        }
        return .{
            .allocator = allocator,
            .band_heads = heads,
            .band_next = nexts,
            .signatures = .empty,
            .doc_origins = .empty,
            .exact_hashes = std.AutoHashMap([32]u8, ExclusionOrigin).init(allocator),
            .url_hashes = std.AutoHashMap([32]u8, ExclusionOrigin).init(allocator),
            .shingle_hashes = std.AutoHashMap(u64, ExclusionOrigin).init(allocator),
            .jaccard_threshold = jaccard_threshold,
            .shingle_overlap_threshold = shingle_overlap_threshold,
        };
    }

    pub fn deinit(self: *Phase5DedupeIndex) void {
        for (0..NUM_BANDS) |b| {
            self.band_heads[b].deinit();
            self.band_next[b].deinit(self.allocator);
        }
        self.signatures.deinit(self.allocator);
        self.doc_origins.deinit(self.allocator);
        self.exact_hashes.deinit();
        self.url_hashes.deinit();
        self.shingle_hashes.deinit();
    }

    fn bandKey(sig: *const [NUM_HASHES]u64, band: usize) u64 {
        var h: u64 = @as(u64, band) *% 0x94d049bb133111eb;
        const base = band * ROWS_PER_BAND;
        inline for (0..ROWS_PER_BAND) |r| {
            h = splitMix64(h ^ sig[base + r]);
        }
        return h;
    }

    pub fn checkAndInsert(
        self: *Phase5DedupeIndex,
        origin: ExclusionOrigin,
        text_hash: [32]u8,
        url_hash: ?[32]u8,
        tokens: []const u32,
    ) !DedupeDecision {
        if (self.exact_hashes.get(text_hash)) |prev_origin| {
            return .{ .status = .exact_text_dup, .matched_origin = prev_origin, .jaccard_estimate = 1.0 };
        }
        if (url_hash) |uh| {
            if (self.url_hashes.get(uh)) |prev_origin| {
                return .{ .status = .canonical_url_dup, .matched_origin = prev_origin, .jaccard_estimate = 1.0 };
            }
        }

        // MinHash LSH with full bucket chain walk (never shadowed by hash collisions).
        const sig = phase4_corpus.MinHashIndex.computeSignature(tokens);
        for (0..NUM_BANDS) |b| {
            const bk = bandKey(&sig, b);
            var cur_opt = self.band_heads[b].get(bk);
            while (cur_opt) |cand_idx| {
                const jac = phase4_corpus.MinHashIndex.jaccardEstimate(&sig, &self.signatures.items[cand_idx]);
                if (jac >= self.jaccard_threshold) {
                    return .{
                        .status = .minhash_near_dup,
                        .matched_origin = self.doc_origins.items[cand_idx],
                        .jaccard_estimate = jac,
                    };
                }
                const nxt = self.band_next[b].items[cand_idx];
                cur_opt = if (nxt == NONE) null else nxt;
            }
        }

        // Exact 13-token sliding shingle containment check.
        var sampled_shingles: std.ArrayList(u64) = .empty;
        defer sampled_shingles.deinit(self.allocator);
        if (tokens.len >= SHINGLE_LEN) {
            const n_sh = tokens.len - SHINGLE_LEN + 1;
            const stride: usize = @max(@as(usize, 1), n_sh / 512);
            var hits: usize = 0;
            var total_checked: usize = 0;
            var matched_orig: ?ExclusionOrigin = null;
            var i: usize = 0;
            while (i < n_sh) : (i += stride) {
                const sh = hashTokenShingle13(tokens[i .. i + SHINGLE_LEN]);
                try sampled_shingles.append(self.allocator, sh);
                total_checked += 1;
                if (self.shingle_hashes.get(sh)) |prev_orig| {
                    hits += 1;
                    if (matched_orig == null) matched_orig = prev_orig;
                }
            }
            if (total_checked > 0) {
                const ratio = @as(f64, @floatFromInt(hits)) / @as(f64, @floatFromInt(total_checked));
                if (ratio >= self.shingle_overlap_threshold) {
                    return .{
                        .status = .shingle_overlap_dup,
                        .matched_origin = matched_orig,
                        .shingle_overlap_ratio = ratio,
                    };
                }
            }
        }

        // Accept and insert into all index structures.
        const new_idx: u32 = @intCast(self.signatures.items.len);
        try self.signatures.append(self.allocator, sig);
        try self.doc_origins.append(self.allocator, origin);
        try self.exact_hashes.put(text_hash, origin);
        if (url_hash) |uh| try self.url_hashes.put(uh, origin);
        for (0..NUM_BANDS) |b| {
            const bk = bandKey(&sig, b);
            const prev_head = self.band_heads[b].get(bk) orelse NONE;
            try self.band_next[b].append(self.allocator, prev_head);
            try self.band_heads[b].put(bk, new_idx);
        }
        for (sampled_shingles.items) |sh| {
            if (!self.shingle_hashes.contains(sh)) {
                try self.shingle_hashes.put(sh, origin);
            }
        }
        return .{ .status = .accepted };
    }
};

// ============================================================================
// 3. Phase V Corpus Documents, Quota-Accurate Fit Pools & Schema v3 Manifests
// ============================================================================

pub const WindowPackingKind = enum {
    contiguous,
    packed_multi_doc,

    pub fn parse(s: []const u8) ?WindowPackingKind {
        if (std.mem.eql(u8, s, "contiguous")) return .contiguous;
        if (std.mem.eql(u8, s, "packed_multi_doc")) return .packed_multi_doc;
        return null;
    }
};

pub const SourceProvenance = struct {
    domain: DomainKind,
    repo: []const u8,
    config: []const u8,
    revision: []const u8,
    license: []const u8,
    raw_sha256: [64]u8,
    target_share: f64,
    cal_tokens: usize = 0,
    dev_tokens: usize = 0,
    confirm_tokens: usize = 0,
    fit_rows_assigned: usize = 0,
};

pub const Phase5Document = struct {
    doc_id: []u8,
    group_kind: GroupKeyKind,
    canonical_group_key: []u8,
    source_label: []u8,
    source_revision: []u8,
    license: []u8,
    domain: DomainKind,
    partition: PartitionKind,
    text_sha256: [64]u8,
    token_offset: usize,
    token_len: usize,
    role_offset: usize,

    pub fn deinit(self: *Phase5Document, allocator: std.mem.Allocator) void {
        allocator.free(self.doc_id);
        allocator.free(self.canonical_group_key);
        allocator.free(self.source_label);
        allocator.free(self.source_revision);
        allocator.free(self.license);
    }
};

pub const Phase5EvalWindow = struct {
    window_id: []u8,
    domain: DomainKind,
    packing: WindowPackingKind,
    doc_ids: []u8,
    group_keys: []u8,
    token_offset: usize,
    token_len: usize,
    role_offset: usize,
    prompt_len: usize,
    cont_len: usize,
    separator_token_count: usize,
    full_transcript_target_tokens: usize,
    assistant_target_tokens: usize,
    prompt_sha256: [64]u8,
    target_sha256: [64]u8,
    window_sha256: [64]u8,
    role_mask_sha256: [64]u8,

    pub fn deinit(self: *Phase5EvalWindow, allocator: std.mem.Allocator) void {
        allocator.free(self.window_id);
        allocator.free(self.doc_ids);
        allocator.free(self.group_keys);
    }
};

pub const Phase5FitWindow = struct {
    window_id: []u8,
    domain: DomainKind,
    doc_id: []u8,
    canonical_group_key: []u8,
    packing: WindowPackingKind,
    token_offset: usize,
    role_offset: usize,
    seq_len: usize,
    fit_row_start: usize,
    fit_row_count: usize,
    window_sha256: [64]u8,
    role_mask_sha256: [64]u8,

    pub fn deinit(self: *Phase5FitWindow, allocator: std.mem.Allocator) void {
        allocator.free(self.window_id);
        allocator.free(self.doc_id);
        allocator.free(self.canonical_group_key);
    }
};

pub const FitQuotaReport = struct {
    total_fit_rows: usize,
    domain_fit_rows: [DomainKind.ALL.len]usize,
    domain_shares: [DomainKind.ALL.len]f64,
    max_abs_deviation: f64,
};

/// Verifies that actual fit-row shares across all 6 domains match the required
/// 30% / 25% / 20% / 10% / 10% / 5% quotas within `max_allowed_deviation`.
pub fn verifyFitRowQuotas(
    windows: []const Phase5FitWindow,
    max_allowed_deviation: f64,
) !FitQuotaReport {
    var dom_rows: [DomainKind.ALL.len]usize = @splat(0);
    var total_rows: usize = 0;
    for (windows) |w| {
        dom_rows[w.domain.idx()] += w.fit_row_count;
        total_rows += w.fit_row_count;
    }
    if (total_rows == 0) return error.EmptyFitPool;

    var shares: [DomainKind.ALL.len]f64 = @splat(0.0);
    var max_dev: f64 = 0.0;
    const tf: f64 = @floatFromInt(total_rows);
    for (DomainKind.ALL) |dom| {
        const di = dom.idx();
        shares[di] = @as(f64, @floatFromInt(dom_rows[di])) / tf;
        const dev = @abs(shares[di] - dom.targetShare());
        if (dev > max_dev) max_dev = dev;
    }
    if (max_dev > max_allowed_deviation) return error.FitDomainQuotaViolated;

    return .{
        .total_fit_rows = total_rows,
        .domain_fit_rows = dom_rows,
        .domain_shares = shares,
        .max_abs_deviation = max_dev,
    };
}

/// Builds a nested Phase V fit pool ordered by actual fit-row deficit against
/// `DomainKind.targetShare()` (30/25/20/10/10/5%), capping rows per canonical group
/// and unconditionally forbidding confirmation partition documents.
pub fn buildQuotaFitPool(
    allocator: std.mem.Allocator,
    docs: []const Phase5Document,
    all_tokens: []const u32,
    all_roles: []const ChatTokenRole,
    partition: PartitionKind,
    seq_len: usize,
    fit_row_start: usize,
    fit_row_count: usize,
    max_fit_rows_total: usize,
    max_windows_per_group: usize,
    tag: []const u8,
) ![]Phase5FitWindow {
    try phase5_lock.enforcePartitionAccess(.calibration_fit, partition);
    if (fit_row_start + fit_row_count > seq_len or fit_row_count == 0) return error.InvalidFitWindowSpec;

    var dom_pools: [DomainKind.ALL.len]std.ArrayList(Phase5FitWindow) = @splat(.empty);
    defer {
        for (&dom_pools) |*p| {
            for (p.items) |*e| e.deinit(allocator);
            p.deinit(allocator);
        }
    }

    var group_win_counts = std.StringHashMap(usize).init(allocator);
    defer group_win_counts.deinit();

    for (DomainKind.ALL) |dom| {
        const di = dom.idx();
        var pass_k: usize = 0;
        while (pass_k < max_windows_per_group) : (pass_k += 1) {
            var added_this_pass: usize = 0;
            for (docs) |doc| {
                if (doc.partition != partition or doc.domain != dom) continue;
                const grp_cnt = group_win_counts.get(doc.canonical_group_key) orelse 0;
                if (grp_cnt >= max_windows_per_group) continue;
                const off = pass_k * seq_len;
                if (off + seq_len > doc.token_len) continue;
                const tok_off = doc.token_offset + off;
                const role_off = doc.role_offset + off;
                const sl = all_tokens[tok_off .. tok_off + seq_len];
                const rl = all_roles[role_off .. role_off + seq_len];
                try dom_pools[di].append(allocator, .{
                    .window_id = try std.fmt.allocPrint(allocator, "{s}_{s}_w{d}", .{ tag, @tagName(dom), dom_pools[di].items.len }),
                    .domain = dom,
                    .doc_id = try allocator.dupe(u8, doc.doc_id),
                    .canonical_group_key = try allocator.dupe(u8, doc.canonical_group_key),
                    .packing = .contiguous,
                    .token_offset = tok_off,
                    .role_offset = role_off,
                    .seq_len = seq_len,
                    .fit_row_start = fit_row_start,
                    .fit_row_count = fit_row_count,
                    .window_sha256 = phase2_eval.hashTokenSliceHex(sl),
                    .role_mask_sha256 = hashRoleSliceHex(rl),
                });
                try group_win_counts.put(doc.canonical_group_key, grp_cnt + 1);
                added_this_pass += 1;
            }
            if (added_this_pass == 0) break;
        }
    }

    var out: std.ArrayList(Phase5FitWindow) = .empty;
    errdefer {
        for (out.items) |*e| e.deinit(allocator);
        out.deinit(allocator);
    }

    var cursors: [DomainKind.ALL.len]usize = @splat(0);
    var dom_fit_rows: [DomainKind.ALL.len]usize = @splat(0);
    var total_fit_rows: usize = 0;

    while (total_fit_rows + fit_row_count <= max_fit_rows_total) {
        var best_dom: ?usize = null;
        var best_deficit: f64 = -std.math.inf(f64);
        const next_total: f64 = @floatFromInt(total_fit_rows + fit_row_count);
        for (DomainKind.ALL) |dom| {
            const di = dom.idx();
            if (cursors[di] >= dom_pools[di].items.len) continue;
            const want_rows = dom.targetShare() * next_total;
            const have_rows: f64 = @floatFromInt(dom_fit_rows[di]);
            const deficit = want_rows - have_rows;
            if (deficit > best_deficit) {
                best_deficit = deficit;
                best_dom = di;
            }
        }
        const bi = best_dom orelse break;
        const entry = dom_pools[bi].items[cursors[bi]];
        dom_pools[bi].items[cursors[bi]] = .{
            .window_id = try allocator.alloc(u8, 0),
            .domain = entry.domain,
            .doc_id = try allocator.alloc(u8, 0),
            .canonical_group_key = try allocator.alloc(u8, 0),
            .packing = entry.packing,
            .token_offset = 0,
            .role_offset = 0,
            .seq_len = 0,
            .fit_row_start = 0,
            .fit_row_count = 0,
            .window_sha256 = @splat('0'),
            .role_mask_sha256 = @splat('0'),
        };
        cursors[bi] += 1;
        dom_fit_rows[bi] += entry.fit_row_count;
        total_fit_rows += entry.fit_row_count;
        try out.append(allocator, entry);
    }

    return out.toOwnedSlice(allocator);
}

/// Verifies strict split-before-windowing disjointness across calibration, development,
/// and confirmation: zero shared canonical group keys, zero shared doc IDs, and zero
/// shared text SHA-256 hashes across distinct partitions.
pub fn verifyPartitionDisjointness(
    allocator: std.mem.Allocator,
    docs: []const Phase5Document,
) !void {
    var group_part = std.StringHashMap(PartitionKind).init(allocator);
    defer {
        var git = group_part.keyIterator();
        while (git.next()) |kp| allocator.free(kp.*);
        group_part.deinit();
    }
    var doc_part = std.StringHashMap(PartitionKind).init(allocator);
    defer doc_part.deinit();
    var text_part = std.AutoHashMap([64]u8, PartitionKind).init(allocator);
    defer text_part.deinit();

    for (docs) |d| {
        const gkey = try std.fmt.allocPrint(allocator, "{s}:{s}:{s}", .{ @tagName(d.domain), @tagName(d.group_kind), d.canonical_group_key });
        defer allocator.free(gkey);

        if (group_part.get(gkey)) |prev| {
            if (prev != d.partition) return error.PartitionGroupOverlap;
        } else {
            const owned_k = try allocator.dupe(u8, gkey);
            errdefer allocator.free(owned_k);
            try group_part.put(owned_k, d.partition);
        }

        if (doc_part.get(d.doc_id)) |prev| {
            if (prev != d.partition) return error.PartitionDocOverlap;
        } else {
            try doc_part.put(d.doc_id, d.partition);
        }

        if (text_part.get(d.text_sha256)) |prev| {
            if (prev != d.partition) return error.PartitionTextOverlap;
        } else {
            try text_part.put(d.text_sha256, d.partition);
        }
    }
}

pub const Phase5SuiteSpec = struct {
    name: []const u8,
    windows: []const Phase5EvalWindow,
};

pub const WrittenEvalManifest = struct {
    manifest_sha256: [64]u8,
};

pub fn writePhase5EvalManifestFile(
    allocator: std.mem.Allocator,
    io: Io,
    out_path: []const u8,
    partition: PartitionKind,
    split_seed: []const u8,
    assets: ChatAssetHashes,
    tokens_bin_path: []const u8,
    tokens_bin_sha256: [64]u8,
    role_masks_bin_path: []const u8,
    role_masks_bin_sha256: [64]u8,
    suites: []const Phase5SuiteSpec,
) !WrittenEvalManifest {
    var js: std.ArrayList(u8) = .empty;
    defer js.deinit(allocator);

    try js.print(allocator,
        \\{{
        \\  "schema_version": {d},
        \\  "partition": "{s}",
        \\  "split_seed": "{s}",
        \\  "chat_format_version": "{s}",
        \\  "tokenizer_sha256": "{s}",
        \\  "tokenizer_config_sha256": "{s}",
        \\  "chat_template_sha256": "{s}",
        \\  "tokens_bin_path": "{s}",
        \\  "tokens_bin_sha256": "{s}",
        \\  "role_masks_bin_path": "{s}",
        \\  "role_masks_bin_sha256": "{s}",
        \\  "suites": {{
        \\
    , .{
        PHASE5_SCHEMA_VERSION,
        @tagName(partition),
        split_seed,
        QWEN38_CHAT_FORMAT_VERSION,
        assets.tokenizer_sha256,
        assets.tokenizer_config_sha256,
        assets.chat_template_sha256,
        tokens_bin_path,
        tokens_bin_sha256,
        role_masks_bin_path,
        role_masks_bin_sha256,
    });

    for (suites, 0..) |sp, si| {
        try js.print(allocator, "    \"{s}\": [\n", .{sp.name});
        for (sp.windows, 0..) |w, wi| {
            try js.appendSlice(allocator, "      {\"window_id\":");
            try serve.template.appendJsonQuotedString(&js, allocator, w.window_id);
            try js.print(allocator,
                ",\"domain\":\"{s}\",\"packing\":\"{s}\",\"token_offset\":{d},\"token_len\":{d},\"role_offset\":{d},\"prompt_len\":{d},\"cont_len\":{d},\"separator_token_count\":{d},\"full_transcript_target_tokens\":{d},\"assistant_target_tokens\":{d},\"prompt_sha256\":\"{s}\",\"target_sha256\":\"{s}\",\"window_sha256\":\"{s}\",\"role_mask_sha256\":\"{s}\",\"doc_ids\":",
                .{
                    @tagName(w.domain),
                    @tagName(w.packing),
                    w.token_offset,
                    w.token_len,
                    w.role_offset,
                    w.prompt_len,
                    w.cont_len,
                    w.separator_token_count,
                    w.full_transcript_target_tokens,
                    w.assistant_target_tokens,
                    w.prompt_sha256,
                    w.target_sha256,
                    w.window_sha256,
                    w.role_mask_sha256,
                },
            );
            try serve.template.appendJsonQuotedString(&js, allocator, w.doc_ids);
            try js.appendSlice(allocator, ",\"group_keys\":");
            try serve.template.appendJsonQuotedString(&js, allocator, w.group_keys);
            try js.print(allocator, "}}{s}\n", .{if (wi + 1 < sp.windows.len) "," else ""});
        }
        try js.print(allocator, "    ]{s}\n", .{if (si + 1 < suites.len) "," else ""});
    }
    try js.appendSlice(allocator, "  }\n}\n");

    if (std.fs.path.dirname(out_path)) |parent| {
        try Io.Dir.cwd().createDirPath(io, parent);
    }
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = out_path, .data = js.items });
    return .{ .manifest_sha256 = phase3_eval.hashBytesHex(js.items) };
}

pub fn writePhase5SourcesManifestFile(
    allocator: std.mem.Allocator,
    io: Io,
    out_path: []const u8,
    split_seed: []const u8,
    assets: ChatAssetHashes,
    tokens_bin_sha256: [64]u8,
    role_masks_bin_sha256: [64]u8,
    fit_manifest_sha256: [64]u8,
    dev_manifest_sha256: [64]u8,
    confirm_manifest_sha256: [64]u8,
    prior_excluded_docs: usize,
    total_docs_accepted: usize,
    total_dups_rejected: usize,
    sources: []const SourceProvenance,
) ![64]u8 {
    var sj: std.ArrayList(u8) = .empty;
    defer sj.deinit(allocator);
    try sj.print(allocator,
        \\{{
        \\  "schema_version": {d},
        \\  "split_seed": "{s}",
        \\  "chat_format_version": "{s}",
        \\  "tokenizer_sha256": "{s}",
        \\  "tokenizer_config_sha256": "{s}",
        \\  "chat_template_sha256": "{s}",
        \\  "tokens_bin_sha256": "{s}",
        \\  "role_masks_bin_sha256": "{s}",
        \\  "fit_manifest_sha256": "{s}",
        \\  "dev_manifest_sha256": "{s}",
        \\  "confirm_manifest_sha256": "{s}",
        \\  "prior_phase_excluded_docs": {d},
        \\  "total_docs_accepted": {d},
        \\  "total_dups_rejected": {d},
        \\  "sources": [
        \\
    , .{
        PHASE5_SCHEMA_VERSION,
        split_seed,
        QWEN38_CHAT_FORMAT_VERSION,
        assets.tokenizer_sha256,
        assets.tokenizer_config_sha256,
        assets.chat_template_sha256,
        tokens_bin_sha256,
        role_masks_bin_sha256,
        fit_manifest_sha256,
        dev_manifest_sha256,
        confirm_manifest_sha256,
        prior_excluded_docs,
        total_docs_accepted,
        total_dups_rejected,
    });

    for (sources, 0..) |src, i| {
        try sj.appendSlice(allocator, "    {\"domain\":\"");
        try sj.appendSlice(allocator, @tagName(src.domain));
        try sj.appendSlice(allocator, "\",\"repo\":");
        try serve.template.appendJsonQuotedString(&sj, allocator, src.repo);
        try sj.appendSlice(allocator, ",\"config\":");
        try serve.template.appendJsonQuotedString(&sj, allocator, src.config);
        try sj.appendSlice(allocator, ",\"revision\":");
        try serve.template.appendJsonQuotedString(&sj, allocator, src.revision);
        try sj.appendSlice(allocator, ",\"license\":");
        try serve.template.appendJsonQuotedString(&sj, allocator, src.license);
        try sj.print(allocator,
            ",\"raw_sha256\":\"{s}\",\"target_share\":{d:.4},\"cal_tokens\":{d},\"dev_tokens\":{d},\"confirm_tokens\":{d},\"fit_rows_assigned\":{d}}}{s}\n",
            .{ src.raw_sha256, src.target_share, src.cal_tokens, src.dev_tokens, src.confirm_tokens, src.fit_rows_assigned, if (i + 1 < sources.len) "," else "" },
        );
    }
    try sj.appendSlice(allocator, "  ]\n}\n");

    if (std.fs.path.dirname(out_path)) |parent| {
        try Io.Dir.cwd().createDirPath(io, parent);
    }
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = out_path, .data = sj.items });
    return phase3_eval.hashBytesHex(sj.items);
}

pub const LoadedPhase5EvalWindow = struct {
    window_id: []u8,
    domain: DomainKind,
    packing: WindowPackingKind,
    tokens: []u32,
    roles: []ChatTokenRole,
    prompt_len: usize,
    cont_len: usize,
    separator_token_count: usize,
    full_transcript_target_tokens: usize,
    assistant_target_tokens: usize,
    prompt_sha256: [64]u8,
    target_sha256: [64]u8,
    window_sha256: [64]u8,
    role_mask_sha256: [64]u8,

    pub fn deinit(self: *LoadedPhase5EvalWindow, allocator: std.mem.Allocator) void {
        allocator.free(self.window_id);
        allocator.free(self.tokens);
        allocator.free(self.roles);
    }
};

pub const LoadedPhase5EvalSuite = struct {
    allocator: std.mem.Allocator,
    partition: PartitionKind,
    suite_name: []u8,
    manifest_sha256: [64]u8,
    tokens_bin_sha256: [64]u8,
    role_masks_bin_sha256: [64]u8,
    assets: ChatAssetHashes,
    windows: []LoadedPhase5EvalWindow,
    combined_window_sha256: [64]u8,
    combined_prompt_sha256: [64]u8,
    combined_target_sha256: [64]u8,
    combined_role_mask_sha256: [64]u8,

    pub fn deinit(self: *LoadedPhase5EvalSuite) void {
        for (self.windows) |*w| w.deinit(self.allocator);
        self.allocator.free(self.windows);
        self.allocator.free(self.suite_name);
    }

    /// Converts into `phase4_corpus.LoadedEvalSuite` view (duplicating owned buffers)
    /// so `phase4_pipeline.runG2Eval` can run verified Schema v3 suites seamlessly.
    pub fn toPhase4EvalSuite(self: *const LoadedPhase5EvalSuite, allocator: std.mem.Allocator) !phase4_corpus.LoadedEvalSuite {
        var out_wins = try allocator.alloc(phase4_corpus.LoadedEvalWindow, self.windows.len);
        var init_n: usize = 0;
        errdefer {
            for (out_wins[0..init_n]) |*w| w.deinit(allocator);
            allocator.free(out_wins);
        }
        for (self.windows, 0..) |w, i| {
            out_wins[i] = .{
                .window_id = try allocator.dupe(u8, w.window_id),
                .domain = w.domain,
                .is_packed = w.packing == .packed_multi_doc,
                .tokens = try allocator.dupe(u32, w.tokens),
                .prompt_len = w.prompt_len,
                .cont_len = w.cont_len,
                .prompt_sha256 = w.prompt_sha256,
                .target_sha256 = w.target_sha256,
                .window_sha256 = w.window_sha256,
            };
            init_n += 1;
        }
        return .{
            .allocator = allocator,
            .partition = self.partition,
            .suite_name = try allocator.dupe(u8, self.suite_name),
            .manifest_sha256 = self.manifest_sha256,
            .tokenizer_sha256 = self.assets.tokenizer_sha256,
            .windows = out_wins,
            .combined_target_sha256 = self.combined_target_sha256,
        };
    }
};

pub const LockRuntimeParams = struct {
    build_git_sha: []const u8,
    build_flags: []const u8,
    binary_sha256: [64]u8,
    native_rfrt_full_sha256: [64]u8,
    native_rfrt_manifest_sha256: [64]u8,
    candidate_rfrt_full_sha256: [64]u8,
    candidate_rfrt_manifest_sha256: [64]u8,
    dev_selection_criterion: []const u8,
    source_manifest_sha256: [64]u8,
    eval_windows_limit: usize = 0,
    per_domain_limit: usize = 0,
    op: phase5_lock.OperatingPointLock,
    run_id: []const u8,
    ledger_path: []const u8,
};

pub const LockedPhase5ConfirmationSuite = struct {
    suite: LoadedPhase5EvalSuite,
    ticket: phase5_lock.VerifiedConfirmationTicket,

    pub fn deinit(self: *LockedPhase5ConfirmationSuite) void {
        self.suite.deinit();
    }
};

/// Single-pass fail-closed Schema v3 confirmation loader + full promotion-lock verifier:
/// reads the manifest, `tokens.bin`, and real `role_masks.bin` ONCE, validates every
/// per-window prompt/target/window/role-mask SHA-256, verifies EVERY field of `lock`
/// via `phase5_lock.verifyConfirmationRuntime`, and fails closed on ANY mismatch.
pub fn loadAndVerifyPhase5ConfirmationSuite(
    allocator: std.mem.Allocator,
    io: Io,
    manifest_path: []const u8,
    suite_name: []const u8,
    expected_assets: ChatAssetHashes,
    lock: *const phase5_lock.LoadedPromotionLock,
    params: *const LockRuntimeParams,
) !LockedPhase5ConfirmationSuite {
    const m_bytes = try Io.Dir.cwd().readFileAlloc(io, manifest_path, allocator, .unlimited);
    defer allocator.free(m_bytes);
    const actual_m_sha = phase3_eval.hashBytesHex(m_bytes);

    var parsed = try std.json.parseFromSlice(std.json.Value, allocator, m_bytes, .{});
    defer parsed.deinit();
    if (parsed.value != .object) return error.InvalidManifest;
    const root = parsed.value.object;

    const ver_v = root.get("schema_version") orelse return error.InvalidManifest;
    if (ver_v != .integer or ver_v.integer != PHASE5_SCHEMA_VERSION) return error.InvalidManifest;

    const part_str = (root.get("partition") orelse return error.InvalidManifest).string;
    const partition = PartitionKind.parse(part_str) orelse return error.InvalidManifest;
    if (partition != .confirmation) return error.InvalidManifest;

    // Early manifest SHA check before reading large token/mask buffers.
    if (!std.mem.eql(u8, &lock.spec.confirm_manifest_sha256, &actual_m_sha)) {
        return error.ConfirmManifestHashMismatch;
    }

    const m_tok = (root.get("tokenizer_sha256") orelse return error.InvalidManifest).string;
    const m_cfg = (root.get("tokenizer_config_sha256") orelse return error.InvalidManifest).string;
    const m_tmpl = (root.get("chat_template_sha256") orelse return error.InvalidManifest).string;
    const m_fmt = (root.get("chat_format_version") orelse return error.InvalidManifest).string;
    if (!std.mem.eql(u8, m_tok, &expected_assets.tokenizer_sha256)) return error.TokenizerHashMismatch;
    if (!std.mem.eql(u8, m_cfg, &expected_assets.tokenizer_config_sha256)) return error.TokenizerConfigHashMismatch;
    if (!std.mem.eql(u8, m_tmpl, &expected_assets.chat_template_sha256)) return error.ChatTemplateHashMismatch;

    const bin_path = (root.get("tokens_bin_path") orelse return error.InvalidManifest).string;
    const exp_bin_sha = (root.get("tokens_bin_sha256") orelse return error.InvalidManifest).string;
    const bin_bytes = try Io.Dir.cwd().readFileAlloc(io, bin_path, allocator, .unlimited);
    defer allocator.free(bin_bytes);
    const actual_bin_sha = phase3_eval.hashBytesHex(bin_bytes);
    if (!std.mem.eql(u8, exp_bin_sha, &actual_bin_sha)) return error.TokenBufferHashMismatch;
    if (bin_bytes.len % @sizeOf(u32) != 0) return error.CorruptTokenBuffer;

    const rmask_path = (root.get("role_masks_bin_path") orelse return error.InvalidManifest).string;
    const exp_rmask_sha = (root.get("role_masks_bin_sha256") orelse return error.InvalidManifest).string;
    const rmask_bytes = try Io.Dir.cwd().readFileAlloc(io, rmask_path, allocator, .unlimited);
    defer allocator.free(rmask_bytes);
    const actual_rmask_sha = phase3_eval.hashBytesHex(rmask_bytes);
    if (!std.mem.eql(u8, exp_rmask_sha, &actual_rmask_sha)) return error.RoleMasksBufferHashMismatch;

    const n_tot_toks = bin_bytes.len / @sizeOf(u32);
    const suites_obj = (root.get("suites") orelse return error.InvalidManifest).object;
    const suite_arr = (suites_obj.get(suite_name) orelse return error.SuiteNotFound).array;
    if (suite_arr.items.len == 0) return error.EmptySuite;

    var windows = try allocator.alloc(LoadedPhase5EvalWindow, suite_arr.items.len);
    var init_n: usize = 0;
    errdefer {
        for (windows[0..init_n]) |*w| w.deinit(allocator);
        allocator.free(windows);
    }

    var win_hasher = std.crypto.hash.sha2.Sha256.init(.{});
    var prm_hasher = std.crypto.hash.sha2.Sha256.init(.{});
    var tgt_hasher = std.crypto.hash.sha2.Sha256.init(.{});
    var rmk_hasher = std.crypto.hash.sha2.Sha256.init(.{});

    for (suite_arr.items, 0..) |item, wi| {
        const obj = item.object;
        const wid = (obj.get("window_id") orelse return error.InvalidManifest).string;
        const dom = DomainKind.parse((obj.get("domain") orelse return error.InvalidManifest).string) orelse return error.InvalidManifest;
        const packing = WindowPackingKind.parse((obj.get("packing") orelse return error.InvalidManifest).string) orelse return error.InvalidManifest;
        const tok_off: usize = @intCast((obj.get("token_offset") orelse return error.InvalidManifest).integer);
        const tok_len: usize = @intCast((obj.get("token_len") orelse return error.InvalidManifest).integer);
        const role_off: usize = @intCast((obj.get("role_offset") orelse return error.InvalidManifest).integer);
        const prompt_len: usize = @intCast((obj.get("prompt_len") orelse return error.InvalidManifest).integer);
        const cont_len: usize = @intCast((obj.get("cont_len") orelse return error.InvalidManifest).integer);
        const sep_cnt: usize = @intCast((obj.get("separator_token_count") orelse return error.InvalidManifest).integer);
        const full_tgt_cnt: usize = @intCast((obj.get("full_transcript_target_tokens") orelse return error.InvalidManifest).integer);
        const asst_tgt_cnt: usize = @intCast((obj.get("assistant_target_tokens") orelse return error.InvalidManifest).integer);
        if (tok_off + tok_len > n_tot_toks or role_off + tok_len > rmask_bytes.len or prompt_len + cont_len != tok_len) {
            return error.InvalidManifest;
        }

        const toks = try allocator.alloc(u32, tok_len);
        errdefer allocator.free(toks);
        for (0..tok_len) |ti| {
            const bo = (tok_off + ti) * 4;
            toks[ti] = std.mem.readInt(u32, bin_bytes[bo..][0..4], .little);
        }

        const roles = try allocator.alloc(ChatTokenRole, tok_len);
        errdefer allocator.free(roles);
        for (0..tok_len) |ti| {
            const raw_r = rmask_bytes[role_off + ti];
            roles[ti] = ChatTokenRole.fromByte(raw_r) orelse return error.InvalidManifest;
        }

        const p_sha = phase2_eval.hashTokenSliceHex(toks[0..prompt_len]);
        const t_sha = phase2_eval.hashTokenSliceHex(toks[prompt_len .. prompt_len + cont_len]);
        const w_sha = phase2_eval.hashTokenSliceHex(toks);
        const r_sha = hashRoleSliceHex(roles);

        const exp_p = (obj.get("prompt_sha256") orelse return error.InvalidManifest).string;
        const exp_t = (obj.get("target_sha256") orelse return error.InvalidManifest).string;
        const exp_w = (obj.get("window_sha256") orelse return error.InvalidManifest).string;
        const exp_r = (obj.get("role_mask_sha256") orelse return error.InvalidManifest).string;
        if (!std.mem.eql(u8, exp_p, &p_sha)) return error.PromptHashMismatch;
        if (!std.mem.eql(u8, exp_t, &t_sha)) return error.TargetHashMismatch;
        if (!std.mem.eql(u8, exp_w, &w_sha)) return error.WindowHashMismatch;
        if (!std.mem.eql(u8, exp_r, &r_sha)) return error.RoleMaskHashMismatch;

        win_hasher.update(&w_sha);
        prm_hasher.update(&p_sha);
        tgt_hasher.update(&t_sha);
        rmk_hasher.update(&r_sha);

        windows[wi] = .{
            .window_id = try allocator.dupe(u8, wid),
            .domain = dom,
            .packing = packing,
            .tokens = toks,
            .roles = roles,
            .prompt_len = prompt_len,
            .cont_len = cont_len,
            .separator_token_count = sep_cnt,
            .full_transcript_target_tokens = full_tgt_cnt,
            .assistant_target_tokens = asst_tgt_cnt,
            .prompt_sha256 = p_sha,
            .target_sha256 = t_sha,
            .window_sha256 = w_sha,
            .role_mask_sha256 = r_sha,
        };
        init_n += 1;
    }

    var wd: [32]u8 = undefined;
    var pd: [32]u8 = undefined;
    var td: [32]u8 = undefined;
    var rd: [32]u8 = undefined;
    win_hasher.final(&wd);
    prm_hasher.final(&pd);
    tgt_hasher.final(&td);
    rmk_hasher.final(&rd);

    const comb_w = phase4_corpus.digestToHex(wd);
    const comb_p = phase4_corpus.digestToHex(pd);
    const comb_t = phase4_corpus.digestToHex(td);
    const comb_r = phase4_corpus.digestToHex(rd);

    const rt_ctx = phase5_lock.ConfirmationRuntimeContext{
        .phase = .confirmation_eval,
        .partition = partition,
        .build_git_sha = params.build_git_sha,
        .build_flags = params.build_flags,
        .binary_sha256 = params.binary_sha256,
        .native_rfrt_full_sha256 = params.native_rfrt_full_sha256,
        .native_rfrt_manifest_sha256 = params.native_rfrt_manifest_sha256,
        .candidate_rfrt_full_sha256 = params.candidate_rfrt_full_sha256,
        .candidate_rfrt_manifest_sha256 = params.candidate_rfrt_manifest_sha256,
        .tokenizer_sha256 = expected_assets.tokenizer_sha256,
        .tokenizer_config_sha256 = expected_assets.tokenizer_config_sha256,
        .chat_template_sha256 = expected_assets.chat_template_sha256,
        .chat_format_version = m_fmt,
        .dev_selection_criterion = params.dev_selection_criterion,
        .source_manifest_sha256 = params.source_manifest_sha256,
        .confirm_manifest_sha256 = actual_m_sha,
        .tokens_bin_sha256 = actual_bin_sha,
        .role_masks_bin_sha256 = actual_rmask_sha,
        .suite_name = suite_name,
        .actual_window_count = windows.len,
        .actual_prompt_len = windows[0].prompt_len,
        .actual_cont_len = windows[0].cont_len,
        .eval_windows_limit = params.eval_windows_limit,
        .per_domain_limit = params.per_domain_limit,
        .actual_role_mask_sha256 = comb_r,
        .actual_combined_window_sha256 = comb_w,
        .actual_combined_prompt_sha256 = comb_p,
        .actual_combined_target_sha256 = comb_t,
        .op = params.op,
        .run_id = params.run_id,
        .ledger_path = params.ledger_path,
    };
    const ticket = try phase5_lock.verifyConfirmationRuntime(allocator, io, lock, &rt_ctx);

    return .{
        .suite = .{
            .allocator = allocator,
            .partition = partition,
            .suite_name = try allocator.dupe(u8, suite_name),
            .manifest_sha256 = actual_m_sha,
            .tokens_bin_sha256 = actual_bin_sha,
            .role_masks_bin_sha256 = actual_rmask_sha,
            .assets = expected_assets,
            .windows = windows,
            .combined_window_sha256 = comb_w,
            .combined_prompt_sha256 = comb_p,
            .combined_target_sha256 = comb_t,
            .combined_role_mask_sha256 = comb_r,
        },
        .ticket = ticket,
    };
}

/// Strict fail-closed Phase V Schema v3 evaluation suite loader.
/// - Enforces partition access control via `phase`.
/// - When `partition == .confirmation`, REQUIRES a verified `phase5_lock.VerifiedConfirmationTicket`
///   matching manifest SHA, suite name, window count, and combined window/prompt/target/role-mask hashes!
pub fn loadPhase5EvalSuite(
    allocator: std.mem.Allocator,
    io: Io,
    manifest_path: []const u8,
    suite_name: []const u8,
    expected_assets: ChatAssetHashes,
    phase: phase5_lock.ExecutionPhase,
    confirmation_ticket: ?*const phase5_lock.VerifiedConfirmationTicket,
) !LoadedPhase5EvalSuite {
    const m_bytes = try Io.Dir.cwd().readFileAlloc(io, manifest_path, allocator, .unlimited);
    defer allocator.free(m_bytes);
    const actual_m_sha = phase3_eval.hashBytesHex(m_bytes);

    var parsed = try std.json.parseFromSlice(std.json.Value, allocator, m_bytes, .{});
    defer parsed.deinit();
    if (parsed.value != .object) return error.InvalidManifest;
    const root = parsed.value.object;

    const ver_v = root.get("schema_version") orelse return error.InvalidManifest;
    if (ver_v != .integer or ver_v.integer != PHASE5_SCHEMA_VERSION) return error.InvalidManifest;

    const part_str = (root.get("partition") orelse return error.InvalidManifest).string;
    const partition = PartitionKind.parse(part_str) orelse return error.InvalidManifest;

    try phase5_lock.enforcePartitionAccess(phase, partition);
    if (partition == .confirmation) {
        const ticket = confirmation_ticket orelse return error.PromotionLockMissing;
        if (!std.mem.eql(u8, &ticket.confirm_manifest_sha256, &actual_m_sha)) return error.ConfirmManifestHashMismatch;
        if (!std.mem.eql(u8, ticket.suite_name, suite_name)) return error.SuiteNotBoundInLock;
    }

    const m_tok = (root.get("tokenizer_sha256") orelse return error.InvalidManifest).string;
    const m_cfg = (root.get("tokenizer_config_sha256") orelse return error.InvalidManifest).string;
    const m_tmpl = (root.get("chat_template_sha256") orelse return error.InvalidManifest).string;
    if (!std.mem.eql(u8, m_tok, &expected_assets.tokenizer_sha256)) return error.TokenizerHashMismatch;
    if (!std.mem.eql(u8, m_cfg, &expected_assets.tokenizer_config_sha256)) return error.TokenizerConfigHashMismatch;
    if (!std.mem.eql(u8, m_tmpl, &expected_assets.chat_template_sha256)) return error.ChatTemplateHashMismatch;

    const bin_path = (root.get("tokens_bin_path") orelse return error.InvalidManifest).string;
    const exp_bin_sha = (root.get("tokens_bin_sha256") orelse return error.InvalidManifest).string;
    const bin_bytes = try Io.Dir.cwd().readFileAlloc(io, bin_path, allocator, .unlimited);
    defer allocator.free(bin_bytes);
    const actual_bin_sha = phase3_eval.hashBytesHex(bin_bytes);
    if (!std.mem.eql(u8, exp_bin_sha, &actual_bin_sha)) return error.TokenBufferHashMismatch;
    if (bin_bytes.len % @sizeOf(u32) != 0) return error.CorruptTokenBuffer;

    const rmask_path = (root.get("role_masks_bin_path") orelse return error.InvalidManifest).string;
    const exp_rmask_sha = (root.get("role_masks_bin_sha256") orelse return error.InvalidManifest).string;
    const rmask_bytes = try Io.Dir.cwd().readFileAlloc(io, rmask_path, allocator, .unlimited);
    defer allocator.free(rmask_bytes);
    const actual_rmask_sha = phase3_eval.hashBytesHex(rmask_bytes);
    if (!std.mem.eql(u8, exp_rmask_sha, &actual_rmask_sha)) return error.RoleMasksBufferHashMismatch;

    const n_tot_toks = bin_bytes.len / @sizeOf(u32);
    const suites_obj = (root.get("suites") orelse return error.InvalidManifest).object;
    const suite_arr = (suites_obj.get(suite_name) orelse return error.SuiteNotFound).array;
    if (suite_arr.items.len == 0) return error.EmptySuite;

    var windows = try allocator.alloc(LoadedPhase5EvalWindow, suite_arr.items.len);
    var init_n: usize = 0;
    errdefer {
        for (windows[0..init_n]) |*w| w.deinit(allocator);
        allocator.free(windows);
    }

    var win_hasher = std.crypto.hash.sha2.Sha256.init(.{});
    var prm_hasher = std.crypto.hash.sha2.Sha256.init(.{});
    var tgt_hasher = std.crypto.hash.sha2.Sha256.init(.{});
    var rmk_hasher = std.crypto.hash.sha2.Sha256.init(.{});

    for (suite_arr.items, 0..) |item, wi| {
        const obj = item.object;
        const wid = (obj.get("window_id") orelse return error.InvalidManifest).string;
        const dom = DomainKind.parse((obj.get("domain") orelse return error.InvalidManifest).string) orelse return error.InvalidManifest;
        const packing = WindowPackingKind.parse((obj.get("packing") orelse return error.InvalidManifest).string) orelse return error.InvalidManifest;
        const tok_off: usize = @intCast((obj.get("token_offset") orelse return error.InvalidManifest).integer);
        const tok_len: usize = @intCast((obj.get("token_len") orelse return error.InvalidManifest).integer);
        const role_off: usize = @intCast((obj.get("role_offset") orelse return error.InvalidManifest).integer);
        const prompt_len: usize = @intCast((obj.get("prompt_len") orelse return error.InvalidManifest).integer);
        const cont_len: usize = @intCast((obj.get("cont_len") orelse return error.InvalidManifest).integer);
        const sep_cnt: usize = @intCast((obj.get("separator_token_count") orelse return error.InvalidManifest).integer);
        const full_tgt_cnt: usize = @intCast((obj.get("full_transcript_target_tokens") orelse return error.InvalidManifest).integer);
        const asst_tgt_cnt: usize = @intCast((obj.get("assistant_target_tokens") orelse return error.InvalidManifest).integer);
        if (tok_off + tok_len > n_tot_toks or role_off + tok_len > rmask_bytes.len or prompt_len + cont_len != tok_len) {
            return error.InvalidManifest;
        }

        const toks = try allocator.alloc(u32, tok_len);
        errdefer allocator.free(toks);
        for (0..tok_len) |ti| {
            const bo = (tok_off + ti) * 4;
            toks[ti] = std.mem.readInt(u32, bin_bytes[bo..][0..4], .little);
        }

        const roles = try allocator.alloc(ChatTokenRole, tok_len);
        errdefer allocator.free(roles);
        for (0..tok_len) |ti| {
            const raw_r = rmask_bytes[role_off + ti];
            roles[ti] = ChatTokenRole.fromByte(raw_r) orelse return error.InvalidManifest;
        }

        const p_sha = phase2_eval.hashTokenSliceHex(toks[0..prompt_len]);
        const t_sha = phase2_eval.hashTokenSliceHex(toks[prompt_len .. prompt_len + cont_len]);
        const w_sha = phase2_eval.hashTokenSliceHex(toks);
        const r_sha = hashRoleSliceHex(roles);

        const exp_p = (obj.get("prompt_sha256") orelse return error.InvalidManifest).string;
        const exp_t = (obj.get("target_sha256") orelse return error.InvalidManifest).string;
        const exp_w = (obj.get("window_sha256") orelse return error.InvalidManifest).string;
        const exp_r = (obj.get("role_mask_sha256") orelse return error.InvalidManifest).string;
        if (!std.mem.eql(u8, exp_p, &p_sha)) return error.PromptHashMismatch;
        if (!std.mem.eql(u8, exp_t, &t_sha)) return error.TargetHashMismatch;
        if (!std.mem.eql(u8, exp_w, &w_sha)) return error.WindowHashMismatch;
        if (!std.mem.eql(u8, exp_r, &r_sha)) return error.RoleMaskHashMismatch;

        win_hasher.update(&w_sha);
        prm_hasher.update(&p_sha);
        tgt_hasher.update(&t_sha);
        rmk_hasher.update(&r_sha);

        windows[wi] = .{
            .window_id = try allocator.dupe(u8, wid),
            .domain = dom,
            .packing = packing,
            .tokens = toks,
            .roles = roles,
            .prompt_len = prompt_len,
            .cont_len = cont_len,
            .separator_token_count = sep_cnt,
            .full_transcript_target_tokens = full_tgt_cnt,
            .assistant_target_tokens = asst_tgt_cnt,
            .prompt_sha256 = p_sha,
            .target_sha256 = t_sha,
            .window_sha256 = w_sha,
            .role_mask_sha256 = r_sha,
        };
        init_n += 1;
    }

    var wd: [32]u8 = undefined;
    var pd: [32]u8 = undefined;
    var td: [32]u8 = undefined;
    var rd: [32]u8 = undefined;
    win_hasher.final(&wd);
    prm_hasher.final(&pd);
    tgt_hasher.final(&td);
    rmk_hasher.final(&rd);

    const comb_w = phase4_corpus.digestToHex(wd);
    const comb_p = phase4_corpus.digestToHex(pd);
    const comb_t = phase4_corpus.digestToHex(td);
    const comb_r = phase4_corpus.digestToHex(rd);

    if (partition == .confirmation) {
        const ticket = confirmation_ticket.?;
        if (windows.len != ticket.window_count) return error.IncompleteConfirmationSubsetForbidden;
        if (!std.mem.eql(u8, &comb_w, &ticket.combined_window_sha256)) return error.WindowHashMismatch;
        if (!std.mem.eql(u8, &comb_p, &ticket.combined_prompt_sha256)) return error.PromptHashMismatch;
        if (!std.mem.eql(u8, &comb_t, &ticket.combined_target_sha256)) return error.TargetHashMismatch;
        if (!std.mem.eql(u8, &comb_r, &ticket.role_mask_sha256)) return error.RoleMaskHashMismatch;
    }

    return .{
        .allocator = allocator,
        .partition = partition,
        .suite_name = try allocator.dupe(u8, suite_name),
        .manifest_sha256 = actual_m_sha,
        .tokens_bin_sha256 = actual_bin_sha,
        .role_masks_bin_sha256 = actual_rmask_sha,
        .assets = expected_assets,
        .windows = windows,
        .combined_window_sha256 = comb_w,
        .combined_prompt_sha256 = comb_p,
        .combined_target_sha256 = comb_t,
        .combined_role_mask_sha256 = comb_r,
    };
}
